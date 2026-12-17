"""
Multi-Tier LLM Router & Fallback Engine.

Routes RAG generation requests across three tiers:
  1. Google Gemini (Primary Cloud LLM — gemini-3.5-flash-lite)
  2. Groq / LLaMA 3.3 70B (Secondary Cloud LLM — llama-3.3-70b-versatile)
  3. Ollama / LLaMA 3.2 (Local Fallback LLM — llama3.2)

Uses crisp per-provider timeouts (12s default) and logs active provider,
fallback trigger reasons, and per-attempt latency via Python's logging module.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

import config
from src.utils.env_loader import get_google_api_key, get_groq_api_key, get_secret


def _configure_router_logger() -> logging.Logger:
    """Return a configured module logger without duplicating handlers."""
    log = logging.getLogger("datadoc.router")
    if not log.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    return log


logger = _configure_router_logger()

_KEY_LEAK_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{10,}|gsk_[0-9A-Za-z]{10,})")


def _sanitize_error_detail(exc: Exception, max_len: int = 180) -> str:
    """Return a concise, key-redacted error summary for logs and UI diagnostics."""
    raw = _KEY_LEAK_RE.sub("[REDACTED]", f"{type(exc).__name__}: {exc}")
    collapsed = " ".join(raw.split())
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3] + "..."
    return collapsed


@dataclass
class ProviderSpec:
    """Describes one LLM tier in the fallback chain."""

    name: str
    model: str
    factory: Callable[[], Any | None]


@dataclass
class RouterResponse:
    """Structured output returned by the LLM fallback router."""

    text: str
    provider: str
    model: str
    latency_ms: float
    attempts: list[dict[str, Any]] = field(default_factory=list)


def _extract_response_text(response: Any) -> str:
    """Extract clean text from a LangChain AIMessage or plain string response."""
    if response is None:
        return ""

    content = response if isinstance(response, str) else getattr(response, "content", response)

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()

    return str(content).strip()


def classify_failure_reason(exc: Exception) -> str:
    """Classify an exception into a concise fallback trigger reason."""
    msg = f"{type(exc).__name__}: {exc}".lower()

    if any(tok in msg for tok in ("timeout", "timed out", "deadline exceeded")):
        return "timeout"
    if any(tok in msg for tok in ("429", "rate limit", "rate_limit", "quota", "resourceexhausted", "too many requests")):
        return "rate_limit"
    if any(tok in msg for tok in ("503", "unavailable", "high demand", "overloaded")):
        return "service_unavailable"
    if any(tok in msg for tok in ("404", "not_found", "not found", "does not exist")):
        return "model_not_found"
    if any(tok in msg for tok in ("401", "403", "api key", "api_key", "unauthorized", "permission", "authentication")):
        return "auth_error"
    if any(tok in msg for tok in ("connection", "connect", "refused", "unreachable", "name resolution", "dns")):
        return "connection_error"
    return "error"


def _build_gemini_client(model_name: str, timeout: float = config.LLM_TIMEOUT_SECONDS) -> Any | None:
    api_key = get_google_api_key()
    if not api_key:
        return None
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2,
        timeout=int(timeout),
        max_retries=0,
    )


def _build_groq_client(model_name: str, timeout: float = config.LLM_TIMEOUT_SECONDS) -> Any | None:
    api_key = get_groq_api_key()
    if not api_key:
        return None
    return ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=0.0,
        request_timeout=float(timeout),
        max_retries=0,
    )


def _build_ollama_client(model_name: str, timeout: float = config.LLM_TIMEOUT_SECONDS) -> Any:
    base_url = get_secret("OLLAMA_BASE_URL")
    kwargs: dict[str, Any] = {
        "model": model_name,
        "temperature": 0.0,
        "client_kwargs": {"timeout": float(timeout)},
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOllama(**kwargs)


def default_provider_chain(timeout: float = config.LLM_TIMEOUT_SECONDS) -> list[ProviderSpec]:
    """Return the default Gemini -> Groq -> Ollama provider chain."""
    gemini_model = get_secret("GEMINI_MODEL", config.DEFAULT_GEMINI_MODEL) or config.DEFAULT_GEMINI_MODEL
    groq_model = get_secret("GROQ_MODEL", config.DEFAULT_GROQ_MODEL) or config.DEFAULT_GROQ_MODEL
    ollama_model = get_secret("OLLAMA_MODEL", config.DEFAULT_OLLAMA_MODEL) or config.DEFAULT_OLLAMA_MODEL

    return [
        ProviderSpec(
            name="Gemini",
            model=gemini_model,
            factory=lambda: _build_gemini_client(gemini_model, timeout=timeout),
        ),
        ProviderSpec(
            name="Groq",
            model=groq_model,
            factory=lambda: _build_groq_client(groq_model, timeout=timeout),
        ),
        ProviderSpec(
            name="Ollama",
            model=ollama_model,
            factory=lambda: _build_ollama_client(ollama_model, timeout=timeout),
        ),
    ]


class LLMRouter:
    """Cascading multi-provider LLM router with structured logging."""

    def __init__(
        self,
        providers: Sequence[ProviderSpec] | None = None,
        timeout: float = config.LLM_TIMEOUT_SECONDS,
    ) -> None:
        self._providers = list(providers) if providers is not None else default_provider_chain(timeout=timeout)

    def generate(self, prompt_or_messages: Any) -> RouterResponse:
        """Invoke providers in priority order, returning the first valid response."""
        attempts: list[dict[str, Any]] = []
        last_error: Exception | None = None

        for spec in self._providers:
            t0 = time.perf_counter()
            try:
                client = spec.factory()
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                reason = classify_failure_reason(exc)
                detail = _sanitize_error_detail(exc)
                attempts.append(
                    {
                        "provider": spec.name,
                        "model": spec.model,
                        "status": "failed",
                        "reason": reason,
                        "detail": detail,
                        "latency_ms": latency_ms,
                    }
                )
                last_error = exc
                logger.warning(
                    "LLM client init failed; falling back | provider=%s model=%s reason=%s latency_ms=%.2f error=%s",
                    spec.name,
                    spec.model,
                    reason,
                    latency_ms,
                    detail,
                    extra={
                        "provider": spec.name,
                        "model": spec.model,
                        "reason": reason,
                        "latency_ms": latency_ms,
                    },
                )
                continue

            if client is None:
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                attempts.append(
                    {
                        "provider": spec.name,
                        "model": spec.model,
                        "status": "skipped",
                        "reason": "missing_credentials",
                        "detail": "API key not configured in .env or Streamlit secrets.",
                        "latency_ms": latency_ms,
                    }
                )
                logger.info(
                    "LLM provider skipped; falling back | provider=%s model=%s reason=missing_credentials latency_ms=%.2f",
                    spec.name,
                    spec.model,
                    latency_ms,
                    extra={
                        "provider": spec.name,
                        "model": spec.model,
                        "reason": "missing_credentials",
                        "latency_ms": latency_ms,
                    },
                )
                continue

            try:
                raw_response = client.invoke(prompt_or_messages)
                text = _extract_response_text(raw_response)
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)

                if not text:
                    attempts.append(
                        {
                            "provider": spec.name,
                            "model": spec.model,
                            "status": "failed",
                            "reason": "empty_response",
                            "detail": "Provider returned empty content.",
                            "latency_ms": latency_ms,
                        }
                    )
                    logger.warning(
                        "LLM returned empty response; falling back | provider=%s model=%s reason=empty_response latency_ms=%.2f",
                        spec.name,
                        spec.model,
                        latency_ms,
                        extra={
                            "provider": spec.name,
                            "model": spec.model,
                            "reason": "empty_response",
                            "latency_ms": latency_ms,
                        },
                    )
                    continue

                attempts.append(
                    {
                        "provider": spec.name,
                        "model": spec.model,
                        "status": "success",
                        "reason": "ok",
                        "detail": "Response generated.",
                        "latency_ms": latency_ms,
                    }
                )
                logger.info(
                    "LLM generation succeeded | provider=%s model=%s latency_ms=%.2f",
                    spec.name,
                    spec.model,
                    latency_ms,
                    extra={
                        "provider": spec.name,
                        "model": spec.model,
                        "latency_ms": latency_ms,
                    },
                )
                return RouterResponse(
                    text=text,
                    provider=spec.name,
                    model=spec.model,
                    latency_ms=latency_ms,
                    attempts=attempts,
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                reason = classify_failure_reason(exc)
                detail = _sanitize_error_detail(exc)
                attempts.append(
                    {
                        "provider": spec.name,
                        "model": spec.model,
                        "status": "failed",
                        "reason": reason,
                        "detail": detail,
                        "latency_ms": latency_ms,
                    }
                )
                last_error = exc
                logger.warning(
                    "LLM generation failed; falling back | provider=%s model=%s reason=%s latency_ms=%.2f error=%s",
                    spec.name,
                    spec.model,
                    reason,
                    latency_ms,
                    detail,
                    extra={
                        "provider": spec.name,
                        "model": spec.model,
                        "reason": reason,
                        "latency_ms": latency_ms,
                    },
                )

        logger.error(
            "All LLM providers exhausted | attempts=%s",
            attempts,
            extra={"attempts": attempts},
        )
        raise RuntimeError(
            "All available LLM providers (Gemini, Groq, Ollama) failed to generate a response."
        ) from last_error


def generate_with_fallback(
    prompt_or_messages: Any,
    router: LLMRouter | None = None,
) -> RouterResponse:
    """Convenience function to invoke the default Gemini -> Groq -> Ollama chain."""
    active_router = router or LLMRouter()
    return active_router.generate(prompt_or_messages)
