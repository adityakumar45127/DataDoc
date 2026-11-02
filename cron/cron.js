/**
 * keep-alive cron for DataDoc
 *
 * Pings the deployed Streamlit app every 5 minutes so Streamlit Community
 * Cloud never marks it as inactive and spins it down.
 *
 * Usage:
 *   cd cron
 *   npm install
 *   npm start           # run locally / on a always-on server
 *
 * Deploy options (free, always-on):
 *   - Railway.app       – push this cron/ folder as its own service
 *   - Render.com        – "Background Worker" with `npm start`
 *   - Fly.io            – fly launch inside cron/
 */

import cron from "node-cron";
import fetch from "node-fetch";

// --- Config -----------------------------------------------------------------
// Replace with your actual Streamlit Community Cloud URL
const APP_URL = process.env.APP_URL || "https://your-app-name.streamlit.app";

// Ping every 5 minutes  ?  "*/5 * * * *"
const SCHEDULE = process.env.CRON_SCHEDULE || "*/5 * * * *";

const TIMEOUT_MS = 10_000; // 10 s request timeout
// ----------------------------------------------------------------------------

async function ping() {
  const start = Date.now();
  try {
    const res = await fetch(APP_URL, {
      method: "GET",
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    const elapsed = Date.now() - start;
    console.log(
      `[${new Date().toISOString()}] PING ${APP_URL} ? ${res.status} (${elapsed}ms)`
    );
  } catch (err) {
    console.error(
      `[${new Date().toISOString()}] PING FAILED ${APP_URL} ? ${err.message}`
    );
  }
}

console.log(`[${new Date().toISOString()}] Keep-alive cron starting`);
console.log(`  Target : ${APP_URL}`);
console.log(`  Schedule: ${SCHEDULE}`);

// Fire once immediately on startup so you can verify it works
ping();

// Then run on schedule
cron.schedule(SCHEDULE, ping);
