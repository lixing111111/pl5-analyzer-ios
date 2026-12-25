#!/usr/bin/env node
/**
 * Real offline Pyodide + iPhone Air (420x912 @3x) Chrome CDP End-to-End Test.
 * Uses zero third-party npm packages (Node v24 native WebSocket + fetch).
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

function startHarness() {
  return new Promise((resolve, reject) => {
    const proc = spawn("python3", [path.join(__dirname, "e2e_harness_server.py")], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    const rl = readline.createInterface({ input: proc.stdout });
    rl.once("line", (line) => {
      try {
        const info = JSON.parse(line);
        resolve({ proc, ...info });
      } catch (err) {
        reject(new Error(`Invalid harness output: ${line}`));
      }
    });
    proc.stderr.on("data", (d) => process.stderr.write(`[harness] ${d}`));
    proc.once("exit", (code) => {
      if (code && code !== 0) reject(new Error(`Harness exited early with ${code}`));
    });
  });
}

function startChrome(userDataDir) {
  return new Promise((resolve, reject) => {
    const proc = spawn(
      CHROME_BIN,
      [
        "--headless=new",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-gpu",
        `--user-data-dir=${userDataDir}`,
        "about:blank",
      ],
      { stdio: ["ignore", "pipe", "pipe"] }
    );
    let stderrBuf = "";
    const onData = (chunk) => {
      stderrBuf += chunk.toString("utf8");
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/devtools\/browser\/[^\s]+)/);
      if (m) {
        proc.stderr.off("data", onData);
        resolve({ proc, browserWsUrl: m[1] });
      }
    };
    proc.stderr.on("data", onData);
    proc.once("exit", (code) => reject(new Error(`Chrome exited early (${code}): ${stderrBuf}`)));
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
    this.ready = new Promise((resolve, reject) => {
      this.ws.addEventListener("open", () => resolve());
      this.ws.addEventListener("error", (e) => reject(e));
    });
    this.ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        const cbs = this.listeners.get(msg.method) || [];
        for (const cb of cbs) cb(msg.params);
      }
    });
  }

  on(method, cb) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(cb);
  }

  async send(method, params = {}) {
    await this.ready;
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalAsync(expression) {
    const res = await this.send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(
        `JS exception: ${res.exceptionDetails.text} ${res.exceptionDetails.exception?.description || ""}`
      );
    }
    return res.result?.value;
  }

  close() {
    try {
      this.ws.close();
    } catch (_) {}
  }
}

async function run() {
  const harness = await startHarness();
  const baseUrl = `http://127.0.0.1:${harness.port}`;
  const tmpProfile = fs.mkdtempSync(path.join(os.tmpdir(), "pl5_chrome_e2e_"));
  let chrome = null;
  let cdp = null;

  try {
    chrome = await startChrome(tmpProfile);
    const portMatch = chrome.browserWsUrl.match(/:(\d+)\//);
    const debugPort = portMatch[1];
    const pages = await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json();
    const pageTarget = pages.find((t) => t.type === "page");
    assert(pageTarget && pageTarget.webSocketDebuggerUrl, "No page target found");

    cdp = new CDPClient(pageTarget.webSocketDebuggerUrl);
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Network.enable");

    // Emulate iPhone Air (420x912 @3x)
    await cdp.send("Emulation.setDeviceMetricsOverride", {
      width: 420,
      height: 912,
      deviceScaleFactor: 3,
      mobile: true,
    });

    // Block all external network access to prove 100% offline Pyodide execution
    await cdp.send("Network.setBlockedURLs", {
      urls: ["https://*", "http://cdn.*", "https://cdn.*"],
    });

    const consoleErrors = [];
    cdp.on("Runtime.consoleAPICalled", (p) => {
      const txt = (p.args || []).map((a) => a.value ?? a.description ?? "").join(" ");
      if (p.type === "error" || p.type === "warning") {
        console.log(`[chrome ${p.type}] ${txt}`);
      }
    });
    cdp.on("Network.loadingFailed", (p) => {
      console.log(`[net fail] ${p.errorText} ${p.blockedReason || ""}`);
    });
    cdp.on("Runtime.exceptionThrown", (p) => {
      consoleErrors.push(p.exceptionDetails?.text || "Runtime exception");
      console.log(`[chrome exception]`, JSON.stringify(p.exceptionDetails));
    });

    const t0 = Date.now();
    await cdp.send("Page.navigate", { url: `${baseUrl}/` });

    // 1. Wait for Stage 1 boot + dashboard data rendered
    const stage1 = await cdp.evalAsync(`(async () => {
      const deadline = Date.now() + 30000;
      while (Date.now() < deadline) {
        const meta = document.getElementById("meta")?.textContent || "";
        const st = window.iOSBridge?.getEngineState?.();
        if (st && st.lastError) {
          throw new Error("Engine error: " + st.lastError);
        }
        if (st && st.stage1Ready && meta.includes("26342")) {
          return { meta, state: st };
        }
        const errText = document.getElementById("data-error")?.textContent || "";
        if (errText && document.getElementById("data-error")?.style?.display !== "none") {
          throw new Error("Dashboard data-error: " + errText);
        }
        await new Promise((r) => setTimeout(r, 150));
      }
      throw new Error("Timed out waiting for Stage 1; meta=" + (document.getElementById("meta")?.textContent || "") + " state=" + JSON.stringify(window.iOSBridge?.getEngineState?.()));
    })()`);
    console.log(`[PASS 1] Stage 1 boot & dashboard render in ${((Date.now() - t0) / 1000).toFixed(2)}s`);

    // 2. Verify iPhone Air 420x912 layout & UI rules
    const layout = await cdp.evalAsync(`(() => {
      const shutdown = document.getElementById("shutdown-btn");
      const select = document.querySelector("select");
      return {
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        shutdownDisplay: shutdown ? getComputedStyle(shutdown).display : "missing",
        selectFontSize: select ? parseFloat(getComputedStyle(select).fontSize) : 0,
        hasIOSClass: document.body.classList.contains("ios-app"),
      };
    })()`);
    assert(layout.hasIOSClass, "body.ios-app missing");
    assert.equal(layout.shutdownDisplay, "none", "#shutdown-btn must be hidden on iOS");
    assert(layout.scrollWidth <= 420, `Horizontal overflow detected: scrollWidth=${layout.scrollWidth} > 420`);
    assert(layout.selectFontSize >= 16, `select font-size must be >= 16px, got ${layout.selectFontSize}`);
    console.log(`[PASS 2] iPhone Air 420x912 layout verified:`, layout);

    // 3. Wait for auto-triggered initial recent_patterns + combined_fusion (proves Stage 2 seamless await), then test explicit /api/recent_patterns + 429 concurrency guard
    await cdp.evalAsync(`(async () => {
      const deadline = Date.now() + 90000;
      while (Date.now() < deadline) {
        const st = window.iOSBridge?.getEngineState?.();
        if (st && st.stage2Ready && !st.inFlightLocks.pattern && !st.inFlightLocks.fusion) {
          return true;
        }
        await new Promise((r) => setTimeout(r, 250));
      }
      throw new Error("Timed out waiting for Stage 2 + initial auto scans: " + JSON.stringify(window.iOSBridge?.getEngineState?.()));
    })()`);

    const rpAndBusy = await cdp.evalAsync(`(async () => {
      const p1 = fetch("/api/recent_patterns", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window: 20, horizon: 3, backtest_draws: 60, include_oos_backtest: true }),
      });
      const p2 = fetch("/api/recent_patterns", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window: 20, horizon: 3, backtest_draws: 60 }),
      });
      const [r1, r2] = await Promise.all([p1, p2]);
      return {
        s1: r1.status,
        j1Keys: Object.keys(await r1.json()),
        s2: r2.status,
        j2: await r2.json(),
        beacon: document.getElementById("sys-beacon-text")?.textContent,
      };
    })()`);
    assert.equal(rpAndBusy.s1, 200, "recent_patterns must succeed after Stage 2 warmup");
    assert(rpAndBusy.j1Keys.includes("active_rules"), "missing active_rules");
    assert.equal(rpAndBusy.s2, 429, "duplicate concurrent recent_patterns must return 429");
    console.log(`[PASS 3] Stage 2 warmup + /api/recent_patterns + 429 lock verified (beacon=${rpAndBusy.beacon})`);

    // 4. Call /api/combined_fusion
    const cf = await cdp.evalAsync(`(async () => {
      const res = await fetch("/api/combined_fusion", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window: 20, horizon: 3, gamma: 1.0, backtest_draws: 60 }),
      });
      const data = await res.json();
      return { status: res.status, keys: Object.keys(data), elapsed: data.elapsed_seconds };
    })()`);
    assert.equal(cf.status, 200, "combined_fusion failed");
    assert(cf.keys.includes("pillar_matrix"), "missing pillar_matrix");
    console.log(`[PASS 4] /api/combined_fusion verified (${cf.elapsed}s)`);

    // 5. Call /api/ml_predict (local 90-draw + full-history with backtest)
    const ml = await cdp.evalAsync(`(async () => {
      const rLocal = await fetch("/api/ml_predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ full_history: false, train_window: 90, include_backtest: false }),
      });
      const dLocal = await rLocal.json();

      const rFull = await fetch("/api/ml_predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ full_history: true, include_backtest: true, backtest_draws: 15 }),
      });
      const dFull = await rFull.json();
      return {
        localStatus: rLocal.status,
        localFront4: dLocal.predicted_front4,
        fullStatus: rFull.status,
        fullSamples: dFull.train_samples,
        fullFront4: dFull.predicted_front4,
      };
    })()`);
    assert.equal(ml.localStatus, 200, "local ML failed");
    assert.equal(ml.localFront4.length, 4);
    assert.equal(ml.fullStatus, 200, "full ML failed");
    assert(ml.fullSamples >= 7800, `Expected full_history samples >= 7800, got ${ml.fullSamples}`);
    console.log(`[PASS 5] /api/ml_predict local + full (${ml.fullSamples} draws) verified`);

    // 6. Test /api/refresh online merge into all 4 sandbox files
    const refreshOk = await cdp.evalAsync(`(async () => {
      const res = await fetch("/api/refresh", { method: "POST" });
      return { status: res.status, data: await res.json() };
    })()`);
    assert.equal(refreshOk.status, 200);
    assert.equal(refreshOk.data.fallback, false);
    assert.equal(refreshOk.data.latest.issue, "26355");
    const sandboxAfterOnline = await (await fetch(`${baseUrl}/__harness/sandbox`)).json();
    assert.equal(sandboxAfterOnline.latest_90, "26355");
    assert.equal(sandboxAfterOnline.latest_full, "26355");
    assert(sandboxAfterOnline.full_count >= 7815, `Unexpected full_count ${sandboxAfterOnline.full_count}`);
    console.log(`[PASS 6] /api/refresh online merge & 4-file sandbox persistence verified:`, sandboxAfterOnline);

    // 7. Test /api/refresh offline fallback does not corrupt sandbox
    await fetch(`${baseUrl}/__harness/mode`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "offline" }),
    });
    const refreshOffline = await cdp.evalAsync(`(async () => {
      const res = await fetch("/api/refresh", { method: "POST" });
      return { status: res.status, data: await res.json() };
    })()`);
    assert.equal(refreshOffline.status, 200);
    assert.equal(refreshOffline.data.fallback, true);
    assert.equal(refreshOffline.data.latest.issue, "26355");
    console.log(`[PASS 7] /api/refresh offline fallback verified`);

    // 8. Test AbortController cancellation releases lock cleanly (no spurious 429 on immediate re-request)
    const abortCheck = await cdp.evalAsync(`(async () => {
      const ac = new AbortController();
      const pAborted = fetch("/api/recent_patterns", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window: 20, horizon: 3, backtest_draws: 60 }),
        signal: ac.signal,
      });
      ac.abort();
      let abortedName = null;
      try {
        await pAborted;
      } catch (e) {
        abortedName = e && e.name ? e.name : String(e);
      }
      const rNext = await fetch("/api/recent_patterns", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ window: 15, horizon: 2, backtest_draws: 50 }),
      });
      return { abortedName, nextStatus: rNext.status };
    })()`);
    assert.equal(abortCheck.abortedName, "AbortError", `Expected AbortError, got ${abortCheck.abortedName}`);
    assert.equal(abortCheck.nextStatus, 200, `Expected immediate retry after abort to return 200, got ${abortCheck.nextStatus}`);
    console.log(`[PASS 8] AbortController cancellation & immediate re-request verified`);

    // 9. Test timeout worker termination + automatic recovery
    const timeoutAndRecover = await cdp.evalAsync(`(async () => {
      const rTimeout = await fetch("/api/ml_predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ full_history: true, include_backtest: true, backtest_draws: 40, timeout_seconds: 1 }),
      });
      const dTimeout = await rTimeout.json();
      const rRecover = await fetch("/api/data");
      const dRecover = await rRecover.json();
      return {
        tStatus: rTimeout.status,
        tFlag: dTimeout.timeout,
        rStatus: rRecover.status,
        rLatest: dRecover.latest?.issue,
      };
    })()`);
    assert.equal(timeoutAndRecover.tStatus, 504, "Expected HTTP 504 on timeout");
    assert.equal(timeoutAndRecover.tFlag, true, "Expected timeout: true");
    assert.equal(timeoutAndRecover.rStatus, 200, "Worker auto-recovery GET /api/data failed");
    assert.equal(timeoutAndRecover.rLatest, "26355", "Recovered worker must read persisted sandbox data");
    console.log(`[PASS 9] Timeout 504 + Worker terminate & recovery verified`);

    assert.equal(consoleErrors.length, 0, `Unexpected runtime exceptions: ${consoleErrors.join("; ")}`);
    console.log("ALL 9 OFFLINE PYODIDE + IPHONE AIR E2E CHECKS PASSED!");
  } finally {
    if (cdp) cdp.close();
    if (chrome) chrome.proc.kill("SIGKILL");
    harness.proc.kill("SIGTERM");
    fs.rmSync(tmpProfile, { recursive: true, force: true });
  }
}

run().catch((err) => {
  console.error("E2E FAILED:", err);
  process.exit(1);
});
