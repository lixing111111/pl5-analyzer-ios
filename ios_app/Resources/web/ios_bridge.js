/* PL5 Analyzer iOS Frontend Fetch Interceptor & Native Bridge */
(function () {
  "use strict";

  const ORIGINAL_FETCH = window.fetch.bind(window);
  const API_PREFIX = "/api/";
  const WARMUP_SAFETY_TIMEOUT_MS = 120000;
  const BUSY_ERRORS = {
    ml: "当前已有预测/回测任务在执行，请等待当前任务完成后再试。",
    pattern: "当前已有近期规律扫描任务在执行，请稍后再试。",
    fusion: "当前已有全栈融合计算任务在执行，请稍后再试。",
  };

  let worker = null;
  let nextReqId = 1;
  let stage1Ready = false;
  let stage2Ready = false;
  let lastError = null;
  let notifiedNativeReady = false;
  const pending = new Map();
  const inFlightLocks = { ml: false, pattern: false, fusion: false };

  function makeAbortError() {
    try {
      return new DOMException("The operation was aborted.", "AbortError");
    } catch (_) {
      const err = new Error("The operation was aborted.");
      err.name = "AbortError";
      return err;
    }
  }

  function postNative(payload) {
    try {
      if (
        window.webkit &&
        window.webkit.messageHandlers &&
        window.webkit.messageHandlers.iosBridge
      ) {
        window.webkit.messageHandlers.iosBridge.postMessage(payload);
      }
    } catch (_) {
      // Safe no-op in desktop browser test harness
    }
  }

  function updateBeaconText(text, isOnline) {
    const el = document.getElementById("sys-beacon-text");
    if (el) {
      el.textContent = text;
    }
    const beacon = document.getElementById("sys-beacon");
    if (beacon) {
      beacon.classList.toggle("online", Boolean(isOnline));
    }
  }

  function cleanupEntry(id) {
    const entry = pending.get(id);
    if (!entry) return null;
    pending.delete(id);
    if (entry.timer) clearTimeout(entry.timer);
    if (entry.warmupTimer) clearTimeout(entry.warmupTimer);
    if (entry.signal && entry.onAbort) {
      entry.signal.removeEventListener("abort", entry.onAbort);
    }
    if (entry.lockKey) {
      inFlightLocks[entry.lockKey] = false;
    }
    return entry;
  }

  function startComputeTimer(id) {
    const entry = pending.get(id);
    if (!entry || entry.timer) return;
    if (entry.warmupTimer) {
      clearTimeout(entry.warmupTimer);
      entry.warmupTimer = null;
    }
    entry.timer = setTimeout(() => {
      const expired = cleanupEntry(id);
      if (!expired) return;
      const secs = Math.round(expired.timeoutMs / 1000);
      failAllPending("前序任务超时，引擎正在重置，请重试。");
      spawnWorker();
      expired.resolve(
        makeJsonResponse(504, {
          error: `计算任务超时（超过 ${secs} 秒），已安全中止并重置离线引擎。建议缩小训练窗口、减少回测期数或选择「仅预测」。`,
          timeout: true,
        })
      );
    }, entry.timeoutMs);
  }

  function spawnWorker() {
    if (worker) {
      try {
        worker.terminate();
      } catch (_) {}
    }
    stage1Ready = false;
    stage2Ready = false;
    lastError = null;

    worker = new Worker("/ios/pyodide_worker.js");
    worker.onmessage = (event) => {
      const msg = event.data || {};
      if (msg.type === "stage") {
        postNative({ type: "stage", stage: msg.stage, message: msg.message });
        if (msg.stage === "sci_loading") {
          updateBeaconText("引擎预热中...", true);
        }
        return;
      }
      if (msg.type === "stage1_ready") {
        stage1Ready = true;
        updateBeaconText("引擎预热中...", true);
        if (!notifiedNativeReady) {
          notifiedNativeReady = true;
          postNative({ type: "ready" });
        }
        return;
      }
      if (msg.type === "stage2_ready") {
        stage2Ready = true;
        updateBeaconText("离线就绪", true);
        postNative({ type: "sci_ready" });
        return;
      }
      if (msg.type === "stage2_error") {
        lastError = msg.error || "科学计算库加载失败";
        updateBeaconText("引擎异常", false);
        postNative({ type: "stage", stage: "sci_error", message: lastError });
        return;
      }
      if (msg.type === "fatal") {
        lastError = msg.error || "离线 Python 引擎启动失败";
        updateBeaconText("引擎异常", false);
        postNative({ type: "error", detail: lastError });
        failAllPending(lastError);
        return;
      }
      if (msg.type === "api_started") {
        startComputeTimer(msg.id);
        return;
      }
      if (msg.type === "api_result") {
        const entry = cleanupEntry(msg.id);
        if (!entry) return;
        entry.resolve(makeJsonResponse(msg.result.status || 200, msg.result.payload || {}));
      }
    };

    worker.onerror = (err) => {
      const detail = (err && err.message) || "离线 Python Worker 发生未捕获异常";
      lastError = detail;
      postNative({ type: "error", detail });
      failAllPending(detail);
    };
  }

  function failAllPending(reason) {
    const ids = Array.from(pending.keys());
    for (const id of ids) {
      const entry = cleanupEntry(id);
      if (entry) {
        entry.resolve(makeJsonResponse(500, { error: reason }));
      }
    }
  }

  function makeJsonResponse(status, payload) {
    return new Response(JSON.stringify(payload), {
      status,
      headers: { "Content-Type": "application/json; charset=utf-8" },
    });
  }

  function parseTargetPath(input) {
    try {
      const rawUrl = typeof input === "string" ? input : input && input.url ? input.url : "";
      const parsed = new URL(rawUrl, window.location.origin);
      if (parsed.origin !== window.location.origin) {
        return null;
      }
      if (!parsed.pathname.startsWith(API_PREFIX)) {
        return null;
      }
      return parsed.pathname;
    } catch (_) {
      return null;
    }
  }

  function resolveLockKey(pathname) {
    if (pathname === "/api/ml_predict") return "ml";
    if (pathname === "/api/recent_patterns") return "pattern";
    if (pathname === "/api/combined_fusion") return "fusion";
    return null;
  }

  function resolveTimeoutMs(pathname, bodyText) {
    let params = {};
    try {
      params = bodyText ? JSON.parse(bodyText) : {};
    } catch (_) {
      params = {};
    }
    if (pathname === "/api/ml_predict") {
      if (params && typeof params.timeout_seconds === "number" && params.timeout_seconds > 0) {
        return Math.max(1000, Math.min(300000, params.timeout_seconds * 1000));
      }
      return params && params.full_history ? 180000 : 90000;
    }
    if (pathname === "/api/recent_patterns") {
      if (params && typeof params.timeout_seconds === "number" && params.timeout_seconds > 0) {
        return Math.max(1000, Math.min(300000, params.timeout_seconds * 1000));
      }
      return 60000;
    }
    if (pathname === "/api/combined_fusion") {
      if (params && typeof params.timeout_seconds === "number" && params.timeout_seconds > 0) {
        return Math.max(1000, Math.min(300000, params.timeout_seconds * 1000));
      }
      return 60000;
    }
    if (pathname === "/api/refresh") {
      return 45000;
    }
    return 30000;
  }

  function dispatchToWorker(method, pathname, bodyText, signal) {
    if (signal && signal.aborted) {
      return Promise.reject(makeAbortError());
    }

    const lockKey = resolveLockKey(pathname);
    if (lockKey && inFlightLocks[lockKey]) {
      return Promise.resolve(makeJsonResponse(429, { error: BUSY_ERRORS[lockKey] }));
    }
    if (lockKey) {
      inFlightLocks[lockKey] = true;
    }
    if (!worker) {
      spawnWorker();
    }

    const id = nextReqId++;
    const timeoutMs = resolveTimeoutMs(pathname, bodyText);

    return new Promise((resolve, reject) => {
      const entry = {
        resolve,
        reject,
        lockKey,
        timeoutMs,
        timer: null,
        warmupTimer: null,
        signal: signal || null,
        onAbort: null,
      };

      // Generous safety cap while waiting for Stage 2 warmup or earlier queued tasks
      entry.warmupTimer = setTimeout(() => {
        const expired = cleanupEntry(id);
        if (!expired) return;
        failAllPending("离线引擎等待超时，正在重置，请重试。");
        spawnWorker();
        expired.resolve(
          makeJsonResponse(504, {
            error: "离线引擎预热或排队超时，已自动重置引擎，请重试。",
            timeout: true,
          })
        );
      }, WARMUP_SAFETY_TIMEOUT_MS + timeoutMs);

      if (signal) {
        entry.onAbort = () => {
          const cancelled = cleanupEntry(id);
          if (!cancelled) return;
          if (worker) {
            worker.postMessage({ type: "cancel", id });
          }
          cancelled.reject(makeAbortError());
        };
        signal.addEventListener("abort", entry.onAbort, { once: true });
      }

      pending.set(id, entry);
      worker.postMessage({ type: "api", id, method, path: pathname, bodyText });
    });
  }

  window.fetch = function interceptedFetch(input, init) {
    const pathname = parseTargetPath(input);
    if (!pathname) {
      return ORIGINAL_FETCH(input, init);
    }
    const method = (
      (init && init.method) ||
      (typeof input !== "string" && input && input.method) ||
      "GET"
    ).toUpperCase();

    let bodyText = "{}";
    if (init && typeof init.body === "string") {
      bodyText = init.body;
    } else if (init && init.body != null) {
      try {
        bodyText = String(init.body);
      } catch (_) {
        bodyText = "{}";
      }
    }

    const signal = (init && init.signal) || (typeof input !== "string" && input && input.signal) || null;
    return dispatchToWorker(method, pathname, bodyText, signal);
  };

  window.iOSBridge = {
    isIOSApp: () => true,
    haptic: (style) => postNative({ type: "haptic", style: style || "light" }),
    getEngineState: () => ({
      stage1Ready,
      stage2Ready,
      lastError,
      inFlightLocks: { ...inFlightLocks },
    }),
    restartEngine: () => {
      failAllPending("离线引擎已手动重置，请重新发起请求。");
      spawnWorker();
    },
  };

  function setupIOSUIHooks() {
    if (document.body) {
      document.body.classList.add("ios-app");
    }
    const shutdownBtn = document.getElementById("shutdown-btn");
    if (shutdownBtn) {
      shutdownBtn.style.display = "none";
    }
    if (stage2Ready) {
      updateBeaconText("离线就绪", true);
    } else if (stage1Ready) {
      updateBeaconText("引擎预热中...", true);
    }

    document.addEventListener(
      "click",
      (ev) => {
        const target = ev.target && ev.target.closest
          ? ev.target.closest("button, .main-tab, .jump-btn")
          : null;
        if (target) {
          window.iOSBridge.haptic("light");
        }
      },
      { passive: true }
    );
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", setupIOSUIHooks, { once: true });
  } else {
    setupIOSUIHooks();
  }

  spawnWorker();
})();
