/* Pyodide offline Web Worker for PL5 Analyzer iOS */
"use strict";

const PYTHON_MODULES = [
  "pl5_fetch_and_analyze.py",
  "pl5_web_app.py",
  "pl5_ml_predictor.py",
  "pl5_recent_patterns.py",
  "pl5_combined_fusion.py",
];

const DATA_FILES = [
  "pl5_history.json",
  "pl5_history.csv",
  "pl5_history_full.json",
  "pl5_history_full.csv",
];

const SCI_PACKAGES = [
  "numpy",
  "scipy",
  "pandas",
  "scikit-learn",
];

const SCI_ENDPOINTS = new Set([
  "/api/ml_predict",
  "/api/recent_patterns",
  "/api/combined_fusion",
]);

let pyodide = null;
let stage1Promise = null;
let stage2Promise = null;
let sciReady = false;
let execQueue = Promise.resolve();
const cancelledIds = new Set();

function postStage(stage, message) {
  self.postMessage({ type: "stage", stage, message });
}

async function fetchTextRequired(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`加载资源失败 ${url}: HTTP ${res.status}`);
  }
  return res.text();
}

async function fetchBytesOptional(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    return null;
  }
  const buf = await res.arrayBuffer();
  return new Uint8Array(buf);
}

async function bootStage1() {
  postStage("python", "正在启动离线 Python 引擎...");
  importScripts("/pyodide/pyodide.js");

  pyodide = await loadPyodide({
    indexURL: "/pyodide/",
  });

  postStage("files", "正在挂载本地分析脚本与历史数据...");
  pyodide.FS.mkdirTree("/pl5_app");
  pyodide.FS.mkdirTree("/pl5_data");

  const pySources = await Promise.all(
    PYTHON_MODULES.map(async (name) => ({
      name,
      text: await fetchTextRequired(`/pl5_python/${name}`),
    }))
  );
  const engineSource = await fetchTextRequired("/ios/ios_engine.py");

  for (const item of pySources) {
    pyodide.FS.writeFile(`/pl5_app/${item.name}`, item.text, { encoding: "utf8" });
  }
  pyodide.FS.writeFile("/pl5_app/ios_engine.py", engineSource, { encoding: "utf8" });

  const dataPayloads = await Promise.all(
    DATA_FILES.map(async (name) => ({
      name,
      bytes: await fetchBytesOptional(`/ios/data/${name}`),
    }))
  );
  for (const item of dataPayloads) {
    if (item.bytes && item.bytes.byteLength > 0) {
      pyodide.FS.writeFile(`/pl5_data/${item.name}`, item.bytes);
    }
  }

  await pyodide.runPythonAsync(`
import sys
if "/pl5_app" not in sys.path:
    sys.path.insert(0, "/pl5_app")
import ios_engine
ios_engine.init_engine("/pl5_data")
`);

  self.postMessage({ type: "stage1_ready" });

  // Kick off Stage 2 scientific library warm-up immediately in background
  stage2Promise = bootStage2();
}

async function bootStage2() {
  try {
    postStage("sci_loading", "后台预热科学计算库 (NumPy / SciPy / Scikit-Learn)...");
    await pyodide.loadPackage(SCI_PACKAGES);
    sciReady = true;
    self.postMessage({ type: "stage2_ready" });
  } catch (err) {
    // Reset cached promise so subsequent compute calls can retry cleanly
    stage2Promise = null;
    const msg = err && err.message ? err.message : String(err);
    self.postMessage({ type: "stage2_error", error: msg });
    throw err;
  }
}

async function persistFilesToSandbox(persistFiles) {
  if (!persistFiles || typeof persistFiles !== "object") {
    return;
  }
  const keys = Object.keys(persistFiles);
  if (keys.length === 0) {
    return;
  }
  const res = await fetch("/ios/data/batch", {
    method: "POST",
    headers: { "Content-Type": "application/json; charset=utf-8" },
    body: JSON.stringify(persistFiles),
  });
  if (!res.ok) {
    const errText = (await res.text()).trim();
    throw new Error(`本地事务持久化失败: HTTP ${res.status} ${errText}`);
  }
}

async function executeApiCall({ id, method, path, bodyText }) {
  if (cancelledIds.has(id)) {
    cancelledIds.delete(id);
    return { cancelled: true };
  }

  await stage1Promise;
  if (cancelledIds.has(id)) {
    cancelledIds.delete(id);
    return { cancelled: true };
  }

  const cleanPath = String(path || "").split("?")[0];

  if (SCI_ENDPOINTS.has(cleanPath)) {
    if (!sciReady) {
      if (!stage2Promise) {
        stage2Promise = bootStage2();
      }
      await stage2Promise;
    }
  }

  if (cancelledIds.has(id)) {
    cancelledIds.delete(id);
    return { cancelled: true };
  }

  // Notify bridge that warmup & queue wait are over and compute timer should start now
  self.postMessage({ type: "api_started", id });

  let upstreamBytes = null;
  let upstreamError = null;
  if (method === "POST" && cleanPath === "/api/refresh") {
    try {
      const res = await fetch("/ios/fetch-upstream", { cache: "no-store" });
      if (!res.ok) {
        const errText = (await res.text()).trim();
        upstreamError = errText || `HTTP ${res.status}`;
      } else {
        const buf = await res.arrayBuffer();
        upstreamBytes = new Uint8Array(buf);
      }
    } catch (err) {
      upstreamError = err && err.message ? err.message : String(err);
    }
  }

  const globals = pyodide.globals;
  globals.set("_ios_req_method", method);
  globals.set("_ios_req_path", cleanPath);
  globals.set("_ios_req_body", bodyText || "{}");
  globals.set("_ios_req_xml", upstreamBytes ?? undefined);
  globals.set("_ios_req_err", upstreamError ?? undefined);

  let rawJson;
  try {
    rawJson = pyodide.runPython(`
import ios_engine
ios_engine.handle_request_json(
    _ios_req_method,
    _ios_req_path,
    _ios_req_body,
    _ios_req_xml,
    _ios_req_err,
)
`);
  } finally {
    globals.delete("_ios_req_method");
    globals.delete("_ios_req_path");
    globals.delete("_ios_req_body");
    globals.delete("_ios_req_xml");
    globals.delete("_ios_req_err");
  }

  const parsed = JSON.parse(rawJson);
  if (parsed.persist_files && Object.keys(parsed.persist_files).length > 0) {
    try {
      await persistFilesToSandbox(parsed.persist_files);
    } catch (persistErr) {
      const warnMsg = persistErr && persistErr.message ? persistErr.message : String(persistErr);
      parsed.payload = parsed.payload || {};
      parsed.payload.fallback = true;
      parsed.payload.warning = parsed.payload.warning
        ? `${parsed.payload.warning}；${warnMsg}`
        : `数据已刷新但写入沙盒失败（下次启动将回退旧缓存）：${warnMsg}`;
    }
  }

  return {
    cancelled: false,
    status: parsed.status || 200,
    payload: parsed.payload || {},
  };
}

stage1Promise = bootStage1().catch((err) => {
  const detail = err && err.message ? err.message : String(err);
  self.postMessage({ type: "fatal", error: detail });
  throw err;
});

self.onmessage = (event) => {
  const msg = event.data || {};
  if (msg.type === "cancel") {
    if (msg.id != null) {
      cancelledIds.add(msg.id);
    }
    return;
  }
  if (msg.type !== "api") {
    return;
  }
  const { id, method, path, bodyText } = msg;
  execQueue = execQueue
    .then(() => executeApiCall({ id, method, path, bodyText }))
    .then((result) => {
      if (result && result.cancelled) {
        return;
      }
      self.postMessage({ type: "api_result", id, ok: true, result });
    })
    .catch((err) => {
      if (cancelledIds.has(id)) {
        cancelledIds.delete(id);
        return;
      }
      const detail = err && err.message ? err.message : String(err);
      self.postMessage({
        type: "api_result",
        id,
        ok: false,
        result: { status: 500, payload: { error: detail } },
      });
    });
};
