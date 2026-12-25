# PL5 Analyzer iPhone Air Offline iOS App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package `/Users/lixing/Desktop/wodshi` into a standalone, offline-capable iOS app (`.ipa`) adapted for iPhone Air (`420×912 pt @3x`, Dynamic Island, free Apple ID self-signing) and deliver the built unsigned `.ipa` to `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`.

**Architecture:** A lightweight native Swift/UIKit iOS shell (`ios_app/`) runs a loopback `Network.framework` (`NWListener`) HTTP server on `127.0.0.1` serving the dashboard HTML, an offline pruned Pyodide `v0.29.5` WebAssembly runtime (`numpy`, `scipy`, `scikit-learn`, `pandas`), the 5 root `pl5_*.py` modules, atomic sandbox data endpoints (`Application Support/pl5_data/`), and a native `URLSession` proxy for `kaijiang.500.com`. Inside `WKWebView`, `ios_bridge.js` intercepts `/api/*` requests and routes them to a dedicated Pyodide Web Worker (`pyodide_worker.js` + `ios_engine.py`) with two-stage boot, concurrency locks, timeout worker termination/recovery, and full-history refresh merging. A strict allowlist git repo + GitHub Actions `macos-15` workflow compiles the unsigned `.ipa` without requiring local Xcode.

**Tech Stack:** Swift 5.9+ (UIKit, WebKit, Network.framework), XcodeGen (`project.yml`), Pyodide `v0.29.5` (Python 3.13.2 WASM, `numpy 2.2.5`, `scipy 1.14.1`, `scikit-learn 1.7.0`, `pandas 2.3.3`), JavaScript (Web Worker + Fetch interceptor), Python 3 (`pytest`, Headless Chrome CDP verification), GitHub Actions (`macos-15`), `gh` CLI.

**Spec:** `/Users/lixing/Desktop/wodshi/docs/superpowers/specs/2026-12-26-iphone-air-ios-app-design.md`

## Global Constraints

- Minimum iOS deployment target: **iOS 17.0** (arm64, iPhone family).
- App identity: Bundle ID `com.wodshi.pl5analyzer`, Display Name `排列五分析`, Version `1.0.1`, Build `1`.
- Brand dark theme: background `#070D1A`, card `#0F1A2E`, border `#1E2E4A`, cyan `#22D3EE`, gold `#F59E0B`, text `#E6EDF7`, status bar `.lightContent`.
- iPhone Air viewport & safe area: `420 × 912 pt @3x`, top Dynamic Island inset `62 pt`, bottom Home Indicator inset `34 pt`, no horizontal overflow, `#shutdown-btn` hidden on iOS, `<select>` font-size `>= 16px` to prevent iOS focus zoom.
- Zero modifications to existing desktop/Android ML algorithms or breaking changes to `android_app/` or root `pl5_*.py` desktop behavior.
- Strict allowlist `.gitignore` at `/Users/lixing/Desktop/wodshi`: NEVER track or upload `android_app/keystore/`, `keystore.properties`, `.venv/`, `_backup_20261215/`, `dist/`, `audit/`, `experiments/`, or `ios_app/Resources/pyodide/`.
- GitHub repo: private repo `lixing111111/pl5-analyzer-ios`; unsigned `.ipa` downloaded to `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`.

## Review Focus

1. **Corrupted or partial XML from `kaijiang.500.com` (or complete offline airplane mode) during `/api/refresh`:** Must NOT overwrite or corrupt existing sandbox `pl5_history*.json/csv`; must cleanly return HTTP 200 with `fallback: true`, localized Chinese `warning`, and cached summary payload. (Pinned in Task 3 & Task 5)
2. **User taps ML/Pattern/Fusion BEFORE Stage 2 Pyodide scientific packages finish preloading:** Worker must await the in-flight Stage 2 package preload promise seamlessly and execute the request rather than throwing `ModuleNotFoundError` or dropping the click. (Pinned in Task 4 & Task 5)
3. **Concurrent duplicate clicks and long-running computation timeout:** Second overlapping request to the same heavy endpoint returns HTTP 429 with original Chinese message; timeout terminates the Web Worker cleanly, returns HTTP 504 `{error, timeout: true}`, and auto-restarts a clean Worker so subsequent requests succeed. (Pinned in Task 4 & Task 5)
4. **Full-history merge deduplication & ordering across seed (`26334`) and fresh draws (`26342+`):** `/api/refresh` must merge new draws into `pl5_history_full.json/csv` without duplicating existing issues or losing older draws, keeping descending `(opentime, issue)` order and persisting all 4 files atomically. (Pinned in Task 3 & Task 5)
5. **Sensitive file leakage in git index before pushing to GitHub:** Allowlist `.gitignore` must guarantee `git ls-files` contains zero keystore, `.venv`, backup, or large Pyodide WASM binaries before any commit or push. (Pinned in Task 1 & Task 7)

---

### Task 1: Strict Allowlist Git Setup, Asset Sync Script & App Icon Generator

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/.gitignore`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/scripts/sync_pl5_assets.sh`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/scripts/generate_app_icon.py`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/tests/test_asset_sync.py`
- Generated (gitignored under `ios_app/Resources/pl5_python/`, `ios_app/Resources/pl5_data/`, `ios_app/Resources/web/index.html`; committed icon under `ios_app/PL5Analyzer/Assets.xcassets/AppIcon.appiconset/`):
  - `ios_app/PL5Analyzer/Assets.xcassets/Contents.json`
  - `ios_app/PL5Analyzer/Assets.xcassets/AppIcon.appiconset/Contents.json`
  - `ios_app/PL5Analyzer/Assets.xcassets/AppIcon.appiconset/AppIcon-1024.png`

**Interfaces:**
- Consumes: Root `pl5_web_app.py`, `pl5_fetch_and_analyze.py`, `pl5_ml_predictor.py`, `pl5_recent_patterns.py`, `pl5_combined_fusion.py`, and `pl5_history{,_full}.{json,csv}`.
- Produces:
  - `sync_pl5_assets.sh` CLI (runnable from any cwd, exits 0): populates `ios_app/Resources/pl5_python/` (5 `.py` files), `ios_app/Resources/pl5_data/` (4 seed files), and `ios_app/Resources/web/index.html` (extracted from `pl5_web_app.HTML_PAGE` with `<link rel="stylesheet" href="/ios/ios_styles.css" />` in `<head>` and `<script src="/ios/ios_bridge.js"></script>` inserted immediately before the first `<script>` tag, plus `class="ios-app"` on `<body>`).
  - `generate_app_icon.py` CLI: writes valid 1024×1024 opaque RGB PNG matching `android_app`'s `#070D1A` + `#22D3EE` / `#F59E0B` chart motif and valid Xcode Asset Catalog JSONs.

- [ ] **Step 1: Write failing tests in `ios_app/tests/test_asset_sync.py`**

```python
def test_gitignore_blocks_sensitive_and_generated_paths():
    # Verifies .gitignore uses allowlist pattern and ignores android_app/keystore,
    # keystore.properties, .venv, _backup_20261215, dist, ios_app/Resources/pyodide

def test_sync_pl5_assets_copies_sources_seeds_and_injects_ios_hooks():
    # Runs sync_pl5_assets.sh and asserts:
    # - 5 pl5_*.py exist in ios_app/Resources/pl5_python/
    # - 4 pl5_history*.json/csv exist in ios_app/Resources/pl5_data/
    # - ios_app/Resources/web/index.html exists, contains '/ios/ios_styles.css',
    #   '/ios/ios_bridge.js' before main inline <script>, and 'class="ios-app"'

def test_generate_app_icon_creates_1024_png_and_xcassets():
    # Runs generate_app_icon.py and verifies PNG signature, 1024x1024 dimensions,
    # and valid Assets.xcassets/AppIcon.appiconset/Contents.json
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/Users/lixing/Desktop/wodshi/.venv/bin/python -m pytest /Users/lixing/Desktop/wodshi/ios_app/tests/test_asset_sync.py -v` (or system `python3 -m unittest` if pytest not installed in `.venv` — check first and install/use stdlib `unittest` so tests run with zero extra deps).
Expected: FAIL because `.gitignore`, `sync_pl5_assets.sh`, and `generate_app_icon.py` do not exist yet.

- [ ] **Step 3: Create allowlist `.gitignore`, `sync_pl5_assets.sh`, and `generate_app_icon.py`**

Implement:
- `/Users/lixing/Desktop/wodshi/.gitignore`: starts with `*`, allows `!.gitignore`, `!pl5_*.py`, `!pl5_history.json`, `!pl5_history.csv`, `!pl5_history_full.json`, `!pl5_history_full.csv`, `!.github/`, `!.github/**`, `!docs/`, `!docs/superpowers/`, `!docs/superpowers/**`, `!ios_app/`, `!ios_app/**`, and explicitly re-ignores `ios_app/Resources/pyodide/`, `ios_app/Resources/pl5_python/`, `ios_app/Resources/pl5_data/`, `ios_app/Resources/web/index.html`, `ios_app/PL5Analyzer.xcodeproj/`, `ios_app/build/`, `**/.DS_Store`, `**/__pycache__/`, `**/*.pyc`.
- Initialize git repo at `/Users/lixing/Desktop/wodshi` (`git init -b main`).
- `ios_app/scripts/sync_pl5_assets.sh`: bash strict mode (`set -euo pipefail`), resolves repo root, copies 5 `.py` and 4 seed files, runs inline Python to extract `HTML_PAGE` from `pl5_web_app.py` (using `ast` or `importlib` without starting server) and inject `/ios/ios_styles.css`, `class="ios-app"`, and `/ios/ios_bridge.js` before the first inline `<script>`.
- `ios_app/scripts/generate_app_icon.py`: pure-Python stdlib (`struct`, `zlib`, `math`) 1024×1024 anti-aliased opaque RGB PNG generator matching `ic_launcher_foreground.xml` (`#070D1A` bg, `#111F38` card with `#22D3EE` border, 5 cyan/gold bars, `#FDE68A` trend line and nodes) + `Contents.json` files.

- [ ] **Step 4: Run scripts and tests to verify PASS**

Run: `bash /Users/lixing/Desktop/wodshi/ios_app/scripts/sync_pl5_assets.sh && python3 /Users/lixing/Desktop/wodshi/ios_app/scripts/generate_app_icon.py && python3 -m unittest /Users/lixing/Desktop/wodshi/ios_app/tests/test_asset_sync.py -v`
Expected: PASS, and `git -C /Users/lixing/Desktop/wodshi status --ignored` confirms zero sensitive files tracked.

- [ ] **Step 5: Commit**

```bash
git -C /Users/lixing/Desktop/wodshi add .gitignore docs/superpowers/ ios_app/scripts/ ios_app/tests/test_asset_sync.py ios_app/PL5Analyzer/Assets.xcassets/
git -C /Users/lixing/Desktop/wodshi commit -m "chore(ios): init allowlist git, asset sync pipeline, and app icon"
```

---

### Task 2: Offline Pyodide Bundle Fetcher & Lockfile Pruner

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/ios_app/scripts/fetch_pyodide_bundle.py`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/tests/test_pyodide_bundle.py`

**Interfaces:**
- Consumes: Pyodide `v0.29.5` official release (`https://cdn.jsdelivr.net/pyodide/v0.29.5/full/`).
- Produces:
  - `compute_dependency_closure(lockfile: dict, root_packages: list[str]) -> set[str]`
  - `prune_lockfile(lockfile: dict, keep_keys: set[str]) -> dict`
  - CLI `fetch_pyodide_bundle.py --out-dir <dir> [--version 0.29.5]`: downloads core files (`pyodide.js`, `pyodide.asm.js`, `pyodide.asm.wasm`, `python_stdlib.zip`, `pyodide-lock.json`) and ONLY the transitive closure of `["numpy", "scipy", "scikit-learn", "pandas", "joblib", "threadpoolctl", "python-dateutil", "pytz"]`, verifies SHA256 from `pyodide-lock.json` for every package file, writes pruned `pyodide-lock.json`, and skips already-valid cached files on re-run.

- [ ] **Step 1: Write failing unit tests in `ios_app/tests/test_pyodide_bundle.py`**

```python
def test_compute_dependency_closure_resolves_transitive_deps():
    # Given mock lockfile where scikit-learn -> [scipy, joblib], scipy -> [numpy, openblas],
    # asserts closure includes all transitive deps and excludes unrelated packages (e.g. matplotlib)

def test_prune_lockfile_retains_info_and_selected_packages_only():
    # Asserts pruned lockfile keeps 'info' intact and only keys in keep_keys
```

- [ ] **Step 2: Run unit tests to verify failure**

Run: `python3 -m unittest /Users/lixing/Desktop/wodshi/ios_app/tests/test_pyodide_bundle.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ios_app/scripts/fetch_pyodide_bundle.py`**

Implement `PYODIDE_VERSION = "0.29.5"`, `ROOT_PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "joblib", "threadpoolctl", "python-dateutil", "pytz"]`, `CORE_FILES = ["pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "python_stdlib.zip"]`, `compute_dependency_closure(...)`, `prune_lockfile(...)`, SHA256 verification + retries + concurrent download (max 4 workers) + summary print of total bundle MB.

- [ ] **Step 4: Run unit tests AND download the actual offline Pyodide bundle locally**

Run: `python3 -m unittest /Users/lixing/Desktop/wodshi/ios_app/tests/test_pyodide_bundle.py -v && python3 /Users/lixing/Desktop/wodshi/ios_app/scripts/fetch_pyodide_bundle.py --out-dir /Users/lixing/Desktop/wodshi/ios_app/Resources/pyodide`
Expected: Unit tests PASS; offline Pyodide bundle downloads cleanly into `ios_app/Resources/pyodide/`, SHA256 verified, pruned `pyodide-lock.json` contains `numpy`, `scipy`, `scikit-learn`, `pandas`, and excludes unused packages.

- [ ] **Step 5: Commit**

```bash
git -C /Users/lixing/Desktop/wodshi add ios_app/scripts/fetch_pyodide_bundle.py ios_app/tests/test_pyodide_bundle.py
git -C /Users/lixing/Desktop/wodshi commit -m "feat(ios): add offline Pyodide v0.29.5 fetcher and lockfile pruner"
```

---

### Task 3: Offline Python Engine Adapter (`ios_engine.py`) with Full-History Refresh Merge

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/ios_app/Resources/web/ios_engine.py`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/tests/test_ios_engine.py`

**Interfaces:**
- Consumes: `pl5_web_app`, `pl5_fetch_and_analyze`, `pl5_ml_predictor`, `pl5_recent_patterns`, `pl5_combined_fusion`, plus 4 data files in `PL5_DATA_DIR`.
- Produces (called from `pyodide_worker.js`):
  - `init_engine(data_dir: str) -> dict` (configures `PL5_IOS=1`, `PL5_ANDROID=1`, `PL5_DATA_DIR`, single-thread BLAS, imports stdlib modules)
  - `handle_request(method: str, path: str, body_json: str, upstream_xml_bytes: bytes | None = None, upstream_error: str | None = None) -> dict`
    - Returns `{"status": int, "payload": dict, "persist_files": dict[str, str]}` where `persist_files` maps filename (`pl5_history.json`, `pl5_history.csv`, `pl5_history_full.json`, `pl5_history_full.csv`) to UTF-8 content whenever `/api/refresh` modifies local data.
  - `merge_into_full_history(existing_records: list[DrawRecord], fresh_records: list[DrawRecord]) -> list[DrawRecord]` (deduplicates by `issue`, keeps valid 4 digits, sorts descending by `(opentime, issue)`).

- [ ] **Step 1: Write failing tests in `ios_app/tests/test_ios_engine.py`**

```python
def test_get_data_and_health_return_valid_dashboard_summary():
    # Asserts GET /api/health returns status 200 {"status": "ok", "ios": True}
    # Asserts GET /api/data returns status 200 with summary fields & latest issue

def test_refresh_with_valid_xml_merges_full_history_and_returns_4_persist_files():
    # Passes mock 500.com XML containing new issue '26350' > existing '26342' & full '26334'
    # Asserts status 200, fallback=False, persist_files has all 4 files,
    # pl5_history.json has <=90 draws with '26350' first,
    # pl5_history_full.json retains all prior 7807+ draws AND includes '26350' with no duplicates

def test_refresh_offline_or_corrupted_xml_falls_back_without_corrupting_files():
    # Tests upstream_xml_bytes=None + upstream_error="offline" AND corrupted bytes b"<broken"
    # Asserts status 200, fallback=True, Chinese warning present, persist_files == {},
    # and on-disk files unchanged

def test_ml_predict_recent_patterns_and_combined_fusion_run_synchronously_without_threads():
    # Calls POST /api/recent_patterns, POST /api/combined_fusion, POST /api/ml_predict
    # (both local 90-draw and full_history=True) with ThreadPoolExecutor monkeypatched to raise RuntimeError
    # Asserts all succeed with status 200 and expected JSON keys
```

- [ ] **Step 2: Run tests to verify failure**

Run: `/Users/lixing/Desktop/wodshi/.venv/bin/python -m unittest /Users/lixing/Desktop/wodshi/ios_app/tests/test_ios_engine.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ios_app/Resources/web/ios_engine.py`**

Key implementation details:
- Reuses `pl5_web_app._parse_recent_patterns_params`, `_parse_combined_fusion_params`, `build_summary`, `load_local_records_with_meta`, `load_cached_records`, and `/api/ml_predict` strict parameter validation rules verbatim.
- Calls `pl5_ml_predictor.optimize_and_predict`, `pl5_recent_patterns.evaluate_recent_patterns`, and `pl5_combined_fusion.evaluate_combined_fusion` directly (synchronously, zero `ThreadPoolExecutor` or `subprocess`), followed by `gc.collect()`.
- For `/api/refresh`: parses `upstream_xml_bytes` with `pl5_fetch_and_analyze.parse_xml_records` (or XML parser helper in `pl5_fetch_and_analyze`), saves latest 90 records to `pl5_history.json/csv` AND merges with existing `pl5_history_full.json` (plus `pl5_history.json`) into `pl5_history_full.json/csv`, returning all 4 file contents in `persist_files`. On any parse/network failure, falls back cleanly without modifying disk files.

- [ ] **Step 4: Run tests to verify PASS**

Run: `/Users/lixing/Desktop/wodshi/.venv/bin/python -m unittest /Users/lixing/Desktop/wodshi/ios_app/tests/test_ios_engine.py -v`
Expected: All 4 test cases PASS (including `ThreadPoolExecutor`-blocked verification!).

- [ ] **Step 5: Commit**

```bash
git -C /Users/lixing/Desktop/wodshi add ios_app/Resources/web/ios_engine.py ios_app/tests/test_ios_engine.py
git -C /Users/lixing/Desktop/wodshi commit -m "feat(ios): implement offline Python engine adapter with full-history refresh merge"
```

---

### Task 4: Frontend Bridge (`ios_bridge.js`), Two-Stage Pyodide Worker (`pyodide_worker.js`) & iPhone Air CSS (`ios_styles.css`)

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/ios_app/Resources/web/pyodide_worker.js`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/Resources/web/ios_bridge.js`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/Resources/web/ios_styles.css`

**Interfaces:**
- Consumes:
  - `/pyodide/pyodide.js` and `/pyodide/pyodide-lock.json`
  - `/pl5_python/pl5_*.py` (5 files) and `/ios/ios_engine.py`
  - Native HTTP endpoints: `GET /ios/data/{filename}`, `PUT /ios/data/{filename}`, `GET /ios/fetch-upstream`
  - Native WKScriptMessageHandler: `window.webkit?.messageHandlers?.iosBridge?.postMessage({type, ...})`
- Produces:
  - Intercepted `window.fetch` for `/api/*` returning standard `Response` objects
  - `window.iOSBridge = { isIOSApp: () => true, haptic: (style) => void, getEngineState: () => object }`
  - Native status messages: `{type: "stage", stage, message}`, `{type: "ready"}`, `{type: "sci_ready"}`, `{type: "error", detail}`, `{type: "haptic", style}`

- [ ] **Step 1: Implement `ios_app/Resources/web/pyodide_worker.js`**

Two-stage boot protocol:
- Stage 1: `importScripts("/pyodide/pyodide.js")`, `loadPyodide({ indexURL: "/pyodide/" })`, fetch all 5 `/pl5_python/*.py` + `/ios/ios_engine.py` into Pyodide FS (`/pl5_app`), fetch all 4 `/ios/data/*` into `/pl5_data`, call `ios_engine.init_engine("/pl5_data")`, post `{type: "stage1_ready"}`.
- Stage 2 (immediately kicked off after Stage 1, stored as `sciReadyPromise`): `pyodide.loadPackage(["numpy", "scipy", "pandas", "scikit-learn"])`, post `{type: "stage2_ready"}` (or `{type: "stage2_error", error}`).
- Request handler (`{type: "api", id, method, path, bodyText}`):
  - For `/api/ml_predict`, `/api/recent_patterns`, `/api/combined_fusion`: `await sciReadyPromise` before calling `ios_engine.handle_request(...)`.
  - For `/api/refresh`: first `fetch("/ios/fetch-upstream")` (handling network error cleanly without throwing), pass bytes or error string into `ios_engine.handle_request(...)`, then `PUT /ios/data/{filename}` for every entry in `persist_files` before replying.
  - Serializes all Python execution inside a Worker promise queue so Pyodide is never re-entered concurrently.

- [ ] **Step 2: Implement `ios_app/Resources/web/ios_bridge.js`**

- Intercepts `window.fetch` for same-origin `/api/*` paths (leaves other URLs untouched).
- Tracks in-flight locks for `ml`, `pattern`, and `fusion`: returns immediate HTTP 429 JSON with exact original Chinese error message on duplicate clicks.
- Enforces per-request timeouts (ML local 90s / full 180s / user-provided `timeout_seconds`, pattern 30s, fusion 30s, refresh 35s): on timeout, calls `worker.terminate()`, resolves HTTP 504 `{error, timeout: true}`, and spawns a fresh replacement Worker immediately.
- Updates `#sys-beacon-text` with `"引擎预热中..."` during Stage 2 and `"离线就绪"` once Stage 2 finishes; hides `#shutdown-btn`; binds light haptic feedback to `#refresh-btn`, `.main-tab`, and compute buttons.
- Reports startup stages & ready/error signals to `window.webkit?.messageHandlers?.iosBridge`.

- [ ] **Step 3: Implement `ios_app/Resources/web/ios_styles.css`**

- Scoped under `body.ios-app` (zero impact on desktop/Android):
  - Full-bleed dark `#070D1A` canvas, safe-area padding (`calc(10px + env(safe-area-inset-top, 62px))` top, `calc(24px + env(safe-area-inset-bottom, 34px))` bottom, left/right `calc(10px + env(safe-area-inset-left/right, 0px))`).
  - `#shutdown-btn { display: none !important; }`
  - Touch-friendly iOS controls: `select.btn.secondary { font-size: 16px; min-height: 44px; }`, `.btn, .main-tab, .jump-btn { min-height: 44px; -webkit-tap-highlight-color: transparent; -webkit-user-select: none; -webkit-touch-callout: none; }`, `.ball { -webkit-user-select: none; -webkit-touch-callout: none; }`.
  - Prevents accidental horizontal overflow on `420px` iPhone Air viewport (`overflow-x: clip; max-width: 100vw;`).

- [ ] **Step 4: Re-run `sync_pl5_assets.sh` and check syntax with `node --check`**

Run: `bash /Users/lixing/Desktop/wodshi/ios_app/scripts/sync_pl5_assets.sh && node --check /Users/lixing/Desktop/wodshi/ios_app/Resources/web/ios_bridge.js && node --check /Users/lixing/Desktop/wodshi/ios_app/Resources/web/pyodide_worker.js`
Expected: Exit code 0 with no syntax errors.

- [ ] **Step 5: Commit**

```bash
git -C /Users/lixing/Desktop/wodshi add ios_app/Resources/web/ios_bridge.js ios_app/Resources/web/pyodide_worker.js ios_app/Resources/web/ios_styles.css
git -C /Users/lixing/Desktop/wodshi commit -m "feat(ios): add Pyodide two-stage worker, fetch bridge, and iPhone Air CSS"
```

---

### Task 5: Local End-to-End Verification (Real Offline Pyodide + Chrome `420×912` iPhone Air Viewport)

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/ios_app/tests/e2e_harness_server.py`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/tests/test_e2e_pyodide_browser.py`

**Interfaces:**
- Consumes: `ios_app/Resources/web/*`, `ios_app/Resources/pyodide/*`, `ios_app/Resources/pl5_python/*`, `ios_app/Resources/pl5_data/*`, and local Google Chrome (`/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`).
- Produces: Repeatable automated browser E2E test proving the entire offline Pyodide stack works in a real browser engine with zero external network calls.

- [ ] **Step 1: Write `e2e_harness_server.py` and `test_e2e_pyodide_browser.py`**

Harness mirrors the Swift local HTTP server contract (`/` -> `index.html`, `/ios/*`, `/pyodide/*` with `application/wasm`, `/pl5_python/*`, `GET|PUT /ios/data/*` backed by a temp sandbox dir, `GET /ios/fetch-upstream` controllable via mock mode: valid XML / offline error).

E2E browser assertions (running Chrome headless with CDP at `420×912` `@3x` iPhone Air emulation, blocking all non-`127.0.0.1` requests):
1. Stage 1 fast boot renders dashboard with latest issue and zero console errors.
2. `#shutdown-btn` is hidden (`display === "none"`), `document.documentElement.scrollWidth <= 420` (no horizontal overflow), `select` computed font-size `>= 16px`.
3. Clicking `/api/recent_patterns` (even if triggered before Stage 2 finishes) awaits Stage 2 warmup and returns HTTP 200 with valid JSON.
4. `POST /api/combined_fusion` returns HTTP 200 with valid fusion recommendations.
5. `POST /api/ml_predict` (both `full_history: false` and `full_history: true, backtest_draws: 30`) returns HTTP 200 with valid predictions.
6. Duplicate concurrent `POST /api/recent_patterns` or `POST /api/ml_predict` returns HTTP 429.
7. `POST /api/refresh` in valid mock XML mode persists updated 4 files to temp sandbox dir with new issue merged into `pl5_history_full.json`; in offline mode returns `fallback: true` without corrupting sandbox files.
8. Forced short timeout (`timeout_seconds: 1` or simulated slow call) triggers HTTP 504 `{timeout: true}`, terminates & restarts Worker, and a subsequent `GET /api/data` succeeds with HTTP 200.

- [ ] **Step 2: Run E2E test suite and fix any issues until 100% PASS**

Run: `python3 /Users/lixing/Desktop/wodshi/ios_app/tests/test_e2e_pyodide_browser.py`
Expected: All 8 E2E assertions PASS cleanly with real offline Pyodide `v0.29.5` in Chrome!

- [ ] **Step 3: Commit**

```bash
git -C /Users/lixing/Desktop/wodshi add ios_app/tests/e2e_harness_server.py ios_app/tests/test_e2e_pyodide_browser.py
git -C /Users/lixing/Desktop/wodshi commit -m "test(ios): add offline Pyodide + iPhone Air viewport browser E2E suite"
```

---

### Task 6: Native Swift iOS App, XcodeGen Config & Free Self-Sign Install Guide

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/ios_app/project.yml`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/Info.plist`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/AppDelegate.swift`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/SceneDelegate.swift`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/DataStore.swift`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/UpstreamFetcher.swift`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/LocalHTTPServer.swift`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/DashboardViewController.swift`
- Create: `/Users/lixing/Desktop/wodshi/ios_app/INSTALL_IPHONE_AIR.md`

**Interfaces:**
- Consumes: Bundled folder references `Resources/web`, `Resources/pyodide`, `Resources/pl5_python`, `Resources/pl5_data` inside `Bundle.main`.
- Produces:
  - `DataStore`: `seedIfNeeded() throws -> URL`, `readFile(named:) throws -> Data`, `writeFile(named:data:) throws` (atomic temp-file replace, strict allowlist of the 4 `pl5_history*.{json,csv}` filenames).
  - `UpstreamFetcher`: `fetchLatestXML() async throws -> Data` using `URLSession` with `kaijiang.500.com` User-Agent + automatic `<64KB` chunked Range fallback matching `pl5_fetch_and_analyze.py`.
  - `LocalHTTPServer`: `start() throws -> UInt16`, `stop()`, serves static resources with exact MIME types (`.wasm` -> `application/wasm`, `.js` -> `application/javascript`, `.css` -> `text/css`, `.json` -> `application/json`, `.py` -> `text/plain; charset=utf-8`, `.whl`/`.zip` -> `application/octet-stream`), `GET/PUT /ios/data/{filename}`, `GET /ios/fetch-upstream`, and `Content-Length` streaming over `Network.framework` (`NWListener` bound strictly to `127.0.0.1`).
  - `DashboardViewController`: full-bleed dark `#070D1A` `WKWebView`, `.lightContent` status bar, native dark glass splash overlay with stage status & retry button, `WKScriptMessageHandler` (`iosBridge` for status/haptics), `webViewWebContentProcessDidTerminate` auto-recovery overlay, Safari opening for external links.

- [ ] **Step 1: Write Swift source files, `Info.plist`, and `project.yml`**

Ensure:
- `project.yml` targets `iOS 17.0`, `TARGETED_DEVICE_FAMILY: "1"` (iPhone), `PRODUCT_BUNDLE_IDENTIFIER: com.wodshi.pl5analyzer`, `MARKETING_VERSION: "1.0.1"`, `CURRENT_PROJECT_VERSION: "1"`, `CODE_SIGNING_ALLOWED: NO` for archive/CI compatibility, includes `Resources/web`, `Resources/pyodide`, `Resources/pl5_python`, `Resources/pl5_data` as **folder references** (`type: folder`) so relative paths match `/pyodide/*`, `/pl5_python/*`, `/ios/*`.
- `Info.plist` includes `CFBundleDisplayName = 排列五分析`, `UIStatusBarStyle = UIStatusBarStyleLightContent`, `UIViewControllerBasedStatusBarAppearance = true`, `UILaunchScreen` with `#070D1A` background color (`LaunchBg` color set in `Assets.xcassets`), `NSAppTransportSecurity` with `NSAllowsLocalNetworking = true` and domain exception for `kaijiang.500.com`.

- [ ] **Step 2: Write `ios_app/INSTALL_IPHONE_AIR.md`**

Concise Chinese guide covering:
1. Using Mac's **爱思助手 (i4Tools)** IPA 签名 tool with free Apple ID to sign & install `PL5-Analyzer-iPhoneAir-unsigned.ipa` onto iPhone Air.
2. Alternative tools (**Sideloadly** / **SideStore** for Wi-Fi auto-refresh every 7 days).
3. Trusting developer certificate on iPhone Air (`设置 → 通用 → VPN 与设备管理`) and enabling Developer Mode (`设置 → 隐私与安全性 → 开发者模式`).
4. Note that re-signing with the same Apple ID & Bundle ID preserves local sandbox history data.

- [ ] **Step 3: Static syntax & structure verification on macOS**

Run: `swiftc -parse /Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/*.swift` (verifies Swift syntax cleanly even without full iOS SDK!) and validate `Info.plist` with `plutil -lint /Users/lixing/Desktop/wodshi/ios_app/PL5Analyzer/Info.plist`.
Expected: Exit code 0 on both!

- [ ] **Step 4: Commit**

```bash
git -C /Users/lixing/Desktop/wodshi add ios_app/project.yml ios_app/PL5Analyzer/ ios_app/INSTALL_IPHONE_AIR.md
git -C /Users/lixing/Desktop/wodshi commit -m "feat(ios): implement native Swift shell, local HTTP server, and XcodeGen project"
```

---

### Task 7: GitHub Actions Cloud Build, Private Repo Push & Unsigned `.ipa` Delivery

**Files:**
- Create: `/Users/lixing/Desktop/wodshi/.github/workflows/build-ios-ipa.yml`
- Output: `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`

**Interfaces:**
- Consumes: `ios_app/scripts/sync_pl5_assets.sh`, `ios_app/scripts/fetch_pyodide_bundle.py`, `ios_app/project.yml`, `ios_app/PL5Analyzer/*`, root `pl5_*.py` & `pl5_history*.{json,csv}`.
- Produces: Verified unsigned `.ipa` artifact built on `macos-15` Xcode and downloaded to `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`.

- [ ] **Step 1: Create `.github/workflows/build-ios-ipa.yml`**

Workflow steps on `macos-15`:
1. `actions/checkout@v4`
2. Install `xcodegen` via Homebrew (`brew install xcodegen`)
3. Run `bash ios_app/scripts/sync_pl5_assets.sh`
4. Cache & run `python3 ios_app/scripts/fetch_pyodide_bundle.py --out-dir ios_app/Resources/pyodide`
5. Run Python unit tests (`test_asset_sync.py`, `test_pyodide_bundle.py`, `test_ios_engine.py` where stdlib/venv applies)
6. Run `xcodegen generate --spec ios_app/project.yml`
7. Run `xcodebuild -project ios_app/PL5Analyzer.xcodeproj -scheme PL5Analyzer -configuration Release -sdk iphoneos -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" build SYMROOT="$PWD/ios_app/build"`
8. Package `Payload/PL5Analyzer.app` into `PL5-Analyzer-iPhoneAir-unsigned.ipa`, verify zip contents (executable, `pyodide/pyodide.asm.wasm`, `pyodide/pyodide-lock.json`, 5 `pl5_*.py`, 4 `pl5_history*.json/csv`, `web/index.html`, `AppIcon`), and upload artifact via `actions/upload-artifact@v4`.

- [ ] **Step 2: Commit workflow & audit `git ls-files` for zero sensitive files**

Run:
```bash
git -C /Users/lixing/Desktop/wodshi add .github/workflows/build-ios-ipa.yml pl5_*.py pl5_history.json pl5_history.csv pl5_history_full.json pl5_history_full.csv
git -C /Users/lixing/Desktop/wodshi commit -m "ci(ios): add GitHub Actions macOS unsigned IPA build workflow"
git -C /Users/lixing/Desktop/wodshi ls-files
```
Expected: `git ls-files` ONLY contains the 5 `pl5_*.py`, 4 `pl5_history*`, `.gitignore`, `.github/`, `docs/superpowers/`, and `ios_app/` source files — zero `keystore`, `.venv`, `_backup`, `dist`, or `pyodide` binaries!

- [ ] **Step 3: Create private repo `lixing111111/pl5-analyzer-ios`, push, and monitor CI until green**

Run: `gh repo create lixing111111/pl5-analyzer-ios --private --source /Users/lixing/Desktop/wodshi --remote origin --push` and watch workflow run with `gh run watch`. If any Xcode/Swift/XcodeGen error occurs on macOS CI, fix, commit, re-push until green.

- [ ] **Step 4: Download `.ipa` into `/Users/lixing/Desktop/wodshi/dist/` and verify integrity**

Run: `gh run download <run-id> -n PL5-Analyzer-iPhoneAir-unsigned -D /Users/lixing/Desktop/wodshi/dist/` and verify with `unzip -l` that `Payload/PL5Analyzer.app/PL5Analyzer`, `Resources/pyodide/pyodide.asm.wasm`, all 5 `pl5_*.py`, all 4 `pl5_history*` files, and `Resources/web/index.html` are present inside `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`.

- [ ] **Step 5: Run final verification checklist**

Confirm:
- Local desktop `pl5_web_app.py` and `android_app/` untouched and working
- Local browser E2E suite green
- GitHub Actions macOS build green
- `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa` exists, non-empty, verified structure
- Install guide at `/Users/lixing/Desktop/wodshi/ios_app/INSTALL_IPHONE_AIR.md` ready for user.
