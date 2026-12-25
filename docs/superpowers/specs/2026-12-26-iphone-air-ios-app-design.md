# PL5 Analyzer — iPhone Air 离线独立 iOS 应用设计文档

日期：2026-12-26  
项目根目录：`/Users/lixing/Desktop/wodshi`  
目标目录：`/Users/lixing/Desktop/wodshi/ios_app`

---

## 1. 背景与目标

用户已在 `/Users/lixing/Desktop/wodshi` 下开发了一套排列五前四位统计分析与机器学习预测看板（共 5 个核心 Python 模块 + 4 个历史开奖数据种子文件），并基于 Chaquopy 打包出可完全离线运行的 Android APK（`dist/PL5-Analyzer-arm64-v8a.apk`）。

本次任务的目标是将同一套系统打包为**适配 iPhone Air、完全离线独立运行于手机本地、支持免费 Apple ID 自签安装**的 iOS 应用（`.ipa`）。

### 核心目标
- **100% 端侧独立离线计算**：不依赖任何外部服务器或开着的电脑，在 iPhone Air 本地完成 `/api/data`、`/api/ml_predict`、`/api/recent_patterns`、`/api/combined_fusion` 全部统计、机器学习训练预测和 OOS 回测计算。
- **保留原版 Python 算法与科学计算库**：直接复用根目录 5 个 `pl5_*.py` 文件及原版 `numpy`、`scipy`、`scikit-learn`、`pandas`，确保计算口径与桌面版 / Android 版一致，未来同步核心 `.py` 即可更新。
- **支持在线一键刷新与本地持久化**：有网时可点击「刷新数据」直接抓取 `https://kaijiang.500.com/static/info/kaijiang/xml/plw/list.xml` 最新开奖记录并持久化到 iPhone 本地沙盒；断网时自动优雅回退到最近一次保存的本地历史或内置种子数据。
- **iPhone Air 专属界面与交互适配**：针对 iPhone Air（6.5 寸，`420 × 912 pt @3x`，顶部灵动岛 `62 pt` 安全区，底部手势条 `34 pt` 安全区，深色主题 `#070D1A`）提供接近原生的全屏沉浸体验、流畅滚动、触感反馈与独立启动/错误重试页。
- **面向免费自签分发**：生成可直接供爱思助手（i4Tools）/ Sideloadly / AltStore / SideStore 使用免费 Apple ID 签名安装的未签名 `.ipa`，且同时支持 GitHub Actions 云端 macOS 自动出包（无需本机安装 Xcode）和本地 Xcode 直接运行。

### 非目标（Non-Goals）
- 不上架 Apple App Store，不做 Apple 付费开发者账号托管签名或 TestFlight 分发配置。
- 不修改现有 Python 预测模型算法逻辑、超参数或桌面/Android 版行为。
- 不把前端 UI 全部重写为原生 SwiftUI 控件（复用 `pl5_web_app.py` 已有 H5 看板并做 iOS 样式/交互增强）。
- 不支持 iPad 横屏分屏多窗口或 watchOS/macOS Catalyst 目标。

### 失败标准（Anti-Goals）
- 任何核心计算必须联网到自建后端才能跑（违背离线独立要求）。
- 首次启动或运行全量 ML 预测时主界面卡死无响应，或频繁触发 iOS `WKWebView` 内存回收白屏崩溃。
- 顶部灵动岛遮挡标题/状态栏、底部手势条遮挡内容、左右误滑或双击放大破坏页面布局。
- 破坏原有 `/Users/lixing/Desktop/wodshi` 桌面版和 `android_app/` 的正常运行。

---

## 2. 约束条件

1. **iOS 生态限制**：实测验证 PyPI 与 BeeWare 官方源均无 `scipy` 与 `scikit-learn` 的 iOS ARM64 预编译轮子，不能复刻 Android Chaquopy。
2. **Pyodide WebAssembly 运行时约束**：
   - Pyodide 运行在浏览器 WASM 沙盒内，**不支持 `subprocess` 和 POSIX 多线程**（原 `pl5_web_app.py` 中的 `concurrent.futures.ThreadPoolExecutor` 与 `_invoke_*_subprocess` 不能在 Pyodide 中直接调用）。
   - Pyodide 默认内存文件系统（MEMFS）在 App 关闭后丢失，必须由 Swift 原生层负责持久化到 iOS 沙盒 `Application Support/pl5_data/`。
   - Pyodide 内 Python `urllib.request` 无法直接发起原始 TCP/HTTPS 请求（且 `kaijiang.500.com` 存在旧 TLS 套件与 >64KB 分块传输边界），因此网络抓取必须经由 Swift 原生 `URLSession` 桥接完成。
   - `WKWebView` 对 `file://` 加载 `.wasm` 与 Web Worker 有严格同源与 MIME 限制，必须通过本地回环 HTTP 服务（`127.0.0.1`）或完整支持 `application/wasm` 与 Worker 的自定义 Scheme 提供静态资源。
3. **本机环境约束**：用户当前 Mac 未安装 `Xcode.app`，已安装 `gh` CLI（已登录 `lixing111111`）和 `i4Tools.app`（爱思助手），支持免费 Apple ID 7 天自签。
4. **工程隔离约束**：根目录目前不是 git 仓库；新增内容集中在 `ios_app/` 及少量向后兼容的 `pl5_web_app.py` 适配（不破坏桌面/Android 行为）。

---

## 3. 架构方案对比与选型

| 方案 | 实现方式 | 优点 | 权衡/缺点 | 结论 |
|---|---|---|---|---|
| **方案 1（已选定）** | **Swift 原生壳 + 离线 Pyodide (WASM Python)** | 100% 保留原版 5 个 `pl5_*.py` 及 `numpy/scipy/scikit-learn/pandas`，结果与桌面/安卓一致；后续同步 `.py` 即可更新 | `.ipa` 包体约 70~100 MB；冷启动初始化 WASM 需数秒；全量 ML 略慢于原生 C | **采用**（用户已确认） |
| 方案 2 | Swift 内嵌原生 `Python.xcframework` + BeeWare `numpy` + 纯 NumPy 重写 `scipy/sklearn` | 原生 ARM64 运行、包体较小、无 WASM 内存上限 | `RandomForest/ExtraTrees/LogisticRegression` 改写后与原版 `scikit-learn` 存在数值与随机行为差异，维护成本高 | 放弃 |
| 方案 3 | 纯 Swift / TypeScript 重写全部 1 万行逻辑与前端 | 包体最小、启动最快 | 重写工程量极大、极易引入算法偏差、与 Python 主线彻底分叉 | 放弃 |

---

## 4. 系统详细设计

### 4.1 整体分层架构

```text
+-------------------------------------------------------------------+
| iPhone Air 原生 iOS App (Swift / UIKit, iOS 17+)                  |
|                                                                   |
|  1. 启动/状态遮罩层 (Native Splash & Error Overlay, #070D1A)       |
|  2. 沙盒数据管理 (DataStore: Application Support/pl5_data/)        |
|     - 首次启动从 Bundle 拷贝 4 个种子文件 (pl5_history*.json/csv)  |
|  3. 本地轻量静态 HTTP 服务 (NWListener on 127.0.0.1:<ephemeral>)  |
|     - 托管 index.html / ios_bridge.js / pyodide_worker.js         |
|     - 托管离线 Pyodide Core + 裁剪后的 WASM 轮子 (.wasm/.whl)     |
|     - 托管 5 个同步的 pl5_*.py 与本地沙盒数据读写端点              |
|     - 提供 /ios/fetch-upstream 原生代理端点抓取 kaijiang.500.com   |
|  4. 全屏 WKWebView (iPhone Air 灵动岛与底部手势条安全区适配)       |
|     - 主线程：渲染 pl5_web_app.py 看板 HTML + 拦截 fetch('/api/*') |
|     - Web Worker：离线 Pyodide 运行时执行全部 Python 分析与 ML    |
|     - WKScriptMessageHandler：状态同步、触感反馈、数据持久化通知   |
+-------------------------------------------------------------------+
```

> **架构决策说明（由设计方决定，便于实现者直接落地）**：  
> 静态资源与 WASM 托管优先使用 **Swift 原生 `Network.framework` (`NWListener`) 在 `127.0.0.1` 随机端口起轻量本地 HTTP 服务**，而非 `WKURLSchemeHandler`。原因：
> 1. `WKWebView` 内创建 `new Worker(...)` 加载离线 Pyodide 时，在真实 `http://127.0.0.1:<port>/` 源下完整支持 Web Worker、ES Module、`fetch`、`Response` streaming、正确 `application/wasm` MIME 以及 `SharedArrayBuffer`/IndexedDB 行为，避开 `WKURLSchemeHandler` 在 iOS 各版本中对 Web Worker 支持不稳定的坑；
> 2. 同时天然提供 `GET /ios/data/{filename}`、`PUT /ios/data/{filename}`（原子写回 iOS 沙盒）与 `GET /ios/fetch-upstream`（由 Swift `URLSession` 拉取 `kaijiang.500.com`，处理旧 TLS/分块 Range 与超时），Web Worker 内可直接通过 `fetch` 或同步 `XMLHttpRequest` 与原生层交换数据，完全消除跨桥大文件 base64 编码开销。

---

### 4.2 离线 Pyodide 资产裁剪与同步流水线

在 `ios_app/scripts/` 下提供可重复执行的准备脚本（本地和 GitHub Actions 均调用同一脚本）：

1. **`sync_pl5_assets.sh`（源码与数据同步）**：
   - 从 `/Users/lixing/Desktop/wodshi` 复制 5 个 Python 源模块到 `ios_app/Resources/pl5_python/`：
     - `pl5_web_app.py`
     - `pl5_fetch_and_analyze.py`
     - `pl5_ml_predictor.py`
     - `pl5_recent_patterns.py`
     - `pl5_combined_fusion.py`
   - 从根目录复制 4 个种子数据文件到 `ios_app/Resources/pl5_data/`：
     - `pl5_history.json`、`pl5_history.csv`
     - `pl5_history_full.json`、`pl5_history_full.csv`
   - 从 `pl5_web_app.py` 中提取 `HTML_PAGE` 生成静态 `ios_app/Resources/web/index.html`（或构建期通过 Python 一行导出 `pl5_web_app.HTML_PAGE` 并注入 iOS 适配脚本 `<script src="/ios/ios_bridge.js"></script>` 与样式类 `ios-app`），确保看板 HTML 与桌面版始终单源一致。
2. **`fetch_pyodide_bundle.py`（离线 Pyodide 最小化打包）**：
   - 下载固定版本的官方稳定 Pyodide release（默认选用已验证包含 `numpy`、`scipy`、`scikit-learn`、`pandas` 完整依赖链的最新稳定版，如 `0.27.8` 或 `0.29.5`，由实现阶段校验 `pyodide-lock.json` 后锁定版本号与 SHA256）。
   - 解析 `pyodide-lock.json`，**仅提取** `numpy`、`scipy`、`scikit-learn`、`pandas`、`joblib`、`threadpoolctl`、`python-dateutil`、`pytz`、`tzdata` 及其递归依赖（如 `openblas`、`micropip` 不需要可剔除）对应的 `.whl` / `.zip` / `.wasm` 文件，连同精简版 `pyodide-lock.json` 与 `pyodide-core` 文件放入 `ios_app/Resources/pyodide/`。
   - 该目录默认加入 `.gitignore`，构建前由脚本自动拉取与缓存，避免把 80MB 二进制提交进 git 仓库。

---

### 4.3 端侧 Python 引擎与 API 路由桥接（零修改核心算法）

#### 前端请求拦截 (`ios_bridge.js`)
在 `index.html` 加载业务脚本之前注入 `ios_bridge.js`：
- 包装 `window.fetch`：凡是目标路径匹配 `/api/*`（`GET /api/health`、`GET /api/data`、`POST /api/refresh`、`POST /api/ml_predict`、`GET|POST /api/recent_patterns`、`GET|POST /api/combined_fusion`、`POST /api/shutdown`）的请求，拦截并转发给后台 **Pyodide Web Worker**，构造标准 `Response` 对象返回给原看板 JS，原前端代码零感知。
- **并发保护与超时中止**：
  - 按 `pl5_web_app.py` 原语义维护 ML / Pattern / Fusion 三个互斥锁（重复点击返回 HTTP 429 与原中文提示）。
  - 对每个计算请求施加与原后端一致的超时限制（默认局部 ML 90s、全量 ML 180s、规律扫描 30s、全栈融合 30s，支持前端传入 `timeout_seconds` 范围 5~300s）。
  - 若计算超时，主线程主动 `worker.terminate()` 终止卡死任务并返回 HTTP 504 + `{"error": "...", "timeout": true}`，随后在后台自动重建 Worker 恢复服务。
- 暴露 `window.iOSBridge`（隐藏桌面版 `#shutdown-btn`、提供原生触感反馈 `haptic(style)`、将引擎加载阶段上报给 Swift 原生启动遮罩）。

#### Pyodide Web Worker (`pyodide_worker.js` + `ios_engine.py`)
1. **启动流程**：
   - 初始化 Pyodide（`indexURL: "/pyodide/"`，完全离线无外网请求）。
   - 按需分阶段加载包：
     - **阶段 1（极速首屏）**：先启动 Python 核心 + 挂载 `/pl5_data`（从本地 HTTP `/ios/data/*` 读入沙盒中的 4 个数据文件）+ 导入 `pl5_fetch_and_analyze` 与 `pl5_web_app`（仅依赖纯标准库！）→ **立即可响应 `/api/data` 和 `/api/refresh`，首屏在 2~4 秒内即可呈现开奖历史和统计看板**。
     - **阶段 2（后台预热科学计算库）**：首屏渲染后立即在 Worker 空闲时预加载 `numpy`、`scipy`、`pandas`、`scikit-learn`，顶部状态胶囊显示「引擎预热中 → 离线引擎就绪」；如果用户在预热完成前点击 ML/规律/融合按钮，自动等待预热完成后无缝继续执行。
2. **Python 执行适配 (`ios_engine.py`)**：
   - 设置 `os.environ["PL5_IOS"] = "1"`、`os.environ["PL5_DATA_DIR"] = "/pl5_data"`、`os.environ["OPENBLAS_NUM_THREADS"] = "1"`、`os.environ["OMP_NUM_THREADS"] = "1"`。
   - 直接调用已校验的参数解析函数（`_parse_recent_patterns_params`、`_parse_combined_fusion_params` 及 `/api/ml_predict` 参数校验逻辑）与核心函数：
     - `/api/data` → `pl5_web_app.load_local_records_with_meta()` + `build_summary()`
     - **刷新数据与全量缓存同步**：`/api/refresh` 通过 Swift 原生 `URLSession`（含 `<64KB` 分块 Range 续传以兼容 `kaijiang.500.com` 截断限制）抓取最新开奖记录后，**同时更新并原子持久化 4 个沙盒数据文件**——`pl5_history.json/csv`（最新 90 期）与 `pl5_history_full.json/csv`（按期号去重并按时间排序合并新开奖记录，确保离线全量 ML 预测不会永远停留在种子期号 `26334`）。若离线或抓取失败，优雅回退到沙盒缓存并返回 `fallback: true` 与 `warning`。
     - `/api/ml_predict` → **同步直调** `pl5_ml_predictor.optimize_and_predict(...)`（绕开 WASM 不支持的 `ThreadPoolExecutor` 与 `subprocess`），优先使用 `use_full_cache=True`（当 `full_history=True` 且本地存在 `pl5_history_full.json` 时），无需在离线时强行联网抓取。
     - `/api/recent_patterns` → **同步直调** `pl5_recent_patterns.evaluate_recent_patterns(..., out_dir=DATA_DIR)`。
     - `/api/combined_fusion` → **同步直调** `pl5_combined_fusion.evaluate_combined_fusion(..., out_dir=DATA_DIR)`。
   - 在每次耗时计算后调用 `gc.collect()` 及时释放临时 NumPy/DataFrame 内存，降低 iOS WebContent 进程 OOM 风险。

---

### 4.4 iPhone Air 原生体验与 UI 适配

针对 **iPhone Air**（6.5 寸，`420 × 912 pt @3x`，灵动岛 `62 pt`、底部手势条 `34 pt`）：

1. **原生容器（Swift / UIKit）**：
   - 深色状态栏（`preferredStatusBarStyle = .lightContent`），窗口与 `WKWebView` 底色统一为 `#070D1A`，杜绝白屏闪烁。
   - `WKWebView` 全屏铺满（边缘延伸至灵动岛与底部手势条下方），`scrollView.contentInsetAdjustmentBehavior = .never`，`allowsBackForwardNavigationGestures = false`（避免和表格横向滚动冲突），`scrollView.bounces = true`（保留原生纵向弹性，禁用横向滚动越界）。
   - 支持系统内存告警与 `webViewWebContentProcessDidTerminate` 回调：如果极端大计算触发 WebKit 回收进程，自动显示友好恢复提示并支持一键重建引擎，不留死白屏。
   - 原生启动遮罩（深色玻璃卡片风格，对齐安卓版视觉）：分步展示「准备本地数据 → 启动离线 Python → 渲染看板」，支持出错展示原因与「重试」按钮。
   - 外部链接（非 `127.0.0.1`）用系统 Safari 打开，避免把用户困在 WebView 内。
2. **iOS 专属前端样式增强（通过 `body.ios-app` 生效，不影响桌面/安卓）**：
   - 安全区精确留白：`padding-top: calc(10px + env(safe-area-inset-top, 62px))`、`padding-bottom: calc(24px + env(safe-area-inset-bottom, 34px))`、左右兼顾横屏安全区。
   - 隐藏 `#shutdown-btn`（「关闭服务」按钮不符合 iOS 交互规范，改为由 iOS 上滑关闭 App）。
   - 优化 `420 pt` 宽度下的布局细节：检查开奖球组、主 Tab 栏、频谱图与数据表格在 `420 px` CSS 宽度下无水平溢出、字号与触控热区 ≥ 44 pt、`select` 下拉框字号 ≥ 16px（防止 iOS Safari 聚焦输入框/下拉菜单时自动缩放页面）。
   - 禁止按钮与球体长按弹出文字选择菜单（`-webkit-user-select: none; -webkit-touch-callout: none`），关键操作触发轻量原生触感反馈（`UIImpactFeedbackGenerator(.light)`）。
3. **App 图标与元信息**：
   - Bundle ID：`com.wodshi.pl5analyzer`（与 Android `applicationId` 保持一致；自签工具如 Sideloadly/爱思助手/AltStore 会按免费 Apple ID 自动重写 Team/Bundle 标识）。
   - 显示名称：`排列五分析`（`CFBundleDisplayName`），版本 `1.0.1`（对齐安卓版）。
   - 复用或重绘与安卓版一致的深蓝科技感 App Icon（1024×1024 单尺寸 Asset Catalog，兼容 Xcode 15+ / iOS 17+）。
   - `Info.plist` 配置 `NSAppTransportSecurity`：允许访问 `127.0.0.1` 本地回环，并对 `kaijiang.500.com` 配置合理的 TLS 兼容策略以保障在线刷新成功。

---

### 4.5 构建、云端出包与免费自签分发

采用 **根目录严格白名单 Git 仓库 + XcodeGen (`project.yml`) + GitHub Actions 私有库 macOS 云端出包** 完整闭环交付方案（用户已确认选择最优推荐方案）：

1. **Git 仓库边界与安全隔离**：
   - 在 `/Users/lixing/Desktop/wodshi` 根目录初始化 git，并采用**默认全忽略 + 白名单放行**的 `.gitignore` 策略（`*` 全部忽略，仅显式放行 5 个核心 `pl5_*.py`、4 个种子数据 `pl5_history*.json/csv`、`ios_app/`、`docs/superpowers/`、`.github/`、`.gitignore`），确保 `android_app/keystore/`、`keystore.properties`、`.venv/`、`_backup_20261215/`、`dist/` 等敏感或大体积文件绝对不会被追踪或上传。
   - 在用户已登录账号 `lixing111111` 下新建**私有仓库**（`lixing111111/pl5-analyzer-ios`），不公开代码与数据。
2. **标准 Xcode 工程定义 (`ios_app/project.yml`)**：
   - 使用声明式 `project.yml`（通过 `xcodegen generate` 生成 `.xcodeproj`），彻底避免手写复杂脆弱的 `.pbxproj` 文件，且支持任何时候用本地 Xcode 打开调试。
   - 目标最低系统版本：**iOS 17.0**（完全覆盖 iPhone Air 出厂系统，并可使用现代 Swift Concurrency 与 `Network.framework`）。
3. **GitHub Actions 云端自动构建未签名 `.ipa`（`.github/workflows/build-ios-ipa.yml`）**：
   - 运行在免费 `macos-15`（或 `macos-latest`）runner 上，全自动执行：
     1. 运行 `sync_pl5_assets.sh` 直接从根目录同步最新 `pl5_*.py`、种子数据与导出 HTML（单源事实，仓库内不重复提交源码副本）；
     2. 运行 `fetch_pyodide_bundle.py` 下载并裁剪离线 Pyodide 科学计算包（启用 Actions Cache 加速二次构建）；
     3. 用 `xcodegen` 生成工程，执行 `xcodebuild archive`（关闭代码签名 `CODE_SIGNING_ALLOWED=NO`）；
     4. 将 `PL5Analyzer.app` 打包为标准 `Payload/PL5Analyzer.app` 结构并压缩产出 `PL5-Analyzer-iPhoneAir-unsigned.ipa`，上传为 Workflow Artifact。
4. **端到端验证与最终 `.ipa` 本地交付**：
   - **推送前本地验证**：在 Mac 上用 Headless Chrome 对离线 Pyodide Web Worker + 全部 `/api/*` 端点（含 `/api/refresh` 全量合并持久化）+ iPhone Air `420×912` 视口渲染完成自动化验证。
   - **云端编译交付**：通过 `gh` 创建私有库、推送触发 GitHub Actions、持续排查直到编译通过，并将构建产出的 `PL5-Analyzer-iPhoneAir-unsigned.ipa` 自动下载保存到本机 `/Users/lixing/Desktop/wodshi/dist/PL5-Analyzer-iPhoneAir-unsigned.ipa`。
5. **免费自签安装文档 (`ios_app/INSTALL_IPHONE_AIR.md`)**：
   - 提供面向用户的中文傻瓜式安装说明：如何用 Mac 上已装的 **爱思助手（i4Tools）** 或 **Sideloadly / SideStore** 使用免费 Apple ID 给 `.ipa` 签名并装到 iPhone Air、如何在 iPhone「设置 → 通用 → VPN 与设备管理」信任证书，以及 7 天续签提醒。

---

## 5. 待实现阶段由构建者自行决定的细节

以下实现级细节留给实现与计划阶段落地，无需用户拍板：
- Pyodide 具体稳定版本号（在 `0.27.x` / `0.29.x` / `314.x` 中选取 `numpy + scipy + scikit-learn + pandas` 锁定依赖最完整、总包体最小且在 Chromium/WebKit 验证通过的一版）。
- Swift 轻量本地 HTTP 服务的内部类划分与请求解析细节（基于 `NWListener`，支持并发 GET/PUT 与 `Range`/大文件流式响应）。
- `project.yml` 具体编译选项与 GitHub Actions 缓存键策略。
- 前端在 `420×912` 视口下的像素级 CSS 微调。

---

## 6. 风险与应对

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| 全量 7,807 期 ML 回测在 iOS `WKWebView` WASM 环境下内存峰值过高触发进程终止 | 页面短暂白屏重启 | 1) 单线程 BLAS + 每次任务后 `gc.collect()`；2) Pyodide 运行在独立 Web Worker；3) 监听 `webViewWebContentProcessDidTerminate` 提供一键恢复提示；4) 实测 iPhone Air（12GB RAM）并验证默认回测期数下的峰值内存 |
| Pyodide 首次冷启动加载 `scipy + scikit-learn` 较慢（约 5~10 秒） | 打开 App 等待感强 | 两阶段启动：先只用标准库在 2~4 秒内秒开历史看板，后台静默预热科学计算库并在顶部状态条显示进度 |
| `kaijiang.500.com` 旧 TLS / 64KB 截断导致刷新失败 | 无法更新最新开奖 | Swift 原生 `URLSession` 代理抓取并实现与 `pl5_fetch_and_analyze.py` 一致的 Range 分块续传与自动回退本地缓存 |
| 免费 Apple ID 签名 7 天到期 | 过期后打不开 App | 安装指南明确说明爱思助手 / SideStore 自动续签流程；本地数据存在沙盒 `Application Support`，同 Bundle ID 覆盖重签不会丢失已刷新数据 |
