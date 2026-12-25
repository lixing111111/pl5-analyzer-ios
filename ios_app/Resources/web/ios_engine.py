"""Offline iOS Pyodide engine adapter for PL5 Analyzer.

Reuses the root pl5_*.py modules synchronously (no POSIX threads or subprocesses),
manages full-history refresh merging, and returns updated data files for atomic
persistence into the iOS app sandbox.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

_DATA_DIR: Path | None = None

_PERSIST_FILENAMES = (
    "pl5_history.json",
    "pl5_history.csv",
    "pl5_history_full.json",
    "pl5_history_full.csv",
)


def _install_pyodide_stdlib_shims() -> None:
    """Install minimal stdlib shims for modules stripped from Pyodide (e.g. ssl)."""
    if "ssl" in sys.modules:
        return
    if importlib.util.find_spec("ssl") is not None:
        return

    ssl_shim = types.ModuleType("ssl")

    class SSLError(OSError):
        pass

    class SSLContext:
        def set_ciphers(self, _ciphers: str) -> None:
            pass

    def create_default_context(*_args: Any, **_kwargs: Any) -> SSLContext:
        return SSLContext()

    ssl_shim.SSLError = SSLError  # type: ignore[attr-defined]
    ssl_shim.SSLContext = SSLContext  # type: ignore[attr-defined]
    ssl_shim.create_default_context = create_default_context  # type: ignore[attr-defined]
    sys.modules["ssl"] = ssl_shim


def _sync_module_paths(data_dir: Path) -> None:
    """Keep module-level DATA_DIR / path constants aligned with data_dir."""
    import pl5_fetch_and_analyze
    import pl5_web_app

    pl5_fetch_and_analyze.DATA_DIR = data_dir
    pl5_web_app.DATA_DIR = data_dir
    pl5_web_app.JSON_PATH = data_dir / "pl5_history.json"
    pl5_web_app.CSV_PATH = data_dir / "pl5_history.csv"
    pl5_web_app.FULL_JSON_PATH = data_dir / "pl5_history_full.json"
    pl5_web_app.FULL_CSV_PATH = data_dir / "pl5_history_full.csv"
    pl5_web_app.PID_PATH = data_dir / ".pl5_web_app.pid"


def _sync_sci_module_paths(data_dir: Path) -> None:
    """Ensure lazily-imported scientific modules point at data_dir."""
    import sys

    for mod_name in ("pl5_ml_predictor", "pl5_recent_patterns", "pl5_combined_fusion"):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if hasattr(mod, "DATA_DIR"):
            setattr(mod, "DATA_DIR", data_dir)
        if hasattr(mod, "JSON_PATH"):
            setattr(mod, "JSON_PATH", data_dir / "pl5_history.json")
        if hasattr(mod, "FULL_JSON_PATH"):
            setattr(mod, "FULL_JSON_PATH", data_dir / "pl5_history_full.json")


def init_engine(data_dir: str) -> dict[str, Any]:
    """Configure runtime env vars and load stdlib dashboard modules."""
    global _DATA_DIR

    resolved = Path(data_dir).expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)

    os.environ["PL5_IOS"] = "1"
    os.environ["PL5_ANDROID"] = "1"
    os.environ["PL5_DATA_DIR"] = str(resolved)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    _DATA_DIR = resolved
    _install_pyodide_stdlib_shims()
    _sync_module_paths(resolved)
    _sync_sci_module_paths(resolved)

    return {
        "status": "ok",
        "data_dir": str(resolved),
        "ios": True,
    }


def _require_data_dir() -> Path:
    if _DATA_DIR is None:
        raise RuntimeError("iOS engine has not been initialized; call init_engine() first.")
    _sync_module_paths(_DATA_DIR)
    _sync_sci_module_paths(_DATA_DIR)
    return _DATA_DIR


def merge_into_full_history(
    existing_records: list[Any],
    fresh_records: list[Any],
) -> list[Any]:
    """Merge existing and freshly fetched DrawRecord lists with dedup & desc sort."""
    import pl5_fetch_and_analyze

    merged, _ = pl5_fetch_and_analyze.validate_records([*fresh_records, *existing_records])
    return merged


def _parse_json_body(body_json: str) -> dict[str, Any]:
    raw_text = (body_json or "").strip() or "{}"
    if len(raw_text.encode("utf-8")) > 1024 * 1024:
        raise ValueError("请求体大小超出允许范围。")
    params = json.loads(raw_text)
    if not isinstance(params, dict):
        raise ValueError("请求体必须为 JSON 对象。")
    return params


def _handle_refresh(
    data_dir: Path,
    upstream_xml_bytes: bytes | None,
    upstream_error: str | None,
) -> dict[str, Any]:
    import pl5_fetch_and_analyze
    import pl5_web_app

    try:
        if upstream_error:
            raise RuntimeError(upstream_error)
        if not upstream_xml_bytes:
            raise ValueError("在线接口返回空响应。")

        xml_text = upstream_xml_bytes.decode("utf-8", errors="ignore")
        parsed = pl5_fetch_and_analyze._parse_xml_records(xml_text)
        fresh_validated, _ = pl5_fetch_and_analyze.validate_records(parsed)
        if not fresh_validated:
            raise ValueError("在线接口未解析出有效开奖记录。")

        # Load existing local records (both full and 90-draw cache) before writing
        existing_full: list[Any] = []
        full_json = data_dir / pl5_fetch_and_analyze.FULL_JSON_FILENAME
        hist_json = data_dir / "pl5_history.json"
        if full_json.is_file():
            try:
                existing_full.extend(pl5_fetch_and_analyze.load_records_from_json(full_json))
            except Exception:
                pass
        if hist_json.is_file():
            try:
                existing_full.extend(pl5_fetch_and_analyze.load_records_from_json(hist_json))
            except Exception:
                pass

        merged_full = merge_into_full_history(existing_full, fresh_validated)
        latest_90 = merged_full[: pl5_fetch_and_analyze.MAX_RECORDS]

        pl5_fetch_and_analyze.save_records(latest_90, data_dir)
        pl5_fetch_and_analyze.save_full_records(merged_full, data_dir)

        persist_files: dict[str, str] = {}
        for fname in _PERSIST_FILENAMES:
            fpath = data_dir / fname
            if fpath.is_file():
                persist_files[fname] = fpath.read_text(encoding="utf-8")

        payload = pl5_web_app.build_summary(latest_90)
        payload.update(
            {
                "data_source": "online",
                "fallback": False,
                "warning": None,
                "full_history_count": len(merged_full),
            }
        )
        return {"status": 200, "payload": payload, "persist_files": persist_files}
    except Exception as exc:
        try:
            cached, source_desc = pl5_web_app.load_cached_records(limit=90)
            payload = pl5_web_app.build_summary(cached)
            payload.update(
                {
                    "data_source": source_desc,
                    "fallback": True,
                    "warning": (
                        f"在线抓取最新开奖数据失败（{exc}），已优雅回退使用"
                        f"{source_desc}（共 {len(cached)} 期）。"
                    ),
                }
            )
            return {"status": 200, "payload": payload, "persist_files": {}}
        except Exception as cache_exc:
            return {
                "status": 503,
                "payload": {
                    "error": f"在线抓取失败（{exc}），且本地缓存不可用（{cache_exc}）。"
                },
                "persist_files": {},
            }


def _handle_ml_predict(data_dir: Path, body_json: str) -> dict[str, Any]:
    import pl5_web_app

    try:
        params = _parse_json_body(body_json)
        full_history = bool(params.get("full_history", False))
        raw_win = params.get("train_window")
        if isinstance(raw_win, bool):
            raise ValueError("train_window 必须为正整数。")
        train_window = None if full_history else (90 if raw_win is None else int(raw_win))
        if train_window is not None and train_window <= 0:
            raise ValueError("train_window 必须为正整数。")
        include_backtest = bool(params.get("include_backtest", True))
        raw_bt_draws = params.get("backtest_draws")
        backtest_draws: int | None = None
        if raw_bt_draws is not None and raw_bt_draws != "":
            if isinstance(raw_bt_draws, bool):
                raise ValueError("backtest_draws 必须为正整数。")
            backtest_draws = int(raw_bt_draws)
            if backtest_draws <= 0:
                raise ValueError("backtest_draws 必须为正整数。")
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        return {"status": 400, "payload": {"error": str(exc)}, "persist_files": {}}

    try:
        if not full_history and not pl5_web_app.JSON_PATH.exists():
            pl5_web_app.load_local_records_with_meta()

        import pl5_ml_predictor  # noqa: PLC0415

        _sync_sci_module_paths(data_dir)

        use_full_cache = bool(full_history and pl5_web_app.FULL_JSON_PATH.exists())
        eff_window = None if (full_history or use_full_cache) else (90 if train_window is None else train_window)

        if full_history and not use_full_cache:
            # Offline iOS cannot fetch full online history directly from Python; fall back to 90-draw cache
            cached_records, source_desc = pl5_web_app.load_cached_records(limit=90)
            fallback_win = min(90, len(cached_records))
            result = pl5_ml_predictor.optimize_and_predict(
                json_path=pl5_web_app.JSON_PATH,
                train_window=fallback_win,
                full_history=False,
                include_backtest=include_backtest,
                backtest_draws=backtest_draws,
                use_full_cache=False,
            )
            result["fallback"] = True
            result["data_source"] = source_desc
            result["warning"] = f"本地全量缓存缺失，已自动回退使用{source_desc}（{fallback_win} 期）完成计算。"
        else:
            result = pl5_ml_predictor.optimize_and_predict(
                json_path=pl5_web_app.JSON_PATH,
                train_window=eff_window,
                full_history=full_history,
                include_backtest=include_backtest,
                backtest_draws=backtest_draws,
                use_full_cache=use_full_cache,
            )
            result.setdefault(
                "data_source",
                "local_full_cache" if use_full_cache else "local_90_cache",
            )
            result.setdefault("fallback", False)

        if not isinstance(result, dict):
            raise RuntimeError("模型输出格式异常：预期 JSON 对象。")
        return {"status": 200, "payload": result, "persist_files": {}}
    except Exception as exc:
        return {"status": 500, "payload": {"error": str(exc)}, "persist_files": {}}
    finally:
        gc.collect()


def _handle_recent_patterns(data_dir: Path, method: str, body_json: str) -> dict[str, Any]:
    import pl5_web_app

    validated: dict[str, Any] = {}
    if method == "POST":
        try:
            params = _parse_json_body(body_json)
            validated = pl5_web_app._parse_recent_patterns_params(params)
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            return {"status": 400, "payload": {"error": str(exc)}, "persist_files": {}}

    try:
        import pl5_recent_patterns  # noqa: PLC0415

        _sync_sci_module_paths(data_dir)
        result = pl5_recent_patterns.evaluate_recent_patterns(
            window=validated.get("window", 20),
            horizon=validated.get("horizon", 3),
            use_full_cache=validated.get("use_full_cache", True),
            include_oos_backtest=validated.get("include_oos_backtest", True),
            backtest_draws=validated.get("backtest_draws", 200),
            top_k=validated.get("top_k", 10),
            out_dir=data_dir,
        )
        if not isinstance(result, dict):
            raise RuntimeError("近期规律引擎返回格式异常：预期 dict。")
        return {"status": 200, "payload": result, "persist_files": {}}
    except Exception as exc:
        return {"status": 500, "payload": {"error": str(exc)}, "persist_files": {}}
    finally:
        gc.collect()


def _handle_combined_fusion(data_dir: Path, method: str, body_json: str) -> dict[str, Any]:
    import pl5_web_app

    validated: dict[str, Any] = {}
    if method == "POST":
        try:
            params = _parse_json_body(body_json)
            validated = pl5_web_app._parse_combined_fusion_params(params)
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            return {"status": 400, "payload": {"error": str(exc)}, "persist_files": {}}

    try:
        import pl5_combined_fusion  # noqa: PLC0415

        _sync_sci_module_paths(data_dir)
        result = pl5_combined_fusion.evaluate_combined_fusion(
            window=validated.get("window", 20),
            horizon=validated.get("horizon", 3),
            gamma=validated.get("gamma", 1.0),
            use_full_cache=validated.get("use_full_cache", True),
            include_oos_backtest=validated.get("include_oos_backtest", True),
            backtest_draws=validated.get("backtest_draws", 200),
            out_dir=data_dir,
        )
        if not isinstance(result, dict):
            raise RuntimeError("全栈融合引擎返回格式异常：预期 dict。")
        return {"status": 200, "payload": result, "persist_files": {}}
    except Exception as exc:
        return {"status": 500, "payload": {"error": str(exc)}, "persist_files": {}}
    finally:
        gc.collect()


def handle_request(
    method: str,
    path: str,
    body_json: str = "{}",
    upstream_xml_bytes: bytes | None = None,
    upstream_error: str | None = None,
) -> dict[str, Any]:
    """Dispatch an intercepted /api/* request synchronously and return JSON-serializable result."""
    data_dir = _require_data_dir()
    verb = (method or "GET").strip().upper()
    clean_path = (path or "").split("?", 1)[0].strip()

    if verb == "GET" and clean_path == "/api/health":
        return {
            "status": 200,
            "payload": {"status": "ok", "ios": True, "offline": True},
            "persist_files": {},
        }

    if verb == "GET" and clean_path == "/api/data":
        import pl5_web_app

        try:
            records, meta = pl5_web_app.load_local_records_with_meta()
            payload = pl5_web_app.build_summary(records)
            payload.update(meta)
            return {"status": 200, "payload": payload, "persist_files": {}}
        except Exception as exc:
            return {"status": 500, "payload": {"error": str(exc)}, "persist_files": {}}

    if verb == "POST" and clean_path == "/api/refresh":
        return _handle_refresh(data_dir, upstream_xml_bytes, upstream_error)

    if verb == "POST" and clean_path == "/api/ml_predict":
        return _handle_ml_predict(data_dir, body_json)

    if verb in ("GET", "POST") and clean_path == "/api/recent_patterns":
        return _handle_recent_patterns(data_dir, verb, body_json)

    if verb in ("GET", "POST") and clean_path == "/api/combined_fusion":
        return _handle_combined_fusion(data_dir, verb, body_json)

    if verb == "POST" and clean_path == "/api/shutdown":
        return {"status": 200, "payload": {"status": "noop_ios"}, "persist_files": {}}

    return {"status": 404, "payload": {"error": f"未知接口: {verb} {clean_path}"}, "persist_files": {}}


def _is_js_null(value: Any) -> bool:
    return value is None or type(value).__name__ == "JsNull"


def handle_request_json(
    method: str,
    path: str,
    body_json: str = "{}",
    upstream_xml_bytes: Any = None,
    upstream_error: Any = None,
) -> str:
    """Wrapper for Pyodide JS bridge returning a single JSON string (avoids PyProxy leaks)."""
    raw_bytes: bytes | None = None
    if not _is_js_null(upstream_xml_bytes):
        if isinstance(upstream_xml_bytes, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(upstream_xml_bytes)
        elif hasattr(upstream_xml_bytes, "to_bytes"):
            raw_bytes = upstream_xml_bytes.to_bytes()
        else:
            raw_bytes = bytes(upstream_xml_bytes)

    clean_error: str | None = None if _is_js_null(upstream_error) else str(upstream_error)

    result = handle_request(
        method=method,
        path=path,
        body_json=body_json,
        upstream_xml_bytes=raw_bytes,
        upstream_error=clean_error,
    )
    return json.dumps(result, ensure_ascii=False, allow_nan=False)
