#!/usr/bin/env python3
"""本地 Web 可视化界面服务：支持在线一键刷新最新排列五开奖数据并展示前四位统计看板。"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import errno
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pl5_fetch_and_analyze
from pl5_fetch_and_analyze import DrawRecord, fetch_history, save_records

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["PL5_DATA_DIR"]).resolve() if os.environ.get("PL5_DATA_DIR") else BASE_DIR
VENV_DIR = BASE_DIR / ".venv"
VENV_PYTHON = VENV_DIR / "bin" / "python"
JSON_PATH = DATA_DIR / "pl5_history.json"
CSV_PATH = DATA_DIR / "pl5_history.csv"
FULL_JSON_PATH = DATA_DIR / "pl5_history_full.json"
FULL_CSV_PATH = DATA_DIR / "pl5_history_full.csv"
PID_PATH = DATA_DIR / ".pl5_web_app.pid"
HOST = "127.0.0.1"
PORT = 8765
DEFAULT_PORT = PORT
ML_TIMEOUT_LOCAL = 90
ML_TIMEOUT_FULL = 180
PATTERN_TIMEOUT_SECONDS = 30
FUSION_TIMEOUT_SECONDS = 30
MAX_REQUEST_BYTES = 1024 * 1024
_ML_SEMAPHORE = threading.BoundedSemaphore(2)
_PATTERN_SEMAPHORE = threading.BoundedSemaphore(2)
_FUSION_SEMAPHORE = threading.BoundedSemaphore(2)


def ensure_venv() -> None:
    """若存在项目 .venv 且当前未处于其中，则自动切换到 .venv Python 解释器。"""
    if os.environ.get("PL5_ANDROID") == "1":
        return
    if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != VENV_DIR.resolve():
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])


class ReusableHTTPServer(ThreadingHTTPServer):
    """允许快速重启复用端口的 HTTP 服务。"""

    allow_reuse_address = True
    daemon_threads = True


def _normalize_records(records: list[DrawRecord], limit: int = 90) -> list[DrawRecord]:
    """对开奖记录按期号去重、校验前四位范围并按开奖时间倒序截断。"""
    dedup: dict[str, DrawRecord] = {}
    for rec in records:
        if not rec.issue or len(rec.digits) < 4:
            continue
        front4 = tuple(int(d) for d in rec.digits[:4])
        if any(d < 0 or d > 9 for d in front4):
            continue
        dedup[str(rec.issue)] = DrawRecord(
            issue=str(rec.issue),
            opentime=str(rec.opentime or ""),
            digits=(front4[0], front4[1], front4[2], front4[3]),
        )
    ordered = sorted(dedup.values(), key=lambda r: (r.opentime, r.issue), reverse=True)
    return ordered[:limit] if limit > 0 else ordered


def _parse_json_records(path: Path, limit: int = 90) -> list[DrawRecord]:
    """从本地 JSON 文件解析开奖记录。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} 格式异常：根节点非列表。")
    parsed: list[DrawRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        digits = item.get("digits") or []
        if len(digits) < 4:
            continue
        parsed.append(
            DrawRecord(
                issue=str(item.get("issue") or "").strip(),
                opentime=str(item.get("opentime") or "").strip(),
                digits=(int(digits[0]), int(digits[1]), int(digits[2]), int(digits[3])),
            )
        )
    records = _normalize_records(parsed, limit=limit)
    if not records:
        raise ValueError(f"{path.name} 中无有效开奖记录。")
    return records


def _parse_csv_records(path: Path, limit: int = 90) -> list[DrawRecord]:
    """从本地 CSV 文件解析开奖记录。"""
    parsed: list[DrawRecord] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path.name} 为空。")
        for row in reader:
            if len(row) < 6:
                continue
            parsed.append(
                DrawRecord(
                    issue=str(row[0]).strip(),
                    opentime=str(row[1]).strip(),
                    digits=(int(row[2]), int(row[3]), int(row[4]), int(row[5])),
                )
            )
    records = _normalize_records(parsed, limit=limit)
    if not records:
        raise ValueError(f"{path.name} 中无有效开奖记录。")
    return records


def load_cached_records(limit: int = 90) -> tuple[list[DrawRecord], str]:
    """按优先级从本地 90 期/全量缓存读取开奖记录，返回 (records, 缓存来源说明)。"""
    errors: list[str] = []

    if JSON_PATH.exists():
        try:
            return _parse_json_records(JSON_PATH, limit=limit), "本地 90 期 JSON 缓存"
        except Exception as exc:
            errors.append(f"{JSON_PATH.name}: {exc}")

    load_full_fn = getattr(pl5_fetch_and_analyze, "load_full_history", None)
    if callable(load_full_fn):
        try:
            full_records = load_full_fn(refresh=False, out_dir=DATA_DIR)
            normed = _normalize_records(list(full_records), limit=limit)
            if normed:
                return normed, "本地全量历史缓存"
        except Exception as exc:
            errors.append(f"load_full_history: {exc}")

    if FULL_JSON_PATH.exists():
        try:
            return _parse_json_records(FULL_JSON_PATH, limit=limit), "本地全量 JSON 缓存"
        except Exception as exc:
            errors.append(f"{FULL_JSON_PATH.name}: {exc}")

    if CSV_PATH.exists():
        try:
            return _parse_csv_records(CSV_PATH, limit=limit), "本地 90 期 CSV 缓存"
        except Exception as exc:
            errors.append(f"{CSV_PATH.name}: {exc}")

    if FULL_CSV_PATH.exists():
        try:
            return _parse_csv_records(FULL_CSV_PATH, limit=limit), "本地全量 CSV 缓存"
        except Exception as exc:
            errors.append(f"{FULL_CSV_PATH.name}: {exc}")

    detail = "；".join(errors) if errors else "未找到任何本地缓存文件"
    raise FileNotFoundError(f"无可用本地历史缓存（{detail}）")


def load_local_records_with_meta() -> tuple[list[DrawRecord], dict[str, Any]]:
    """加载本地最新 90 期缓存；若缺失或损坏则尝试在线抓取并优雅回退到本地其他缓存。"""
    if JSON_PATH.exists():
        try:
            records = _parse_json_records(JSON_PATH, limit=90)
            return records, {"data_source": "local_90_json", "fallback": False, "warning": None}
        except Exception as json_exc:
            local_err = str(json_exc)
    else:
        local_err = "本地 90 期缓存不存在"

    try:
        records = _normalize_records(fetch_history(), limit=90)
        if not records:
            raise ValueError("在线接口返回空开奖记录。")
        save_records(records, DATA_DIR)
        return records, {"data_source": "online", "fallback": False, "warning": None}
    except Exception as fetch_exc:
        try:
            cached, source_desc = load_cached_records(limit=90)
            return cached, {
                "data_source": source_desc,
                "fallback": True,
                "warning": f"主缓存不可用（{local_err}）且在线抓取失败（{fetch_exc}），已自动回退使用{source_desc}（共 {len(cached)} 期）。",
            }
        except Exception as cache_exc:
            raise RuntimeError(
                f"无法加载开奖数据：主缓存异常（{local_err}），在线抓取失败（{fetch_exc}），且本地备用缓存不可用（{cache_exc}）。"
            ) from cache_exc


def load_local_records() -> list[DrawRecord]:
    """从本地 JSON 加载缓存数据（仅保留最新 90 期前四位）；若不可用则自动在线抓取或回退备用缓存。"""
    records, _ = load_local_records_with_meta()
    return records


def build_summary(records: list[DrawRecord]) -> dict[str, Any]:
    """构建前端看板所需的统计摘要 JSON（最新 90 期，不含个位）。"""
    if not records:
        raise ValueError("暂无历史开奖数据。")

    windows = sorted({w for w in (30, 60) if w < len(records)} | {len(records)})
    win_stats: dict[str, list[list[int]]] = {}
    for w in windows:
        sub = records[:w]
        pos_list: list[list[int]] = []
        for pos in range(4):
            c = Counter(r.digits[pos] for r in sub)
            pos_list.append([c.get(d, 0) for d in range(10)])
        win_stats[str(w)] = pos_list

    omissions: list[list[int]] = []
    for pos in range(4):
        om: dict[int, int] = {}
        for idx, rec in enumerate(records):
            d = rec.digits[pos]
            if d not in om:
                om[d] = idx
            if len(om) == 10:
                break
        omissions.append([om.get(d, len(records)) for d in range(10)])

    return {
        "total": len(records),
        "latest": {
            "issue": records[0].issue,
            "opentime": records[0].opentime,
            "digits": list(records[0].digits),
        },
        "earliest": {
            "issue": records[-1].issue,
            "opentime": records[-1].opentime,
            "digits": list(records[-1].digits),
        },
        "omissions": omissions,
        "windows": win_stats,
        "recent": [
            {
                "issue": r.issue,
                "opentime": r.opentime,
                "digits": list(r.digits),
            }
            for r in records
        ],
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no, viewport-fit=cover" />
  <title>排列五 · 前四位分析助手</title>
  <style>
    :root {
      --bg-deep: #040711;
      --bg-mid: #080f20;
      --surface: rgba(11, 19, 36, 0.78);
      --surface-strong: rgba(8, 15, 30, 0.9);
      --surface-sub: rgba(13, 23, 44, 0.68);
      --border: rgba(56, 189, 248, 0.18);
      --border-soft: rgba(148, 163, 184, 0.16);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --dim: #64748b;
      --cyan: #22d3ee;
      --indigo: #6366f1;
      --emerald: #34d399;
      --amber: #f59e0b;
      --rose: #fb7185;
      --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
      --font-mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; }

    html {
      color-scheme: dark;
      scroll-behavior: smooth;
    }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: var(--font-sans);
      font-size: 14px;
      line-height: 1.55;
      color: var(--text);
      background: linear-gradient(160deg, var(--bg-deep) 0%, var(--bg-mid) 58%, #050a18 100%);
      padding: 20px 18px 44px;
      position: relative;
      overflow-x: hidden;
      -webkit-font-smoothing: antialiased;
    }

    /* Ambient sci-fi grid + radial plasma auras */
    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 0;
      background-image:
        linear-gradient(rgba(34, 211, 238, 0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(34, 211, 238, 0.045) 1px, transparent 1px);
      background-size: 38px 38px;
      mask-image: radial-gradient(ellipse 85% 75% at 50% 25%, #000 35%, transparent 100%);
      -webkit-mask-image: radial-gradient(ellipse 85% 75% at 50% 25%, #000 35%, transparent 100%);
    }

    body::after {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      z-index: 0;
      background:
        radial-gradient(680px circle at 12% 8%, rgba(34, 211, 238, 0.13), transparent 62%),
        radial-gradient(640px circle at 88% 18%, rgba(99, 102, 241, 0.13), transparent 62%),
        radial-gradient(560px circle at 52% 92%, rgba(52, 211, 153, 0.07), transparent 65%);
    }

    /* Sleek scrollbars */
    ::-webkit-scrollbar { width: 7px; height: 7px; }
    ::-webkit-scrollbar-track { background: rgba(4, 7, 17, 0.8); }
    ::-webkit-scrollbar-thumb {
      background: rgba(34, 211, 238, 0.28);
      border-radius: 999px;
      border: 1px solid rgba(34, 211, 238, 0.15);
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(34, 211, 238, 0.5); }

    .wrap {
      position: relative;
      z-index: 1;
      width: 100%;
      max-width: 1200px;
      min-width: 0;
      margin: 0 auto;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 18px;
    }

    [style*="display:grid"],
    [style*="display: grid"] {
      grid-template-columns: minmax(0, 1fr);
      width: 100%;
      min-width: 0;
    }

    .wrap > *,
    .tab-pane > *,
    .card,
    .card > *,
    .sub-panel,
    .sub-panel > *,
    .hero-panel > *,
    .hero-box,
    .kpi-card,
    .slot,
    .grid2 > *,
    .grid3 > *,
    .grid4 > *,
    .hero-grid > *,
    .table-viewport,
    details.advanced-box,
    .advanced-body > *,
    [style*="display:grid"] > *,
    [style*="display: grid"] > *,
    .row > * {
      min-width: 0;
      max-width: 100%;
    }

    /* Glassmorphic HUD card with luminous top rim */
    .card {
      position: relative;
      background: var(--surface);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow:
        0 14px 36px rgba(2, 6, 23, 0.62),
        inset 0 1px 0 rgba(255, 255, 255, 0.06);
      overflow: hidden;
    }

    .card::before {
      content: "";
      position: absolute;
      left: 10%;
      right: 10%;
      top: 0;
      height: 1px;
      background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.72), rgba(99, 102, 241, 0.72), transparent);
      pointer-events: none;
    }

    /* HUD corner reticle brackets on primary hero containers */
    .hud-reticle {
      background-image:
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75)),
        linear-gradient(rgba(34, 211, 238, 0.75), rgba(34, 211, 238, 0.75));
      background-repeat: no-repeat;
      background-size: 14px 2px, 2px 14px, 14px 2px, 2px 14px, 14px 2px, 2px 14px, 14px 2px, 2px 14px;
      background-position:
        top left, top left,
        top right, top right,
        bottom left, bottom left,
        bottom right, bottom right;
    }

    .row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }

    .mono {
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }

    .num { font-variant-numeric: tabular-nums; }

    /* Command Header */
    .hud-kicker {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 8px;
      flex-wrap: wrap;
    }

    .hud-tag {
      font-family: var(--font-mono);
      font-size: 11px;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      color: var(--cyan);
      opacity: 0.9;
    }

    .beacon {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 3px 10px;
      border-radius: 999px;
      font-family: var(--font-mono);
      font-size: 11px;
      letter-spacing: 0.08em;
      border: 1px solid rgba(52, 211, 153, 0.42);
      background: rgba(52, 211, 153, 0.1);
      color: #6ee7b7;
    }

    .beacon.computing {
      border-color: rgba(34, 211, 238, 0.55);
      background: rgba(34, 211, 238, 0.14);
      color: #67e8f9;
    }

    .beacon.error {
      border-color: rgba(251, 113, 133, 0.5);
      background: rgba(251, 113, 133, 0.14);
      color: #fda4af;
    }

    .beacon-dot {
      width: 7px;
      height: 7px;
      border-radius: 999px;
      background: currentColor;
      box-shadow: 0 0 10px currentColor;
      animation: beaconPulse 2.1s ease-in-out infinite;
    }

    .beacon.computing .beacon-dot {
      animation: beaconPulse 0.85s ease-in-out infinite;
    }

    .hud-title {
      margin: 0 0 8px 0;
      font-size: 22px;
      font-weight: 700;
      letter-spacing: 0.02em;
      background: linear-gradient(95deg, #f8fafc 0%, #a5f3fc 52%, #a5b4fc 100%);
      -webkit-background-clip: text;
      background-clip: text;
      color: transparent;
    }

    .meta-strip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      padding: 4px 10px;
      border-radius: 8px;
      background: rgba(15, 23, 42, 0.7);
      border: 1px solid rgba(148, 163, 184, 0.16);
      font-family: var(--font-mono);
      font-size: 12px;
      color: #cbd5e1;
      font-variant-numeric: tabular-nums;
    }

    /* Futuristic Controls & Buttons */
    .btn {
      position: relative;
      overflow: hidden;
      background: linear-gradient(135deg, rgba(14, 165, 233, 0.92), rgba(99, 102, 241, 0.92));
      color: #f8fafc;
      border: 1px solid rgba(103, 232, 249, 0.45);
      border-radius: 9px;
      padding: 8px 15px;
      font-size: 13px;
      font-weight: 600;
      letter-spacing: 0.02em;
      cursor: pointer;
      box-shadow: 0 0 18px rgba(34, 211, 238, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.22);
      transition: transform 0.16s ease, box-shadow 0.2s ease, border-color 0.2s ease, background 0.2s ease;
    }

    .btn::after {
      content: "";
      position: absolute;
      top: 0;
      left: -120%;
      width: 65%;
      height: 100%;
      background: linear-gradient(100deg, transparent, rgba(255, 255, 255, 0.28), transparent);
      transform: skewX(-22deg);
      transition: left 0.45s ease;
      pointer-events: none;
    }

    .btn:hover:not(:disabled)::after { left: 145%; }

    .btn:hover:not(:disabled) {
      transform: translateY(-1px);
      box-shadow: 0 0 24px rgba(34, 211, 238, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.3);
      border-color: rgba(165, 243, 252, 0.72);
    }

    .btn:active:not(:disabled) { transform: translateY(0); }

    .btn.secondary {
      background: rgba(15, 23, 42, 0.78);
      border: 1px solid rgba(56, 189, 248, 0.26);
      color: #e2e8f0;
      font-weight: 500;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }

    .btn.secondary:hover:not(:disabled) {
      border-color: rgba(34, 211, 238, 0.6);
      background: rgba(15, 23, 42, 0.94);
      box-shadow: 0 0 14px rgba(34, 211, 238, 0.16);
    }

    .btn.danger {
      background: rgba(251, 113, 133, 0.1);
      border: 1px solid rgba(251, 113, 133, 0.42);
      color: #fda4af;
      box-shadow: none;
    }

    .btn.danger:hover:not(:disabled) {
      background: rgba(251, 113, 133, 0.2);
      border-color: rgba(251, 113, 133, 0.78);
      box-shadow: 0 0 16px rgba(251, 113, 133, 0.24);
    }

    select.btn.secondary {
      appearance: none;
      -webkit-appearance: none;
      padding-right: 28px;
      background-image: linear-gradient(45deg, transparent 50%, #22d3ee 50%), linear-gradient(135deg, #22d3ee 50%, transparent 50%);
      background-position: calc(100% - 14px) 50%, calc(100% - 9px) 50%;
      background-size: 5px 5px, 5px 5px;
      background-repeat: no-repeat;
    }

    select.btn.secondary option {
      background: #0b1324;
      color: #f1f5f9;
    }

    .btn:disabled {
      opacity: 0.58;
      cursor: wait;
      transform: none;
    }

    /* 3D Glowing Glass Spheres */
    .orb-stack {
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
    }

    .orb-pos {
      font-size: 10px;
      font-family: var(--font-mono);
      color: var(--muted);
      letter-spacing: 0.04em;
    }

    .ball {
      position: relative;
      width: 38px;
      height: 38px;
      border-radius: 999px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 16px;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      color: #f8fafc;
      background: radial-gradient(circle at 32% 28%, #67e8f9 0%, #0284c7 46%, #1e1b4b 100%);
      border: 1px solid rgba(165, 243, 252, 0.52);
      box-shadow:
        0 0 16px rgba(34, 211, 238, 0.35),
        0 0 0 3px rgba(34, 211, 238, 0.1),
        inset 0 -4px 8px rgba(2, 6, 23, 0.55),
        inset 0 2px 5px rgba(255, 255, 255, 0.45);
      text-shadow: 0 1px 4px rgba(2, 6, 23, 0.65);
    }

    .ball.accent {
      background: radial-gradient(circle at 32% 28%, #6ee7b7 0%, #059669 48%, #064e3b 100%);
      border-color: rgba(110, 231, 183, 0.6);
      box-shadow:
        0 0 18px rgba(52, 211, 153, 0.42),
        0 0 0 3px rgba(52, 211, 153, 0.12),
        inset 0 -4px 8px rgba(2, 6, 23, 0.55),
        inset 0 2px 5px rgba(255, 255, 255, 0.45);
    }

    .ball.indigo {
      background: radial-gradient(circle at 32% 28%, #a5b4fc 0%, #4f46e5 50%, #1e1b4b 100%);
      border-color: rgba(165, 180, 252, 0.55);
      box-shadow:
        0 0 16px rgba(99, 102, 241, 0.4),
        0 0 0 3px rgba(99, 102, 241, 0.12),
        inset 0 -4px 8px rgba(2, 6, 23, 0.55),
        inset 0 2px 5px rgba(255, 255, 255, 0.42);
    }

    .ball.sm { width: 32px; height: 32px; font-size: 14px; }
    .ball.lg { width: 48px; height: 48px; font-size: 21px; }

    .ball.hero {
      width: 62px;
      height: 62px;
      font-size: 27px;
      background: radial-gradient(circle at 32% 26%, #a7f3d0 0%, #10b981 44%, #065f46 100%);
      border: 1.5px solid rgba(167, 243, 208, 0.8);
      box-shadow:
        0 0 28px rgba(52, 211, 153, 0.55),
        0 0 0 5px rgba(52, 211, 153, 0.14),
        inset 0 -6px 12px rgba(2, 6, 23, 0.55),
        inset 0 3px 6px rgba(255, 255, 255, 0.52);
    }

    /* Grids & Panels */
    .grid4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(242px, 100%), 1fr)); gap: 13px; }
    .grid3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr)); gap: 14px; }

    .sub-panel {
      background: var(--surface-sub);
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      padding: 15px;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }

    .slot {
      position: relative;
      background: linear-gradient(180deg, rgba(13, 23, 44, 0.82), rgba(7, 13, 27, 0.92));
      border: 1px solid rgba(56, 189, 248, 0.18);
      border-radius: 12px;
      padding: 14px 12px;
      text-align: center;
      display: flex;
      flex-direction: column;
      gap: 9px;
      transition: border-color 0.2s ease, transform 0.2s ease;
    }

    .slot:hover {
      border-color: rgba(34, 211, 238, 0.44);
      transform: translateY(-1px);
    }

    /* Hero Unordered Telemetry Panel */
    .hero-panel {
      position: relative;
      width: 100%;
      min-width: 0;
      background:
        radial-gradient(520px circle at 10% 0%, rgba(52, 211, 153, 0.14), transparent 60%),
        radial-gradient(520px circle at 92% 10%, rgba(34, 211, 238, 0.12), transparent 60%),
        rgba(8, 15, 31, 0.88);
      border: 1px solid rgba(52, 211, 153, 0.42);
      border-radius: 14px;
      padding: 18px;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 15px;
      box-shadow:
        0 12px 32px rgba(2, 6, 23, 0.55),
        inset 0 1px 0 rgba(110, 231, 183, 0.24);
    }

    .hero-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(290px, 100%), 1fr));
      gap: 13px;
    }

    .hero-box {
      background: rgba(6, 12, 26, 0.78);
      border: 1px solid rgba(56, 189, 248, 0.2);
      border-radius: 12px;
      padding: 14px 15px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    /* SVG Circular Radial Probability Gauge */
    .gauge-wrap {
      position: relative;
      width: 126px;
      height: 126px;
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .gauge-svg {
      position: absolute;
      inset: 0;
      width: 126px;
      height: 126px;
    }

    .gauge-orbit {
      transform-origin: 63px 63px;
      animation: hudSpin 22s linear infinite;
    }

    .gauge-core {
      position: relative;
      z-index: 1;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 2px;
    }

    .gauge-sub {
      font-family: var(--font-mono);
      font-size: 9px;
      letter-spacing: 0.14em;
      color: #6ee7b7;
      text-transform: uppercase;
    }

    /* Distinct 4 Energy Orbs */
    .orb-rank-card {
      display: inline-flex;
      flex-direction: column;
      align-items: center;
      gap: 5px;
      padding: 7px 9px;
      border-radius: 10px;
      background: rgba(15, 23, 42, 0.72);
      border: 1px solid rgba(56, 189, 248, 0.2);
      min-width: 62px;
    }

    .orb-rank-card.is-lead {
      border-color: rgba(52, 211, 153, 0.5);
      background: rgba(16, 185, 129, 0.1);
    }

    .orb-rank-tag {
      font-family: var(--font-mono);
      font-size: 10px;
      color: var(--cyan);
      letter-spacing: 0.06em;
    }

    .orb-rank-card.is-lead .orb-rank-tag { color: #6ee7b7; }

    /* Vertical 0-9 Cross-Position Probability Spectrum */
    .spectrum-wrap {
      position: relative;
      padding-top: 8px;
      width: 100%;
      max-width: 100%;
      min-width: 0;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }

    .spectrum-plot {
      position: relative;
      height: 92px;
      display: grid;
      grid-template-columns: repeat(10, minmax(0, 1fr));
      gap: 7px;
      align-items: end;
      padding: 0 2px;
    }

    .spectrum-baseline {
      position: absolute;
      left: 0;
      right: 0;
      border-top: 1.5px dashed rgba(245, 158, 11, 0.72);
      pointer-events: none;
      z-index: 2;
    }

    .spectrum-baseline-tag {
      position: absolute;
      right: 2px;
      top: -17px;
      font-family: var(--font-mono);
      font-size: 10px;
      color: #fde68a;
      background: rgba(8, 15, 31, 0.88);
      padding: 1px 6px;
      border-radius: 4px;
      border: 1px solid rgba(245, 158, 11, 0.42);
      font-variant-numeric: tabular-nums;
    }

    .spectrum-col {
      height: 100%;
      min-width: 0;
      display: flex;
      flex-direction: column;
      justify-content: flex-end;
      align-items: center;
      position: relative;
      z-index: 1;
    }

    .spectrum-bar-bg {
      width: 100%;
      height: 100%;
      display: flex;
      align-items: flex-end;
      background: rgba(148, 163, 184, 0.07);
      border: 1px solid rgba(148, 163, 184, 0.1);
      border-radius: 5px;
      overflow: hidden;
    }

    .spectrum-bar {
      width: 100%;
      border-radius: 4px 4px 0 0;
      background: linear-gradient(180deg, rgba(100, 116, 139, 0.82), rgba(51, 65, 85, 0.65));
      transition: height 0.35s ease;
    }

    .spectrum-bar.is-top1 {
      background: linear-gradient(180deg, #6ee7b7 0%, #10b981 55%, #065f46 100%);
      box-shadow: 0 0 14px rgba(52, 211, 153, 0.5);
    }

    .spectrum-bar.is-top4 {
      background: linear-gradient(180deg, #67e8f9 0%, #0ea5e9 55%, #4338ca 100%);
      box-shadow: 0 0 12px rgba(34, 211, 238, 0.38);
    }

    .spectrum-bar.is-top5 {
      background: linear-gradient(180deg, #a5b4fc 0%, #6366f1 65%, #312e81 100%);
    }

    .spectrum-labels {
      display: grid;
      grid-template-columns: repeat(10, minmax(0, 1fr));
      gap: 7px;
      margin-top: 6px;
      padding: 0 2px;
    }

    .spectrum-lbl-col {
      min-width: 0;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 2px;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
    }

    .spectrum-digit {
      font-size: 12px;
      font-weight: 700;
      width: 22px;
      height: 20px;
      border-radius: 5px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: rgba(15, 23, 42, 0.8);
      color: var(--muted);
      border: 1px solid rgba(148, 163, 184, 0.16);
    }

    .spectrum-digit.is-top1 {
      background: rgba(16, 185, 129, 0.22);
      border-color: rgba(52, 211, 153, 0.6);
      color: #6ee7b7;
    }

    .spectrum-digit.is-top4 {
      background: rgba(34, 211, 238, 0.16);
      border-color: rgba(34, 211, 238, 0.48);
      color: #67e8f9;
    }

    .spectrum-pct {
      font-size: 10px;
      color: var(--muted);
    }

    /* Telemetry KPI Cards + Progress Bars with Baseline Tick */
    .kpi-card {
      background: rgba(6, 12, 26, 0.82);
      border: 1px solid rgba(56, 189, 248, 0.18);
      border-radius: 11px;
      padding: 13px;
      display: flex;
      flex-direction: column;
      gap: 7px;
      font-variant-numeric: tabular-nums;
    }

    .kpi-card.highlight {
      border-color: rgba(52, 211, 153, 0.48);
      box-shadow: inset 0 0 22px rgba(52, 211, 153, 0.06);
    }

    .kpi-label { font-size: 12px; color: var(--muted); }
    .kpi-val { font-size: 21px; font-weight: 700; font-family: var(--font-mono); color: var(--text); letter-spacing: -0.01em; }
    .kpi-sub { font-size: 11px; color: var(--muted); font-family: var(--font-mono); line-height: 1.5; }

    .meter-track {
      position: relative;
      height: 7px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.12);
      overflow: visible;
      margin: 2px 0;
    }

    .meter-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, #0ea5e9, #22d3ee);
      box-shadow: 0 0 10px rgba(34, 211, 238, 0.42);
    }

    .meter-fill.emerald {
      background: linear-gradient(90deg, #059669, #34d399);
      box-shadow: 0 0 10px rgba(52, 211, 153, 0.45);
    }

    .meter-fill.indigo {
      background: linear-gradient(90deg, #4f46e5, #818cf8);
      box-shadow: 0 0 10px rgba(99, 102, 241, 0.42);
    }

    .meter-tick {
      position: absolute;
      top: -3px;
      bottom: -3px;
      width: 2px;
      background: #fde68a;
      border-radius: 2px;
      box-shadow: 0 0 6px rgba(245, 158, 11, 0.85);
      transform: translateX(-50%);
      pointer-events: none;
    }

    /* Badges & Pills */
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-family: var(--font-mono);
      font-variant-numeric: tabular-nums;
      border: 1px solid rgba(148, 163, 184, 0.24);
      background: rgba(15, 23, 42, 0.72);
      color: var(--text);
    }

    .pill.top1 { background: rgba(34, 211, 238, 0.16); border-color: rgba(34, 211, 238, 0.5); color: #67e8f9; font-weight: 600; }
    .pill.top3 { background: rgba(52, 211, 153, 0.16); border-color: rgba(52, 211, 153, 0.48); color: #6ee7b7; font-weight: 600; }
    .pill.top5 { background: rgba(99, 102, 241, 0.15); border-color: rgba(99, 102, 241, 0.4); color: #c7d2fe; }
    .pill.good { background: rgba(52, 211, 153, 0.16); border-color: rgba(52, 211, 153, 0.48); color: #6ee7b7; }
    .pill.neutral { background: rgba(148, 163, 184, 0.12); border-color: rgba(148, 163, 184, 0.28); color: #cbd5e1; }
    .pill.warn { background: rgba(245, 158, 11, 0.16); border-color: rgba(245, 158, 11, 0.48); color: #fde68a; }
    .pill.hot { background: rgba(251, 113, 133, 0.16); border-color: rgba(251, 113, 133, 0.48); color: #fda4af; }

    .chip-group { display: flex; flex-wrap: wrap; justify-content: center; gap: 5px; }

    /* HUD View Switcher Tabs */
    .hud-tabs {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 4px;
      border-radius: 10px;
      background: rgba(6, 12, 26, 0.86);
      border: 1px solid rgba(56, 189, 248, 0.22);
      margin-bottom: 12px;
    }

    .hud-tab {
      border: 1px solid transparent;
      background: transparent;
      color: var(--muted);
      font-family: var(--font-sans);
      font-size: 12px;
      font-weight: 600;
      padding: 5px 12px;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.16s ease;
    }

    .hud-tab:hover { color: var(--text); }

    .hud-tab.active {
      background: rgba(34, 211, 238, 0.16);
      border-color: rgba(34, 211, 238, 0.48);
      color: #67e8f9;
      box-shadow: 0 0 12px rgba(34, 211, 238, 0.18);
    }

    /* Mini 0-9 Bars inside Positional Cards */
    .mini-dist { display: grid; grid-template-columns: repeat(10, 1fr); gap: 3px; align-items: end; padding-top: 4px; }
    .mini-col { display: flex; flex-direction: column; align-items: center; gap: 2px; }
    .mini-bar-wrap { width: 100%; height: 32px; display: flex; align-items: flex-end; justify-content: center; background: rgba(148, 163, 184, 0.08); border-radius: 3px; overflow: hidden; }
    .mini-bar { width: 100%; border-radius: 2px 2px 0 0; background: #475569; }
    .mini-bar.is-top1 { background: linear-gradient(180deg, #67e8f9, #0284c7); box-shadow: 0 0 8px rgba(34, 211, 238, 0.45); }
    .mini-bar.is-top3 { background: linear-gradient(180deg, #6ee7b7, #059669); }
    .mini-bar.is-top5 { background: linear-gradient(180deg, #a5b4fc, #4f46e5); }
    .mini-lbl { font-size: 10px; font-family: var(--font-mono); color: var(--muted); }

    .metric-box {
      background: rgba(6, 12, 26, 0.72);
      border: 1px solid rgba(56, 189, 248, 0.14);
      border-radius: 9px;
      padding: 8px 9px;
      text-align: left;
      font-size: 11px;
      line-height: 1.55;
      font-variant-numeric: tabular-nums;
    }

    .metric-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; }

    /* Frequency & Omission Bars */
    .bar-row {
      display: grid;
      grid-template-columns: 26px 1fr 48px 66px;
      align-items: center;
      gap: 9px;
      font-size: 12px;
      margin: 6px 0;
      font-variant-numeric: tabular-nums;
    }

    .digit-cap {
      width: 24px;
      height: 22px;
      border-radius: 6px;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-family: var(--font-mono);
      font-weight: 700;
      background: rgba(15, 23, 42, 0.85);
      border: 1px solid rgba(56, 189, 248, 0.22);
      color: #e2e8f0;
    }

    .bar-bg {
      height: 9px;
      background: rgba(4, 7, 17, 0.85);
      border: 1px solid rgba(148, 163, 184, 0.14);
      border-radius: 999px;
      overflow: hidden;
    }

    .bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #4f46e5 0%, #0ea5e9 55%, #22d3ee 100%);
      border-radius: 999px;
      box-shadow: 0 0 10px rgba(34, 211, 238, 0.3);
    }

    .bar-fill.is-max {
      background: linear-gradient(90deg, #059669 0%, #34d399 60%, #67e8f9 100%);
      box-shadow: 0 0 12px rgba(52, 211, 153, 0.48);
    }

    /* Tables */
    .table-viewport {
      width: 100%;
      max-width: 100%;
      max-height: 460px;
      overflow-x: auto;
      overflow-y: auto;
      -webkit-overflow-scrolling: touch;
      overscroll-behavior-x: contain;
      border-radius: 10px;
      border: 1px solid rgba(56, 189, 248, 0.14);
      background: rgba(6, 12, 26, 0.64);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      font-variant-numeric: tabular-nums;
    }

    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid rgba(56, 189, 248, 0.11);
      text-align: center;
    }

    th {
      color: #a5f3fc;
      font-weight: 600;
      font-size: 12px;
      letter-spacing: 0.03em;
      background: rgba(8, 15, 31, 0.94);
    }

    .table-viewport thead th {
      position: sticky;
      top: 0;
      z-index: 2;
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      border-bottom: 1px solid rgba(34, 211, 238, 0.25);
    }

    tbody tr { transition: background 0.14s ease; }
    tbody tr:hover { background: rgba(34, 211, 238, 0.07); }

    .compact-table th, .compact-table td { padding: 7px 8px; font-size: 12px; }

    .digit-chip {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      border-radius: 6px;
      font-family: var(--font-mono);
      font-weight: 700;
      background: rgba(34, 211, 238, 0.1);
      border: 1px solid rgba(34, 211, 238, 0.26);
      color: #e0f2fe;
    }

    .hit-digit {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-width: 22px;
      padding: 1px 5px;
      border-radius: 5px;
      font-family: var(--font-mono);
      font-weight: 700;
      margin: 0 2px;
    }

    .hit-digit.match {
      background: rgba(52, 211, 153, 0.22);
      color: #6ee7b7;
      border: 1px solid rgba(52, 211, 153, 0.6);
      box-shadow: 0 0 10px rgba(52, 211, 153, 0.28);
    }

    .hit-digit.miss {
      background: rgba(148, 163, 184, 0.1);
      color: #cbd5e1;
      border: 1px solid rgba(148, 163, 184, 0.14);
    }

    .muted-text { color: var(--muted); font-size: 12px; }

    .warn-box {
      background: rgba(245, 158, 11, 0.09);
      border: 1px solid rgba(245, 158, 11, 0.38);
      border-radius: 10px;
      padding: 11px 14px;
      font-size: 12px;
      color: #fde68a;
      line-height: 1.6;
    }

    .disclaimer-banner {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      background: linear-gradient(90deg, rgba(245, 158, 11, 0.14), rgba(14, 165, 233, 0.08));
      border: 1px solid rgba(245, 158, 11, 0.48);
      border-left: 4px solid #f59e0b;
      border-radius: 12px;
      padding: 12px 16px;
      font-size: 13px;
      color: #fef3c7;
      line-height: 1.6;
      box-shadow: 0 8px 24px rgba(2, 6, 23, 0.45);
    }

    .disclaimer-badge {
      flex-shrink: 0;
      padding: 2px 8px;
      border-radius: 6px;
      background: rgba(245, 158, 11, 0.22);
      border: 1px solid rgba(245, 158, 11, 0.55);
      color: #fde68a;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      margin-top: 1px;
    }

    .baseline-strip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      margin-top: 10px;
      padding: 8px 12px;
      border-radius: 9px;
      background: rgba(6, 12, 26, 0.72);
      border: 1px solid rgba(56, 189, 248, 0.18);
      font-size: 12px;
      color: #cbd5e1;
    }

    .info-box {
      background: rgba(34, 211, 238, 0.08);
      border: 1px solid rgba(34, 211, 238, 0.34);
      border-radius: 10px;
      padding: 11px 14px;
      font-size: 12px;
      color: #cffafe;
      line-height: 1.6;
    }

    .section-title {
      font-size: 14px;
      font-weight: 700;
      margin: 0 0 8px 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
      color: #f8fafc;
    }

    .section-divider {
      margin: 18px 0 12px 0;
      padding-top: 14px;
      border-top: 1px solid rgba(56, 189, 248, 0.22);
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }

    /* Futuristic Radar + Scanline Computing Loader */
    .scanner-box {
      position: relative;
      overflow: hidden;
      display: flex;
      align-items: center;
      gap: 16px;
      padding: 18px 20px;
      border-radius: 12px;
      background: rgba(6, 12, 26, 0.88);
      border: 1px solid rgba(34, 211, 238, 0.4);
      box-shadow: inset 0 0 28px rgba(34, 211, 238, 0.08);
    }

    .scanner-box::after {
      content: "";
      position: absolute;
      left: 0;
      right: 0;
      height: 2px;
      top: 0;
      background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.9), rgba(52, 211, 153, 0.9), transparent);
      box-shadow: 0 0 14px rgba(34, 211, 238, 0.8);
      animation: scanSweep 2.2s ease-in-out infinite;
      pointer-events: none;
    }

    .radar-sweep {
      transform-origin: 32px 32px;
      animation: hudSpin 1.8s linear infinite;
    }

    @keyframes beaconPulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.45; transform: scale(0.84); }
    }

    @keyframes hudSpin {
      from { transform: rotate(0deg); }
      to { transform: rotate(360deg); }
    }

    @keyframes scanSweep {
      0% { top: 0%; opacity: 0.2; }
      50% { top: 96%; opacity: 0.95; }
      100% { top: 0%; opacity: 0.2; }
    }

    /* Color-coded header balls by position (万/千/百/十) */
    .ball.pos0 {
      background: radial-gradient(circle at 32% 28%, #67e8f9 0%, #0284c7 48%, #0f172a 100%);
      border-color: rgba(103, 232, 249, 0.72);
    }
    .ball.pos1 {
      background: radial-gradient(circle at 32% 28%, #a5b4fc 0%, #4f46e5 48%, #1e1b4b 100%);
      border-color: rgba(165, 180, 252, 0.72);
    }
    .ball.pos2 {
      background: radial-gradient(circle at 32% 28%, #6ee7b7 0%, #059669 48%, #064e3b 100%);
      border-color: rgba(110, 231, 183, 0.72);
    }
    .ball.pos3 {
      background: radial-gradient(circle at 32% 28%, #fde68a 0%, #d97706 48%, #451a03 100%);
      border-color: rgba(253, 230, 138, 0.72);
    }

    /* Sticky Single-Cockpit Navigation + Global Controls */
    .cockpit-nav {
      position: sticky;
      top: 10px;
      z-index: 30;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 14px;
      border-radius: 13px;
      background: rgba(7, 13, 27, 0.9);
      backdrop-filter: blur(16px);
      -webkit-backdrop-filter: blur(16px);
      border: 1px solid rgba(56, 189, 248, 0.28);
      box-shadow: 0 12px 28px rgba(2, 6, 23, 0.65);
    }

    .main-tabs {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }

    .main-tab {
      border: 1px solid rgba(148, 163, 184, 0.22);
      background: rgba(15, 23, 42, 0.65);
      color: #cbd5e1;
      font-family: var(--font-sans);
      font-size: 13px;
      font-weight: 600;
      padding: 7px 13px;
      border-radius: 9px;
      cursor: pointer;
      transition: all 0.16s ease;
    }

    .main-tab:hover {
      color: #f8fafc;
      border-color: rgba(34, 211, 238, 0.48);
    }

    .main-tab.active {
      background: linear-gradient(135deg, rgba(14, 165, 233, 0.28), rgba(99, 102, 241, 0.28));
      border-color: rgba(34, 211, 238, 0.72);
      color: #e0f2fe;
      box-shadow: 0 0 16px rgba(34, 211, 238, 0.22);
    }

    .global-toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .toolbar-item {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      color: #cbd5e1;
    }

    .tab-pane {
      display: none;
      width: 100%;
      min-width: 0;
      grid-template-columns: minmax(0, 1fr);
      gap: 16px;
    }

    .tab-pane.active {
      display: grid;
    }

    details.advanced-box {
      border: 1px solid rgba(56, 189, 248, 0.22);
      border-radius: 11px;
      background: rgba(6, 12, 26, 0.72);
      padding: 10px 14px;
    }

    details.advanced-box > summary {
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      color: #a5f3fc;
      list-style: none;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      user-select: none;
    }

    details.advanced-box > summary::-webkit-details-marker { display: none; }

    details.advanced-box > summary::after {
      content: "点击展开 ▾";
      font-size: 11px;
      font-weight: 500;
      color: var(--muted);
    }

    details.advanced-box[open] > summary::after {
      content: "点击收起 ▴";
    }

    details.advanced-box[open] > .advanced-body {
      margin-top: 12px;
      width: 100%;
      min-width: 0;
      display: grid;
      grid-template-columns: minmax(0, 1fr);
      gap: 12px;
    }

    .jump-btn {
      background: rgba(34, 211, 238, 0.12);
      border: 1px solid rgba(34, 211, 238, 0.38);
      color: #67e8f9;
      border-radius: 7px;
      padding: 4px 10px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.14s ease;
    }

    .jump-btn:hover {
      background: rgba(34, 211, 238, 0.22);
      border-color: rgba(34, 211, 238, 0.68);
    }

    @media (max-width: 960px) {
      .grid3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 720px) {
      html, body { width: 100%; max-width: 100%; overflow-x: hidden; overflow-x: clip; }
      body {
        padding:
          calc(10px + env(safe-area-inset-top, 0px))
          calc(10px + env(safe-area-inset-right, 0px))
          calc(24px + env(safe-area-inset-bottom, 0px))
          calc(10px + env(safe-area-inset-left, 0px));
        font-size: 14px;
      }
      body.android-app { padding: 10px 10px 24px; }
      .wrap { gap: 12px; }
      .row { gap: 8px; }
      .card { padding: 12px; border-radius: 12px; }
      .hud-title { font-size: 18px; }
      .disclaimer-banner { padding: 10px 12px; font-size: 12px; }
      .cockpit-nav { position: static; padding: 10px; max-width: 100%; overflow: hidden; }
      .main-tabs {
        width: 100%;
        flex-wrap: nowrap;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
        padding-bottom: 2px;
      }
      .main-tab { flex: 0 0 auto; white-space: nowrap; padding: 8px 12px; font-size: 12px; min-height: 40px; touch-action: manipulation; }
      .global-toolbar { display: grid; grid-template-columns: minmax(0, 1fr); gap: 8px; width: 100%; }
      .toolbar-item { width: 100%; justify-content: space-between; min-width: 0; }
      .toolbar-item > span { flex-shrink: 0; }
      select.btn.secondary { flex: 1 1 auto; min-width: 0; max-width: 100%; overflow: hidden; text-overflow: ellipsis; }
      .btn, select.btn.secondary, .jump-btn { min-height: 40px; touch-action: manipulation; }
      #latest-balls { flex-wrap: nowrap; gap: 6px; }
      #refresh-btn, #shutdown-btn { padding: 8px 12px; }
      .metric-box { min-width: 0 !important; width: 100%; }
      .hero-box [style*="min-width"] { min-width: 0 !important; }
      .bar-row { grid-template-columns: 24px minmax(0, 1fr) 42px 58px; gap: 6px; }
      .pill { max-width: 100%; white-space: normal; }
      .meta-strip, .info-box, .warn-box { max-width: 100%; word-break: break-word; overflow-wrap: anywhere; }
      .table-viewport { width: 100%; max-width: 100%; overflow-x: auto; overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior-x: contain; }
      .compact-table th, .compact-table td { padding: 6px 7px; font-size: 11px; white-space: nowrap; }
      .compact-table th[style*="text-align:left"], .compact-table td[style*="text-align:left"] { white-space: normal; }
      .ball.hero { width: 54px; height: 54px; font-size: 24px; }
      .ball.lg { width: 42px; height: 42px; font-size: 18px; }
      .gauge-wrap, .gauge-svg { width: 112px; height: 112px; }
      .hero-panel { padding: 12px; }
      .hero-box { padding: 11px 10px; }
      .grid4, .grid3, .grid2, .hero-grid { grid-template-columns: minmax(0, 1fr); gap: 10px; }
      .spectrum-plot, .spectrum-labels { gap: 2px; padding: 0; }
      .spectrum-digit { width: 100%; max-width: 22px; font-size: 11px; }
      .spectrum-pct { font-size: 8px; letter-spacing: -0.04em; white-space: nowrap; }
    }

    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation: none !important;
        transition: none !important;
        scroll-behavior: auto !important;
      }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card hud-reticle">
      <div class="row">
        <div>
          <div class="hud-kicker">
            <span id="sys-beacon" class="beacon online">
              <span class="beacon-dot"></span>
              <span id="sys-beacon-text">已连接</span>
            </span>
            <span class="hud-tag">前四位分析助手 · 万 / 千 / 百 / 十</span>
          </div>
          <h2 class="hud-title">排列五 · 前四位分析助手</h2>
          <div id="meta" class="meta-strip">正在加载本地开奖数据...</div>
        </div>
        <div class="row" style="gap:10px;">
          <div id="latest-balls" class="row" style="gap:8px;"></div>
          <button id="refresh-btn" class="btn">刷新数据</button>
          <button id="shutdown-btn" class="btn danger">关闭服务</button>
        </div>
      </div>
      <div id="data-error" class="warn-box" style="display:none;margin-top:12px;"></div>
    </div>

    <div class="disclaimer-banner" role="note" aria-label="独立随机开奖提醒">
      <span class="disclaimer-badge">提醒</span>
      <div>
        <strong>提醒：彩票每期独立随机开奖，历史规律和模型均无法保证提高中奖率，以下数据仅供统计参考。</strong>
      </div>
    </div>

    <div class="cockpit-nav" id="cockpit-nav">
      <div class="main-tabs" role="tablist" aria-label="主功能页签">
        <button type="button" class="main-tab active" role="tab" aria-selected="true" data-main-tab="overview">📌 一屏总览</button>
        <button type="button" class="main-tab" role="tab" aria-selected="false" data-main-tab="patterns">🎯 近期规律</button>
        <button type="button" class="main-tab" role="tab" aria-selected="false" data-main-tab="fusion">🧩 多方法综合</button>
        <button type="button" class="main-tab" role="tab" aria-selected="false" data-main-tab="ml">🤖 深度预测</button>
        <button type="button" class="main-tab" role="tab" aria-selected="false" data-main-tab="history">📊 走势与历史</button>
      </div>
      <div class="global-toolbar">
        <label class="toolbar-item">
          <span>观察期数</span>
          <select id="global-window" class="btn secondary" aria-label="全局观察期数">
            <option value="10">近 10 期</option>
            <option value="15">近 15 期</option>
            <option value="20" selected>近 20 期</option>
            <option value="30">近 30 期</option>
          </select>
        </label>
        <label class="toolbar-item">
          <span>追号周期</span>
          <select id="global-horizon" class="btn secondary" aria-label="全局追号周期">
            <option value="1">追 1 期</option>
            <option value="2">追 2 期</option>
            <option value="3" selected>追 3 期</option>
            <option value="5">追 5 期</option>
          </select>
        </label>
        <label class="toolbar-item">
          <span>号码显示</span>
          <select id="global-mode" class="btn secondary" aria-label="全局号码显示模式">
            <option value="strict" selected>稳健观望（隐藏弱信号）</option>
            <option value="descriptive">展开参考号码（仅供观察）</option>
          </select>
        </label>
      </div>
    </div>

    <section class="tab-pane active" id="tab-pane-overview" data-tab-pane="overview" role="tabpanel">
      <div class="card hud-reticle">
        <div class="row" style="margin-bottom:12px;">
          <div>
            <strong style="font-size:16px;">一屏看懂本期结论与参考概览</strong>
            <div class="muted-text" style="margin-top:3px;">把复杂的统计检验、多柱方法与近期规律浓缩为 3 张白话卡片和 1 张位置速览表，5 秒看懂当前该观望还是可观察</div>
          </div>
        </div>
        <div id="overview-result">
          <div class="info-box">正在同步近期规律与多方法综合结论，请稍候...</div>
        </div>
      </div>
    </section>

    <section class="tab-pane" id="tab-pane-patterns" data-tab-pane="patterns" role="tabpanel">
      <div class="card hud-reticle" id="pattern-radar-card">
        <div class="row">
          <div>
            <strong style="font-size:16px;">🎯 近期规律扫描（不一定每期中 · 多期跟踪与检验）</strong>
            <div class="muted-text" style="margin-top:4px;">扫描 129 条常见玩法规律在最近几期的出现频率，对照随机概率检查是否只是短期巧合</div>
          </div>
          <div class="row" style="gap:8px;">
            <select id="rp-window" class="btn secondary" aria-label="规律观察窗口">
              <option value="10">近 10 期</option>
              <option value="15">近 15 期</option>
              <option value="20" selected>近 20 期（默认）</option>
              <option value="30">近 30 期</option>
            </select>
            <select id="rp-horizon" class="btn secondary" aria-label="多期追踪周期">
              <option value="1">追 1 期 (H=1)</option>
              <option value="2">追 2 期 (H=2)</option>
              <option value="3" selected>追 3 期 (H=3 默认)</option>
              <option value="5">追 5 期 (H=5)</option>
            </select>
            <select id="rp-guardrail-mode" class="btn secondary" aria-label="门控展示模式">
              <option value="strict" selected>稳健观望（默认）</option>
              <option value="descriptive">展开参考号码</option>
            </select>
            <button id="rp-btn" class="btn">扫描近期规律</button>
          </div>
        </div>
        <div id="rp-result" style="margin-top:14px;">
          <div class="info-box">正在扫描近期规律，请稍候...</div>
        </div>
      </div>
    </section>

    <section class="tab-pane" id="tab-pane-fusion" data-tab-pane="fusion" role="tabpanel">
      <div class="card hud-reticle" id="combined-fusion-card">
        <div class="row">
          <div>
            <strong style="font-size:16px;">🧩 多方法综合（历史统计 + 近期规律 + 冷热 + 遗漏 + 纯随机保底）</strong>
            <div class="muted-text" style="margin-top:4px;">把 4 种常用思路和「纯随机保底」放在一起打分，看有几路方法选出相同号码、交集有多大</div>
          </div>
          <div class="row" style="gap:8px;">
            <select id="cf-window" class="btn secondary" aria-label="融合规则窗口">
              <option value="10">近 10 期</option>
              <option value="15">近 15 期</option>
              <option value="20" selected>近 20 期（默认）</option>
              <option value="30">近 30 期</option>
            </select>
            <select id="cf-horizon" class="btn secondary" aria-label="融合追踪周期">
              <option value="1">追 1 期 (H=1)</option>
              <option value="2">追 2 期 (H=2)</option>
              <option value="3" selected>追 3 期 (H=3 默认)</option>
              <option value="5">追 5 期 (H=5)</option>
            </select>
            <select id="cf-gamma" class="btn secondary" aria-label="权重遗忘速度">
              <option value="1.0" selected>稳健加权（默认）</option>
              <option value="0.99">慢速适应</option>
              <option value="0.95">快速适应</option>
            </select>
            <select id="cf-guardrail-mode" class="btn secondary" aria-label="融合门控模式">
              <option value="strict" selected>稳健观望（默认）</option>
              <option value="descriptive">展开参考号码</option>
            </select>
            <button id="cf-btn" class="btn">重新综合计算</button>
          </div>
        </div>
        <div id="cf-result" style="margin-top:14px;">
          <div class="info-box">正在综合各路方法与近期实测对照，请稍候...</div>
        </div>
      </div>
    </section>

    <section class="tab-pane" id="tab-pane-ml" data-tab-pane="ml" role="tabpanel">
      <div class="card hud-reticle">
        <div class="row">
          <div>
            <strong style="font-size:16px;">🤖 深度概率预测（机器学习 · 不定位独胆/4码 + 万千百十逐位）</strong>
            <div class="muted-text" style="margin-top:4px;">基于历史数据训练概率模型，输出下期 0–9 出现概率排序与滚动回测对照（全量历史训练耗时约 1–2 分钟）</div>
          </div>
          <div class="row" style="gap:8px;">
            <select id="ml-window" class="btn secondary" aria-label="训练样本窗口">
              <option value="60">最近 60 期训练</option>
              <option value="90" selected>最近 90 期训练（本地全部）</option>
              <option value="full">全量 7,807 期历史训练</option>
            </select>
            <select id="ml-backtest" class="btn secondary" aria-label="命中率回测设置">
              <option value="auto" selected>含滚动回测（默认期数）</option>
              <option value="20">滚动回测近 20 期</option>
              <option value="30">滚动回测近 30 期</option>
              <option value="off">仅预测（跳过回测）</option>
            </select>
            <button id="ml-btn" class="btn">运行深度预测</button>
          </div>
        </div>
        <div class="baseline-strip">
          <span class="pill neutral">随机水平对照</span>
          <span>定位选 1 码：<strong>10.0%</strong></span>
          <span>定位选 3 码：<strong>30.0%</strong></span>
          <span>不定位单码：<strong>34.4%</strong></span>
          <span>不定位 4 码至少中 1：<strong>87.0%</strong></span>
        </div>
        <div id="ml-result" style="margin-top:16px;">
          <div class="info-box">
            点击右上角「运行深度预测」开始计算：输出不定位重点码、万/千/百/十位 0–9 概率排序，以及历史回测对照。
          </div>
        </div>
      </div>
    </section>

    <section class="tab-pane" id="tab-pane-history" data-tab-pane="history" role="tabpanel">
      <div class="card">
        <div class="row">
          <div>
            <strong style="font-size:16px;">📊 号码频率与遗漏分布（万 / 千 / 百 / 十）</strong>
            <div class="muted-text" style="margin-top:3px;">查看每个位置数字 0–9 在选定近期窗口内的出现次数与当前连续未开期数（遗漏）</div>
          </div>
          <div class="row" style="gap:8px;">
            <span class="muted-text">统计窗口：</span>
            <select id="win-select" class="btn secondary" aria-label="统计窗口"></select>
          </div>
        </div>
      </div>

      <div id="charts" class="grid2"></div>

      <div class="card">
        <div class="row" style="margin-bottom:12px;">
          <div>
            <strong style="font-size:16px;">最近 90 期开奖记录（万 / 千 / 百 / 十）</strong>
          </div>
          <span class="pill neutral">按最新期号倒序</span>
        </div>
        <div class="table-viewport">
          <table>
            <thead><tr><th>期号</th><th>开奖日期</th><th>万位</th><th>千位</th><th>百位</th><th>十位</th></tr></thead>
            <tbody id="tbody"></tbody>
          </table>
        </div>
      </div>
    </section>
  </div>

  <script>
    const POS = ["万位", "千位", "百位", "十位"];
    const POS_SHORT = ["万", "千", "百", "十"];
    let state = null;
    let activeWin = "30";

    function setSystemState(mode, label) {
      const beacon = document.getElementById("sys-beacon");
      const text = document.getElementById("sys-beacon-text");
      if (beacon && beacon.classList) {
        beacon.classList.remove("online", "computing", "error");
        beacon.classList.add(mode);
      }
      const zhMap = {
        "SYSTEM ONLINE": "已连接",
        "CACHE FALLBACK": "缓存模式",
        "SYNCING LIVE FEED...": "同步数据中...",
        "LOADING TELEMETRY...": "加载中...",
        "SCANNING PATTERNS...": "扫描规律中...",
        "RUNNING FUSION...": "综合计算中...",
        "COMPUTING BACKTEST...": "模型回测中...",
        "COMPUTING FORECAST...": "模型预测中...",
        "FEED ERROR": "数据异常",
        "LINK ERROR": "连接异常",
        "PATTERN TIMEOUT": "规律扫描超时",
        "PATTERN ERROR": "规律扫描异常",
        "FUSION TIMEOUT": "综合计算超时",
        "FUSION ERROR": "综合计算异常",
        "COMPUTE TIMEOUT": "计算超时",
        "COMPUTE ERROR": "计算异常",
        "REQUEST TIMEOUT": "请求超时",
        "SHUTTING DOWN...": "正在关闭...",
      };
      if (text) text.textContent = zhMap[label] || label || (mode === "computing" ? "计算中..." : (mode === "error" ? "连接异常" : "已连接"));
    }

    async function loadData(refresh = false) {
      const btn = document.getElementById("refresh-btn");
      const errBox = document.getElementById("data-error");
      btn.disabled = true;
      btn.textContent = refresh ? "抓取最新数据中..." : "加载中...";
      errBox.style.display = "none";
      setSystemState("computing", refresh ? "SYNCING LIVE FEED..." : "LOADING TELEMETRY...");
      try {
        const res = await fetch(refresh ? "/api/refresh" : "/api/data", { method: refresh ? "POST" : "GET" });
        const payload = await res.json();
        if (!res.ok) {
          throw new Error(payload.error || `请求失败 (${res.status})`);
        }
        state = payload;
        const winKeys = Object.keys(state.windows);
        const sel = document.getElementById("win-select");
        sel.innerHTML = winKeys.map(k => `<option value="${k}">${Number(k) === state.total ? "全部历史" : "近 " + k + " 期"}</option>`).join("");
        if (!winKeys.includes(activeWin)) activeWin = winKeys[0];
        sel.value = activeWin;
        renderAll();
        if (payload.fallback || payload.warning) {
          errBox.innerHTML = `<strong>缓存回退提示：</strong>${escapeHtml(payload.warning || "在线抓取受限，当前已回退展示本地缓存数据。")}`;
          errBox.style.display = "block";
          setSystemState("online", "CACHE FALLBACK");
        } else {
          setSystemState("online", "SYSTEM ONLINE");
        }
        void scanRecentPatterns();
        void runCombinedFusion();
      } catch (err) {
        errBox.textContent = `数据加载失败：${err.message || err}`;
        errBox.style.display = "block";
        setSystemState("error", "FEED ERROR");
      } finally {
        btn.disabled = false;
        btn.textContent = "刷新数据";
      }
    }

    function renderAll() {
      document.getElementById("meta").textContent =
        `共 ${state.total} 期（${state.earliest.opentime.slice(0,10)} ~ ${state.latest.opentime.slice(0,10)}） · 最新第 ${state.latest.issue} 期`;
      document.getElementById("latest-balls").innerHTML = state.latest.digits
        .map((d, i) => `
          <div class="orb-stack">
            <span class="ball pos${i}">${escapeHtml(d)}</span>
            <span class="orb-pos">${POS_SHORT[i] || ""}</span>
          </div>
        `).join("");

      const freq = state.windows[activeWin];
      document.getElementById("charts").innerHTML = POS.map((name, i) => {
        const arr = freq[i];
        const mx = Math.max(...arr, 1);
        return `
          <div class="card">
            <div class="row" style="margin-bottom:10px;">
              <strong style="font-size:14px;">${name} 频率与遗漏</strong>
              <span class="pill top1">峰值 ${mx} 次</span>
            </div>
            ${arr.map((c, d) => {
              const om = state.omissions[i][d];
              const omClass = om === 0 ? "good" : (om >= 15 ? "hot" : "neutral");
              const omLabel = om === 0 ? "当期热" : `漏 ${om}`;
              return `
                <div class="bar-row">
                  <span class="digit-cap">${d}</span>
                  <div class="bar-bg"><div class="bar-fill ${c === mx && c > 0 ? "is-max" : ""}" style="width:${Math.round(c / mx * 100)}%"></div></div>
                  <span class="mono" style="text-align:right;color:#e2e8f0;">${c}次</span>
                  <span style="text-align:right;"><span class="pill ${omClass}" style="font-size:10px;padding:1px 6px;">${omLabel}</span></span>
                </div>
              `;
            }).join("")}
          </div>
        `;
      }).join("");

      document.getElementById("tbody").innerHTML = state.recent.map(r => `
        <tr>
          <td class="mono" style="color:#a5f3fc;">${escapeHtml(r.issue)}</td>
          <td class="muted-text mono">${escapeHtml(String(r.opentime || "").slice(0,10))}</td>
          ${r.digits.map((d) => `<td><span class="digit-chip">${escapeHtml(d)}</span></td>`).join("")}
        </tr>
      `).join("");
    }

    document.getElementById("win-select").addEventListener("change", (e) => {
      activeWin = e.target.value;
      renderAll();
    });
    document.getElementById("refresh-btn").addEventListener("click", () => loadData(true));

    function escapeHtml(val) {
      return String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    function isFiniteNum(v) {
      return typeof v === "number" && Number.isFinite(v);
    }

    function fmtPct(v, digits = 1) {
      return isFiniteNum(v) ? `${(v * 100).toFixed(digits)}%` : "—";
    }

    function fmtNum(v, digits = 4) {
      return isFiniteNum(v) ? v.toFixed(digits) : "—";
    }

    function fmtDeltaPct(rate, base) {
      if (!isFiniteNum(rate) || !isFiniteNum(base)) return "";
      const diff = (rate - base) * 100;
      const sign = diff >= 0 ? "+" : "";
      return `${sign}${diff.toFixed(1)}pp`;
    }

    function fmtPval(p) {
      if (!isFiniteNum(p)) return "—";
      return p < 0.0001 ? "<0.0001" : p.toFixed(4);
    }

    function wilsonCI(hits, total, z = 1.959963984540054) {
      if (!isFiniteNum(hits) || !isFiniteNum(total) || total <= 0) return null;
      const p = hits / total;
      const z2 = z * z;
      const denom = 1 + z2 / total;
      const center = (p + z2 / (2 * total)) / denom;
      const half = (z * Math.sqrt((p * (1 - p)) / total + z2 / (4 * total * total))) / denom;
      return {
        low: Math.max(0, center - half),
        high: Math.min(1, center + half),
      };
    }

    function resolveCI(rawCi, lowVal, highVal, hits, total) {
      if (Array.isArray(rawCi) && rawCi.length >= 2 && isFiniteNum(rawCi[0]) && isFiniteNum(rawCi[1])) {
        return { low: rawCi[0], high: rawCi[1] };
      }
      if (rawCi && typeof rawCi === "object" && isFiniteNum(rawCi.low) && isFiniteNum(rawCi.high)) {
        return { low: rawCi.low, high: rawCi.high };
      }
      if (isFiniteNum(lowVal) && isFiniteNum(highVal)) {
        return { low: lowVal, high: highVal };
      }
      return wilsonCI(hits, total);
    }

    function fmtCI(ciObj, digits = 1) {
      if (!ciObj || !isFiniteNum(ciObj.low) || !isFiniteNum(ciObj.high)) return "—";
      return `[${(ciObj.low * 100).toFixed(digits)}%, ${(ciObj.high * 100).toFixed(digits)}%]`;
    }

    function pickAdjPval(obj, prefix) {
      if (!obj || typeof obj !== "object") return null;
      const candidates = [
        `${prefix}_pvalue_adj`,
        `${prefix}_adj_pvalue`,
        `${prefix}_p_adj`,
        `${prefix}_holm_pvalue`,
        `${prefix}_bonferroni_pvalue`,
        `${prefix}_fdr_pvalue`,
      ];
      for (const key of candidates) {
        if (isFiniteNum(obj[key])) return obj[key];
      }
      return null;
    }

    function sigStatusBadge(rawP, adjP) {
      const p = isFiniteNum(adjP) ? adjP : rawP;
      if (!isFiniteNum(p)) return `<span class="pill neutral">待检验</span>`;
      if (p >= 0.05) return `<span class="pill neutral">无显著差异 (p≥0.05)</span>`;
      return `<span class="pill warn">名义 p&lt;0.05（需校正/样本外复核）</span>`;
    }

    function deltaClass(rate, base) {
      if (!isFiniteNum(rate) || !isFiniteNum(base)) return "neutral";
      if (rate > base + 0.005) return "good";
      if (rate < base - 0.005) return "warn";
      return "neutral";
    }

    function lossColor(val, ref, warnGap = 0.05) {
      if (!isFiniteNum(val) || !isFiniteNum(ref)) return "var(--text)";
      if (val <= ref - 0.003) return "#6ee7b7";
      if (val >= ref + warnGap) return "#fde68a";
      return "var(--text)";
    }

    function clampPct(v) {
      if (!isFiniteNum(v)) return 0;
      return Math.max(0, Math.min(100, v * 100));
    }

    function renderMetricBar(rate, baseline, colorClass = "") {
      const fillPct = clampPct(rate).toFixed(1);
      const tickPct = clampPct(baseline).toFixed(1);
      return `
        <div class="meter-track" title="实测 ${fmtPct(rate, 2)} · 随机基准 ${fmtPct(baseline, 2)}">
          <div class="meter-fill ${colorClass}" style="width:${fillPct}%"></div>
          ${isFiniteNum(baseline) ? `<div class="meter-tick" style="left:${tickPct}%"></div>` : ""}
        </div>
      `;
    }

    function renderComputingState(includeBacktest, isFull) {
      return `
        <div class="scanner-box">
          <svg width="64" height="64" viewBox="0 0 64 64" fill="none" aria-hidden="true" style="flex-shrink:0;">
            <circle cx="32" cy="32" r="28" stroke="rgba(34,211,238,0.22)" stroke-width="1.5" />
            <circle cx="32" cy="32" r="19" stroke="rgba(99,102,241,0.28)" stroke-width="1" stroke-dasharray="3 4" />
            <circle cx="32" cy="32" r="10" stroke="rgba(52,211,153,0.38)" stroke-width="1" />
            <line x1="32" y1="4" x2="32" y2="60" stroke="rgba(34,211,238,0.14)" stroke-width="1" />
            <line x1="4" y1="32" x2="60" y2="32" stroke="rgba(34,211,238,0.14)" stroke-width="1" />
            <g class="radar-sweep">
              <path d="M32 32 L32 4 A28 28 0 0 1 56.2 18 Z" fill="rgba(34,211,238,0.26)" />
              <line x1="32" y1="32" x2="32" y2="4" stroke="#22d3ee" stroke-width="2" stroke-linecap="round" />
            </g>
            <circle cx="32" cy="32" r="3" fill="#34d399" />
          </svg>
          <div style="display:grid;gap:4px;">
            <div class="hud-tag">SCANNING // CAUSAL WALK-FORWARD ENGINE</div>
            <div style="font-size:13px;font-weight:600;color:#e0f2fe;">
              正在执行不定位多标签集成与分位置 0–9 校准概率推理${includeBacktest ? " + Walk-Forward 滚动回测" : ""}...
            </div>
            <div class="muted-text mono">
              ${isFull ? "全量历史模式数据量较大，正在执行严格无泄漏时序切分与显著性检验，请稍候" : "正在构建滞后因果特征张量、校准先验收缩系数并计算二项分布 p 值"}
            </div>
          </div>
        </div>
      `;
    }

    function deriveTopK(pos, k) {
      const key = k === 5 ? "top5" : "top3";
      if (Array.isArray(pos[key]) && pos[key].length) {
        return pos[key];
      }
      if (Array.isArray(pos.probs) && pos.probs.length === 10) {
        return pos.probs
          .map((prob, digit) => ({ digit, prob: Number(prob) }))
          .sort((a, b) => (b.prob - a.prob) || (a.digit - b.digit))
          .slice(0, k);
      }
      return Array.isArray(pos.top3) ? pos.top3.slice(0, k) : [];
    }

    function renderMiniProbBars(pos, top3List, top5List) {
      if (!Array.isArray(pos.probs) || pos.probs.length !== 10) return "";
      const maxP = Math.max(...pos.probs.map(Number), 0.12);
      const top1Digit = pos.predicted_digit;
      const top3Set = new Set(top3List.map(t => t.digit));
      const top5Set = new Set(top5List.map(t => t.digit));
      return `
        <div>
          <div class="muted-text" style="text-align:left;font-size:11px;margin-bottom:3px;">0–9 校准概率分布</div>
          <div class="mini-dist">
            ${pos.probs.map((rawP, d) => {
              const p = Number(rawP) || 0;
              const h = Math.max(10, Math.round((p / maxP) * 100));
              const cls = d === top1Digit ? "is-top1" : (top3Set.has(d) ? "is-top3" : (top5Set.has(d) ? "is-top5" : ""));
              return `
                <div class="mini-col" title="数字 ${d}: ${(p * 100).toFixed(2)}%">
                  <div class="mini-bar-wrap"><div class="mini-bar ${cls}" style="height:${h}%"></div></div>
                  <span class="mini-lbl">${d}</span>
                </div>
              `;
            }).join("")}
          </div>
        </div>
      `;
    }

    function renderPositionCard(p, idx, data) {
      const uniformLL = isFiniteNum(p.uniform_logloss)
        ? p.uniform_logloss
        : (isFiniteNum(data.uniform_logloss) ? data.uniform_logloss : 2.3026);
      const top3 = deriveTopK(p, 3);
      const top5 = deriveTopK(p, 5);
      const top3Sum = top3.reduce((acc, t) => acc + (Number(t.prob) || 0), 0);
      const top5Sum = top5.reduce((acc, t) => acc + (Number(t.prob) || 0), 0);
      const posBt = p.backtest || (data.backtest && Array.isArray(data.backtest.by_position) ? data.backtest.by_position[idx] : null);
      const members = Array.isArray(p.ensemble_members) ? p.ensemble_members : [];

      return `
        <div class="slot">
          <div class="row" style="gap:6px;">
            <strong style="font-size:14px;color:#e0f2fe;">${escapeHtml(p.position)}</strong>
            <span class="pill top1">最高 ${fmtPct(p.top_prob, 1)}</span>
          </div>
          <div class="ball lg" style="margin:3px auto;">${escapeHtml(p.predicted_digit)}</div>

          <div class="metric-box">
            <div class="metric-row" style="margin-bottom:5px;">
              <span class="muted-text">Top-3 推荐</span>
              <span class="mono muted-text">累计 ${fmtPct(top3Sum, 1)}</span>
            </div>
            <div class="chip-group" style="justify-content:flex-start;">
              ${top3.map((t, ti) => `<span class="pill ${ti === 0 ? "top1" : "top3"}">${escapeHtml(t.digit)}(${fmtPct(t.prob, 1)})</span>`).join("")}
            </div>
            ${top5.length ? `
              <div class="metric-row" style="margin:8px 0 5px 0;">
                <span class="muted-text">Top-5 覆盖</span>
                <span class="mono muted-text">累计 ${fmtPct(top5Sum, 1)}</span>
              </div>
              <div class="chip-group" style="justify-content:flex-start;">
                ${top5.map((t, ti) => `<span class="pill ${ti < 3 ? "top3" : "top5"}">${escapeHtml(t.digit)}(${fmtPct(t.prob, 1)})</span>`).join("")}
              </div>
            ` : ""}
          </div>

          ${renderMiniProbBars(p, top3, top5)}

          <div class="metric-box">
            <div class="metric-row">
              <span class="muted-text">主选模型</span>
              <span class="mono" style="color:var(--text);font-size:11px;">${escapeHtml(p.best_model || "—")}</span>
            </div>
            ${isFiniteNum(p.shrinkage_alpha) ? `
              <div class="metric-row">
                <span class="muted-text">先验收缩 α</span>
                <span class="mono">${fmtNum(p.shrinkage_alpha, 2)}</span>
              </div>
            ` : ""}
            ${members.length ? `
              <div style="margin-top:5px;border-top:1px dashed rgba(56,189,248,0.2);padding-top:5px;">
                <div class="muted-text" style="font-size:10px;margin-bottom:4px;">集成权重</div>
                <div class="chip-group" style="justify-content:flex-start;">
                  ${members.map(m => `<span class="pill neutral" style="font-size:10px;padding:1px 6px;" title="CV LogLoss: ${fmtNum(m.cv_logloss, 4)}">${escapeHtml(m.model)} ${fmtPct(m.weight, 0)}</span>`).join("")}
                </div>
              </div>
            ` : ""}
          </div>

          <div class="metric-box">
            <div class="metric-row">
              <span class="muted-text">CV LogLoss</span>
              <span class="mono" style="font-weight:700;color:${lossColor(p.cv_logloss, uniformLL)};">${fmtNum(p.cv_logloss, 4)}</span>
            </div>
            <div class="metric-row">
              <span class="muted-text">经验频率基线</span>
              <span class="mono">${fmtNum(p.baseline_logloss, 4)}</span>
            </div>
            <div class="metric-row">
              <span class="muted-text">理论均匀基线</span>
              <span class="mono">${fmtNum(uniformLL, 4)}</span>
            </div>
          </div>

          ${posBt ? `
            <div class="metric-box">
              <div class="metric-row" style="margin-bottom:4px;">
                <span class="muted-text" style="font-weight:600;color:#a5f3fc;">位置回测命中率</span>
                <span class="mono muted-text">${escapeHtml(posBt.n_draws)}期</span>
              </div>
              <div class="metric-row">
                <span class="muted-text">Top-1 (基准10%)</span>
                <span class="mono">${fmtPct(posBt.top1_rate, 1)} <span class="muted-text">(${escapeHtml(posBt.top1_hits)}/${escapeHtml(posBt.n_draws)})</span></span>
              </div>
              <div class="metric-row">
                <span class="muted-text">Top-3 (基准30%)</span>
                <span class="mono">${fmtPct(posBt.top3_rate, 1)} <span class="muted-text">(${escapeHtml(posBt.top3_hits)}/${escapeHtml(posBt.n_draws)})</span></span>
              </div>
              <div class="metric-row">
                <span class="muted-text">Top-5 (基准50%)</span>
                <span class="mono">${fmtPct(posBt.top5_rate, 1)} <span class="muted-text">(${escapeHtml(posBt.top5_hits)}/${escapeHtml(posBt.n_draws)})</span></span>
              </div>
              ${isFiniteNum(posBt.oos_logloss) ? `
                <div class="metric-row" style="margin-top:3px;border-top:1px dashed rgba(56,189,248,0.2);padding-top:3px;">
                  <span class="muted-text">OOS LogLoss</span>
                  <span class="mono" style="color:${lossColor(posBt.oos_logloss, isFiniteNum(posBt.uniform_logloss) ? posBt.uniform_logloss : uniformLL)};">${fmtNum(posBt.oos_logloss, 4)}</span>
                </div>
              ` : ""}
            </div>
          ` : ""}
        </div>
      `;
    }

    function renderBacktestSection(bt) {
      if (!bt || bt.enabled === false || !bt.overall) {
        return `
          <div class="sub-panel" style="margin-top:14px;">
            <div class="muted-text">本次未启用或未返回 Walk-Forward 历史命中率回测结果（如需查看，请在上方选择「含滚动回测」后重新运行）。</div>
          </div>
        `;
      }
      const ov = bt.overall;
      const top1Base = isFiniteNum(ov.top1_baseline) ? ov.top1_baseline : 0.1;
      const top3Base = isFiniteNum(ov.top3_baseline) ? ov.top3_baseline : 0.3;
      const top5Base = isFiniteNum(ov.top5_baseline) ? ov.top5_baseline : 0.5;
      const uniformLL = isFiniteNum(ov.uniform_logloss) ? ov.uniform_logloss : 2.3026;
      const byPos = Array.isArray(bt.by_position) ? bt.by_position : [];
      const recent = Array.isArray(bt.recent_evals) ? bt.recent_evals : [];
      const noteText = bt.note || "双侧二项检验（Binomial Test）用于评估回测命中率是否显著偏离理论随机基准（Top-1: 10% / Top-3: 30% / Top-5: 50%）。通常 p ≥ 0.05 表示与纯随机抽样无统计学显著差异；彩票开奖为独立随机事件，回测结果仅供统计建模研究参考。";

      return `
        <div class="sub-panel" style="margin-top:14px;display:grid;gap:14px;">
          <div class="section-title" style="margin-bottom:0;">
            <span>4位号码历史命中率回测看板（Walk-Forward 无泄漏滚动验证）</span>
            <span class="pill neutral">
              回测 ${escapeHtml(bt.n_draws)} 期（${escapeHtml(bt.start_issue || "—")} ~ ${escapeHtml(bt.end_issue || "—")}）
              · 最小训练 ${escapeHtml(bt.min_train_draws ?? "—")} 期 · 步长 ${escapeHtml(bt.step ?? 1)} · 总预测 ${escapeHtml(ov.total_predictions ?? "—")} 位次
            </span>
          </div>

          <div class="grid3">
            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label">总 Top-1 命中率</span>
                <span class="pill ${deltaClass(ov.top1_rate, top1Base)}">${fmtDeltaPct(ov.top1_rate, top1Base)}</span>
              </div>
              <div class="kpi-val">${fmtPct(ov.top1_rate, 2)}</div>
              ${renderMetricBar(ov.top1_rate, top1Base, "")}
              <div class="kpi-sub">
                命中 ${escapeHtml(ov.top1_hits)} / ${escapeHtml(ov.total_predictions)} · 随机基准 ${fmtPct(top1Base, 0)}<br/>
                95% CI: ${fmtCI(resolveCI(ov.top1_ci || ov.top1_ci95, ov.top1_ci_low, ov.top1_ci_high, ov.top1_hits, ov.total_predictions))}<br/>
                双侧二项检验 p = ${fmtPval(ov.top1_pvalue)}${isFiniteNum(pickAdjPval(ov, "top1")) ? ` · 校正 p = ${fmtPval(pickAdjPval(ov, "top1"))}` : ""}
              </div>
            </div>

            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label">总 Top-3 命中率</span>
                <span class="pill ${deltaClass(ov.top3_rate, top3Base)}">${fmtDeltaPct(ov.top3_rate, top3Base)}</span>
              </div>
              <div class="kpi-val">${fmtPct(ov.top3_rate, 2)}</div>
              ${renderMetricBar(ov.top3_rate, top3Base, "emerald")}
              <div class="kpi-sub">
                命中 ${escapeHtml(ov.top3_hits)} / ${escapeHtml(ov.total_predictions)} · 随机基准 ${fmtPct(top3Base, 0)}<br/>
                95% CI: ${fmtCI(resolveCI(ov.top3_ci || ov.top3_ci95, ov.top3_ci_low, ov.top3_ci_high, ov.top3_hits, ov.total_predictions))}<br/>
                双侧二项检验 p = ${fmtPval(ov.top3_pvalue)}${isFiniteNum(pickAdjPval(ov, "top3")) ? ` · 校正 p = ${fmtPval(pickAdjPval(ov, "top3"))}` : ""}
              </div>
            </div>

            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label">总 Top-5 命中率</span>
                <span class="pill ${deltaClass(ov.top5_rate, top5Base)}">${fmtDeltaPct(ov.top5_rate, top5Base)}</span>
              </div>
              <div class="kpi-val">${fmtPct(ov.top5_rate, 2)}</div>
              ${renderMetricBar(ov.top5_rate, top5Base, "indigo")}
              <div class="kpi-sub">
                命中 ${escapeHtml(ov.top5_hits)} / ${escapeHtml(ov.total_predictions)} · 随机基准 ${fmtPct(top5Base, 0)}<br/>
                95% CI: ${fmtCI(resolveCI(ov.top5_ci || ov.top5_ci95, ov.top5_ci_low, ov.top5_ci_high, ov.top5_hits, ov.total_predictions))}<br/>
                双侧二项检验 p = ${fmtPval(ov.top5_pvalue)}${isFiniteNum(pickAdjPval(ov, "top5")) ? ` · 校正 p = ${fmtPval(pickAdjPval(ov, "top5"))}` : ""}
              </div>
            </div>

            <div class="kpi-card">
              <span class="kpi-label">4位平均单期命中个数</span>
              <div class="kpi-val" style="font-size:17px;">
                Top-1: ${fmtNum(ov.avg_hits_top1, 2)} / 4 <span class="muted-text" style="font-size:11px;font-weight:400;">(随机 0.40)</span>
              </div>
              <div class="kpi-sub">
                Top-3 平均命中：${fmtNum(ov.avg_hits_top3, 2)} / 4（随机期望 1.20）<br/>
                Top-5 平均命中：${fmtNum(ov.avg_hits_top5, 2)} / 4（随机期望 2.00）
              </div>
            </div>

            <div class="kpi-card">
              <span class="kpi-label">4位复式全覆盖命中率</span>
              <div class="kpi-val" style="font-size:16px;">
                Top3⁴: ${fmtPct(ov.front4_top3_cover_rate, 2)} · Top5⁴: ${fmtPct(ov.front4_top5_cover_rate, 2)}
              </div>
              <div class="kpi-sub">
                Top-3 复式全中：${escapeHtml(ov.front4_top3_cover_hits ?? 0)}/${escapeHtml(bt.n_draws)}（随机 0.81%）<br/>
                Top-5 复式全中：${escapeHtml(ov.front4_top5_cover_hits ?? 0)}/${escapeHtml(bt.n_draws)}（随机 6.25%） · 直选全中：${escapeHtml(ov.front4_exact_hits ?? 0)}/${escapeHtml(bt.n_draws)} (${fmtPct(ov.front4_exact_rate, 2)})
              </div>
            </div>

            <div class="kpi-card">
              <span class="kpi-label">样本外对数损失（OOS LogLoss）</span>
              <div class="kpi-val" style="font-size:19px;color:${lossColor(ov.oos_logloss, uniformLL)};">
                ${fmtNum(ov.oos_logloss, 4)}
              </div>
              <div class="kpi-sub">
                经验频率基线：${fmtNum(ov.empirical_logloss, 4)}<br/>
                理论均匀基线：${fmtNum(uniformLL, 4)}（越低越优）
              </div>
            </div>
          </div>

          ${byPos.length ? `
            <div style="overflow-x:auto;">
              <div class="muted-text" style="margin-bottom:6px;font-weight:600;color:#a5f3fc;">分位置回测命中率与显著性检验明细</div>
              <div class="table-viewport" style="max-height:none;">
                <table class="compact-table">
                  <thead>
                    <tr>
                      <th>位置</th>
                      <th>期数</th>
                      <th>Top-1 命中率 (p值)</th>
                      <th>Top-3 命中率 (p值)</th>
                      <th>Top-5 命中率 (p值)</th>
                      <th>OOS LogLoss</th>
                      <th>经验基线</th>
                      <th>均匀基线</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${byPos.map(bp => `
                      <tr>
                        <td><strong>${escapeHtml(bp.position)}</strong></td>
                        <td class="mono">${escapeHtml(bp.n_draws)}</td>
                        <td class="mono">${fmtPct(bp.top1_rate, 1)} <span class="muted-text">(${escapeHtml(bp.top1_hits)}/${escapeHtml(bp.n_draws)}, p=${fmtPval(bp.top1_pvalue)})</span></td>
                        <td class="mono">${fmtPct(bp.top3_rate, 1)} <span class="muted-text">(${escapeHtml(bp.top3_hits)}/${escapeHtml(bp.n_draws)}, p=${fmtPval(bp.top3_pvalue)})</span></td>
                        <td class="mono">${fmtPct(bp.top5_rate, 1)} <span class="muted-text">(${escapeHtml(bp.top5_hits)}/${escapeHtml(bp.n_draws)}, p=${fmtPval(bp.top5_pvalue)})</span></td>
                        <td class="mono" style="color:${lossColor(bp.oos_logloss, isFiniteNum(bp.uniform_logloss) ? bp.uniform_logloss : uniformLL)};">${fmtNum(bp.oos_logloss, 4)}</td>
                        <td class="mono muted-text">${fmtNum(bp.empirical_logloss, 4)}</td>
                        <td class="mono muted-text">${fmtNum(isFiniteNum(bp.uniform_logloss) ? bp.uniform_logloss : uniformLL, 4)}</td>
                      </tr>
                    `).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          ` : ""}

          ${recent.length ? `
            <div style="overflow-x:auto;">
              <div class="muted-text" style="margin-bottom:6px;font-weight:600;color:#a5f3fc;">最近 ${recent.length} 期定位滚动回测逐期对照</div>
              <div class="table-viewport" style="max-height:320px;">
                <table class="compact-table">
                  <thead>
                    <tr>
                      <th>期号</th>
                      <th>开奖日期</th>
                      <th>实际开奖前四位</th>
                      <th>模型 Top-1 预测</th>
                      <th>Top-1 命中</th>
                      <th>Top-3 命中</th>
                      <th>Top-5 命中</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${recent.map(ev => {
                      const actual = Array.isArray(ev.actual) ? ev.actual : [];
                      const pred = Array.isArray(ev.pred_top1) ? ev.pred_top1 : [];
                      return `
                        <tr>
                          <td class="mono" style="color:#a5f3fc;">${escapeHtml(ev.issue)}</td>
                          <td class="mono muted-text">${escapeHtml(String(ev.date || "").slice(0, 10))}</td>
                          <td>${actual.map(d => `<span class="hit-digit miss">${escapeHtml(d)}</span>`).join("")}</td>
                          <td>${pred.map((d, i) => `<span class="hit-digit ${d === actual[i] ? "match" : "miss"}">${escapeHtml(d)}</span>`).join("")}</td>
                          <td class="mono">${escapeHtml(ev.top1_hits ?? "—")} / 4</td>
                          <td class="mono">${escapeHtml(ev.top3_hits ?? "—")} / 4</td>
                          <td class="mono">${escapeHtml(ev.top5_hits ?? "—")} / 4</td>
                        </tr>
                      `;
                    }).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          ` : ""}

          <div class="warn-box">
            <strong>统计检验客观说明：</strong>${escapeHtml(noteText)}
          </div>
        </div>
      `;
    }

    function renderTop1RadialGauge(digit, prob, baseRate) {
      const r = 52;
      const circ = 2 * Math.PI * r;
      const frac = Math.max(0, Math.min(1, isFiniteNum(prob) ? prob : 0));
      const offset = (circ * (1 - frac)).toFixed(2);
      const bFrac = Math.max(0, Math.min(1, isFiniteNum(baseRate) ? baseRate : 0.3439));
      const theta = -Math.PI / 2 + 2 * Math.PI * bFrac;
      const x1 = (63 + 45 * Math.cos(theta)).toFixed(1);
      const y1 = (63 + 45 * Math.sin(theta)).toFixed(1);
      const x2 = (63 + 58 * Math.cos(theta)).toFixed(1);
      const y2 = (63 + 58 * Math.sin(theta)).toFixed(1);

      return `
        <div class="gauge-wrap" title="Top-1 独胆出现概率 ${fmtPct(prob, 2)}（黄色刻度线 = ${fmtPct(bFrac, 2)} 理论随机基准）">
          <svg class="gauge-svg" viewBox="0 0 126 126" fill="none" aria-hidden="true">
            <defs>
              <linearGradient id="hudGaugeGrad" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#34d399" />
                <stop offset="55%" stop-color="#22d3ee" />
                <stop offset="100%" stop-color="#6366f1" />
              </linearGradient>
            </defs>
            <circle class="gauge-orbit" cx="63" cy="63" r="60" stroke="rgba(34,211,238,0.28)" stroke-width="1" stroke-dasharray="4 7" />
            <circle cx="63" cy="63" r="${r}" stroke="rgba(148,163,184,0.16)" stroke-width="7" />
            <circle
              cx="63" cy="63" r="${r}"
              stroke="url(#hudGaugeGrad)"
              stroke-width="7"
              stroke-linecap="round"
              stroke-dasharray="${circ.toFixed(2)}"
              stroke-dashoffset="${offset}"
              transform="rotate(-90 63 63)"
            />
            <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#fde68a" stroke-width="2.2" stroke-linecap="round" />
          </svg>
          <div class="gauge-core">
            <span class="ball hero">${escapeHtml(digit)}</span>
            <span class="gauge-sub">TOP-1</span>
          </div>
        </div>
      `;
    }

    function renderUnorderedProbBars(u) {
      if (!Array.isArray(u.digit_probs) || u.digit_probs.length !== 10) return "";
      const baseRate = isFiniteNum(u.base_rate) ? u.base_rate : 0.3439;
      const maxP = Math.max(...u.digit_probs.map(Number), baseRate + 0.08, 0.48);
      const baseBottomPct = Math.max(4, Math.min(94, (baseRate / maxP) * 100)).toFixed(1);
      const top1 = u.top1_digit;
      const top4Set = new Set(Array.isArray(u.top4_digits) ? u.top4_digits : []);
      const top5Set = new Set(Array.isArray(u.top5) ? u.top5.map(t => t.digit) : []);

      return `
        <div class="hero-box" style="padding:13px 15px;">
          <div class="row" style="gap:8px;">
            <span style="font-size:12px;font-weight:700;color:#e0f2fe;">0–9 跨位置出现概率频谱（前四位任意位置出现即中）</span>
            <span class="muted-text mono">绿=Top-1 独胆 · 青蓝=去重4码 · 靛=第5候选 · 黄虚线=随机基准 ${fmtPct(baseRate, 2)}</span>
          </div>
          <div class="spectrum-wrap">
            <div class="spectrum-plot">
              <div class="spectrum-baseline" style="bottom:${baseBottomPct}%;">
                <span class="spectrum-baseline-tag">基准 ${fmtPct(baseRate, 2)}</span>
              </div>
              ${u.digit_probs.map((rawP, d) => {
                const p = Number(rawP) || 0;
                const h = Math.max(8, Math.round((p / maxP) * 100));
                const cls = d === top1 ? "is-top1" : (top4Set.has(d) ? "is-top4" : (top5Set.has(d) ? "is-top5" : ""));
                return `
                  <div class="spectrum-col" title="数字 ${d} 不定位出现概率: ${(p * 100).toFixed(2)}%">
                    <div class="spectrum-bar-bg"><div class="spectrum-bar ${cls}" style="height:${h}%"></div></div>
                  </div>
                `;
              }).join("")}
            </div>
            <div class="spectrum-labels">
              ${u.digit_probs.map((rawP, d) => {
                const p = Number(rawP) || 0;
                const cls = d === top1 ? "is-top1" : (top4Set.has(d) ? "is-top4" : "");
                return `
                  <div class="spectrum-lbl-col">
                    <span class="spectrum-digit ${cls}">${d}</span>
                    <span class="spectrum-pct">${(p * 100).toFixed(1)}%</span>
                  </div>
                `;
              }).join("")}
            </div>
          </div>
        </div>
      `;
    }

    function renderUnorderedBacktest(bt) {
      if (!bt || bt.enabled === false) {
        return `
          <div class="hero-box" style="padding:11px 13px;">
            <div class="muted-text">本次未启用不定位 Walk-Forward 滚动回测（在上方选择「含滚动回测」后即可查看不定位 Top-1 / 去重4码历史命中率与 p 值检验）。</div>
          </div>
        `;
      }
      const b1 = isFiniteNum(bt.top1_any_baseline) ? bt.top1_any_baseline : 0.3439;
      const b2 = isFiniteNum(bt.top2_any_baseline) ? bt.top2_any_baseline : 0.5904;
      const b3 = isFiniteNum(bt.top3_any_baseline) ? bt.top3_any_baseline : 0.7599;
      const b4 = isFiniteNum(bt.top4_any_baseline) ? bt.top4_any_baseline : 0.8704;
      const b2p = isFiniteNum(bt.top4_hit2plus_baseline) ? bt.top4_hit2plus_baseline : 0.4284;
      const b3p = isFiniteNum(bt.top4_hit3plus_baseline) ? bt.top4_hit3plus_baseline : 0.0744;
      const bAvg = isFiniteNum(bt.top4_avg_unique_baseline) ? bt.top4_avg_unique_baseline : 1.3756;
      const bPer = isFiniteNum(bt.top4_per_digit_baseline) ? bt.top4_per_digit_baseline : 0.3439;
      const uLL = isFiniteNum(bt.uniform_logloss) ? bt.uniform_logloss : 0.6436;
      const recent = Array.isArray(bt.recent_evals) ? bt.recent_evals : [];
      const noteText = bt.note || "不定位将命中条件从“指定位置完全一致（单码 10%）”放宽为“前四位任意位置出现（单码 34.39%、去重4码至少中1达 87.04%）”，这是规则结构带来的基准跃升；二项检验 p ≥ 0.05 表示回测命中率与对应不定位随机基准无统计学显著差异，彩票开奖为独立随机事件，仅供研究参考。";

      return `
        <div style="display:grid;gap:13px;">
          <div class="section-title" style="margin-bottom:0;">
            <span>不定位历史命中率回测看板（Walk-Forward 无泄漏滚动验证）</span>
            <span class="pill neutral">
              回测 ${escapeHtml(bt.n_draws)} 期（${escapeHtml(bt.start_issue || "—")} ~ ${escapeHtml(bt.end_issue || "—")}）
              · 最小训练 ${escapeHtml(bt.min_train_draws ?? "—")} 期 · 步长 ${escapeHtml(bt.step ?? 1)}
            </span>
          </div>

          <div class="grid3">
            <div class="kpi-card highlight">
              <div class="row" style="gap:6px;">
                <span class="kpi-label">不定位 Top-1 独胆命中率</span>
                <span class="pill ${deltaClass(bt.top1_any_rate, b1)}">${fmtDeltaPct(bt.top1_any_rate, b1)}</span>
              </div>
              <div class="kpi-val" style="color:#6ee7b7;">${fmtPct(bt.top1_any_rate, 2)}</div>
              ${renderMetricBar(bt.top1_any_rate, b1, "emerald")}
              <div class="kpi-sub">
                命中 ${escapeHtml(bt.top1_any_hits)} / ${escapeHtml(bt.n_draws)} 期 · 随机基准 ${fmtPct(b1, 2)}（对比定位 10%）<br/>
                95% CI: ${fmtCI(resolveCI(bt.top1_any_ci || bt.top1_ci95, bt.top1_any_ci_low, bt.top1_any_ci_high, bt.top1_any_hits, bt.n_draws))}<br/>
                双侧二项检验 p = ${fmtPval(bt.top1_any_pvalue)}${isFiniteNum(pickAdjPval(bt, "top1_any")) ? ` · 校正 p = ${fmtPval(pickAdjPval(bt, "top1_any"))}` : ""}
              </div>
            </div>

            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label">去重 4 码至少中 1 码</span>
                <span class="pill ${deltaClass(bt.top4_any_rate, b4)}">${fmtDeltaPct(bt.top4_any_rate, b4)}</span>
              </div>
              <div class="kpi-val">${fmtPct(bt.top4_any_rate, 2)}</div>
              ${renderMetricBar(bt.top4_any_rate, b4, "")}
              <div class="kpi-sub">
                命中 ${escapeHtml(bt.top4_any_hits)} / ${escapeHtml(bt.n_draws)} 期 · 随机基准 ${fmtPct(b4, 2)}<br/>
                95% CI: ${fmtCI(resolveCI(bt.top4_any_ci || bt.top4_ci95, bt.top4_any_ci_low, bt.top4_any_ci_high, bt.top4_any_hits, bt.n_draws))}<br/>
                双侧二项检验 p = ${fmtPval(bt.top4_any_pvalue)}${isFiniteNum(pickAdjPval(bt, "top4_any")) ? ` · 校正 p = ${fmtPval(pickAdjPval(bt, "top4_any"))}` : ""}
              </div>
            </div>

            <div class="kpi-card">
              <span class="kpi-label">Top-2 / Top-3 至少中 1 码</span>
              <div class="kpi-val" style="font-size:17px;">
                Top-2: ${fmtPct(bt.top2_any_rate, 1)} · Top-3: ${fmtPct(bt.top3_any_rate, 1)}
              </div>
              ${renderMetricBar(bt.top3_any_rate, b3, "indigo")}
              <div class="kpi-sub">
                Top-2：${escapeHtml(bt.top2_any_hits)}/${escapeHtml(bt.n_draws)}（基准 ${fmtPct(b2, 2)}, p=${fmtPval(bt.top2_any_pvalue)}）<br/>
                Top-3：${escapeHtml(bt.top3_any_hits)}/${escapeHtml(bt.n_draws)}（基准 ${fmtPct(b3, 2)}, p=${fmtPval(bt.top3_any_pvalue)}）
              </div>
            </div>

            <div class="kpi-card">
              <span class="kpi-label">去重 4 码多码命中（≥2 / ≥3 唯一码）</span>
              <div class="kpi-val" style="font-size:17px;">
                ≥2码: ${fmtPct(bt.top4_hit2plus_rate, 1)} · ≥3码: ${fmtPct(bt.top4_hit3plus_rate, 1)}
              </div>
              ${renderMetricBar(bt.top4_hit2plus_rate, b2p, "")}
              <div class="kpi-sub">
                ≥2码：${escapeHtml(bt.top4_hit2plus_hits)}/${escapeHtml(bt.n_draws)}（基准 ${fmtPct(b2p, 2)}, p=${fmtPval(bt.top4_hit2plus_pvalue)}）<br/>
                ≥3码：${escapeHtml(bt.top4_hit3plus_hits)}/${escapeHtml(bt.n_draws)}（基准 ${fmtPct(b3p, 2)}, p=${fmtPval(bt.top4_hit3plus_pvalue)}）
              </div>
            </div>

            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label">去重 4 码 vs 定位 Top-1 自然重码（不去重）</span>
                <span class="pill top1">多重集对比</span>
              </div>
              <div class="kpi-val" style="font-size:16px;">
                去重均中 ${fmtNum(bt.top4_avg_unique_hits, 2)} 码 <span class="muted-text" style="font-size:11px;font-weight:400;">vs 自然重码 H_multi ${fmtNum(bt.naive_front4_avg_multi_hits ?? bt.naive_front4_avg_unique_hits, 2)}</span>
              </div>
              <div class="kpi-sub">
                去重单码率 ${fmtPct(bt.top4_per_digit_hit_rate, 2)}（均中 ${fmtNum(bAvg, 2)}） · 自然重码单槽位 ${isFiniteNum(bt.naive_front4_per_slot_rate) ? fmtPct(bt.naive_front4_per_slot_rate, 2) : "—"}<br/>
                自然重码至少中1：${fmtPct(bt.naive_front4_any_rate, 1)}（${escapeHtml(bt.naive_front4_any_hits ?? "—")}/${escapeHtml(bt.n_draws)}${isFiniteNum(bt.naive_front4_any_pvalue) ? `, p=${fmtPval(bt.naive_front4_any_pvalue)}` : ""}）· 含重 <strong style="color:#fde68a;">${escapeHtml(bt.naive_front4_dup_draws ?? 0)}/${escapeHtml(bt.n_draws)} 期</strong>${isFiniteNum(bt.naive_front4_repeat_events) ? `（重码捕获 ${escapeHtml(bt.naive_front4_repeat_captures ?? 0)}/${escapeHtml(bt.naive_front4_repeat_events)}）` : ""}
              </div>
            </div>

            <div class="kpi-card">
              <span class="kpi-label">不定位样本外对数损失（OOS LogLoss）</span>
              <div class="kpi-val" style="font-size:19px;color:${lossColor(bt.oos_logloss, uLL, 0.02)};">
                ${fmtNum(bt.oos_logloss, 4)}
              </div>
              <div class="kpi-sub">
                经验频率基线：${fmtNum(bt.empirical_logloss, 4)}<br/>
                理论均匀二分类基线：${fmtNum(uLL, 4)}（越低越优）
              </div>
            </div>
          </div>

          ${recent.length ? `
            <div style="overflow-x:auto;">
              <div class="muted-text" style="margin-bottom:6px;font-weight:600;color:#6ee7b7;">最近 ${recent.length} 期不定位回测逐期对照</div>
              <div class="table-viewport" style="max-height:320px;">
                <table class="compact-table">
                  <thead>
                    <tr>
                      <th>期号</th>
                      <th>开奖日期</th>
                      <th>实际开奖前四位</th>
                      <th>不定位 Top-1</th>
                      <th>独胆结果</th>
                      <th>去重 4 码推荐</th>
                      <th>定位Top-1自然重码</th>
                      <th>去重4码唯一命中</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${recent.map(ev => {
                      const actual = Array.isArray(ev.actual) ? ev.actual : [];
                      const actualSet = new Set(actual);
                      const pred4 = Array.isArray(ev.pred_top4) ? ev.pred_top4 : [];
                      const matchedSet = new Set(Array.isArray(ev.top4_matched_digits) ? ev.top4_matched_digits : pred4.filter(d => actualSet.has(d)));
                      const t1Hit = Boolean(ev.top1_hit);
                      const naive4 = Array.isArray(ev.pred_naive_front4) ? ev.pred_naive_front4 : [];
                      const remCounts = new Map();
                      actual.forEach(d => remCounts.set(d, (remCounts.get(d) || 0) + 1));
                      const naiveChips = naive4.length
                        ? naive4.map(d => {
                            const left = remCounts.get(d) || 0;
                            const isHit = left > 0;
                            if (isHit) remCounts.set(d, left - 1);
                            return `<span class="hit-digit ${isHit ? "match" : "miss"}">${escapeHtml(d)}</span>`;
                          }).join("") +
                          (isFiniteNum(ev.naive_multi_hits) ? `<span class="muted-text mono" style="margin-left:4px;">${escapeHtml(ev.naive_multi_hits)}码</span>` : "") +
                          (ev.naive_has_repeat ? `<span class="pill hot" style="font-size:10px;padding:1px 5px;margin-left:3px;">含重</span>` : "")
                        : `<span class="muted-text">—</span>`;
                      return `
                        <tr>
                          <td class="mono" style="color:#a5f3fc;">${escapeHtml(ev.issue)}</td>
                          <td class="mono muted-text">${escapeHtml(String(ev.date || "").slice(0, 10))}</td>
                          <td>${actual.map(d => `<span class="hit-digit ${matchedSet.has(d) ? "match" : "miss"}">${escapeHtml(d)}</span>`).join("")}</td>
                          <td><span class="hit-digit ${t1Hit ? "match" : "miss"}">${escapeHtml(ev.pred_top1)}</span></td>
                          <td><span class="pill ${t1Hit ? "good" : "neutral"}">${t1Hit ? "命中" : "未中"}</span></td>
                          <td>${pred4.map(d => `<span class="hit-digit ${matchedSet.has(d) ? "match" : "miss"}">${escapeHtml(d)}</span>`).join("")}</td>
                          <td>${naiveChips}</td>
                          <td class="mono">${escapeHtml(ev.top4_hit_count ?? matchedSet.size)} 码</td>
                        </tr>
                      `;
                    }).join("")}
                  </tbody>
                </table>
              </div>
            </div>
          ` : ""}

          <div class="warn-box">
            <strong>不定位统计检验客观说明：</strong>${escapeHtml(noteText)}
          </div>
        </div>
      `;
    }

    function renderUnorderedSection(u, data) {
      if (!u || typeof u !== "object") return "";
      const baseRate = isFiniteNum(u.base_rate) ? u.base_rate : 0.3439;
      const uLL = isFiniteNum(u.uniform_logloss) ? u.uniform_logloss : 0.6436;
      const top4 = Array.isArray(u.top4_digits) ? u.top4_digits : [];
      const top5 = Array.isArray(u.top5) ? u.top5 : [];
      const members = Array.isArray(u.ensemble_members) ? u.ensemble_members : [];
      const top4ProbMap = new Map(top5.map(t => [t.digit, t.prob]));

      return `
        <div class="hero-panel hud-reticle" data-hud-pane="unordered">
          <div class="row" style="gap:12px;">
            <div>
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:5px;">
                <span class="hud-tag">PRIMARY MODE // UNORDERED MULTI-LABEL</span>
                <span class="pill top3">主推荐模式</span>
              </div>
              <strong style="font-size:16px;color:#f8fafc;">不看位置（不定位）Top-1 独胆 &amp; 去重 4 码推荐</strong>
              <div class="muted-text mono" style="margin-top:4px;">
                目标日期：${escapeHtml(data.target_date || "—")} · 样本 ${escapeHtml(data.train_samples ?? "—")} 期（最新第 ${escapeHtml(data.latest_issue || "—")} 期 ${escapeHtml(data.latest_date || "—")}）
                ${isFiniteNum(data.elapsed_seconds) ? ` · 总耗时 ${data.elapsed_seconds.toFixed(2)}s` : ""}
              </div>
              ${u.strategy ? `<div style="margin-top:7px;"><span class="pill top1">${escapeHtml(u.strategy)}</span></div>` : ""}
            </div>
            <div class="metric-box" style="min-width:225px;">
              <div class="metric-row">
                <span class="muted-text">CV Binary LogLoss</span>
                <span class="mono" style="font-weight:700;color:${lossColor(u.cv_logloss, uLL, 0.02)};">${fmtNum(u.cv_logloss, 4)}</span>
              </div>
              <div class="metric-row">
                <span class="muted-text">经验频率 / 理论均匀</span>
                <span class="mono">${fmtNum(u.empirical_logloss, 4)} / ${fmtNum(uLL, 4)}</span>
              </div>
              ${isFiniteNum(u.shrinkage_alpha) ? `
                <div class="metric-row">
                  <span class="muted-text">Beta 先验收缩 α</span>
                  <span class="mono">${fmtNum(u.shrinkage_alpha, 2)}</span>
                </div>
              ` : ""}
            </div>
          </div>

          <div class="hero-grid">
            <div class="hero-box">
              <div class="row" style="gap:6px;">
                <strong style="font-size:13px;color:#e0f2fe;">不定位 Top-1 独胆 · 概率径向仪</strong>
                <span class="pill ${deltaClass(u.top1_prob, baseRate)}">相对基准 ${fmtDeltaPct(u.top1_prob, baseRate) || "—"}</span>
              </div>
              <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:2px 0;">
                ${renderTop1RadialGauge(u.top1_digit, u.top1_prob, baseRate)}
                <div style="display:grid;gap:6px;flex:1;min-width:155px;">
                  <div>
                    <div class="muted-text" style="font-size:11px;">校准出现概率</div>
                    <div class="kpi-val" style="color:#6ee7b7;font-size:24px;">${fmtPct(u.top1_prob, 2)}</div>
                  </div>
                  <div class="muted-text" style="line-height:1.55;">
                    数字 <strong style="color:#f8fafc;">${escapeHtml(u.top1_digit)}</strong> 出现在前四位（万/千/百/十）任意一位即算命中
                  </div>
                  <div class="mono muted-text" style="font-size:11px;">
                    理论随机基准：${fmtPct(baseRate, 2)}（黄刻度线）
                  </div>
                </div>
              </div>
            </div>

            <div class="hero-box">
              <div class="row" style="gap:6px;">
                <strong style="font-size:13px;color:#e0f2fe;">去重 4 码能量矩阵（不定位）</strong>
                <span class="pill top1">4码互不重复 · 零槽位浪费</span>
              </div>
              <div class="row" style="justify-content:flex-start;gap:9px;padding:4px 0;">
                ${top4.map((d, i) => {
                  const dp = top4ProbMap.has(d) ? top4ProbMap.get(d) : (Array.isArray(u.digit_probs) ? u.digit_probs[d] : null);
                  return `
                    <div class="orb-rank-card ${i === 0 ? "is-lead" : ""}">
                      <span class="orb-rank-tag">#${i + 1}</span>
                      <span class="ball ${i === 0 ? "accent" : (i === 3 ? "indigo" : "")}">${escapeHtml(d)}</span>
                      <span class="mono muted-text" style="font-size:10px;">${fmtPct(dp, 1)}</span>
                    </div>
                  `;
                }).join("")}
              </div>
              ${top5.length ? `
                <div style="margin-top:2px;">
                  <div class="muted-text" style="font-size:11px;margin-bottom:5px;">不定位 Top-5 出现概率排行</div>
                  <div class="chip-group" style="justify-content:flex-start;">
                    ${top5.map((t, ti) => `<span class="pill ${ti === 0 ? "top3" : (ti < 4 ? "top1" : "top5")}">${escapeHtml(t.digit)}(${fmtPct(t.prob, 1)})</span>`).join("")}
                  </div>
                </div>
              ` : ""}
              ${(() => {
                const naive4 = Array.isArray(u.naive_front4_digits) && u.naive_front4_digits.length
                  ? u.naive_front4_digits
                  : (Array.isArray(data.predicted_front4) ? data.predicted_front4 : []);
                if (!naive4.length) return "";
                const counts = new Map();
                naive4.forEach(d => counts.set(d, (counts.get(d) || 0) + 1));
                const repDigits = Array.from(counts.entries()).filter(([, c]) => c >= 2);
                const posArr = Array.isArray(data.positions) ? data.positions : [];
                return `
                  <div style="border-top:1px dashed rgba(56,189,248,0.2);padding-top:10px;margin-top:4px;">
                    <div class="row" style="gap:6px;margin-bottom:6px;">
                      <strong style="font-size:12px;color:#e0f2fe;">不去重 4 码参考 · 定位 Top-1 自然重码（PosOVR）</strong>
                      ${repDigits.length
                        ? `<span class="pill hot">含重码 ${escapeHtml(repDigits.map(([d, c]) => `${d}×${c}`).join(" "))}</span>`
                        : `<span class="pill neutral">本期自然无重码</span>`}
                    </div>
                    <div class="row" style="justify-content:flex-start;gap:9px;">
                      ${naive4.map((d, i) => {
                        const cnt = counts.get(d) || 1;
                        const isRep = cnt >= 2;
                        const tp = posArr[i] && isFiniteNum(posArr[i].top_prob) ? posArr[i].top_prob : null;
                        return `
                          <div class="orb-rank-card" style="${isRep ? "border-color:rgba(251,191,36,0.55);" : ""}">
                            <span class="orb-rank-tag">${POS_SHORT[i] || `#${i + 1}`}${isRep ? ` · ×${cnt}` : ""}</span>
                            <span class="ball ${isRep ? "accent" : ""}">${escapeHtml(d)}</span>
                            <span class="mono muted-text" style="font-size:10px;">${tp !== null ? fmtPct(tp, 1) : "Top-1"}</span>
                          </div>
                        `;
                      }).join("")}
                    </div>
                  </div>
                `;
              })()}
            </div>
          </div>

          ${renderUnorderedProbBars(u)}

          ${members.length ? `
            <div class="row" style="justify-content:flex-start;gap:6px;">
              <span class="muted-text">不定位集成权重：</span>
              ${members.map(m => `<span class="pill neutral" title="CV LogLoss: ${fmtNum(m.cv_logloss, 4)}">${escapeHtml(m.model)} ${fmtPct(m.weight, 0)}</span>`).join("")}
            </div>
          ` : ""}

          ${renderUnorderedBacktest(u.backtest) ? `
            <details class="advanced-box">
              <summary>展开不定位历史回测与逐期对照</summary>
              <div class="advanced-body">
                ${renderUnorderedBacktest(u.backtest)}
              </div>
            </details>
          ` : ""}
        </div>
      `;
    }

    function renderSignificanceSummary(data) {
      const posBt = data && data.backtest && data.backtest.enabled !== false && data.backtest.overall ? data.backtest : null;
      const ov = posBt ? posBt.overall : null;
      const uBt = data && data.unordered && data.unordered.backtest && data.unordered.backtest.enabled !== false ? data.unordered.backtest : null;

      const rows = [];
      if (uBt) {
        const b1 = isFiniteNum(uBt.top1_any_baseline) ? uBt.top1_any_baseline : 0.3439;
        const b4 = isFiniteNum(uBt.top4_any_baseline) ? uBt.top4_any_baseline : 0.8704;
        rows.push({
          label: "不定位 Top-1 独胆",
          rate: uBt.top1_any_rate,
          hits: uBt.top1_any_hits,
          total: uBt.n_draws,
          unit: "期",
          base: b1,
          ci: resolveCI(uBt.top1_any_ci || uBt.top1_ci95, uBt.top1_any_ci_low, uBt.top1_any_ci_high, uBt.top1_any_hits, uBt.n_draws),
          pval: uBt.top1_any_pvalue,
          padj: pickAdjPval(uBt, "top1_any"),
        });
        rows.push({
          label: "不定位去重 4 码（至少中1）",
          rate: uBt.top4_any_rate,
          hits: uBt.top4_any_hits,
          total: uBt.n_draws,
          unit: "期",
          base: b4,
          ci: resolveCI(uBt.top4_any_ci || uBt.top4_ci95, uBt.top4_any_ci_low, uBt.top4_any_ci_high, uBt.top4_any_hits, uBt.n_draws),
          pval: uBt.top4_any_pvalue,
          padj: pickAdjPval(uBt, "top4_any"),
        });
      }
      if (ov) {
        const t1b = isFiniteNum(ov.top1_baseline) ? ov.top1_baseline : 0.1;
        const t3b = isFiniteNum(ov.top3_baseline) ? ov.top3_baseline : 0.3;
        const t5b = isFiniteNum(ov.top5_baseline) ? ov.top5_baseline : 0.5;
        rows.push({
          label: "定位单码 Top-1",
          rate: ov.top1_rate,
          hits: ov.top1_hits,
          total: ov.total_predictions,
          unit: "位次",
          base: t1b,
          ci: resolveCI(ov.top1_ci || ov.top1_ci95, ov.top1_ci_low, ov.top1_ci_high, ov.top1_hits, ov.total_predictions),
          pval: ov.top1_pvalue,
          padj: pickAdjPval(ov, "top1"),
        });
        rows.push({
          label: "定位单码 Top-3",
          rate: ov.top3_rate,
          hits: ov.top3_hits,
          total: ov.total_predictions,
          unit: "位次",
          base: t3b,
          ci: resolveCI(ov.top3_ci || ov.top3_ci95, ov.top3_ci_low, ov.top3_ci_high, ov.top3_hits, ov.total_predictions),
          pval: ov.top3_pvalue,
          padj: pickAdjPval(ov, "top3"),
        });
        rows.push({
          label: "定位单码 Top-5",
          rate: ov.top5_rate,
          hits: ov.top5_hits,
          total: ov.total_predictions,
          unit: "位次",
          base: t5b,
          ci: resolveCI(ov.top5_ci || ov.top5_ci95, ov.top5_ci_low, ov.top5_ci_high, ov.top5_hits, ov.total_predictions),
          pval: ov.top5_pvalue,
          padj: pickAdjPval(ov, "top5"),
        });
      }

      const statMeta = data && (data.statistical_summary || data.holdout_eval || data.multiple_testing || data.significance);
      const holdoutMeta = data && data.holdout_eval && typeof data.holdout_eval === "object" ? data.holdout_eval : null;
      const modelNote = (data && (data.honest_note || data.model_note || data.disclaimer))
        || (statMeta && (statMeta.note || statMeta.conclusion || statMeta.summary))
        || "";
      const conclusionText = (data && data.statistical_summary && data.statistical_summary.conclusion) || "";
      const corrMethod = (statMeta && (statMeta.correction_method || statMeta.method)) || (data && data.correction_method) || null;
      const nTrials = (statMeta && (statMeta.n_trials || statMeta.num_trials)) || (data && data.n_trials) || null;
      const holdoutDesc = holdoutMeta && (holdoutMeta.holdout_draws || holdoutMeta.n_dev_trials)
        ? `锁定 Holdout 一次性评估（${escapeHtml(holdoutMeta.holdout_draws ?? "—")} 期，开发集试验 N=${escapeHtml(holdoutMeta.n_dev_trials ?? nTrials ?? "—")}）：${holdoutMeta.holdout_is_significant ? "存在差异" : "多重比较校正后无显著提升"}`
        : "";

      if (!rows.length && !statMeta && !modelNote) {
        return "";
      }

      return `
        <div class="sub-panel" style="margin-bottom:14px;display:grid;gap:10px;border-color:rgba(245,158,11,0.34);">
          <div class="row" style="gap:8px;">
            <div>
              <div class="hud-tag" style="margin-bottom:2px;">STATISTICAL BENCHMARK // HIT RATE VS RANDOM BASELINE</div>
              <strong style="font-size:14px;color:#f8fafc;">回测命中率 vs 随机基准 · 样本量、95% 置信区间与统计检验 p 值总览</strong>
            </div>
            <div class="row" style="gap:6px;">
              ${corrMethod ? `<span class="pill top1">多重校正: ${escapeHtml(corrMethod)}${isFiniteNum(nTrials) ? ` (N=${escapeHtml(nTrials)})` : ""}</span>` : ""}
              ${statMeta && typeof statMeta.is_significant === "boolean"
                ? `<span class="pill ${statMeta.is_significant ? "warn" : "neutral"}">${statMeta.is_significant ? "样本外检验存在名义差异" : "与纯随机无显著提升"}</span>`
                : ""}
            </div>
          </div>

          ${rows.length ? `
            <div class="table-viewport" style="max-height:none;">
              <table class="compact-table">
                <thead>
                  <tr>
                    <th>评估维度</th>
                    <th>实测命中率</th>
                    <th>随机基准</th>
                    <th>差值</th>
                    <th>样本量 (命中/总计)</th>
                    <th>95% 置信区间</th>
                    <th>二项检验 p 值</th>
                    <th>统计结论</th>
                  </tr>
                </thead>
                <tbody>
                  ${rows.map(r => `
                    <tr>
                      <td style="text-align:left;"><strong>${escapeHtml(r.label)}</strong></td>
                      <td class="mono" style="font-weight:700;color:#e0f2fe;">${fmtPct(r.rate, 2)}</td>
                      <td class="mono muted-text">${fmtPct(r.base, 2)}</td>
                      <td class="mono"><span class="pill ${deltaClass(r.rate, r.base)}">${fmtDeltaPct(r.rate, r.base)}</span></td>
                      <td class="mono">${escapeHtml(r.hits ?? "—")} / ${escapeHtml(r.total ?? "—")} ${escapeHtml(r.unit)}</td>
                      <td class="mono">${fmtCI(r.ci)}</td>
                      <td class="mono">${fmtPval(r.pval)}${isFiniteNum(r.padj) ? `<br/><span class="muted-text">校正 p=${fmtPval(r.padj)}</span>` : ""}</td>
                      <td>${sigStatusBadge(r.pval, r.padj)}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          ` : ""}

          ${(conclusionText || holdoutDesc || modelNote) ? `
            <div class="info-box" style="margin:0;">
              ${conclusionText ? `<div><strong>统计结论：</strong>${escapeHtml(conclusionText)}</div>` : ""}
              ${holdoutDesc ? `<div><strong>全量 Holdout 基准：</strong>${holdoutDesc}</div>` : ""}
              ${modelNote ? `<div><strong>模型评估说明：</strong>${escapeHtml(modelNote)}</div>` : ""}
            </div>
          ` : ""}

          <div class="warn-box" style="margin:0;">
            <strong>诚实声明：</strong>排列五每期为独立均匀随机开奖，历史统计与机器学习预测不能提高实际中奖概率，回测与模型输出仅供研究参考。
          </div>
        </div>
      `;
    }

    function renderMlResult(data) {
      const positions = Array.isArray(data.positions) ? data.positions : [];
      const front4 = Array.isArray(data.predicted_front4)
        ? data.predicted_front4
        : positions.map(p => p.predicted_digit);
      const uniformLL = isFiniteNum(data.uniform_logloss) ? data.uniform_logloss : 2.3026;
      const top3Summary = positions.map(p => {
        const list = deriveTopK(p, 3).map(t => t.digit).join(",");
        return `${escapeHtml(String(p.position || "").replace("位", ""))}[${escapeHtml(list)}]`;
      }).join(" · ");
      const hasUnordered = Boolean(data.unordered && typeof data.unordered === "object");
      const fallbackBanner = (data.fallback || data.warning)
        ? `<div class="warn-box" style="margin-bottom:12px;"><strong>数据来源与回退提示：</strong>${escapeHtml(data.warning || "当前使用本地缓存数据进行计算。")}</div>`
        : "";

      return `
        ${fallbackBanner}
        ${hasUnordered ? `
          <div class="row" style="margin-bottom:4px;">
            <div class="hud-tabs" role="tablist" aria-label="预测视图切换">
              <button type="button" class="hud-tab active" data-hud-view="all">全部展示</button>
              <button type="button" class="hud-tab" data-hud-view="unordered">仅看不定位</button>
              <button type="button" class="hud-tab" data-hud-view="positional">仅看分位置</button>
            </div>
            <span class="muted-text">支持切换查看不定位重点码或万/千/百/十逐位推荐</span>
          </div>
        ` : ""}

        ${hasUnordered ? renderUnorderedSection(data.unordered, data) : ""}

        <div data-hud-pane="positional">
          ${hasUnordered ? `
            <div class="section-divider">
              <div>
                <strong style="font-size:15px;">分位置参考（万 / 千 / 百 / 十位 — 需位置完全对应）</strong>
              </div>
              <span class="pill neutral">单码随机水平 10.0%</span>
            </div>
          ` : ""}

          <div class="sub-panel" style="margin-bottom:12px;">
            <div class="row" style="gap:10px;">
              <div>
                <div style="font-size:14px;font-weight:700;margin-bottom:4px;color:#e0f2fe;">
                  下一期（目标日期 ${escapeHtml(data.target_date || "—")}）分位置参考组合
                </div>
                <div class="muted-text">
                  训练样本：${escapeHtml(data.train_samples ?? "—")} 期（最新第 ${escapeHtml(data.latest_issue || "—")} 期 ${escapeHtml(data.latest_date || "—")}）
                  ${isFiniteNum(data.elapsed_seconds) ? ` · 耗时 ${data.elapsed_seconds.toFixed(2)} 秒` : ""}
                </div>
              </div>
              <div style="text-align:right;">
                <div class="row" style="gap:7px;justify-content:flex-end;">
                  <span class="muted-text">各位置首选：</span>
                  ${front4.map((d, i) => `<span class="ball sm pos${i}">${escapeHtml(d)}</span>`).join("")}
                </div>
                ${top3Summary ? `<div class="muted-text mono" style="margin-top:6px;">各位置 Top-3：${top3Summary}</div>` : ""}
              </div>
            </div>
          </div>

          <div class="grid4">
            ${positions.map((p, idx) => renderPositionCard(p, idx, data)).join("")}
          </div>

          <details class="advanced-box" style="margin-top:14px;">
            <summary>展开专业统计与历史回测数据（p 值 / LogLoss / 逐期回测明细）</summary>
            <div class="advanced-body">
              ${renderSignificanceSummary(data)}
              ${renderBacktestSection(data.backtest)}
            </div>
          </details>
        </div>
      `;
    }

    document.getElementById("ml-result").addEventListener("click", (e) => {
      const target = e.target && e.target.closest ? e.target.closest("[data-hud-view]") : null;
      if (!target) return;
      const view = target.getAttribute("data-hud-view");
      const root = document.getElementById("ml-result");
      if (!root || !root.querySelectorAll) return;
      root.querySelectorAll("[data-hud-view]").forEach(btn => {
        btn.classList.toggle("active", btn.getAttribute("data-hud-view") === view);
      });
      root.querySelectorAll("[data-hud-pane]").forEach(pane => {
        const key = pane.getAttribute("data-hud-pane");
        pane.style.display = (view === "all" || view === key) ? "" : "none";
      });
    });

    document.getElementById("ml-btn").addEventListener("click", async () => {
      const btn = document.getElementById("ml-btn");
      const box = document.getElementById("ml-result");
      const winRaw = document.getElementById("ml-window").value;
      const btRaw = document.getElementById("ml-backtest").value;
      const isFull = winRaw === "full";
      const includeBacktest = btRaw !== "off";
      const reqPayload = isFull
        ? { full_history: true, include_backtest: includeBacktest }
        : { train_window: Number(winRaw), full_history: false, include_backtest: includeBacktest };
      if (includeBacktest && btRaw !== "auto") {
        reqPayload.backtest_draws = Number(btRaw);
      }

      btn.disabled = true;
      btn.textContent = includeBacktest ? "训练与回测中..." : "模型预测中...";
      setSystemState("computing", includeBacktest ? "COMPUTING BACKTEST..." : "COMPUTING FORECAST...");
      box.innerHTML = renderComputingState(includeBacktest, isFull);
      const controller = new AbortController();
      const timeoutMs = isFull ? 195000 : 100000;
      const timerId = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const res = await fetch("/api/ml_predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(reqPayload),
          signal: controller.signal,
        });
        const data = await res.json();
        if (!res.ok) {
          box.innerHTML = `<div class="warn-box">${escapeHtml(data.error || "模型运行失败")}</div>`;
          setSystemState("error", res.status === 504 ? "COMPUTE TIMEOUT" : "COMPUTE ERROR");
          return;
        }
        box.innerHTML = renderMlResult(data);
        setSystemState("online", (data.fallback || data.warning) ? "CACHE FALLBACK" : "SYSTEM ONLINE");
      } catch (err) {
        const isTimeout = err && err.name === "AbortError";
        const msg = isTimeout
          ? `请求等待超时（超过 ${Math.round(timeoutMs / 1000)} 秒），请缩小训练窗口或选择「仅预测」后重试。`
          : (err && err.message ? err.message : err);
        box.innerHTML = `<div class="warn-box">请求失败：${escapeHtml(msg)}</div>`;
        setSystemState("error", isTimeout ? "REQUEST TIMEOUT" : "LINK ERROR");
      } finally {
        clearTimeout(timerId);
        btn.disabled = false;
        btn.textContent = "运行深度预测";
      }
    });
    const isAndroidWebView = () =>
      Boolean(window.AndroidBridge) || (document.body && document.body.classList.contains("android-app"));
    const shutdownBtn = document.getElementById("shutdown-btn");
    function syncAndroidShutdownButton() {
      if (!shutdownBtn) return;
      if (isAndroidWebView()) {
        document.body.classList.add("android-app");
        if (window.AndroidBridge && typeof window.AndroidBridge.exitApp === "function") {
          shutdownBtn.textContent = "退出应用";
          shutdownBtn.style.display = "";
        } else {
          shutdownBtn.style.display = "none";
        }
      }
    }
    syncAndroidShutdownButton();
    document.addEventListener("DOMContentLoaded", syncAndroidShutdownButton);

    shutdownBtn.addEventListener("click", async () => {
      if (isAndroidWebView()) {
        if (window.AndroidBridge && typeof window.AndroidBridge.exitApp === "function") {
          if (window.confirm("确定要退出排列五分析助手吗？")) {
            window.AndroidBridge.exitApp();
          }
        }
        return;
      }
      const btn = shutdownBtn;
      btn.disabled = true;
      btn.textContent = "正在关闭...";
      setSystemState("error", "SHUTTING DOWN...");
      try {
        await fetch("/api/shutdown", { method: "POST" });
      } catch {}
      document.body.innerHTML = `
        <div style="max-width:520px;margin:96px auto;background:rgba(11,19,36,0.88);border:1px solid rgba(56,189,248,0.32);border-radius:14px;padding:28px;text-align:center;box-shadow:0 16px 40px rgba(2,6,23,0.7);">
          <div style="font-family:ui-monospace,monospace;font-size:11px;letter-spacing:0.14em;color:#fb7185;margin-bottom:8px;">PL5 HUD // OFFLINE</div>
          <h2 style="margin:0 0 10px 0;color:#f1f5f9;">排列五量化看板服务已关闭</h2>
          <p style="color:#94a3b8;font-size:13px;margin:0;line-height:1.6;">您可以关闭此页面；需要再次使用时双击「一键启动与关闭.command」即可重新唤醒本地服务。</p>
        </div>
      `;
    });

    let latestPatternData = null;
    let rpAbortController = null;

    function lifecycleBadge(st) {
      const s = String(st || "DORMANT").toUpperCase();
      if (s === "ACTIVE") return `<span class="pill good">活跃中</span>`;
      if (s === "DECAY_WARNING") return `<span class="pill warn">开始衰减</span>`;
      if (s === "EXPIRED") return `<span class="pill hot">已失效</span>`;
      return `<span class="pill neutral">未触发</span>`;
    }

    function renderPatternGateBanner(gate) {
      const g = gate && typeof gate === "object" ? gate : {};
      const status = String(g.status || "RED").toUpperCase();
      let borderCol = "rgba(251, 113, 133, 0.52)";
      let bgCol = "rgba(251, 113, 133, 0.09)";
      let pillCls = "hot";
      let pillText = "红灯 · 暂无规律";
      if (status === "GREEN") {
        borderCol = "rgba(52, 211, 153, 0.55)";
        bgCol = "rgba(16, 185, 129, 0.11)";
        pillCls = "good";
        pillText = "绿灯 · 显著信号";
      } else if (status === "AMBER") {
        borderCol = "rgba(245, 158, 11, 0.52)";
        bgCol = "rgba(245, 158, 11, 0.10)";
        pillCls = "warn";
        pillText = "黄灯 · 建议观望";
      }
      const nRaw = g.n_raw_p_lt_005 ?? 0;
      const nTot = g.n_rules_total ?? 129;
      const plainSummary = status === "GREEN"
        ? `共扫了 ${nTot} 条规律，发现通过严格统计学复核的显著规律，可结合追号周期观察。`
        : (status === "AMBER"
          ? `扫了 ${nTot} 条规律，有 ${nRaw} 条近期偏热，但统计检验属于正常随机波动，不算稳定规律。`
          : `扫了 ${nTot} 条规律，近期没有明显偏热的规律，当前属于正常随机波动。`);
      return `
        <div style="border:1px solid ${borderCol};background:${bgCol};border-radius:11px;padding:13px 15px;display:grid;gap:7px;">
          <div class="row" style="gap:8px;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="pill ${pillCls}" style="font-size:12px;">${pillText}</span>
              <strong style="font-size:15px;color:#f8fafc;">${escapeHtml(g.headline || pillText)}</strong>
            </div>
            <div class="muted-text">
              近期偏热 <strong>${escapeHtml(nRaw)}</strong> / ${escapeHtml(nTot)} 条 · 严格过关 <strong>${escapeHtml(g.n_fdr_lt_010 ?? 0)}</strong> 条
            </div>
          </div>
          <div style="line-height:1.6;color:#e2e8f0;font-size:13px;">${escapeHtml(plainSummary)}</div>
        </div>
      `;
    }

    function renderPatternCandidateCell(rule, gate, mode) {
      const cand = rule && rule.next_candidates && typeof rule.next_candidates === "object" ? rule.next_candidates : {};
      const digits = Array.isArray(cand.digits) ? cand.digits : [];
      const label = cand.label || "—";
      const canRec = Boolean(gate && gate.can_recommend);
      const candContent = digits.length
        ? `<div class="chip-group" style="gap:4px;">${digits.map(d => `<span class="digit-chip" style="width:24px;height:24px;font-size:12px;">${escapeHtml(d)}</span>`).join("")}</div><div class="muted-text" style="font-size:11px;margin-top:3px;">${escapeHtml(label)}</div>`
        : `<span class="pill neutral">${escapeHtml(label)}</span>`;
      if (mode === "strict" && !canRec) {
        return `
          <div style="display:grid;gap:4px;justify-items:center;">
            <span class="pill warn" style="font-size:11px;">观望中（已隐藏）</span>
            <details style="font-size:11px;">
              <summary class="muted-text" style="cursor:pointer;">展开参考号码</summary>
              <div style="margin-top:5px;">${candContent}</div>
            </details>
          </div>
        `;
      }
      if (!canRec) {
        return `<div style="display:grid;gap:4px;justify-items:center;"><span class="pill neutral" style="font-size:11px;">仅供观察</span>${candContent}</div>`;
      }
      return candContent;
    }

    function renderRecentPatterns(data) {
      if (!data || typeof data !== "object") return "";
      const modeEl = document.getElementById("rp-guardrail-mode");
      const mode = modeEl ? modeEl.value : "strict";
      const gate = data.abstention_gate || {};
      const rules = Array.isArray(data.active_rules) ? data.active_rules : [];
      const bt = data.recent_backtest_summary && typeof data.recent_backtest_summary === "object" ? data.recent_backtest_summary : null;
      const top1 = rules.length ? rules[0] : null;
      const top1Mh = top1 && top1.multi_horizon ? top1.multi_horizon : {};
      const top1Guard = top1 && top1.honest_guardrail ? top1.honest_guardrail : {};
      const winIssues = Array.isArray(data.window_issues) && data.window_issues.length >= 2
        ? `${escapeHtml(data.window_issues[0])} ~ ${escapeHtml(data.window_issues[1])}`
        : "—";
      const fallbackBanner = (data.fallback || data.warning)
        ? `<div class="warn-box"><strong>数据提示：</strong>${escapeHtml(data.warning || "当前使用本地 90 期缓存计算。")}</div>`
        : "";

      const appRate = bt ? bt.top1_apparent_hit_rate : (top1 ? top1.recent_hit_ratio : null);
      const oosRate = bt ? bt.top1_oos_h1_rate : top1Guard.family_oos_when_top1_rate;
      const oosBase = bt ? bt.top1_oos_h1_baseline : top1Guard.family_oos_expected_p0;
      const oosCi = bt ? resolveCI(bt.top1_oos_h1_wilson_ci) : null;

      const covRate = bt ? bt.horizon_at_least_1_rate : top1Mh.p_hit_at_least_1_base;
      const covBase = bt ? bt.horizon_at_least_1_baseline : top1Mh.p_hit_at_least_1_base;

      return `
        <div style="display:grid;gap:14px;">
          ${fallbackBanner}
          ${renderPatternGateBanner(gate)}

          <div class="grid3">
            <div class="kpi-card">
              <div class="kpi-label">近期扫描结果（近 ${escapeHtml(data.window ?? "—")} 期 · ${winIssues}）</div>
              <div class="kpi-val">${escapeHtml(gate.n_raw_p_lt_005 ?? 0)} <span style="font-size:13px;color:var(--muted);">/ ${escapeHtml(gate.n_rules_total ?? 129)} 条看似偏热</span></div>
              <div class="kpi-sub">
                最新第 ${escapeHtml(data.as_of_issue || "—")} 期 [${escapeHtml((data.as_of_digits || []).join("-"))}] · 严格校正通过 ${escapeHtml(gate.n_fdr_lt_010 ?? 0)} 条
              </div>
            </div>

            <div class="kpi-card">
              <div class="kpi-label">历史教训：选出“近期最准”后下期真实命中</div>
              <div class="kpi-val" style="font-size:18px;">
                下期实测 ${fmtPct(oosRate, 1)} <span style="font-size:12px;color:var(--muted);">vs 表面 ${fmtPct(appRate, 1)}</span>
              </div>
              ${renderMetricBar(oosRate, oosBase, "emerald")}
              <div class="kpi-sub">
                和随机理论水平（${fmtPct(oosBase, 1)}）几乎一致，说明“近期很准”多半会回归平时水平
              </div>
            </div>

            <div class="kpi-card">
              <div class="kpi-label">按追 ${escapeHtml(data.horizon ?? "—")} 期算 · 覆盖与连挂风险</div>
              <div class="kpi-val" style="font-size:18px;">
                ${bt ? `实测 ${fmtPct(covRate, 1)}` : `理论 ${fmtPct(top1Mh.p_hit_at_least_1_base, 1)}`}
                <span style="font-size:12px;color:var(--muted);">vs 理论 ${fmtPct(covBase, 1)}</span>
              </div>
              ${renderMetricBar(covRate, covBase, "indigo")}
              <div class="kpi-sub">
                第 1 名规律当前连续未中 <strong>${escapeHtml(top1Mh.current_miss_streak ?? 0)}</strong> 期 · 正常平均间隔 ${isFiniteNum(top1Mh.theo_mean_miss) ? top1Mh.theo_mean_miss.toFixed(1) : "—"} 期
              </div>
            </div>
          </div>

          ${rules.length ? `
            <div class="table-viewport" style="max-height:420px;">
              <table class="compact-table">
                <thead>
                  <tr>
                    <th>排名</th>
                    <th style="text-align:left;">规律大白话</th>
                    <th>当前状态</th>
                    <th>近 ${escapeHtml(data.window ?? "")} 期命中（对比平时）</th>
                    <th>下期参考号码（第 ${escapeHtml(data.target_issue_hint || "下期")} 期）</th>
                    <th>追 ${escapeHtml(data.horizon ?? "")} 期至少中1 / 当前连挂</th>
                  </tr>
                </thead>
                <tbody>
                  ${rules.map(r => {
                    const mh = r.multi_horizon || {};
                    const g = r.honest_guardrail || {};
                    return `
                      <tr>
                        <td class="mono" style="color:#a5f3fc;font-weight:700;">#${escapeHtml(r.rank)}</td>
                        <td style="text-align:left;">
                          <div style="font-weight:600;color:#f8fafc;">${escapeHtml(r.desc_zh || r.rule_id)}</div>
                          <div class="muted-text" style="font-size:11px;">历史同类排第一后，下期实测 ${fmtPct(g.family_oos_when_top1_rate, 1)}（平时 ${fmtPct(g.family_oos_expected_p0, 1)}）</div>
                        </td>
                        <td>${lifecycleBadge(r.lifecycle_state)}</td>
                        <td class="mono">
                          <strong>${escapeHtml(r.recent_hits)}/${escapeHtml(r.window)} 期</strong> (${fmtPct(r.recent_hit_ratio, 0)})<br/>
                          <span class="muted-text">平时 ${fmtPct(r.exact_p0, 1)} · <span class="pill ${deltaClass(r.recent_hit_ratio, r.exact_p0)}" style="font-size:10px;padding:0 5px;">${fmtDeltaPct(r.recent_hit_ratio, r.exact_p0)}</span></span>
                        </td>
                        <td>${renderPatternCandidateCell(r, gate, mode)}</td>
                        <td class="mono">
                          理论 ${fmtPct(mh.p_hit_at_least_1_base, 1)}<br/>
                          <span class="muted-text">连挂 ${escapeHtml(mh.current_miss_streak ?? 0)} 期（95%上限 ${escapeHtml(mh.theo_p95_miss ?? "—")} 期）</span>
                        </td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : `<div class="info-box">当前窗口暂无可展示的活跃规律。</div>`}

          <details class="advanced-box">
            <summary>展开专业统计与历史回测数据（原始 p 值 / BH-FDR q 值 / 7,807 期历史样本外验证）</summary>
            <div class="advanced-body">
              <div class="info-box" style="margin:0;">
                <div><strong>多重检验统计摘要：</strong>原始 p&lt;0.05 共 ${escapeHtml(gate.n_raw_p_lt_005 ?? 0)} 条，p&lt;0.01 共 ${escapeHtml(gate.n_raw_p_lt_001 ?? 0)} 条，BH-FDR&lt;0.10 共 ${escapeHtml(gate.n_fdr_lt_010 ?? 0)} 条，最小 BH-FDR q = ${fmtPval(gate.min_bh_fdr_q)}。</div>
                ${bt ? `<div><strong>近 ${escapeHtml(bt.eval_draws ?? "—")} 期滚动回测：</strong>Top-1 表观 ${fmtPct(appRate, 2)} → OOS 实测 ${fmtPct(oosRate, 2)} vs 基准 ${fmtPct(oosBase, 2)}，95% Wilson CI ${fmtCI(oosCi)}，p = ${fmtPval(bt.top1_oos_h1_pvalue)}；H=${escapeHtml(data.horizon)} 非重叠覆盖 ${fmtPct(covRate, 2)} vs ${fmtPct(covBase, 2)}。</div>` : ""}
              </div>
              ${rules.length ? `
                <div class="table-viewport" style="max-height:300px;">
                  <table class="compact-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th style="text-align:left;">规则 ID &amp; 作用域</th>
                        <th>原始 p</th>
                        <th>BH-FDR q</th>
                        <th>7,807 期族 OOS 延续率</th>
                        <th>7,807 全期命中</th>
                        <th style="text-align:left;">结论</th>
                      </tr>
                    </thead>
                    <tbody>
                      ${rules.map(r => {
                        const g = r.honest_guardrail || {};
                        return `
                          <tr>
                            <td class="mono">#${escapeHtml(r.rank)}</td>
                            <td style="text-align:left;" class="mono">${escapeHtml(r.rule_id)} · ${escapeHtml(r.scope)}</td>
                            <td class="mono">${fmtPval(r.binomial_p)}</td>
                            <td class="mono">${fmtPval(r.bh_fdr_q)}</td>
                            <td class="mono">${fmtPct(g.family_oos_when_top1_rate, 2)} vs ${fmtPct(g.family_oos_expected_p0, 2)} (n=${escapeHtml(g.family_oos_n_selected ?? "—")})</td>
                            <td class="mono">${fmtPct(g.rule_full_7807_rate, 2)}</td>
                            <td style="text-align:left;">${escapeHtml(g.verdict || "")}</td>
                          </tr>
                        `;
                      }).join("")}
                    </tbody>
                  </table>
                </div>
              ` : ""}
            </div>
          </details>

          ${data.honest_note ? `
            <div class="warn-box" style="margin:0;">
              <strong>说明：</strong>${escapeHtml(data.honest_note)}
            </div>
          ` : ""}
        </div>
      `;
    }

    async function scanRecentPatterns() {
      const btn = document.getElementById("rp-btn");
      const box = document.getElementById("rp-result");
      const winEl = document.getElementById("rp-window");
      const horEl = document.getElementById("rp-horizon");
      if (!btn || !box || !winEl || !horEl) return;

      if (rpAbortController) {
        rpAbortController.abort();
      }
      const myController = new AbortController();
      rpAbortController = myController;
      let timedOut = false;
      const timeoutMs = 15000;
      const timerId = setTimeout(() => {
        timedOut = true;
        myController.abort();
      }, timeoutMs);

      btn.disabled = true;
      btn.textContent = "扫描中...";
      setSystemState("computing", "SCANNING PATTERNS...");
      try {
        const res = await fetch("/api/recent_patterns", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            window: Number(winEl.value),
            horizon: Number(horEl.value),
            use_full_cache: true,
            include_oos_backtest: true,
            backtest_draws: 200,
            top_k: 10,
          }),
          signal: myController.signal,
        });
        const data = await res.json();
        if (myController !== rpAbortController) return;
        if (!res.ok) {
          box.innerHTML = `<div class="warn-box">${escapeHtml(data.error || "近期规律扫描失败")}</div>`;
          setSystemState("error", res.status === 504 ? "PATTERN TIMEOUT" : "PATTERN ERROR");
          return;
        }
        latestPatternData = data;
        box.innerHTML = renderRecentPatterns(data);
        renderOverview();
        const hasFallback = Boolean((state && (state.fallback || state.warning)) || data.fallback || data.warning);
        setSystemState("online", hasFallback ? "CACHE FALLBACK" : "SYSTEM ONLINE");
      } catch (err) {
        if (myController !== rpAbortController) return;
        if (err && err.name === "AbortError") {
          if (timedOut) {
            box.innerHTML = `<div class="warn-box">近期规律扫描超时（超过 ${Math.round(timeoutMs / 1000)} 秒），请重试。</div>`;
            setSystemState("error", "PATTERN TIMEOUT");
          }
        } else {
          const msg = err && err.message ? err.message : err;
          box.innerHTML = `<div class="warn-box">近期规律请求失败：${escapeHtml(msg)}</div>`;
          setSystemState("error", "LINK ERROR");
        }
      } finally {
        clearTimeout(timerId);
        if (myController === rpAbortController) {
          btn.disabled = false;
          btn.textContent = "扫描近期规律";
        }
      }
    }

    document.getElementById("rp-btn").addEventListener("click", () => {
      void scanRecentPatterns();
    });
    document.getElementById("rp-window").addEventListener("change", () => {
      const gw = document.getElementById("global-window");
      const rw = document.getElementById("rp-window");
      const cw = document.getElementById("cf-window");
      if (gw && rw && cw) { gw.value = rw.value; cw.value = rw.value; }
      void scanRecentPatterns();
      void runCombinedFusion();
    });
    document.getElementById("rp-horizon").addEventListener("change", () => {
      const gh = document.getElementById("global-horizon");
      const rh = document.getElementById("rp-horizon");
      const ch = document.getElementById("cf-horizon");
      if (gh && rh && ch) { gh.value = rh.value; ch.value = rh.value; }
      void scanRecentPatterns();
      void runCombinedFusion();
    });
    document.getElementById("rp-guardrail-mode").addEventListener("change", () => {
      const gm = document.getElementById("global-mode");
      const rm = document.getElementById("rp-guardrail-mode");
      const cm = document.getElementById("cf-guardrail-mode");
      if (gm && rm && cm) { gm.value = rm.value; cm.value = rm.value; }
      syncControlsFromGlobal(false);
    });

    let latestFusionData = null;
    let cfAbortController = null;

    function renderFusionGateBanner(gate) {
      const g = gate && typeof gate === "object" ? gate : {};
      const status = String(g.status || "RED").toUpperCase();
      let borderCol = "rgba(251, 113, 133, 0.52)";
      let bgCol = "rgba(251, 113, 133, 0.09)";
      let pillCls = "hot";
      let pillText = "红灯 · 暂无规律";
      if (status === "GREEN") {
        borderCol = "rgba(52, 211, 153, 0.55)";
        bgCol = "rgba(16, 185, 129, 0.11)";
        pillCls = "good";
        pillText = "绿灯 · 显著信号";
      } else if (status === "AMBER") {
        borderCol = "rgba(245, 158, 11, 0.52)";
        bgCol = "rgba(245, 158, 11, 0.10)";
        pillCls = "warn";
        pillText = "黄灯 · 建议观望";
      }
      const maxVotes = g.max_consensus_votes ?? 0;
      const nGe2 = g.n_scopes_ge2_consensus ?? 0;
      const plainSummary = status === "GREEN"
        ? `近期规律检验通过且最高 ${maxVotes}/4 路方法一致看好，可按设定追号周期观察。`
        : (status === "AMBER"
          ? `虽然有 ${nGe2} 个位置达到 ${maxVotes}/4 路方法一致，但统计检验属于正常随机波动，建议以观望为主。`
          : `各路方法意见分散且无近期规律，建议观望。`);
      return `
        <div style="border:1px solid ${borderCol};background:${bgCol};border-radius:11px;padding:13px 15px;display:grid;gap:7px;">
          <div class="row" style="gap:8px;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span class="pill ${pillCls}" style="font-size:12px;">${pillText}</span>
              <strong style="font-size:15px;color:#f8fafc;">${escapeHtml(g.headline || pillText)}</strong>
            </div>
            <div class="muted-text">
              最高 <strong>${escapeHtml(maxVotes)}/4</strong> 路一致 · ≥2路一致 <strong>${escapeHtml(nGe2)}</strong>/5 席
            </div>
          </div>
          <div style="line-height:1.6;color:#e2e8f0;font-size:13px;">${escapeHtml(plainSummary)}</div>
        </div>
      `;
    }

    function renderDigitChipsInline(arr, emptyText = "—") {
      const list = Array.isArray(arr) ? arr : [];
      if (!list.length) return `<span class="muted-text mono">${escapeHtml(emptyText)}</span>`;
      return `<div class="chip-group" style="gap:3px;">${list.map(d => `<span class="digit-chip" style="width:22px;height:22px;font-size:12px;">${escapeHtml(d)}</span>`).join("")}</div>`;
    }

    function renderFusionProtectedBlock(contentHtml, gate, mode, summaryText = "观望中 · 展开参考") {
      const canRec = Boolean(gate && gate.can_recommend);
      if (mode === "strict" && !canRec) {
        return `
          <details style="font-size:11px;">
            <summary class="muted-text" style="cursor:pointer;">${escapeHtml(summaryText)}</summary>
            <div style="margin-top:4px;">${contentHtml}</div>
          </details>
        `;
      }
      return contentHtml;
    }

    function renderCombinedFusion(data) {
      if (!data || typeof data !== "object") return "";
      const modeEl = document.getElementById("cf-guardrail-mode");
      const mode = modeEl ? modeEl.value : "strict";
      const gate = data.abstention_gate || {};
      const hw = data.hedge_weights || {};
      const posAvg = hw.positional_avg || {};
      const unordW = hw.unordered || {};
      const matrix = Array.isArray(data.pillar_matrix) ? data.pillar_matrix : [];
      const bt = data.recent_backtest_summary && typeof data.recent_backtest_summary === "object" ? data.recent_backtest_summary : null;
      const models = bt && bt.models ? bt.models : {};
      const consBt = bt && bt.consensus_ge2_of_4 ? bt.consensus_ge2_of_4 : {};
      const hedgeModel = models.DiscountedHedge || {};
      const ablation = data.historical_7807_ablation || {};
      const ablRows = Array.isArray(ablation.benchmarks) ? ablation.benchmarks : [];

      const fallbackBanner = (data.fallback || data.warning)
        ? `<div class="warn-box"><strong>数据提示：</strong>${escapeHtml(data.warning || "当前使用本地 90 期缓存计算。")}</div>`
        : "";

      const unifSharePos = hw.uniform_share_pos;
      const unifShareUnord = hw.uniform_share_unord;
      const learnPillars = ["ML_Stat", "RecentRuleVote", "EWMA_Recency", "Omission_Cold"];
      const learnLabels = { ML_Stat: "历史统计", RecentRuleVote: "近期规律", EWMA_Recency: "近期冷热", Omission_Cold: "长期遗漏" };

      const uniformLL = bt && isFiniteNum(bt.uniform_logloss) ? bt.uniform_logloss : 2.302585;
      const hedgeLL = hedgeModel.pos_logloss;
      const llDiff = isFiniteNum(hedgeLL) ? hedgeLL - uniformLL : null;
      const llVisualScore = isFiniteNum(hedgeLL) ? Math.max(0.02, Math.min(0.98, 0.5 - (hedgeLL - uniformLL) * 9.5)) : 0.5;
      const consPos = consBt.positional || {};
      const consUn = consBt.unordered || {};

      const modelOrder = ["UniformPrior", "DiscountedHedge", "ML_Stat", "RecentRuleVote", "EWMA_Recency", "Omission_Cold"];
      const modelLabels = {
        UniformPrior: "纯随机保底（UniformPrior）",
        DiscountedHedge: "综合加权（DiscountedHedge）",
        ML_Stat: "历史统计（ML_Stat）",
        RecentRuleVote: "近期规律（RecentRuleVote）",
        EWMA_Recency: "近期冷热（EWMA_Recency）",
        Omission_Cold: "长期遗漏（Omission_Cold）",
      };
      const sourceLabelZh = (s) => String(s || "").replace("ML_Stat", "历史统计").replace("RecentRuleVote", "近期规律");

      return `
        <div style="display:grid;gap:14px;">
          ${fallbackBanner}
          ${renderFusionGateBanner(gate)}

          <div class="grid3">
            <div class="kpi-card">
              <div class="kpi-label">系统自动话语权分配</div>
              <div class="kpi-val" style="font-size:18px;">
                纯随机保底 <span style="color:#6ee7b7;">${fmtPct(unifSharePos, 1)}</span>
                <span style="font-size:12px;color:var(--muted);">/ 不定位 ${fmtPct(unifShareUnord, 1)}</span>
              </div>
              ${renderMetricBar(unifSharePos, 0.5, "emerald")}
              <div class="kpi-sub" style="display:grid;gap:2px;">
                <div>系统自动给「纯随机保底」分配了 ${fmtPct(unifSharePos, 1)} 话语权，说明历史验证其他方法都不比随机更准</div>
                <div>其余4路(不定位): ${learnPillars.map(k => `${learnLabels[k]} ${fmtPct(unordW[k], 1)}`).join(" · ")}</div>
              </div>
            </div>

            <div class="kpi-card">
              <div class="kpi-label">多路共振与近 ${escapeHtml(bt ? bt.eval_draws : "—")} 期实测</div>
              <div class="kpi-val" style="font-size:18px;">
                最高 ${escapeHtml(gate.max_consensus_votes ?? 0)}/4 路一致
                <span style="font-size:12px;color:var(--muted);">(≥2路 ${escapeHtml(gate.n_scopes_ge2_consensus ?? 0)}/5 个位置)</span>
              </div>
              ${renderMetricBar(consPos.hit_rate, consPos.baseline ?? 0.1, "indigo")}
              <div class="kpi-sub">
                定位 ≥2路一致实测：${fmtPct(consPos.hit_rate, 1)}（平时随机 10.0%）<br/>
                不定位 ≥2路一致实测：${fmtPct(consUn.hit_rate, 1)}（平时随机 34.4%）
              </div>
            </div>

            <div class="kpi-card">
              <div class="kpi-label">近 ${escapeHtml(bt ? bt.eval_draws : "—")} 期综合预测表现 vs 随机</div>
              <div class="kpi-val" style="font-size:18px;color:${lossColor(hedgeLL, uniformLL, 0.01)};">
                命中率 ${fmtPct(hedgeModel.pos_top1_rate, 1)}
                <span style="font-size:12px;color:var(--muted);">vs 随机 10.0%</span>
              </div>
              ${renderMetricBar(llVisualScore, 0.5, "")}
              <div class="kpi-sub">
                第 ${escapeHtml(data.as_of_issue || "—")} 期 [${escapeHtml((data.as_of_digits || []).join("-"))}] → 下期 ${escapeHtml(data.target_issue_hint || "下期")}<br/>
                综合打分偏差与纯随机持平，建议把交集号码当作观察范围而非必中信号
              </div>
            </div>
          </div>

          <div class="table-viewport" style="max-height:420px;">
            <table class="compact-table">
              <thead>
                <tr>
                  <th style="text-align:left;">位置</th>
                  <th>历史统计</th>
                  <th>近期规律</th>
                  <th>近期冷热</th>
                  <th>长期遗漏</th>
                  <th>综合加权</th>
                  <th>几路一致</th>
                  <th>历史∩规律交集</th>
                  <th>追 ${escapeHtml(data.horizon ?? 3)} 期至少中1概率</th>
                </tr>
              </thead>
              <tbody>
                ${matrix.map(row => {
                  const p = row.pillars || {};
                  const ml = p.ml_stat || {};
                  const rr = p.recent_rule || {};
                  const ew = p.ewma || {};
                  const om = p.omission || {};
                  const inter = row.intersection_ml_rule || {};
                  const votes = row.consensus_votes ?? 1;
                  const voteCls = votes >= 3 ? "good" : (votes === 2 ? "warn" : "neutral");
                  const isUnord = row.scope === "unordered_front4";
                  const hedgeShow = isUnord ? (row.hedge_top4 || row.hedge_top3 || []) : (row.hedge_top3 || []);
                  const hedgeHtml = `
                    <div style="display:grid;gap:3px;justify-items:center;">
                      <span class="mono" style="font-size:11px;color:#a5f3fc;">首选: <strong>${escapeHtml(row.hedge_top1)}</strong></span>
                      ${renderDigitChipsInline(hedgeShow)}
                    </div>
                  `;
                  const interDigitsHtml = `
                    <div style="display:grid;gap:3px;justify-items:center;">
                      ${renderDigitChipsInline(inter.digits, "无交集")}
                      <span class="muted-text" style="font-size:10px;">${escapeHtml(sourceLabelZh(inter.source))}</span>
                    </div>
                  `;
                  return `
                    <tr>
                      <td style="text-align:left;">
                        <div style="font-weight:600;color:#f8fafc;">${escapeHtml(row.scope_label_zh || row.scope)}</div>
                      </td>
                      <td class="mono"><strong>${escapeHtml(ml.top1 ?? "—")}</strong><div class="muted-text" style="font-size:10px;">[${escapeHtml((ml.top3 || []).join(","))}]</div></td>
                      <td class="mono">
                        <strong>${escapeHtml(rr.top1 ?? "—")}</strong>
                        <div class="muted-text" style="font-size:10px;">[${escapeHtml((rr.top3 || []).join(","))}]</div>
                      </td>
                      <td class="mono"><strong>${escapeHtml(ew.top1 ?? "—")}</strong><div class="muted-text" style="font-size:10px;">[${escapeHtml((ew.top3 || []).join(","))}]</div></td>
                      <td class="mono"><strong>${escapeHtml(om.top1 ?? "—")}</strong><div class="muted-text" style="font-size:10px;">[${escapeHtml((om.top3 || []).join(","))}]</div></td>
                      <td>${renderFusionProtectedBlock(hedgeHtml, gate, mode, "观望中 · 查看综合")}</td>
                      <td class="mono">
                        <span class="pill ${voteCls}">${escapeHtml(votes)}/4 路</span>
                        <div class="muted-text" style="font-size:10px;margin-top:2px;">一致码:${escapeHtml(row.consensus_digit ?? "—")}</div>
                      </td>
                      <td class="mono">
                        ${renderFusionProtectedBlock(interDigitsHtml, gate, mode, `共 ${escapeHtml(inter.count ?? 0)} 码 · 查看`)}
                        <div class="muted-text" style="font-size:10px;margin-top:2px;">共 ${escapeHtml(inter.count ?? 0)} 码 · 单期 ${fmtPct(inter.p0_exact, 1)}</div>
                      </td>
                      <td class="mono">
                        <strong>${fmtPct(inter.p_horizon_exact, 1)}</strong>
                        <div class="muted-text" style="font-size:10px;">按交集 ${escapeHtml(inter.count ?? 0)} 码算</div>
                      </td>
                    </tr>
                  `;
                }).join("")}
              </tbody>
            </table>
          </div>

          <details class="advanced-box">
            <summary>展开专业统计与历史回测数据（近 ${escapeHtml(bt ? bt.eval_draws : 0)} 期明细 + 7,807 期消融基准）</summary>
            <div class="advanced-body">
              <div class="info-box" style="margin:0;">
                <strong>专业指标摘要：</strong>定位 OOS LogLoss = ${fmtNum(hedgeLL, 6)}（均匀基准 ${fmtNum(uniformLL, 6)}，差值 ${isFiniteNum(llDiff) ? `${llDiff >= 0 ? "+" : ""}${llDiff.toFixed(6)}` : "—"}，p_better = ${fmtPval(hedgeModel.pos_logloss_p_better)}）；定位 ≥2/4 共振 p=${fmtPval(consPos.pval)}，不定位 ≥2/4 共振 p=${fmtPval(consUn.pval)}。
              </div>
              <div class="grid2">
                <div class="card" style="padding:12px;margin:0;background:rgba(15,23,42,0.55);">
                  <div class="row" style="margin-bottom:8px;">
                    <strong style="font-size:13px;">近 ${escapeHtml(bt ? bt.eval_draws : 0)} 期各路方法实测对照</strong>
                    <span class="pill neutral">${bt ? `${escapeHtml((bt.window_issues || [])[0] || "")} ~ ${escapeHtml((bt.window_issues || [])[1] || "")}` : "未开启回测"}</span>
                  </div>
                  ${bt ? `
                    <div class="table-viewport" style="max-height:260px;">
                      <table class="compact-table">
                        <thead>
                          <tr>
                            <th style="text-align:left;">方法</th>
                            <th>定位 LogLoss</th>
                            <th>定位 Top1 / Top3</th>
                            <th>不定位 BCE / Top1</th>
                            <th>H=${escapeHtml(bt.horizon ?? data.horizon)} 定位/不定位</th>
                          </tr>
                        </thead>
                        <tbody>
                          ${modelOrder.filter(k => models[k]).map(k => {
                            const m = models[k];
                            return `
                              <tr>
                                <td style="text-align:left;font-size:11px;">${escapeHtml(modelLabels[k] || k)}</td>
                                <td class="mono" style="color:${lossColor(m.pos_logloss, uniformLL, 0.01)};">${fmtNum(m.pos_logloss, 4)}</td>
                                <td class="mono">${fmtPct(m.pos_top1_rate, 2)} / ${fmtPct(m.pos_top3_rate, 1)}</td>
                                <td class="mono">${fmtNum(m.unord_bce, 4)} / ${fmtPct(m.unord_top1_rate, 1)}</td>
                                <td class="mono">${fmtPct(m.horizon_pos_top1_rate, 1)} / ${fmtPct(m.horizon_unord_top1_rate, 1)}</td>
                              </tr>
                            `;
                          }).join("")}
                        </tbody>
                      </table>
                    </div>
                  ` : `<div class="info-box">已关闭近端回测。</div>`}
                </div>

                <div class="card" style="padding:12px;margin:0;background:rgba(15,23,42,0.55);">
                  <div class="row" style="margin-bottom:8px;">
                    <strong style="font-size:13px;">7,807 期历史全量消融验证档案</strong>
                    <span class="pill neutral">${escapeHtml(ablation.issue_range || "04001 -> 26334")}</span>
                  </div>
                  <div class="table-viewport" style="max-height:260px;">
                    <table class="compact-table">
                      <thead>
                        <tr>
                          <th style="text-align:left;">范式 / 模型</th>
                          <th>期数</th>
                          <th>定位 LL</th>
                          <th>定位 Top1</th>
                          <th>不定位 BCE / Top1</th>
                          <th style="text-align:left;">验证结论</th>
                        </tr>
                      </thead>
                      <tbody>
                        ${ablRows.map(b => `
                          <tr>
                            <td style="text-align:left;font-size:11px;">
                              <strong>${escapeHtml(b.model)}</strong>
                              <div class="muted-text" style="font-size:10px;">${escapeHtml(b.category || "")}</div>
                            </td>
                            <td class="mono">${escapeHtml(b.eval_draws ?? "—")}</td>
                            <td class="mono" style="color:${lossColor(b.pos_logloss, 2.302585, 0.005)};">${fmtNum(b.pos_logloss, 6)}</td>
                            <td class="mono">${fmtPct(b.pos_top1, 2)}</td>
                            <td class="mono">${fmtNum(b.unord_bce, 4)} / ${fmtPct(b.unord_top1, 2)}</td>
                            <td style="text-align:left;font-size:10px;color:#cbd5e1;">${escapeHtml(b.verdict || "")}</td>
                          </tr>
                        `).join("")}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
          </details>

          ${data.honest_note ? `
            <div class="warn-box" style="margin:0;">
              <strong>说明：</strong>${escapeHtml(data.honest_note)}
            </div>
          ` : ""}
        </div>
      `;
    }

    async function runCombinedFusion() {
      const btn = document.getElementById("cf-btn");
      const box = document.getElementById("cf-result");
      const winEl = document.getElementById("cf-window");
      const horEl = document.getElementById("cf-horizon");
      const gamEl = document.getElementById("cf-gamma");
      if (!btn || !box || !winEl || !horEl || !gamEl) return;

      if (cfAbortController) {
        cfAbortController.abort();
      }
      const myController = new AbortController();
      cfAbortController = myController;
      let timedOut = false;
      const timeoutMs = 20000;
      const timerId = setTimeout(() => {
        timedOut = true;
        myController.abort();
      }, timeoutMs);

      btn.disabled = true;
      btn.textContent = "融合计算中...";
      setSystemState("computing", "RUNNING FUSION...");
      try {
        const res = await fetch("/api/combined_fusion", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            window: Number(winEl.value),
            horizon: Number(horEl.value),
            gamma: Number(gamEl.value),
            use_full_cache: true,
            include_oos_backtest: true,
            backtest_draws: 200,
          }),
          signal: myController.signal,
        });
        const data = await res.json();
        if (myController !== cfAbortController) return;
        if (!res.ok) {
          box.innerHTML = `<div class="warn-box">${escapeHtml(data.error || "全栈融合计算失败")}</div>`;
          setSystemState("error", res.status === 504 ? "FUSION TIMEOUT" : "FUSION ERROR");
          return;
        }
        latestFusionData = data;
        box.innerHTML = renderCombinedFusion(data);
        renderOverview();
        const hasFallback = Boolean((state && (state.fallback || state.warning)) || data.fallback || data.warning);
        setSystemState("online", hasFallback ? "CACHE FALLBACK" : "SYSTEM ONLINE");
      } catch (err) {
        if (myController !== cfAbortController) return;
        if (err && err.name === "AbortError") {
          if (timedOut) {
            box.innerHTML = `<div class="warn-box">全栈融合计算超时（超过 ${Math.round(timeoutMs / 1000)} 秒），请重试。</div>`;
            setSystemState("error", "FUSION TIMEOUT");
          }
        } else {
          const msg = err && err.message ? err.message : err;
          box.innerHTML = `<div class="warn-box">全栈融合请求失败：${escapeHtml(msg)}</div>`;
          setSystemState("error", "LINK ERROR");
        }
      } finally {
        clearTimeout(timerId);
        if (myController === cfAbortController) {
          btn.disabled = false;
          btn.textContent = "重新综合计算";
        }
      }
    }

    function switchMainTab(tabName) {
      document.querySelectorAll("[data-main-tab]").forEach(btn => {
        const active = btn.getAttribute("data-main-tab") === tabName;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll("[data-tab-pane]").forEach(pane => {
        const active = pane.getAttribute("data-tab-pane") === tabName;
        pane.classList.toggle("active", active);
      });
    }

    function renderOverview() {
      const box = document.getElementById("overview-result");
      if (!box) return;
      const pData = latestPatternData;
      const fData = latestFusionData;
      if (!pData && !fData) return;

      const modeEl = document.getElementById("global-mode");
      const mode = modeEl ? modeEl.value : "strict";
      const gate = (fData && fData.abstention_gate) || (pData && pData.abstention_gate) || {};
      const status = String(gate.status || "RED").toUpperCase();
      const canRec = Boolean(gate.can_recommend);

      let lightText = "红灯 · 暂无规律";
      let lightCls = "hot";
      let borderCol = "rgba(251, 113, 133, 0.5)";
      let bgCol = "rgba(251, 113, 133, 0.08)";
      if (status === "GREEN") {
        lightText = "绿灯 · 显著信号";
        lightCls = "good";
        borderCol = "rgba(52, 211, 153, 0.52)";
        bgCol = "rgba(16, 185, 129, 0.10)";
      } else if (status === "AMBER") {
        lightText = "黄灯 · 建议观望";
        lightCls = "warn";
        borderCol = "rgba(245, 158, 11, 0.5)";
        bgCol = "rgba(245, 158, 11, 0.09)";
      }

      const pGate = (pData && pData.abstention_gate) || {};
      const nRaw = pGate.n_raw_p_lt_005 ?? gate.n_raw_p_lt_005 ?? 0;
      const nTot = pGate.n_rules_total ?? 129;
      const win = (fData && fData.window) || (pData && pData.window) || Number((document.getElementById("global-window") || {}).value || 20);
      const hor = (fData && fData.horizon) || (pData && pData.horizon) || Number((document.getElementById("global-horizon") || {}).value || 3);
      const conclusionDesc = status === "GREEN"
        ? `扫了 ${nTot} 条规律且多路方法高度一致，已通过统计检验，可结合追 ${hor} 期节奏观察。`
        : (status === "AMBER"
          ? `扫了 ${nTot} 条规律，有 ${nRaw} 条近期偏热，但统计检验属于正常随机波动，不算稳定规律。`
          : `扫了 ${nTot} 条规律，近期没有明显偏热的规律，建议保持观望。`);

      const matrix = (fData && Array.isArray(fData.pillar_matrix)) ? fData.pillar_matrix : [];
      const unordRow = matrix.find(r => r.scope === "unordered_front4") || null;
      const posRows = matrix.filter(r => String(r.scope || "").startsWith("pos_"));
      const rules = (pData && Array.isArray(pData.active_rules)) ? pData.active_rules : [];
      const top3Rules = rules.slice(0, 3);
      const byScopeTopRule = {};
      rules.forEach(r => {
        if (r && r.scope && !byScopeTopRule[r.scope]) byScopeTopRule[r.scope] = r;
      });

      const unordInter = (unordRow && unordRow.intersection_ml_rule) || {};
      const unordPicks = unordRow ? (unordRow.hedge_top4 || unordRow.hedge_top3 || []) : [];
      const unordSummaryHtml = unordRow ? `
        <div style="display:grid;gap:6px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span class="muted-text">不定位重点 4 码：</span>
            ${renderDigitChipsInline(unordPicks)}
          </div>
          <div class="muted-text">
            各位置首选：${posRows.map(r => `${escapeHtml(String(r.scope_label_zh || "").slice(0, 2))} <strong>${escapeHtml(r.hedge_top1)}</strong>(${escapeHtml(r.consensus_votes)}/4)`).join(" · ")}
          </div>
        </div>
      ` : `<div class="muted-text">等待多方法综合结果...</div>`;

      const card2Content = (mode === "strict" && !canRec && unordRow)
        ? `
          <div class="muted-text" style="margin-bottom:6px;">当前处于「稳健观望」模式，已默认折叠弱信号号码。</div>
          <details>
            <summary class="muted-text" style="cursor:pointer;color:#a5f3fc;">点击展开参考号码（仅作观察）</summary>
            <div style="margin-top:8px;">${unordSummaryHtml}</div>
          </details>
        `
        : unordSummaryHtml;

      const avgHorBase = unordInter.p_horizon_exact || (1 - Math.pow(1 - 0.3439, hor));
      const toggleLabel = mode === "strict" ? "展开参考号码" : "切回观望模式";

      box.innerHTML = `
        <div style="display:grid;gap:14px;">
          <div class="grid3">
            <div class="kpi-card" style="border-color:${borderCol};background:${bgCol};">
              <div class="row" style="gap:6px;">
                <span class="kpi-label" style="color:#f8fafc;font-weight:700;">本期结论 · 红/黄/绿灯</span>
                <span class="pill ${lightCls}">${lightText}</span>
              </div>
              <div style="font-size:14px;font-weight:700;color:#f8fafc;">${escapeHtml(gate.headline || lightText)}</div>
              <div class="muted-text" style="color:#e2e8f0;line-height:1.55;">${escapeHtml(conclusionDesc)}</div>
              <div style="margin-top:auto;padding-top:6px;">
                <button type="button" class="jump-btn" data-action="toggle-mode">${toggleLabel}</button>
              </div>
            </div>

            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label" style="color:#f8fafc;font-weight:700;">各位置综合参考速览</span>
                <span class="pill neutral">近 ${escapeHtml(win)} 期 · 追 ${escapeHtml(hor)} 期</span>
              </div>
              ${card2Content}
              <div class="muted-text" style="margin-top:auto;padding-top:6px;">
                按追 ${escapeHtml(hor)} 期算，不定位单组参考理论至少中 1 次概率约 <strong>${fmtPct(avgHorBase, 1)}</strong>
              </div>
            </div>

            <div class="kpi-card">
              <div class="row" style="gap:6px;">
                <span class="kpi-label" style="color:#f8fafc;font-weight:700;">近期最显眼的 3 条规律（白话直译）</span>
                <button type="button" class="jump-btn" data-jump-tab="patterns">查看全部近期规律 →</button>
              </div>
              ${top3Rules.length ? `
                <div style="display:grid;gap:6px;font-size:12px;line-height:1.5;">
                  ${top3Rules.map((r, idx) => {
                    const g = r.honest_guardrail || {};
                    const numBadge = ["①", "②", "③"][idx] || `${idx + 1}.`;
                    return `
                      <div style="color:#e2e8f0;">
                        <strong>${numBadge} ${escapeHtml(r.desc_zh)}</strong>：近 ${escapeHtml(r.window)} 期中 ${escapeHtml(r.recent_hits)} 期 (${fmtPct(r.recent_hit_ratio, 0)})，平时正常 ${fmtPct(r.exact_p0, 0)}｜历史排第一后下期实测 ${fmtPct(g.family_oos_when_top1_rate, 0)}
                      </div>
                    `;
                  }).join("")}
                </div>
              ` : `<div class="muted-text">等待近期规律扫描结果...</div>`}
            </div>
          </div>

          ${matrix.length ? `
            <div class="table-viewport" style="max-height:none;">
              <table class="compact-table">
                <thead>
                  <tr>
                    <th style="text-align:left;">位置</th>
                    <th>最一致号码（几路看好）</th>
                    <th>综合参考（3码）</th>
                    <th style="text-align:left;">近期最热规律</th>
                    <th>追 ${escapeHtml(hor)} 期理论至少中1</th>
                    <th>快捷查看</th>
                  </tr>
                </thead>
                <tbody>
                  ${matrix.map(row => {
                    const isUnord = row.scope === "unordered_front4";
                    const picks3 = isUnord ? (row.hedge_top4 || row.hedge_top3 || []).slice(0, 4) : (row.hedge_top3 || []);
                    const inter = row.intersection_ml_rule || {};
                    const votes = row.consensus_votes ?? 1;
                    const voteCls = votes >= 3 ? "good" : (votes === 2 ? "warn" : "neutral");
                    const topRule = byScopeTopRule[row.scope] || null;
                    const consensusHtml = `<strong>${escapeHtml(row.consensus_digit ?? "—")}</strong> <span class="pill ${voteCls}">${escapeHtml(votes)}/4 路</span>`;
                    const refHtml = renderDigitChipsInline(picks3);
                    const pHor = (topRule && topRule.multi_horizon && isFiniteNum(topRule.multi_horizon.p_hit_at_least_1_base))
                      ? topRule.multi_horizon.p_hit_at_least_1_base
                      : inter.p_horizon_exact;
                    return `
                      <tr>
                        <td style="text-align:left;font-weight:700;color:#f8fafc;">${escapeHtml(row.scope_label_zh || row.scope)}</td>
                        <td>${renderFusionProtectedBlock(consensusHtml, gate, mode, `${escapeHtml(votes)}/4 路一致 · 展开`)}</td>
                        <td>${renderFusionProtectedBlock(refHtml, gate, mode, "观望中 · 展开参考")}</td>
                        <td style="text-align:left;">
                          ${topRule
                            ? `<span>${escapeHtml(topRule.desc_zh)}</span> <span class="muted-text">(${escapeHtml(topRule.recent_hits)}/${escapeHtml(topRule.window)}期)</span>`
                            : `<span class="muted-text">${escapeHtml(((row.pillars || {}).recent_rule || {}).top1_rule_id || "—")}</span>`}
                        </td>
                        <td class="mono"><strong>${fmtPct(pHor, 1)}</strong></td>
                        <td>
                          <button type="button" class="jump-btn" data-jump-tab="${isUnord ? "fusion" : "patterns"}">详情 →</button>
                        </td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          ` : ""}
        </div>
      `;
    }

    function syncControlsFromGlobal(triggerFetch) {
      const gw = document.getElementById("global-window");
      const gh = document.getElementById("global-horizon");
      const gm = document.getElementById("global-mode");
      const rw = document.getElementById("rp-window");
      const rh = document.getElementById("rp-horizon");
      const rm = document.getElementById("rp-guardrail-mode");
      const cw = document.getElementById("cf-window");
      const ch = document.getElementById("cf-horizon");
      const cm = document.getElementById("cf-guardrail-mode");
      if (gw && rw && cw) { rw.value = gw.value; cw.value = gw.value; }
      if (gh && rh && ch) { rh.value = gh.value; ch.value = gh.value; }
      if (gm && rm && cm) { rm.value = gm.value; cm.value = gm.value; }
      if (triggerFetch) {
        void scanRecentPatterns();
        void runCombinedFusion();
      } else {
        if (latestPatternData) document.getElementById("rp-result").innerHTML = renderRecentPatterns(latestPatternData);
        if (latestFusionData) document.getElementById("cf-result").innerHTML = renderCombinedFusion(latestFusionData);
        renderOverview();
      }
    }

    document.getElementById("cockpit-nav").addEventListener("click", (e) => {
      const btn = e.target && e.target.closest ? e.target.closest("[data-main-tab]") : null;
      if (!btn) return;
      switchMainTab(btn.getAttribute("data-main-tab"));
    });

    document.getElementById("overview-result").addEventListener("click", (e) => {
      const jump = e.target && e.target.closest ? e.target.closest("[data-jump-tab]") : null;
      if (jump) {
        switchMainTab(jump.getAttribute("data-jump-tab"));
        return;
      }
      const act = e.target && e.target.closest ? e.target.closest("[data-action='toggle-mode']") : null;
      if (act) {
        const gm = document.getElementById("global-mode");
        if (gm) {
          gm.value = gm.value === "strict" ? "descriptive" : "strict";
          syncControlsFromGlobal(false);
        }
      }
    });

    document.getElementById("global-window").addEventListener("change", () => syncControlsFromGlobal(true));
    document.getElementById("global-horizon").addEventListener("change", () => syncControlsFromGlobal(true));
    document.getElementById("global-mode").addEventListener("change", () => syncControlsFromGlobal(false));

    document.getElementById("cf-btn").addEventListener("click", () => {
      void runCombinedFusion();
    });
    document.getElementById("cf-window").addEventListener("change", () => {
      const gw = document.getElementById("global-window");
      const rw = document.getElementById("rp-window");
      const cw = document.getElementById("cf-window");
      if (gw && rw && cw) { gw.value = cw.value; rw.value = cw.value; }
      void scanRecentPatterns();
      void runCombinedFusion();
    });
    document.getElementById("cf-horizon").addEventListener("change", () => {
      const gh = document.getElementById("global-horizon");
      const rh = document.getElementById("rp-horizon");
      const ch = document.getElementById("cf-horizon");
      if (gh && rh && ch) { gh.value = ch.value; rh.value = ch.value; }
      void scanRecentPatterns();
      void runCombinedFusion();
    });
    document.getElementById("cf-gamma").addEventListener("change", () => {
      void runCombinedFusion();
    });
    document.getElementById("cf-guardrail-mode").addEventListener("change", () => {
      const gm = document.getElementById("global-mode");
      const rm = document.getElementById("rp-guardrail-mode");
      const cm = document.getElementById("cf-guardrail-mode");
      if (gm && rm && cm) { gm.value = cm.value; rm.value = cm.value; }
      syncControlsFromGlobal(false);
    });

    loadData(false);
  </script>
</body>
</html>
"""


def _ml_predictor_supports_flag(flag: str) -> bool:
    """检查 pl5_ml_predictor.py 是否支持指定 CLI 参数。"""
    predictor_path = BASE_DIR / "pl5_ml_predictor.py"
    try:
        return flag in predictor_path.read_text(encoding="utf-8")
    except OSError:
        return False


def _invoke_ml_subprocess(
    train_window: int | None,
    full_history: bool,
    include_backtest: bool,
    backtest_draws: int | None,
    timeout_seconds: int,
    use_full_cache: bool = False,
) -> dict[str, Any]:
    """在独立子进程中执行 ML 预测/回测并施加严格超时保护，防止慢计算阻塞或拖垮主服务。"""
    python_bin = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    cmd = [python_bin, str(BASE_DIR / "pl5_ml_predictor.py"), "--json"]
    if use_full_cache and _ml_predictor_supports_flag("--use-full-cache"):
        cmd.append("--use-full-cache")
    elif full_history:
        cmd.append("--full-history")
    else:
        win = 90 if train_window is None else train_window
        cmd.extend(["--train-window", str(win)])

    if not include_backtest:
        cmd.append("--no-backtest")
    elif backtest_draws is not None:
        cmd.extend(["--backtest-draws", str(backtest_draws)])

    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"模型预测/回测计算超时（超过 {timeout_seconds} 秒），已安全中止以保护看板稳定性。建议缩小训练窗口、指定较短回测期数或选择「仅预测」。"
        ) from exc
    except subprocess.CalledProcessError as sub_exc:
        detail = (sub_exc.stderr or sub_exc.stdout or str(sub_exc)).strip()
        raise RuntimeError(detail or "模型子进程执行失败") from sub_exc

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"模型输出 JSON 解析失败：{exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("模型输出格式异常：预期 JSON 对象。")
    return payload


def _invoke_ml_inprocess(
    train_window: int | None,
    full_history: bool,
    include_backtest: bool,
    backtest_draws: int | None,
    timeout_seconds: int,
    use_full_cache: bool = False,
) -> dict[str, Any]:
    """在当前进程线程池中执行 ML 预测/回测（供 Android Chaquopy 无子进程环境使用）。"""
    import pl5_ml_predictor  # noqa: PLC0415

    eff_window = None if (full_history or use_full_cache) else (90 if train_window is None else train_window)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        pl5_ml_predictor.optimize_and_predict,
        json_path=JSON_PATH,
        train_window=eff_window,
        full_history=full_history,
        include_backtest=include_backtest,
        backtest_draws=backtest_draws,
        use_full_cache=use_full_cache,
    )
    try:
        result = future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(
            f"模型预测/回测计算超时（超过 {timeout_seconds} 秒），已安全中止以保护看板稳定性。建议缩小训练窗口、指定较短回测期数或选择「仅预测」。"
        ) from exc
    finally:
        executor.shutdown(wait=False)

    if not isinstance(result, dict):
        raise RuntimeError("模型输出格式异常：预期 JSON 对象。")
    return result


def _run_ml_prediction(
    train_window: int | None,
    full_history: bool,
    include_backtest: bool,
    backtest_draws: int | None,
    timeout_seconds: int,
) -> dict[str, Any]:
    """执行 ML 预测/回测；当全量在线拉取失败时自动优雅回退到本地全量或 90 期缓存。"""
    is_android = os.environ.get("PL5_ANDROID") == "1"
    invoke_fn = _invoke_ml_inprocess if is_android else _invoke_ml_subprocess

    if full_history and FULL_JSON_PATH.exists() and (is_android or _ml_predictor_supports_flag("--use-full-cache")):
        try:
            result = invoke_fn(
                train_window=None,
                full_history=True,
                include_backtest=include_backtest,
                backtest_draws=backtest_draws,
                timeout_seconds=timeout_seconds,
                use_full_cache=True,
            )
            result.setdefault("data_source", "local_full_cache")
            if result.get("data_source") == "cache_fallback":
                result["fallback"] = True
                result.setdefault("warning", "在线全量数据拉取受限，已自动回退使用本地全量历史缓存完成计算。")
            else:
                result.setdefault("fallback", False)
            return result
        except TimeoutError:
            raise
        except Exception:
            pass

    try:
        result = invoke_fn(
            train_window=train_window,
            full_history=full_history,
            include_backtest=include_backtest,
            backtest_draws=backtest_draws,
            timeout_seconds=timeout_seconds,
            use_full_cache=False,
        )
        result.setdefault("data_source", "full_history" if full_history else "local_90_cache")
        result.setdefault("fallback", False)
        return result
    except TimeoutError:
        raise
    except Exception as exc:
        if not full_history:
            raise
        # 全量在线抓取失败时，回退到本地 90 期缓存保证可用性
        cached_records, source_desc = load_cached_records(limit=90)
        if not JSON_PATH.exists() and cached_records:
            save_records(cached_records, DATA_DIR)
        fallback_win = min(90, len(cached_records))
        result = invoke_fn(
            train_window=fallback_win,
            full_history=False,
            include_backtest=include_backtest,
            backtest_draws=backtest_draws,
            timeout_seconds=min(timeout_seconds, ML_TIMEOUT_LOCAL),
            use_full_cache=False,
        )
        result["fallback"] = True
        result["data_source"] = source_desc
        result["warning"] = (
            f"全量在线数据拉取失败（{exc}），已自动回退使用{source_desc}（{fallback_win} 期）完成计算。"
        )
        return result


def _parse_strict_int_param(
    params: dict[str, Any],
    key: str,
    default: int,
    allowed: set[int] | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    """严格解析整型请求参数，拒绝布尔值、浮点数与越界输入。"""
    if key not in params or params[key] is None or params[key] == "":
        return default
    raw = params[key]
    if isinstance(raw, (bool, float)):
        raise ValueError(f"{key} 必须为整数。")
    try:
        val = int(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{key} 必须为整数。") from exc
    if isinstance(raw, str) and str(val) != raw.strip():
        raise ValueError(f"{key} 必须为整数。")
    if allowed is not None and val not in allowed:
        opts = ", ".join(str(x) for x in sorted(allowed))
        raise ValueError(f"{key} 仅支持以下取值：{opts}。")
    if min_val is not None and val < min_val:
        raise ValueError(f"{key} 不能小于 {min_val}。")
    if max_val is not None and val > max_val:
        raise ValueError(f"{key} 不能大于 {max_val}。")
    return val


def _parse_strict_bool_param(params: dict[str, Any], key: str, default: bool) -> bool:
    """严格解析布尔请求参数，非 bool 类型返回校验错误。"""
    if key not in params or params[key] is None:
        return default
    raw = params[key]
    if not isinstance(raw, bool):
        raise ValueError(f"{key} 必须为布尔值（true/false）。")
    return raw


def _parse_strict_float_param(
    params: dict[str, Any],
    key: str,
    default: float,
    allowed: set[float],
) -> float:
    """严格解析浮点请求参数，拒绝布尔值与越界取值。"""
    if key not in params or params[key] is None or params[key] == "":
        return default
    raw = params[key]
    if isinstance(raw, bool):
        raise ValueError(f"{key} 必须为数值。")
    try:
        val = float(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{key} 必须为数值。") from exc
    if not (val == val) or val in (float("inf"), float("-inf")):
        raise ValueError(f"{key} 必须为有限数值。")
    for cand in sorted(allowed):
        if abs(val - cand) <= 1e-9:
            return cand
    opts = ", ".join(str(x) for x in sorted(allowed))
    raise ValueError(f"{key} 仅支持以下取值：{opts}。")


def _parse_recent_patterns_params(params: dict[str, Any]) -> dict[str, Any]:
    """校验并规范化 /api/recent_patterns 的请求参数。"""
    return {
        "window": _parse_strict_int_param(params, "window", 20, allowed={10, 15, 20, 30}),
        "horizon": _parse_strict_int_param(params, "horizon", 3, allowed={1, 2, 3, 5}),
        "top_k": _parse_strict_int_param(params, "top_k", 10, min_val=1, max_val=30),
        "backtest_draws": _parse_strict_int_param(params, "backtest_draws", 200, min_val=50, max_val=500),
        "use_full_cache": _parse_strict_bool_param(params, "use_full_cache", True),
        "include_oos_backtest": _parse_strict_bool_param(params, "include_oos_backtest", True),
    }


def _parse_combined_fusion_params(params: dict[str, Any]) -> dict[str, Any]:
    """校验并规范化 /api/combined_fusion 的请求参数。"""
    return {
        "window": _parse_strict_int_param(params, "window", 20, allowed={10, 15, 20, 30}),
        "horizon": _parse_strict_int_param(params, "horizon", 3, allowed={1, 2, 3, 5}),
        "gamma": _parse_strict_float_param(params, "gamma", 1.0, allowed={0.95, 0.99, 1.0}),
        "backtest_draws": _parse_strict_int_param(params, "backtest_draws", 200, min_val=50, max_val=500),
        "use_full_cache": _parse_strict_bool_param(params, "use_full_cache", True),
        "include_oos_backtest": _parse_strict_bool_param(params, "include_oos_backtest", True),
    }


def _invoke_fusion_subprocess(
    *,
    window: int,
    horizon: int,
    gamma: float,
    use_full_cache: bool,
    include_oos_backtest: bool,
    backtest_draws: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    """在独立 .venv 子进程中执行全栈融合并施加超时保护。"""
    script_path = BASE_DIR / "pl5_combined_fusion.py"
    if not script_path.exists():
        raise FileNotFoundError("全栈融合引擎 pl5_combined_fusion.py 尚未就绪。")
    python_bin = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    cmd = [
        python_bin,
        str(script_path),
        "--json",
        "--window",
        str(window),
        "--horizon",
        str(horizon),
        "--gamma",
        str(gamma),
        "--backtest-draws",
        str(backtest_draws),
    ]
    if not use_full_cache:
        cmd.append("--no-full-cache")
    if not include_oos_backtest:
        cmd.append("--no-backtest")

    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"全栈融合计算超时（超过 {timeout_seconds} 秒）。") from exc
    except subprocess.CalledProcessError as sub_exc:
        detail = (sub_exc.stderr or sub_exc.stdout or str(sub_exc)).strip()
        raise RuntimeError(detail or "全栈融合引擎子进程执行失败。") from sub_exc

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"全栈融合引擎输出 JSON 解析失败：{exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("全栈融合引擎输出格式异常：预期 JSON 对象。")
    return payload


def _run_combined_fusion(
    *,
    window: int = 20,
    horizon: int = 3,
    gamma: float = 1.0,
    use_full_cache: bool = True,
    include_oos_backtest: bool = True,
    backtest_draws: int = 200,
    timeout_seconds: int = FUSION_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """执行全栈融合评估；优先同进程受限超时调用，缺依赖时自动回退 .venv 子进程（Android 下仅同进程）。"""
    try:
        import pl5_combined_fusion  # noqa: PLC0415
    except ImportError:
        if os.environ.get("PL5_ANDROID") == "1":
            raise
        return _invoke_fusion_subprocess(
            window=window,
            horizon=horizon,
            gamma=gamma,
            use_full_cache=use_full_cache,
            include_oos_backtest=include_oos_backtest,
            backtest_draws=backtest_draws,
            timeout_seconds=timeout_seconds,
        )

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        pl5_combined_fusion.evaluate_combined_fusion,
        window=window,
        horizon=horizon,
        gamma=gamma,
        use_full_cache=use_full_cache,
        include_oos_backtest=include_oos_backtest,
        backtest_draws=backtest_draws,
        out_dir=DATA_DIR,
    )
    try:
        result = future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"全栈融合计算超时（超过 {timeout_seconds} 秒）。") from exc
    finally:
        executor.shutdown(wait=False)

    if not isinstance(result, dict):
        raise RuntimeError("全栈融合引擎返回格式异常：预期 dict。")
    return result


def _invoke_pattern_subprocess(
    *,
    window: int,
    horizon: int,
    use_full_cache: bool,
    include_oos_backtest: bool,
    backtest_draws: int,
    top_k: int,
    timeout_seconds: int,
) -> dict[str, Any]:
    """在独立 .venv 子进程中执行近期规律扫描并施加超时保护。"""
    script_path = BASE_DIR / "pl5_recent_patterns.py"
    if not script_path.exists():
        raise FileNotFoundError("近期规律引擎 pl5_recent_patterns.py 尚未就绪。")
    python_bin = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable))
    cmd = [
        python_bin,
        str(script_path),
        "--json",
        "--window",
        str(window),
        "--horizon",
        str(horizon),
        "--top-k",
        str(top_k),
        "--backtest-draws",
        str(backtest_draws),
    ]
    if not use_full_cache:
        cmd.append("--no-full-cache")
    if not include_oos_backtest:
        cmd.append("--no-backtest")

    try:
        proc = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"近期规律扫描超时（超过 {timeout_seconds} 秒）。") from exc
    except subprocess.CalledProcessError as sub_exc:
        detail = (sub_exc.stderr or sub_exc.stdout or str(sub_exc)).strip()
        raise RuntimeError(detail or "近期规律引擎子进程执行失败。") from sub_exc

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"近期规律引擎输出 JSON 解析失败：{exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("近期规律引擎输出格式异常：预期 JSON 对象。")
    return payload


def _run_recent_patterns(
    *,
    window: int = 20,
    horizon: int = 3,
    use_full_cache: bool = True,
    include_oos_backtest: bool = True,
    backtest_draws: int = 200,
    top_k: int = 10,
    timeout_seconds: int = PATTERN_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """执行近期规律雷达评估；优先同进程受限超时调用，缺依赖时自动回退 .venv 子进程（Android 下仅同进程）。"""
    try:
        import pl5_recent_patterns  # noqa: PLC0415
    except ImportError:
        if os.environ.get("PL5_ANDROID") == "1":
            raise
        return _invoke_pattern_subprocess(
            window=window,
            horizon=horizon,
            use_full_cache=use_full_cache,
            include_oos_backtest=include_oos_backtest,
            backtest_draws=backtest_draws,
            top_k=top_k,
            timeout_seconds=timeout_seconds,
        )

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        pl5_recent_patterns.evaluate_recent_patterns,
        window=window,
        horizon=horizon,
        use_full_cache=use_full_cache,
        include_oos_backtest=include_oos_backtest,
        backtest_draws=backtest_draws,
        top_k=top_k,
        out_dir=DATA_DIR,
    )
    try:
        result = future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"近期规律扫描超时（超过 {timeout_seconds} 秒）。") from exc
    finally:
        executor.shutdown(wait=False)

    if not isinstance(result, dict):
        raise RuntimeError("近期规律引擎返回格式异常：预期 dict。")
    return result


class DashboardHandler(BaseHTTPRequestHandler):
    """处理静态看板页面与历史数据 API 请求。"""

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:  # noqa: N802
        req_path = urllib.parse.urlsplit(self.path).path
        if req_path == "/":
            self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if req_path == "/api/health":
            port = self.server.server_address[1]
            self._send_json(
                {
                    "status": "ok",
                    "port": port,
                    "isolated": port != DEFAULT_PORT,
                }
            )
            return
        if req_path == "/api/data":
            try:
                records, meta = load_local_records_with_meta()
                payload = build_summary(records)
                payload.update(meta)
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if req_path == "/api/recent_patterns":
            if not _PATTERN_SEMAPHORE.acquire(blocking=False):
                self._send_json(
                    {"error": "当前已有近期规律扫描任务在执行，请稍后再试。"},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return
            try:
                result = _run_recent_patterns()
                self._send_json(result)
            except TimeoutError as exc:
                self._send_json({"error": str(exc), "timeout": True}, status=HTTPStatus.GATEWAY_TIMEOUT)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                _PATTERN_SEMAPHORE.release()
            return
        if req_path == "/api/combined_fusion":
            if not _FUSION_SEMAPHORE.acquire(blocking=False):
                self._send_json(
                    {"error": "当前已有全栈融合计算任务在执行，请稍后再试。"},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return
            try:
                result = _run_combined_fusion()
                self._send_json(result)
            except TimeoutError as exc:
                self._send_json({"error": str(exc), "timeout": True}, status=HTTPStatus.GATEWAY_TIMEOUT)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                _FUSION_SEMAPHORE.release()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        req_path = urllib.parse.urlsplit(self.path).path
        if req_path == "/api/refresh":
            try:
                records = fetch_history()
                if not records:
                    raise ValueError("在线接口返回空开奖记录。")
                save_records(records, DATA_DIR)
                payload = build_summary(records)
                payload.update(
                    {
                        "data_source": "online",
                        "fallback": False,
                        "warning": None,
                    }
                )
                self._send_json(payload)
            except Exception as exc:
                try:
                    cached, source_desc = load_cached_records(limit=90)
                    payload = build_summary(cached)
                    payload.update(
                        {
                            "data_source": source_desc,
                            "fallback": True,
                            "warning": f"在线抓取最新开奖数据失败（{exc}），已优雅回退使用{source_desc}（共 {len(cached)} 期）。",
                        }
                    )
                    self._send_json(payload)
                except Exception as cache_exc:
                    self._send_json(
                        {"error": f"在线抓取失败（{exc}），且本地缓存不可用（{cache_exc}）。"},
                        status=HTTPStatus.SERVICE_UNAVAILABLE,
                    )
            return
        if req_path == "/api/ml_predict":
            try:
                raw_len = self.headers.get("Content-Length") or "0"
                length = int(raw_len)
                if length < 0 or length > MAX_REQUEST_BYTES:
                    raise ValueError("请求体大小超出允许范围。")
                body = self.rfile.read(length) if length > 0 else b"{}"
                raw_text = body.decode("utf-8").strip() or "{}"
                params = json.loads(raw_text)
                if not isinstance(params, dict):
                    raise ValueError("请求体必须为 JSON 对象。")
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
                default_timeout = ML_TIMEOUT_FULL if full_history else ML_TIMEOUT_LOCAL
                raw_timeout = params.get("timeout_seconds")
                if raw_timeout is not None and raw_timeout != "":
                    if isinstance(raw_timeout, bool):
                        raise ValueError("timeout_seconds 必须为正整数。")
                    timeout_seconds = max(5, min(300, int(raw_timeout)))
                else:
                    timeout_seconds = default_timeout
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if not _ML_SEMAPHORE.acquire(blocking=False):
                self._send_json(
                    {"error": "当前已有预测/回测任务在执行，请等待当前任务完成后再试。"},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return

            try:
                if not full_history and not JSON_PATH.exists():
                    load_local_records_with_meta()
                result = _run_ml_prediction(
                    train_window=train_window,
                    full_history=full_history,
                    include_backtest=include_backtest,
                    backtest_draws=backtest_draws,
                    timeout_seconds=timeout_seconds,
                )
                self._send_json(result)
            except TimeoutError as exc:
                self._send_json({"error": str(exc), "timeout": True}, status=HTTPStatus.GATEWAY_TIMEOUT)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                _ML_SEMAPHORE.release()
            return
        if req_path == "/api/recent_patterns":
            try:
                raw_len = self.headers.get("Content-Length") or "0"
                length = int(raw_len)
                if length < 0 or length > MAX_REQUEST_BYTES:
                    raise ValueError("请求体大小超出允许范围。")
                body = self.rfile.read(length) if length > 0 else b"{}"
                raw_text = body.decode("utf-8").strip() or "{}"
                params = json.loads(raw_text)
                if not isinstance(params, dict):
                    raise ValueError("请求体必须为 JSON 对象。")
                validated = _parse_recent_patterns_params(params)
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if not _PATTERN_SEMAPHORE.acquire(blocking=False):
                self._send_json(
                    {"error": "当前已有近期规律扫描任务在执行，请稍后再试。"},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return

            try:
                result = _run_recent_patterns(**validated)
                self._send_json(result)
            except TimeoutError as exc:
                self._send_json({"error": str(exc), "timeout": True}, status=HTTPStatus.GATEWAY_TIMEOUT)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                _PATTERN_SEMAPHORE.release()
            return
        if req_path == "/api/combined_fusion":
            try:
                raw_len = self.headers.get("Content-Length") or "0"
                length = int(raw_len)
                if length < 0 or length > MAX_REQUEST_BYTES:
                    raise ValueError("请求体大小超出允许范围。")
                body = self.rfile.read(length) if length > 0 else b"{}"
                raw_text = body.decode("utf-8").strip() or "{}"
                params = json.loads(raw_text)
                if not isinstance(params, dict):
                    raise ValueError("请求体必须为 JSON 对象。")
                validated = _parse_combined_fusion_params(params)
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if not _FUSION_SEMAPHORE.acquire(blocking=False):
                self._send_json(
                    {"error": "当前已有全栈融合计算任务在执行，请稍后再试。"},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                )
                return

            try:
                result = _run_combined_fusion(**validated)
                self._send_json(result)
            except TimeoutError as exc:
                self._send_json({"error": str(exc), "timeout": True}, status=HTTPStatus.GATEWAY_TIMEOUT)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            finally:
                _FUSION_SEMAPHORE.release()
            return
        if req_path == "/api/shutdown":
            self._send_json({"status": "shutting_down"})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def _is_pl5_process(pid: int) -> bool:
    """确认 PID 对应的进程确实是 pl5_web_app.py，避免误杀系统复用的无关进程。"""
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
        return "pl5_web_app.py" in (proc.stdout or "")
    except OSError:
        return False


def _stop_existing_instance() -> None:
    """若已有旧的看板进程记录在 PID 文件中，先优雅关闭以释放端口。"""
    if not PID_PATH.exists():
        return
    try:
        old_pid = int(PID_PATH.read_text(encoding="utf-8").strip())
    except ValueError:
        PID_PATH.unlink(missing_ok=True)
        return
    if old_pid == os.getpid():
        return
    try:
        os.kill(old_pid, 0)
    except OSError:
        PID_PATH.unlink(missing_ok=True)
        return
    if not _is_pl5_process(old_pid):
        PID_PATH.unlink(missing_ok=True)
        return

    print(f"检测到旧服务进程 (PID: {old_pid})，正在自动关闭并重启...")
    try:
        os.kill(old_pid, signal.SIGTERM)
    except OSError:
        return
    for _ in range(25):
        try:
            os.kill(old_pid, 0)
        except OSError:
            return
        time.sleep(0.1)


def main() -> None:
    ensure_venv()
    parser = argparse.ArgumentParser(description="排列五前四位本地分析看板")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"服务监听端口（默认 {DEFAULT_PORT}；非默认端口以隔离模式运行，不读写或清理 .pl5_web_app.pid）",
    )
    args = parser.parse_args()
    if args.port < 1 or args.port > 65535:
        print(f"无效端口号：{args.port}（有效范围 1-65535）")
        sys.exit(2)

    port = args.port
    is_default_port = port == DEFAULT_PORT

    if is_default_port:
        _stop_existing_instance()

    try:
        server = ReusableHTTPServer((HOST, port), DashboardHandler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            if is_default_port:
                print(
                    f"端口 {port} 已被其他进程占用，请先关闭占用程序或运行：{BASE_DIR / '一键启动与关闭.command'} stop"
                )
            else:
                print(f"端口 {port} 已被其他进程占用，请改用其他端口或关闭占用进程。")
            sys.exit(1)
        raise

    if is_default_port:
        PID_PATH.write_text(str(os.getpid()), encoding="utf-8")

    def handle_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    url = f"http://{HOST}:{port}"
    mode_tag = " [隔离测试模式]" if not is_default_port else ""
    print(f"排列五分析看板已启动{mode_tag}: {url} (PID: {os.getpid()})")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if is_default_port and PID_PATH.exists() and PID_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
            PID_PATH.unlink(missing_ok=True)
        print("服务已停止。")


if __name__ == "__main__":
    main()
