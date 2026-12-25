#!/usr/bin/env python3
"""自动获取排列五前四位（万位、千位、百位、十位，不含个位）开奖数据、校验与缓存分析。"""

from __future__ import annotations

import argparse
import csv
import gzip
import http.client
import json
import logging
import os
import re
import ssl
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_URL = "https://kaijiang.500.com/static/info/kaijiang/xml/plw/list.xml"
POSITION_NAMES = ("万位", "千位", "百位", "十位")
MAX_RECORDS = 90
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["PL5_DATA_DIR"]).resolve() if os.environ.get("PL5_DATA_DIR") else BASE_DIR
FULL_CSV_FILENAME = "pl5_history_full.csv"
FULL_JSON_FILENAME = "pl5_history_full.json"

_ISSUE_PATTERN = re.compile(r"^\d{5}$")
_ROW_TAG_PATTERN = re.compile(r"<row\b[^>]*/>")
_CONTENT_RANGE_PATTERN = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")
_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Connection": "close",
}
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DrawRecord:
    """单期排列五前四位开奖记录（万、千、百、十）。"""

    issue: str
    opentime: str
    digits: tuple[int, int, int, int]


def _is_valid_digit(value: Any) -> bool:
    """校验单个数字是否为 0-9 的整数（排除布尔值）。"""
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 9


def _issue_sort_key(issue: str) -> tuple[int, int, str]:
    """生成用于期号连续性与顺序校验的排序键（兼容 5 位 YYNNN 格式）。"""
    if _ISSUE_PATTERN.match(issue):
        yy = int(issue[:2])
        year = 2000 + yy if yy < 90 else 1900 + yy
        return (year, int(issue[2:]), issue)
    return (0, 0, issue)


def _decompress_bytes(raw: bytes, encoding: str | None) -> bytes:
    """根据 HTTP Content-Encoding 解压 gzip/deflate 响应体。"""
    enc = (encoding or "").strip().lower()
    if enc == "gzip":
        return gzip.decompress(raw)
    if enc == "deflate":
        try:
            return zlib.decompress(raw)
        except zlib.error:
            return zlib.decompress(raw, -zlib.MAX_WBITS)
    return raw


def _build_ssl_context(*, seclevel0: bool = False) -> ssl.SSLContext:
    """构建 HTTPS SSL 上下文，优先使用 SSL_CERT_FILE 或 certifi CA 证书包。"""
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile or not Path(cafile).is_file():
        try:
            import certifi  # noqa: PLC0415

            cand = certifi.where()
            if cand and Path(cand).is_file():
                cafile = cand
        except Exception:
            cafile = None
    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    if seclevel0:
        try:
            ctx.set_ciphers("DEFAULT@SECLEVEL=0")
        except ssl.SSLError:
            pass
    return ctx


def _open_once(url: str, timeout: int, headers: dict[str, str]) -> tuple[bytes, dict[str, str], int]:
    """发起单次 HTTP 请求；若 OpenSSL 3.x 默认安全级别握手失败则降级 SECLEVEL=0。"""
    req = urllib.request.Request(url, headers=headers)
    is_https = url.lower().startswith("https://")
    ctx = _build_ssl_context(seclevel0=False) if is_https else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            status = getattr(resp, "status", None) or resp.getcode() or 200
            return resp.read(), resp_headers, int(status)
    except (ssl.SSLError, urllib.error.URLError) as exc:
        reason = getattr(exc, "reason", exc)
        if not isinstance(exc, ssl.SSLError) and not isinstance(reason, ssl.SSLError):
            raise
        # 500.com 在 OpenSSL 3.x 默认 SECLEVEL=2 下会触发握手告警，保留证书校验仅放宽安全级别
        ctx = _build_ssl_context(seclevel0=True)
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            status = getattr(resp, "status", None) or resp.getcode() or 200
            return resp.read(), resp_headers, int(status)


def _download_chunked_range(
    url: str,
    timeout: int,
    chunk_size: int = 49152,
    max_chunks: int = 64,
) -> bytes:
    """当完整流在 64KB 处中断时，使用 Range 分块（<64KB）断点拉取完整文件。"""
    chunks: list[bytes] = []
    start = 0
    total_size: int | None = None

    for _ in range(max_chunks):
        end = start + chunk_size - 1
        if total_size is not None:
            end = min(end, total_size - 1)
        headers = {
            **_DEFAULT_HEADERS,
            "Accept-Encoding": "identity",
            "Range": f"bytes={start}-{end}",
        }
        last_exc: Exception | None = None
        part: bytes | None = None
        resp_headers: dict[str, str] = {}
        status = 0
        for attempt in range(3):
            try:
                part, resp_headers, status = _open_once(url, timeout=timeout, headers=headers)
                break
            except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.3 * (attempt + 1))
        if part is None:
            assert last_exc is not None
            raise last_exc

        if status == 200:
            return _decompress_bytes(part, resp_headers.get("content-encoding"))
        if status != 206:
            raise ValueError(f"分块请求返回非 206 状态码: {status}")

        cr_match = _CONTENT_RANGE_PATTERN.search(resp_headers.get("content-range", ""))
        if not cr_match:
            raise ValueError("分块请求缺少有效的 Content-Range 响应头。")

        cr_start, cr_end, cr_total = int(cr_match.group(1)), int(cr_match.group(2)), cr_match.group(3)
        if cr_start != start or not part:
            raise ValueError(f"分块偏移不匹配: 期望 {start}, 实际 {cr_start}")

        chunks.append(part)
        if cr_total != "*":
            total_size = int(cr_total)
            if cr_end + 1 >= total_size:
                return b"".join(chunks)
        elif len(part) < chunk_size:
            return b"".join(chunks)
        start = cr_end + 1

    raise RuntimeError("Range 分块拉取超过最大分块限制。")


def _open_url_bytes(
    url: str,
    timeout: int = 15,
    retries: int = 3,
    max_bytes: int | None = None,
) -> bytes:
    """读取远程 URL 内容；优先使用 gzip 压缩与重试，必要时降级 Range 分块拉取。"""
    if max_bytes is not None and max_bytes > 0:
        headers = {
            **_DEFAULT_HEADERS,
            "Accept-Encoding": "identity",
            "Range": f"bytes=0-{max_bytes - 1}",
        }
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                raw, resp_headers, _ = _open_once(url, timeout=timeout, headers=headers)
                return _decompress_bytes(raw, resp_headers.get("content-encoding"))
            except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_exc = exc
                if attempt < retries - 1:
                    time.sleep(0.4 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    headers = {
        **_DEFAULT_HEADERS,
        "Accept-Encoding": "gzip, deflate",
    }
    last_exc = None
    for attempt in range(retries):
        try:
            raw, resp_headers, _ = _open_once(url, timeout=timeout, headers=headers)
            return _decompress_bytes(raw, resp_headers.get("content-encoding"))
        except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(0.4 * (attempt + 1))

    # 全量流多次中断（如固定 64KB 截断）时，回退到小块 Range 续传
    try:
        return _download_chunked_range(url, timeout=timeout)
    except Exception:
        assert last_exc is not None
        raise last_exc


def validate_records(records: list[DrawRecord]) -> tuple[list[DrawRecord], dict[str, Any]]:
    """对开奖记录执行严格校验、期号去重、按时间/期号降序排列与缺期检测。"""
    valid_raw: list[DrawRecord] = []
    invalid_count = 0
    empty_opentime_count = 0

    for rec in records:
        issue = (rec.issue or "").strip() if isinstance(rec.issue, str) else ""
        opentime = (rec.opentime or "").strip() if isinstance(rec.opentime, str) else ""
        digits = rec.digits
        if (
            not issue
            or not isinstance(digits, tuple | list)
            or len(digits) != 4
            or not all(_is_valid_digit(d) for d in digits)
        ):
            invalid_count += 1
            continue
        if not opentime:
            empty_opentime_count += 1
        valid_raw.append(
            DrawRecord(
                issue=issue,
                opentime=opentime,
                digits=(int(digits[0]), int(digits[1]), int(digits[2]), int(digits[3])),
            )
        )

    # 先按开奖时间、期号降序排序，再按期号去重保留最新条目
    valid_raw.sort(key=lambda r: (r.opentime, r.issue), reverse=True)
    deduped: list[DrawRecord] = []
    seen_issues: set[str] = set()
    duplicate_issues: list[str] = []
    for rec in valid_raw:
        if rec.issue in seen_issues:
            duplicate_issues.append(rec.issue)
            continue
        seen_issues.add(rec.issue)
        deduped.append(rec)

    by_year: dict[int, list[int]] = defaultdict(list)
    non_standard_issues: list[str] = []
    for rec in deduped:
        if _ISSUE_PATTERN.match(rec.issue):
            yy = int(rec.issue[:2])
            year = 2000 + yy if yy < 90 else 1900 + yy
            by_year[year].append(int(rec.issue[2:]))
        else:
            non_standard_issues.append(rec.issue)

    missing_issues: list[str] = []
    years_sorted = sorted(by_year.keys())
    for idx, year in enumerate(years_sorted):
        seqs = sorted(by_year[year])
        start_seq = seqs[0] if idx == 0 else 1
        end_seq = seqs[-1]
        present = set(seqs)
        yy_str = f"{year % 100:02d}"
        for seq in range(start_seq, end_seq + 1):
            if seq not in present:
                missing_issues.append(f"{yy_str}{seq:03d}")

    # 检查 (opentime, issue) 排序与数字期号顺序是否一致
    by_issue_desc = sorted(deduped, key=lambda r: _issue_sort_key(r.issue), reverse=True)
    order_mismatch_count = sum(
        1 for a, b in zip(deduped, by_issue_desc) if a.issue != b.issue
    )

    summary: dict[str, Any] = {
        "passed": len(deduped) > 0 and invalid_count == 0,
        "total_raw": len(records),
        "unique_count": len(deduped),
        "invalid_count": invalid_count,
        "duplicate_count": len(duplicate_issues),
        "duplicate_issues": duplicate_issues,
        "empty_opentime_count": empty_opentime_count,
        "non_standard_issues": non_standard_issues,
        "order_mismatch_count": order_mismatch_count,
        "has_gaps": len(missing_issues) > 0,
        "missing_count": len(missing_issues),
        "missing_issues": missing_issues,
        "latest_issue": deduped[0].issue if deduped else None,
        "latest_opentime": deduped[0].opentime if deduped else None,
        "earliest_issue": deduped[-1].issue if deduped else None,
        "earliest_opentime": deduped[-1].opentime if deduped else None,
    }
    return deduped, summary


def _parse_xml_records(xml_text: str) -> list[DrawRecord]:
    """解析 XML 中的 <row> 开奖节点；若因前缀截断导致 XML 不完整，则回退逐条提取完整 <row/>。"""
    raw_records: list[DrawRecord] = []
    try:
        root = ET.fromstring(xml_text)
        row_elems = root.findall("row")
    except ET.ParseError:
        row_elems = []
        for tag in _ROW_TAG_PATTERN.findall(xml_text):
            try:
                row_elems.append(ET.fromstring(tag))
            except ET.ParseError:
                continue

    for row in row_elems:
        issue = (row.attrib.get("expect") or "").strip()
        opencode = (row.attrib.get("opencode") or "").strip()
        opentime = (row.attrib.get("opentime") or "").strip()
        parts = [p.strip() for p in opencode.split(",") if p.strip()]
        if not issue or len(parts) < 4:
            continue
        try:
            front4 = tuple(int(p) for p in parts[:4])
        except ValueError:
            continue
        if any(d < 0 or d > 9 for d in front4):
            continue
        raw_records.append(
            DrawRecord(
                issue=issue,
                opentime=opentime,
                digits=(front4[0], front4[1], front4[2], front4[3]),
            )
        )
    return raw_records


def fetch_history(
    url: str = DATA_URL,
    timeout: int = 15,
    limit: int = MAX_RECORDS,
) -> list[DrawRecord]:
    """从公开 XML 接口抓取排列五最新前四位开奖数据（按期号从新到旧排序，默认仅保留最新 90 期）。"""
    if limit > 0:
        # 90 期仅位于文件头部约 10KB，优先用 32KB+ Range 前缀拉取以避开 64KB 断流
        prefix_bytes = max(32768, limit * 256)
        try:
            raw_prefix = _open_url_bytes(url, timeout=timeout, max_bytes=prefix_bytes)
            prefix_records, _ = validate_records(
                _parse_xml_records(raw_prefix.decode("utf-8", errors="ignore"))
            )
            if len(prefix_records) >= limit:
                return prefix_records[:limit]
        except Exception as exc:
            logger.debug("前缀 Range 拉取未满足需求，回退全量拉取: %s", exc)

    try:
        xml_text = _open_url_bytes(url, timeout=timeout, max_bytes=None).decode("utf-8")
    except http.client.IncompleteRead as exc:
        if limit > 0 and exc.partial:
            partial_records, _ = validate_records(
                _parse_xml_records(exc.partial.decode("utf-8", errors="ignore"))
            )
            if len(partial_records) >= limit:
                return partial_records[:limit]
        raise

    records, _ = validate_records(_parse_xml_records(xml_text))
    if limit > 0:
        return records[:limit]
    return records


def _write_records_atomic(
    records: list[DrawRecord],
    csv_path: Path,
    json_path: Path,
) -> tuple[Path, Path]:
    """将已整理好的开奖记录原子写入指定 CSV 与 JSON 文件。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
    json_tmp = json_path.with_name(f".{json_path.name}.tmp.{os.getpid()}")

    with csv_tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["期号", "开奖时间", *POSITION_NAMES])
        for rec in records:
            writer.writerow([rec.issue, rec.opentime, *rec.digits])
    os.replace(csv_tmp, csv_path)

    payload = [
        {
            "issue": rec.issue,
            "opentime": rec.opentime,
            "digits": list(rec.digits),
        }
        for rec in records
    ]
    with json_tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(json_tmp, json_path)

    return csv_path, json_path


def save_records(records: list[DrawRecord], out_dir: Path) -> tuple[Path, Path]:
    """将最新 90 期前四位开奖记录原子写入 CSV 和 JSON 文件（不含个位）。"""
    if not records:
        raise ValueError("开奖记录为空，跳过保存以避免覆盖现有数据。")

    validated, _ = validate_records(records)
    if not validated:
        raise ValueError("有效开奖记录为空，跳过保存以避免覆盖现有数据。")

    trimmed = validated[:MAX_RECORDS]
    return _write_records_atomic(
        trimmed,
        out_dir / "pl5_history.csv",
        out_dir / "pl5_history.json",
    )


def save_full_records(
    records: list[DrawRecord],
    out_dir: Path | None = None,
) -> tuple[Path, Path]:
    """将全部有效前四位开奖记录（去重并排序）原子写入全量 CSV 和 JSON 缓存。"""
    if not records:
        raise ValueError("开奖记录为空，跳过保存全量缓存。")

    validated, _ = validate_records(records)
    if not validated:
        raise ValueError("有效开奖记录为空，跳过保存全量缓存。")

    target_dir = out_dir or DATA_DIR
    return _write_records_atomic(
        validated,
        target_dir / FULL_CSV_FILENAME,
        target_dir / FULL_JSON_FILENAME,
    )


def load_records_from_json(json_path: Path) -> list[DrawRecord]:
    """从本地 JSON 缓存读取并校验开奖记录。"""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"JSON 缓存格式无效: {json_path}")
    records: list[DrawRecord] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        digits_raw = item.get("digits") or []
        if len(digits_raw) < 4:
            continue
        try:
            d = tuple(int(x) for x in digits_raw[:4])
        except (TypeError, ValueError):
            continue
        records.append(
            DrawRecord(
                issue=str(item.get("issue") or "").strip(),
                opentime=str(item.get("opentime") or "").strip(),
                digits=(d[0], d[1], d[2], d[3]),
            )
        )
    validated, _ = validate_records(records)
    return validated


def load_records_from_csv(csv_path: Path) -> list[DrawRecord]:
    """从本地 CSV 缓存读取并校验开奖记录。"""
    records: list[DrawRecord] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].strip() == "期号" or len(row) < 6:
                continue
            try:
                d = tuple(int(row[i].strip()) for i in range(2, 6))
            except ValueError:
                continue
            records.append(
                DrawRecord(
                    issue=row[0].strip(),
                    opentime=row[1].strip(),
                    digits=(d[0], d[1], d[2], d[3]),
                )
            )
    validated, _ = validate_records(records)
    return validated


def _load_local_full_cache(out_dir: Path) -> tuple[list[DrawRecord], dict[str, Any]] | None:
    """尝试从本地全量 JSON 或 CSV 缓存加载有效数据。"""
    json_path = out_dir / FULL_JSON_FILENAME
    csv_path = out_dir / FULL_CSV_FILENAME
    for loader, path in ((load_records_from_json, json_path), (load_records_from_csv, csv_path)):
        if not path.exists():
            continue
        try:
            records = loader(path)
        except Exception as exc:
            logger.warning("读取本地全量缓存失败 (%s): %s", path, exc)
            continue
        if records:
            _, summary = validate_records(records)
            return records, summary
    return None


def load_full_history_with_meta(
    refresh: bool = False,
    out_dir: Path | None = None,
    url: str = DATA_URL,
    timeout: int = 15,
) -> tuple[list[DrawRecord], dict[str, Any]]:
    """加载全量历史记录并返回来源与校验摘要；网络失败时自动回退本地全量缓存。"""
    target_dir = out_dir or DATA_DIR
    full_csv = target_dir / FULL_CSV_FILENAME
    full_json = target_dir / FULL_JSON_FILENAME

    if not refresh:
        cached = _load_local_full_cache(target_dir)
        if cached is not None:
            records, summary = cached
            return records, {
                "source": "cache",
                "error": None,
                "csv_path": str(full_csv),
                "json_path": str(full_json),
                "validation": summary,
            }

    try:
        fetched = fetch_history(url=url, timeout=timeout, limit=0)
        validated, summary = validate_records(fetched)
        if not validated:
            raise ValueError("远程接口返回的有效全量开奖记录为空。")
        save_full_records(validated, target_dir)
        return validated, {
            "source": "network",
            "error": None,
            "csv_path": str(full_csv),
            "json_path": str(full_json),
            "validation": summary,
        }
    except Exception as exc:
        cached = _load_local_full_cache(target_dir)
        if cached is not None:
            records, summary = cached
            logger.warning("全量历史网络抓取失败，已自动回退本地缓存: %s", exc)
            return records, {
                "source": "cache_fallback",
                "error": str(exc),
                "csv_path": str(full_csv),
                "json_path": str(full_json),
                "validation": summary,
            }
        raise


def load_full_history(
    refresh: bool = False,
    out_dir: Path | None = None,
    url: str = DATA_URL,
    timeout: int = 15,
) -> list[DrawRecord]:
    """加载全量历史记录（优先按 refresh 控制是否联网更新，网络失败自动回退本地全量缓存）。"""
    records, _ = load_full_history_with_meta(
        refresh=refresh,
        out_dir=out_dir,
        url=url,
        timeout=timeout,
    )
    return records


def validate_full_cache(out_dir: Path | None = None) -> dict[str, Any]:
    """校验本地全量缓存（JSON 与 CSV）一致性、字段范围与缺期情况。"""
    target_dir = out_dir or DATA_DIR
    json_path = target_dir / FULL_JSON_FILENAME
    csv_path = target_dir / FULL_CSV_FILENAME
    if not json_path.exists() or not csv_path.exists():
        raise FileNotFoundError(f"缺少全量缓存文件: {json_path} 或 {csv_path}")

    json_records = load_records_from_json(json_path)
    csv_records = load_records_from_csv(csv_path)
    _, summary = validate_records(json_records)
    csv_match = json_records == csv_records
    summary["csv_json_consistent"] = csv_match
    summary["passed"] = bool(summary["passed"] and csv_match)
    return summary


def compute_omissions(records: list[DrawRecord], pos_idx: int) -> dict[int, int]:
    """计算指定位置上数字 0-9 的当前遗漏期数（假设 records 按从新到旧排列）。"""
    omissions: dict[int, int] = {}
    for idx, rec in enumerate(records):
        d = rec.digits[pos_idx]
        if d not in omissions:
            omissions[d] = idx
        if len(omissions) == 10:
            break
    for d in range(10):
        omissions.setdefault(d, len(records))
    return omissions


def analyze_position(records: list[DrawRecord], pos_idx: int) -> dict[str, object]:
    """统计指定位置在近 90 期（全部保留期数）与近 30 期的频率与当前遗漏。"""
    all_counts = Counter(r.digits[pos_idx] for r in records)
    recent30 = Counter(r.digits[pos_idx] for r in records[:30])
    omissions = compute_omissions(records, pos_idx)

    return {
        "position": POSITION_NAMES[pos_idx],
        "all_counts": {d: all_counts.get(d, 0) for d in range(10)},
        "recent30": {d: recent30.get(d, 0) for d in range(10)},
        "omissions": {d: omissions[d] for d in range(10)},
    }


def print_report(records: list[DrawRecord], csv_path: Path, json_path: Path) -> None:
    """打印最新 90 期前四位历史数据摘要与客观频次/遗漏统计。"""
    if not records:
        print("未获取到有效开奖数据。")
        return

    print(f"已获取排列五最新 {len(records)} 期前四位数据（不含个位）")
    print(f"最新一期: {records[0].issue} ({records[0].opentime}) -> {records[0].digits}")
    print(f"最早一期: {records[-1].issue} ({records[-1].opentime}) -> {records[-1].digits}")
    print(f"数据已保存: {csv_path} , {json_path}\n")

    print("=== 最近 10 期开奖记录（万 / 千 / 百 / 十）===")
    for rec in records[:10]:
        f4 = " ".join(str(x) for x in rec.digits)
        print(f"期号 {rec.issue} ({rec.opentime[:10]}): [{f4}]")

    print(f"\n=== 前四位各位置频次与遗漏统计（近 {len(records)} 期）===")
    stats = [analyze_position(records, i) for i in range(4)]
    for st in stats:
        pos = st["position"]
        r30 = st["recent30"]
        all_c = st["all_counts"]
        om = st["omissions"]
        print(f"\n[{pos}]")
        print("  近30期频次 : " + " ".join(f"{d}:{r30[d]}" for d in range(10)))
        print(f"  近{len(records)}期频次: " + " ".join(f"{d}:{all_c[d]}" for d in range(10)))
        print("  当前遗漏期 : " + " ".join(f"{d}:{om[d]}" for d in range(10)))


def format_validation_summary(summary: dict[str, Any]) -> str:
    """格式化全量/增量数据校验摘要，便于日志与命令行输出。"""
    missing_preview = ", ".join(summary.get("missing_issues") or []) or "无"
    lines = [
        f"校验结果: {'通过' if summary.get('passed') else '失败'}",
        f"原始记录: {summary.get('total_raw')} | 去重后有效记录: {summary.get('unique_count')}",
        f"无效记录: {summary.get('invalid_count')} | 重复期号: {summary.get('duplicate_count')}",
        f"排序一致(opentime vs issue): {'是' if summary.get('order_mismatch_count', 0) == 0 else '否'}",
        f"期号范围: {summary.get('earliest_issue')} ({summary.get('earliest_opentime')}) ~ "
        f"{summary.get('latest_issue')} ({summary.get('latest_opentime')})",
        f"缺期检测: 共 {summary.get('missing_count', 0)} 期 ({missing_preview})",
    ]
    if "csv_json_consistent" in summary:
        lines.append(
            f"CSV/JSON 一致性: {'一致' if summary['csv_json_consistent'] else '不一致'}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="排列五前四位开奖数据抓取、缓存与校验工具")
    parser.add_argument(
        "--full",
        action="store_true",
        help="抓取/加载并保存全量历史缓存 (pl5_history_full.csv / pl5_history_full.json)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="配合 --full 使用：强制联网刷新全量缓存（失败时自动回退本地缓存）",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="仅校验本地全量缓存一致性与缺期情况，不发起网络请求",
    )
    args = parser.parse_args(argv)
    out_dir = DATA_DIR

    if args.validate_only:
        summary = validate_full_cache(out_dir=out_dir)
        print(format_validation_summary(summary))
        if not summary.get("passed"):
            raise SystemExit(1)
        return

    if args.full:
        records, meta = load_full_history_with_meta(refresh=args.refresh, out_dir=out_dir)
        print(f"全量数据来源: {meta['source']} (error={meta['error']})")
        print(format_validation_summary(meta["validation"]))
        print_report(records, Path(meta["csv_path"]), Path(meta["json_path"]))
        return

    records = fetch_history(limit=MAX_RECORDS)
    csv_path, json_path = save_records(records, out_dir)
    print_report(records, csv_path, json_path)


if __name__ == "__main__":
    main()
