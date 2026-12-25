#!/usr/bin/env python3
"""PL5 Front-4 Recent Soft-Pattern Radar Engine (P0).

Implements the causal recent-pattern catalog (20 families, 129 rules),
multi-window soft scoring (W in {10, 15, 20, 30}) with exact one-sided
binomial / Poisson-Binomial tests + BH-FDR, EWMA (tau=10) tie-breaking,
multi-horizon coverage baselines (H in {1, 2, 3, 5}), lifecycle state
machine (DORMANT / ACTIVE / DECAY_WARNING / EXPIRED), 3-tier abstention
gate (GREEN / AMBER / RED), and baked-in 7,807-draw OOS historical
guardrails.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from scipy.stats import binom, norm

from pl5_fetch_and_analyze import (
    DrawRecord,
    _is_valid_digit,
    load_full_history_with_meta,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["PL5_DATA_DIR"]).resolve() if os.environ.get("PL5_DATA_DIR") else BASE_DIR
LOCAL_90_JSON = DATA_DIR / "pl5_history.json"
FULL_JSON_PATH = DATA_DIR / "pl5_history_full.json"
FULL_CSV_PATH = DATA_DIR / "pl5_history_full.csv"

VALID_WINDOWS = (10, 15, 20, 30)
VALID_HORIZONS = (1, 2, 3, 5)
HOT_COLD_LOOKBACK = 30
EWMA_TAU = 10.0
UNCOND_PREV_OVERLAP_P0 = 0.8044975
POS_NAMES = ("万位(pos0)", "千位(pos1)", "百位(pos2)", "十位(pos3)")
POS_SHORT = ("万位", "千位", "百位", "十位")

RuleScope = Literal["pos_0", "pos_1", "pos_2", "pos_3", "unordered_front4"]
LifecycleState = Literal["DORMANT", "ACTIVE", "DECAY_WARNING", "EXPIRED"]


@dataclass(frozen=True)
class PatternRule:
    """可解释近期规律原子定义（支持严格因果回测与下期候选集导出）。"""

    rule_id: str
    family: str
    scope: RuleScope
    desc_zh: str
    base_p0: float | None
    is_dynamic_p0: bool
    eval_fn: Callable[[Any, int], tuple[bool, float]]
    next_candidates_fn: Callable[[Any], dict[str, Any]]


# Exact 7,807-draw walk-forward OOS continuation benchmarks (t >= 60, 7,747 eval draws)
# sourced from recent_pattern_research/recent_soft_rules_results.json.
FAMILY_HISTORICAL_OOS_BENCHMARK: dict[int, dict[str, dict[str, Any]]] = {
    10: {
        "pos_012_road": {"n_selected": 987, "oos_hit_rate": 0.302938, "expected_p0": 0.323607},
        "pos_adjacent": {"n_selected": 357, "oos_hit_rate": 0.204482, "expected_p0": 0.2},
        "pos_attr_alt_repeat": {"n_selected": 800, "oos_hit_rate": 0.5, "expected_p0": 0.5},
        "pos_big_small": {"n_selected": 627, "oos_hit_rate": 0.481659, "expected_p0": 0.5},
        "pos_complement_mirror": {"n_selected": 419, "oos_hit_rate": 0.133652, "expected_p0": 0.1},
        "pos_cross_mod10": {"n_selected": 998, "oos_hit_rate": 0.091182, "expected_p0": 0.1},
        "pos_diagonal": {"n_selected": 300, "oos_hit_rate": 0.1, "expected_p0": 0.1},
        "pos_odd_even": {"n_selected": 486, "oos_hit_rate": 0.485597, "expected_p0": 0.5},
        "pos_repeat_or_adj": {"n_selected": 289, "oos_hit_rate": 0.318339, "expected_p0": 0.3},
        "pos_repeat_prev": {"n_selected": 122, "oos_hit_rate": 0.07377, "expected_p0": 0.1},
        "pos_rolling_cold3": {"n_selected": 491, "oos_hit_rate": 0.323829, "expected_p0": 0.3},
        "pos_rolling_hot3": {"n_selected": 442, "oos_hit_rate": 0.309955, "expected_p0": 0.3},
        "unord_cross_mod10": {"n_selected": 303, "oos_hit_rate": 0.280528, "expected_p0": 0.3439},
        "unord_prev_anchor": {"n_selected": 324, "oos_hit_rate": 0.410494, "expected_p0": 0.397679},
        "unord_prev_overlap": {"n_selected": 0, "oos_hit_rate": 0.804498, "expected_p0": 0.804498},
        "unord_rolling_cold": {"n_selected": 110, "oos_hit_rate": 0.409091, "expected_p0": 0.488441},
        "unord_rolling_hot": {"n_selected": 113, "oos_hit_rate": 0.513274, "expected_p0": 0.496055},
        "unord_span": {"n_selected": 194, "oos_hit_rate": 0.376289, "expected_p0": 0.32862},
        "unord_sum": {"n_selected": 212, "oos_hit_rate": 0.556604, "expected_p0": 0.579542},
        "unord_uniqueness": {"n_selected": 173, "oos_hit_rate": 0.468208, "expected_p0": 0.498775},
    },
    15: {
        "pos_012_road": {"n_selected": 913, "oos_hit_rate": 0.325301, "expected_p0": 0.338007},
        "pos_adjacent": {"n_selected": 147, "oos_hit_rate": 0.142857, "expected_p0": 0.2},
        "pos_attr_alt_repeat": {"n_selected": 671, "oos_hit_rate": 0.512668, "expected_p0": 0.5},
        "pos_big_small": {"n_selected": 435, "oos_hit_rate": 0.468966, "expected_p0": 0.5},
        "pos_complement_mirror": {"n_selected": 616, "oos_hit_rate": 0.099026, "expected_p0": 0.1},
        "pos_cross_mod10": {"n_selected": 1360, "oos_hit_rate": 0.092647, "expected_p0": 0.1},
        "pos_diagonal": {"n_selected": 404, "oos_hit_rate": 0.113861, "expected_p0": 0.1},
        "pos_odd_even": {"n_selected": 395, "oos_hit_rate": 0.473418, "expected_p0": 0.5},
        "pos_repeat_or_adj": {"n_selected": 275, "oos_hit_rate": 0.269091, "expected_p0": 0.3},
        "pos_repeat_prev": {"n_selected": 206, "oos_hit_rate": 0.097087, "expected_p0": 0.1},
        "pos_rolling_cold3": {"n_selected": 393, "oos_hit_rate": 0.328244, "expected_p0": 0.3},
        "pos_rolling_hot3": {"n_selected": 389, "oos_hit_rate": 0.326478, "expected_p0": 0.3},
        "unord_cross_mod10": {"n_selected": 465, "oos_hit_rate": 0.356989, "expected_p0": 0.3439},
        "unord_prev_anchor": {"n_selected": 392, "oos_hit_rate": 0.423469, "expected_p0": 0.390474},
        "unord_prev_overlap": {"n_selected": 9, "oos_hit_rate": 0.666667, "expected_p0": 0.821289},
        "unord_rolling_cold": {"n_selected": 148, "oos_hit_rate": 0.540541, "expected_p0": 0.496826},
        "unord_rolling_hot": {"n_selected": 83, "oos_hit_rate": 0.445783, "expected_p0": 0.495183},
        "unord_span": {"n_selected": 181, "oos_hit_rate": 0.314917, "expected_p0": 0.325653},
        "unord_sum": {"n_selected": 147, "oos_hit_rate": 0.544218, "expected_p0": 0.556571},
        "unord_uniqueness": {"n_selected": 118, "oos_hit_rate": 0.508475, "expected_p0": 0.49939},
    },
    20: {
        "pos_012_road": {"n_selected": 661, "oos_hit_rate": 0.340393, "expected_p0": 0.332678},
        "pos_adjacent": {"n_selected": 259, "oos_hit_rate": 0.181467, "expected_p0": 0.2},
        "pos_attr_alt_repeat": {"n_selected": 755, "oos_hit_rate": 0.513907, "expected_p0": 0.5},
        "pos_big_small": {"n_selected": 516, "oos_hit_rate": 0.486434, "expected_p0": 0.5},
        "pos_complement_mirror": {"n_selected": 653, "oos_hit_rate": 0.119449, "expected_p0": 0.1},
        "pos_cross_mod10": {"n_selected": 1358, "oos_hit_rate": 0.08542, "expected_p0": 0.1},
        "pos_diagonal": {"n_selected": 415, "oos_hit_rate": 0.125301, "expected_p0": 0.1},
        "pos_odd_even": {"n_selected": 474, "oos_hit_rate": 0.5, "expected_p0": 0.5},
        "pos_repeat_or_adj": {"n_selected": 197, "oos_hit_rate": 0.274112, "expected_p0": 0.3},
        "pos_repeat_prev": {"n_selected": 175, "oos_hit_rate": 0.085714, "expected_p0": 0.1},
        "pos_rolling_cold3": {"n_selected": 356, "oos_hit_rate": 0.30618, "expected_p0": 0.3},
        "pos_rolling_hot3": {"n_selected": 288, "oos_hit_rate": 0.340278, "expected_p0": 0.3},
        "unord_cross_mod10": {"n_selected": 374, "oos_hit_rate": 0.352941, "expected_p0": 0.3439},
        "unord_prev_anchor": {"n_selected": 403, "oos_hit_rate": 0.451613, "expected_p0": 0.421163},
        "unord_prev_overlap": {"n_selected": 16, "oos_hit_rate": 0.6875, "expected_p0": 0.822056},
        "unord_rolling_cold": {"n_selected": 180, "oos_hit_rate": 0.566667, "expected_p0": 0.546589},
        "unord_rolling_hot": {"n_selected": 133, "oos_hit_rate": 0.609023, "expected_p0": 0.561795},
        "unord_span": {"n_selected": 245, "oos_hit_rate": 0.326531, "expected_p0": 0.316415},
        "unord_sum": {"n_selected": 162, "oos_hit_rate": 0.549383, "expected_p0": 0.592685},
        "unord_uniqueness": {"n_selected": 127, "oos_hit_rate": 0.519685, "expected_p0": 0.499654},
    },
    30: {
        "pos_012_road": {"n_selected": 842, "oos_hit_rate": 0.32304, "expected_p0": 0.331235},
        "pos_adjacent": {"n_selected": 191, "oos_hit_rate": 0.188482, "expected_p0": 0.2},
        "pos_attr_alt_repeat": {"n_selected": 878, "oos_hit_rate": 0.489749, "expected_p0": 0.5},
        "pos_big_small": {"n_selected": 549, "oos_hit_rate": 0.495446, "expected_p0": 0.5},
        "pos_complement_mirror": {"n_selected": 567, "oos_hit_rate": 0.107584, "expected_p0": 0.1},
        "pos_cross_mod10": {"n_selected": 1101, "oos_hit_rate": 0.106267, "expected_p0": 0.1},
        "pos_diagonal": {"n_selected": 335, "oos_hit_rate": 0.080597, "expected_p0": 0.1},
        "pos_odd_even": {"n_selected": 568, "oos_hit_rate": 0.526408, "expected_p0": 0.5},
        "pos_repeat_or_adj": {"n_selected": 284, "oos_hit_rate": 0.316901, "expected_p0": 0.3},
        "pos_repeat_prev": {"n_selected": 137, "oos_hit_rate": 0.080292, "expected_p0": 0.1},
        "pos_rolling_cold3": {"n_selected": 433, "oos_hit_rate": 0.318707, "expected_p0": 0.3},
        "pos_rolling_hot3": {"n_selected": 349, "oos_hit_rate": 0.320917, "expected_p0": 0.3},
        "unord_cross_mod10": {"n_selected": 329, "oos_hit_rate": 0.337386, "expected_p0": 0.3439},
        "unord_prev_anchor": {"n_selected": 388, "oos_hit_rate": 0.430412, "expected_p0": 0.423038},
        "unord_prev_overlap": {"n_selected": 23, "oos_hit_rate": 0.826087, "expected_p0": 0.819791},
        "unord_rolling_cold": {"n_selected": 167, "oos_hit_rate": 0.538922, "expected_p0": 0.533858},
        "unord_rolling_hot": {"n_selected": 110, "oos_hit_rate": 0.554545, "expected_p0": 0.547686},
        "unord_span": {"n_selected": 196, "oos_hit_rate": 0.290816, "expected_p0": 0.332803},
        "unord_sum": {"n_selected": 165, "oos_hit_rate": 0.533333, "expected_p0": 0.5854},
        "unord_uniqueness": {"n_selected": 135, "oos_hit_rate": 0.437037, "expected_p0": 0.49843},
    },
}

RULE_FULL_7807_RATE: dict[str, float] = {
    "pos_adjacent_p0": 0.199174, "pos_adjacent_p1": 0.197109, "pos_adjacent_p2": 0.201626, "pos_adjacent_p3": 0.200336,
    "pos_big_alt_p0": 0.497612, "pos_big_alt_p1": 0.492836, "pos_big_alt_p2": 0.504712, "pos_big_alt_p3": 0.498386,
    "pos_big_p0": 0.503163, "pos_big_p1": 0.501614, "pos_big_p2": 0.497096, "pos_big_p3": 0.493869,
    "pos_big_repeat_p0": 0.502388, "pos_big_repeat_p1": 0.507164, "pos_big_repeat_p2": 0.495288, "pos_big_repeat_p3": 0.501614,
    "pos_cold3_L30_p0": 0.298954, "pos_cold3_L30_p1": 0.301665, "pos_cold3_L30_p2": 0.305021, "pos_cold3_L30_p3": 0.29818,
    "pos_complement9_p0": 0.101975, "pos_complement9_p1": 0.103008, "pos_complement9_p2": 0.099781, "pos_complement9_p3": 0.101846,
    "pos_cross_sum_p0_i0_j1": 0.100813, "pos_cross_sum_p0_i0_j2": 0.103782, "pos_cross_sum_p0_i0_j3": 0.099522,
    "pos_cross_sum_p0_i1_j2": 0.098748, "pos_cross_sum_p0_i1_j3": 0.096424, "pos_cross_sum_p0_i2_j3": 0.105202,
    "pos_cross_sum_p1_i0_j1": 0.097844, "pos_cross_sum_p1_i0_j2": 0.092294, "pos_cross_sum_p1_i0_j3": 0.096166,
    "pos_cross_sum_p1_i1_j2": 0.095779, "pos_cross_sum_p1_i1_j3": 0.1012, "pos_cross_sum_p1_i2_j3": 0.103524,
    "pos_cross_sum_p2_i0_j1": 0.099006, "pos_cross_sum_p2_i0_j2": 0.100684, "pos_cross_sum_p2_i0_j3": 0.101459,
    "pos_cross_sum_p2_i1_j2": 0.099393, "pos_cross_sum_p2_i1_j3": 0.101975, "pos_cross_sum_p2_i2_j3": 0.103266,
    "pos_cross_sum_p3_i0_j1": 0.100168, "pos_cross_sum_p3_i0_j2": 0.103137, "pos_cross_sum_p3_i0_j3": 0.096812,
    "pos_cross_sum_p3_i1_j2": 0.099781, "pos_cross_sum_p3_i1_j3": 0.101459, "pos_cross_sum_p3_i2_j3": 0.101717,
    "pos_diag_left_p1": 0.098619, "pos_diag_left_p2": 0.100168, "pos_diag_left_p3": 0.101846,
    "pos_diag_right_p0": 0.099393, "pos_diag_right_p1": 0.097328, "pos_diag_right_p2": 0.099522,
    "pos_even_p0": 0.506906, "pos_even_p1": 0.496967, "pos_even_p2": 0.504066, "pos_even_p3": 0.509358,
    "pos_hot3_L30_p0": 0.311217, "pos_hot3_L30_p1": 0.299213, "pos_hot3_L30_p2": 0.302698, "pos_hot3_L30_p3": 0.300891,
    "pos_mirror5_p0": 0.097199, "pos_mirror5_p1": 0.097844, "pos_mirror5_p2": 0.101459, "pos_mirror5_p3": 0.102749,
    "pos_odd_alt_p0": 0.497612, "pos_odd_alt_p1": 0.493223, "pos_odd_alt_p2": 0.50497, "pos_odd_alt_p3": 0.499548,
    "pos_odd_p0": 0.493094, "pos_odd_p1": 0.503033, "pos_odd_p2": 0.495934, "pos_odd_p3": 0.490642,
    "pos_odd_repeat_p0": 0.502388, "pos_odd_repeat_p1": 0.506777, "pos_odd_repeat_p2": 0.49503, "pos_odd_repeat_p3": 0.500452,
    "pos_repeat_or_adj_p0": 0.299471, "pos_repeat_or_adj_p1": 0.295469, "pos_repeat_or_adj_p2": 0.297793, "pos_repeat_or_adj_p3": 0.301794,
    "pos_repeat_prev_p0": 0.100297, "pos_repeat_prev_p1": 0.098361, "pos_repeat_prev_p2": 0.096166, "pos_repeat_prev_p3": 0.101459,
    "pos_road0_p0": 0.396541, "pos_road0_p1": 0.401058, "pos_road0_p2": 0.397315, "pos_road0_p3": 0.394992,
    "pos_road1_p0": 0.296889, "pos_road1_p1": 0.303085, "pos_road1_p2": 0.305409, "pos_road1_p3": 0.302181,
    "pos_road2_p0": 0.30657, "pos_road2_p1": 0.295856, "pos_road2_p2": 0.297276, "pos_road2_p3": 0.302827,
    "pos_small_p0": 0.496837, "pos_small_p1": 0.498386, "pos_small_p2": 0.502904, "pos_small_p3": 0.506131,
    "unord_all_unique": 0.499806, "unord_cold1_L30": 0.340519, "unord_cold2_L30": 0.587453, "unord_cold3_L30": 0.755776,
    "unord_cross_sum_i0_j1": 0.341681, "unord_cross_sum_i0_j2": 0.342068, "unord_cross_sum_i0_j3": 0.343101,
    "unord_cross_sum_i1_j2": 0.338583, "unord_cross_sum_i1_j3": 0.341293, "unord_cross_sum_i2_j3": 0.352394,
    "unord_has_repeat": 0.500194, "unord_hot1_L30": 0.350329, "unord_hot2_L30": 0.590809, "unord_hot3_L30": 0.759133,
    "unord_prev_2d_anchor": 0.594295, "unord_prev_3d_anchor": 0.761198, "unord_prev_any_in_next": 0.803795,
    "unord_prev_pos0_in_next": 0.351233, "unord_prev_pos1_in_next": 0.345553, "unord_prev_pos2_in_next": 0.33471, "unord_prev_pos3_in_next": 0.344004,
    "unord_span_mid_5_7": 0.495934, "unord_span_narrow_0_4": 0.249516, "unord_span_wide_8_9": 0.25455,
    "unord_sum_even": 0.49787, "unord_sum_mid_12_24": 0.728411, "unord_sum_odd": 0.50213,
}


def _load_local_90_records(local_path: Path = LOCAL_90_JSON) -> list[DrawRecord]:
    if not local_path.exists():
        return []
    with open(local_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: list[DrawRecord] = []
    for item in raw:
        digits = item.get("digits", [])
        if (
            isinstance(item, dict)
            and isinstance(item.get("issue"), str)
            and isinstance(item.get("opentime"), str)
            and isinstance(digits, list)
            and len(digits) == 4
            and all(_is_valid_digit(d) for d in digits)
        ):
            out.append(
                DrawRecord(
                    issue=item["issue"].strip(),
                    opentime=item["opentime"].strip(),
                    digits=(int(digits[0]), int(digits[1]), int(digits[2]), int(digits[3])),
                )
            )
    return out


def load_merged_chronological_records(
    use_full_cache: bool = True,
    refresh_online: bool = False,
    out_dir: Path | None = None,
) -> tuple[list[DrawRecord], dict[str, Any]]:
    """合并 7,807 期全量缓存与 90 期实时缓存，按 (opentime, issue) 严格升序去重。"""
    target_dir = out_dir or DATA_DIR
    local_path = target_dir / "pl5_history.json"
    full_json = target_dir / FULL_JSON_PATH.name
    full_csv = target_dir / FULL_CSV_PATH.name

    local_records = _load_local_90_records(local_path)
    full_records: list[DrawRecord] = []
    fallback = False
    warning: str | None = None
    data_source = "local_90_fallback"

    if use_full_cache:
        has_local_full = full_json.exists() or full_csv.exists()
        if has_local_full or refresh_online:
            try:
                full_records, _ = load_full_history_with_meta(
                    refresh=refresh_online,
                    out_dir=target_dir,
                )
            except Exception as exc:
                fallback = True
                warning = f"全量历史加载失败，已降级使用本地 90 期缓存: {exc}"
        else:
            fallback = True
            warning = "未找到全量历史缓存(pl5_history_full.json/csv)，已降级使用本地 90 期缓存。"
    else:
        fallback = True
        warning = "已配置跳过全量缓存(use_full_cache=False)，仅使用本地 90 期缓存。"

    # Merge deduplicated by issue (local_records override/append if newer)
    by_issue: dict[str, DrawRecord] = {}
    for rec in full_records:
        by_issue[rec.issue] = rec
    added_from_local = 0
    for rec in local_records:
        if rec.issue not in by_issue:
            added_from_local += 1
            by_issue[rec.issue] = rec

    merged = sorted(by_issue.values(), key=lambda r: (r.opentime, r.issue))
    if not merged:
        raise RuntimeError("未能加载任何有效开奖记录。")

    if full_records and local_records:
        data_source = "merged_full_and_local_90"
    elif full_records:
        data_source = "full_cache_only"
    else:
        data_source = "local_90_fallback"

    meta = {
        "data_source": data_source,
        "fallback": fallback,
        "warning": warning,
        "full_count": len(full_records),
        "local_count": len(local_records),
        "added_from_local": added_from_local,
        "total_draws": len(merged),
    }
    return merged, meta


def _hot_cold_top_k(seq_slice: np.ndarray, k: int, t_next: int, salt: int, hot: bool) -> list[int]:
    """Strictly causal hot/cold top-k with unbiased cyclic tie-breaking."""
    cnt = np.bincount(seq_slice, minlength=10)
    digits_10 = np.arange(10, dtype=np.int32)
    tie = (digits_10 - t_next - salt) % 10
    score = cnt * 16 + tie if hot else (-cnt) * 16 + tie
    order = np.argsort(-score, kind="mergesort")[:k]
    return [int(x) for x in order]


def _prev_k_anchor_digits(prev_draw: np.ndarray, m: int) -> list[int]:
    cands = [
        int(prev_draw[0]),
        int(prev_draw[1]),
        int(prev_draw[2]),
        int(prev_draw[3]),
        (int(prev_draw[0]) + 1) % 10,
        (int(prev_draw[0]) + 3) % 10,
        (int(prev_draw[0]) + 7) % 10,
    ]
    uniq: list[int] = []
    for c in cands:
        if c not in uniq:
            uniq.append(c)
        if len(uniq) == m:
            break
    return uniq


def build_default_rule_catalog() -> list[PatternRule]:
    """构建 20 族 129 条可解释规律目录。"""
    rules: list[PatternRule] = []
    p_1d = 1.0 - 0.9 ** 4
    p_2d = 1.0 - 0.8 ** 4
    p_3d = 1.0 - 0.7 ** 4

    def _to_arr(seq: Any) -> np.ndarray:
        return seq if isinstance(seq, np.ndarray) else np.asarray(seq, dtype=np.int32)

    # 1. Positional single-digit / set rules
    for p in range(4):
        def _eval_rep(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(a[t, pos] == a[t - 1, pos]), 0.10

        def _cand_rep(seq: Any, pos: int = p) -> dict[str, Any]:
            d = int(_to_arr(seq)[-1, pos])
            return {"label": f"{POS_SHORT[pos]}={d}", "digits": [d], "p0": 0.10}

        rules.append(PatternRule(f"pos_repeat_prev_p{p}", "pos_repeat_prev", f"pos_{p}",
                                 f"{POS_NAMES[p]}重号(与上期同号)", 0.10, False, _eval_rep, _cand_rep))

    for p in range(4):
        def _eval_adj(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(((int(a[t, pos]) - int(a[t - 1, pos])) % 10) in (1, 9)), 0.20

        def _cand_adj(seq: Any, pos: int = p) -> dict[str, Any]:
            d = int(_to_arr(seq)[-1, pos])
            ds = sorted({(d - 1) % 10, (d + 1) % 10})
            return {"label": f"{POS_SHORT[pos]} ∈ {{{ds[0]}, {ds[1]}}}", "digits": ds, "p0": 0.20}

        rules.append(PatternRule(f"pos_adjacent_p{p}", "pos_adjacent", f"pos_{p}",
                                 f"{POS_NAMES[p]}邻号(上期±1模10)", 0.20, False, _eval_adj, _cand_adj))

    for p in range(4):
        def _eval_ra(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(((int(a[t, pos]) - int(a[t - 1, pos])) % 10) in (0, 1, 9)), 0.30

        def _cand_ra(seq: Any, pos: int = p) -> dict[str, Any]:
            d = int(_to_arr(seq)[-1, pos])
            ds = sorted({(d - 1) % 10, d, (d + 1) % 10})
            return {"label": f"{POS_SHORT[pos]} ∈ {{{', '.join(map(str, ds))}}}", "digits": ds, "p0": 0.30}

        rules.append(PatternRule(f"pos_repeat_or_adj_p{p}", "pos_repeat_or_adj", f"pos_{p}",
                                 f"{POS_NAMES[p]}重邻号(上期0/±1模10)", 0.30, False, _eval_ra, _cand_ra))

    for p in range(1, 4):
        def _eval_dl(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(a[t, pos] == a[t - 1, pos - 1]), 0.10

        def _cand_dl(seq: Any, pos: int = p) -> dict[str, Any]:
            d = int(_to_arr(seq)[-1, pos - 1])
            return {"label": f"{POS_SHORT[pos]}={d}", "digits": [d], "p0": 0.10}

        rules.append(PatternRule(f"pos_diag_left_p{p}", "pos_diagonal", f"pos_{p}",
                                 f"{POS_NAMES[p]}左斜连(等于上期pos{p-1})", 0.10, False, _eval_dl, _cand_dl))

    for p in range(0, 3):
        def _eval_dr(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(a[t, pos] == a[t - 1, pos + 1]), 0.10

        def _cand_dr(seq: Any, pos: int = p) -> dict[str, Any]:
            d = int(_to_arr(seq)[-1, pos + 1])
            return {"label": f"{POS_SHORT[pos]}={d}", "digits": [d], "p0": 0.10}

        rules.append(PatternRule(f"pos_diag_right_p{p}", "pos_diagonal", f"pos_{p}",
                                 f"{POS_NAMES[p]}右斜连(等于上期pos{p+1})", 0.10, False, _eval_dr, _cand_dr))

    for p in range(4):
        def _eval_c9(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(a[t, pos] == (9 - a[t - 1, pos])), 0.10

        def _cand_c9(seq: Any, pos: int = p) -> dict[str, Any]:
            d = 9 - int(_to_arr(seq)[-1, pos])
            return {"label": f"{POS_SHORT[pos]}={d}", "digits": [d], "p0": 0.10}

        rules.append(PatternRule(f"pos_complement9_p{p}", "pos_complement_mirror", f"pos_{p}",
                                 f"{POS_NAMES[p]}补码(9-上期)", 0.10, False, _eval_c9, _cand_c9))

    for p in range(4):
        def _eval_m5(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            return bool(a[t, pos] == ((a[t - 1, pos] + 5) % 10)), 0.10

        def _cand_m5(seq: Any, pos: int = p) -> dict[str, Any]:
            d = (int(_to_arr(seq)[-1, pos]) + 5) % 10
            return {"label": f"{POS_SHORT[pos]}={d}", "digits": [d], "p0": 0.10}

        rules.append(PatternRule(f"pos_mirror5_p{p}", "pos_complement_mirror", f"pos_{p}",
                                 f"{POS_NAMES[p]}对码((上期+5)%10)", 0.10, False, _eval_m5, _cand_m5))

    for p in range(4):
        def _eval_h3(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            top3 = _hot_cold_top_k(a[t - HOT_COLD_LOOKBACK : t, pos], 3, t, pos, hot=True)
            return bool(int(a[t, pos]) in top3), 0.30

        def _cand_h3(seq: Any, pos: int = p) -> dict[str, Any]:
            a = _to_arr(seq)
            top3 = _hot_cold_top_k(a[-HOT_COLD_LOOKBACK:, pos], 3, len(a), pos, hot=True)
            return {"label": f"{POS_SHORT[pos]} ∈ {{{', '.join(map(str, top3))}}}", "digits": top3, "p0": 0.30}

        rules.append(PatternRule(f"pos_hot3_L30_p{p}", "pos_rolling_hot3", f"pos_{p}",
                                 f"{POS_NAMES[p]}近30期热3码", 0.30, False, _eval_h3, _cand_h3))

    for p in range(4):
        def _eval_c3(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            bot3 = _hot_cold_top_k(a[t - HOT_COLD_LOOKBACK : t, pos], 3, t, pos, hot=False)
            return bool(int(a[t, pos]) in bot3), 0.30

        def _cand_c3(seq: Any, pos: int = p) -> dict[str, Any]:
            a = _to_arr(seq)
            bot3 = _hot_cold_top_k(a[-HOT_COLD_LOOKBACK:, pos], 3, len(a), pos, hot=False)
            return {"label": f"{POS_SHORT[pos]} ∈ {{{', '.join(map(str, bot3))}}}", "digits": bot3, "p0": 0.30}

        rules.append(PatternRule(f"pos_cold3_L30_p{p}", "pos_rolling_cold3", f"pos_{p}",
                                 f"{POS_NAMES[p]}近30期冷3码", 0.30, False, _eval_c3, _cand_c3))

    for i, j in itertools.combinations(range(4), 2):
        for p in range(4):
            def _eval_cs(seq: Any, t: int, pos: int = p, pi: int = i, pj: int = j) -> tuple[bool, float]:
                a = _to_arr(seq)
                return bool(a[t, pos] == ((a[t - 1, pi] + a[t - 1, pj]) % 10)), 0.10

            def _cand_cs(seq: Any, pos: int = p, pi: int = i, pj: int = j) -> dict[str, Any]:
                a = _to_arr(seq)
                d = (int(a[-1, pi]) + int(a[-1, pj])) % 10
                return {"label": f"{POS_SHORT[pos]}={d}", "digits": [d], "p0": 0.10}

            rules.append(PatternRule(f"pos_cross_sum_p{p}_i{i}_j{j}", "pos_cross_mod10", f"pos_{p}",
                                     f"{POS_NAMES[p]}等于上期(pos{i}+pos{j})%10", 0.10, False, _eval_cs, _cand_cs))

    # 2. Positional attribute rules
    for p in range(4):
        rules.append(PatternRule(
            f"pos_big_p{p}", "pos_big_small", f"pos_{p}", f"{POS_NAMES[p]}大号(5-9)", 0.50, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] >= 5), 0.50),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{5, 6, 7, 8, 9}}", "digits": [5, 6, 7, 8, 9], "p0": 0.50},
        ))
        rules.append(PatternRule(
            f"pos_small_p{p}", "pos_big_small", f"pos_{p}", f"{POS_NAMES[p]}小号(0-4)", 0.50, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] <= 4), 0.50),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{0, 1, 2, 3, 4}}", "digits": [0, 1, 2, 3, 4], "p0": 0.50},
        ))

    for p in range(4):
        rules.append(PatternRule(
            f"pos_odd_p{p}", "pos_odd_even", f"pos_{p}", f"{POS_NAMES[p]}奇数", 0.50, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] % 2 == 1), 0.50),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{1, 3, 5, 7, 9}}", "digits": [1, 3, 5, 7, 9], "p0": 0.50},
        ))
        rules.append(PatternRule(
            f"pos_even_p{p}", "pos_odd_even", f"pos_{p}", f"{POS_NAMES[p]}偶数", 0.50, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] % 2 == 0), 0.50),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{0, 2, 4, 6, 8}}", "digits": [0, 2, 4, 6, 8], "p0": 0.50},
        ))

    for p in range(4):
        rules.append(PatternRule(
            f"pos_road0_p{p}", "pos_012_road", f"pos_{p}", f"{POS_NAMES[p]} 0路(0/3/6/9)", 0.40, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] % 3 == 0), 0.40),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{0, 3, 6, 9}}", "digits": [0, 3, 6, 9], "p0": 0.40},
        ))
        rules.append(PatternRule(
            f"pos_road1_p{p}", "pos_012_road", f"pos_{p}", f"{POS_NAMES[p]} 1路(1/4/7)", 0.30, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] % 3 == 1), 0.30),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{1, 4, 7}}", "digits": [1, 4, 7], "p0": 0.30},
        ))
        rules.append(PatternRule(
            f"pos_road2_p{p}", "pos_012_road", f"pos_{p}", f"{POS_NAMES[p]} 2路(2/5/8)", 0.30, False,
            lambda seq, t, pos=p: (bool(_to_arr(seq)[t, pos] % 3 == 2), 0.30),
            lambda seq, pos=p: {"label": f"{POS_SHORT[pos]} ∈ {{2, 5, 8}}", "digits": [2, 5, 8], "p0": 0.30},
        ))

    for p in range(4):
        rules.append(PatternRule(
            f"pos_big_repeat_p{p}", "pos_attr_alt_repeat", f"pos_{p}", f"{POS_NAMES[p]}大小连态(同大/同小)", 0.50, False,
            lambda seq, t, pos=p: (bool((_to_arr(seq)[t, pos] >= 5) == (_to_arr(seq)[t - 1, pos] >= 5)), 0.50),
            lambda seq, pos=p: (
                {"label": f"{POS_SHORT[pos]} ∈ {{5, 6, 7, 8, 9}}", "digits": [5, 6, 7, 8, 9], "p0": 0.50}
                if _to_arr(seq)[-1, pos] >= 5
                else {"label": f"{POS_SHORT[pos]} ∈ {{0, 1, 2, 3, 4}}", "digits": [0, 1, 2, 3, 4], "p0": 0.50}
            ),
        ))
        rules.append(PatternRule(
            f"pos_big_alt_p{p}", "pos_attr_alt_repeat", f"pos_{p}", f"{POS_NAMES[p]}大小交替(ABAB)", 0.50, False,
            lambda seq, t, pos=p: (bool((_to_arr(seq)[t, pos] >= 5) != (_to_arr(seq)[t - 1, pos] >= 5)), 0.50),
            lambda seq, pos=p: (
                {"label": f"{POS_SHORT[pos]} ∈ {{0, 1, 2, 3, 4}}", "digits": [0, 1, 2, 3, 4], "p0": 0.50}
                if _to_arr(seq)[-1, pos] >= 5
                else {"label": f"{POS_SHORT[pos]} ∈ {{5, 6, 7, 8, 9}}", "digits": [5, 6, 7, 8, 9], "p0": 0.50}
            ),
        ))
        rules.append(PatternRule(
            f"pos_odd_repeat_p{p}", "pos_attr_alt_repeat", f"pos_{p}", f"{POS_NAMES[p]}奇偶连态(同奇/同偶)", 0.50, False,
            lambda seq, t, pos=p: (bool((_to_arr(seq)[t, pos] % 2) == (_to_arr(seq)[t - 1, pos] % 2)), 0.50),
            lambda seq, pos=p: (
                {"label": f"{POS_SHORT[pos]} ∈ {{1, 3, 5, 7, 9}}", "digits": [1, 3, 5, 7, 9], "p0": 0.50}
                if _to_arr(seq)[-1, pos] % 2 == 1
                else {"label": f"{POS_SHORT[pos]} ∈ {{0, 2, 4, 6, 8}}", "digits": [0, 2, 4, 6, 8], "p0": 0.50}
            ),
        ))
        rules.append(PatternRule(
            f"pos_odd_alt_p{p}", "pos_attr_alt_repeat", f"pos_{p}", f"{POS_NAMES[p]}奇偶交替(ABAB)", 0.50, False,
            lambda seq, t, pos=p: (bool((_to_arr(seq)[t, pos] % 2) != (_to_arr(seq)[t - 1, pos] % 2)), 0.50),
            lambda seq, pos=p: (
                {"label": f"{POS_SHORT[pos]} ∈ {{0, 2, 4, 6, 8}}", "digits": [0, 2, 4, 6, 8], "p0": 0.50}
                if _to_arr(seq)[-1, pos] % 2 == 1
                else {"label": f"{POS_SHORT[pos]} ∈ {{1, 3, 5, 7, 9}}", "digits": [1, 3, 5, 7, 9], "p0": 0.50}
            ),
        ))

    # 3. Unordered front-4 rules
    for i, j in itertools.combinations(range(4), 2):
        def _eval_ucs(seq: Any, t: int, pi: int = i, pj: int = j) -> tuple[bool, float]:
            a = _to_arr(seq)
            target = (int(a[t - 1, pi]) + int(a[t - 1, pj])) % 10
            return bool(target in set(int(x) for x in a[t])), p_1d

        def _cand_ucs(seq: Any, pi: int = i, pj: int = j) -> dict[str, Any]:
            a = _to_arr(seq)
            target = (int(a[-1, pi]) + int(a[-1, pj])) % 10
            return {"label": f"前四含 {target}", "digits": [target], "p0": p_1d}

        rules.append(PatternRule(f"unord_cross_sum_i{i}_j{j}", "unord_cross_mod10", "unordered_front4",
                                 f"前四不定位含上期(pos{i}+pos{j})%10", p_1d, False, _eval_ucs, _cand_ucs))

    for p in range(4):
        def _eval_up(seq: Any, t: int, pos: int = p) -> tuple[bool, float]:
            a = _to_arr(seq)
            target = int(a[t - 1, pos])
            return bool(target in set(int(x) for x in a[t])), p_1d

        def _cand_up(seq: Any, pos: int = p) -> dict[str, Any]:
            target = int(_to_arr(seq)[-1, pos])
            return {"label": f"前四含 {target}", "digits": [target], "p0": p_1d}

        rules.append(PatternRule(f"unord_prev_pos{p}_in_next", "unord_prev_anchor", "unordered_front4",
                                 f"前四不定位含上期{POS_NAMES[p]}数字(独胆)", p_1d, False, _eval_up, _cand_up))

    for m, p_m, zh in [(2, p_2d, "前四不定位含上期前2独立码(双胆)"), (3, p_3d, "前四不定位含上期前3独立码(三胆)")]:
        def _eval_ua(seq: Any, t: int, mm: int = m, pm: float = p_m) -> tuple[bool, float]:
            a = _to_arr(seq)
            anc = _prev_k_anchor_digits(a[t - 1], mm)
            return bool(any(int(x) in anc for x in a[t])), pm

        def _cand_ua(seq: Any, mm: int = m, pm: float = p_m) -> dict[str, Any]:
            anc = sorted(_prev_k_anchor_digits(_to_arr(seq)[-1], mm))
            return {"label": f"前四含 {{{', '.join(map(str, anc))}}}", "digits": anc, "p0": pm}

        rules.append(PatternRule(f"unord_prev_{m}d_anchor", "unord_prev_anchor", "unordered_front4",
                                 zh, p_m, False, _eval_ua, _cand_ua))

    def _eval_prev_any(seq: Any, t: int) -> tuple[bool, float]:
        a = _to_arr(seq)
        s_prev = set(int(x) for x in a[t - 1])
        u = len(s_prev)
        p0_t = 1.0 - (1.0 - u / 10.0) ** 4
        return bool(any(int(x) in s_prev for x in a[t])), p0_t

    def _cand_prev_any(seq: Any) -> dict[str, Any]:
        s_prev = sorted(set(int(x) for x in _to_arr(seq)[-1]))
        u = len(s_prev)
        p0_t = 1.0 - (1.0 - u / 10.0) ** 4
        return {"label": f"前四含 {{{', '.join(map(str, s_prev))}}}", "digits": s_prev, "p0": p0_t}

    rules.append(PatternRule("unord_prev_any_in_next", "unord_prev_overlap", "unordered_front4",
                             "前四含上期任意重号(动态基准)", None, True, _eval_prev_any, _cand_prev_any))

    for k, p_k, zh in [(1, p_1d, "热1独胆"), (2, p_2d, "热2双胆"), (3, p_3d, "热3三胆")]:
        def _eval_uh(seq: Any, t: int, kk: int = k, pk: float = p_k) -> tuple[bool, float]:
            a = _to_arr(seq)
            picks = _hot_cold_top_k(a[t - HOT_COLD_LOOKBACK : t].ravel(), kk, t, 7, hot=True)
            return bool(any(int(x) in picks for x in a[t])), pk

        def _cand_uh(seq: Any, kk: int = k, pk: float = p_k) -> dict[str, Any]:
            a = _to_arr(seq)
            picks = sorted(_hot_cold_top_k(a[-HOT_COLD_LOOKBACK:].ravel(), kk, len(a), 7, hot=True))
            return {"label": f"前四含 {{{', '.join(map(str, picks))}}}", "digits": picks, "p0": pk}

        rules.append(PatternRule(f"unord_hot{k}_L30", "unord_rolling_hot", "unordered_front4",
                                 f"前四近30期{zh}(不定位)", p_k, False, _eval_uh, _cand_uh))

    for k, p_k, zh in [(1, p_1d, "冷1独胆"), (2, p_2d, "冷2双胆"), (3, p_3d, "冷3三胆")]:
        def _eval_uc(seq: Any, t: int, kk: int = k, pk: float = p_k) -> tuple[bool, float]:
            a = _to_arr(seq)
            picks = _hot_cold_top_k(a[t - HOT_COLD_LOOKBACK : t].ravel(), kk, t, 7, hot=False)
            return bool(any(int(x) in picks for x in a[t])), pk

        def _cand_uc(seq: Any, kk: int = k, pk: float = p_k) -> dict[str, Any]:
            a = _to_arr(seq)
            picks = sorted(_hot_cold_top_k(a[-HOT_COLD_LOOKBACK:].ravel(), kk, len(a), 7, hot=False))
            return {"label": f"前四含 {{{', '.join(map(str, picks))}}}", "digits": picks, "p0": pk}

        rules.append(PatternRule(f"unord_cold{k}_L30", "unord_rolling_cold", "unordered_front4",
                                 f"前四近30期{zh}(不定位)", p_k, False, _eval_uc, _cand_uc))

    rules.append(PatternRule(
        "unord_sum_odd", "unord_sum", "unordered_front4", "前四和值为奇数", 0.50, False,
        lambda seq, t: (bool(int(np.sum(_to_arr(seq)[t])) % 2 == 1), 0.50),
        lambda seq: {"label": "前四和值为奇数", "digits": [], "p0": 0.50},
    ))
    rules.append(PatternRule(
        "unord_sum_even", "unord_sum", "unordered_front4", "前四和值为偶数", 0.50, False,
        lambda seq, t: (bool(int(np.sum(_to_arr(seq)[t])) % 2 == 0), 0.50),
        lambda seq: {"label": "前四和值为偶数", "digits": [], "p0": 0.50},
    ))
    rules.append(PatternRule(
        "unord_sum_mid_12_24", "unord_sum", "unordered_front4", "前四和值中区[12..24]", 0.7310, False,
        lambda seq, t: (bool(12 <= int(np.sum(_to_arr(seq)[t])) <= 24), 0.7310),
        lambda seq: {"label": "前四和值 ∈ [12..24]", "digits": [], "p0": 0.7310},
    ))

    rules.append(PatternRule(
        "unord_span_narrow_0_4", "unord_span", "unordered_front4", "前四跨度偏窄[0..4]", 0.2470, False,
        lambda seq, t: (bool(int(np.max(_to_arr(seq)[t]) - np.min(_to_arr(seq)[t])) <= 4), 0.2470),
        lambda seq: {"label": "前四跨度 ∈ [0..4]", "digits": [], "p0": 0.2470},
    ))
    rules.append(PatternRule(
        "unord_span_mid_5_7", "unord_span", "unordered_front4", "前四跨度中区[5..7]", 0.5016, False,
        lambda seq, t: (bool(5 <= int(np.max(_to_arr(seq)[t]) - np.min(_to_arr(seq)[t])) <= 7), 0.5016),
        lambda seq: {"label": "前四跨度 ∈ [5..7]", "digits": [], "p0": 0.5016},
    ))
    rules.append(PatternRule(
        "unord_span_wide_8_9", "unord_span", "unordered_front4", "前四跨度偏宽[8..9]", 0.2514, False,
        lambda seq, t: (bool(int(np.max(_to_arr(seq)[t]) - np.min(_to_arr(seq)[t])) >= 8), 0.2514),
        lambda seq: {"label": "前四跨度 ∈ [8..9]", "digits": [], "p0": 0.2514},
    ))

    rules.append(PatternRule(
        "unord_all_unique", "unord_uniqueness", "unordered_front4", "前四四码全异(组24形态)", 0.5040, False,
        lambda seq, t: (bool(len(set(int(x) for x in _to_arr(seq)[t])) == 4), 0.5040),
        lambda seq: {"label": "前四四码全异(组24)", "digits": [], "p0": 0.5040},
    ))
    rules.append(PatternRule(
        "unord_has_repeat", "unord_uniqueness", "unordered_front4", "前四有重号(非组24形态)", 0.4960, False,
        lambda seq, t: (bool(len(set(int(x) for x in _to_arr(seq)[t])) < 4), 0.4960),
        lambda seq: {"label": "前四有重号(非组24)", "digits": [], "p0": 0.4960},
    ))

    return rules


def _compute_hit_matrix_vectorized(D: np.ndarray, rules: list[PatternRule]) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized hit matrix H (N, R) and prev_u (N,) matching PatternRule.eval_fn."""
    N = D.shape[0]
    R = len(rules)
    H = np.zeros((N, R), dtype=np.int8)

    D_prev = np.zeros_like(D)
    D_prev[1:] = D[:-1]

    digits_10 = np.arange(10, dtype=np.int32)
    t_idx = np.arange(N, dtype=np.int32)

    onehot = np.zeros((N, 4, 10), dtype=np.int32)
    onehot[np.arange(N)[:, None], np.arange(4)[None, :], D] = 1
    csum = np.cumsum(onehot, axis=0)

    pos_counts = np.zeros((N, 4, 10), dtype=np.int32)
    if N > HOT_COLD_LOOKBACK:
        pos_counts[HOT_COLD_LOOKBACK:] = csum[HOT_COLD_LOOKBACK - 1 : N - 1]
    if N > HOT_COLD_LOOKBACK + 1:
        pos_counts[HOT_COLD_LOOKBACK + 1 :] -= csum[: N - HOT_COLD_LOOKBACK - 1]

    pos_tie = (digits_10[None, None, :] - t_idx[:, None, None] - np.arange(4)[None, :, None]) % 10
    hot_order = np.argsort(-(pos_counts * 16 + pos_tie), axis=2, kind="mergesort")[:, :, :3]
    cold_order = np.argsort(-((-pos_counts) * 16 + pos_tie), axis=2, kind="mergesort")[:, :, :3]
    pos_hot3 = np.any(hot_order == D[:, :, None], axis=2)
    pos_cold3 = np.any(cold_order == D[:, :, None], axis=2)

    unord_counts = pos_counts.sum(axis=1)
    unord_tie = (digits_10[None, :] - t_idx[:, None] - 7) % 10
    uhot_order = np.argsort(-(unord_counts * 16 + unord_tie), axis=1, kind="mergesort")[:, :3]
    ucold_order = np.argsort(-((-unord_counts) * 16 + unord_tie), axis=1, kind="mergesort")[:, :3]
    unord_hot = np.zeros((N, 3), dtype=bool)
    unord_cold = np.zeros((N, 3), dtype=bool)
    for k in range(1, 4):
        unord_hot[:, k - 1] = np.any(D[:, :, None] == uhot_order[:, None, :k], axis=(1, 2))
        unord_cold[:, k - 1] = np.any(D[:, :, None] == ucold_order[:, None, :k], axis=(1, 2))

    # Fixed 2d/3d prev anchors
    cands = np.empty((N, 7), dtype=np.int32)
    cands[:, :4] = D_prev
    cands[:, 4] = (D_prev[:, 0] + 1) % 10
    cands[:, 5] = (D_prev[:, 0] + 3) % 10
    cands[:, 6] = (D_prev[:, 0] + 7) % 10
    sel = np.empty((N, 3), dtype=np.int32)
    sel[:, 0] = cands[:, 0]
    idx1 = np.argmax(cands[:, 1:] != sel[:, 0:1], axis=1) + 1
    sel[:, 1] = cands[np.arange(N), idx1]
    idx2 = np.argmax((cands[:, 1:] != sel[:, 0:1]) & (cands[:, 1:] != sel[:, 1:2]), axis=1) + 1
    sel[:, 2] = cands[np.arange(N), idx2]
    prev_2d_hit = np.any(D[:, :, None] == sel[:, None, :2], axis=(1, 2))
    prev_3d_hit = np.any(D[:, :, None] == sel[:, None, :3], axis=(1, 2))

    sorted_D = np.sort(D, axis=1)
    u_curr = 1 + np.sum(sorted_D[:, 1:] != sorted_D[:, :-1], axis=1)
    prev_u = np.ones(N, dtype=np.int32)
    prev_u[1:] = u_curr[:-1]

    sums = D.sum(axis=1)
    spans = D.max(axis=1) - D.min(axis=1)
    big = D >= 5
    big_prev = D_prev >= 5
    odd = (D % 2) == 1
    odd_prev = (D_prev % 2) == 1
    road = D % 3

    cols: list[np.ndarray] = []
    for p in range(4):
        cols.append(D[:, p] == D_prev[:, p])
    for p in range(4):
        diff = (D[:, p] - D_prev[:, p]) % 10
        cols.append((diff == 1) | (diff == 9))
    for p in range(4):
        diff = (D[:, p] - D_prev[:, p]) % 10
        cols.append((diff == 0) | (diff == 1) | (diff == 9))
    for p in range(1, 4):
        cols.append(D[:, p] == D_prev[:, p - 1])
    for p in range(0, 3):
        cols.append(D[:, p] == D_prev[:, p + 1])
    for p in range(4):
        cols.append(D[:, p] == (9 - D_prev[:, p]))
    for p in range(4):
        cols.append(D[:, p] == ((D_prev[:, p] + 5) % 10))
    for p in range(4):
        cols.append(pos_hot3[:, p])
    for p in range(4):
        cols.append(pos_cold3[:, p])
    for i, j in itertools.combinations(range(4), 2):
        target = (D_prev[:, i] + D_prev[:, j]) % 10
        for p in range(4):
            cols.append(D[:, p] == target)

    for p in range(4):
        cols.append(big[:, p])
        cols.append(~big[:, p])
    for p in range(4):
        cols.append(odd[:, p])
        cols.append(~odd[:, p])
    for p in range(4):
        cols.append(road[:, p] == 0)
        cols.append(road[:, p] == 1)
        cols.append(road[:, p] == 2)
    for p in range(4):
        cols.append(big[:, p] == big_prev[:, p])
        cols.append(big[:, p] != big_prev[:, p])
        cols.append(odd[:, p] == odd_prev[:, p])
        cols.append(odd[:, p] != odd_prev[:, p])

    for i, j in itertools.combinations(range(4), 2):
        target = (D_prev[:, i] + D_prev[:, j]) % 10
        cols.append(np.any(D == target[:, None], axis=1))
    for p in range(4):
        cols.append(np.any(D == D_prev[:, p : p + 1], axis=1))
    cols.append(prev_2d_hit)
    cols.append(prev_3d_hit)
    cols.append(np.any(D[:, :, None] == D_prev[:, None, :], axis=(1, 2)))

    for k in range(3):
        cols.append(unord_hot[:, k])
    for k in range(3):
        cols.append(unord_cold[:, k])

    cols.append((sums % 2) == 1)
    cols.append((sums % 2) == 0)
    cols.append((sums >= 12) & (sums <= 24))
    cols.append(spans <= 4)
    cols.append((spans >= 5) & (spans <= 7))
    cols.append(spans >= 8)
    cols.append(u_curr == 4)
    cols.append(u_curr < 4)

    assert len(cols) == R
    for r_idx, col in enumerate(cols):
        H[:, r_idx] = col.astype(np.int8)
    H[:HOT_COLD_LOOKBACK, :] = 0
    return H, prev_u


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        running_min = min(running_min, float(pvals[idx]) * m / (rank + 1))
        adj[idx] = min(1.0, running_min)
    return adj


def _wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(float(max(0.0, center - half)), 4), round(float(min(1.0, center + half)), 4)]


def _build_prev_any_markov_tables() -> tuple[dict[int, dict[int, float]], dict[int, float]]:
    stirling_4 = {1: 1, 2: 7, 3: 6, 4: 1}
    T_miss = np.zeros((4, 4), dtype=np.float64)
    T_total = np.zeros((4, 4), dtype=np.float64)
    p_v = np.array([math.perm(10, v) * stirling_4[v] / 10000.0 for v in range(1, 5)], dtype=np.float64)
    for u in range(1, 5):
        T_total[u - 1, :] = p_v
        rem = 10 - u
        for v in range(1, 5):
            if v <= rem:
                T_miss[u - 1, v - 1] = math.perm(rem, v) * stirling_4[v] / 10000.0
    T_hit = T_total - T_miss

    p_H_by_u: dict[int, dict[int, float]] = {}
    for Hz in VALID_HORIZONS:
        MH = np.linalg.matrix_power(T_miss, Hz)
        p_H_by_u[Hz] = {u: float(1.0 - MH[u - 1].sum()) for u in range(1, 5)}

    p_ge2_of_5_by_u: dict[int, float] = {}
    for u in range(1, 5):
        state = np.zeros((6, 4), dtype=np.float64)
        state[0, u - 1] = 1.0
        for _ in range(5):
            nxt = np.zeros((6, 4), dtype=np.float64)
            for c in range(6):
                nxt[c] += state[c] @ T_miss
                if c + 1 <= 5:
                    nxt[c + 1] += state[c] @ T_hit
            state = nxt
        p_ge2_of_5_by_u[u] = float(state.sum(axis=1)[2:].sum())
    return p_H_by_u, p_ge2_of_5_by_u


_PREV_ANY_P_H, _PREV_ANY_GE2_OF_5 = _build_prev_any_markov_tables()


def _score_window_slice(
    H: np.ndarray,
    prev_u: np.ndarray,
    rules: list[PatternRule],
    W: int,
    t_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal scoring at draw indices t_indices (each t >= HOT_COLD_LOOKBACK + W).

    Uses strictly H[t-W : t] to score draw t.
    Returns (hits_k, p_vals, excess_lift, ewma_lift, p0_next), each shape (len(t_indices), R).
    """
    R = len(rules)
    M = len(t_indices)
    p_by_u = np.array([0.0, 1.0 - 0.9 ** 4, 1.0 - 0.8 ** 4, 1.0 - 0.7 ** 4, 1.0 - 0.6 ** 4], dtype=np.float64)

    csum = np.cumsum(H, axis=0, dtype=np.int32)
    hits_k = csum[t_indices - 1] - csum[t_indices - W - 1]  # (M, R)

    p_vals = np.ones((M, R), dtype=np.float64)
    p0_next = np.empty((M, R), dtype=np.float64)
    p0_win_mean = np.empty((M, R), dtype=np.float64)
    ewma_lift = np.empty((M, R), dtype=np.float64)

    ages = np.arange(W, dtype=np.float64)
    weights = 2.0 ** (-ages / EWMA_TAU)
    weights /= np.sum(weights)  # age 0 = t - 1

    k_grid = np.arange(W + 1)
    sf_cache: dict[float, np.ndarray] = {}

    p_seq_dyn = p_by_u[prev_u]
    p_dyn_csum = np.cumsum(p_seq_dyn, dtype=np.float64)

    for r_idx, rule in enumerate(rules):
        if not rule.is_dynamic_p0:
            assert rule.base_p0 is not None
            p0 = float(rule.base_p0)
            if p0 not in sf_cache:
                arr = np.ones(W + 1, dtype=np.float64)
                arr[1:] = binom.sf(k_grid[1:] - 1, W, p0)
                sf_cache[p0] = arr
            p_vals[:, r_idx] = sf_cache[p0][hits_k[:, r_idx]]
            p0_next[:, r_idx] = p0
            p0_win_mean[:, r_idx] = p0
        else:
            p0_next[:, r_idx] = p_seq_dyn[t_indices]
            p0_win_mean[:, r_idx] = (p_dyn_csum[t_indices - 1] - p_dyn_csum[t_indices - W - 1]) / float(W)
            dp = np.zeros((M, W + 1), dtype=np.float64)
            dp[:, 0] = 1.0
            for offset in range(W):
                p_col = p_seq_dyn[t_indices - W + offset]
                q_col = 1.0 - p_col
                dp[:, 1 : offset + 2] = dp[:, 1 : offset + 2] * q_col[:, None] + dp[:, : offset + 1] * p_col[:, None]
                dp[:, 0] *= q_col
            sf_dp = np.cumsum(dp[:, ::-1], axis=1)[:, ::-1]
            p_vals[:, r_idx] = sf_dp[np.arange(M), hits_k[:, r_idx]]

    # Vectorized EWMA lift over [t-1, t-2, ..., t-W]
    for m_idx, t_abs in enumerate(t_indices):
        win_h = H[t_abs - 1 : t_abs - W - 1 : -1, :].astype(np.float64) if t_abs - W - 1 >= 0 else H[t_abs - 1 :: -1, :][:W].astype(np.float64)
        # Note: t_abs >= HOT_COLD_LOOKBACK + W >= 40 so t_abs - W - 1 >= 29 >= 0 always!
        p0_win_mat = np.empty((W, R), dtype=np.float64)
        for r_idx, rule in enumerate(rules):
            if not rule.is_dynamic_p0:
                p0_win_mat[:, r_idx] = float(rule.base_p0)
            else:
                p0_win_mat[:, r_idx] = p_seq_dyn[t_abs - 1 : t_abs - W - 1 : -1]
        ewma_lift[m_idx] = weights @ (win_h - p0_win_mat)

    excess_lift = hits_k / float(W) - p0_win_mean
    return hits_k, p_vals, excess_lift, ewma_lift, p0_next


def _compute_miss_streak(hit_col: np.ndarray, start_idx: int) -> int:
    streak = 0
    for idx in range(len(hit_col) - 1, start_idx - 1, -1):
        if hit_col[idx] == 0:
            streak += 1
        else:
            break
    return streak


def _determine_lifecycle_state(
    binomial_p: float,
    p0: float,
    current_miss_streak: int,
    recent5_rate: float,
) -> LifecycleState:
    p90_thresh = max(3, math.ceil(math.log(0.10) / math.log(1.0 - p0)))
    decay_thresh = max(2, math.ceil(0.35 * p90_thresh))
    if binomial_p >= 0.20:
        return "EXPIRED" if current_miss_streak >= p90_thresh else "DORMANT"
    if current_miss_streak >= p90_thresh:
        return "EXPIRED"
    if binomial_p < 0.05:
        if current_miss_streak >= decay_thresh or recent5_rate < p0:
            return "DECAY_WARNING"
        return "ACTIVE"
    # 0.05 <= binomial_p < 0.20
    if current_miss_streak >= decay_thresh or recent5_rate < p0:
        return "EXPIRED"
    return "DECAY_WARNING"


def _target_issue_hint(issue: str) -> str:
    if issue.isdigit():
        return f"{int(issue) + 1:0{len(issue)}d}"
    return f"{issue}+1"


def _evaluate_gate(
    D: np.ndarray,
    H_aug: np.ndarray,
    prev_u_aug: np.ndarray,
    rules: list[PatternRule],
    window: int,
    p_vals_cur: np.ndarray,
    fdr_cur: np.ndarray,
) -> dict[str, Any]:
    N = D.shape[0]
    n_raw_005 = int(np.sum(p_vals_cur < 0.05))
    n_raw_001 = int(np.sum(p_vals_cur < 0.01))
    n_fdr_010 = int(np.sum(fdr_cur < 0.10))
    n_fdr_020 = int(np.sum(fdr_cur < 0.20))
    min_raw_p = float(np.min(p_vals_cur))
    min_fdr_q = float(np.min(fdr_cur))

    # Check GREEN criteria: FDR < 0.10, dual-window W15 & W20 p < 0.01, and historical OOS superiority
    can_green = False
    if n_fdr_010 > 0:
        _, p_w15, _, _, _ = _score_window_slice(H_aug, prev_u_aug, rules, 15, np.array([N], dtype=np.int32))
        _, p_w20, _, _, _ = _score_window_slice(H_aug, prev_u_aug, rules, 20, np.array([N], dtype=np.int32))
        bench = FAMILY_HISTORICAL_OOS_BENCHMARK.get(window, FAMILY_HISTORICAL_OOS_BENCHMARK[20])
        for r_idx, rule in enumerate(rules):
            if fdr_cur[r_idx] < 0.10 and max(float(p_w15[0, r_idx]), float(p_w20[0, r_idx])) < 0.01:
                fam_b = bench.get(rule.family)
                if fam_b and fam_b["n_selected"] >= 30:
                    oos_r = fam_b["oos_hit_rate"]
                    exp_p0 = fam_b["expected_p0"]
                    n_sel = fam_b["n_selected"]
                    se = math.sqrt(exp_p0 * (1.0 - exp_p0) / n_sel)
                    if se > 0 and (oos_r - exp_p0) / se >= 1.96:
                        can_green = True
                        break

    if can_green:
        status = "GREEN"
        can_rec = True
        headline = "存在通过多重检验校正且历史样本外一致占优的显著规律，可参考跟踪"
        reason = (
            f"近 {window} 期 {len(rules)} 条规则中有 {n_fdr_010} 条通过 BH-FDR<0.10 且跨 W15/W20 双窗口 p<0.01，"
            f"最小 BH-FDR q={min_fdr_q:.4f}。"
        )
    elif n_raw_005 > 0:
        status = "AMBER"
        can_rec = False
        headline = "近期无通过多重检验校正的显著规律，建议观望"
        reason = (
            f"近 {window} 期 {len(rules)} 条规则中仅 {n_raw_005} 条原始 p<0.05（{n_raw_001} 条 p<0.01），"
            f"最小 BH-FDR q={min_fdr_q:.4f} (>=0.10)，属正常随机波动簇聚。"
        )
    else:
        status = "RED"
        can_rec = False
        headline = "近期无显著规律，建议观望"
        reason = f"近 {window} 期 {len(rules)} 条规则均未达到原始 p<0.05（最小原始 p={min_raw_p:.4f}）。"

    return {
        "status": status,
        "can_recommend": can_rec,
        "headline": headline,
        "reason": reason,
        "n_rules_total": len(rules),
        "n_raw_p_lt_005": n_raw_005,
        "n_raw_p_lt_001": n_raw_001,
        "n_fdr_lt_010": n_fdr_010,
        "n_fdr_lt_020": n_fdr_020,
        "min_raw_p": round(min_raw_p, 6),
        "min_bh_fdr_q": round(min_fdr_q, 6),
    }


def _run_recent_backtest(
    H: np.ndarray,
    prev_u: np.ndarray,
    rules: list[PatternRule],
    window: int,
    horizon: int,
    backtest_draws: int,
) -> dict[str, Any]:
    N, R = H.shape
    min_start = max(60, HOT_COLD_LOOKBACK + window)
    avail = N - min_start
    eval_draws = min(backtest_draws, avail)
    if eval_draws <= 0:
        return {
            "eval_draws": 0,
            "top1_apparent_hit_rate": None,
            "top1_oos_h1_rate": None,
            "top1_oos_h1_baseline": None,
            "top1_oos_h1_wilson_ci": [0.0, 0.0],
            "top1_oos_h1_pvalue": None,
            "horizon_at_least_1_rate": None,
            "horizon_at_least_1_baseline": None,
        }

    t_indices = np.arange(N - eval_draws, N, dtype=np.int32)
    hits_k, p_vals, excess_lift, ewma_lift, p0_next = _score_window_slice(H, prev_u, rules, window, t_indices)

    top1_idx = np.empty(eval_draws, dtype=np.int32)
    for m in range(eval_draws):
        best = min(
            range(R),
            key=lambda r: (float(p_vals[m, r]), -float(ewma_lift[m, r]), -float(excess_lift[m, r]), r),
        )
        top1_idx[m] = best

    m_grid = np.arange(eval_draws)
    app_rates = hits_k[m_grid, top1_idx] / float(window)
    oos_hits = H[t_indices, top1_idx].astype(np.float64)
    oos_base = p0_next[m_grid, top1_idx]

    s_obs = float(np.sum(oos_hits))
    s_exp = float(np.sum(oos_base))
    var = float(np.sum(oos_base * (1.0 - oos_base)))
    z = (s_obs - s_exp) / math.sqrt(var) if var > 0 else 0.0
    p_two = float(2.0 * norm.sf(abs(z)))

    # Non-overlapping stride=horizon blocks within [N - eval_draws .. N - 1]
    blk_starts = np.arange(0, eval_draws - horizon + 1, horizon)
    if len(blk_starts) > 0:
        cov_obs = np.empty(len(blk_starts), dtype=np.float64)
        cov_exp = np.empty(len(blk_starts), dtype=np.float64)
        for bi, m_idx in enumerate(blk_starts):
            r_i = int(top1_idx[m_idx])
            t_abs = int(t_indices[m_idx])
            cov_obs[bi] = 1.0 if np.sum(H[t_abs : t_abs + horizon, r_i]) >= 1 else 0.0
            rule = rules[r_i]
            if rule.is_dynamic_p0:
                cov_exp[bi] = _PREV_ANY_P_H[horizon][int(prev_u[t_abs])]
            else:
                p0 = float(rule.base_p0)
                cov_exp[bi] = 1.0 - (1.0 - p0) ** horizon
        hz_rate = round(float(np.mean(cov_obs)), 4)
        hz_base = round(float(np.mean(cov_exp)), 4)
    else:
        hz_rate = None
        hz_base = None

    return {
        "eval_draws": int(eval_draws),
        "top1_apparent_hit_rate": round(float(np.mean(app_rates)), 4),
        "top1_oos_h1_rate": round(s_obs / eval_draws, 4),
        "top1_oos_h1_baseline": round(s_exp / eval_draws, 4),
        "top1_oos_h1_wilson_ci": _wilson_ci(s_obs, eval_draws),
        "top1_oos_h1_pvalue": round(p_two, 4),
        "horizon_at_least_1_rate": hz_rate,
        "horizon_at_least_1_baseline": hz_base,
    }


def evaluate_recent_patterns(
    window: int = 20,
    horizon: int = 3,
    use_full_cache: bool = True,
    include_oos_backtest: bool = True,
    backtest_draws: int = 200,
    top_k: int = 10,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """执行近期规律扫描、FDR 校正、多期覆盖测算、生命周期状态判定与门控输出。"""
    t0 = time.time()
    if window not in VALID_WINDOWS:
        raise ValueError(f"window 必须属于 {VALID_WINDOWS}，收到 {window!r}")
    if horizon not in VALID_HORIZONS:
        raise ValueError(f"horizon 必须属于 {VALID_HORIZONS}，收到 {horizon!r}")
    if not (1 <= top_k <= 129):
        raise ValueError(f"top_k 必须在 1..129 之间，收到 {top_k!r}")
    if backtest_draws < 1:
        raise ValueError(f"backtest_draws 必须 >= 1，收到 {backtest_draws!r}")

    records, data_meta = load_merged_chronological_records(
        use_full_cache=use_full_cache,
        refresh_online=False,
        out_dir=out_dir,
    )
    N = len(records)
    if N < HOT_COLD_LOOKBACK + window:
        raise RuntimeError(f"可用期数 {N} 不足以计算热冷基准(30) + 窗口({window})。")

    D = np.array([r.digits for r in records], dtype=np.int32)
    rules = build_default_rule_catalog()
    R = len(rules)

    H, prev_u = _compute_hit_matrix_vectorized(D, rules)

    # Augment by 1 row at index N to score window [N-W .. N-1] for predicting next draw N
    H_aug = np.vstack([H, np.zeros((1, R), dtype=np.int8)])
    u_last = len(set(int(x) for x in D[-1]))
    prev_u_aug = np.append(prev_u, u_last)

    hits_k_arr, p_vals_arr, lift_arr, ewma_arr, p0_next_arr = _score_window_slice(
        H_aug, prev_u_aug, rules, window, np.array([N], dtype=np.int32)
    )
    k_cur = hits_k_arr[0]
    p_cur = p_vals_arr[0]
    lift_cur = lift_arr[0]
    ewma_cur = ewma_arr[0]
    p0_cur = p0_next_arr[0]
    fdr_cur = _bh_fdr(p_cur)

    gate = _evaluate_gate(D, H_aug, prev_u_aug, rules, window, p_cur, fdr_cur)

    order = sorted(
        range(R),
        key=lambda i: (float(p_cur[i]), -float(ewma_cur[i]), -float(lift_cur[i]), i),
    )

    fam_bench = FAMILY_HISTORICAL_OOS_BENCHMARK.get(window, FAMILY_HISTORICAL_OOS_BENCHMARK[20])
    active_rules: list[dict[str, Any]] = []
    for rank, r_idx in enumerate(order[:top_k], start=1):
        rule = rules[r_idx]
        p0_val = float(p0_cur[r_idx])
        p_val = float(p_cur[r_idx])
        q_val = float(fdr_cur[r_idx])
        k_val = int(k_cur[r_idx])
        miss_streak = _compute_miss_streak(H[:, r_idx], HOT_COLD_LOOKBACK)
        recent5_rate = float(np.mean(H[max(HOT_COLD_LOOKBACK, N - 5) : N, r_idx]))
        lifecycle = _determine_lifecycle_state(p_val, p0_val, miss_streak, recent5_rate)

        if rule.is_dynamic_p0:
            p_h_base = _PREV_ANY_P_H[horizon][u_last]
            p_2of5_base = _PREV_ANY_GE2_OF_5[u_last]
        else:
            p_h_base = 1.0 - (1.0 - p0_val) ** horizon
            p_2of5_base = float(binom.sf(1, 5, p0_val))

        theo_mean_miss = (1.0 - p0_val) / p0_val
        theo_p95_miss = max(1, math.ceil(math.log(0.05) / math.log(1.0 - p0_val) - 1.0))

        fb = fam_bench.get(rule.family, {"n_selected": 0, "oos_hit_rate": p0_val, "expected_p0": p0_val})
        oos_rate = float(fb["oos_hit_rate"])
        exp_p0 = float(fb["expected_p0"])
        oos_diff = oos_rate - exp_p0
        if fb["n_selected"] < 20:
            verdict = "历史Top-1入选样本较少，样本外参照理论随机基准"
        elif abs(oos_diff) <= 0.015:
            verdict = "样本外延续率与随机基准持平"
        elif oos_diff > 0.015:
            verdict = "样本外微幅正偏离但未过多重检验校正，仍应视为随机基准"
        else:
            verdict = "样本外延续率略低于随机基准（显著回归均值）"

        next_cand = rule.next_candidates_fn(D)
        active_rules.append({
            "rank": rank,
            "rule_id": rule.rule_id,
            "family": rule.family,
            "scope": rule.scope,
            "desc_zh": rule.desc_zh,
            "lifecycle_state": lifecycle,
            "recent_hits": k_val,
            "window": window,
            "recent_hit_ratio": round(k_val / float(window), 4),
            "exact_p0": round(p0_val, 4),
            "excess_lift": round(float(lift_cur[r_idx]), 4),
            "ewma_lift": round(float(ewma_cur[r_idx]), 4),
            "binomial_p": round(p_val, 6),
            "bh_fdr_q": round(q_val, 4),
            "next_candidates": {
                "label": next_cand["label"],
                "digits": next_cand["digits"],
            },
            "multi_horizon": {
                "horizon": horizon,
                "p_hit_at_least_1_base": round(p_h_base, 4),
                "p_ge_2_of_5_base": round(p_2of5_base, 4),
                "current_miss_streak": int(miss_streak),
                "theo_mean_miss": round(theo_mean_miss, 2),
                "theo_p95_miss": int(theo_p95_miss),
            },
            "honest_guardrail": {
                "family_oos_when_top1_rate": round(oos_rate, 4),
                "family_oos_expected_p0": round(exp_p0, 4),
                "family_oos_n_selected": int(fb["n_selected"]),
                "rule_full_7807_rate": round(RULE_FULL_7807_RATE.get(rule.rule_id, p0_val), 4),
                "verdict": verdict,
            },
        })

    backtest_summary = (
        _run_recent_backtest(H, prev_u, rules, window, horizon, backtest_draws)
        if include_oos_backtest
        else None
    )

    latest = records[-1]
    return {
        "as_of_issue": latest.issue,
        "as_of_opentime": latest.opentime,
        "as_of_digits": list(latest.digits),
        "target_issue_hint": _target_issue_hint(latest.issue),
        "total_draws": N,
        "window": window,
        "window_issues": [records[N - window].issue, latest.issue],
        "horizon": horizon,
        "data_source": data_meta["data_source"],
        "fallback": data_meta["fallback"],
        "warning": data_meta["warning"],
        "elapsed_seconds": round(time.time() - t0, 4),
        "abstention_gate": gate,
        "active_rules": active_rules,
        "recent_backtest_summary": backtest_summary,
        "honest_note": "经 7,807 期历史因果回测与置换检验验证，近期软规律属于历史描述性统计偏离，不代表下一期实际胜率提升。",
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PL5 前四位近期软规律雷达引擎")
    parser.add_argument("--json", action="store_true", help="输出纯净 JSON 到标准输出")
    parser.add_argument("--window", type=int, default=20, choices=VALID_WINDOWS, help="滑动窗口期数")
    parser.add_argument("--horizon", type=int, default=3, choices=VALID_HORIZONS, help="多期跟踪周期")
    parser.add_argument("--top-k", type=int, default=10, help="返回排名靠前规则数量")
    parser.add_argument("--backtest-draws", type=int, default=200, help="近期滚动回测期数")
    parser.add_argument("--no-full-cache", action="store_true", help="仅使用本地 90 期缓存")
    parser.add_argument("--no-backtest", action="store_true", help="跳过近期滚动回测（极速模式）")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = evaluate_recent_patterns(
        window=args.window,
        horizon=args.horizon,
        use_full_cache=not args.no_full_cache,
        include_oos_backtest=not args.no_backtest,
        backtest_draws=args.backtest_draws,
        top_k=args.top_k,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        gate = result["abstention_gate"]
        print(
            f"[PatternRadar] as_of={result['as_of_issue']} ({result['as_of_digits']}) "
            f"W={result['window']} H={result['horizon']} draws={result['total_draws']} "
            f"gate={gate['status']} ({gate['headline']}) [{result['elapsed_seconds']}s]"
        )
        for item in result["active_rules"]:
            print(
                f"  #{item['rank']:2d} {item['rule_id']:24s} {item['recent_hits']}/{item['window']} "
                f"p={item['binomial_p']:.4f} q={item['bh_fdr_q']:.3f} "
                f"[{item['lifecycle_state']}] {item['next_candidates']['label']} "
                f"| OOS={item['honest_guardrail']['family_oos_when_top1_rate']:.4f}"
            )


if __name__ == "__main__":
    main()
