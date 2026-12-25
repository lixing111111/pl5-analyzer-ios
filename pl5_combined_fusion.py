#!/usr/bin/env python3
"""PL5 Front-4 Full-Stack Combined Fusion Engine (Production).

Unifies the 5 causal probability pillars (ML_Stat, RecentRuleVote, EWMA_Recency,
Omission_Cold, UniformPrior), online Discounted Hedge meta-combining
(gamma in {0.95, 0.99, 1.0}), multi-pillar consensus & variable-size
intersection with exact per-draw analytical baselines, 3-tier abstention gate
(GREEN / AMBER / RED), recent walk-forward backtest, and baked-in 7,807-draw
ablation ground truth.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logit
from scipy.stats import binomtest, ttest_1samp

import pl5_recent_patterns as rp

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["PL5_DATA_DIR"]).resolve() if os.environ.get("PL5_DATA_DIR") else BASE_DIR

VALID_WINDOWS = rp.VALID_WINDOWS  # (10, 15, 20, 30)
VALID_HORIZONS = rp.VALID_HORIZONS  # (1, 2, 3, 5)
VALID_GAMMAS = (0.95, 0.99, 1.0)
MIN_BACKTEST_DRAWS = 50
MAX_BACKTEST_DRAWS = 500

POS_LOGLOSS_UNIFORM = float(math.log(10.0))  # 2.302585092994046
UNORD_BASE_RATE = 1.0 - 0.9 ** 4            # 0.3439
UNORD_TOP4_BASE = 1.0 - 0.6 ** 4            # 0.8704
UNORD_BCE_UNIFORM = float(
    -(
        UNORD_BASE_RATE * math.log(UNORD_BASE_RATE)
        + (1.0 - UNORD_BASE_RATE) * math.log(1.0 - UNORD_BASE_RATE)
    )
)

PILLAR_KEYS = ("ML_Stat", "RecentRuleVote", "EWMA_Recency", "Omission_Cold", "UniformPrior")
NON_UNIFORM_PILLARS = ("ml_stat", "recent_rule", "ewma", "omission")
EWMA_TAU = 20.0

HISTORICAL_7807_ABLATION: dict[str, Any] = {
    "source": "combined_fusion_research/VERIFICATION_REPORT.md",
    "total_draws_studied": 7807,
    "issue_range": "04001-26334",
    "holdout_draws": 1562,
    "holdout_range": "22178-26334",
    "statistical_hygiene": {
        "voting_gating_tests": 274,
        "stacking_ml_tests": 808,
        "holm_significant_vs_uniform": 0,
        "bh_fdr_significant_vs_uniform": 0,
        "split_half_replicated": 0,
    },
    "benchmarks": [
        {
            "category": "理论均匀基准",
            "model": "UniformPrior",
            "eval_draws": 7307,
            "pos_logloss": 2.302585,
            "pos_top1": 0.0993,
            "unord_bce": 0.643131,
            "unord_top1": 0.3424,
            "verdict": "零偏差理论基线 (pos_LL=2.302585, unord_BCE理论=0.643588)",
        },
        {
            "category": "单柱模型(ML/统计)",
            "model": "DirichletFreq_200",
            "eval_draws": 7307,
            "pos_logloss": 2.304146,
            "pos_top1": 0.1034,
            "unord_bce": 0.643196,
            "unord_top1": 0.3603,
            "verdict": "0/8 单柱优于均匀 LogLoss (p_better=1.0)",
        },
        {
            "category": "多规则投票",
            "model": "W30__top10__uniform_vote",
            "eval_draws": 7707,
            "pos_logloss": 2.304977,
            "pos_top1": 0.0996,
            "unord_bce": 0.643487,
            "unord_top1": 0.3529,
            "verdict": "0/64 规则投票优于均匀 LogLoss",
        },
        {
            "category": "多柱共振门控",
            "model": "pos_consensus_ml_eq_rule_top1 (trig=9.61%)",
            "eval_draws": 7707,
            "pos_logloss": None,
            "pos_top1": 0.0999,
            "unord_bce": None,
            "unord_top1": None,
            "verdict": "定位共振不提升命中率 (0.0999 vs 0.1000, p=0.990, B=120置换p=0.612)",
        },
        {
            "category": "多柱共识(不定位)",
            "model": "unord_consensus_top1_ge2_of_4 (trig=52.30%)",
            "eval_draws": 7707,
            "pos_logloss": None,
            "pos_top1": None,
            "unord_bce": None,
            "unord_top1": 0.3689,
            "verdict": "未过Holm/BH-FDR (q=0.2293)；集中于数字4(47.1%)，ge3_of_4跌回0.3396",
        },
        {
            "category": "概率空间堆叠",
            "model": "DiscountedHedge_gamma_1.0 (8柱)",
            "eval_draws": 7307,
            "pos_logloss": 2.302567,
            "pos_top1": 0.1009,
            "unord_bce": 0.643084,
            "unord_top1": 0.3554,
            "verdict": "自动把92.93%权重收敛至UniformPrior；留出集LL=2.302585 (p=0.959)",
        },
        {
            "category": "概率堆叠消融",
            "model": "ConvexStacking_Shrunk (ALL_Combined)",
            "eval_draws": 7307,
            "pos_logloss": 2.302756,
            "pos_top1": 0.1019,
            "unord_bce": 0.643080,
            "unord_top1": 0.3445,
            "verdict": "较Rules_only/ML_only无显著增益 (p=0.243 / 0.423)",
        },
        {
            "category": "全特征融合(留出集)",
            "model": "Classical_Only__ShrunkEnsemble",
            "eval_draws": 1562,
            "pos_logloss": 2.302530,
            "pos_top1": 0.1002,
            "unord_bce": 0.642634,
            "unord_top1": 0.3515,
            "verdict": "留出集最优LL，与均匀基准无显著差异 (p_better=0.382)",
        },
        {
            "category": "全特征融合(留出集)",
            "model": "GrandCombined__ShrunkEnsemble",
            "eval_draws": 1562,
            "pos_logloss": 2.302608,
            "pos_top1": 0.1010,
            "unord_bce": 0.642582,
            "unord_top1": 0.3707,
            "verdict": "特征扩张(39->157)导致未收缩LL单调恶化，98%收缩至均匀止损",
        },
    ],
}


# =============================================================================
# Parameter Validation & Deterministic Unbiased Tie-Breaking
# =============================================================================

def _validate_params(window: Any, horizon: Any, gamma: Any, backtest_draws: Any) -> tuple[int, int, float, int]:
    if isinstance(window, bool) or not isinstance(window, int) or window not in VALID_WINDOWS:
        raise ValueError(f"window 必须属于 {VALID_WINDOWS}，收到 {window!r}")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon not in VALID_HORIZONS:
        raise ValueError(f"horizon 必须属于 {VALID_HORIZONS}，收到 {horizon!r}")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise ValueError(f"gamma 必须属于 {VALID_GAMMAS}，收到 {gamma!r}")
    g_matches = [g for g in VALID_GAMMAS if abs(float(gamma) - g) <= 1e-9]
    if not g_matches:
        raise ValueError(f"gamma 必须属于 {VALID_GAMMAS}，收到 {gamma!r}")
    if isinstance(backtest_draws, bool) or not isinstance(backtest_draws, int) or not (MIN_BACKTEST_DRAWS <= backtest_draws <= MAX_BACKTEST_DRAWS):
        raise ValueError(f"backtest_draws 必须在 {MIN_BACKTEST_DRAWS}..{MAX_BACKTEST_DRAWS} 之间，收到 {backtest_draws!r}")
    return int(window), int(horizon), float(g_matches[0]), int(backtest_draws)


def _rank_top_k_cyclic(probs_1d: np.ndarray, k: int, t_step: int, salt: int) -> list[int]:
    """Deterministic unbiased cyclic tie-breaking (matching pl5_recent_patterns._hot_cold_top_k)."""
    digits_10 = np.arange(10, dtype=np.float64)
    tie = ((digits_10 - t_step - salt) % 10) * 1e-13
    order = np.argsort(-(probs_1d + tie), kind="mergesort")[:k]
    return [int(x) for x in order]


def _rank_matrix_cyclic(probs_mat: np.ndarray, t_indices: np.ndarray, salt: int) -> np.ndarray:
    """Vectorized unbiased cyclic tie-breaking for (M, 10) probabilities."""
    digits_10 = np.arange(10, dtype=np.float64)[None, :]
    tie = ((digits_10 - t_indices[:, None] - salt) % 10) * 1e-13
    return np.argsort(-(probs_mat + tie), axis=1, kind="mergesort")


# =============================================================================
# Vectorized Rule Candidates & Fast Causal 5 Pillars
# =============================================================================

def _compute_rule_candidates_vectorized(
    D_aug: np.ndarray,
    rules: list[rp.PatternRule],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized strictly causal candidate digit masks for t in 0..N (N+1 rows).

    Row t depends strictly on D_aug[:t] (rows 0..t-1), so row N depends on all
    historical draws 0..N-1.
    """
    M = D_aug.shape[0]
    R = len(rules)
    C_mask = np.zeros((M, R, 10), dtype=np.float64)

    D_prev = np.zeros_like(D_aug)
    D_prev[1:] = D_aug[:-1]

    digits_10 = np.arange(10, dtype=np.int32)
    t_idx = np.arange(M, dtype=np.int32)
    rows_n = np.arange(M)

    onehot = np.zeros((M, 4, 10), dtype=np.int32)
    onehot[rows_n[:, None], np.arange(4)[None, :], D_aug] = 1
    csum = np.cumsum(onehot, axis=0)

    L = rp.HOT_COLD_LOOKBACK
    pos_counts = np.zeros((M, 4, 10), dtype=np.int32)
    if M > L:
        pos_counts[L:] = csum[L - 1 : M - 1]
    if M > L + 1:
        pos_counts[L + 1 :] -= csum[: M - L - 1]

    pos_tie = (digits_10[None, None, :] - t_idx[:, None, None] - np.arange(4)[None, :, None]) % 10
    hot_order = np.argsort(-(pos_counts * 16 + pos_tie), axis=2, kind="mergesort")[:, :, :3]
    cold_order = np.argsort(-((-pos_counts) * 16 + pos_tie), axis=2, kind="mergesort")[:, :, :3]

    unord_counts = pos_counts.sum(axis=1)
    unord_tie = (digits_10[None, :] - t_idx[:, None] - 7) % 10
    uhot_order = np.argsort(-(unord_counts * 16 + unord_tie), axis=1, kind="mergesort")[:, :3]
    ucold_order = np.argsort(-((-unord_counts) * 16 + unord_tie), axis=1, kind="mergesort")[:, :3]

    cands = np.empty((M, 7), dtype=np.int32)
    cands[:, :4] = D_prev
    cands[:, 4] = (D_prev[:, 0] + 1) % 10
    cands[:, 5] = (D_prev[:, 0] + 3) % 10
    cands[:, 6] = (D_prev[:, 0] + 7) % 10
    sel = np.empty((M, 3), dtype=np.int32)
    sel[:, 0] = cands[:, 0]
    idx1 = np.argmax(cands[:, 1:] != sel[:, 0:1], axis=1) + 1
    sel[:, 1] = cands[rows_n, idx1]
    idx2 = np.argmax((cands[:, 1:] != sel[:, 0:1]) & (cands[:, 1:] != sel[:, 1:2]), axis=1) + 1
    sel[:, 2] = cands[rows_n, idx2]

    rule_idx_by_id = {r.rule_id: i for i, r in enumerate(rules)}

    for p in range(4):
        dp = D_prev[:, p]
        C_mask[rows_n, rule_idx_by_id[f"pos_repeat_prev_p{p}"], dp] = 1.0
        C_mask[rows_n, rule_idx_by_id[f"pos_adjacent_p{p}"], (dp - 1) % 10] = 1.0
        C_mask[rows_n, rule_idx_by_id[f"pos_adjacent_p{p}"], (dp + 1) % 10] = 1.0
        for off in (-1, 0, 1):
            C_mask[rows_n, rule_idx_by_id[f"pos_repeat_or_adj_p{p}"], (dp + off) % 10] = 1.0
        C_mask[rows_n, rule_idx_by_id[f"pos_complement9_p{p}"], 9 - dp] = 1.0
        C_mask[rows_n, rule_idx_by_id[f"pos_mirror5_p{p}"], (dp + 5) % 10] = 1.0
        for j in range(3):
            C_mask[rows_n, rule_idx_by_id[f"pos_hot3_L30_p{p}"], hot_order[:, p, j]] = 1.0
            C_mask[rows_n, rule_idx_by_id[f"pos_cold3_L30_p{p}"], cold_order[:, p, j]] = 1.0

        C_mask[:, rule_idx_by_id[f"pos_big_p{p}"], 5:10] = 1.0
        C_mask[:, rule_idx_by_id[f"pos_small_p{p}"], 0:5] = 1.0
        C_mask[:, rule_idx_by_id[f"pos_odd_p{p}"], [1, 3, 5, 7, 9]] = 1.0
        C_mask[:, rule_idx_by_id[f"pos_even_p{p}"], [0, 2, 4, 6, 8]] = 1.0
        C_mask[:, rule_idx_by_id[f"pos_road0_p{p}"], [0, 3, 6, 9]] = 1.0
        C_mask[:, rule_idx_by_id[f"pos_road1_p{p}"], [1, 4, 7]] = 1.0
        C_mask[:, rule_idx_by_id[f"pos_road2_p{p}"], [2, 5, 8]] = 1.0

        is_big = dp >= 5
        C_mask[np.ix_(is_big, [rule_idx_by_id[f"pos_big_repeat_p{p}"]], [5, 6, 7, 8, 9])] = 1.0
        C_mask[np.ix_(~is_big, [rule_idx_by_id[f"pos_big_repeat_p{p}"]], [0, 1, 2, 3, 4])] = 1.0
        C_mask[np.ix_(is_big, [rule_idx_by_id[f"pos_big_alt_p{p}"]], [0, 1, 2, 3, 4])] = 1.0
        C_mask[np.ix_(~is_big, [rule_idx_by_id[f"pos_big_alt_p{p}"]], [5, 6, 7, 8, 9])] = 1.0

        is_odd = (dp % 2) == 1
        C_mask[np.ix_(is_odd, [rule_idx_by_id[f"pos_odd_repeat_p{p}"]], [1, 3, 5, 7, 9])] = 1.0
        C_mask[np.ix_(~is_odd, [rule_idx_by_id[f"pos_odd_repeat_p{p}"]], [0, 2, 4, 6, 8])] = 1.0
        C_mask[np.ix_(is_odd, [rule_idx_by_id[f"pos_odd_alt_p{p}"]], [0, 2, 4, 6, 8])] = 1.0
        C_mask[np.ix_(~is_odd, [rule_idx_by_id[f"pos_odd_alt_p{p}"]], [1, 3, 5, 7, 9])] = 1.0

    for p in range(1, 4):
        C_mask[rows_n, rule_idx_by_id[f"pos_diag_left_p{p}"], D_prev[:, p - 1]] = 1.0
    for p in range(0, 3):
        C_mask[rows_n, rule_idx_by_id[f"pos_diag_right_p{p}"], D_prev[:, p + 1]] = 1.0

    for i, j in itertools.combinations(range(4), 2):
        tgt = (D_prev[:, i] + D_prev[:, j]) % 10
        for p in range(4):
            C_mask[rows_n, rule_idx_by_id[f"pos_cross_sum_p{p}_i{i}_j{j}"], tgt] = 1.0
        C_mask[rows_n, rule_idx_by_id[f"unord_cross_sum_i{i}_j{j}"], tgt] = 1.0

    for p in range(4):
        C_mask[rows_n, rule_idx_by_id[f"unord_prev_pos{p}_in_next"], D_prev[:, p]] = 1.0
        C_mask[rows_n, rule_idx_by_id["unord_prev_any_in_next"], D_prev[:, p]] = 1.0

    for m_k in (2, 3):
        rid = rule_idx_by_id[f"unord_prev_{m_k}d_anchor"]
        for k_j in range(m_k):
            C_mask[rows_n, rid, sel[:, k_j]] = 1.0

    for k in (1, 2, 3):
        rh = rule_idx_by_id[f"unord_hot{k}_L30"]
        rc = rule_idx_by_id[f"unord_cold{k}_L30"]
        for j in range(k):
            C_mask[rows_n, rh, uhot_order[:, j]] = 1.0
            C_mask[rows_n, rc, ucold_order[:, j]] = 1.0

    C_mask[:L] = 0.0
    counts = C_mask.sum(axis=2, keepdims=True)
    C_norm = np.where(counts > 0, C_mask / np.maximum(counts, 1.0), 0.0)
    return C_mask, C_norm


def _score_window_fast(
    H_aug: np.ndarray,
    prev_u_aug: np.ndarray,
    rules: list[rp.PatternRule],
    W: int,
    t_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized causal window scoring identical to pl5_recent_patterns._score_window_slice,
    avoiding the Python per-row EWMA loop for <0.05s execution across 7,800+ draws.
    """
    from scipy.stats import binom

    R = len(rules)
    M = len(t_indices)
    p_by_u = np.array([0.0, 1.0 - 0.9 ** 4, 1.0 - 0.8 ** 4, 1.0 - 0.7 ** 4, 1.0 - 0.6 ** 4], dtype=np.float64)

    csum = np.cumsum(H_aug, axis=0, dtype=np.int32)
    hits_k = csum[t_indices - 1] - csum[t_indices - W - 1]  # (M, R)

    p_vals = np.ones((M, R), dtype=np.float64)
    p0_win_mean = np.empty((M, R), dtype=np.float64)
    k_grid = np.arange(W + 1)
    sf_cache: dict[float, np.ndarray] = {}

    p_seq_dyn = p_by_u[prev_u_aug]
    p_dyn_csum = np.cumsum(p_seq_dyn, dtype=np.float64)
    static_p0 = np.zeros(R, dtype=np.float64)
    dyn_indices: list[int] = []

    for r_idx, rule in enumerate(rules):
        if not rule.is_dynamic_p0:
            p0 = float(rule.base_p0)
            static_p0[r_idx] = p0
            if p0 not in sf_cache:
                arr = np.ones(W + 1, dtype=np.float64)
                arr[1:] = binom.sf(k_grid[1:] - 1, W, p0)
                sf_cache[p0] = arr
            p_vals[:, r_idx] = sf_cache[p0][hits_k[:, r_idx]]
            p0_win_mean[:, r_idx] = p0
        else:
            dyn_indices.append(r_idx)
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

    # Vectorized EWMA lift via stride/offset matrix (W <= 30)
    ages = np.arange(W, dtype=np.float64)
    weights = 2.0 ** (-ages / rp.EWMA_TAU)
    weights /= np.sum(weights)  # age 0 = t - 1

    ewma_hits = np.zeros((M, R), dtype=np.float64)
    for age in range(W):
        ewma_hits += weights[age] * H_aug[t_indices - 1 - age]
    ewma_lift = ewma_hits - static_p0[None, :]
    for r_idx in dyn_indices:
        dyn_ew = np.zeros(M, dtype=np.float64)
        for age in range(W):
            dyn_ew += weights[age] * p_seq_dyn[t_indices - 1 - age]
        ewma_lift[:, r_idx] = ewma_hits[:, r_idx] - dyn_ew

    excess_lift = hits_k / float(W) - p0_win_mean
    return hits_k, p_vals, excess_lift, ewma_lift


def compute_causal_fusion_traces(
    D: np.ndarray,
    window: int,
    gamma: float,
    rules: list[rp.PatternRule] | None = None,
) -> dict[str, Any]:
    """Compute strictly causal 5-pillar probability traces for t = 0..N (N+1 rows).

    Index t uses strictly D[:t]. Index N is the live forecast for the next draw.
    """
    if rules is None:
        rules = rp.build_default_rule_catalog()
    N = D.shape[0]
    R = len(rules)
    unord = np.zeros((N, 10), dtype=np.int32)
    for t in range(N):
        unord[t, D[t]] = 1

    # Augment by 1 dummy row at N so indices 0..N are aligned
    D_aug = np.vstack([D, np.zeros((1, 4), dtype=np.int32)])
    P_pos = np.full((N + 1, 5, 4, 10), 0.10, dtype=np.float64)
    P_un = np.full((N + 1, 5, 10), UNORD_BASE_RATE, dtype=np.float64)

    from scipy.signal import lfilter

    rows_n = np.arange(N)
    pos_grid = np.arange(4)[None, :]
    onehot_pos = np.zeros((N, 4, 10), dtype=np.float64)
    onehot_pos[rows_n[:, None], pos_grid, D] = 1.0
    unord_f = unord.astype(np.float64)

    # --- Pillar 0: ML_Stat (DirichletFreq(200) + SmoothedMarkov1(50) pos; Beta(20)+Markov(15)+PosUnion unord) ---
    csum_pos = np.cumsum(onehot_pos, axis=0)  # (N, 4, 10)
    csum_un = np.cumsum(unord_f, axis=0)      # (N, 10)
    t_arr = np.arange(N + 1, dtype=np.float64)

    p_dir = np.full((N + 1, 4, 10), 0.10, dtype=np.float64)
    p_dir[1:] = (csum_pos + 200.0 * 0.10) / (t_arr[1:, None, None] + 200.0)

    q_beta = np.full((N + 1, 10), UNORD_BASE_RATE, dtype=np.float64)
    q_beta[1:] = (csum_un + 20.0 * UNORD_BASE_RATE) / (t_arr[1:, None] + 20.0)

    # Vectorized SmoothedMarkov1 (positional & unordered, exact < t transitions)
    # Note: strictly < t transitions are pairs (s-1 -> s) for s in 1..t-1.
    p_mk = np.full((N + 1, 4, 10), 0.10, dtype=np.float64)
    q_mk_un = np.full((N + 1, 10), UNORD_BASE_RATE, dtype=np.float64)

    mk_pos = np.zeros((4, 10, 10), dtype=np.float64)
    mk_row_pos = np.zeros((4, 10), dtype=np.float64)
    g_pos = np.zeros((4, 10), dtype=np.float64)

    mk_un = np.zeros((10, 10), dtype=np.float64)
    mk_row_un = np.zeros(10, dtype=np.float64)
    g_un = np.zeros(10, dtype=np.float64)

    pos_idx_4 = np.arange(4)
    D_list = D.tolist()
    unord_list = [list(set(row)) for row in D_list]

    for t in range(1, N + 1):
        base_p = (g_pos + 1.0) / ((t - 1) + 10.0)
        prev_row = D[t - 1]
        p_mk[t] = (mk_pos[pos_idx_4, prev_row] + 50.0 * base_p) / (
            mk_row_pos[pos_idx_4, prev_row, None] + 50.0
        )

        base_u = (g_un + 2.0 * UNORD_BASE_RATE) / ((t - 1) + 2.0)
        uds = unord_list[t - 1]
        q_mk_un[t] = ((mk_un[uds] + 15.0 * base_u) / (mk_row_un[uds, None] + 15.0)).mean(axis=0)

        if t < N:
            cur_row = D[t]
            mk_pos[pos_idx_4, prev_row, cur_row] += 1.0
            mk_row_pos[pos_idx_4, prev_row] += 1.0
            g_pos[pos_idx_4, cur_row] += 1.0

            ut = unord_f[t]
            for ud in uds:
                mk_un[ud] += ut
                mk_row_un[ud] += 1.0
            g_un += ut

    P_pos[:, 0] = 0.5 * p_dir + 0.5 * p_mk
    q_pos_union = 1.0 - np.prod(1.0 - np.clip(P_pos[1:, 0], 0.0, 1.0), axis=1)
    P_un[1:, 0] = np.clip((q_beta[1:] + q_mk_un[1:] + q_pos_union) / 3.0, 1e-9, 1.0 - 1e-9)

    # --- Pillar 2: EWMA_Recency (tau=20) via C-level lfilter ---
    lam20 = 2.0 ** (-1.0 / EWMA_TAU)
    alpha_ew = 10.0
    ew_pos_s = lfilter([1.0], [1.0, -lam20], onehot_pos, axis=0)  # (N, 4, 10)
    ew_un_s = lfilter([1.0], [1.0, -lam20], unord_f, axis=0)      # (N, 10)
    ew_w_s = lfilter([1.0], [1.0, -lam20], np.ones(N, dtype=np.float64))
    P_pos[1:, 2] = (ew_pos_s + alpha_ew * 0.10) / (ew_w_s[:, None, None] + alpha_ew)
    P_un[1:, 2] = np.clip((ew_un_s + alpha_ew * UNORD_BASE_RATE) / (ew_w_s[:, None] + alpha_ew), 1e-9, 1.0 - 1e-9)

    # --- Pillar 3: Omission_Cold (cold-rebound hazard) via maximum.accumulate ---
    last_hit_p = np.where(onehot_pos > 0.5, rows_n[:, None, None], -1)
    last_seen_p = np.maximum.accumulate(last_hit_p, axis=0)
    om_pos_arr = np.zeros((N + 1, 4, 10), dtype=np.float64)
    om_pos_arr[1:] = np.minimum(rows_n[:, None, None] - last_seen_p, 40).astype(np.float64)
    raw_haz = 1.0 + 0.05 * om_pos_arr
    P_pos[:, 3] = raw_haz / raw_haz.sum(axis=-1, keepdims=True)

    last_hit_u = np.where(unord_f > 0.5, rows_n[:, None], -1)
    last_seen_u = np.maximum.accumulate(last_hit_u, axis=0)
    om_un_arr = np.zeros((N + 1, 10), dtype=np.float64)
    om_un_arr[1:] = np.minimum(rows_n[:, None] - last_seen_u, 20).astype(np.float64)
    logit_u0 = float(logit(UNORD_BASE_RATE))
    P_un[:, 3] = np.clip(expit(logit_u0 + 0.03 * (om_un_arr - 1.908)), 1e-9, 1.0 - 1e-9)

    # --- Pillar 1: RecentRuleVote(W=window) ---
    H, prev_u = rp._compute_hit_matrix_vectorized(D, rules)
    H_aug = np.vstack([H, np.zeros((1, R), dtype=np.int8)])
    u_last = len(set(int(x) for x in D[-1]))
    prev_u_aug = np.append(prev_u, u_last)
    C_mask, C_norm = _compute_rule_candidates_vectorized(D_aug, rules)

    t_rule_start = rp.HOT_COLD_LOOKBACK + window
    pos_rule_idx = [np.array([i for i, r in enumerate(rules) if r.scope == f"pos_{p}"], dtype=np.int32) for p in range(4)]
    unord_digit_idx = np.array(
        [i for i, r in enumerate(rules) if r.scope == "unordered_front4" and r.family not in ("unord_sum", "unord_span", "unord_uniqueness")],
        dtype=np.int32,
    )

    top1_rule_by_scope: dict[str, dict[str, Any]] = {}
    if N >= t_rule_start:
        t_idx = np.arange(t_rule_start, N + 1, dtype=np.int32)
        _, p_vals, ex_lift, ew_lift = _score_window_fast(H_aug, prev_u_aug, rules, window, t_idx)

        w_rule = np.where(ex_lift > 0.0, np.maximum(0.0, -np.log(np.clip(p_vals, 1e-12, 1.0)) - (-math.log(0.10))), 0.0)
        C_cent = np.where(C_mask[t_idx].sum(axis=2, keepdims=True) > 0, C_norm[t_idx] - 0.10, 0.0)

        for p in range(4):
            idxs = pos_rule_idx[p]
            sc = np.einsum("tr,trd->td", w_rule[:, idxs], C_cent[:, idxs, :])
            logits_p = 0.25 * sc
            logits_p -= logits_p.max(axis=1, keepdims=True)
            probs_p = np.exp(logits_p)
            probs_p /= probs_p.sum(axis=1, keepdims=True)
            P_pos[t_idx, 1, p, :] = 0.50 * probs_p + 0.50 * 0.10

            # Live Top-1 rule at t = N (last row of t_idx)
            best_r = min(
                idxs.tolist(),
                key=lambda r: (float(p_vals[-1, r]), -float(ew_lift[-1, r]), -float(ex_lift[-1, r]), r),
            )
            cands = np.flatnonzero(C_mask[N, best_r] > 0.5).tolist()
            top1_rule_by_scope[f"pos_{p}"] = {
                "rule_id": rules[best_r].rule_id,
                "p_val": round(float(p_vals[-1, best_r]), 6),
                "digits": [int(d) for d in cands],
            }

        sc_u = np.einsum("tr,trd->td", w_rule[:, unord_digit_idx], C_cent[:, unord_digit_idx, :])
        sc_pos_avg = np.mean(
            [np.einsum("tr,trd->td", w_rule[:, pos_rule_idx[p]], C_cent[:, pos_rule_idx[p], :]) for p in range(4)],
            axis=0,
        )
        q_raw = expit(logit(UNORD_BASE_RATE) + 0.30 * sc_u + 0.15 * sc_pos_avg)
        P_un[t_idx, 1, :] = np.clip(0.50 * q_raw + 0.50 * UNORD_BASE_RATE, 1e-9, 1.0 - 1e-9)

        best_ur = min(
            unord_digit_idx.tolist(),
            key=lambda r: (float(p_vals[-1, r]), -float(ew_lift[-1, r]), -float(ex_lift[-1, r]), r),
        )
        ucands = np.flatnonzero(C_mask[N, best_ur] > 0.5).tolist()
        top1_rule_by_scope["unordered_front4"] = {
            "rule_id": rules[best_ur].rule_id,
            "p_val": round(float(p_vals[-1, best_ur]), 6),
            "digits": [int(d) for d in ucands],
        }
    else:
        for p in range(4):
            top1_rule_by_scope[f"pos_{p}"] = {"rule_id": "N/A", "p_val": 1.0, "digits": []}
        top1_rule_by_scope["unordered_front4"] = {"rule_id": "N/A", "p_val": 1.0, "digits": []}

    # --- Online Discounted Hedge Meta-Combiner across history < N (predicting up to N) ---
    hedge_pos = np.full((N + 1, 4, 10), 0.10, dtype=np.float64)
    hedge_un = np.full((N + 1, 10), UNORD_BASE_RATE, dtype=np.float64)

    L_pos = np.zeros((4, 5), dtype=np.float64)
    L_un = np.zeros(5, dtype=np.float64)
    hedge_start = min(t_rule_start, N)

    w_pos_live = np.full((4, 5), 0.20, dtype=np.float64)
    w_un_live = np.full(5, 0.20, dtype=np.float64)

    # Precompute log-loss arrays for fast Hedge updates
    pos_losses = -np.log(
        np.clip(P_pos[np.arange(N)[:, None], :, np.arange(4)[None, :], D], 1e-12, 1.0)
    )  # (N, 4, 5)
    yu_all = unord.astype(np.float64)[:, None, :]
    qu_all = np.clip(P_un[:N], 1e-9, 1.0 - 1e-9)
    un_losses = -np.mean(yu_all * np.log(qu_all) + (1.0 - yu_all) * np.log(1.0 - qu_all), axis=2)

    for t in range(hedge_start, N + 1):
        z = -(L_pos - L_pos.min(axis=1, keepdims=True))
        wp = np.exp(z)
        wp /= wp.sum(axis=1, keepdims=True)
        hedge_pos[t] = np.einsum("pk,kpd->pd", wp, P_pos[t])

        zu = -(L_un - L_un.min())
        wu = np.exp(zu)
        wu /= wu.sum()
        hedge_un[t] = np.clip(wu @ P_un[t], 1e-9, 1.0 - 1e-9)

        if t == N:
            w_pos_live = wp
            w_un_live = wu
        else:
            L_pos = gamma * L_pos + pos_losses[t]
            L_un = gamma * L_un + un_losses[t]

    return {
        "N": N,
        "D": D,
        "unord": unord,
        "t_rule_start": t_rule_start,
        "P_pos": P_pos,
        "P_un": P_un,
        "hedge_pos": hedge_pos,
        "hedge_un": hedge_un,
        "w_pos_live": w_pos_live,
        "w_un_live": w_un_live,
        "top1_rule_by_scope": top1_rule_by_scope,
    }


# =============================================================================
# Consensus Matrix, Gate, and Recent Walk-Forward Backtest
# =============================================================================

def _build_pillar_matrix(
    traces: dict[str, Any],
    horizon: int,
) -> list[dict[str, Any]]:
    N = traces["N"]
    P_pos_live = traces["P_pos"][N]       # (5, 4, 10)
    P_un_live = traces["P_un"][N]         # (5, 10)
    hedge_pos_live = traces["hedge_pos"][N]  # (4, 10)
    hedge_un_live = traces["hedge_un"][N]    # (10,)
    top1_rules = traces["top1_rule_by_scope"]

    rows: list[dict[str, Any]] = []
    pillar_idx_map = {"ml_stat": 0, "recent_rule": 1, "ewma": 2, "omission": 3}

    for s_idx in range(5):
        is_unord = s_idx == 4
        scope = "unordered_front4" if is_unord else f"pos_{s_idx}"
        scope_zh = "前四不定位" if is_unord else rp.POS_NAMES[s_idx]
        salt = 7 if is_unord else s_idx

        hedge_probs = hedge_un_live if is_unord else hedge_pos_live[s_idx]
        h_order = _rank_top_k_cyclic(hedge_probs, 10, N, salt)
        hedge_top1 = h_order[0]
        hedge_top3 = h_order[:3]
        hedge_top4 = h_order[:4]
        hedge_top5 = h_order[:5]

        pillars_dict: dict[str, dict[str, Any]] = {}
        top1_votes: list[int] = []
        top3_sets: list[list[int]] = []

        for p_key, p_idx in pillar_idx_map.items():
            probs = P_un_live[p_idx] if is_unord else P_pos_live[p_idx, s_idx]
            ranked = _rank_top_k_cyclic(probs, 5, N, salt + 11 * (p_idx + 1))
            entry: dict[str, Any] = {
                "top1": ranked[0],
                "top3": ranked[:3],
                "top4": ranked[:4],
                "top5": ranked[:5],
            }
            if p_key == "recent_rule":
                entry["top1_rule_id"] = top1_rules[scope]["rule_id"]
                entry["top1_rule_p"] = top1_rules[scope]["p_val"]
                entry["top1_rule_digits"] = top1_rules[scope]["digits"]
            pillars_dict[p_key] = entry
            top1_votes.append(ranked[0])
            top3_sets.append(ranked[:3])

        # Plurality vote for consensus_digit (tie-break by Hedge prob)
        vote_counts = {d: top1_votes.count(d) for d in set(top1_votes)}
        consensus_digit = max(
            vote_counts.keys(),
            key=lambda d: (vote_counts[d], float(hedge_probs[d]), -h_order.index(d)),
        )
        consensus_votes = int(vote_counts[consensus_digit])

        # Digits appearing in >= 3 of 4 pillars' Top-3
        d3_cnt = {d: sum(1 for t3 in top3_sets if d in t3) for d in range(10)}
        top3_common = sorted(
            [d for d, cnt in d3_cnt.items() if cnt >= 3],
            key=lambda d: (-d3_cnt[d], -float(hedge_probs[d]), h_order.index(d)),
        )

        # Variable-size intersection: ML_Stat Top-5/4 ∩ RecentRuleVote Top-5/4 (+ Top-1 active rule)
        if is_unord:
            ml_set = set(pillars_dict["ml_stat"]["top4"])
            rv_set = set(pillars_dict["recent_rule"]["top4"])
            inter_digits = [d for d in pillars_dict["ml_stat"]["top4"] if d in rv_set]
            source_label = "ML_Stat Top4 ∩ RecentRuleVote Top4"
        else:
            ml_set = set(pillars_dict["ml_stat"]["top5"])
            rv_set = set(pillars_dict["recent_rule"]["top5"])
            inter_digits = [d for d in pillars_dict["ml_stat"]["top5"] if d in rv_set]
            source_label = "ML_Stat Top5 ∩ RecentRuleVote Top5"

        m_sz = len(inter_digits)
        if is_unord:
            p0_exact = 1.0 - (1.0 - m_sz / 10.0) ** 4
        else:
            p0_exact = m_sz / 10.0
        p_h_exact = 1.0 - (1.0 - p0_exact) ** horizon

        top1_rule_cands = [d for d in top1_rules[scope]["digits"] if d in ml_set]

        rows.append(
            {
                "scope": scope,
                "scope_label_zh": scope_zh,
                "pillars": pillars_dict,
                "consensus_digit": int(consensus_digit),
                "consensus_votes": consensus_votes,
                "top3_common_digits": [int(d) for d in top3_common],
                "intersection_ml_rule": {
                    "digits": [int(d) for d in inter_digits],
                    "count": int(m_sz),
                    "p0_exact": round(float(p0_exact), 6),
                    "p_horizon_exact": round(float(p_h_exact), 6),
                    "horizon": int(horizon),
                    "source": source_label,
                    "top1_rule_id": top1_rules[scope]["rule_id"],
                    "top1_rule_p": top1_rules[scope]["p_val"],
                    "top1_rule_digits": top1_rules[scope]["digits"],
                    "intersection_ml_top1_rule": [int(d) for d in top1_rule_cands],
                },
                "hedge_top1": int(hedge_top1),
                "hedge_top3": [int(d) for d in hedge_top3],
                "hedge_top4": [int(d) for d in hedge_top4],
                "hedge_top5": [int(d) for d in hedge_top5],
            }
        )

    return rows


def _build_abstention_gate(
    radar_gate: dict[str, Any],
    pillar_matrix: list[dict[str, Any]],
    window: int,
) -> dict[str, Any]:
    min_fdr_q = float(radar_gate["min_bh_fdr_q"])
    n_raw_005 = int(radar_gate["n_raw_p_lt_005"])
    n_raw_001 = int(radar_gate["n_raw_p_lt_001"])
    n_fdr_010 = int(radar_gate["n_fdr_lt_010"])
    votes = [int(r["consensus_votes"]) for r in pillar_matrix]
    max_votes = max(votes) if votes else 0
    n_ge3 = sum(1 for v in votes if v >= 3)
    n_ge2 = sum(1 for v in votes if v >= 2)

    can_green = bool(
        radar_gate.get("can_recommend", False)
        and min_fdr_q < 0.10
        and n_ge3 >= 1
    )

    if can_green:
        status = "GREEN"
        can_rec = True
        headline = "存在通过多重检验校正且多柱高度共振的规律信号，可参考跟踪"
        reason = (
            f"近 {window} 期规则雷达 min BH-FDR q={min_fdr_q:.4f} (<0.10)，"
            f"且有 {n_ge3} 个维度达成 ≥3/4 柱 Top-1 共振。"
        )
    elif max_votes >= 2 or n_raw_005 > 0:
        status = "AMBER"
        can_rec = False
        headline = "存在局部多柱共振或浅层规则偏离，但未过全样本显著性检验，建议保持观望"
        reason = (
            f"近 {window} 期 129 条规则中 {n_raw_005} 条原始 p<0.05（{n_raw_001} 条 p<0.01），"
            f"最小 BH-FDR q={min_fdr_q:.4f} (>=0.10)；5 个维度中有 {n_ge2} 个达成 ≥2/4 柱共识（最大 {max_votes}/4 柱），"
            f"经 7,807 期全量消融验证，多柱融合未超越理论均匀基准（UniformPrior）。"
        )
    else:
        status = "RED"
        can_rec = False
        headline = "近期无显著规律且无多柱共振，建议观望"
        reason = (
            f"近 {window} 期无规则达到原始 p<0.05（min BH-FDR q={min_fdr_q:.4f}），"
            f"且全部 5 个维度最大仅 {max_votes}/4 柱弱共识。"
        )

    return {
        "status": status,
        "can_recommend": can_rec,
        "headline": headline,
        "reason": reason,
        "min_bh_fdr_q": round(min_fdr_q, 6),
        "n_raw_p_lt_005": n_raw_005,
        "n_raw_p_lt_001": n_raw_001,
        "n_fdr_lt_010": n_fdr_010,
        "max_consensus_votes": int(max_votes),
        "n_scopes_ge2_consensus": int(n_ge2),
        "n_scopes_ge3_consensus": int(n_ge3),
    }


def _eval_model_backtest(
    pos_probs: np.ndarray,
    un_probs: np.ndarray,
    D_eval: np.ndarray,
    un_eval: np.ndarray,
    t_idx: np.ndarray,
    horizon: int,
    salt_offset: int,
) -> dict[str, Any]:
    M = len(D_eval)
    p_pos = np.clip(pos_probs, 1e-12, 1.0)
    p_pos /= p_pos.sum(axis=-1, keepdims=True)
    p_un = np.clip(un_probs, 1e-9, 1.0 - 1e-9)

    rows_m = np.arange(M)
    pos_ll_4 = np.column_stack([-np.log(p_pos[rows_m, p, D_eval[:, p]]) for p in range(4)])
    draw_ll = pos_ll_4.mean(axis=1)
    ll_mean = float(draw_ll.mean())
    if float(np.std(draw_ll)) < 1e-12:
        p_ll_bet = 1.0
    else:
        _, p_ll_bet_raw = ttest_1samp(draw_ll, POS_LOGLOSS_UNIFORM, alternative="less")
        p_ll_bet = 1.0 if np.isnan(p_ll_bet_raw) else float(p_ll_bet_raw)

    t1_2d = np.empty((M, 4), dtype=np.int64)
    t3_2d = np.empty((M, 4), dtype=np.int64)
    for p in range(4):
        ord_p = _rank_matrix_cyclic(p_pos[:, p, :], t_idx, p + salt_offset)
        t1_2d[:, p] = (ord_p[:, 0] == D_eval[:, p]).astype(np.int64)
        t3_2d[:, p] = np.any(ord_p[:, :3] == D_eval[:, p : p + 1], axis=1).astype(np.int64)

    n_pos = M * 4
    k1, k3 = int(t1_2d.sum()), int(t3_2d.sum())

    draw_bce = -np.mean(un_eval * np.log(p_un) + (1.0 - un_eval) * np.log(1.0 - p_un), axis=1)
    bce_mean = float(draw_bce.mean())
    ord_u = _rank_matrix_cyclic(p_un, t_idx, 7 + salt_offset)
    u1_1d = un_eval[rows_m, ord_u[:, 0]].astype(np.int64)
    ku1 = int(u1_1d.sum())

    # Non-overlapping stride = horizon coverage
    nb = M // horizon
    if nb > 0:
        used = nb * horizon
        hp1 = (t1_2d[:used].reshape(nb, horizon, 4).sum(axis=1) >= 1).reshape(-1)
        hp3 = (t3_2d[:used].reshape(nb, horizon, 4).sum(axis=1) >= 1).reshape(-1)
        hu1 = (u1_1d[:used].reshape(nb, horizon).sum(axis=1) >= 1)
        h_pos_t1_rate = round(float(hp1.mean()), 4)
        h_pos_t3_rate = round(float(hp3.mean()), 4)
        h_un_t1_rate = round(float(hu1.mean()), 4)
    else:
        h_pos_t1_rate = None
        h_pos_t3_rate = None
        h_un_t1_rate = None

    return {
        "pos_logloss": round(ll_mean, 6),
        "pos_logloss_diff": round(ll_mean - POS_LOGLOSS_UNIFORM, 6),
        "pos_logloss_p_better": round(p_ll_bet, 6),
        "pos_top1_rate": round(k1 / n_pos, 4),
        "pos_top1_ci95": rp._wilson_ci(k1, n_pos),
        "pos_top1_pval": round(float(binomtest(k1, n_pos, 0.10).pvalue), 4),
        "pos_top3_rate": round(k3 / n_pos, 4),
        "pos_top3_ci95": rp._wilson_ci(k3, n_pos),
        "pos_top3_pval": round(float(binomtest(k3, n_pos, 0.30).pvalue), 4),
        "unord_bce": round(bce_mean, 6),
        "unord_top1_rate": round(ku1 / M, 4),
        "unord_top1_ci95": rp._wilson_ci(ku1, M),
        "unord_top1_pval": round(float(binomtest(ku1, M, UNORD_BASE_RATE).pvalue), 4),
        "horizon_n_blocks": int(nb),
        "horizon_pos_top1_rate": h_pos_t1_rate,
        "horizon_pos_top3_rate": h_pos_t3_rate,
        "horizon_unord_top1_rate": h_un_t1_rate,
    }


def _run_recent_backtest_summary(
    traces: dict[str, Any],
    horizon: int,
    backtest_draws: int,
) -> dict[str, Any]:
    N = traces["N"]
    t_rule_start = traces["t_rule_start"]
    avail = max(0, N - t_rule_start)
    eval_draws = min(backtest_draws, avail)
    if eval_draws <= 0:
        return {
            "eval_draws": 0,
            "horizon": int(horizon),
            "uniform_logloss": round(POS_LOGLOSS_UNIFORM, 6),
            "models": {},
            "consensus_ge2_of_4": None,
        }

    start = N - eval_draws
    t_idx = np.arange(start, N, dtype=np.int32)
    D_ev = traces["D"][start:N]
    un_ev = traces["unord"][start:N]
    P_pos = traces["P_pos"][start:N]
    P_un = traces["P_un"][start:N]
    h_pos = traces["hedge_pos"][start:N]
    h_un = traces["hedge_un"][start:N]

    models_out: dict[str, Any] = {}
    for k, name in enumerate(PILLAR_KEYS):
        # UniformPrior comes last (index 4)
        models_out[name] = _eval_model_backtest(
            P_pos[:, k], P_un[:, k], D_ev, un_ev, t_idx, horizon, salt_offset=(k + 1) * 11
        )
    models_out["DiscountedHedge"] = _eval_model_backtest(
        h_pos, h_un, D_ev, un_ev, t_idx, horizon, salt_offset=0
    )

    # Consensus_ge2_of_4 over the 4 non-uniform pillars (indices 0..3)
    pos_votes_mat = np.empty((eval_draws, 4, 4), dtype=np.int64)  # (M, pos_p, pillar_k)
    for k in range(4):
        for p in range(4):
            ord_pk = _rank_matrix_cyclic(P_pos[:, k, p, :], t_idx, p + 11 * (k + 1))
            pos_votes_mat[:, p, k] = ord_pk[:, 0]

    pos_trig_mask = np.zeros((eval_draws, 4), dtype=bool)
    pos_hit_arr = np.zeros((eval_draws, 4), dtype=np.int64)
    for m in range(eval_draws):
        for p in range(4):
            vs = pos_votes_mat[m, p].tolist()
            vc = {d: vs.count(d) for d in set(vs)}
            cd = max(vc.keys(), key=lambda d: (vc[d], float(h_pos[m, p, d])))
            if vc[cd] >= 2:
                pos_trig_mask[m, p] = True
                pos_hit_arr[m, p] = 1 if cd == int(D_ev[m, p]) else 0

    n_p_tot = eval_draws * 4
    n_p_trig = int(pos_trig_mask.sum())
    k_p_trig = int(pos_hit_arr[pos_trig_mask].sum()) if n_p_trig > 0 else 0

    un_votes_mat = np.empty((eval_draws, 4), dtype=np.int64)
    for k in range(4):
        ord_uk = _rank_matrix_cyclic(P_un[:, k, :], t_idx, 7 + 11 * (k + 1))
        un_votes_mat[:, k] = ord_uk[:, 0]

    un_trig_mask = np.zeros(eval_draws, dtype=bool)
    un_hit_arr = np.zeros(eval_draws, dtype=np.int64)
    for m in range(eval_draws):
        vs = un_votes_mat[m].tolist()
        vc = {d: vs.count(d) for d in set(vs)}
        cd = max(vc.keys(), key=lambda d: (vc[d], float(h_un[m, d])))
        if vc[cd] >= 2:
            un_trig_mask[m] = True
            un_hit_arr[m] = int(un_ev[m, cd])

    n_u_trig = int(un_trig_mask.sum())
    k_u_trig = int(un_hit_arr[un_trig_mask].sum()) if n_u_trig > 0 else 0

    consensus_summary = {
        "positional": {
            "n_triggered": n_p_trig,
            "n_total": n_p_tot,
            "trigger_rate": round(n_p_trig / n_p_tot, 4) if n_p_tot > 0 else 0.0,
            "hits": k_p_trig,
            "hit_rate": round(k_p_trig / n_p_trig, 4) if n_p_trig > 0 else 0.0,
            "baseline": 0.10,
            "ci95": rp._wilson_ci(k_p_trig, n_p_trig),
            "pval": round(float(binomtest(k_p_trig, n_p_trig, 0.10).pvalue), 4) if n_p_trig > 0 else 1.0,
        },
        "unordered": {
            "n_triggered": n_u_trig,
            "n_total": eval_draws,
            "trigger_rate": round(n_u_trig / eval_draws, 4) if eval_draws > 0 else 0.0,
            "hits": k_u_trig,
            "hit_rate": round(k_u_trig / n_u_trig, 4) if n_u_trig > 0 else 0.0,
            "baseline": round(UNORD_BASE_RATE, 4),
            "ci95": rp._wilson_ci(k_u_trig, n_u_trig),
            "pval": round(float(binomtest(k_u_trig, n_u_trig, UNORD_BASE_RATE).pvalue), 4) if n_u_trig > 0 else 1.0,
        },
    }

    return {
        "eval_draws": int(eval_draws),
        "window_issues": [traces["issues"][start], traces["issues"][N - 1]],
        "horizon": int(horizon),
        "uniform_logloss": round(POS_LOGLOSS_UNIFORM, 6),
        "uniform_bce": round(UNORD_BCE_UNIFORM, 6),
        "horizon_baselines": {
            "pos_top1": round(1.0 - 0.9 ** horizon, 4),
            "pos_top3": round(1.0 - 0.7 ** horizon, 4),
            "unord_top1": round(1.0 - (1.0 - UNORD_BASE_RATE) ** horizon, 4),
        },
        "models": models_out,
        "consensus_ge2_of_4": consensus_summary,
    }


# =============================================================================
# Public Entrypoint & CLI
# =============================================================================

def evaluate_combined_fusion(
    window: int = 20,
    horizon: int = 3,
    gamma: float = 1.0,
    use_full_cache: bool = True,
    include_oos_backtest: bool = True,
    backtest_draws: int = 200,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run strictly causal 5-pillar fusion, Online Discounted Hedge, consensus & gating."""
    t0 = time.perf_counter()
    window, horizon, gamma, backtest_draws = _validate_params(window, horizon, gamma, backtest_draws)
    target_dir = out_dir or DATA_DIR

    records, data_meta = rp.load_merged_chronological_records(
        use_full_cache=use_full_cache,
        refresh_online=False,
        out_dir=target_dir,
    )
    N = len(records)
    if N < rp.HOT_COLD_LOOKBACK + window:
        raise RuntimeError(f"可用期数 {N} 不足以计算热冷基准(30) + 窗口({window})。")

    radar = rp.evaluate_recent_patterns(
        window=window,
        horizon=horizon,
        use_full_cache=use_full_cache,
        include_oos_backtest=False,
        backtest_draws=backtest_draws,
        top_k=10,
        out_dir=target_dir,
    )

    D = np.array([r.digits for r in records], dtype=np.int32)
    rules = rp.build_default_rule_catalog()
    traces = compute_causal_fusion_traces(D, window=window, gamma=gamma, rules=rules)
    traces["issues"] = [r.issue for r in records]

    pillar_matrix = _build_pillar_matrix(traces, horizon=horizon)
    gate = _build_abstention_gate(radar["abstention_gate"], pillar_matrix, window=window)

    w_pos_live = traces["w_pos_live"]  # (4, 5)
    w_un_live = traces["w_un_live"]    # (5,)
    w_pos_avg = np.mean(w_pos_live, axis=0)

    hedge_weights = {
        "gamma": gamma,
        "pillar_names": list(PILLAR_KEYS),
        "positional_avg": {PILLAR_KEYS[k]: round(float(w_pos_avg[k]), 6) for k in range(5)},
        "per_position": {
            f"pos_{p}": {PILLAR_KEYS[k]: round(float(w_pos_live[p, k]), 6) for k in range(5)}
            for p in range(4)
        },
        "unordered": {PILLAR_KEYS[k]: round(float(w_un_live[k]), 6) for k in range(5)},
        "uniform_share_pos": round(float(w_pos_avg[4]), 6),
        "uniform_share_unord": round(float(w_un_live[4]), 6),
        "fused_pos_probs": [[round(float(x), 6) for x in traces["hedge_pos"][N, p]] for p in range(4)],
        "fused_unord_probs": [round(float(x), 6) for x in traces["hedge_un"][N]],
    }

    backtest_summary = (
        _run_recent_backtest_summary(traces, horizon=horizon, backtest_draws=backtest_draws)
        if include_oos_backtest
        else None
    )

    latest = records[-1]
    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "as_of_issue": latest.issue,
        "as_of_opentime": latest.opentime,
        "as_of_digits": list(latest.digits),
        "target_issue_hint": rp._target_issue_hint(latest.issue),
        "total_draws": N,
        "window": window,
        "horizon": horizon,
        "gamma": gamma,
        "data_source": data_meta["data_source"],
        "fallback": data_meta["fallback"],
        "warning": data_meta["warning"],
        "elapsed_seconds": elapsed,
        "abstention_gate": gate,
        "hedge_weights": hedge_weights,
        "pillar_matrix": pillar_matrix,
        "recent_backtest_summary": backtest_summary,
        "historical_7807_ablation": HISTORICAL_7807_ABLATION,
        "honest_note": (
            "经 7,807 期全量因果回测、808 项堆叠/特征融合检验、274 项多规则投票/门控检验与置换检验验证，"
            "全部融合与共振策略在多重比较校正后均未超越理论均匀随机基准（Online Hedge 在 gamma=1.0 下自动将 >90% 权重分配给 UniformPrior），"
            "输出仅供统计研究与多维共振观测参考。"
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PL5 前四位全栈组合融合预测与共振引擎")
    parser.add_argument("--json", action="store_true", help="输出纯净 JSON 到标准输出")
    parser.add_argument("--window", type=int, default=20, choices=VALID_WINDOWS, help="规则评分窗口")
    parser.add_argument("--horizon", type=int, default=3, choices=VALID_HORIZONS, help="多期跟踪周期")
    parser.add_argument("--gamma", type=float, default=1.0, choices=VALID_GAMMAS, help="Hedge 遗忘因子")
    parser.add_argument("--backtest-draws", type=int, default=200, help="近期滚动回测期数 (50..500)")
    parser.add_argument("--no-full-cache", action="store_true", help="仅使用本地 90 期缓存")
    parser.add_argument("--no-backtest", action="store_true", help="跳过近期滚动回测")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = evaluate_combined_fusion(
        window=args.window,
        horizon=args.horizon,
        gamma=args.gamma,
        use_full_cache=not args.no_full_cache,
        include_oos_backtest=not args.no_backtest,
        backtest_draws=args.backtest_draws,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        gate = result["abstention_gate"]
        hw = result["hedge_weights"]
        print(
            f"[CombinedFusion] as_of={result['as_of_issue']} ({result['as_of_digits']}) "
            f"W={result['window']} H={result['horizon']} gamma={result['gamma']} "
            f"draws={result['total_draws']} gate={gate['status']} "
            f"unif_pos={hw['uniform_share_pos']:.3f} [{result['elapsed_seconds']}s]"
        )
        for row in result["pillar_matrix"]:
            inter = row["intersection_ml_rule"]
            print(
                f"  {row['scope_label_zh']:10s} | consensus={row['consensus_digit']}({row['consensus_votes']}/4) "
                f"| hedge_t1={row['hedge_top1']} | inter={inter['digits']} (p0={inter['p0_exact']:.4f})"
            )


if __name__ == "__main__":
    main()
