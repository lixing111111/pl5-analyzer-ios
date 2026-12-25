#!/usr/bin/env python3
"""基于时序交叉验证、先验收缩校准与无泄漏 Walk-Forward 回测的排列五前四位（定位 + 不定位）0-9 概率多分类实验模块。"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

_BASE_DIR = Path(__file__).resolve().parent
_VENV_DIR = _BASE_DIR / ".venv"
_VENV_PYTHON = _VENV_DIR / "bin" / "python"
if (
    __name__ == "__main__"
    and os.environ.get("PL5_ANDROID") != "1"
    and _VENV_PYTHON.exists()
    and Path(sys.prefix).resolve() != _VENV_DIR.resolve()
):
    os.execv(str(_VENV_PYTHON), [str(_VENV_PYTHON), *sys.argv])

if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pl5_fetch_and_analyze import fetch_history, load_full_history_with_meta

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["PL5_DATA_DIR"]).resolve() if os.environ.get("PL5_DATA_DIR") else BASE_DIR
JSON_PATH = DATA_DIR / "pl5_history.json"
POSITION_NAMES = ("万位", "千位", "百位", "十位")
ALL_DIGITS = list(range(10))
TARGET_COLS = [f"号码{i}" for i in range(1, 5)]
UNIFORM_LOGLOSS = float(math.log(10.0))
SHRINKAGE_ALPHA_MAX = 0.95
UNORDERED_CV_BETA = 30.0
MAX_WF_TRAIN_WINDOW = 500
OVR_C_VALUE = 0.05
OVR_PRIOR_PROB = 0.1
ENSEMBLE_STRATEGY_DESC = "每位10个OVR二分类逻辑回归 (C=0.05) + 0.1先验逐类收缩校准"
HONEST_DISCLAIMER = (
    "排列五每期为独立均匀随机开奖，历史统计与机器学习预测不能提高实际中奖概率。"
    "经 7807 期全量前 80% 开发集 15 组模型选型与锁定后 20% Holdout（1562 期）一次性样本外检验，"
    "多重比较校正后与纯随机基准均无统计学显著提升（p_adj >= 0.05），默认保留现有强正则稳健基线，输出仅供统计研究参考。"
)
HOLDOUT_BENCHMARK_META: dict[str, Any] = {
    "n_total": 7807,
    "dev_draws": 6245,
    "holdout_draws": 1562,
    "holdout_range": "22178~26334",
    "n_dev_trials": 15,
    "correction_method": "Bonferroni / Holm-Bonferroni (N=15)",
    "selected_candidate": "T10_MultinomialLR_Exp",
    "selected_pos_top1_rate": 0.1024,
    "selected_pos_top1_pval_raw": 0.5134,
    "selected_pos_top1_pval_adj": 1.0,
    "selected_unord_top1_rate": 0.3656,
    "selected_unord_top1_pval_raw": 0.0743,
    "selected_unord_top1_pval_adj": 1.0,
    "baseline_freq_pos_top1_rate": 0.1008,
    "baseline_freq_pos_top1_pval_adj": 1.0,
    "current_ovr_pos_top1_rate": 0.1032,
    "current_ovr_pos_top1_pval_adj": 1.0,
    "is_significant": False,
    "conclusion": "无显著提升（保留现行强正则基线）",
}


def _wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """计算二项命中率的 95% Wilson 置信区间 [low, high]。"""
    if total <= 0:
        return [0.0, 1.0]
    p = hits / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    """对一组原始 p 值执行 Holm-Bonferroni step-down 多重比较校正。"""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    prev_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        prev_max = max(prev_max, val)
        adj[idx] = prev_max
    return adj

# 不看位置（不定位）严格数学随机基准（基于前四位独立均匀抽取 10^4 种等可能组合的精确值）
UNORDERED_BASE_RATE = 1.0 - 0.9**4  # 0.3439
UNORDERED_TOP2_BASE = 1.0 - 0.8**4  # 0.5904
UNORDERED_TOP3_BASE = 1.0 - 0.7**4  # 0.7599
UNORDERED_TOP4_BASE = 1.0 - 0.6**4  # 0.8704
# 4 个不重复候选数字中，至少命中 2 / 3 个不重复开奖数字的精确容斥概率：
# P(M>=2) = 1 - 0.6^4 - 4*(0.7^4 - 0.6^4) = 0.4284; P(M>=3) = 4*(0.9^4 - 3*0.8^4 + 3*0.7^4 - 0.6^4) + 24/10000 = 0.0744
UNORDERED_TOP4_HIT2PLUS_BASE = 0.4284
UNORDERED_TOP4_HIT3PLUS_BASE = 0.0744
UNORDERED_TOP4_AVG_UNIQUE_BASE = 4.0 * UNORDERED_BASE_RATE  # 1.3756
UNIFORM_BINARY_LOGLOSS = float(
    -(
        UNORDERED_BASE_RATE * math.log(UNORDERED_BASE_RATE)
        + (1.0 - UNORDERED_BASE_RATE) * math.log(1.0 - UNORDERED_BASE_RATE)
    )
)
UNORDERED_STRATEGY_DESC = "跨位置多标签二分类集成（不定位出现概率）+ Beta先验收缩校准"

CROSS_FEATURES = [
    "前一期和值",
    "前一期跨度",
    "前一期奇数个数",
    "前一期大数个数",
    "前一期0路个数",
    "前一期1路个数",
]


def _position_feature_names(pos_idx: int) -> list[str]:
    """返回指定位置（1..4）对应的 39 维紧凑因果特征列名。"""
    base = [
        f"前一期号码{pos_idx}",
        f"前二期号码{pos_idx}",
        f"前一期_位置{pos_idx}_差值",
        f"位置{pos_idx}_重号",
        f"位置{pos_idx}_邻号",
        f"位置{pos_idx}_0路",
        f"位置{pos_idx}_1路",
        f"位置{pos_idx}_奇数",
        f"位置{pos_idx}_大数",
        f"位置{pos_idx}_近10期均值",
        f"位置{pos_idx}_近10期标准差",
        f"位置{pos_idx}_前一期近10频",
        f"位置{pos_idx}_前一期近30频",
    ]
    om_cols = [f"位置{pos_idx}_遗漏_{d}" for d in ALL_DIGITS]
    f30_cols = [f"位置{pos_idx}_近30频_{d}" for d in ALL_DIGITS]
    return [*base, *CROSS_FEATURES, *om_cols, *f30_cols]


POS_FEATURE_COLS: dict[int, list[str]] = {
    i: _position_feature_names(i) for i in range(1, 5)
}
FEATURES: list[str] = [
    *CROSS_FEATURES,
    *[
        col
        for i in range(1, 5)
        for col in POS_FEATURE_COLS[i]
        if col not in CROSS_FEATURES
    ],
]


def load_chronological_dataframe(
    json_path: Path = JSON_PATH,
    train_window: int | None = 90,
    full_history: bool = False,
    use_full_cache: bool = False,
) -> pd.DataFrame:
    """加载历史开奖数据并按时间升序（从旧到新）整理为前四位 DataFrame。"""
    source_meta: dict[str, Any]
    if use_full_cache or full_history:
        records, cache_meta = load_full_history_with_meta(
            refresh=bool(full_history and not use_full_cache),
            out_dir=DATA_DIR,
        )
        source_meta = {
            "source": cache_meta.get("source", "cache"),
            "error": cache_meta.get("error"),
            "n_records": len(records),
            "validation": cache_meta.get("validation"),
        }
        rows = [
            {
                "期号": rec.issue,
                "日期": rec.opentime,
                "号码1": rec.digits[0],
                "号码2": rec.digits[1],
                "号码3": rec.digits[2],
                "号码4": rec.digits[3],
            }
            for rec in records
        ]
    else:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        rows = [
            {
                "期号": item["issue"],
                "日期": item["opentime"],
                "号码1": int(item["digits"][0]),
                "号码2": int(item["digits"][1]),
                "号码3": int(item["digits"][2]),
                "号码4": int(item["digits"][3]),
            }
            for item in raw
            if len(item.get("digits") or []) >= 4
        ]
        source_meta = {
            "source": "local_90_json",
            "error": None,
            "n_records": len(rows),
            "json_path": str(json_path),
        }
    if not rows:
        raise ValueError("未加载到有效历史开奖数据。")
    df = pd.DataFrame(rows)
    df["日期"] = pd.to_datetime(df["日期"])
    # 必须按时间升序排列，否则滞后特征与时序切分会发生未来数据泄漏
    df = df.sort_values(["日期", "期号"], ascending=[True, True]).reset_index(drop=True)

    if not (full_history or use_full_cache) and train_window is not None and train_window > 0 and len(df) > train_window:
        df = df.iloc[-train_window:].reset_index(drop=True)
    df.attrs["data_source_meta"] = source_meta
    return df


def _causal_omissions_and_freqs(series: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """严格因果地计算每一行 t 仅基于历史索引 < t 的 0-9 对数遗漏与近 10/30 期平滑频率。"""
    n = len(series)
    om = np.zeros((n, 10), dtype=float)
    f10 = np.zeros((n, 10), dtype=float)
    f30 = np.zeros((n, 10), dtype=float)

    # 初始遗漏设为几何期望附近，避免早期样本出现极端跳变
    last_seen = np.full(10, -10, dtype=int)
    hist: list[int] = []
    c10 = np.zeros(10, dtype=float)
    c30 = np.zeros(10, dtype=float)

    for t in range(n):
        ages = np.clip(t - last_seen - 1, 0, 60).astype(float)
        om[t] = np.log1p(ages)

        w10 = min(len(hist), 10)
        f10[t] = (c10 + 1.0) / (w10 + 10.0)
        w30 = min(len(hist), 30)
        f30[t] = (c30 + 3.0) / (w30 + 30.0)

        val = series[t]
        if not np.isnan(val):
            d = int(val)
            last_seen[d] = t
            hist.append(d)
            c10[d] += 1.0
            if len(hist) > 10:
                c10[hist[-11]] -= 1.0
            c30[d] += 1.0
            if len(hist) > 30:
                c30[hist[-31]] -= 1.0

    return om, f10, f30


def build_features(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """构造严格无未来泄漏、训练与预测同路径的紧凑时序特征矩阵 X、目标 y 及下一期预测特征行。"""
    if len(df_raw) < 3:
        raise ValueError("历史样本不足以构造滞后特征。")

    n_raw = len(df_raw)
    next_date = pd.to_datetime(df_raw.iloc[-1]["日期"]) + pd.Timedelta(days=1)
    digits = np.full((n_raw + 1, 4), np.nan, dtype=float)
    for j in range(4):
        digits[:n_raw, j] = df_raw[f"号码{j + 1}"].to_numpy(dtype=float)

    # 跨位置严格滞后一期（shift(1)）特征
    lag1_all = np.vstack([np.full((1, 4), np.nan, dtype=float), digits[:-1, :]])
    lag1_safe = np.where(np.isnan(lag1_all), 0.0, lag1_all)

    feat_dict: dict[str, np.ndarray] = {
        "前一期和值": np.sum(lag1_safe, axis=1),
        "前一期跨度": np.max(lag1_safe, axis=1) - np.min(lag1_safe, axis=1),
        "前一期奇数个数": np.sum((lag1_safe.astype(int) % 2) == 1, axis=1).astype(float),
        "前一期大数个数": np.sum(lag1_safe >= 5.0, axis=1).astype(float),
        "前一期0路个数": np.sum((lag1_safe.astype(int) % 3) == 0, axis=1).astype(float),
        "前一期1路个数": np.sum((lag1_safe.astype(int) % 3) == 1, axis=1).astype(float),
    }

    rows_idx = np.arange(n_raw + 1)
    for idx in range(1, 5):
        s = digits[:, idx - 1]
        om, f10, f30 = _causal_omissions_and_freqs(s)

        lag1 = np.concatenate([[np.nan], s[:-1]])
        lag2 = np.concatenate([[np.nan, np.nan], s[:-2]])
        lag1_safe_p = np.where(np.isnan(lag1), 0.0, lag1)
        lag2_safe_p = np.where(np.isnan(lag2), 0.0, lag2)
        lag1_int = lag1_safe_p.astype(int)

        s1_ser = pd.Series(lag1)
        r10_mean = s1_ser.rolling(10, min_periods=2).mean().fillna(4.5).to_numpy(dtype=float)
        r10_std = s1_ser.rolling(10, min_periods=2).std().fillna(0.0).to_numpy(dtype=float)

        feat_dict[f"前一期号码{idx}"] = lag1_safe_p
        feat_dict[f"前二期号码{idx}"] = lag2_safe_p
        feat_dict[f"前一期_位置{idx}_差值"] = lag1_safe_p - lag2_safe_p
        feat_dict[f"位置{idx}_重号"] = (lag1_safe_p == lag2_safe_p).astype(float)
        feat_dict[f"位置{idx}_邻号"] = (np.abs(lag1_safe_p - lag2_safe_p) == 1.0).astype(float)
        feat_dict[f"位置{idx}_0路"] = ((lag1_int % 3) == 0).astype(float)
        feat_dict[f"位置{idx}_1路"] = ((lag1_int % 3) == 1).astype(float)
        feat_dict[f"位置{idx}_奇数"] = ((lag1_int % 2) == 1).astype(float)
        feat_dict[f"位置{idx}_大数"] = (lag1_safe_p >= 5.0).astype(float)
        feat_dict[f"位置{idx}_近10期均值"] = r10_mean
        feat_dict[f"位置{idx}_近10期标准差"] = r10_std
        feat_dict[f"位置{idx}_前一期近10频"] = f10[rows_idx, lag1_int]
        feat_dict[f"位置{idx}_前一期近30频"] = f30[rows_idx, lag1_int]

        for d in ALL_DIGITS:
            feat_dict[f"位置{idx}_遗漏_{d}"] = om[:, d]
            feat_dict[f"位置{idx}_近30频_{d}"] = f30[:, d]

    full_feat_df = pd.DataFrame(feat_dict)[FEATURES]
    # 前 2 行缺少 lag2，从索引 2 开始为严格因果有效历史样本
    X = full_feat_df.iloc[2:n_raw].reset_index(drop=True).astype(float)
    y = df_raw.iloc[2:n_raw][TARGET_COLS].astype(int).reset_index(drop=True)
    predict_df = full_feat_df.iloc[[n_raw]].reset_index(drop=True).astype(float)

    if predict_df.isna().any().any() or X.isna().any().any():
        raise ValueError("历史样本不足以构造无缺失预测特征。")

    return X, y, predict_df, next_date.strftime("%Y-%m-%d")


def build_unordered_features(
    df_raw: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造严格因果（仅使用 < t 历史）的跨位置不定位多标签面板特征。

    返回:
      - X_hist: shape (n_raw - 2, 10, 19)，每一期对 0-9 十个数字各自的全局因果特征
      - Y_hist: shape (n_raw - 2, 10)，二值标签 y_{t,d} = I(d 出现在第 t 期前四位中)
      - X_next: shape (1, 10, 19)，下一期 0-9 十个数字的全局因果特征
    """
    if len(df_raw) < 3:
        raise ValueError("历史样本不足以构造不定位滞后特征。")

    n_raw = len(df_raw)
    digits = np.zeros((n_raw, 4), dtype=int)
    for j in range(4):
        digits[:, j] = df_raw[f"号码{j + 1}"].to_numpy(dtype=int)

    pres = np.zeros((n_raw + 1, 10), dtype=float)
    mult = np.zeros((n_raw + 1, 10), dtype=float)
    for t in range(n_raw):
        for j in range(4):
            d = digits[t, j]
            pres[t, d] = 1.0
            mult[t, d] += 1.0

    # 严格因果：行 t 只读取 0 .. t-1 的出现记录
    om = np.zeros((n_raw + 1, 10), dtype=float)
    f5 = np.zeros((n_raw + 1, 10), dtype=float)
    f15 = np.zeros((n_raw + 1, 10), dtype=float)
    f30 = np.zeros((n_raw + 1, 10), dtype=float)
    f60 = np.zeros((n_raw + 1, 10), dtype=float)

    # 几何期望遗漏约为 (1 - 0.3439) / 0.3439 ≈ 1.9 期
    last_seen = np.full(10, -3, dtype=int)
    c5 = np.zeros(10, dtype=float)
    c15 = np.zeros(10, dtype=float)
    c30 = np.zeros(10, dtype=float)
    c60 = np.zeros(10, dtype=float)

    for t in range(n_raw + 1):
        ages = np.clip(t - last_seen - 1, 0, 40).astype(float)
        om[t] = np.log1p(ages)

        w5, w15, w30, w60 = min(t, 5), min(t, 15), min(t, 30), min(t, 60)
        f5[t] = (c5 + 5.0 * UNORDERED_BASE_RATE) / (w5 + 5.0)
        f15[t] = (c15 + 10.0 * UNORDERED_BASE_RATE) / (w15 + 10.0)
        f30[t] = (c30 + 15.0 * UNORDERED_BASE_RATE) / (w30 + 15.0)
        f60[t] = (c60 + 20.0 * UNORDERED_BASE_RATE) / (w60 + 20.0)

        if t < n_raw:
            row_p = pres[t]
            last_seen[row_p > 0.5] = t
            c5 += row_p
            if t >= 5:
                c5 -= pres[t - 5]
            c15 += row_p
            if t >= 15:
                c15 -= pres[t - 15]
            c30 += row_p
            if t >= 30:
                c30 -= pres[t - 30]
            c60 += row_p
            if t >= 60:
                c60 -= pres[t - 60]

    lag1_p = np.vstack([np.zeros((1, 10), dtype=float), pres[:-1]])
    lag2_p = np.vstack([np.zeros((2, 10), dtype=float), pres[:-2]])
    lag1_m = np.vstack([np.zeros((1, 10), dtype=float), mult[:-1]])
    left_nb = np.roll(lag1_p, 1, axis=1)
    right_nb = np.roll(lag1_p, -1, axis=1)
    nb_cnt = left_nb + right_nb
    momentum = f5 - f30

    lag1_digits = np.vstack([np.zeros((1, 4), dtype=int), digits])
    uniq_cnt = np.array([len(set(row.tolist())) for row in lag1_digits], dtype=float)[:, None]
    d_sum = np.sum(lag1_digits, axis=1, keepdims=True).astype(float)
    d_span = (
        np.max(lag1_digits, axis=1, keepdims=True) - np.min(lag1_digits, axis=1, keepdims=True)
    ).astype(float)
    d_odd = np.sum((lag1_digits % 2) == 1, axis=1, keepdims=True).astype(float)
    d_big = np.sum(lag1_digits >= 5, axis=1, keepdims=True).astype(float)
    d_r0 = np.sum((lag1_digits % 3) == 0, axis=1, keepdims=True).astype(float)
    d_r1 = np.sum((lag1_digits % 3) == 1, axis=1, keepdims=True).astype(float)

    def _bc(arr: np.ndarray) -> np.ndarray:
        return np.broadcast_to(arr, (n_raw + 1, 10))

    feats = np.stack(
        [
            om,
            f5,
            f15,
            f30,
            f60,
            momentum,
            lag1_p,
            lag2_p,
            lag1_m,
            left_nb,
            right_nb,
            nb_cnt,
            _bc(uniq_cnt),
            _bc(d_sum),
            _bc(d_span),
            _bc(d_odd),
            _bc(d_big),
            _bc(d_r0),
            _bc(d_r1),
        ],
        axis=-1,
    )
    return feats[2:n_raw].copy(), pres[2:n_raw].copy(), feats[n_raw : n_raw + 1].copy()


def _align_proba_10(raw_probs: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """将分类器概率对齐到 0-9 十类列，未见类别置 0（交由先验收缩平滑处理，彻底消除 1e-6 爆炸）。"""
    full = np.zeros((len(raw_probs), 10), dtype=float)
    for col_idx, cls_val in enumerate(classes):
        cls_int = int(cls_val)
        if 0 <= cls_int <= 9:
            full[:, cls_int] = np.clip(raw_probs[:, col_idx], 0.0, 1.0)
    row_sums = full.sum(axis=1, keepdims=True)
    zero_mask = row_sums[:, 0] <= 0.0
    if np.any(zero_mask):
        full[zero_mask] = 0.1
        row_sums = full.sum(axis=1, keepdims=True)
    return full / row_sums


def apply_uniform_shrinkage(probs: np.ndarray, alpha: float) -> np.ndarray:
    """均匀先验收缩校准：p' = (1 - alpha) * p + alpha * 0.1。"""
    p = (1.0 - alpha) * probs + alpha * 0.1
    p = np.clip(p, 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def fit_shrinkage_alpha(
    oof_probs: np.ndarray,
    y_oof: np.ndarray,
    alpha_max: float = SHRINKAGE_ALPHA_MAX,
) -> tuple[float, float]:
    """在样本外折（OOF）上最小化 10 类 LogLoss，求解最优均匀先验收缩系数 alpha。"""
    y_idx = y_oof.astype(int)
    p_true = oof_probs[np.arange(len(y_idx)), y_idx]

    def loss_fn(a: float) -> float:
        q = (1.0 - a) * p_true + a * 0.1
        return float(-np.mean(np.log(np.maximum(q, 1e-12))))

    res = minimize_scalar(loss_fn, bounds=(0.0, alpha_max), method="bounded")
    alpha_opt = float(res.x)
    return alpha_opt, loss_fn(alpha_opt)


def _binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    """二分类对数损失（支持任意同形数组）。"""
    p = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def apply_binary_shrinkage(probs: np.ndarray, alpha: float) -> np.ndarray:
    """二分类出现概率向真实随机基准 0.3439 做收缩校准。"""
    return np.clip((1.0 - alpha) * probs + alpha * UNORDERED_BASE_RATE, 1e-12, 1.0 - 1e-12)


def fit_binary_shrinkage_alpha(
    oof_probs: np.ndarray,
    y_oof: np.ndarray,
    alpha_max: float = SHRINKAGE_ALPHA_MAX,
) -> tuple[float, float]:
    """在 OOF 二分类标签上最小化 Binary LogLoss，求解最优收缩系数 alpha。"""

    def loss_fn(a: float) -> float:
        return _binary_log_loss(y_oof, apply_binary_shrinkage(oof_probs, a))

    res = minimize_scalar(loss_fn, bounds=(0.0, alpha_max), method="bounded")
    alpha_opt = float(res.x)
    return alpha_opt, loss_fn(alpha_opt)


def make_safe_ts_splits(
    n_samples: int,
    n_splits: int = 4,
    min_train: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """构造保底最小训练样本数的扩展窗口 TimeSeriesSplit，避免早期折类别严重缺失。"""
    if min_train is None:
        min_train = max(28, int(n_samples * 0.45))
    if n_samples <= min_train + n_splits:
        min_train = max(14, n_samples // 2)
    available = max(2, n_samples - min_train)
    test_size = max(4, available // n_splits)
    eff_splits = min(n_splits, max(2, available // test_size))
    if eff_splits * test_size >= n_samples:
        test_size = max(1, (n_samples - 1) // max(2, eff_splits))
        eff_splits = min(eff_splits, max(2, (n_samples - 1) // test_size))
    tscv = TimeSeriesSplit(n_splits=eff_splits, test_size=test_size)
    return list(tscv.split(np.arange(n_samples)))


class _DirichletFreqModel:
    """Dirichlet 均匀先验平滑经验频率模型。"""

    uses_lag1 = False

    def __init__(self, prior_strength: float = 20.0):
        self.prior_strength = prior_strength
        self.probs_ = np.full(10, 0.1, dtype=float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_DirichletFreqModel":
        counts = np.bincount(y.astype(int), minlength=10).astype(float)
        self.probs_ = (counts + self.prior_strength * 0.1) / (len(y) + self.prior_strength)
        return self

    def predict_proba_10(self, X: np.ndarray) -> np.ndarray:
        return np.tile(self.probs_, (len(X), 1))


class _SmoothedMarkov1Model:
    """一阶马尔可夫转移模型 P(d_t | d_{t-1})，向经验分布做 Dirichlet 收缩。"""

    uses_lag1 = True

    def __init__(self, prior_strength: float = 20.0):
        self.prior_strength = prior_strength
        self.trans_ = np.full((10, 10), 0.1, dtype=float)

    def fit(self, lag1: np.ndarray, y: np.ndarray) -> "_SmoothedMarkov1Model":
        lag1_i = np.clip(lag1.astype(int), 0, 9)
        y_i = y.astype(int)
        global_cnt = np.bincount(y_i, minlength=10).astype(float)
        base_prior = (global_cnt + 1.0) / (len(y_i) + 10.0)

        mat = np.zeros((10, 10), dtype=float)
        np.add.at(mat, (lag1_i, y_i), 1.0)
        row_totals = mat.sum(axis=1, keepdims=True)
        self.trans_ = (mat + self.prior_strength * base_prior[None, :]) / (
            row_totals + self.prior_strength
        )
        return self

    def predict_proba_10(self, lag1: np.ndarray) -> np.ndarray:
        return self.trans_[np.clip(lag1.astype(int), 0, 9)]


class _SklearnProbModel:
    """封装折内标准化与 10 类对齐的轻量概率分类器。"""

    uses_lag1 = False

    def __init__(self, factory: Callable[[], Any], scale: bool = True):
        self.factory = factory
        self.scale = scale
        self.model_: Any = None
        self._single_class: int | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_SklearnProbModel":
        uniq = np.unique(y)
        if len(uniq) < 2:
            self._single_class = int(uniq[0])
            self.model_ = None
            return self
        self._single_class = None
        est = self.factory()
        self.model_ = Pipeline([("scaler", StandardScaler()), ("clf", est)]) if self.scale else est
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(X, y)
        return self

    def predict_proba_10(self, X: np.ndarray) -> np.ndarray:
        if self._single_class is not None:
            probs = np.zeros((len(X), 10), dtype=float)
            probs[:, self._single_class] = 1.0
            return probs
        clf = self.model_.named_steps["clf"] if isinstance(self.model_, Pipeline) else self.model_
        raw = self.model_.predict_proba(X)
        return _align_proba_10(raw, clf.classes_)


# 注：原未使用的多模型定位集成冗余代码（_model_pool / _tune_position_ensemble / _fit_position_models / _predict_position_ensemble）已清理，
# 当前定位主模型固定采用下方经消融与严格样本外验证的 _OVR10DigitModel。


def _fit_binary_shrinkage_prior(
    oof_probs: np.ndarray,
    y_oof: np.ndarray,
    prior: float = OVR_PRIOR_PROB,
    alpha_max: float = SHRINKAGE_ALPHA_MAX,
) -> tuple[float, float]:
    """针对单数字二分类 OOF 概率求解向先验 prior 收缩的最优系数 alpha。"""

    def loss_fn(a: float) -> float:
        q = np.clip((1.0 - a) * oof_probs + a * prior, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_oof * np.log(q) + (1.0 - y_oof) * np.log(1.0 - q)))

    res = minimize_scalar(loss_fn, bounds=(0.0, alpha_max), method="bounded")
    return float(res.x), float(res.fun)


class _OVR10DigitModel:
    """每位 10 个 One-vs-Rest 二分类逻辑回归（C=0.05）+ OOF 0.1 先验逐类收缩校准。"""

    def __init__(
        self,
        c_val: float = OVR_C_VALUE,
        prior: float = OVR_PRIOR_PROB,
        alpha_max: float = SHRINKAGE_ALPHA_MAX,
    ):
        self.c_val = c_val
        self.prior = prior
        self.alpha_max = alpha_max
        self.models_: list[Any] = []
        self.const_probs_: list[float | None] = []
        self.alphas_: list[float] = [0.5] * 10

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=self.c_val, max_iter=300, random_state=42)),
            ]
        )

    def tune_oof(self, X_tr: np.ndarray, y_tr: np.ndarray) -> dict[str, Any]:
        """在时序折上拟合 0-9 各数字的 OOF 收缩系数，并采用严格嵌套因果 OOF 评估无乐观偏差的 CV LogLoss。"""
        n = len(X_tr)
        splits = make_safe_ts_splits(n, n_splits=4, min_train=max(28, int(n * 0.45)))
        oof_idx = np.concatenate([va for _, va in splits])
        y_oof = y_tr[oof_idx]

        emp_losses: list[float] = []
        for tr, va in splits:
            cnt = np.bincount(y_tr[tr], minlength=10).astype(float)
            freq_p = (cnt + 1.0) / (cnt.sum() + 10.0)
            emp_losses.append(float(log_loss(y_tr[va], np.tile(freq_p, (len(va), 1)), labels=ALL_DIGITS)))
        baseline_logloss = float(np.mean(emp_losses))

        # 逐折收集 0-9 原始 OOF 概率
        k_folds = len(splits)
        fold_raw: list[np.ndarray] = [np.zeros((len(va), 10), dtype=float) for _, va in splits]
        for d in range(10):
            y_bin = (y_tr == d).astype(int)
            for k, (tr, va) in enumerate(splits):
                yb_tr = y_bin[tr]
                if len(np.unique(yb_tr)) < 2:
                    fold_raw[k][:, d] = float(yb_tr[0])
                else:
                    pipe = self._build_pipeline()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pipe.fit(X_tr[tr], yb_tr)
                    fold_raw[k][:, d] = pipe.predict_proba(X_tr[va])[:, 1]

        # 严格嵌套因果校准：折 k >= 1 仅用折 0..k-1 拟合 alpha_d，避免同折拟合评估的乐观偏差
        nested_folds: list[np.ndarray] = []
        for k, (_, va) in enumerate(splits):
            cal_k = np.zeros((len(va), 10), dtype=float)
            if k == 0:
                a_neutral = 0.5
                cal_k = np.clip((1.0 - a_neutral) * fold_raw[k] + a_neutral * self.prior, 1e-12, 1.0)
            else:
                prior_raw = np.vstack(fold_raw[:k])
                prior_y = np.concatenate([y_tr[splits[j][1]] for j in range(k)])
                for d in range(10):
                    a_kd, _ = _fit_binary_shrinkage_prior(
                        prior_raw[:, d],
                        (prior_y == d).astype(int),
                        prior=self.prior,
                        alpha_max=self.alpha_max,
                    )
                    cal_k[:, d] = np.clip((1.0 - a_kd) * fold_raw[k][:, d] + a_kd * self.prior, 1e-12, 1.0)
            cal_k /= cal_k.sum(axis=1, keepdims=True)
            nested_folds.append(cal_k)

        oof_cal = np.vstack(nested_folds)
        if k_folds >= 2:
            nested_eval_cal = np.vstack(nested_folds[1:])
            nested_eval_y = np.concatenate([y_tr[splits[j][1]] for j in range(1, k_folds)])
            ens_cv_ll = float(log_loss(nested_eval_y, nested_eval_cal, labels=ALL_DIGITS))
        else:
            ens_cv_ll = float(log_loss(y_oof, oof_cal, labels=ALL_DIGITS))

        # 最终用于下一期预测的 alpha 在全量 OOF 折上拟合
        all_raw = np.vstack(fold_raw)
        alphas: list[float] = []
        digit_cv_lls: list[float] = []
        for d in range(10):
            y_bin_oof = (y_oof == d).astype(int)
            alpha_d, bin_ll_d = _fit_binary_shrinkage_prior(
                all_raw[:, d], y_bin_oof, prior=self.prior, alpha_max=self.alpha_max
            )
            alphas.append(alpha_d)
            digit_cv_lls.append(bin_ll_d)

        eff_alpha = float(np.mean(alphas))
        self.alphas_ = alphas

        return {
            "alphas": alphas,
            "digit_cv_lls": digit_cv_lls,
            "ens_cv_ll": ens_cv_ll,
            "baseline_logloss": baseline_logloss,
            "eff_alpha": eff_alpha,
            "oof_ens": oof_cal,
        }

    def fit_only(self, X_tr: np.ndarray, y_tr: np.ndarray) -> "_OVR10DigitModel":
        """在当前训练窗口全量拟合 10 个 OVR 二分类逻辑回归模型。"""
        self.models_ = []
        self.const_probs_ = []
        for d in range(10):
            yb = (y_tr == d).astype(int)
            if len(np.unique(yb)) < 2:
                self.models_.append(None)
                self.const_probs_.append(float(yb[0]))
            else:
                pipe = self._build_pipeline()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(X_tr, yb)
                self.models_.append(pipe)
                self.const_probs_.append(None)
        return self

    def predict_proba_10(self, X_te: np.ndarray) -> np.ndarray:
        """输出逐类收缩并归一化后的 (N, 10) 定位概率分布。"""
        out = np.zeros((len(X_te), 10), dtype=float)
        for d in range(10):
            if self.const_probs_[d] is not None:
                p_raw = np.full(len(X_te), self.const_probs_[d], dtype=float)
            else:
                p_raw = self.models_[d].predict_proba(X_te)[:, 1]
            a = self.alphas_[d]
            out[:, d] = np.clip((1.0 - a) * p_raw + a * self.prior, 1e-12, 1.0)
        out /= out.sum(axis=1, keepdims=True)
        return out


class _BetaPriorBinaryModel:
    """每数字独立 Beta 先验平滑的不定位出现概率模型。"""

    def __init__(self, prior_strength: float = 20.0):
        self.prior_strength = prior_strength
        self.probs_ = np.full(10, UNORDERED_BASE_RATE, dtype=float)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "_BetaPriorBinaryModel":
        self.probs_ = (Y.sum(axis=0) + self.prior_strength * UNORDERED_BASE_RATE) / (
            len(Y) + self.prior_strength
        )
        return self

    def predict_proba_present(self, X: np.ndarray) -> np.ndarray:
        return np.tile(self.probs_, (len(X), 1))


class _MarkovPresenceBinaryModel:
    """每数字一阶出现/未出现状态转移概率模型 P(y_{t,d}=1 | y_{t-1,d})。"""

    def __init__(self, prior_strength: float = 15.0):
        self.prior_strength = prior_strength
        self.p0_ = np.full(10, UNORDERED_BASE_RATE, dtype=float)
        self.p1_ = np.full(10, UNORDERED_BASE_RATE, dtype=float)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "_MarkovPresenceBinaryModel":
        # 特征索引 6 为 lag1_present
        l1 = X[:, :, 6]
        for d in range(10):
            base = (float(Y[:, d].sum()) + 10.0 * UNORDERED_BASE_RATE) / (len(Y) + 10.0)
            m0 = l1[:, d] < 0.5
            m1 = ~m0
            self.p0_[d] = (float(Y[m0, d].sum()) + self.prior_strength * base) / (
                float(m0.sum()) + self.prior_strength
            )
            self.p1_[d] = (float(Y[m1, d].sum()) + self.prior_strength * base) / (
                float(m1.sum()) + self.prior_strength
            )
        return self

    def predict_proba_present(self, X: np.ndarray) -> np.ndarray:
        l1 = X[:, :, 6]
        return np.where(l1 >= 0.5, self.p1_[None, :], self.p0_[None, :])


class _PooledPanelBinaryModel:
    """跨 0-9 十个数字池化训练的共享面板二分类器（10x 样本利用率 + 极速拟合）。"""

    def __init__(self, factory: Callable[[], Any], scale: bool = True):
        self.factory = factory
        self.scale = scale
        self.model_: Any = None
        self._const_prob: float | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "_PooledPanelBinaryModel":
        n, _, f = X.shape
        X2 = X.reshape(n * 10, f)
        y2 = Y.reshape(n * 10).astype(int)
        uniq = np.unique(y2)
        if len(uniq) < 2:
            self._const_prob = float(uniq[0])
            self.model_ = None
            return self
        self._const_prob = None
        est = self.factory()
        self.model_ = Pipeline([("scaler", StandardScaler()), ("clf", est)]) if self.scale else est
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(X2, y2)
        return self

    def predict_proba_present(self, X: np.ndarray) -> np.ndarray:
        n, _, f = X.shape
        if self._const_prob is not None:
            return np.full((n, 10), self._const_prob, dtype=float)
        probs = self.model_.predict_proba(X.reshape(n * 10, f))[:, 1]
        return probs.reshape(n, 10)


def _unordered_model_pool() -> list[tuple[str, Callable[[], Any]]]:
    """返回经过消融验证的 6 个快速正则不定位出现概率模型（可额外融合 PosUnion 信号）。"""
    return [
        ("BetaPrior", lambda: _BetaPriorBinaryModel(prior_strength=20.0)),
        ("MarkovPresence", lambda: _MarkovPresenceBinaryModel(prior_strength=15.0)),
        (
            "PanelLR(C=0.02)",
            lambda: _PooledPanelBinaryModel(
                lambda: LogisticRegression(C=0.02, max_iter=300, random_state=42),
                scale=True,
            ),
        ),
        (
            "PanelLR(C=0.1)",
            lambda: _PooledPanelBinaryModel(
                lambda: LogisticRegression(C=0.1, max_iter=300, random_state=42),
                scale=True,
            ),
        ),
        (
            "PanelExtraTrees",
            lambda: _PooledPanelBinaryModel(
                lambda: ExtraTreesClassifier(
                    n_estimators=50,
                    max_depth=4,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=1,
                ),
                scale=False,
            ),
        ),
        (
            "PanelRandomForest",
            lambda: _PooledPanelBinaryModel(
                lambda: RandomForestClassifier(
                    n_estimators=50,
                    max_depth=4,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=1,
                ),
                scale=False,
            ),
        ),
    ]


def _positional_union_prob(pos_probs: np.ndarray) -> np.ndarray:
    """将 4 个位置概率矩阵 (4, ..., 10) 合并为不定位至少出现一次概率 1 - prod_p (1 - P_p(d))。"""
    return np.clip(1.0 - np.prod(1.0 - np.clip(pos_probs, 0.0, 1.0), axis=0), 1e-12, 1.0 - 1e-12)


def _tune_unordered_ensemble(
    X_unord: np.ndarray,
    Y_unord: np.ndarray,
    pool: list[tuple[str, Callable[[], Any]]],
    pos_union_oof: np.ndarray | None = None,
) -> dict[str, Any]:
    """在相同时序折上评估不定位多标签模型池（含 PosUnion 融合信号），采用严格嵌套因果 OOF 消除元参数乐观偏差。"""
    n = len(X_unord)
    splits = make_safe_ts_splits(n, n_splits=4, min_train=max(28, int(n * 0.45)))
    oof_idx = np.concatenate([va for _, va in splits])
    y_oof = Y_unord[oof_idx]
    k_folds = len(splits)

    emp_losses: list[float] = []
    for tr, va in splits:
        emp_p = (Y_unord[tr].sum(axis=0) + 2.0 * UNORDERED_BASE_RATE) / (len(tr) + 2.0)
        emp_losses.append(_binary_log_loss(Y_unord[va], np.tile(emp_p, (len(va), 1))))
    empirical_logloss = float(np.mean(emp_losses))

    names: list[str] = []
    raw_by_model: list[list[np.ndarray]] = []

    for m_name, factory in pool:
        fold_preds: list[np.ndarray] = []
        for tr, va in splits:
            mdl = factory().fit(X_unord[tr], Y_unord[tr])
            fold_preds.append(mdl.predict_proba_present(X_unord[va]))
        names.append(m_name)
        raw_by_model.append(fold_preds)

    has_union = pos_union_oof is not None and pos_union_oof.shape == y_oof.shape
    if has_union:
        assert pos_union_oof is not None
        union_folds: list[np.ndarray] = []
        offset = 0
        for _, va in splits:
            flen = len(va)
            union_folds.append(pos_union_oof[offset : offset + flen])
            offset += flen
        names.append("PosUnion")
        raw_by_model.append(union_folds)

    n_models = len(names)
    # 严格嵌套因果校准：折 k >= 1 的 alpha 与模型评估仅使用先验折 0..k-1
    nested_cal: list[list[np.ndarray]] = [[] for _ in range(n_models)]
    nested_fold_lls: list[list[float]] = [[] for _ in range(n_models)]
    alphas: list[float] = []
    cv_lls: list[float] = []

    for m_idx in range(n_models):
        for k, (_, va) in enumerate(splits):
            if k == 0:
                cal_k = apply_binary_shrinkage(raw_by_model[m_idx][k], 0.5)
                nested_cal[m_idx].append(cal_k)
            else:
                prior_raw = np.vstack(raw_by_model[m_idx][:k])
                prior_y = np.vstack([Y_unord[splits[j][1]] for j in range(k)])
                a_mk, _ = fit_binary_shrinkage_alpha(prior_raw, prior_y, alpha_max=SHRINKAGE_ALPHA_MAX)
                cal_k = apply_binary_shrinkage(raw_by_model[m_idx][k], a_mk)
                nested_cal[m_idx].append(cal_k)
                nested_fold_lls[m_idx].append(_binary_log_loss(Y_unord[va], cal_k))

        all_raw_m = np.vstack(raw_by_model[m_idx])
        alpha_final_m, in_sample_ll_m = fit_binary_shrinkage_alpha(
            all_raw_m, y_oof, alpha_max=SHRINKAGE_ALPHA_MAX
        )
        alphas.append(alpha_final_m)
        cv_lls.append(float(np.mean(nested_fold_lls[m_idx])) if nested_fold_lls[m_idx] else in_sample_ll_m)

    # 严格因果嵌套集成评估：折 k=1 用等权，折 k>=2 仅用折 1..k-1 的嵌套 OOF 损失计算 Softmax 权重
    if k_folds >= 2:
        nested_ens_parts: list[np.ndarray] = []
        nested_y_parts: list[np.ndarray] = []
        for k in range(1, k_folds):
            if k == 1:
                w_k = np.full(n_models, 1.0 / n_models, dtype=float)
            else:
                prior_lls = np.asarray(
                    [float(np.mean(nested_fold_lls[m_idx][: k - 1])) for m_idx in range(n_models)],
                    dtype=float,
                )
                rw = np.exp(-UNORDERED_CV_BETA * (prior_lls - float(np.min(prior_lls))))
                w_k = rw / float(np.sum(rw))
            ens_k = np.zeros_like(nested_cal[0][k])
            for m_idx in range(n_models):
                ens_k += float(w_k[m_idx]) * nested_cal[m_idx][k]
            nested_ens_parts.append(ens_k)
            nested_y_parts.append(Y_unord[splits[k][1]])
        ens_cv_ll = _binary_log_loss(np.vstack(nested_y_parts), np.vstack(nested_ens_parts))
    else:
        ens_cv_ll = float(np.mean(cv_lls))

    cv_arr = np.asarray(cv_lls, dtype=float)
    raw_w = np.exp(-UNORDERED_CV_BETA * (cv_arr - float(np.min(cv_arr))))
    weights = raw_w / float(np.sum(raw_w))
    eff_alpha = float(np.dot(weights, np.asarray(alphas, dtype=float)))

    return {
        "names": names,
        "alphas": alphas,
        "cv_lls": cv_lls,
        "weights": weights,
        "ens_cv_ll": ens_cv_ll,
        "empirical_logloss": empirical_logloss,
        "eff_alpha": eff_alpha,
        "has_union": has_union,
    }


def _predict_unordered_ensemble(
    fitted_models: list[Any],
    alphas: list[float],
    weights: np.ndarray,
    X_query: np.ndarray,
    pos_union_query: np.ndarray | None = None,
) -> np.ndarray:
    """结合面板二分类模型与可选 PosUnion 信号输出 (N, 10) 校准后不定位出现概率。"""
    n_base = len(fitted_models)
    ens_probs = np.zeros((len(X_query), 10), dtype=float)
    for i in range(n_base):
        p_raw = fitted_models[i].predict_proba_present(X_query)
        ens_probs += float(weights[i]) * apply_binary_shrinkage(p_raw, alphas[i])
    if len(weights) > n_base and pos_union_query is not None:
        ens_probs += float(weights[n_base]) * apply_binary_shrinkage(pos_union_query, alphas[n_base])
    return np.clip(ens_probs, 1e-12, 1.0 - 1e-12)


def _rank_digits(probs_1d: np.ndarray) -> list[tuple[int, float]]:
    """按概率降序、数字升序确定性排序 0-9。"""
    return sorted(
        ((d, float(probs_1d[d])) for d in range(10)),
        key=lambda kv: (-kv[1], kv[0]),
    )


def _run_walkforward_backtests(
    df_raw: pd.DataFrame,
    X_df: pd.DataFrame,
    y_df: pd.DataFrame,
    X_unord: np.ndarray,
    Y_unord: np.ndarray,
    backtest_draws: int | None = None,
    step: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """在同一严格无泄漏 Walk-Forward 滚动窗口上同步评估定位与不定位两套命中率回测。"""
    n_samples = len(X_df)
    issues = df_raw.iloc[2:]["期号"].astype(str).to_numpy()
    dates = pd.to_datetime(df_raw.iloc[2:]["日期"]).dt.strftime("%Y-%m-%d").to_numpy()

    # 确定回测期数与安全最小训练期数（保证 60 期窗口也可完整跑 30 期回测）
    if backtest_draws is None or backtest_draws <= 0:
        default_cap = 30 if n_samples <= 120 else 60
        min_train_floor = max(24, min(38, int(n_samples * 0.45)))
        n_eval = min(default_cap, max(1, n_samples - min_train_floor))
    else:
        min_train_floor = max(18, min(28, n_samples - 1))
        n_eval = min(int(backtest_draws), max(1, n_samples - min_train_floor))

    eval_start = n_samples - n_eval
    if eval_start < 18:
        raise ValueError("可用于 Walk-Forward 回测的训练样本不足。")

    if step is None or step <= 0:
        if n_eval <= 35:
            retrain_step = 2
            retune_step = 10
        elif n_eval <= 80:
            retrain_step = 4
            retune_step = 16
        else:
            retrain_step = 5
            retune_step = 20
    else:
        retrain_step = max(1, int(step))
        retune_step = max(retrain_step * 4, 10)

    unord_pool = _unordered_model_pool()
    X_pos_all = {i: X_df[POS_FEATURE_COLS[i]].to_numpy(dtype=float) for i in range(1, 5)}
    y_all = {i: y_df[f"号码{i}"].to_numpy(dtype=int) for i in range(1, 5)}

    pos_stats: list[dict[str, Any]] = [
        {"t1": 0, "t3": 0, "t5": 0, "oos_lls": [], "emp_lls": []}
        for _ in range(4)
    ]
    front4_exact_hits = 0
    front4_top3_cover_hits = 0
    front4_top5_cover_hits = 0
    pos_eval_records: list[dict[str, Any]] = []

    # 不定位回测累计器
    u_top1_hits = 0
    u_top2_hits = 0
    u_top3_hits = 0
    u_top4_hits = 0
    u_top4_h2p = 0
    u_top4_h3p = 0
    u_top4_sum_unique = 0
    u_oos_lls: list[float] = []
    u_emp_lls: list[float] = []
    naive_any_hits = 0
    naive_sum_unique = 0
    naive_dup_draws = 0
    naive_sum_multi = 0
    naive_h2p = 0
    naive_h3p = 0
    naive_any_baseline_sum = 0.0
    naive_repeat_events = 0
    naive_repeat_captures = 0
    unord_eval_records: list[dict[str, Any]] = []

    cached_pos_ovr: dict[int, _OVR10DigitModel] = {}
    cached_unord_tune: tuple[list[float], np.ndarray] | None = None
    cached_unord_models: list[Any] | None = None

    for step_i, t in enumerate(range(eval_start, n_samples)):
        train_start = max(0, t - MAX_WF_TRAIN_WINDOW)
        do_tune = (step_i % retune_step == 0) or (len(cached_pos_ovr) < 4) or (cached_unord_tune is None)
        do_fit = (step_i % retrain_step == 0) or (len(cached_pos_ovr) < 4) or (cached_unord_models is None)

        draw_actual: list[int] = []
        draw_pred1: list[int] = []
        draw_t1 = 0
        draw_t3 = 0
        draw_t5 = 0
        draw_pos_probs = np.zeros((4, 10), dtype=float)
        pos_oof_list: list[np.ndarray] = []

        for pos_idx in range(1, 5):
            X_tr = X_pos_all[pos_idx][train_start:t]
            y_tr = y_all[pos_idx][train_start:t]

            X_te = X_pos_all[pos_idx][t : t + 1]
            actual = int(y_all[pos_idx][t])

            if do_tune:
                ovr_mdl = _OVR10DigitModel(c_val=OVR_C_VALUE)
                tuned = ovr_mdl.tune_oof(X_tr, y_tr)
                cached_pos_ovr[pos_idx] = ovr_mdl
                pos_oof_list.append(tuned["oof_ens"])
            if do_fit:
                cached_pos_ovr[pos_idx].fit_only(X_tr, y_tr)

            probs = cached_pos_ovr[pos_idx].predict_proba_10(X_te)[0]
            draw_pos_probs[pos_idx - 1] = probs
            ranked_digits = [d for d, _ in _rank_digits(probs)]

            hit1 = int(actual == ranked_digits[0])
            hit3 = int(actual in ranked_digits[:3])
            hit5 = int(actual in ranked_digits[:5])

            # 严格因果经验频率基线（仅用 t 之前的 y_tr）
            cnt = np.bincount(y_tr, minlength=10).astype(float)
            emp_p = (cnt + 1.0) / (cnt.sum() + 10.0)

            st = pos_stats[pos_idx - 1]
            st["t1"] += hit1
            st["t3"] += hit3
            st["t5"] += hit5
            st["oos_lls"].append(-math.log(max(float(probs[actual]), 1e-12)))
            st["emp_lls"].append(-math.log(max(float(emp_p[actual]), 1e-12)))

            draw_actual.append(actual)
            draw_pred1.append(int(ranked_digits[0]))
            draw_t1 += hit1
            draw_t3 += hit3
            draw_t5 += hit5

        if draw_t1 == 4:
            front4_exact_hits += 1
        if draw_t3 == 4:
            front4_top3_cover_hits += 1
        if draw_t5 == 4:
            front4_top5_cover_hits += 1

        pos_eval_records.append(
            {
                "issue": str(issues[t]),
                "date": str(dates[t]),
                "actual": draw_actual,
                "pred_top1": draw_pred1,
                "top1_hits": int(draw_t1),
                "top3_hits": int(draw_t3),
                "top5_hits": int(draw_t5),
            }
        )

        # 不定位多标签模型（复用完全同期的训练切片 train_start:t 与严格因果 PosUnion）
        Xu_tr = X_unord[train_start:t]
        Yu_tr = Y_unord[train_start:t]
        Xu_te = X_unord[t : t + 1]
        Yu_te = Y_unord[t]

        if do_tune:
            pos_union_oof = _positional_union_prob(np.stack(pos_oof_list, axis=0))
            u_tuned = _tune_unordered_ensemble(Xu_tr, Yu_tr, unord_pool, pos_union_oof=pos_union_oof)
            cached_unord_tune = (u_tuned["alphas"], u_tuned["weights"])
        if do_fit:
            cached_unord_models = [factory().fit(Xu_tr, Yu_tr) for _, factory in unord_pool]

        assert cached_unord_tune is not None and cached_unord_models is not None
        u_alphas, u_weights = cached_unord_tune
        pos_union_te = _positional_union_prob(draw_pos_probs)[None, :]
        u_probs = _predict_unordered_ensemble(
            cached_unord_models, u_alphas, u_weights, Xu_te, pos_union_query=pos_union_te
        )[0]

        u_emp_p = (Yu_tr.sum(axis=0) + 2.0 * UNORDERED_BASE_RATE) / (len(Yu_tr) + 2.0)
        u_oos_lls.append(_binary_log_loss(Yu_te, u_probs))
        u_emp_lls.append(_binary_log_loss(Yu_te, u_emp_p))

        u_ranked = [d for d, _ in _rank_digits(u_probs)]
        pred_top1_u = int(u_ranked[0])
        pred_top4_u = [int(d) for d in u_ranked[:4]]
        actual_set = set(draw_actual)

        t1_hit_u = pred_top1_u in actual_set
        if t1_hit_u:
            u_top1_hits += 1
        if set(u_ranked[:2]) & actual_set:
            u_top2_hits += 1
        if set(u_ranked[:3]) & actual_set:
            u_top3_hits += 1

        matched_u = [d for d in pred_top4_u if d in actual_set]
        m4 = len(matched_u)
        if m4 >= 1:
            u_top4_hits += 1
        if m4 >= 2:
            u_top4_h2p += 1
        if m4 >= 3:
            u_top4_h3p += 1
        u_top4_sum_unique += m4

        # 对照：定位 Top-1 自然重码组合（PosOVR_NaiveArgmax）按不定位及多重集口径评估
        naive_set = set(draw_pred1)
        naive_has_repeat = len(naive_set) < 4
        if naive_has_repeat:
            naive_dup_draws += 1
        naive_matched = len(naive_set & actual_set)
        if naive_matched >= 1:
            naive_any_hits += 1
        naive_sum_unique += naive_matched
        naive_any_baseline_sum += 1.0 - (1.0 - len(naive_set) / 10.0) ** 4

        naive_multi = sum(min(draw_pred1.count(d), draw_actual.count(d)) for d in naive_set)
        naive_sum_multi += naive_multi
        if naive_multi >= 2:
            naive_h2p += 1
        if naive_multi >= 3:
            naive_h3p += 1
        for d in naive_set:
            if draw_pred1.count(d) >= 2:
                naive_repeat_events += 1
                if draw_actual.count(d) >= 2:
                    naive_repeat_captures += 1

        unord_eval_records.append(
            {
                "issue": str(issues[t]),
                "date": str(dates[t]),
                "actual": draw_actual,
                "pred_top1": pred_top1_u,
                "top1_hit": bool(t1_hit_u),
                "pred_top4": pred_top4_u,
                "top4_matched_digits": matched_u,
                "top4_hit_count": int(m4),
                "pred_naive_front4": list(draw_pred1),
                "naive_has_repeat": bool(naive_has_repeat),
                "naive_multi_hits": int(naive_multi),
            }
        )

    # 汇总定位回测结果
    by_position: list[dict[str, Any]] = []
    total_t1 = 0
    total_t3 = 0
    total_t5 = 0
    all_oos_lls: list[float] = []
    all_emp_lls: list[float] = []

    for idx, pos_name in enumerate(POSITION_NAMES):
        st = pos_stats[idx]
        t1_h, t3_h, t5_h = int(st["t1"]), int(st["t3"]), int(st["t5"])
        total_t1 += t1_h
        total_t3 += t3_h
        total_t5 += t5_h
        all_oos_lls.extend(st["oos_lls"])
        all_emp_lls.extend(st["emp_lls"])

        by_position.append(
            {
                "position": pos_name,
                "n_draws": int(n_eval),
                "top1_hits": t1_h,
                "top1_rate": round(t1_h / n_eval, 4),
                "top1_pvalue": round(float(binomtest(t1_h, n_eval, 0.1).pvalue), 4),
                "top3_hits": t3_h,
                "top3_rate": round(t3_h / n_eval, 4),
                "top3_pvalue": round(float(binomtest(t3_h, n_eval, 0.3).pvalue), 4),
                "top5_hits": t5_h,
                "top5_rate": round(t5_h / n_eval, 4),
                "top5_pvalue": round(float(binomtest(t5_h, n_eval, 0.5).pvalue), 4),
                "oos_logloss": round(float(np.mean(st["oos_lls"])), 4),
                "empirical_logloss": round(float(np.mean(st["emp_lls"])), 4),
                "uniform_logloss": round(UNIFORM_LOGLOSS, 4),
            }
        )

    total_preds = int(n_eval * 4)
    p_t1 = float(binomtest(total_t1, total_preds, 0.1).pvalue)
    p_t3 = float(binomtest(total_t3, total_preds, 0.3).pvalue)
    p_t5 = float(binomtest(total_t5, total_preds, 0.5).pvalue)

    pu1 = float(binomtest(u_top1_hits, n_eval, UNORDERED_BASE_RATE).pvalue)
    pu2 = float(binomtest(u_top2_hits, n_eval, UNORDERED_TOP2_BASE).pvalue)
    pu3 = float(binomtest(u_top3_hits, n_eval, UNORDERED_TOP3_BASE).pvalue)
    pu4 = float(binomtest(u_top4_hits, n_eval, UNORDERED_TOP4_BASE).pvalue)
    pu_h2p = float(binomtest(u_top4_h2p, n_eval, UNORDERED_TOP4_HIT2PLUS_BASE).pvalue)
    pu_h3p = float(binomtest(u_top4_h3p, n_eval, UNORDERED_TOP4_HIT3PLUS_BASE).pvalue)

    bt_adj_pvals = _holm_bonferroni([p_t1, p_t3, p_t5, pu1, pu2, pu3, pu4, pu_h2p, pu_h3p])
    p_t1_adj, p_t3_adj, p_t5_adj = bt_adj_pvals[0], bt_adj_pvals[1], bt_adj_pvals[2]
    pu1_adj, pu2_adj, pu3_adj, pu4_adj, pu_h2p_adj, pu_h3p_adj = bt_adj_pvals[3:]

    overall = {
        "total_predictions": total_preds,
        "top1_hits": int(total_t1),
        "top1_rate": round(total_t1 / total_preds, 4),
        "top1_baseline": 0.1,
        "top1_ci95": _wilson_ci(total_t1, total_preds),
        "top1_pvalue": round(p_t1, 4),
        "top1_pvalue_adj": round(p_t1_adj, 4),
        "top3_hits": int(total_t3),
        "top3_rate": round(total_t3 / total_preds, 4),
        "top3_baseline": 0.3,
        "top3_ci95": _wilson_ci(total_t3, total_preds),
        "top3_pvalue": round(p_t3, 4),
        "top3_pvalue_adj": round(p_t3_adj, 4),
        "top5_hits": int(total_t5),
        "top5_rate": round(total_t5 / total_preds, 4),
        "top5_baseline": 0.5,
        "top5_ci95": _wilson_ci(total_t5, total_preds),
        "top5_pvalue": round(p_t5, 4),
        "top5_pvalue_adj": round(p_t5_adj, 4),
        "avg_hits_top1": round(total_t1 / n_eval, 4),
        "avg_hits_top3": round(total_t3 / n_eval, 4),
        "avg_hits_top5": round(total_t5 / n_eval, 4),
        "front4_exact_hits": int(front4_exact_hits),
        "front4_exact_rate": round(front4_exact_hits / n_eval, 4),
        "front4_top3_cover_hits": int(front4_top3_cover_hits),
        "front4_top3_cover_rate": round(front4_top3_cover_hits / n_eval, 4),
        "front4_top5_cover_hits": int(front4_top5_cover_hits),
        "front4_top5_cover_rate": round(front4_top5_cover_hits / n_eval, 4),
        "oos_logloss": round(float(np.mean(all_oos_lls)), 4),
        "empirical_logloss": round(float(np.mean(all_emp_lls)), 4),
        "uniform_logloss": round(UNIFORM_LOGLOSS, 4),
    }

    min_p_pos = min(p_t1, p_t3, p_t5)
    min_padj_pos = min(p_t1_adj, p_t3_adj, p_t5_adj)
    sig_desc = (
        f"本次回测双侧二项检验最小原始 p={min_p_pos:.4f}、Holm 校正后最小 p_adj={min_padj_pos:.4f} ≥ 0.05，命中率与纯随机基准（10%/30%/50%）无统计学显著差异。"
        if min_padj_pos >= 0.05
        else f"本次回测在有限样本下存在局部波动（最小 p_adj={min_padj_pos:.4f}），但不代表可稳定超越随机概率。"
    )
    pos_note = (
        f"{sig_desc} 排列五开奖属于独立随机事件，理论单位置随机基准为 Top-1=10% / Top-3=30% / Top-5=50%，"
        f"均匀分布对数损失为 ln(10)≈{UNIFORM_LOGLOSS:.4f}；本模块采用每位 10 个 OVR 二分类逻辑回归（C={OVR_C_VALUE}）并结合 {OVR_PRIOR_PROB} 先验逐类收缩校准，结果仅供统计建模研究参考。"
    )

    first_train_size = eval_start - max(0, eval_start - MAX_WF_TRAIN_WINDOW)
    pos_bt = {
        "enabled": True,
        "n_draws": int(n_eval),
        "start_issue": str(issues[eval_start]),
        "end_issue": str(issues[-1]),
        "min_train_draws": int(first_train_size),
        "step": int(retrain_step),
        "overall": overall,
        "by_position": by_position,
        "recent_evals": list(reversed(pos_eval_records[-10:])),
        "note": pos_note,
    }

    # 汇总不定位回测结果
    avg_u4 = u_top4_sum_unique / n_eval
    min_pu = min(pu1, pu2, pu3, pu4, pu_h2p, pu_h3p)
    min_pu_adj = min(pu1_adj, pu2_adj, pu3_adj, pu4_adj, pu_h2p_adj, pu_h3p_adj)
    u_sig_desc = (
        f"本次不定位回测各项双侧二项检验最小原始 p={min_pu:.4f}、Holm 校正后最小 p_adj={min_pu_adj:.4f} ≥ 0.05，与纯随机基准无统计学显著差异。"
        if min_pu_adj >= 0.05
        else f"本次不定位回测在有限样本下存在局部波动（最小 p_adj={min_pu_adj:.4f}），但不代表可稳定超越随机概率。"
    )
    unord_note = (
        f"取消位置约束后，单码出现基准由定位 10.00% 结构性提升至 1-0.9⁴=34.39%，去重 4 码至少中 1 个的理论基准为 1-0.6⁴=87.04%（且避免了朴素定位 Top-1 在 {naive_dup_draws}/{n_eval} 期出现重复数字浪费槽位的问题）。"
        f"{u_sig_desc} 彩票开奖为独立随机事件，不定位二分类均匀基线 LogLoss={UNIFORM_BINARY_LOGLOSS:.4f}，结果仅供统计建模研究参考。"
    )

    naive_any_base = naive_any_baseline_sum / n_eval
    p_naive_any = float(binomtest(naive_any_hits, n_eval, naive_any_base).pvalue)

    unord_bt = {
        "enabled": True,
        "n_draws": int(n_eval),
        "start_issue": str(issues[eval_start]),
        "end_issue": str(issues[-1]),
        "min_train_draws": int(first_train_size),
        "step": int(retrain_step),
        "top1_any_hits": int(u_top1_hits),
        "top1_any_rate": round(u_top1_hits / n_eval, 4),
        "top1_any_baseline": round(UNORDERED_BASE_RATE, 4),
        "top1_any_ci95": _wilson_ci(u_top1_hits, n_eval),
        "top1_any_pvalue": round(pu1, 4),
        "top1_any_pvalue_adj": round(pu1_adj, 4),
        "top2_any_hits": int(u_top2_hits),
        "top2_any_rate": round(u_top2_hits / n_eval, 4),
        "top2_any_baseline": round(UNORDERED_TOP2_BASE, 4),
        "top2_any_pvalue": round(pu2, 4),
        "top2_any_pvalue_adj": round(pu2_adj, 4),
        "top3_any_hits": int(u_top3_hits),
        "top3_any_rate": round(u_top3_hits / n_eval, 4),
        "top3_any_baseline": round(UNORDERED_TOP3_BASE, 4),
        "top3_any_pvalue": round(pu3, 4),
        "top3_any_pvalue_adj": round(pu3_adj, 4),
        "top4_any_hits": int(u_top4_hits),
        "top4_any_rate": round(u_top4_hits / n_eval, 4),
        "top4_any_baseline": round(UNORDERED_TOP4_BASE, 4),
        "top4_any_ci95": _wilson_ci(u_top4_hits, n_eval),
        "top4_any_pvalue": round(pu4, 4),
        "top4_any_pvalue_adj": round(pu4_adj, 4),
        "top4_hit2plus_hits": int(u_top4_h2p),
        "top4_hit2plus_rate": round(u_top4_h2p / n_eval, 4),
        "top4_hit2plus_baseline": round(UNORDERED_TOP4_HIT2PLUS_BASE, 4),
        "top4_hit2plus_pvalue": round(pu_h2p, 4),
        "top4_hit2plus_pvalue_adj": round(pu_h2p_adj, 4),
        "top4_hit3plus_hits": int(u_top4_h3p),
        "top4_hit3plus_rate": round(u_top4_h3p / n_eval, 4),
        "top4_hit3plus_baseline": round(UNORDERED_TOP4_HIT3PLUS_BASE, 4),
        "top4_hit3plus_pvalue": round(pu_h3p, 4),
        "top4_hit3plus_pvalue_adj": round(pu_h3p_adj, 4),
        "top4_avg_unique_hits": round(avg_u4, 4),
        "top4_avg_unique_baseline": round(UNORDERED_TOP4_AVG_UNIQUE_BASE, 4),
        "top4_per_digit_hit_rate": round(avg_u4 / 4.0, 4),
        "top4_per_digit_baseline": round(UNORDERED_BASE_RATE, 4),
        "naive_front4_any_hits": int(naive_any_hits),
        "naive_front4_any_rate": round(naive_any_hits / n_eval, 4),
        "naive_front4_any_baseline": round(naive_any_base, 4),
        "naive_front4_any_pvalue": round(p_naive_any, 4),
        "naive_front4_avg_unique_hits": round(naive_sum_unique / n_eval, 4),
        "naive_front4_avg_multi_hits": round(naive_sum_multi / n_eval, 4),
        "naive_front4_per_slot_rate": round(naive_sum_multi / (4.0 * n_eval), 4),
        "naive_front4_hit2plus_hits": int(naive_h2p),
        "naive_front4_hit2plus_rate": round(naive_h2p / n_eval, 4),
        "naive_front4_hit3plus_hits": int(naive_h3p),
        "naive_front4_hit3plus_rate": round(naive_h3p / n_eval, 4),
        "naive_front4_dup_draws": int(naive_dup_draws),
        "naive_front4_repeat_events": int(naive_repeat_events),
        "naive_front4_repeat_captures": int(naive_repeat_captures),
        "oos_logloss": round(float(np.mean(u_oos_lls)), 4),
        "empirical_logloss": round(float(np.mean(u_emp_lls)), 4),
        "uniform_logloss": round(UNIFORM_BINARY_LOGLOSS, 4),
        "recent_evals": list(reversed(unord_eval_records[-10:])),
        "note": unord_note,
    }

    return pos_bt, unord_bt


def backtest_hit_rates(
    df_raw: pd.DataFrame | None = None,
    *,
    json_path: Path = JSON_PATH,
    train_window: int | None = 90,
    full_history: bool = False,
    backtest_draws: int | None = None,
    step: int | None = None,
    _precomputed: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """执行严格无未来泄漏的 Walk-Forward 滚动命中率回测（返回定位回测字典，兼容既有调用）。"""
    if df_raw is None:
        df_raw = load_chronological_dataframe(
            json_path=json_path,
            train_window=train_window,
            full_history=full_history,
        )
    if len(df_raw) < 30:
        raise ValueError("历史样本期数不足，至少需要 30 期数据。")

    if _precomputed is not None:
        X_df, y_df = _precomputed
    else:
        X_df, y_df, _, _ = build_features(df_raw)
    X_unord, Y_unord, _ = build_unordered_features(df_raw)
    pos_bt, _ = _run_walkforward_backtests(
        df_raw=df_raw,
        X_df=X_df,
        y_df=y_df,
        X_unord=X_unord,
        Y_unord=Y_unord,
        backtest_draws=backtest_draws,
        step=step,
    )
    return pos_bt


def optimize_and_predict(
    json_path: Path = JSON_PATH,
    train_window: int | None = 90,
    full_history: bool = False,
    include_backtest: bool = True,
    backtest_draws: int | None = None,
    use_full_cache: bool = False,
) -> dict[str, Any]:
    """对万、千、百、十位分别执行无泄漏时序交叉验证与软投票预测，并输出不看位置（不定位）多标签预测与回测。"""
    t0 = time.perf_counter()
    df_raw = load_chronological_dataframe(
        json_path=json_path,
        train_window=train_window,
        full_history=full_history,
        use_full_cache=use_full_cache,
    )
    source_meta = df_raw.attrs.get("data_source_meta", {})
    if len(df_raw) < 30:
        raise ValueError("历史样本期数不足，至少需要 30 期数据。")

    X, y, predict_df, next_date_str = build_features(df_raw)
    X_unord, Y_unord, X_unord_next = build_unordered_features(df_raw)
    unord_pool = _unordered_model_pool()

    if include_backtest:
        backtest_result, unord_backtest_result = _run_walkforward_backtests(
            df_raw=df_raw,
            X_df=X,
            y_df=y,
            X_unord=X_unord,
            Y_unord=Y_unord,
            backtest_draws=backtest_draws,
        )
    else:
        backtest_result = {"enabled": False}
        unord_backtest_result = {"enabled": False}

    positions: list[dict[str, Any]] = []
    next_pos_probs_all = np.zeros((4, 10), dtype=float)
    pos_oof_ens_list: list[np.ndarray] = []

    for idx, pos_name in enumerate(POSITION_NAMES, start=1):
        cols = POS_FEATURE_COLS[idx]
        X_pos = X[cols].to_numpy(dtype=float)
        X_next = predict_df[cols].to_numpy(dtype=float)
        y_pos = y[f"号码{idx}"].to_numpy(dtype=int)

        ovr_mdl = _OVR10DigitModel(c_val=OVR_C_VALUE)
        tuned = ovr_mdl.tune_oof(X_pos, y_pos)
        ovr_mdl.fit_only(X_pos, y_pos)
        probs = ovr_mdl.predict_proba_10(X_next)[0]
        next_pos_probs_all[idx - 1] = probs
        pos_oof_ens_list.append(tuned["oof_ens"])

        ranked = _rank_digits(probs)
        top_digit = ranked[0][0]

        ovr_label = f"OVR_10BinaryLR(C={OVR_C_VALUE})"
        members = [
            {
                "model": ovr_label,
                "weight": 1.0,
                "cv_logloss": round(tuned["ens_cv_ll"], 4),
            }
        ]
        pos_bt = (
            backtest_result["by_position"][idx - 1]
            if include_backtest and backtest_result.get("enabled")
            else None
        )

        positions.append(
            {
                "position": pos_name,
                "predicted_digit": int(top_digit),
                "top_prob": round(float(ranked[0][1]), 4),
                "top3": [
                    {"digit": int(d), "prob": round(float(p), 4)} for d, p in ranked[:3]
                ],
                "top5": [
                    {"digit": int(d), "prob": round(float(p), 4)} for d, p in ranked[:5]
                ],
                "probs": [round(float(p), 4) for p in probs],
                "best_model": ovr_label,
                "best_params": {
                    "c_val": OVR_C_VALUE,
                    "prior": OVR_PRIOR_PROB,
                    "shrinkage_alpha_mean": round(tuned["eff_alpha"], 4),
                    "n_binary_models": 10,
                },
                "cv_logloss": round(tuned["ens_cv_ll"], 4),
                "baseline_logloss": round(tuned["baseline_logloss"], 4),
                "uniform_logloss": round(UNIFORM_LOGLOSS, 4),
                "shrinkage_alpha": round(tuned["eff_alpha"], 4),
                "ensemble_members": members,
                "backtest": pos_bt,
            }
        )

    # 不看位置（不定位）多标签二分类集成预测
    pos_union_oof = _positional_union_prob(np.stack(pos_oof_ens_list, axis=0))
    pos_union_next = _positional_union_prob(next_pos_probs_all)[None, :]
    u_tuned = _tune_unordered_ensemble(X_unord, Y_unord, unord_pool, pos_union_oof=pos_union_oof)
    u_fitted = [factory().fit(X_unord, Y_unord) for _, factory in unord_pool]
    u_probs = _predict_unordered_ensemble(
        u_fitted,
        u_tuned["alphas"],
        u_tuned["weights"],
        X_unord_next,
        pos_union_query=pos_union_next,
    )[0]
    u_ranked = _rank_digits(u_probs)
    u_members = sorted(
        (
            {
                "model": m_name,
                "weight": round(float(w_m), 4),
                "cv_logloss": round(float(ll_m), 4),
            }
            for m_name, w_m, ll_m in zip(
                u_tuned["names"], u_tuned["weights"], u_tuned["cv_lls"]
            )
        ),
        key=lambda item: (-item["weight"], item["cv_logloss"]),
    )

    naive_front4 = [int(p["predicted_digit"]) for p in positions]
    naive_repeat_digits = [d for d in sorted(set(naive_front4)) if naive_front4.count(d) >= 2]

    unordered_payload = {
        "strategy": UNORDERED_STRATEGY_DESC,
        "base_rate": round(UNORDERED_BASE_RATE, 4),
        "top1_digit": int(u_ranked[0][0]),
        "top1_prob": round(float(u_ranked[0][1]), 4),
        "top4_digits": [int(d) for d, _ in u_ranked[:4]],
        "naive_front4_digits": naive_front4,
        "naive_front4_has_repeat": bool(naive_repeat_digits),
        "naive_front4_repeat_digits": naive_repeat_digits,
        "top5": [{"digit": int(d), "prob": round(float(p), 4)} for d, p in u_ranked[:5]],
        "digit_probs": [round(float(p), 4) for p in u_probs],
        "shrinkage_alpha": round(u_tuned["eff_alpha"], 4),
        "cv_logloss": round(u_tuned["ens_cv_ll"], 4),
        "empirical_logloss": round(u_tuned["empirical_logloss"], 4),
        "uniform_logloss": round(UNIFORM_BINARY_LOGLOSS, 4),
        "ensemble_members": u_members,
        "backtest": unord_backtest_result,
    }

    elapsed = round(time.perf_counter() - t0, 2)
    bt_adj_list: list[float] = []
    bt_raw_list: list[float] = []
    if include_backtest and backtest_result.get("enabled"):
        ov = backtest_result["overall"]
        bt_raw_list.extend([ov["top1_pvalue"], ov["top3_pvalue"], ov["top5_pvalue"]])
        bt_adj_list.extend([ov["top1_pvalue_adj"], ov["top3_pvalue_adj"], ov["top5_pvalue_adj"]])
    if include_backtest and unord_backtest_result.get("enabled"):
        bt_raw_list.extend(
            [
                unord_backtest_result["top1_any_pvalue"],
                unord_backtest_result["top2_any_pvalue"],
                unord_backtest_result["top3_any_pvalue"],
                unord_backtest_result["top4_any_pvalue"],
                unord_backtest_result["top4_hit2plus_pvalue"],
                unord_backtest_result["top4_hit3plus_pvalue"],
            ]
        )
        bt_adj_list.extend(
            [
                unord_backtest_result["top1_any_pvalue_adj"],
                unord_backtest_result["top2_any_pvalue_adj"],
                unord_backtest_result["top3_any_pvalue_adj"],
                unord_backtest_result["top4_any_pvalue_adj"],
                unord_backtest_result["top4_hit2plus_pvalue_adj"],
                unord_backtest_result["top4_hit3plus_pvalue_adj"],
            ]
        )
    min_bt_raw = round(min(bt_raw_list), 4) if bt_raw_list else None
    min_bt_adj = round(min(bt_adj_list), 4) if bt_adj_list else None
    bt_sig = bool(min_bt_adj is not None and min_bt_adj < 0.05)

    statistical_summary = {
        "correction_method": "Holm-Bonferroni",
        "n_trials": len(bt_adj_list) if bt_adj_list else HOLDOUT_BENCHMARK_META["n_dev_trials"],
        "n_dev_trials": HOLDOUT_BENCHMARK_META["n_dev_trials"],
        "n_backtest_tests": len(bt_adj_list),
        "min_raw_pvalue": min_bt_raw,
        "min_adj_pvalue": min_bt_adj,
        "is_significant": bt_sig,
        "holdout_is_significant": False,
        "conclusion": "与纯随机无显著提升（保留现行强正则基线）" if not bt_sig else "当前窗口存在局部波动（Holdout 全样本多重校正无显著提升）",
        "note": HONEST_DISCLAIMER,
    }

    return {
        "latest_issue": str(df_raw.iloc[-1]["期号"]),
        "latest_date": pd.to_datetime(df_raw.iloc[-1]["日期"]).strftime("%Y-%m-%d"),
        "target_date": next_date_str,
        "train_samples": int(len(X)),
        "predicted_front4": [p["predicted_digit"] for p in positions],
        "uniform_logloss": round(UNIFORM_LOGLOSS, 4),
        "ensemble_strategy": ENSEMBLE_STRATEGY_DESC,
        "elapsed_seconds": elapsed,
        "positions": positions,
        "backtest": backtest_result,
        "unordered": unordered_payload,
        "data_source": source_meta.get("source", "local_90_json"),
        "data_source_meta": source_meta,
        "honest_note": HONEST_DISCLAIMER,
        "statistical_summary": statistical_summary,
        "holdout_eval": HOLDOUT_BENCHMARK_META,
    }


def _print_unordered_report(unord: dict[str, Any], detailed: bool = False) -> None:
    """格式化打印不看位置（不定位）Top-1 独胆、去重 4 码推荐与滚动回测报告。"""
    top5_str = " / ".join(f"{t['digit']}({t['prob']*100:.1f}%)" for t in unord["top5"])
    print("\n=== 不看位置（不定位）Top-1 独胆 & 去重 4 码推荐 ===")
    print(f"  策略: {unord['strategy']}")
    naive4 = unord.get("naive_front4_digits", [])
    rep_digits = unord.get("naive_front4_repeat_digits", [])
    rep_desc = f"含重码 {rep_digits}" if rep_digits else "本期自然无重码"
    print(
        f"  不定位独胆 Top-1: {unord['top1_digit']} ({unord['top1_prob']*100:.1f}%, 随机基准 {unord['base_rate']*100:.2f}%) | "
        f"去重 4 码: {unord['top4_digits']} | 定位 Top-1 自然重码(不去重): {naive4} ({rep_desc})"
    )
    print(
        f"  Top-5 出现概率: {top5_str} | α={unord['shrinkage_alpha']:.2f} | "
        f"CV_LL={unord['cv_logloss']:.4f} vs 经验={unord['empirical_logloss']:.4f} vs 均匀={unord['uniform_logloss']:.4f}"
    )

    ubt = unord.get("backtest")
    if not ubt or not ubt.get("enabled"):
        return
    n = ubt["n_draws"]
    print(
        f"\n  [不定位 Walk-Forward 回测 ({n} 期: {ubt['start_issue']} ~ {ubt['end_issue']}, 最小训练 {ubt['min_train_draws']} 期, 步长 {ubt['step']})]"
    )
    print(
        f"    不定位 Top-1 独胆命中(≥1): {ubt['top1_any_hits']}/{n} ({ubt['top1_any_rate']*100:.2f}% vs 随机{ubt['top1_any_baseline']*100:.2f}%, p={ubt['top1_any_pvalue']:.4f})"
    )
    print(
        f"    不定位 Top-2 至少中1:      {ubt['top2_any_hits']}/{n} ({ubt['top2_any_rate']*100:.2f}% vs 随机{ubt['top2_any_baseline']*100:.2f}%, p={ubt['top2_any_pvalue']:.4f})"
    )
    print(
        f"    不定位 Top-3 至少中1:      {ubt['top3_any_hits']}/{n} ({ubt['top3_any_rate']*100:.2f}% vs 随机{ubt['top3_any_baseline']*100:.2f}%, p={ubt['top3_any_pvalue']:.4f})"
    )
    print(
        f"    去重 4 码至少中1:          {ubt['top4_any_hits']}/{n} ({ubt['top4_any_rate']*100:.2f}% vs 随机{ubt['top4_any_baseline']*100:.2f}%, p={ubt['top4_any_pvalue']:.4f})"
    )
    print(
        f"    去重 4 码中≥2 / ≥3 个:     中≥2={ubt['top4_hit2plus_hits']}/{n} ({ubt['top4_hit2plus_rate']*100:.2f}% vs {ubt['top4_hit2plus_baseline']*100:.2f}%, p={ubt['top4_hit2plus_pvalue']:.4f}) | "
        f"中≥3={ubt['top4_hit3plus_hits']}/{n} ({ubt['top4_hit3plus_rate']*100:.2f}% vs {ubt['top4_hit3plus_baseline']*100:.2f}%, p={ubt['top4_hit3plus_pvalue']:.4f})"
    )
    print(
        f"    去重 4 码单期平均命中:     {ubt['top4_avg_unique_hits']:.2f} 个 (随机 {ubt['top4_avg_unique_baseline']:.2f}, 单码命中率 {ubt['top4_per_digit_hit_rate']*100:.2f}%)"
    )
    print(
        f"    对比定位 Top-1 自然重码(不去重): 至少中1={ubt['naive_front4_any_hits']}/{n} ({ubt['naive_front4_any_rate']*100:.2f}%, 均基准 {ubt['naive_front4_any_baseline']*100:.2f}%, p={ubt['naive_front4_any_pvalue']:.4f}) | "
        f"平均重数命中 H_multi={ubt['naive_front4_avg_multi_hits']:.2f} (单槽位 {ubt['naive_front4_per_slot_rate']*100:.2f}%) | "
        f"含重码={ubt['naive_front4_dup_draws']}/{n} 期 (重码捕获 {ubt['naive_front4_repeat_captures']}/{ubt['naive_front4_repeat_events']})"
    )
    print(
        f"    不定位 OOS LogLoss: {ubt['oos_logloss']:.4f} | 经验基线: {ubt['empirical_logloss']:.4f} | 均匀基线: {ubt['uniform_logloss']:.4f}"
    )
    if detailed and ubt.get("recent_evals"):
        print(f"\n  最近 {len(ubt['recent_evals'])} 期不定位回测逐期对照:")
        for ev in ubt["recent_evals"]:
            flag = "中" if ev["top1_hit"] else "未中"
            print(
                f"    期号 {ev['issue']} ({ev['date']}): 实际={ev['actual']} | 独胆={ev['pred_top1']}({flag}) | "
                f"去重4码={ev['pred_top4']} 命中={ev['top4_matched_digits']} ({ev['top4_hit_count']}/4)"
            )
    print(f"  统计说明: {ubt['note']}")


def _print_backtest_report(bt: dict[str, Any], detailed: bool = False) -> None:
    """格式化打印定位 Walk-Forward 命中率回测报告。"""
    if not bt or not bt.get("enabled"):
        return
    ov = bt["overall"]
    print(
        f"\n=== 按位置（定位）Walk-Forward 滚动命中率回测 ({bt['n_draws']} 期: {bt['start_issue']} ~ {bt['end_issue']}, "
        f"最小训练 {bt['min_train_draws']} 期, 步长 {bt['step']}) ==="
    )
    print(
        f"  总体 Top-1: {ov['top1_hits']}/{ov['total_predictions']} ({ov['top1_rate']*100:.2f}% vs 随机10%, p={ov['top1_pvalue']:.4f})"
    )
    print(
        f"  总体 Top-3: {ov['top3_hits']}/{ov['total_predictions']} ({ov['top3_rate']*100:.2f}% vs 随机30%, p={ov['top3_pvalue']:.4f})"
    )
    print(
        f"  总体 Top-5: {ov['top5_hits']}/{ov['total_predictions']} ({ov['top5_rate']*100:.2f}% vs 随机50%, p={ov['top5_pvalue']:.4f})"
    )
    print(
        f"  单期平均命中(共4位): Top-1={ov['avg_hits_top1']:.2f} (随机0.40) | "
        f"Top-3={ov['avg_hits_top3']:.2f} (随机1.20) | Top-5={ov['avg_hits_top5']:.2f} (随机2.00)"
    )
    print(
        f"  4位全覆盖率: 直选全中={ov['front4_exact_hits']}/{bt['n_draws']} ({ov['front4_exact_rate']*100:.2f}%) | "
        f"Top-3全中={ov['front4_top3_cover_hits']}/{bt['n_draws']} ({ov['front4_top3_cover_rate']*100:.2f}% vs 0.81%) | "
        f"Top-5全中={ov['front4_top5_cover_hits']}/{bt['n_draws']} ({ov['front4_top5_cover_rate']*100:.2f}% vs 6.25%)"
    )
    print(
        f"  OOS LogLoss: {ov['oos_logloss']:.4f} | 经验基线: {ov['empirical_logloss']:.4f} | 均匀基线: {ov['uniform_logloss']:.4f}"
    )

    if detailed:
        print("\n  分位置命中率明细:")
        for bp in bt["by_position"]:
            print(
                f"    {bp['position']}: Top-1={bp['top1_rate']*100:5.1f}%({bp['top1_hits']}/{bp['n_draws']}, p={bp['top1_pvalue']:.4f}) | "
                f"Top-3={bp['top3_rate']*100:5.1f}%({bp['top3_hits']}/{bp['n_draws']}, p={bp['top3_pvalue']:.4f}) | "
                f"Top-5={bp['top5_rate']*100:5.1f}%({bp['top5_hits']}/{bp['n_draws']}, p={bp['top5_pvalue']:.4f}) | "
                f"OOS_LL={bp['oos_logloss']:.4f} (经验={bp['empirical_logloss']:.4f})"
            )
        if bt.get("recent_evals"):
            print(f"\n  最近 {len(bt['recent_evals'])} 期定位滚动回测逐期对照:")
            for ev in bt["recent_evals"]:
                print(
                    f"    期号 {ev['issue']} ({ev['date']}): 实际={ev['actual']} 预测={ev['pred_top1']} "
                    f"命中[T1={ev['top1_hits']}/4, T3={ev['top3_hits']}/4, T5={ev['top5_hits']}/4]"
                )
    print(f"  统计说明: {bt['note']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="排列五前四位定位与不定位 0-9 概率多分类及 Walk-Forward 命中率回测")
    parser.add_argument("--train-window", type=int, default=None, help="训练样本期数窗口（默认 90；0 表示本地全部）")
    parser.add_argument("--full-history", action="store_true", help="在线拉取全量历史期数进行训练（失败自动回退本地全量缓存）")
    parser.add_argument("--use-full-cache", action="store_true", help="优先读取本地全量历史缓存（pl5_history_full.json/csv）进行训练")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    parser.add_argument("--backtest", action="store_true", help="打印详细 Walk-Forward 命中率回测报告")
    parser.add_argument("--no-backtest", action="store_true", help="跳过回测，仅输出下一期预测")
    parser.add_argument("--backtest-draws", type=int, default=0, help="指定回测期数（0 表示自动）")
    args = parser.parse_args()

    if args.train_window is None:
        window_val = None if (args.full_history or args.use_full_cache) else 90
    else:
        window_val = None if args.train_window <= 0 else args.train_window
    bt_draws = None if args.backtest_draws <= 0 else args.backtest_draws
    include_bt = True if args.backtest else (not args.no_backtest)

    res = optimize_and_predict(
        train_window=window_val,
        full_history=args.full_history,
        include_backtest=include_bt,
        backtest_draws=bt_draws,
        use_full_cache=args.use_full_cache,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"训练样本: {res['train_samples']} 期 ({res['data_source']}) | 最新期号: {res['latest_issue']} ({res['latest_date']}) "
            f"-> 预测日期: {res['target_date']} | 耗时 {res['elapsed_seconds']:.2f}s"
        )
        print(f"诚实性结论: {res['honest_note']}")
        _print_unordered_report(res["unordered"], detailed=args.backtest)
        print(f"\n=== 按位置（定位）前四位预测 ({res['ensemble_strategy']}) ===")
        print(f"前四位定位最高概率数字: {res['predicted_front4']} | 均匀基线 ln(10)={res['uniform_logloss']:.4f}")
        for item in res["positions"]:
            top3_str = " / ".join(f"{t['digit']}({t['prob']*100:.1f}%)" for t in item["top3"])
            top5_str = ",".join(str(t["digit"]) for t in item["top5"])
            print(
                f"  {item['position']}: {item['predicted_digit']} "
                f"(Top3: {top3_str} | Top5: [{top5_str}] | α={item['shrinkage_alpha']:.2f} | "
                f"CV_LL={item['cv_logloss']:.4f} vs 经验={item['baseline_logloss']:.4f} vs 均匀={item['uniform_logloss']:.4f})"
            )
        if res.get("backtest") and res["backtest"].get("enabled"):
            _print_backtest_report(res["backtest"], detailed=args.backtest)
