# -*- coding: utf-8 -*-
"""
评测指标与不确定度评估。

除常规 RMSE / MAE / R² 外，额外提供不确定度指标 —— Measurement Science and
Technology 的读者是测量科学社区，只报点估计不够，需要给出测量不确定度。
"""
from __future__ import annotations

import numpy as np


def rmse(true, pred):
    return float(np.sqrt(np.mean((np.asarray(true) - np.asarray(pred)) ** 2)))


def mae(true, pred):
    return float(np.mean(np.abs(np.asarray(true) - np.asarray(pred))))


def r2_score(true, pred):
    t = np.asarray(true, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def compute_metrics(true, pred):
    """返回 dict(rmse, mae, r2)。

    注意：R² 始终对"角度"计算。旧论文正文写"解释了残差信号 96.7% 的方差"，
    但表中 R² 是对角度算的 —— 表述与计算对象不一致，本实现固定为对角度。
    """
    return dict(rmse=rmse(true, pred), mae=mae(true, pred), r2=r2_score(true, pred))


def expanded_uncertainty(errors, coverage=2.0):
    """按 GUM 思路给出扩展不确定度 U = k · u_c。

    u_c 由误差序列的标准差给出（k=2 对应约 95% 置信水平）。
    多次重复实验时，应先对每次重复求 RMSE，再报告其标准差作为重复性分量。
    """
    e = np.asarray(errors, dtype=np.float64)
    u_c = float(np.std(e, ddof=1)) if e.size > 1 else 0.0
    return dict(u_c=u_c, k=coverage, U=coverage * u_c)


def summarize_runs(metric_list):
    """汇总多次重复的结果：均值、标准差、扩展不确定度。"""
    keys = metric_list[0].keys()
    out = {}
    for k in keys:
        vals = np.array([m[k] for m in metric_list], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        out[f"{k}_U95"] = float(2.0 * vals.std(ddof=1)) if vals.size > 1 else 0.0
    out["n_runs"] = len(metric_list)
    return out


def wilcoxon_test(a, b):
    """配对 Wilcoxon 符号秩检验（双侧）。

    旧工程 p_value=1.0 的原因：repeats=2，n=2 时该检验无法达到显著。
    本工程发论文时必须用 REPEATS=10。
    """
    try:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(np.asarray(a), np.asarray(b))
        return float(p)
    except Exception as exc:                                   # scipy 缺失或样本退化
        return float("nan")
