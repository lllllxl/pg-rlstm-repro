# -*- coding: utf-8 -*-
"""Preisach 迟滞模型，用于构造与 Bouc-Wen 结构不同的仿真真值。

该实现使用一组带阈值 (alpha, beta) 的继电器算子。输入超过 beta 时继电器置 +1，
低于 alpha 时置 -1，中间保持原状态。输出为加权继电器状态的平均值，再映射到
与输入角度同量纲的迟滞位移。该模型与 Bouc-Wen 微分方程具有不同的结构形式，
用于检验“结构失配”而非仅“参数失配”时的物理先验收益。
"""
from __future__ import annotations

import numpy as np


def simulate_preisach(angle, rng, n_grid=8, linear_mix=(0.30, 0.45),
                      loop_gain=(5.0, 11.0), threshold_scale=(0.6, 1.0)):
    """生成 Preisach 迟滞输出。

    默认参数经标定，使生成的真值在两个关键量上与 Bouc-Wen 主实验数据一致：
    输出标准差约 14.2°（BW 为 14.6°），对输入角度做线性拟合的 R² 约 0.980
    （BW 为 0.981）。这样结构失配实验的"任务难度"与主实验可比，避免因为
    真值过于接近线性而把任务变成平凡回归，进而混淆结论。

    Parameters
    ----------
    angle : ndarray (G, T)
        输入角度，单位为度。
    rng : numpy.random.Generator
        独立的随机流。
    n_grid : int
        每个阈值维度的网格点数。
    linear_mix : tuple
        输出中线性角度分量的比例范围。
    loop_gain : tuple
        迟滞分量的幅度范围（度）。
    threshold_scale : tuple
        每组阈值网格的缩放范围。

    Returns
    -------
    y : ndarray (G, T)
        Preisach 迟滞输出。
    meta : dict
        每组的线性混合比例、迟滞幅度和阈值缩放。
    """
    angle = np.atleast_2d(np.asarray(angle, dtype=np.float64))
    G, T = angle.shape

    alpha_1d = np.linspace(-1.0, 1.0, n_grid)
    beta_1d = np.linspace(-1.0, 1.0, n_grid)
    aa, bb = np.meshgrid(alpha_1d, beta_1d, indexing="ij")
    keep = bb >= aa
    alpha = aa[keep]
    beta = bb[keep]
    weights = np.exp(-0.5 * ((alpha + beta) / 0.55) ** 2)
    weights = weights / weights.sum()

    scale = rng.uniform(threshold_scale[0], threshold_scale[1], size=G)
    mix = rng.uniform(linear_mix[0], linear_mix[1], size=G)
    gain = rng.uniform(loop_gain[0], loop_gain[1], size=G)

    amp = np.max(np.abs(angle), axis=1, keepdims=True) + 1e-6
    u = angle / amp
    state = -np.ones((G, alpha.size), dtype=np.float64)
    qbar = np.empty((G, T), dtype=np.float64)
    qbar[:, 0] = -1.0

    a = alpha[None, :] * scale[:, None]
    b = beta[None, :] * scale[:, None]
    for t in range(1, T):
        x = u[:, t:t + 1]
        state = np.where(x >= b, 1.0, state)
        state = np.where(x <= a, -1.0, state)
        qbar[:, t] = state @ weights

    y = mix[:, None] * angle + (1.0 - mix[:, None]) * gain[:, None] * qbar
    return y, dict(linear_mix=mix, loop_gain=gain, threshold_scale=scale,
                   n_hysterons=int(alpha.size))
