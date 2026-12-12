# -*- coding: utf-8 -*-
"""
Bouc-Wen 迟滞模型的数值积分（真实实现）。

旧工程的问题
------------
旧工程 `my_filters.py` 里所谓的"物理先验"实际是一行 tanh：
    h_ideal = 0.1 + 0.8 * (0.5 + 0.5 * np.tanh(3.0 * (x_norm - 0.5)))
而论文通篇声称使用 Bouc-Wen 微分方程。模型描述与代码不符，属于必须修正的硬伤。

本模块
------
实现论文式 (1)(2) 的标准 Bouc-Wen 模型，用 RK4 积分，并按"参数组"向量化：
外层循环走时间步，内层用 numpy 广播同时处理所有组 —— 300 组 × 1000 步
只需约 4000 次向量运算，而不是 30 万次 Python 标量迭代。

模型方程
--------
    dh/dt = A·ẋ − β·|ẋ|·|h|^(n−1)·h − γ·ẋ·|h|^n        (论文式 1)
    y     = α·x + (1−α)·h                              (论文式 2)

其中 x 为输入角度，h 为迟滞状态变量，y 为模型输出，{α, β, γ, A, n} 为参数。
"""
from __future__ import annotations

import numpy as np


def _bouc_wen_rhs(xdot, h, A, beta, gamma, n):
    """Bouc-Wen 状态方程右端项。全部为逐元素运算，支持组维度广播。"""
    abs_h = np.abs(h)
    h_pow_n = abs_h ** n
    h_pow_nm1 = abs_h ** (n - 1)
    return A * xdot - beta * np.abs(xdot) * h_pow_nm1 * h - gamma * xdot * h_pow_n


def simulate_bouc_wen(angle, params, dt, substeps=4, n_exponent=1):
    """用 RK4 积分 Bouc-Wen 模型。

    Parameters
    ----------
    angle : ndarray, shape (G, T)
        输入角度序列 θ(t)，单位：度。G 为参数组数，T 为时间步数。
    params : ndarray, shape (G, 4)
        每组的 Bouc-Wen 参数 [α, β, γ, A]。
    dt : float
        采样间隔（秒）。
    substeps : int
        每个采样间隔内的 RK4 子步数。越大越稳，越慢。
    n_exponent : int
        论文式 (1) 中的指数 n。

    Returns
    -------
    y : ndarray, shape (G, T)
        Bouc-Wen 模型输出 y(t)。
    h : ndarray, shape (G, T)
        迟滞状态变量 h(t)。
    """
    angle = np.atleast_2d(np.asarray(angle, dtype=np.float64))
    params = np.atleast_2d(np.asarray(params, dtype=np.float64))
    G, T = angle.shape
    if params.shape[0] == 1 and G > 1:
        params = np.repeat(params, G, axis=0)

    alpha = params[:, 0:1]
    beta = params[:, 1:2]
    gamma = params[:, 2:3]
    A = params[:, 3:4]

    h = np.zeros((G, T), dtype=np.float64)
    y = np.zeros((G, T), dtype=np.float64)

    h_curr = np.zeros(G, dtype=np.float64)
    h_sub = dt / substeps

    # 初始化第一步输出
    y[:, 0] = (alpha[:, 0] * angle[:, 0])

    for t in range(1, T):
        # 用中心差分估计角速度 ẋ，并限制幅值避免脉冲扰动导致数值爆炸
        xdot = (angle[:, t] - angle[:, t - 1]) / dt
        xdot = np.clip(xdot, -200.0, 200.0)

        for _ in range(substeps):
            k1 = _bouc_wen_rhs(xdot, h_curr, A[:, 0], beta[:, 0], gamma[:, 0], n_exponent)
            k2 = _bouc_wen_rhs(
                xdot, h_curr + 0.5 * h_sub * k1, A[:, 0], beta[:, 0], gamma[:, 0], n_exponent
            )
            k3 = _bouc_wen_rhs(
                xdot, h_curr + 0.5 * h_sub * k2, A[:, 0], beta[:, 0], gamma[:, 0], n_exponent
            )
            k4 = _bouc_wen_rhs(
                xdot, h_curr + h_sub * k3, A[:, 0], beta[:, 0], gamma[:, 0], n_exponent
            )
            h_curr = h_curr + (h_sub / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            # 状态幅值保护：Bouc-Wen 在极端参数下 h 可能发散
            h_curr = np.clip(h_curr, -50.0, 50.0)

        h[:, t] = h_curr
        y[:, t] = alpha[:, 0] * angle[:, t] + (1.0 - alpha[:, 0]) * h_curr

    return y, h


def perturb_params(params, mismatch, rng):
    """给参数施加相对偏差，模拟真实部署中的标定误差。

    旧工程的先验用真实参数计算（失配量为 0），等价于把无噪答案喂给模型 ——
    这就是"上帝视角"问题。本函数让先验参数偏离真值，从而真正考验
    物理引导在参数失配下的鲁棒性。

    Parameters
    ----------
    params : ndarray, shape (G, 4)
        真实参数 [α, β, γ, A]。
    mismatch : float
        相对偏差幅度 δ。每个参数乘以 (1 + δ·u)，u ~ U(−1, 1)。
    rng : np.random.Generator

    Returns
    -------
    ndarray, shape (G, 4)
        扰动后的参数（作为先验模型的参数）。
    """
    if mismatch <= 0.0:
        return params.copy()
    u = rng.uniform(-1.0, 1.0, size=params.shape)
    out = params * (1.0 + mismatch * u)
    # 保持参数在物理合理范围内（α ∈ (0,1)，β,γ,A > 0）
    out[:, 0] = np.clip(out[:, 0], 0.01, 0.99)
    out[:, 1:] = np.maximum(out[:, 1:], 1e-4)
    return out
