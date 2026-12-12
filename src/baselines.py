# -*- coding: utf-8 -*-
"""
非神经网络基线。

补充理由
--------
论文引言用了一整段讨论卡尔曼滤波（DKF、MH-EKF、固定噪声协方差的局限），
却没有在实验里放任何卡尔曼基线 —— 审稿人必然会问"为什么不做 KF 对比"。
旧工程其实已有固定 KF 的结果（RMSE 5.959），只是没写进论文。

这里提供：
  - FixedKalmanFilter：一维固定噪声协方差卡尔曼滤波
  - mean_predict：输出训练集均值的朴素基线
"""
from __future__ import annotations

import numpy as np


def kalman_filter_1d(measurements, Q=0.5, R=2.0, x0=None, P0=1.0):
    """一维固定协方差卡尔曼滤波。

    论文指出其局限：假设固定测量噪声协方差，无法适应柔性传感器的时变噪声。
    这正是它作为基线的意义。

    Parameters
    ----------
    measurements : ndarray (T,)
    Q : float  过程噪声方差
    R : float  测量噪声方差（固定值 —— 即论文批评的假设）
    """
    m = np.asarray(measurements, dtype=np.float64)
    x = float(m[0]) if x0 is None else float(x0)
    P = float(P0)
    out = np.empty_like(m)
    for i, z in enumerate(m):
        # 预测
        P = P + Q
        # 更新
        K = P / (P + R)
        x = x + K * (z - x)
        P = (1.0 - K) * P
        out[i] = x
    return out


def kalman_baseline(data, group_idx, window=30, Q=0.5, R=2.0):
    """对每个参数组跑 KF，返回与滑窗样本对齐的预测。

    KF 是逐点滤波（无窗口），所以这里对整条序列滤波后再取窗口末位，
    保证与神经网络样本的时间对齐关系一致。
    """
    preds, thetas, gids = [], [], []
    for g in group_idx:
        filtered = kalman_filter_1d(data["z"][g], Q=Q, R=R)
        T = filtered.shape[0]
        for i in range(T - window):
            t_now = i + window - 1
            preds.append(filtered[t_now])
            thetas.append(data["angle"][g][t_now])
            gids.append(g)
    return (np.asarray(preds), np.asarray(thetas), np.asarray(gids))


def mean_predict_baseline(train_target, test_len):
    """朴素基线：输出训练集均值（论文 Table 1 的 Mean Predict）。"""
    return np.full(test_len, float(np.mean(train_target)))
