# -*- coding: utf-8 -*-
"""
数据集划分与滑窗构造。

旧工程的致命问题
----------------
旧工程这样划分：
    train_test_split(X_phys, y_phys, test_size=0.3)
这是对"滑窗样本"做随机划分。而滑窗是重叠的（窗长 30，相邻窗口重叠 29 步），
随机划分会让几乎相同的样本同时出现在训练集和测试集里 —— 严重数据泄漏，
测试指标被大幅虚高。论文却明确声称 "partitioned at the parameter-group level"
"prevents data leakage"，与代码完全不符。

本模块
------
先按"参数组"划分，再在各自子集内滑窗，从构造上杜绝泄漏：
    1. split_groups()      → 划分组索引
    2. build_windows()     → 在给定组集合内滑窗
    3. verify_no_leakage() → 显式断言两组索引无交集

归一化统计量只在训练集上计算，再应用到测试集。
"""
from __future__ import annotations

import numpy as np


def split_groups(num_groups, train_ratio=0.7, seed=0):
    """按参数组划分训练/测试索引。

    Returns
    -------
    train_idx, test_idx : ndarray
        组索引，两者无交集。
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_groups)
    n_train = int(round(num_groups * train_ratio))
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def verify_no_leakage(train_idx, test_idx):
    """断言训练/测试组索引无交集。泄漏检查必须显式做，不能假设。"""
    overlap = np.intersect1d(train_idx, test_idx)
    if overlap.size > 0:
        raise AssertionError(f"数据泄漏：{overlap.size} 个参数组同时出现在训练集与测试集")
    return True


def build_windows(data, group_idx, window=30, target="residual", include_prior=True,
                  dummy_prior=False):
    """在指定组集合内构造滑窗样本。

    Parameters
    ----------
    data : dict
        data_sim.generate_dataset() 的输出。
    group_idx : ndarray
        要使用的参数组索引。
    window : int
        时间窗长度 T（论文 T=30）。
    target : {"residual", "direct"}
        residual → 预测 r = θ − y_prior（论文式 4，PG-RLSTM 用）
        direct   → 直接预测 θ（消融对照）
    include_prior : bool
        是否把物理先验作为输入特征。
    dummy_prior : bool
        True 时用全零通道代替先验，用于"输入维度对等"的公平性对照。

    Returns
    -------
    X : ndarray (N, window, C)   输入序列
    y : ndarray (N,)             目标
    prior_now : ndarray (N,)     当前步先验值（residual 模式下用于还原角度）
    theta : ndarray (N,)         真值角度
    gid : ndarray (N,)           每个样本所属的参数组编号（用于误差溯源）
    """
    angle = data["angle"]
    z = data["z"]
    y_prior = data["y_prior"]
    T = angle.shape[1]

    X_list, y_list, p_list, th_list, g_list = [], [], [], [], []
    for g in group_idx:
        a, zz, pp = angle[g], z[g], y_prior[g]
        for i in range(T - window):
            t_now = i + window - 1          # 窗口最后一步 = 当前时刻
            win_z = zz[i:t_now + 1].reshape(-1, 1)

            if include_prior:
                win_p = pp[i:t_now + 1].reshape(-1, 1)
                if dummy_prior:
                    win_p = np.zeros_like(win_p)
                x = np.concatenate([win_z, win_p], axis=1)
            else:
                x = win_z

            theta_now = a[t_now]
            prior_now = pp[t_now]

            if target == "residual":
                yy = theta_now - prior_now
            elif target == "direct":
                yy = theta_now
            else:
                raise ValueError(f"未知 target: {target}")

            X_list.append(x)
            y_list.append(yy)
            p_list.append(prior_now)
            th_list.append(theta_now)
            g_list.append(g)

    return (np.asarray(X_list, dtype=np.float32),
            np.asarray(y_list, dtype=np.float32),
            np.asarray(p_list, dtype=np.float32),
            np.asarray(th_list, dtype=np.float32),
            np.asarray(g_list, dtype=np.int32))


def normalize(train_arrays, test_arrays):
    """用训练集统计量归一化，再应用到测试集。

    Returns
    -------
    (train_norm, test_norm, stats)
    """
    stats = []
    out_train, out_test = [], []
    for tr, te in zip(train_arrays, test_arrays):
        if tr.ndim == 3:                      # (N, T, C) → 按通道归一化
            mean = tr.mean(axis=(0, 1), keepdims=True)
            std = tr.std(axis=(0, 1), keepdims=True) + 1e-6
        else:                                 # (N,)
            mean = tr.mean()
            std = tr.std() + 1e-6
        out_train.append((tr - mean) / std)
        out_test.append((te - mean) / std)
        stats.append((mean, std))
    return out_train, out_test, stats


def make_torch_loaders(Xtr, ytr, Xte, yte, batch_size=64, seed=0):
    """构造 PyTorch DataLoader。延迟导入 torch，使本模块可在无 torch 环境下做单元测试。"""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr).unsqueeze(1))
    test_ds = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte).unsqueeze(1))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
