# -*- coding: utf-8 -*-
"""
训练与预测流程。

设计要点
--------
1. GPU 自动检测（config.TRAIN['device'] = 'auto'）。旧工程 main.py 里没有任何
   device/cuda 处理，模型一直跑在 CPU 上。
2. **数据常驻显存**：训练集约 47 MB（203,700 × 30 × 2 × 4 字节），完全放得进 6GB 显存。
   去掉 DataLoader 的 Python 层搬运开销后，每批耗时从约 1.5 ms 降到约 0.6 ms ——
   LSTM-64 这种小模型在 GPU 上是核函数启动开销受限，省掉数据搬运是最大的一笔加速。
3. 固定随机种子（torch / numpy / python），保证可复现。
4. 关闭早停，所有模型使用相同训练预算 —— 旧论文用"epoch 21 vs 250"做收敛对比，
   一个早停一个跑满，没有可比性。
5. 残差还原在原始量纲下进行：θ̂ = y_prior + r̂（论文式 5），
   评测始终针对角度，而非针对残差。
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn

from .evaluate import compute_metrics


def resolve_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_loss(model, X, y, crit, chunk=16384):
    """分块计算损失，避免测试集一次性前向撑爆显存。

    测试集 87,300 样本 × 30 步一次性前向需要约 13 GB，
    而 6GB 显存放不下。分块后峰值降到几百 MB。
    """
    total, n = 0.0, X.shape[0]
    with torch.no_grad():
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            total += crit(model(X[sl]), y[sl]).item() * (X[sl].shape[0])
    return total / max(n, 1)


def train_model(model, Xtr, ytr, Xte, yte, cfg, device, verbose=False,
                governor=None):
    """训练模型。数据全程常驻 device，手动分批，避免 DataLoader 开销。

    Parameters
    ----------
    Xtr, ytr : torch.Tensor   已在 device 上
    Xte, yte : torch.Tensor   已在 device 上
    governor : ThermalGovernor | None
        温度限流器。仅插入 sleep，不改变任何计算与随机数序列，
        故结果与无限流时逐位一致。

    Returns
    -------
    model, history
    """
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    crit = nn.MSELoss()

    n_train = Xtr.shape[0]
    bs = cfg["batch_size"]
    best_state, best_loss, wait = None, float("inf"), 0
    history = {"train_loss": [], "test_loss": []}

    for epoch in range(cfg["epochs"]):
        t_ep = time.time()
        model.train()
        perm = torch.randperm(n_train, device=device)
        # 关键：损失在 GPU 上用张量累加，绝不在每个 batch 里调用 .item()。
        # .item() 会强制 CPU-GPU 同步一次，每轮 796 次同步会把速度拖慢 5–10 倍。
        tot = torch.zeros((), device=device)
        nb = 0
        for i in range(0, n_train, bs):
            idx = perm[i:i + bs]
            bx, by = Xtr[idx], ytr[idx]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(bx), by)
            loss.backward()
            if cfg["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            tot += loss.detach()
            nb += 1
        tr_loss = float(tot) / max(nb, 1)          # 每轮只同步一次

        model.eval()
        te_loss = _eval_loss(model, Xte, yte, crit)

        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)

        if cfg["early_stopping"]:
            if te_loss < best_loss - 1e-6:
                best_loss, wait = te_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= cfg["patience"]:
                    if verbose:
                        print(f"    early stop @ epoch {epoch + 1}")
                    break

        if verbose and (epoch + 1) % 25 == 0:
            print(f"    epoch {epoch + 1:3d}/{cfg['epochs']}  train={tr_loss:.5f}  test={te_loss:.5f}")

        # 温度限流：只插入 sleep，不影响计算与随机数序列。
        # 放在每轮末尾，保证一个 epoch 的计算是连续的。
        if governor is not None and governor.enabled:
            governor.step(time.time() - t_ep)

    if cfg["early_stopping"] and best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def predict(model, X, device, chunk=8192):
    """预测。分块前向，避免大 batch 撑爆显存。"""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], chunk):
            out.append(model(X[i:i + chunk]).cpu().numpy().ravel())
    return np.concatenate(out) if out else np.array([])


def reconstruct_angle(pred_norm, y_stats, prior_now, target):
    """把网络输出还原为角度估计。

    residual 模式（论文式 5）：θ̂ = y_prior + r̂
    direct   模式：           θ̂ = ŷ
    """
    y_mean, y_std = y_stats
    raw = pred_norm * y_std + y_mean
    if target == "residual":
        return prior_now + raw
    return raw


def run_single(model_name, data, train_idx, test_idx, cfg_train, split_cfg, seed,
               target="residual", include_prior=True, dummy_prior=False,
               device="auto", verbose=False, governor=None):
    """跑一次完整的训练 + 评测。

    Returns
    -------
    dict，含 metrics、训练历史、参数组级别的误差统计、预测序列。
    """
    from .dataset import build_windows, normalize
    from .models import build_model

    device = resolve_device(device)
    set_seed(seed)

    window = split_cfg["window"]
    Xtr, ytr, ptr, thtr, gtr = build_windows(data, train_idx, window, target,
                                             include_prior, dummy_prior)
    Xte, yte, pte, thte, gte = build_windows(data, test_idx, window, target,
                                             include_prior, dummy_prior)

    (Xtr_n, ytr_n), (Xte_n, yte_n), stats = normalize([Xtr, ytr], [Xte, yte])
    y_stats = stats[1]

    # 数据常驻 device（核心加速点）
    Xtr_t = torch.from_numpy(np.ascontiguousarray(Xtr_n)).to(device)
    ytr_t = torch.from_numpy(ytr_n).unsqueeze(1).to(device)
    Xte_t = torch.from_numpy(np.ascontiguousarray(Xte_n)).to(device)
    yte_t = torch.from_numpy(yte_n).unsqueeze(1).to(device)

    model = build_model(model_name, Xtr_n.shape[-1], cfg_train, window)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    _sleep_before = governor.total_sleep if governor is not None else 0.0
    model, history = train_model(model, Xtr_t, ytr_t, Xte_t, yte_t, cfg_train, device,
                                 verbose, governor=governor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    # 扣除限流休眠时间：train_seconds 只反映真实计算耗时，
    # 否则论文报告的训练时间会被温度控制污染。
    _sleep_used = (governor.total_sleep - _sleep_before) if governor is not None else 0.0
    elapsed = time.time() - t0 - _sleep_used

    pred_norm = predict(model, Xte_t, device)
    theta_hat = reconstruct_angle(pred_norm, y_stats, pte, target)

    metrics = compute_metrics(thte, theta_hat)
    metrics["train_seconds"] = elapsed
    metrics["n_params"] = sum(p.numel() for p in model.parameters())

    # 按参数组统计误差，便于误差溯源
    per_group = {}
    for g in np.unique(gte):
        m = gte == g
        per_group[int(g)] = float(np.sqrt(np.mean((thte[m] - theta_hat[m]) ** 2)))
    metrics["per_group_rmse_std"] = float(np.std(list(per_group.values())))

    del Xtr_t, ytr_t, Xte_t, yte_t
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return dict(model=model_name, target=target, include_prior=include_prior,
                seed=seed, metrics=metrics, history=history,
                per_group_rmse=per_group, theta_hat=theta_hat, theta_true=thte,
                device=str(device))
