# -*- coding: utf-8 -*-
"""
仿真数据集生成。

严格按论文 2.1 节描述实现：
  - 每组随机采样 Bouc-Wen 参数
  - 输入为正弦角度信号（频率 0.3/0.6/1.0 Hz，幅度 30°/45°）+ 偶发脉冲扰动
  - 用 RK4 数值积分得到无噪迟滞输出 y_BW
  - 注入长期漂移 d(t) 与信号相关噪声 ε(t)
  - 传感器读数 z = y_BW + d + ε              (论文式 3)

关键改进（相对旧工程）
----------------------
1. 真实 Bouc-Wen 积分，而非 tanh 近似。
2. 同时生成"真实参数输出"和"失配先验输出"两份 y_BW：
       y_true  = BW(θ, 真实参数)      → 用来合成传感器读数
       y_prior = BW(θ, 扰动参数)      → 作为喂给模型的物理先验
   旧工程两者用同一组参数（失配量为 0），先验等于无噪答案，属于上帝视角。
3. 记录每组的真实参数与先验参数，便于后续分组划分与误差溯源。
"""
from __future__ import annotations

import numpy as np

from .bouc_wen import perturb_params, simulate_bouc_wen


def make_input_angle(num_groups, seq_len, fs, cfg, rng):
    """生成各组的输入角度序列 θ(t)。

    论文设定：频率从 {0.3, 0.6, 1.0} Hz 中随机选，幅度从 {30, 45}° 中随机选，
    并叠加偶发脉冲扰动以模拟瞬态事件。

    Returns
    -------
    angle : ndarray (G, T)
    freq  : ndarray (G,)
    amp   : ndarray (G,)
    """
    t = np.arange(seq_len) / fs
    freq = rng.choice(cfg["freq_choices"], size=num_groups)
    amp = rng.choice(cfg["amp_choices"], size=num_groups)
    phase = rng.uniform(0.0, 2 * np.pi, size=num_groups)
    phase2 = rng.uniform(0.0, 2 * np.pi, size=num_groups)
    carrier = 2 * np.pi * freq[:, None] * t[None, :] + phase[:, None]

    # 默认使用论文主实验的正弦激励；敏感性实验可切换为三角波或多频正弦。
    waveform = cfg.get("waveform", "sine")
    if waveform == "sine":
        angle = amp[:, None] * np.sin(carrier)
    elif waveform == "triangle":
        angle = amp[:, None] * (2.0 / np.pi) * np.arcsin(np.sin(carrier))
    elif waveform == "multisine":
        raw = 0.72 * np.sin(carrier) + 0.28 * np.sin(2.3 * carrier + phase2[:, None])
        angle = amp[:, None] * raw / np.max(np.abs(raw), axis=1, keepdims=True)
    else:
        raise ValueError(f"未知激励波形：{waveform}")

    # 偶发脉冲扰动
    mask = rng.random((num_groups, seq_len)) < cfg["impulse_prob"]
    impulses = rng.normal(0.0, cfg["impulse_scale"], size=(num_groups, seq_len))
    angle = angle + np.where(mask, impulses, 0.0)

    return angle, freq, amp


def make_drift(num_groups, seq_len, fs, cfg, rng):
    """长期漂移 d(t) = 缓慢趋势 + 随机游走（论文 2.1 节）。

    论文原式：d(t) = d0·sin(ωt) + η(t)，η 为随机游走。
    这里用线性下漂 + 随机游走，等价地模拟材料蠕变导致基线漂移。
    """
    t = np.arange(seq_len) / fs
    duration = seq_len / fs
    drift_amp = rng.uniform(cfg["drift_range"][0], cfg["drift_range"][1], size=num_groups)

    slow = -drift_amp[:, None] * (t[None, :] / duration)
    random_walk = np.cumsum(rng.normal(0.0, 0.01, size=(num_groups, seq_len)), axis=1)
    return slow + 0.1 * random_walk, drift_amp


def make_noise(angle, cfg, rng):
    """信号相关噪声 ε(t)：噪声强度随弯曲角度增大（论文 2.1 节）。

    sigma(t) = sigma0 · (1 + 0.5 · |θ(t)| / θ_max)
    """
    num_groups = angle.shape[0]
    sigma0 = rng.uniform(
        cfg["noise_base_range"][0], cfg["noise_base_range"][1], size=num_groups
    )
    theta_max = np.max(np.abs(angle), axis=1, keepdims=True) + 1e-6
    sigma = sigma0[:, None] * (1.0 + cfg["noise_angle_gain"] * np.abs(angle) / theta_max)
    return rng.normal(0.0, sigma), sigma0


def generate_dataset(cfg, mismatch=0.15, seed=None):
    """生成完整仿真数据集。

    Parameters
    ----------
    cfg : dict
        config.SIM
    mismatch : float
        先验参数相对真实参数的偏差幅度。0 表示上帝视角（应仅用于消融对照）。
    seed : int or None

    Returns
    -------
    data : dict，键包括
        angle     (G, T)  真值角度 θ
        z         (G, T)  传感器读数（含漂移与噪声）
        y_true    (G, T)  真实参数下的无噪 Bouc-Wen 输出
        y_prior   (G, T)  失配参数下的无噪 Bouc-Wen 输出（喂给模型的先验）
        params    (G, 4)  真实参数
        prior_params (G, 4) 先验参数
        freq, amp, drift_amp, sigma0
    """
    rng = np.random.default_rng(seed)
    # 关键：使用互相独立的随机流。
    # 如果参数扰动和噪声注入共用一个 rng，那么 δ 变化会改变后续噪声的取值，
    # 导致"只有先验质量变了"这个前提不成立 —— 各 δ 档的传感器读数会不同，
    # 横向对比失去意义。独立随机流保证：除先验外，其余数据完全一致。
    rng_params = np.random.default_rng(seed + 1)
    rng_angle = np.random.default_rng(seed + 2)
    rng_prior = np.random.default_rng(seed + 3)
    rng_drift = np.random.default_rng(seed + 4)
    rng_noise = np.random.default_rng(seed + 5)

    G, T, fs = cfg["num_groups"], cfg["seq_len"], cfg["fs"]
    dt = 1.0 / fs

    # 1. 采样真实物理参数
    params = np.stack([
        rng_params.uniform(*cfg["alpha_range"], size=G),
        rng_params.uniform(*cfg["beta_range"], size=G),
        rng_params.uniform(*cfg["gamma_range"], size=G),
        rng_params.uniform(*cfg["A_range"], size=G),
    ], axis=1)

    # 2. 输入角度
    angle, freq, amp = make_input_angle(G, T, fs, cfg, rng_angle)

    # 3. 真实参数下的无噪迟滞输出
    y_true, _ = simulate_bouc_wen(
        angle, params, dt, substeps=cfg["substeps"], n_exponent=cfg["n_exponent"]
    )

    # 4. 失配先验参数下的无噪输出 —— 这是相对旧工程的核心修正
    #    注意：扰动只消耗 rng_prior，不影响后续噪声采样
    prior_params = perturb_params(params, mismatch, rng_prior)
    y_prior, _ = simulate_bouc_wen(
        angle, prior_params, dt, substeps=cfg["substeps"], n_exponent=cfg["n_exponent"]
    )

    # 5. 注入扰动，合成传感器读数
    drift, drift_amp = make_drift(G, T, fs, cfg, rng_drift)
    noise, sigma0 = make_noise(angle, cfg, rng_noise)
    z = y_true + drift + noise

    # 6. 剔除数值异常组（发散或 NaN）
    valid = (
        np.isfinite(z).all(axis=1)
        & np.isfinite(y_true).all(axis=1)
        & np.isfinite(y_prior).all(axis=1)
        & (np.max(np.abs(z), axis=1) < 250.0)
    )
    if valid.sum() < G:
        print(f"[data_sim] 剔除 {G - int(valid.sum())} 组数值异常数据，保留 {int(valid.sum())} 组")

    return dict(
        angle=angle[valid],
        z=z[valid],
        y_true=y_true[valid],
        y_prior=y_prior[valid],
        params=params[valid],
        prior_params=prior_params[valid],
        freq=freq[valid],
        amp=amp[valid],
        drift_amp=drift_amp[valid],
        sigma0=sigma0[valid],
        mismatch=mismatch,
    )


def generate_structural_mismatch_dataset(cfg, mismatch=0.0, seed=None):
    """用 Preisach 真值 + Bouc-Wen 先验构造结构失配数据。

    真值传感器输出由 Preisach 继电器模型生成，而先验始终由 Bouc-Wen 模型计算。
    因此即使 δ=0，先验与真值仍存在模型结构差异；δ 只表示 Bouc-Wen 先验参数
    相对其名义参数的额外扰动。
    """
    from .preisach import simulate_preisach

    rng_params = np.random.default_rng(seed + 1)
    rng_angle = np.random.default_rng(seed + 2)
    rng_truth = np.random.default_rng(seed + 6)
    rng_prior = np.random.default_rng(seed + 3)
    rng_drift = np.random.default_rng(seed + 4)
    rng_noise = np.random.default_rng(seed + 5)

    G, T, fs = cfg["num_groups"], cfg["seq_len"], cfg["fs"]
    dt = 1.0 / fs

    prior_params_nominal = np.stack([
        rng_params.uniform(*cfg["alpha_range"], size=G),
        rng_params.uniform(*cfg["beta_range"], size=G),
        rng_params.uniform(*cfg["gamma_range"], size=G),
        rng_params.uniform(*cfg["A_range"], size=G),
    ], axis=1)
    angle, freq, amp = make_input_angle(G, T, fs, cfg, rng_angle)
    y_true, truth_meta = simulate_preisach(angle, rng_truth)
    prior_params = perturb_params(prior_params_nominal, mismatch, rng_prior)
    y_prior, _ = simulate_bouc_wen(
        angle, prior_params, dt, substeps=cfg["substeps"], n_exponent=cfg["n_exponent"]
    )
    drift, drift_amp = make_drift(G, T, fs, cfg, rng_drift)
    noise, sigma0 = make_noise(angle, cfg, rng_noise)
    z = y_true + drift + noise

    valid = (
        np.isfinite(z).all(axis=1)
        & np.isfinite(y_true).all(axis=1)
        & np.isfinite(y_prior).all(axis=1)
        & (np.max(np.abs(z), axis=1) < 250.0)
    )
    return dict(
        angle=angle[valid], z=z[valid], y_true=y_true[valid], y_prior=y_prior[valid],
        params=prior_params_nominal[valid], prior_params=prior_params[valid],
        freq=freq[valid], amp=amp[valid], drift_amp=drift_amp[valid],
        sigma0=sigma0[valid], mismatch=mismatch, truth_model="Preisach",
        truth_meta={k: np.asarray(v)[valid] if isinstance(v, np.ndarray) else v
                    for k, v in truth_meta.items()},
    )
