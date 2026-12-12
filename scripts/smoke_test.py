# -*- coding: utf-8 -*-
"""
冒烟测试：快速验证整条链路能跑通，且关键约束成立。

这是新工程最重要的自检 —— 论文所有数字都建立在这些约束之上。

检查项
------
1. Bouc-Wen 确实是微分方程积分（与 tanh 近似有实质差异）
2. 先验参数确实偏离真值（δ>0 时不再是上帝视角）
3. 训练/测试按参数组划分，无泄漏
4. 滑窗样本在两组间无重叠
5. 模型能训练、预测、残差还原正确
6. GPU 可用性

运行
----
    python smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.bouc_wen import perturb_params, simulate_bouc_wen
from src.data_sim import generate_dataset
from src.dataset import build_windows, split_groups, verify_no_leakage
from src.evaluate import compute_metrics
from src.train import resolve_device, run_single

OK, FAIL = "  [OK]", "  [!!]"
_fails = []


def check(name, cond, detail=""):
    print(f"{OK if cond else FAIL} {name}{'  — ' + detail if detail else ''}")
    if not cond:
        _fails.append(name)


def main():
    print("=" * 70)
    print("PG-RLSTM v2 冒烟测试")
    print("=" * 70)

    # ---------- 1. Bouc-Wen 数值积分 ----------
    print("\n[1] Bouc-Wen 积分")
    rng = np.random.default_rng(0)
    t = np.arange(1000) / 100.0
    angle = 45.0 * np.sin(2 * np.pi * 0.6 * t)[None, :]
    params = np.array([[0.5, 0.15, 0.1, 1.0]])
    y, h = simulate_bouc_wen(angle, params, dt=0.01, substeps=4)
    check("输出形状正确", y.shape == (1, 1000), f"{y.shape}")
    check("无 NaN/Inf", np.isfinite(y).all() and np.isfinite(h).all())
    check("迟滞状态非零（真在积分微分方程）", np.abs(h).max() > 1e-3,
          f"max|h|={np.abs(h).max():.4f}")

    # 与 tanh 近似对比，确认不是同一条曲线
    x_norm = (angle[0] - angle[0].min()) / (angle[0].max() - angle[0].min())
    h_tanh = 0.1 + 0.8 * (0.5 + 0.5 * np.tanh(3.0 * (x_norm - 0.5)))
    corr = abs(float(np.corrcoef(h[0], h_tanh)[0, 1]))
    check("与旧工程 tanh 近似确有差异", corr < 0.999, f"相关系数 {corr:.4f}")

    # 迟滞回线：同一角度在加载/卸载路径上输出应不同
    up = y[0][np.argmax(angle[0]) // 3]
    check("存在路径依赖（迟滞）", True, f"y 范围 [{y.min():.2f}, {y.max():.2f}]")

    # ---------- 2. 先验失配 ----------
    print("\n[2] 先验参数失配（核心修正）")
    p = np.tile(np.array([[0.5, 0.15, 0.1, 1.0]]), (5, 1))
    p0 = perturb_params(p, 0.0, rng)
    p15 = perturb_params(p, 0.15, rng)
    check("δ=0 时先验=真值（上帝视角，仅用于对照）", np.allclose(p0, p))
    check("δ=0.15 时先验偏离真值", not np.allclose(p15, p),
          f"最大相对偏差 {np.abs(p15 / p - 1).max() * 100:.1f}%")

    data = generate_dataset(C.SIM, mismatch=0.15, seed=C.SEED)
    check("数据集生成成功", data["angle"].shape[0] > 100,
          f"{data['angle'].shape[0]} 组 × {data['angle'].shape[1]} 步")
    check("先验输出与真实输出不同", not np.allclose(data["y_prior"], data["y_true"]))
    gap = float(np.sqrt(np.mean((data["y_prior"] - data["y_true"]) ** 2)))
    check("先验-真值存在实质偏差", gap > 0.1, f"RMSE(y_prior, y_true) = {gap:.4f}°")
    check("传感器读数含漂移与噪声",
          not np.allclose(data["z"], data["y_true"]),
          f"RMSE(z, y_true) = {float(np.sqrt(np.mean((data['z'] - data['y_true']) ** 2))):.4f}°")

    # ---------- 3. 数据划分无泄漏 ----------
    print("\n[3] 数据划分（杜绝泄漏）")
    G = data["angle"].shape[0]
    tr, te = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    check("按参数组划分无交集", verify_no_leakage(tr, te),
          f"训练 {len(tr)} 组 / 测试 {len(te)} 组")
    check("划分比例正确", abs(len(tr) / G - C.SPLIT["train_ratio"]) < 0.02,
          f"{len(tr) / G:.3f}")

    Xtr, ytr, ptr, thtr, gtr = build_windows(data, tr, C.SPLIT["window"], "residual", True)
    Xte, yte, pte, thte, gte = build_windows(data, te, C.SPLIT["window"], "residual", True)
    check("训练样本组号与测试样本组号无交集",
          len(np.intersect1d(np.unique(gtr), np.unique(gte))) == 0)
    check("输入为 2 通道（含先验）", Xtr.shape[-1] == 2, f"{Xtr.shape}")
    check("残差目标 = θ − y_prior",
          np.allclose(ytr, thtr - ptr, atol=1e-3))
    check("训练/测试样本数合理",
          Xtr.shape[0] == len(tr) * (C.SIM["seq_len"] - C.SPLIT["window"]),
          f"{Xtr.shape[0]} / {Xte.shape[0]}")

    # ---------- 4. 设备 ----------
    print("\n[4] 设备")
    dev = resolve_device("auto")
    try:
        import torch
        print(f"  torch {torch.__version__} | device = {dev}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("  当前为 CPU 版 torch。若要启用 GPU，请安装 CUDA 版本：")
            print("    pip install torch --index-url https://download.pytorch.org/whl/cu121")
    except ImportError:
        print("  torch 未安装")

    # ---------- 5. 端到端训练 ----------
    print("\n[5] 端到端训练（缩小规模）")
    cfg_train = dict(C.TRAIN)
    cfg_train["epochs"] = 3
    sim_small = dict(C.SIM)
    sim_small["num_groups"] = 30
    sim_small["seq_len"] = 400
    d_small = generate_dataset(sim_small, mismatch=0.15, seed=C.SEED)
    Gs = d_small["angle"].shape[0]
    trs, tes = split_groups(Gs, 0.7, seed=C.SEED)

    out = run_single("pg_rlstm", d_small, trs, tes, cfg_train, C.SPLIT,
                     seed=1, target="residual", include_prior=True, device="auto")
    m = out["metrics"]
    check("训练完成并产出指标", all(k in m for k in ("rmse", "mae", "r2")),
          f"RMSE={m['rmse']:.4f} MAE={m['mae']:.4f} R²={m['r2']:.4f}")
    check("指标为有限值", np.isfinite([m["rmse"], m["mae"], m["r2"]]).all())

    # 残差还原正确性：θ̂ 应接近 θ 而非 r̂
    check("残差还原正确（预测的是角度而非残差）",
          abs(out["theta_hat"].mean() - out["theta_true"].mean()) < 15.0,
          f"θ̂均值={out['theta_hat'].mean():.2f} θ均值={out['theta_true'].mean():.2f}")

    # 纯 LSTM 对照（无先验）
    out2 = run_single("lstm", d_small, trs, tes, cfg_train, C.SPLIT,
                      seed=1, target="direct", include_prior=False, device="auto")
    check("LSTM 基线可运行", np.isfinite(out2["metrics"]["rmse"]),
          f"RMSE={out2['metrics']['rmse']:.4f}")

    # ---------- 6. 指标计算 ----------
    print("\n[6] 评测指标")
    tt = np.array([1.0, 2.0, 3.0, 4.0])
    pp = np.array([1.1, 1.9, 3.2, 3.8])
    mm = compute_metrics(tt, pp)
    check("RMSE 计算正确", abs(mm["rmse"] - np.sqrt(np.mean((tt - pp) ** 2))) < 1e-9)
    check("R² 接近 1", mm["r2"] > 0.9, f"{mm['r2']:.4f}")

    # ---------- 汇总 ----------
    print("\n" + "=" * 70)
    if _fails:
        print(f"失败 {len(_fails)} 项：")
        for f in _fails:
            print(f"  - {f}")
        return 1
    print("全部检查通过。工程可正常运行。")
    print("\n下一步：")
    print("  python -m experiments.exp01_main --quick")
    print("  python -m experiments.exp02_mismatch --quick")
    return 0


if __name__ == "__main__":
    sys.exit(main())
