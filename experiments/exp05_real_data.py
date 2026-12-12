# -*- coding: utf-8 -*-
"""
实验 05：公开真实传感器数据集验证（消除"纯仿真"软肋）。

数据集
------
Mendeley Data「Experimental data for the hysteresis assessment in Force Sensing
Resistors」，DOI: 10.17632/6zs576k4bc.2，许可 CC BY 4.0。
贡献者 Leonel Paredes-Madrid。

内容：FlexiForce 与 Interlink 两种力敏电阻（FSR，压阻式）在加载-卸载条件下的
输出电压。每种型号 16 个样本，4 种激励电压（1.25/2.5/5/7.5 V），
两种读出电路（反相放大器、分压器）。

字段（0-indexed）
----------------
  列 3         标称力，由载荷传感器闭环标定 → 本实验的真值
  列 4,6,…,34  16 个传感器的输出电压（奇数列未使用）
  列 36        施加的激励电压

数据结构（实测核对）
--------------------
  每个文件 140 行 = 35 个时间点 × 4 种激励电压（逐行交织）。
  标称力是周期为 4 个时间点的方波（0 ↔ 2），即约 12 个加载-卸载循环，
  末段出现力 = 1 的中间档。
  因此每个「条件」= (文件, 激励电压) 是一条长度 35 的时间序列。

任务
----
由传感器输出电压估计标称力（传感器标定的逆问题），并补偿迟滞与漂移。

为什么这个验证对本论文有意义
----------------------------
1. 真实的压阻传感器、真实的迟滞与漂移，不是仿真。
2. 先验参数在**训练样本**上辨识，再用于**未见过的测试样本** ——
   由此产生的参数失配是真实存在的，不是人为注入的。
   这恰好正面验证 exp02 的核心结论：物理先验要准到什么程度才值得嵌入。
3. 按**样本（specimen）**划分训练/测试，与仿真实验的 group-wise 划分一致，
   不存在滑窗泄漏。

与仿真实验的差异（如实说明）
----------------------------
  测量量是力而非弯曲角。迟滞补偿是同一类问题，但物理量纲不同。
  论文中应表述为"在公开压阻传感器迟滞数据集上的补充验证"。

用法
----
    python -m experiments.exp05_real_data              # 完整
    python -m experiments.exp05_real_data --quick      # 调试（2 次重复）
    python -m experiments.exp05_real_data --inspect    # 只看数据
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.bouc_wen import simulate_bouc_wen
from src.dataset import build_windows
from src.evaluate import compute_metrics, summarize_runs
from src.models import build_model
from src.train import reconstruct_angle, resolve_device, set_seed, train_model

DATA_DIR = C.ROOT / "data" / "raw"
WINDOW = 8            # 序列只有 35 点，窗口取 8 → 每条 27 个样本
DT = 1.0              # 采样间隔未知；Bouc-Wen 的 dt 尺度会被参数吸收
SENSOR_COLS = list(range(4, 35, 2))   # 16 个传感器的输出电压列
FORCE_COL = 3
EXCITE_COL = 36
N_SPECIMEN = 16

FILES = [
    "trial_b_FlexiForce_amplifier_rf_3k.txt",
    "trial_b_FlexiForce_divider_rd_10k.txt",
    "trial_b_Interlink_amplifier_rf_840.txt",
    "trial_b_Interlink_divider_rd_2200.txt",
]


# ------------------------------------------------------------------ 数据加载
def load_fsr():
    """加载全部文件，按「条件」组织成时间序列。

    Returns
    -------
    list of dict，每个 dict 对应一个 (文件, 激励电压) 条件：
        force (16, T) 标称力；volt (16, T) 传感器电压；
        cond 条件名；model 传感器型号；circuit 读出电路
    """
    seqs = []
    for fn in FILES:
        path = DATA_DIR / fn
        if not path.exists():
            raise FileNotFoundError(f"缺少数据文件：{path}")
        a = np.loadtxt(path)
        v = a[:, EXCITE_COL]
        for vv in np.unique(v):
            m = v == vv
            force = a[m][:, FORCE_COL]              # (T,)
            volt = a[m][:, SENSOR_COLS].T           # (16, T)
            model = "FlexiForce" if "FlexiForce" in fn else "Interlink"
            circuit = "amplifier" if "amplifier" in fn else "divider"
            seqs.append(dict(
                cond=f"{model}_{circuit}_{vv}V",
                model=model, circuit=circuit, excite=float(vv),
                force=np.repeat(force[None, :], N_SPECIMEN, axis=0),
                volt=volt,
            ))
    return seqs


# ------------------------------------------------------------------ 先验辨识
def bw_predict(z, params):
    """用给定参数对输入 z 跑 Bouc-Wen，得到先验输出。"""
    G = z.shape[0]
    p = np.repeat(np.asarray(params, dtype=np.float64)[None, :], G, axis=0)
    y, _ = simulate_bouc_wen(z, p, DT, substeps=4, n_exponent=1)
    return y


def fit_prior_params(z_train, f_train, seed=0):
    """在训练样本上辨识 Bouc-Wen 参数（最小二乘）。

    关键：只用训练样本拟合，随后应用到测试样本 —— 由此产生的参数失配是真实的。
    """
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    inits = [
        [0.5, 1.0, 0.5, 1.0],
        [0.3, 2.0, -0.5, 2.0],
        [0.7, 0.5, 1.0, 0.5],
        [0.5, 3.0, 0.0, 1.5],
        [0.2, 0.2, 0.2, 3.0],
        [0.8, 8.0, -2.0, 0.3],
        [0.1, 0.05, 0.05, 5.0],
        [0.9, 0.1, -0.1, 0.1],
    ]
    lb = [0.01, 1e-3, -10.0, 1e-3]
    ub = [0.99, 50.0, 10.0, 50.0]

    def resid(p):
        return (bw_predict(z_train, p) - f_train).ravel()

    for init in inits:
        p0 = np.clip(np.array(init) * (1 + 0.1 * rng.uniform(-1, 1, 4)), lb, ub)
        try:
            r = least_squares(resid, p0, bounds=(lb, ub), max_nfev=400)
            if r.cost < best_cost:
                best_cost, best = r.cost, r.x
        except Exception:
            continue
    return best, best_cost


# ------------------------------------------------------------------ 数据整理
def build_real_data(seqs, train_spec, seed=0):
    """整理成与仿真实验同构的 dict，并生成先验。

    电压按条件归一化（用训练样本统计量），使不同电路/激励电压可比。
    分压器电路的电压随力增大而减小（反相），此时把归一化电压取反，
    使输入与力同向 —— Bouc-Wen 假设输入单调递增，否则先验无法拟合。
    """
    angle_list, z_list, yp_list = [], [], []
    prior_by_cond = {}

    for s in seqs:
        f, v = s["force"], s["volt"]           # (16, T)
        mu = v[train_spec].mean()
        sd = v[train_spec].std() + 1e-8
        vn = (v - mu) / sd

        corr = np.corrcoef(vn[train_spec].ravel(), f[train_spec].ravel())[0, 1]
        flipped = bool(corr < 0)
        if flipped:
            vn = -vn

        params, _ = fit_prior_params(vn[train_spec], f[train_spec], seed=seed)
        yp = bw_predict(vn, params)            # 对全部 16 个样本都算先验
        prior_by_cond[s["cond"]] = dict(
            params=[float(x) for x in params],
            prior_rmse=float(np.sqrt(np.mean((yp - f) ** 2))),
            sign_flipped=flipped,
        )
        angle_list.append(f)
        z_list.append(vn)
        yp_list.append(yp)

    data = dict(
        angle=np.concatenate(angle_list, axis=0),
        z=np.concatenate(z_list, axis=0),
        y_prior=np.concatenate(yp_list, axis=0),
    )
    spec_ids = np.tile(np.arange(N_SPECIMEN), len(seqs))
    return data, spec_ids, prior_by_cond


def inspect(seqs):
    print("=" * 74)
    print(f"真实 FSR 数据集 | {len(seqs)} 个条件 × {N_SPECIMEN} 样本")
    print("=" * 74)
    for s in seqs:
        f, v = s["force"][0], s["volt"]
        print(f"  {s['cond']:<34} T={len(f)}  力 {f.min():.1f}~{f.max():.1f}"
              f"  电压 {v.min():+.3f}~{v.max():+.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--device", default=None, help="强制指定设备，如 cpu / cuda")
    args = ap.parse_args()

    seqs = load_fsr()
    inspect(seqs)
    if args.inspect:
        return

    # ---- 按样本划分（与仿真实验的 group-wise 一致） ----
    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(N_SPECIMEN)
    n_tr = int(round(N_SPECIMEN * 0.7))
    train_spec, test_spec = np.sort(perm[:n_tr]), np.sort(perm[n_tr:])
    print(f"\n样本划分：训练 {len(train_spec)} 个 {list(map(int, train_spec))}"
          f" / 测试 {len(test_spec)} 个 {list(map(int, test_spec))}")

    data, spec_ids, prior_by_cond = build_real_data(seqs, train_spec, seed=C.SEED)

    is_train = np.isin(spec_ids, train_spec)
    train_idx, test_idx = np.where(is_train)[0], np.where(~is_train)[0]
    print(f"序列级：训练 {len(train_idx)} 条 / 测试 {len(test_idx)} 条")

    print("\n[先验辨识结果（仅用训练样本拟合）]")
    for c, d in prior_by_cond.items():
        print(f"  {c:<34} 先验 RMSE={d['prior_rmse']:.4f}"
              f"  α={d['params'][0]:.3f} β={d['params'][1]:.3f}"
              f" γ={d['params'][2]:.3f} A={d['params'][3]:.3f}")

    # ---- 先验直接作为估计（无学习） ----
    _, _, pte, thte, _ = build_windows(data, test_idx, WINDOW, "residual", True)
    prior_only = compute_metrics(thte, pte)
    print(f"\n[先验直接估计] RMSE={prior_only['rmse']:.4f}  MAE={prior_only['mae']:.4f}")

    # ---- 静态映射基线：只用当前时刻电压做线性回归 ----
    # 用来回答"这个问题里迟滞到底占多少"：若线性回归已接近 LSTM，
    # 说明电压→力几乎是静态映射，迟滞贡献有限。必须如实报告。
    ztr_now, ftr_now, zte_now, fte_now = [], [], [], []
    for g in train_idx:
        ztr_now.append(data["z"][g][WINDOW - 1:])
        ftr_now.append(data["angle"][g][WINDOW - 1:])
    for g in test_idx:
        zte_now.append(data["z"][g][WINDOW - 1:])
        fte_now.append(data["angle"][g][WINDOW - 1:])
    ztr_now = np.concatenate(ztr_now)
    ftr_now = np.concatenate(ftr_now)
    zte_now = np.concatenate(zte_now)
    fte_now = np.concatenate(fte_now)
    A_lin = np.vstack([ztr_now, np.ones_like(ztr_now)]).T
    coef, *_ = np.linalg.lstsq(A_lin, ftr_now, rcond=None)
    lin_pred = np.vstack([zte_now, np.ones_like(zte_now)]).T @ coef
    static_lin = compute_metrics(fte_now, lin_pred)
    print(f"[静态线性映射] RMSE={static_lin['rmse']:.4f}  MAE={static_lin['mae']:.4f}"
          f"  (斜率 {coef[0]:+.4f}, 截距 {coef[1]:+.4f})")

    # ---- 训练对比 ----
    repeats = C.REPEATS_QUICK if args.quick else C.REPEATS
    cfg = dict(C.TRAIN)
    cfg["batch_size"] = 128
    cfg["epochs"] = 60 if args.quick else 300
    cfg["lr"] = 2e-3
    if args.device:
        cfg["device"] = args.device
    device = resolve_device(cfg["device"])

    results = {"prior_only": summarize_runs([prior_only]),
               "static_linear": summarize_runs([static_lin])}
    raw = {}
    raw_path = C.RESULTS_DIR / f"exp05_real_data_{'quick' if args.quick else 'full'}_raw.json"

    for name, kw in [("lstm", dict(target="direct", include_prior=False)),
                     ("dim_matched_lstm", dict(target="direct", include_prior=True,
                                               dummy_prior=True)),
                     ("pg_rlstm", dict(target="residual", include_prior=True))]:
        runs = []
        print(f"\n[{name}]")
        Xtr, ytr, _, _, _ = build_windows(data, train_idx, WINDOW,
                                          kw["target"], kw["include_prior"],
                                          kw.get("dummy_prior", False))
        Xte, yte, pte_, thte_, _ = build_windows(data, test_idx, WINDOW,
                                                 kw["target"], kw["include_prior"],
                                                 kw.get("dummy_prior", False))
        xm, xs = Xtr.mean(), Xtr.std() + 1e-8
        ym, ys = ytr.mean(), ytr.std() + 1e-8
        Xtr_t = torch.from_numpy((Xtr - xm) / xs).float().to(device)
        ytr_t = torch.from_numpy((ytr - ym) / ys).float().unsqueeze(1).to(device)
        Xte_t = torch.from_numpy((Xte - xm) / xs).float().to(device)
        yte_t = torch.from_numpy((yte - ym) / ys).float().unsqueeze(1).to(device)

        for r in range(repeats):
            set_seed(C.SEED + 5000 * r)
            model = build_model(name, Xtr.shape[2], cfg, WINDOW).to(device)
            train_model(model, Xtr_t, ytr_t, Xte_t, yte_t, cfg, device)
            model.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, Xte_t.shape[0], 8192):
                    outs.append(model(Xte_t[i:i + 8192]).cpu().numpy().ravel())
            pred = reconstruct_angle(np.concatenate(outs), (ym, ys), pte_, kw["target"])
            m = compute_metrics(thte_, pred)
            runs.append(m)
            print(f"  run {r + 1}/{repeats}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}")
        raw[name] = runs
        results[name] = summarize_runs(runs)

    # ---- 汇总 ----
    print("\n" + "=" * 74)
    print(f"{'方法':<16}{'RMSE':>20}{'MAE':>20}")
    print("-" * 74)
    for k, s in results.items():
        print(f"{k:<16}{s['rmse_mean']:>12.4f} ±{s['rmse_std']:<6.4f}"
              f"{s['mae_mean']:>12.4f}")

    l, p = results["lstm"]["rmse_mean"], results["pg_rlstm"]["rmse_mean"]
    print(f"\nPG-RLSTM 相对 LSTM 提升：{(l - p) / l * 100:+.1f}%")
    print(f"PG-RLSTM 相对纯先验提升："
          f"{(prior_only['rmse'] - p) / prior_only['rmse'] * 100:+.1f}%")

    from src.evaluate import wilcoxon_test
    p_wil = wilcoxon_test([m["rmse"] for m in raw["lstm"]],
                          [m["rmse"] for m in raw["pg_rlstm"]])
    print(f"配对 Wilcoxon (PG-RLSTM vs LSTM) p = {p_wil:.3e}")

    tag = "quick" if args.quick else "full"
    out_path = C.RESULTS_DIR / f"exp05_real_data_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dict(results=results, prior=prior_by_cond,
                       wilcoxon_pg_vs_lstm=p_wil,
                       train_spec=list(map(int, train_spec)),
                       test_spec=list(map(int, test_spec))),
                  f, indent=2, ensure_ascii=False)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存：{out_path}")
    print(f"原始重复序列已保存：{raw_path}")


if __name__ == "__main__":
    main()
