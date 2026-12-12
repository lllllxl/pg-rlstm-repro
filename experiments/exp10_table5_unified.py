# -*- coding: utf-8 -*-
"""
实验 10：表 5 信息匹配对照 —— 统一随机种子调度重跑（回应第二轮审稿 Major 3）。

问题
----
审稿人指出表 5 声称"所有行共享相同随机种子"，但实际混用了两套调度：
    Plain LSTM                        → 取自表 1（主调度 20261205 + 1000r, n=10）
    Physical prior, direct target     → 取自表 2（消融调度 20261205 + 2000r, n=10）
    Low-pass / Group-shuffled         → exp08 对照（消融调度, n=6）
因此声明与数据不符。

本实验
------
用**单一消融调度**（seed = C.SEED + 2000r）重跑表 5 全部四行，n = 6 完全配对，
使"所有行共享相同架构、输入、目标、训练调度与随机种子"这一声明成立。
与主表（表 1）的关系在正文中说明：表 1 用主调度 n=10，表 5 用消融调度 n=6。

用法
----
    python -m experiments.exp10_table5_unified
    python -m experiments.exp10_table5_unified --quick
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from experiments.exp08_revision_jobs import apply_channel
from src.data_sim import generate_dataset
from src.dataset import build_windows, split_groups, verify_no_leakage
from src.evaluate import compute_metrics, summarize_runs, wilcoxon_test
from src.models import build_model
from src.train import reconstruct_angle, resolve_device, set_seed, train_model

# 表 5 四行：(名称, 是否含先验通道, 是否全零通道, 对照通道)
ROWS = [
    ("plain_lstm",     False, False, None),
    ("prior_direct",   True,  False, None),
    ("lowpass",        True,  False, "lowpass"),
    ("shuffle",        True,  False, "shuffle"),
]
N_RUNS = 6
SEED_BASE = 2000   # 消融调度：seed = C.SEED + 2000 * r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    data = generate_dataset(C.SIM, mismatch=0.05, seed=C.SEED)
    G = data["angle"].shape[0]
    train_idx, test_idx = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(train_idx, test_idx)
    print(f"参数组 {G}：训练 {len(train_idx)} / 测试 {len(test_idx)}")

    cfg = dict(C.TRAIN)
    cfg["epochs"] = 60 if args.quick else 200
    if args.device:
        cfg["device"] = args.device
    device = resolve_device(cfg["device"])
    n_runs = 2 if args.quick else N_RUNS

    raw, results = {}, {}
    for name, inc, dum, ch in ROWS:
        d = data if ch is None else apply_channel(data, ch)
        # direct target：与表 5 声明一致
        Xtr, ytr, _, _, _ = build_windows(d, train_idx, C.SPLIT["window"], "direct", inc, dum)
        Xte, yte, pte_, thte_, _ = build_windows(d, test_idx, C.SPLIT["window"], "direct", inc, dum)
        xm, xs = Xtr.mean(), Xtr.std() + 1e-8
        ym, ys = ytr.mean(), ytr.std() + 1e-8
        Xtr_t = torch.from_numpy((Xtr - xm) / xs).float().to(device)
        ytr_t = torch.from_numpy((ytr - ym) / ys).float().unsqueeze(1).to(device)
        Xte_t = torch.from_numpy((Xte - xm) / xs).float().to(device)
        yte_t = torch.from_numpy((yte - ym) / ys).float().unsqueeze(1).to(device)

        runs = []
        print(f"\n[{name}]")
        for r in range(n_runs):
            set_seed(C.SEED + SEED_BASE * r)     # 单一消融调度，四行完全配对
            model = build_model("lstm", Xtr.shape[2], cfg, C.SPLIT["window"]).to(device)
            train_model(model, Xtr_t, ytr_t, Xte_t, yte_t, cfg, device)
            model.eval()
            outs = []
            with torch.no_grad():
                for i in range(0, Xte_t.shape[0], 8192):
                    outs.append(model(Xte_t[i:i + 8192]).cpu().numpy().ravel())
            pred = reconstruct_angle(np.concatenate(outs), (ym, ys), pte_, "direct")
            m = compute_metrics(thte_, pred)
            runs.append(m)
            print(f"  run {r + 1}/{n_runs}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}")
        raw[name] = runs
        results[name] = summarize_runs(runs)

    print("\n" + "=" * 74)
    print(f"{'配置':<18}{'RMSE':>22}{'相对 plain':>14}{'相对先验':>14}")
    print("-" * 74)
    pl = results["plain_lstm"]["rmse_mean"]
    pr = results["prior_direct"]["rmse_mean"]
    for k in ("plain_lstm", "prior_direct", "lowpass", "shuffle"):
        v = results[k]["rmse_mean"]
        print(f"{k:<18}{v:>14.4f} ±{results[k]['rmse_std']:<6.4f}"
              f"{(pl - v) / pl * 100:>+13.1f}%{(pr - v) / pr * 100:>+13.1f}%")

    stats = {}
    for k in ("prior_direct", "lowpass", "shuffle"):
        stats[k] = dict(
            vs_plain=wilcoxon_test([m["rmse"] for m in raw["plain_lstm"]],
                                   [m["rmse"] for m in raw[k]]),
            vs_prior=wilcoxon_test([m["rmse"] for m in raw["prior_direct"]],
                                   [m["rmse"] for m in raw[k]]),
        )
        print(f"Wilcoxon {k:<14} vs plain p={stats[k]['vs_plain']:.4f}  "
              f"vs prior p={stats[k]['vs_prior']:.4f}")

    tag = "quick" if args.quick else "full"
    out = C.RESULTS_DIR / f"exp10_table5_unified_{tag}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(results=results, wilcoxon=stats, n_runs=n_runs,
                       seed_schedule=f"C.SEED + {SEED_BASE} * r",
                       rows=[r[0] for r in ROWS]),
                  f, indent=2, ensure_ascii=False)
    with open(C.RESULTS_DIR / f"exp10_table5_unified_{tag}_raw.json", "w",
              encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
