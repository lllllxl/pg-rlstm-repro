# -*- coding: utf-8 -*-
"""
图表绘制：从 results/*.json 生成论文用图。

用法
----
    python make_figures.py                 # 全部
    python make_figures.py --only mismatch # 只画失配曲线
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C

# 统一字体与样式（投稿级）
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# 色盲友好配色
COLORS = {
    # Okabe-Ito 色盲友好色板（红绿色盲可分辨）
    "lstm": "#0072B2",              # 蓝
    "pg_rlstm": "#D55E00",          # 朱红
    "tcn": "#009E73",               # 蓝绿
    "pa_lstm": "#CC79A7",           # 紫红
    "kalman": "#E69F00",            # 橙
    "dim_matched_lstm": "#56B4E9",  # 天蓝
    "mean_predict": "#8C8C8C",      # 灰
}
LABELS = {
    "lstm": "LSTM",
    "pg_rlstm": "PG-RLSTM (ours)",
    "tcn": "TCN",
    "pa_lstm": "PA-LSTM",
    "kalman": "Kalman filter",
    "dim_matched_lstm": "LSTM (dim-matched)",
    "mean_predict": "Mean predictor",
}


def load(name):
    p = C.RESULTS_DIR / name
    if not p.exists():
        print(f"  [跳过] 缺少 {name}")
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 图 1
def fig_main(tag="full"):
    """主表对比柱状图（论文 Table 1 对应图）。"""
    d = load(f"exp01_main_{tag}.json")
    if d is None:
        return
    names = [k for k in d if not k.startswith("_")]
    names = sorted(names, key=lambda k: d[k]["rmse_mean"])
    rmse = [d[k]["rmse_mean"] for k in names]
    std = [d[k]["rmse_std"] for k in names]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bars = ax.bar(range(len(names)), rmse, yerr=std, capsize=4,
                  color=[COLORS.get(n, "#888888") for n in names],
                  edgecolor="black", linewidth=0.6, error_kw=dict(lw=1))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LABELS.get(n, n) for n in names], rotation=20, ha="right")
    ax.set_ylabel("RMSE (°)")
    ax.set_title("Angle estimation error on unseen parameter groups")

    for b, v, s in zip(bars, rmse, std):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.05,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    p = d.get("_wilcoxon_pg_vs_lstm")
    if p is not None and np.isfinite(p):
        ax.text(0.98, 0.96, f"Wilcoxon (ours vs LSTM): p = {p:.2e}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9))

    out = C.FIGURES_DIR / "fig_main_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------- 图 2
def fig_mismatch(tag="full"):
    """先验失配扫描曲线 —— 论文的核心新贡献图。"""
    d = load(f"exp02_mismatch_{tag}.json")
    if d is None:
        return
    keys = sorted(d.keys(), key=float)
    delta = [float(k) for k in keys]
    pg = [d[k]["pg_rlstm"]["rmse_mean"] for k in keys]
    pg_std = [d[k]["pg_rlstm"]["rmse_std"] for k in keys]
    lstm = d[keys[0]]["lstm"]["rmse_mean"]
    lstm_std = d[keys[0]]["lstm"]["rmse_std"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    # 左：RMSE vs 失配度
    ax = axes[0]
    ax.errorbar(delta, pg, yerr=pg_std, marker="o", lw=1.8, capsize=4,
                color=COLORS["pg_rlstm"], label=LABELS["pg_rlstm"])
    ax.axhline(lstm, ls="--", lw=1.6, color=COLORS["lstm"],
               label=f"{LABELS['lstm']} (no prior)")
    ax.fill_between(delta, lstm - lstm_std, lstm + lstm_std,
                    color=COLORS["lstm"], alpha=0.15)
    ax.set_xlabel("Prior parameter mismatch δ")
    ax.set_ylabel("RMSE (°)")
    ax.set_title("(a) Error vs prior mismatch")
    ax.legend(loc="best")

    # 右：相对提升
    ax = axes[1]
    gain = [d[k]["gain_pct"] for k in keys]
    ax.plot(delta, gain, marker="s", lw=1.8, color="#0072B2")
    ax.axhline(0, ls="-", lw=1.2, color="black")
    ax.fill_between(delta, gain, 0, where=[g >= 0 for g in gain],
                    color="#0072B2", alpha=0.18, interpolate=True)
    ax.fill_between(delta, gain, 0, where=[g < 0 for g in gain],
                    color="#D55E00", alpha=0.18, interpolate=True)
    ax.set_xlabel("Prior parameter mismatch δ")
    ax.set_ylabel("Relative improvement over LSTM (%)")
    ax.set_title("(b) Benefit of physics guidance")

    # 标出增益归零的临界点
    for i in range(len(delta) - 1):
        if gain[i] >= 0 > gain[i + 1]:
            x0 = delta[i] + (0 - gain[i]) * (delta[i + 1] - delta[i]) / (gain[i + 1] - gain[i])
            ax.axvline(x0, ls=":", lw=1.2, color="gray")
            ax.annotate(f"break-even\nδ ≈ {x0:.3f}", xy=(x0, 0),
                        xytext=(x0, max(gain) * 0.55), fontsize=8, ha="center",
                        arrowprops=dict(arrowstyle="->", lw=0.8, color="gray"))
            break

    out = C.FIGURES_DIR / "fig_mismatch_sweep.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------- 图 3
def fig_ablation(tag="full"):
    """消融实验（论文 Table 2 对应图）。"""
    d = load(f"exp03_ablation_{tag}.json")
    if d is None:
        return
    base = d["full"]["rmse_mean"]
    names = [k for k in d]
    vals = [d[k]["rmse_mean"] for k in names]
    stds = [d[k]["rmse_std"] for k in names]
    rel = [(v - base) / base * 100 for v in vals]

    order = sorted(range(len(names)), key=lambda i: vals[i])
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    stds = [stds[i] for i in order]
    rel = [rel[i] for i in order]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = ["#D55E00" if r <= 0.01 else "#0072B2" for r in rel]
    bars = ax.barh(range(len(names)), vals, xerr=stds, capsize=4,
                   color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("RMSE (°)")
    ax.set_title("Ablation study")
    ax.invert_yaxis()
    for b, v, r in zip(bars, vals, rel):
        ax.text(v + 0.08, b.get_y() + b.get_height() / 2,
                f"{v:.3f}  ({r:+.1f}%)", va="center", fontsize=8)

    out = C.FIGURES_DIR / "fig_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


# ---------------------------------------------------------------- 图 4
def fig_robustness(tag="full"):
    """鲁棒性四联图（论文 Table 3、4 对应图）。"""
    d = load(f"exp04_robustness_{tag}.json")
    if d is None:
        return

    panels = []
    if "rate" in d:
        panels.append(("rate", "(a) Bending rate", "Frequency (Hz)"))
    if "drift" in d:
        panels.append(("drift", "(b) Drift amplitude", "Drift amplitude (°)"))
    if "noise" in d:
        panels.append(("noise", "(c) Noise level", "Noise base σ"))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels) + (1 if "data_ratio" in d else 0),
                             figsize=(4 * (len(panels) + (1 if "data_ratio" in d else 0)), 3.5))
    axes = np.atleast_1d(axes)

    for ax, (key, title, xlabel) in zip(axes, panels):
        sub = d[key]
        xs = sorted(sub.keys(), key=float)
        pg = [sub[x]["pg_rlstm"]["rmse_mean"] for x in xs]
        pg_e = [sub[x]["pg_rlstm"]["rmse_std"] for x in xs]
        lstm = [sub[x]["lstm"]["rmse_mean"] for x in xs]
        lstm_e = [sub[x]["lstm"]["rmse_std"] for x in xs]
        xi = np.arange(len(xs))
        w = 0.36
        ax.bar(xi - w / 2, lstm, w, yerr=lstm_e, capsize=3,
               color=COLORS["lstm"], label=LABELS["lstm"], edgecolor="black", lw=0.5)
        ax.bar(xi + w / 2, pg, w, yerr=pg_e, capsize=3,
               color=COLORS["pg_rlstm"], label=LABELS["pg_rlstm"], edgecolor="black", lw=0.5)
        ax.set_xticks(xi)
        ax.set_xticklabels(xs)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("RMSE (°)")
        ax.set_title(title)
        ax.legend(fontsize=8)

    if "data_ratio" in d:
        ax = axes[-1]
        sub = d["data_ratio"]
        xs = sorted(sub.keys(), key=float)
        vals = [sub[x]["rmse_mean"] for x in xs]
        errs = [sub[x]["rmse_std"] for x in xs]
        ax.errorbar([float(x) * 100 for x in xs], vals, yerr=errs,
                    marker="o", lw=1.8, capsize=4, color=COLORS["pg_rlstm"])
        ax.set_xlabel("Training data fraction (%)")
        ax.set_ylabel("RMSE (°)")
        ax.set_title("(d) Data efficiency")

    out = C.FIGURES_DIR / "fig_robustness.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  [OK] {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    choices=["main", "mismatch", "ablation", "robustness"])
    ap.add_argument("--tag", type=str, default="full", choices=["full", "quick"])
    args = ap.parse_args()

    print("=" * 60)
    print(f"绘制图表 | tag={args.tag} | 输出目录 {C.FIGURES_DIR}")
    print("=" * 60)

    jobs = {"main": fig_main, "mismatch": fig_mismatch,
            "ablation": fig_ablation, "robustness": fig_robustness}
    for name, fn in jobs.items():
        if args.only and name != args.only:
            continue
        print(f"\n[{name}]")
        try:
            fn(args.tag)
        except Exception as exc:
            print(f"  [错误] {type(exc).__name__}: {exc}")

    print("\n完成。")


if __name__ == "__main__":
    main()
