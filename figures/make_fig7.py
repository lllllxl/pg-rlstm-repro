# -*- coding: utf-8 -*-
"""生成大修新增的 Figure 7：结构失配与阈值敏感性。

读取 results/rev/*.json 与 results/revision_statistics.json。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
REV = R / "rev"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "figure.dpi": 300,
})

C_BLUE = "#2E6E9E"
C_ORANGE = "#D9822B"
C_GREEN = "#3F8F6B"
C_PURPLE = "#7A5EA8"
C_GREY = "#666666"


def rev(name):
    p = REV / f"{name}.json"
    if not p.exists():
        return []
    d = json.load(open(p, encoding="utf-8"))
    return [x["rmse"] for x in d.get("runs", [])]


def mean_sd(x):
    x = np.asarray(x, float)
    if x.size == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else 0.0


def panel_structural(ax):
    base = rev("struct_lstm")
    bm, bs = mean_sd(base)
    levels = [0.00, 0.10, 0.20, 0.30]
    gains, errs, xs = [], [], []
    for d in levels:
        runs = rev(f"struct_pg_{int(round(d * 100)):03d}")
        if not runs or not base:
            continue
        m, s = mean_sd(runs)
        g = (bm - m) / bm * 100
        # 误差棒用两组的合并标准差近似
        e = np.sqrt(bs ** 2 + s ** 2) / bm * 100 if bs == bs else 0.0
        xs.append(d)
        gains.append(g)
        errs.append(e)
    ax.axhline(0, color=C_GREY, lw=0.8, ls="--")
    ax.errorbar(xs, gains, yerr=errs, marker="o", ms=4, capsize=3,
                color=C_BLUE, label="PG-RLSTM vs LSTM\n(Preisach truth)")
    ax.set_xlabel("Additional parameter perturbation δ")
    ax.set_ylabel("RMSE gain over LSTM (%)")
    ax.set_title("(a) Structural mismatch", loc="left")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.25, lw=0.5)


def panel_sensitivity(ax):
    colors = {"ref": C_BLUE, "wide": C_ORANGE, "tri": C_GREEN}
    labels = {"ref": "Reference setting",
              "wide": "Widened parameter ranges",
              "tri": "Triangular excitation"}
    levels = [0.05, 0.15, 0.30]
    for tag in ("ref", "wide", "tri"):
        base = rev(f"{tag}_lstm")
        if not base:
            continue
        bm, _ = mean_sd(base)
        xs, gains = [], []
        for d in levels:
            runs = rev(f"{tag}_pg_{int(round(d * 100)):03d}")
            if not runs:
                continue
            m, _ = mean_sd(runs)
            xs.append(d)
            gains.append((bm - m) / bm * 100)
        if xs:
            ax.plot(xs, gains, marker="s", ms=3.5, color=colors[tag], label=labels[tag])
    ax.axhline(0, color=C_GREY, lw=0.8, ls="--")
    ax.set_xlabel("Prior calibration error δ")
    ax.set_ylabel("RMSE gain over LSTM (%)")
    ax.set_title("(b) Threshold sensitivity (40-epoch budget)", loc="left")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.25, lw=0.5)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    panel_structural(axes[0])
    panel_sensitivity(axes[1])
    fig.tight_layout()
    out = FIG / "fig7_structural_sensitivity.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig7_structural_sensitivity.pdf", bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
