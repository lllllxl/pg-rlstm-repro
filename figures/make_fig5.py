# -*- coding: utf-8 -*-
"""
Figure 5：鲁棒性分析 —— 物理先验在恶劣工况下价值最大（四面板）。

核心论断
--------
物理先验的边际收益随工况恶劣程度单调上升：弯曲速率越高、漂移越大、噪声越强，
PG-RLSTM 相对 LSTM 的优势越大。最极端情形（SNR 10.7 dB）下提升达 +36.8%，
且 PG-RLSTM 的绝对误差几乎不随噪声增长（4.17° → 4.04°），而 LSTM 劣化 38%。

面板角色（每个面板回答不同的问题）
----------------------------------
(a) 弯曲速率：迟滞回线越明显（频率越高），先验越有用？
(b) 漂移幅度：加性漂移下，先验是否提供抗漂移的结构约束？
(c) 噪声强度：先验是否提供对噪声的结构性鲁棒？（本图最强的证据）
(d) 训练数据比例：数据量减少时方法是否仍可用？（适用边界）

数据来源
--------
results/exp04_robustness_full.json（n=5 次独立重复，δ=0.05）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

# ── Nature 规范（必须在任何 savefig 之前）──────────────────────────────
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
plt.rcParams.update({
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

mpl.rcParams["axes.spines.right"] = False
mpl.rcParams["axes.spines.top"] = False
mpl.rcParams["legend.frameon"] = False
mpl.rcParams["font.size"] = 7.5
mpl.rcParams["axes.linewidth"] = 0.8
mpl.rcParams["xtick.major.width"] = 0.8
mpl.rcParams["ytick.major.width"] = 0.8
mpl.rcParams["xtick.major.size"] = 3
mpl.rcParams["ytick.major.size"] = 3

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

C_OURS = "#0F4D92"      # 本文方法
C_BASE = "#767676"      # LSTM 基线
C_ACCENT = "#B64342"    # 负增益 / 警戒
C_GOOD = "#8BCF8B"      # 正增益
C_TEXT = "#272727"
C_SUB = "#4D4D4D"

o = json.load(open(RES / "exp04_robustness_full.json", encoding="utf-8"))

# ── 画布：双栏宽 183 mm，2×2 ──────────────────────────────────────────
W_MM, H_MM = 183, 126
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
gs = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.935, bottom=0.185,
                      hspace=0.48, wspace=0.28)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])


def grouped_bars(ax, keys, labels, xlabel, title_hint, show_gain=True,
                 ylim=None, yticks=None):
    """LSTM vs PG-RLSTM 分组柱 + 增益标注。"""
    lstm = np.array([o[keys[0]][k]["lstm"]["rmse_mean"] for k in keys[1]])
    lstm_sd = np.array([o[keys[0]][k]["lstm"]["rmse_std"] for k in keys[1]])
    pg = np.array([o[keys[0]][k]["pg_rlstm"]["rmse_mean"] for k in keys[1]])
    pg_sd = np.array([o[keys[0]][k]["pg_rlstm"]["rmse_std"] for k in keys[1]])
    gain = np.array([o[keys[0]][k]["gain_pct"] for k in keys[1]])

    x = np.arange(len(keys[1]))
    w = 0.36
    ax.bar(x - w / 2, lstm, w, yerr=lstm_sd, capsize=2.5,
           color=C_BASE, alpha=0.55, edgecolor=C_TEXT, linewidth=0.7,
           error_kw=dict(elinewidth=0.8, capthick=0.8, ecolor=C_TEXT),
           label="LSTM", zorder=3)
    ax.bar(x + w / 2, pg, w, yerr=pg_sd, capsize=2.5,
           color=C_OURS, edgecolor=C_TEXT, linewidth=0.7,
           error_kw=dict(elinewidth=0.8, capthick=0.8, ecolor=C_TEXT),
           label="PG-RLSTM", zorder=3)

    # 增益标注：放在较高柱的上方，避开误差棒
    if show_gain:
        top = np.maximum(lstm + lstm_sd, pg + pg_sd)
        span = (ylim[1] - ylim[0]) if ylim else (top.max() - min(lstm.min(), pg.min()))
        for xi, g, t in zip(x, gain, top):
            col = C_TEXT if g > 0 else C_ACCENT
            ax.text(xi, t + 0.035 * span, f"{g:+.1f}%",
                    fontsize=6.5, ha="center", va="bottom",
                    color=col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel, fontsize=7.5, color=C_TEXT, labelpad=3)
    if ylim:
        ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.tick_params(labelsize=7, colors=C_TEXT)
    ax.set_ylabel("RMSE (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
    return gain


# ══ (a) 弯曲速率 ══════════════════════════════════════════════════════
g_a = grouped_bars(ax_a, ("rate", ["0.3", "0.6", "1.0"]), ["0.3", "0.6", "1.0"],
                   "Bending frequency (Hz)", None,
                   ylim=(0, 6.0), yticks=[0, 1, 2, 3, 4, 5])

# ══ (b) 漂移幅度 ══════════════════════════════════════════════════════
g_b = grouped_bars(ax_b, ("drift", ["0.5", "1.0", "2.0", "3.0"]),
                   ["0.5", "1.0", "2.0", "3.0"],
                   "Drift amplitude (°)", None,
                   ylim=(0, 6.0), yticks=[0, 1, 2, 3, 4, 5])

# ══ (c) 噪声强度 —— 折线更能体现"趋势" ════════════════════════════════
snr = [o["noise"][k]["snr_db"] for k in ["0.2", "0.5", "1.2", "1.8", "3.2"]]
snr = np.array(snr, dtype=float)
lstm_n = np.array([o["noise"][k]["lstm"]["rmse_mean"] for k in
                   ["0.2", "0.5", "1.2", "1.8", "3.2"]])
lstm_nsd = np.array([o["noise"][k]["lstm"]["rmse_std"] for k in
                     ["0.2", "0.5", "1.2", "1.8", "3.2"]])
pg_n = np.array([o["noise"][k]["pg_rlstm"]["rmse_mean"] for k in
                 ["0.2", "0.5", "1.2", "1.8", "3.2"]])
pg_nsd = np.array([o["noise"][k]["pg_rlstm"]["rmse_std"] for k in
                   ["0.2", "0.5", "1.2", "1.8", "3.2"]])

ax_c.errorbar(snr, lstm_n, yerr=lstm_nsd, fmt="o--", lw=1.2, ms=4.2,
              color=C_BASE, mfc=C_BASE, mec="white", mew=0.7,
              capsize=2.5, elinewidth=0.8, capthick=0.8, zorder=3)
ax_c.errorbar(snr, pg_n, yerr=pg_nsd, fmt="s-", lw=1.6, ms=4.4,
              color=C_OURS, mfc=C_OURS, mec="white", mew=0.7,
              capsize=2.5, elinewidth=0.8, capthick=0.8, zorder=4)

# 直接标注（不用图例）
ax_c.text(snr[-1] - 0.6, lstm_n[-1] + 0.16, "LSTM", fontsize=6.8,
          color=C_BASE, ha="right", va="bottom")
ax_c.text(snr[-1] - 0.6, pg_n[-1] - 0.22, "PG-RLSTM", fontsize=6.8,
          color=C_OURS, ha="right", va="top", fontweight="bold")

# 标注两个端点增益（放在数据点之间的空白处，避开 y 轴与曲线）
g_lo = o["noise"]["0.2"]["gain_pct"]
g_hi = o["noise"]["3.2"]["gain_pct"]
ax_c.text(snr[0] + 1.4, (lstm_n[0] + pg_n[0]) / 2, f"{g_lo:+.1f}%",
          fontsize=6.5, color=C_ACCENT, ha="left", va="center",
          fontweight="bold")
ax_c.text(snr[-1] - 1.2, pg_n[-1] + 0.30, f"{g_hi:+.1f}%",
          fontsize=6.5, color=C_TEXT, ha="right", va="bottom",
          fontweight="bold")

ax_c.set_xlim(snr.min() - 2.2, snr.max() + 2.2)
ax_c.set_ylim(3.4, 7.0)
ax_c.set_xticks([11, 15, 19, 25, 30])
ax_c.set_yticks([4, 5, 6, 7])
ax_c.set_xlabel("Realized SNR (dB)", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_c.set_ylabel("RMSE (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_c.tick_params(labelsize=7, colors=C_TEXT)

# ══ (d) 训练数据比例 —— 单曲线 + 主表参考线 ═══════════════════════════
ratios = np.array([0.1, 0.3, 0.5, 0.7])
dr = np.array([o["data_ratio"][f"{r:.1f}"]["rmse_mean"] for r in ratios])
dr_sd = np.array([o["data_ratio"][f"{r:.1f}"]["rmse_std"] for r in ratios])

ax_d.errorbar(ratios * 100, dr, yerr=dr_sd, fmt="o-", lw=1.6, ms=4.6,
              color=C_OURS, mfc=C_OURS, mec="white", mew=0.8,
              capsize=2.5, elinewidth=0.8, capthick=0.8, zorder=4)
ax_d.fill_between(ratios * 100, dr - dr_sd, dr + dr_sd,
                  color=C_OURS, alpha=0.14, lw=0, zorder=3)

# 端点数值
for i in (0, len(ratios) - 1):
    ax_d.text(ratios[i] * 100 + (2.5 if i == 0 else -2.5),
              dr[i] + (0.12 if i == 0 else 0.14),
              f"{dr[i]:.2f}°", fontsize=6.5, color=C_OURS,
              ha="left" if i == 0 else "right", va="bottom",
              fontweight="bold")

ax_d.set_xlim(4, 78)
ax_d.set_ylim(3.9, 5.75)
ax_d.set_xticks([10, 30, 50, 70])
ax_d.set_yticks([4.0, 4.5, 5.0, 5.5])
ax_d.set_xlabel("Training data (% of parameter groups)", fontsize=7.5,
                color=C_TEXT, labelpad=3)
ax_d.set_ylabel("RMSE (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_d.tick_params(labelsize=7, colors=C_TEXT)

# ── 面板标签 ───────────────────────────────────────────────────────────
for ax, lab in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")):
    ax.annotate(lab, xy=(0, 1), xycoords="axes fraction",
                xytext=(-32, 8), textcoords="offset points",
                fontsize=9, fontweight="bold", color=C_TEXT,
                ha="left", va="bottom")

# ── 共享图例（放在底部脚注上方，避免压住面板标签）─────────────────────
h, l = ax_a.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.53, 0.068),
           ncol=2, fontsize=7.5, frameon=False, handlelength=1.5,
           columnspacing=1.8, handletextpad=0.6)

# ── 统计脚注 ───────────────────────────────────────────────────────────
fig.text(0.085, 0.014,
         "Mean ± 1 SD over n = 5 independent runs (distinct random seeds), "
         "δ = 0.05 for all panels. (a,b) grouped bars; "
         "(c) horizontal axis is the realized SNR measured on the test split, "
         "not the nominal noise level;\n"
         "(d) PG-RLSTM only — the LSTM baseline was not re-trained per ratio. "
         "Improvement in (a,b) is relative to the LSTM bar in the same condition.",
         fontsize=6, color=C_SUB, ha="left", va="bottom", linespacing=1.35)

# ── 多面板对齐门禁 ─────────────────────────────────────────────────────
import sys
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(FIG / "fig5_robustness.alignment.json"),
        overlay_svg=str(FIG / "fig5_robustness.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
except ImportError:
    print("[WARN] 未找到 audit_panel_alignment.py，跳过对齐门禁")

# ── 导出 ───────────────────────────────────────────────────────────────
base = FIG / "fig5_robustness"
fig.savefig(f"{base}.svg", bbox_inches="tight")
fig.savefig(f"{base}.pdf", bbox_inches="tight")
fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
plt.close(fig)

print("已导出: fig5_robustness.svg / .pdf / .png / .tiff")
print("rate 增益:", [f"{g:+.1f}%" for g in g_a])
print("drift 增益:", [f"{g:+.1f}%" for g in g_b])
