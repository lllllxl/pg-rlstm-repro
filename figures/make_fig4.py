# -*- coding: utf-8 -*-
"""
Figure 4：先验失配 δ 的代价 —— 论文的核心贡献图（三面板）。

核心论断
--------
物理先验的收益随标定误差单调衰减，在 δ ≈ 0.143 处穿过 LSTM 基线；
超过该阈值，嵌入物理先验反而成为负资产。
机制是：先验自身的误差随 δ 线性增长，在 δ ≈ 0.089 处超过测量噪声，
此后先验提供的信息不再优于原始传感器读数。

面板角色（每个面板回答不同的问题，不可互相替代）
------------------------------------------------
(a) 现象：δ 增大时 PG-RLSTM 的 RMSE 如何变化？在哪里穿过基线？
(b) 量化：每一档的相对增益是多少？哪一档转负？
(c) 机制：为什么衰减？先验误差 vs 测量噪声的交叉点在哪里？

数据来源
--------
(a)(b) results/exp02_mismatch_full.json（n=10 次独立重复）
(c) data_sim 在测试集参数组上直接计算（无训练，确定性）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ── Nature 规范三行（必须在任何 savefig 之前）──────────────────────────
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
# 可编辑文本：SVG 保留 <text> 节点，PDF 嵌入 TrueType（42）而非转曲线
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
C_BASE = "#767676"      # 基线中性灰
C_ACCENT = "#B64342"    # 强调 / 负增益
C_GOOD = "#8BCF8B"      # 正增益
C_TEXT = "#272727"
C_SUB = "#4D4D4D"

# ── 数据 (a)(b) ────────────────────────────────────────────────────────
d = json.load(open(RES / "exp02_mismatch_full.json", encoding="utf-8"))
delta = np.array(sorted(d, key=float), dtype=float)
rmse = np.array([d[f"{x:.2f}"]["pg_rlstm"]["rmse_mean"] for x in delta])
sd = np.array([d[f"{x:.2f}"]["pg_rlstm"]["rmse_std"] for x in delta])
lstm_mean = d["0.00"]["lstm"]["rmse_mean"]
lstm_sd = d["0.00"]["lstm"]["rmse_std"]
gain = (lstm_mean - rmse) / lstm_mean * 100

# break-even：δ 在 [0.10, 0.15] 之间线性插值求交点
i = int(np.argmin(np.abs(delta - 0.10)))
j = i + 1
y0, y1 = rmse[i] - lstm_mean, rmse[j] - lstm_mean
be = delta[i] + (delta[j] - delta[i]) * (0 - y0) / (y1 - y0)

dense = np.linspace(delta.min(), delta.max(), 300)
rmse_dense = np.interp(dense, delta, rmse)
assert np.all(np.diff(delta) > 0), "δ 必须严格递增才能插值"

# ── 数据 (c)：先验误差 vs 测量噪声 ─────────────────────────────────────
import config as C
from src.data_sim import generate_dataset
from src.dataset import split_groups

_, te = split_groups(C.SIM["num_groups"], C.SPLIT["train_ratio"], seed=C.SEED)
prior_err = []
for x in delta:
    ds = generate_dataset(C.SIM, mismatch=float(x), seed=C.SEED)
    prior_err.append(float(np.sqrt(np.mean(
        (ds["y_prior"][te] - ds["y_true"][te]) ** 2))))
prior_err = np.array(prior_err)

ds0 = generate_dataset(C.SIM, mismatch=0.0, seed=C.SEED)
meas_noise = float(np.sqrt(np.mean((ds0["z"][te] - ds0["y_true"][te]) ** 2)))

# 先验误差超过测量噪声的交叉点
k = int(np.argmax(prior_err > meas_noise))
x0, x1 = delta[k - 1], delta[k]
p0, p1 = prior_err[k - 1], prior_err[k]
cross = x0 + (x1 - x0) * (meas_noise - p0) / (p1 - p0)

# ── 画布：双栏宽 183 mm ────────────────────────────────────────────────
W_MM, H_MM = 183, 126
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0],
                      left=0.075, right=0.925, top=0.915, bottom=0.165,
                      hspace=0.52, wspace=0.30)
ax_a = fig.add_subplot(gs[0, :])      # 顶部通栏 hero
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

# ══ (a) δ-RMSE 主曲线 ═════════════════════════════════════════════════
ax_a.axhspan(lstm_mean - lstm_sd, lstm_mean + lstm_sd,
             color=C_BASE, alpha=0.13, lw=0, zorder=1)
ax_a.axhline(lstm_mean, ls=(0, (5, 3)), lw=1.1, color=C_BASE, zorder=2)
ax_a.axvspan(be, delta.max() * 1.02, color=C_ACCENT, alpha=0.055, lw=0, zorder=0)

ax_a.fill_between(dense, np.interp(dense, delta, rmse - sd),
                  np.interp(dense, delta, rmse + sd),
                  color=C_OURS, alpha=0.16, lw=0, zorder=3)
ax_a.plot(dense, rmse_dense, lw=1.6, color=C_OURS, zorder=4)
ax_a.plot(delta, rmse, "o", ms=5.0, mfc=C_OURS, mec="white", mew=0.9, zorder=5)
ax_a.axvline(be, ls=(0, (2, 2)), lw=0.9, color=C_ACCENT, zorder=3)

ax_a.annotate("LSTM baseline", xy=(0.004, lstm_mean),
              xytext=(0.004, lstm_mean - 0.17),
              fontsize=7, color=C_BASE, ha="left", va="top")
ax_a.text(0.004, lstm_mean - 0.30, f"{lstm_mean:.2f}° ± {lstm_sd:.2f}°",
          fontsize=6.5, color=C_BASE, ha="left", va="top")
ax_a.annotate("PG-RLSTM", xy=(0.00, rmse[0]),
              xytext=(0.004, rmse[0] - 0.15),
              fontsize=7, color=C_OURS, ha="left", va="top", fontweight="bold")
ax_a.annotate(f"break-even  δ ≈ {be:.3f}",
              xy=(be, lstm_mean), xytext=(be + 0.016, lstm_mean + 0.50),
              fontsize=7, color=C_ACCENT, ha="left", va="bottom",
              arrowprops=dict(arrowstyle="-", lw=0.7, color=C_ACCENT,
                              shrinkA=1, shrinkB=2))
ax_a.text(0.243, 5.33, "prior becomes a liability",
          fontsize=6.5, color=C_ACCENT, ha="center", va="center", alpha=0.9)

ax_a.set_xlim(-0.012, delta.max() * 1.02)
ax_a.set_ylim(3.45, 5.62)
ax_a.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
ax_a.set_yticks([3.5, 4.0, 4.5, 5.0, 5.5])
ax_a.set_xlabel("Prior calibration error, δ (relative parameter mismatch)",
                fontsize=7.5, color=C_TEXT, labelpad=3)
ax_a.set_ylabel("RMSE (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_a.tick_params(labelsize=7, colors=C_TEXT)

# 右轴：相对提升（刻度由 RMSE 线性换算，保证两侧读数自洽）
ax_a2 = ax_a.twinx()
ax_a2.spines["top"].set_visible(False)
ax_a2.spines["right"].set_visible(True)
ax_a2.spines["right"].set_color(C_TEXT)
ax_a2.spines["right"].set_linewidth(0.8)
ax_a2.set_ylim((lstm_mean - 3.45) / lstm_mean * 100,
               (lstm_mean - 5.62) / lstm_mean * 100)
ax_a2.set_yticks([20, 10, 0, -10])
ax_a2.set_yticklabels(["+20", "+10", "0", "−10"])
ax_a2.set_ylabel("Improvement over LSTM (%)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_a2.tick_params(labelsize=7, colors=C_TEXT)

# ══ (b) 各档增益柱状图 ════════════════════════════════════════════════
cols = [C_GOOD if g > 0 else C_ACCENT for g in gain]
bars = ax_b.bar(delta, gain, width=0.036, color=cols,
                edgecolor=C_TEXT, linewidth=0.7, zorder=3)
ax_b.axhline(0, lw=0.9, color=C_TEXT, zorder=4)
ax_b.axvline(be, ls=(0, (2, 2)), lw=0.9, color=C_ACCENT, zorder=2, alpha=0.8)

# 只标论文引用的两个端点（不在每根柱上印数）
# 左端标在柱顶上方；右端标在柱内，避免与 break-even 竖线冲突
ax_b.text(delta[0], gain[0] + 1.4, f"{gain[0]:+.1f}%",
          fontsize=6.8, ha="center", va="bottom",
          color=C_TEXT, fontweight="bold")
ax_b.text(delta[-1], gain[-1] / 2, f"{gain[-1]:+.1f}%",
          fontsize=6.8, ha="center", va="center",
          color="white", fontweight="bold")

ax_b.set_xlim(-0.025, 0.325)
ax_b.set_ylim(-17, 26)
ax_b.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.30])
ax_b.set_yticks([-10, 0, 10, 20])
ax_b.set_xlabel("δ", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_b.set_ylabel("Improvement over\nLSTM (%)", fontsize=7.5, color=C_TEXT,
                labelpad=4, linespacing=1.25)
ax_b.tick_params(labelsize=7, colors=C_TEXT)

# ══ (c) 机制：先验误差 vs 测量噪声 ════════════════════════════════════
ax_c.axhline(meas_noise, ls=(0, (5, 3)), lw=1.1, color=C_BASE, zorder=2)
ax_c.plot(delta, prior_err, "s-", lw=1.5, ms=4.6, color=C_OURS,
          mfc=C_OURS, mec="white", mew=0.8, zorder=4)
ax_c.axvline(cross, ls=(0, (2, 2)), lw=0.9, color=C_ACCENT, zorder=3)

ax_c.text(0.004, meas_noise + 0.09, f"measurement noise  {meas_noise:.2f}°",
          fontsize=6.8, color=C_BASE, ha="left", va="bottom")
ax_c.text(0.004, 2.16, "prior error", fontsize=6.8, color=C_OURS,
          ha="left", va="top", fontweight="bold")
# 标注放在曲线左上方空白处，避开数据线
ax_c.annotate(f"δ ≈ {cross:.3f}", xy=(cross, meas_noise),
              xytext=(0.012, 1.55),
              fontsize=6.8, color=C_ACCENT, ha="left", va="bottom",
              arrowprops=dict(arrowstyle="-", lw=0.7, color=C_ACCENT,
                              shrinkA=1, shrinkB=2))

ax_c.set_xlim(-0.012, 0.325)
ax_c.set_ylim(-0.10, 2.55)
ax_c.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.30])
ax_c.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
ax_c.set_xlabel("δ", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_c.set_ylabel("Error on test groups (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_c.tick_params(labelsize=7, colors=C_TEXT)

# ── 面板标签：小写粗体，左上角固定点偏移 ──────────────────────────────
for ax, lab in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
    ax.annotate(lab, xy=(0, 1), xycoords="axes fraction",
                xytext=(-34, 8), textcoords="offset points",
                fontsize=9, fontweight="bold", color=C_TEXT,
                ha="left", va="bottom")

# ── 统计脚注 ───────────────────────────────────────────────────────────
fig.text(0.075, 0.022,
         "(a,b) Mean ± 1 SD over n = 10 independent runs (distinct random seeds); "
         "same data split and training budget for all points.\n"
         "(c) RMSE of the Bouc-Wen prior against ground truth on the 90 held-out "
         "parameter groups; measurement noise is independent of δ.",
         fontsize=6, color=C_SUB, ha="left", va="bottom", linespacing=1.45)

# ── 多面板对齐门禁（Nature 技能强制）──────────────────────────────────
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(FIG / "fig4_mismatch.alignment.json"),
        overlay_svg=str(FIG / "fig4_mismatch.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
except ImportError:
    print("[WARN] 未找到 audit_panel_alignment.py，跳过对齐门禁")

# ── 导出 ───────────────────────────────────────────────────────────────
base = FIG / "fig4_mismatch"
fig.savefig(f"{base}.svg", bbox_inches="tight")
fig.savefig(f"{base}.pdf", bbox_inches="tight")
fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"break-even δ = {be:.4f}")
print(f"prior error 超过测量噪声的交叉点 δ = {cross:.4f}")
print(f"已导出: {base}.svg / .pdf / .png")
