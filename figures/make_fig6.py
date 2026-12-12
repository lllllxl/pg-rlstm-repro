# -*- coding: utf-8 -*-
"""
Figure 6：独立消融 —— 增益来自物理先验，残差形式无可测量贡献（三面板）。

核心论断
--------
去掉物理先验，误差上升 13.7%；去掉残差形式，误差变化 −0.3%（远小于标准差，
统计上不可区分）。因此方法的贡献来自物理先验的语义，而非残差形式，
也非"多一个输入通道"（维度对等对照只比纯 LSTM 好 0.8%）。

面板角色
--------
(a) 五个配置的 RMSE 对比 + 个体数据点（n=10），直接显示分布与可区分性
(b) 相对完整模型的误差变化（%），正负一目了然
(c) 残差形式贡献的统计检验：full vs no_residual 逐次配对差值，
    显示差值分布与零线的关系 —— 这是判断"是否显著"的关键面板

数据来源
--------
results/exp03_ablation_full.json（汇总）
results/exp03_ablation_full_raw.json（逐次重复原始值）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ── Nature 规范 ────────────────────────────────────────────────────────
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

C_OURS = "#0F4D92"
C_BASE = "#767676"
C_ACCENT = "#B64342"
C_GOOD = "#8BCF8B"
C_TEXT = "#272727"
C_SUB = "#4D4D4D"

summ = json.load(open(RES / "exp03_ablation_full.json", encoding="utf-8"))
raw = json.load(open(RES / "exp03_ablation_full_raw.json", encoding="utf-8"))

ORDER = ["full", "no_residual", "no_prior", "dim_matched", "prior_bad"]
LABEL = ["Full\nPG-RLSTM", "− residual\nform", "− physical\nprior",
         "dimension-\nmatched", "mismatched\nprior (δ=0.30)"]
means = np.array([summ[k]["rmse_mean"] for k in ORDER])
sds = np.array([summ[k]["rmse_std"] for k in ORDER])
runs = [np.array([x["rmse"] for x in raw[k]]) for k in ORDER]

# 消融用同一色相不同 alpha（design-theory.md 的 ablation alpha encoding）
base_rgb = (0.0588, 0.3020, 0.5725)          # C_OURS 的 RGB
ALPHA = {"full": 1.0, "no_residual": 0.72, "no_prior": 0.46,
         "dim_matched": 0.46, "prior_bad": 0.24}
COLORS = [(base_rgb[0], base_rgb[1], base_rgb[2], ALPHA[k]) for k in ORDER]

# ── 统计检验：full vs 各配置（配对，因为同一次重复共享种子）────────────
def paired_test(a, b):
    """配对 Wilcoxon 符号秩检验。"""
    try:
        return stats.wilcoxon(a, b).pvalue
    except Exception:
        return float("nan")

p_res = paired_test(runs[0], runs[1])
p_prior = paired_test(runs[0], runs[2])
p_dim = paired_test(runs[0], runs[3])

# ── 画布 ───────────────────────────────────────────────────────────────
W_MM, H_MM = 183, 124
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0],
                      left=0.075, right=0.975, top=0.905, bottom=0.155,
                      hspace=0.56, wspace=0.28)
ax_a = fig.add_subplot(gs[0, :])      # 顶部通栏 hero
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

# ══ (a) 五配置 RMSE + 个体数据点 ═══════════════════════════════════════
x = np.arange(len(ORDER))
bars = ax_a.bar(x, means, 0.56, yerr=sds, capsize=3,
                color=COLORS, edgecolor=C_TEXT, linewidth=0.8,
                error_kw=dict(elinewidth=0.9, capthick=0.9, ecolor=C_TEXT),
                zorder=3)

# 个体数据点（n=10），半透明叠加，显示分布而非只给均值
rng = np.random.default_rng(20261205)
for xi, r in zip(x, runs):
    jit = rng.uniform(-0.13, 0.13, size=len(r))
    ax_a.plot(xi + jit, r, "o", ms=2.6, mfc=C_TEXT, mec="none",
              alpha=0.42, zorder=4)

# 数值标注（只标均值，五根柱都标，因为这是论文表格的核心数字）
for xi, m, s in zip(x, means, sds):
    ax_a.text(xi, m + s + 0.13, f"{m:.2f}", fontsize=6.8,
              ha="center", va="bottom", color=C_TEXT, fontweight="bold")

ax_a.set_xticks(x)
ax_a.set_xticklabels(LABEL, fontsize=7, linespacing=1.25)
ax_a.set_ylim(0, 6.1)
ax_a.set_yticks([0, 1, 2, 3, 4, 5, 6])
ax_a.set_ylabel("RMSE (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_a.tick_params(labelsize=7, colors=C_TEXT, axis="y")

# ══ (b) 相对完整模型的误差变化 ════════════════════════════════════════
rel = (means - means[0]) / means[0] * 100
cols = [C_GOOD if v <= 0 else C_ACCENT for v in rel]
ax_b.bar(x, rel, 0.58, color=cols, edgecolor=C_TEXT, linewidth=0.8, zorder=3)
ax_b.axhline(0, lw=0.9, color=C_TEXT, zorder=4)

for xi, v in zip(x, rel):
    if abs(v) < 0.01:
        continue
    ax_b.text(xi, v + (1.2 if v > 0 else -1.2), f"{v:+.1f}%",
              fontsize=6.8, ha="center",
              va="bottom" if v > 0 else "top",
              color=C_TEXT, fontweight="bold")

# 标注"不可区分"的那一根：放在负值区空白处，避开其他百分比标注
# 起点下移，避免与 -0.3% 数值标签重叠
ax_b.annotate("not distinguishable\nfrom Full (p = 0.16)",
              xy=(1, rel[1]), xytext=(1.55, -6.2),
              fontsize=6.5, color=C_SUB, ha="left", va="center",
              linespacing=1.3,
              arrowprops=dict(arrowstyle="-", lw=0.7, color=C_SUB,
                              shrinkA=1, shrinkB=3))

ax_b.set_xticks(x)
ax_b.set_xticklabels(["Full", "−resid", "−prior", "dim-match", "δ=0.30"],
                     fontsize=7)
ax_b.set_ylim(-11, 34)
ax_b.set_yticks([0, 10, 20, 30])
ax_b.set_ylabel("RMSE change vs Full (%)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_b.set_xlabel("Ablated configuration", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_b.tick_params(labelsize=7, colors=C_TEXT)

# ══ (c) 残差形式贡献的配对检验 ════════════════════════════════════════
diff = runs[1] - runs[0]                      # no_residual − full
ax_c.axhline(0, lw=1.0, color=C_TEXT, zorder=2)
ax_c.axhspan(-sds[0], sds[0], color=C_BASE, alpha=0.13, lw=0, zorder=1)

jit = rng.uniform(-0.10, 0.10, size=len(diff))
ax_c.plot(np.zeros(len(diff)) + jit, diff, "o", ms=4.0,
          mfc=C_OURS, mec="white", mew=0.7, alpha=0.85, zorder=4)
# 均值 + 95% CI
m_d = diff.mean()
se_d = diff.std(ddof=1) / np.sqrt(len(diff))
ci = stats.t.ppf(0.975, len(diff) - 1) * se_d
ax_c.errorbar([0.42], [m_d], yerr=[ci], fmt="D", ms=4.6,
              color=C_ACCENT, mfc=C_ACCENT, mec="white", mew=0.8,
              capsize=4, elinewidth=1.0, capthick=1.0, zorder=5)

ax_c.text(0.42, m_d - 0.062, f"mean {m_d:+.3f}°\n95% CI ±{ci:.3f}",
          fontsize=6.5, color=C_ACCENT, ha="center", va="top",
          linespacing=1.3)
ax_c.text(-0.50, sds[0] + 0.016, f"±1 SD of Full ({sds[0]:.3f}°)",
          fontsize=6.3, color=C_BASE, ha="left", va="bottom")

ax_c.set_xlim(-0.58, 0.78)
ax_c.set_ylim(-0.36, 0.50)
ax_c.set_xticks([0, 0.42])
ax_c.set_xticklabels(["per-run\ndifference", "mean ± 95% CI"], fontsize=7,
                     linespacing=1.25)
ax_c.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
ax_c.set_ylabel("RMSE difference, no_residual − full (°)",
                fontsize=7.5, color=C_TEXT, labelpad=4)
ax_c.tick_params(labelsize=7, colors=C_TEXT)

# 检验结果写在面板内空白处（这是论文要引用的结论）
ax_c.text(0.74, 0.465,
          f"paired Wilcoxon\np = {p_res:.3f} (n.s.)",
          fontsize=6.5, color=C_TEXT, ha="right", va="top", linespacing=1.3)

# ── 面板标签 ───────────────────────────────────────────────────────────
for ax, lab in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
    ax.annotate(lab, xy=(0, 1), xycoords="axes fraction",
                xytext=(-30, 6), textcoords="offset points",
                fontsize=9, fontweight="bold", color=C_TEXT,
                ha="left", va="bottom")

# ── 统计脚注 ───────────────────────────────────────────────────────────
fig.text(0.075, 0.014,
         "Bars are the mean over n = 10 independent runs (distinct random seeds, "
         "δ = 0.05 except the last configuration); error bars show ±1 SD and dots "
         "show individual runs.\n"
         f"(c) Paired comparison, since both configurations share the same seeds: "
         f"Wilcoxon signed-rank p = {p_res:.3f} for residual form, "
         f"p = {p_prior:.4f} for physical prior, p = {p_dim:.4f} for dimension matching.",
         fontsize=6, color=C_SUB, ha="left", va="bottom", linespacing=1.35)

# ── 多面板对齐门禁 ─────────────────────────────────────────────────────
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(FIG / "fig6_ablation.alignment.json"),
        overlay_svg=str(FIG / "fig6_ablation.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
except ImportError:
    print("[WARN] 未找到 audit_panel_alignment.py，跳过对齐门禁")

# ── 导出 ───────────────────────────────────────────────────────────────
base = FIG / "fig6_ablation"
fig.savefig(f"{base}.svg", bbox_inches="tight")
fig.savefig(f"{base}.pdf", bbox_inches="tight")
fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
plt.close(fig)

print("已导出: fig6_ablation.svg / .pdf / .png / .tiff")
print(f"残差形式: mean diff = {m_d:+.4f}°, 95%CI ±{ci:.4f}, p = {p_res:.4f}")
print(f"物理先验: p = {p_prior:.6f}")
print(f"维度对等: p = {p_dim:.6f}")
