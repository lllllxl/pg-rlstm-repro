# -*- coding: utf-8 -*-
"""
Figure 3：仿真基准的数据生成过程（四面板）。

为什么重画
----------
文档里的旧 Figure 3 是示意图而非真实数据：角度范围画成 45–85°（真实为 ±45°），
且 (c) 标注为「迟滞回线」却是一条单调曲线，没有加载/卸载分支，
与论文主题直接矛盾。本版全部使用 data_sim 在 seed=C.SEED 下真实生成的数据。

面板角色（每个面板回答不同的问题）
----------------------------------
(a) 激励：真实弯曲角随时间如何变化？
(b) 观测：传感器读数与真值偏离多少？（噪声 + 迟滞 + 漂移）
(c) 机制：迟滞回线长什么样？（加载与卸载分支分离 = 迟滞）
(d) 先验：物理先验在 δ=0.05 与 δ=0.15 下与真值的偏离（支撑 4.2.1 的核心论断）

数据来源
--------
src/data_sim.generate_dataset，确定性（seed 固定），本图不涉及任何训练。
"""
from __future__ import annotations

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
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# 与 Figure 4/5/6 保持一致的配色
C_TRUE = "#272727"       # 真值
C_MEAS = "#B64342"       # 传感器读数（含噪）
C_OURS = "#0F4D92"       # 物理先验 / 加载分支
C_BASE = "#767676"       # 中性灰
C_ACCENT = "#8C6BB1"     # 失配先验 / 卸载分支
C_TEXT = "#272727"
C_SUB = "#4D4D4D"

# ── 真实数据 ──────────────────────────────────────────────────────────
import config as C
from src.data_sim import generate_dataset

ds05 = generate_dataset(C.SIM, mismatch=0.05, seed=C.SEED)
ds15 = generate_dataset(C.SIM, mismatch=0.15, seed=C.SEED)

FS = C.SIM["fs"]
T = ds05["angle"].shape[1]

# 选一个幅度最大、频率居中的组作展示
g = int(np.argmax(ds05["amp"]))
f_g = float(ds05["freq"][g])
amp_g = float(ds05["amp"][g])

n_period = int(round(FS / f_g))
SHOW = min(T, n_period * 3)
t = np.arange(SHOW) / FS

ang = ds05["angle"][g][:SHOW]
y_true = ds05["y_true"][g][:SHOW]
z = ds05["z"][g][:SHOW]
e05 = ds05["y_prior"][g][:SHOW] - y_true
e15 = ds15["y_prior"][g][:SHOW] - ds15["y_true"][g][:SHOW]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


resid = rmse(z, y_true)
r05, r15 = rmse(e05, 0), rmse(e15, 0)

# ── 画布：双栏宽 183 mm ────────────────────────────────────────────────
W_MM, H_MM = 183, 136
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
gs = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=0.950, bottom=0.150,
                      hspace=0.46, wspace=0.20)

# ── (a) 真实弯曲角 ─────────────────────────────────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
ax_a.axhline(0, lw=0.7, color=C_BASE, alpha=0.5, zorder=1)
ax_a.plot(t, ang, lw=1.5, color=C_TRUE, zorder=3)
ax_a.set_xlim(0, t[-1])
ax_a.set_ylim(-56, 56)
ax_a.set_yticks([-45, -30, -15, 0, 15, 30, 45])
ax_a.set_xlabel("Time (s)", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_a.set_ylabel("True bending angle (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_a.tick_params(labelsize=7, colors=C_TEXT)
ax_a.text(-0.145, 1.085, "a", transform=ax_a.transAxes,
          fontsize=10, fontweight="bold", color=C_TEXT, ha="left", va="bottom")
ax_a.text(0.985, 0.955, f"group {g}: {f_g:.1f} Hz, ±{amp_g:.0f}°",
          transform=ax_a.transAxes, fontsize=6.5, color=C_SUB,
          ha="right", va="top")

# ── (b) 读数相对真值的偏离（残差视角，噪声才看得清）────────────────────
ax_b = fig.add_subplot(gs[0, 1])
resid_t = z - y_true
ax_b.axhline(0, lw=0.9, color=C_BASE, zorder=1)
ax_b.plot(t, resid_t, lw=0.8, color=C_MEAS, zorder=3)
ax_b.set_xlim(0, t[-1])
lim_b = max(1.6, float(np.abs(resid_t).max()) * 1.28)
ax_b.set_ylim(-lim_b, lim_b)
ax_b.set_xlabel("Time (s)", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_b.set_ylabel("Reading − true angle (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_b.tick_params(labelsize=7, colors=C_TEXT)
ax_b.text(-0.145, 1.085, "b", transform=ax_b.transAxes,
          fontsize=10, fontweight="bold", color=C_TEXT, ha="left", va="bottom")
ax_b.text(0.015, 0.955, f"RMSE = {resid:.2f}° over {SHOW} samples",
          transform=ax_b.transAxes, fontsize=6.5, color=C_SUB,
          ha="left", va="top")
ax_b.text(0.015, 0.045, "noise + drift + unmodelled dynamics",
          transform=ax_b.transAxes, fontsize=6.5, color=C_SUB,
          ha="left", va="bottom")

# ── (c) 迟滞回线：加载与卸载分支 ───────────────────────────────────────
ax_c = fig.add_subplot(gs[1, 0])
d_ang = np.gradient(ang)
loading = d_ang >= 0

ax_c.plot([-50, 50], [-50, 50], ls=(0, (4, 3)), lw=0.9, color=C_BASE,
          alpha=0.7, zorder=1, label="No hysteresis")
ax_c.scatter(ang[loading], z[loading], s=4.0, color=C_OURS,
             alpha=0.5, lw=0, zorder=3, label="Loading")
ax_c.scatter(ang[~loading], z[~loading], s=4.0, color=C_ACCENT,
             alpha=0.5, lw=0, zorder=3, label="Unloading")
ax_c.set_xlim(-52, 52)
ax_c.set_ylim(-52, 52)
ax_c.set_xlabel("True bending angle (°)", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_c.set_ylabel("Sensor reading (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_c.tick_params(labelsize=7, colors=C_TEXT)
ax_c.legend(loc="upper left", fontsize=6.5, handlelength=1.2,
            handletextpad=0.4, borderpad=0.2, labelspacing=0.25,
            markerscale=1.7)
ax_c.text(-0.145, 1.085, "c", transform=ax_c.transAxes,
          fontsize=10, fontweight="bold", color=C_TEXT, ha="left", va="bottom")

# 量化回环宽度：在若干角度处比较两分支
probe = np.array([-30.0, -15.0, 0.0, 15.0, 30.0])
wid = []
for p in probe:
    m_l = loading & (np.abs(ang - p) < 2.5)
    m_u = (~loading) & (np.abs(ang - p) < 2.5)
    if m_l.sum() > 2 and m_u.sum() > 2:
        wid.append(abs(float(z[m_l].mean()) - float(z[m_u].mean())))
wid = np.array(wid)

# 内嵌放大：回环宽度只有 ~2°，全尺度下看不出分支分离
try:
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    axin = inset_axes(ax_c, width="34%", height="34%", loc="lower right",
                      borderpad=2.1)
    lo, hi = -20.0, 20.0
    m_up = loading & (ang >= lo) & (ang <= hi)
    m_dn = (~loading) & (ang >= lo) & (ang <= hi)
    axin.scatter(ang[m_up], z[m_up], s=4, color=C_OURS, alpha=0.75, lw=0)
    axin.scatter(ang[m_dn], z[m_dn], s=4, color=C_ACCENT, alpha=0.75, lw=0)
    axin.set_xlim(lo, hi)
    axin.set_xticks([-20, 0, 20])
    axin.tick_params(labelsize=5.2, colors=C_TEXT, length=2, width=0.6)
    for sp in axin.spines.values():
        sp.set_linewidth(0.6)
        sp.set_color(C_BASE)
    axin.set_title("zoom", fontsize=5.8, pad=1.5, color=C_SUB)
except Exception as e:
    print(f"内嵌放大失败（可忽略）：{e}")

if len(wid):
    ax_c.text(0.015, 0.045, f"loop width ≈ {wid.mean():.1f}°",
              transform=ax_c.transAxes, fontsize=6.5, color=C_SUB,
              ha="left", va="bottom")

# ── (d) 先验失配：δ=0.05 vs δ=0.15 ────────────────────────────────────
ax_d = fig.add_subplot(gs[1, 1])
ax_d.axhline(0, lw=0.9, color=C_BASE, zorder=1)
ax_d.plot(t, e05, lw=1.1, color=C_OURS, zorder=3, label="δ = 0.05")
ax_d.plot(t, e15, lw=1.1, color=C_ACCENT, zorder=2, label="δ = 0.15")
ax_d.set_xlim(0, t[-1])
lim_d = max(float(np.abs(e05).max()), float(np.abs(e15).max())) * 1.32
ax_d.set_ylim(-lim_d, lim_d)
ax_d.set_xlabel("Time (s)", fontsize=7.5, color=C_TEXT, labelpad=3)
ax_d.set_ylabel("Prior − true angle (°)", fontsize=7.5, color=C_TEXT, labelpad=4)
ax_d.tick_params(labelsize=7, colors=C_TEXT)
ax_d.legend(loc="upper left", fontsize=6.5, handlelength=1.4,
            handletextpad=0.5, borderpad=0.2, labelspacing=0.25)
ax_d.text(-0.145, 1.085, "d", transform=ax_d.transAxes,
          fontsize=10, fontweight="bold", color=C_TEXT, ha="left", va="bottom")
ax_d.text(0.985, 0.045,
          f"prior RMSE: {r05:.2f}° → {r15:.2f}°",
          transform=ax_d.transAxes, fontsize=6.5, color=C_SUB,
          ha="right", va="bottom")

# ── 统计说明（折成两行，避免撑宽画布导致导出比例失真）──────────────
fig.text(0.075, 0.020,
         "Data generated by the Bouc-Wen simulator with seed = 2025; no model is "
         "trained in this figure.\n"
         "Panels (a)–(c) show one parameter group over three excitation periods; "
         "panel (d) compares the prior at δ = 0.05 and δ = 0.15 against the true angle.",
         fontsize=6, color="#4D4D4D", ha="left", va="bottom", linespacing=1.45)

# ── 对齐门禁（Nature 技能强制）─────────────────────────────────────────
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(FIG / "fig3_data.alignment.json"),
        overlay_svg=str(FIG / "fig3_data.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
except ImportError:
    print("[WARN] 未找到 audit_panel_alignment.py，跳过对齐门禁")

# ── 导出 ───────────────────────────────────────────────────────────────
base = FIG / "fig3_data"
fig.savefig(f"{base}.svg", bbox_inches="tight")
fig.savefig(f"{base}.pdf", bbox_inches="tight")
fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{base}.tiff", dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"展示组 g={g}：幅度 {amp_g:.1f}°，频率 {f_g:.2f} Hz，周期 {n_period} 点，展示 {SHOW} 点")
print(f"传感器读数 RMSE = {resid:.3f}°")
if len(wid):
    print(f"回环宽度均值 = {wid.mean():.3f}°（探测点 {probe.tolist()}）")
print(f"先验 RMSE：δ=0.05 → {r05:.3f}°，δ=0.15 → {r15:.3f}°")
print(f"已导出: {base}.svg / .pdf / .png / .tiff")
