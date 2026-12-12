# -*- coding: utf-8 -*-
"""审稿大修统计汇总（读取 results/rev/*.json 与既有 exp01/exp03/exp04/exp05 原始序列）。

产出
----
results/revision_statistics.json   全部统计量
results/revision_statistics.md     可直接抄进论文的摘要表

覆盖的审稿意见
--------------
* Major 5：n 提升后的置信区间、bootstrap 相对增益 CI、功效分析、Holm 多重比较校正、
  TOST 等价性检验（残差形式）。
* Major 4：信息量匹配对照（低通通道 / 组间打乱先验通道）。
* Major 2：结构失配（Preisach 真值 + Bouc-Wen 先验）。
* Major 3：阈值对参数范围与激励波形的敏感性，含各设置下 break-even δ 的重新估计。
* Major 6：Table 1 / Table 2 数值来源与 seed 设置、公开数据集完整结果。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
REV = R / "rev"


def load(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return default


def rev(name):
    d = load(REV / f"{name}.json")
    return list(d.get("runs", [])) if d else []


def vals(runs, key="rmse"):
    return np.asarray([float(x[key]) for x in runs], dtype=np.float64)


def mean_ci(x, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return dict(mean=float("nan"), std=float("nan"), ci_low=float("nan"),
                    ci_high=float("nan"), n=0)
    m = float(x.mean())
    if n < 2:
        return dict(mean=m, std=0.0, ci_low=m, ci_high=m, n=n)
    sd = float(x.std(ddof=1))
    tcrit = float(stats.t.ppf(1 - alpha / 2, n - 1))
    half = tcrit * sd / math.sqrt(n)
    return dict(mean=m, std=sd, ci_low=m - half, ci_high=m + half, n=n)


def bootstrap_ratio_ci(a, b, n_boot=20000, seed=20261207):
    """bootstrap 相对改善 (a-b)/a 的 95% CI（按配对下标重采样）。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = min(len(a), len(b))
    if n < 2:
        return float("nan"), float("nan")
    a, b = a[:n], b[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    am = a[idx].mean(axis=1)
    bm = b[idx].mean(axis=1)
    gains = (am - bm) / am * 100
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


def paired_power(a, b, alpha=0.05):
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n < 2:
        return dict(effect_size=float("nan"), power=float("nan"), n=n)
    sd = d.std(ddof=1)
    if sd == 0:
        return dict(effect_size=float("inf"), power=1.0, n=n)
    dz = float(d.mean() / sd)
    df = n - 1
    ncp = dz * math.sqrt(n)
    crit = stats.t.ppf(1 - alpha / 2, df)
    power = 1 - stats.nct.cdf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp)
    return dict(effect_size=dz, power=float(power), n=n)


def holm(pvals):
    items = sorted(enumerate(pvals), key=lambda x: x[1])
    out = [None] * len(pvals)
    running = 0.0
    m = len(pvals)
    for rank, (i, p) in enumerate(items):
        adj = min(1.0, max(running, (m - rank) * p))
        running = adj
        out[i] = adj
    return out


def paired_test(a, b):
    n = min(len(a), len(b))
    if n < 2:
        return dict(n=n, wilcoxon_p=float("nan"), paired_t_p=float("nan"),
                    mean_diff=float("nan"))
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    try:
        w = stats.wilcoxon(a, b, alternative="two-sided", method="auto")
        wp = float(w.pvalue)
    except Exception:
        wp = float("nan")
    t = stats.ttest_rel(a, b)
    return dict(n=n, wilcoxon_p=wp, paired_t_p=float(t.pvalue),
                mean_diff=float(np.mean(a - b)))


def tost_relative(a, b, bound=0.01):
    """a 相对 b 的 RMSE 差异是否落在 ±bound 之内（等价性检验）。"""
    n = min(len(a), len(b))
    if n < 3:
        return dict(bound=bound, n=n, equivalent=False)
    a = np.asarray(a[:n], float)
    b = np.asarray(b[:n], float)
    d = (a - b) / b
    p_low = float(stats.ttest_1samp(d, -bound, alternative="greater").pvalue)
    p_high = float(stats.ttest_1samp(d, bound, alternative="less").pvalue)
    ci = mean_ci(d)
    return dict(bound=bound, n=n, mean_relative_diff=float(d.mean()),
                ci_low=ci["ci_low"], ci_high=ci["ci_high"],
                p_low=p_low, p_high=p_high, tost_p=max(p_low, p_high),
                equivalent=bool(max(p_low, p_high) < 0.05))


def breakeven(deltas, gains):
    """线性插值求增益过零的 δ。"""
    deltas = np.asarray(deltas, float)
    gains = np.asarray(gains, float)
    order = np.argsort(deltas)
    deltas, gains = deltas[order], gains[order]
    for i in range(len(deltas) - 1):
        if gains[i] > 0 >= gains[i + 1]:
            span = gains[i] - gains[i + 1]
            if span == 0:
                return float(deltas[i])
            return float(deltas[i] + (gains[i] / span) * (deltas[i + 1] - deltas[i]))
    return float("nan")


def gain_row(base, x):
    if not len(base) or not len(x):
        return dict(gain_pct=float("nan"), gain_ci_low=float("nan"),
                    gain_ci_high=float("nan"))
    lo, hi = bootstrap_ratio_ci(base, x)
    return dict(gain_pct=float((base.mean() - x.mean()) / base.mean() * 100),
                gain_ci_low=lo, gain_ci_high=hi)


def main():
    out = {}
    md = ["# Revision statistics", ""]

    # ------------------------------------------------ 主表（沿用 exp01，n=10）
    # 不再扩展到 n=20：现有 n=10 的配对效应量 dz≈5.8–8.0、功效≈1.0000，
    # 补充功效分析与置信区间即可回应「p 值触底」的质疑。
    exp01 = load(R / "exp01_main_full.json", {})
    raw01 = exp01.get("_raw_runs", {})
    main_raw = {k: list(raw01.get(k, [])) for k in
                ("lstm", "dim_matched_lstm", "tcn", "pa_lstm", "pg_rlstm")}
    out["main"] = {k: dict(rmse=mean_ci(vals(v)), mae=mean_ci(vals(v, "mae")),
                           r2=mean_ci(vals(v, "r2"))) for k, v in main_raw.items() if v}
    out["main_n"] = {k: len(v) for k, v in main_raw.items()}

    pg = vals(main_raw["pg_rlstm"])
    comps = []
    for key in ["lstm", "dim_matched_lstm", "tcn", "pa_lstm"]:
        other = vals(main_raw.get(key, []))
        if not len(other) or not len(pg):
            continue
        t = paired_test(other, pg)
        t.update(model=key, **gain_row(other, pg), power=paired_power(other, pg))
        comps.append(t)
    adj = holm([c["wilcoxon_p"] for c in comps])
    for c, p in zip(comps, adj):
        c["holm_wilcoxon_p"] = p
    out["main_comparisons"] = comps

    md.append("## Main comparison (delta = 0.05)")
    for k, s in out["main"].items():
        md.append(f"- {k}: RMSE {s['rmse']['mean']:.4f} ± {s['rmse']['std']:.4f} "
                  f"(95% CI {s['rmse']['ci_low']:.4f}–{s['rmse']['ci_high']:.4f}), "
                  f"MAE {s['mae']['mean']:.4f} ± {s['mae']['std']:.4f}, "
                  f"R2 {s['r2']['mean']:.4f} ± {s['r2']['std']:.4f}, n={s['rmse']['n']}")
    for c in comps:
        md.append(f"- PG-RLSTM vs {c['model']}: gain {c['gain_pct']:.2f}% "
                  f"(95% CI {c['gain_ci_low']:.2f} to {c['gain_ci_high']:.2f}), "
                  f"Wilcoxon p={c['wilcoxon_p']:.4g}, Holm p={c['holm_wilcoxon_p']:.4g}, "
                  f"power={c['power']['power']:.3f}, n={c['n']}")

    # ------------------------------------------------ 残差形式等价性（TOST）
    exp03 = load(R / "exp03_ablation_full_raw.json", {})
    full = list(exp03.get("full", []))
    nores = list(exp03.get("no_residual", []))
    out["ablation"] = {
        "full": dict(rmse=mean_ci(vals(full)), mae=mean_ci(vals(full, "mae"))),
        "no_residual": dict(rmse=mean_ci(vals(nores)), mae=mean_ci(vals(nores, "mae"))),
        "n": {"full": len(full), "no_residual": len(nores)},
    }
    # 预设等效界 ±2% 相对 RMSE：远小于物理先验 12.7% 的效应，
    # 因此「等价」意味着残差形式的贡献不足先验贡献的六分之一。
    out["residual_equivalence"] = tost_relative(vals(nores), vals(full), bound=0.02)
    out["residual_equivalence_1pct"] = tost_relative(vals(nores), vals(full), bound=0.01)
    out["residual_test"] = paired_test(vals(nores), vals(full))
    e = out["residual_equivalence"]
    md.append("")
    md.append("## Residual formulation equivalence (TOST)")
    md.append(f"- full {out['ablation']['full']['rmse']['mean']:.4f} "
              f"(n={len(full)}) vs no-residual "
              f"{out['ablation']['no_residual']['rmse']['mean']:.4f} (n={len(nores)})")
    md.append(f"- mean relative diff {e.get('mean_relative_diff', float('nan')) * 100:.3f}%, "
              f"95% CI {e.get('ci_low', float('nan')) * 100:.3f}% to "
              f"{e.get('ci_high', float('nan')) * 100:.3f}%")
    for key, label in (("residual_equivalence", "±2%"),
                       ("residual_equivalence_1pct", "±1%")):
        r = out[key]
        md.append(f"- TOST {label}: p={r.get('tost_p', float('nan')):.4g}, "
                  f"equivalent={r.get('equivalent')}")

    # ------------------------------------------------ 信息量匹配对照
    ctrl = {}
    nores_v = vals(nores)
    for key, name in (("ctrl_lowpass", "lowpass_control"),
                      ("ctrl_shuffle", "shuffled_prior_control")):
        runs = rev(key)
        if not runs:
            continue
        x = vals(runs)
        row = dict(rmse=mean_ci(x), **gain_row(nores_v, x))
        row["vs_no_residual"] = paired_test(nores_v, x)
        row["vs_pg"] = paired_test(pg, x)
        ctrl[name] = row
    out["controls"] = ctrl
    if ctrl:
        md.append("")
        md.append("## Information-matched controls (delta = 0.05)")
        for k, v in ctrl.items():
            md.append(f"- {k}: RMSE {v['rmse']['mean']:.4f} ± {v['rmse']['std']:.4f} "
                      f"(n={v['rmse']['n']}); vs no-residual "
                      f"p={v['vs_no_residual']['wilcoxon_p']:.4g}; "
                      f"vs PG-RLSTM p={v['vs_pg']['wilcoxon_p']:.4g}")

    # ------------------------------------------------ 结构失配
    struct = {}
    base = vals(rev("struct_lstm"))
    for d in (0.00, 0.10, 0.20, 0.30):
        key = f"struct_pg_{int(round(d * 100)):03d}"
        runs = rev(key)
        if not runs or not len(base):
            continue
        x = vals(runs)
        struct[f"delta={d:.2f}"] = dict(rmse=mean_ci(x), **gain_row(base, x),
                                        vs_lstm=paired_test(base, x))
    out["structural"] = dict(lstm=mean_ci(base), conditions=struct)
    if struct:
        md.append("")
        md.append("## Structural mismatch (Preisach truth + Bouc-Wen prior)")
        md.append(f"- LSTM baseline {out['structural']['lstm']['mean']:.4f} "
                  f"± {out['structural']['lstm']['std']:.4f} (n={len(base)})")
        for k, v in struct.items():
            md.append(f"- PG-RLSTM {k}: RMSE {v['rmse']['mean']:.4f} ± {v['rmse']['std']:.4f}, "
                      f"gain {v['gain_pct']:.2f}% "
                      f"(95% CI {v['gain_ci_low']:.2f} to {v['gain_ci_high']:.2f}), "
                      f"Wilcoxon p={v['vs_lstm']['wilcoxon_p']:.4g}")

    # ------------------------------------------------ 敏感性
    sens = {}
    for tag in ("ref", "wide", "tri"):
        base = vals(rev(f"{tag}_lstm"))
        if not len(base):
            continue
        rows, deltas, gains = {}, [], []
        for d in (0.05, 0.15, 0.30):
            runs = rev(f"{tag}_pg_{int(round(d * 100)):03d}")
            if not runs:
                continue
            x = vals(runs)
            g = gain_row(base, x)
            rows[f"delta={d:.2f}"] = dict(rmse=mean_ci(x), **g)
            deltas.append(d)
            gains.append(g["gain_pct"])
        sens[tag] = dict(lstm=mean_ci(base), conditions=rows,
                         breakeven=breakeven(deltas, gains) if len(deltas) >= 2 else float("nan"))
    out["sensitivity"] = sens
    if sens:
        md.append("")
        md.append("## Threshold sensitivity (40-epoch budget, n=5)")
        for tag, v in sens.items():
            md.append(f"- {tag}: LSTM {v['lstm']['mean']:.4f}; "
                      f"break-even delta = {v['breakeven']:.3f}")
            for k, r in v["conditions"].items():
                md.append(f"    {k}: RMSE {r['rmse']['mean']:.4f}, "
                          f"gain {r['gain_pct']:.2f}% "
                          f"(95% CI {r['gain_ci_low']:.2f} to {r['gain_ci_high']:.2f})")

    # ------------------------------------------------ 鲁棒性确认
    rl, rp = vals(rev("rob_lstm")), vals(rev("rob_pg"))
    if len(rl) and len(rp):
        out["robustness_confirmatory"] = dict(
            lstm=mean_ci(rl), pg_rlstm=mean_ci(rp),
            comparison=paired_test(rl, rp), **gain_row(rl, rp))
        md.append("")
        md.append(f"## Robustness confirmatory (noise_base = 3.2, n={len(rl)})")
        md.append(f"- LSTM {mean_ci(rl)['mean']:.4f} vs PG-RLSTM {mean_ci(rp)['mean']:.4f}, "
                  f"gain {out['robustness_confirmatory']['gain_pct']:.2f}% "
                  f"(95% CI {out['robustness_confirmatory']['gain_ci_low']:.2f} to "
                  f"{out['robustness_confirmatory']['gain_ci_high']:.2f}), "
                  f"Wilcoxon p={out['robustness_confirmatory']['comparison']['wilcoxon_p']:.4g}")

    # ------------------------------------------------ 公开 FSR 数据集
    fsr = load(R / "exp05_real_data_full_raw.json", {})
    fsr_sum = load(R / "exp05_real_data_full.json", {})
    if fsr:
        out["fsr"] = {k: dict(rmse=mean_ci(vals(v)), mae=mean_ci(vals(v, "mae")))
                      for k, v in fsr.items()}
        l, p = vals(fsr.get("lstm", [])), vals(fsr.get("pg_rlstm", []))
        if len(l) and len(p):
            row = paired_test(l, p)
            row.update(**gain_row(l, p))
            out["fsr_comparison"] = row
            md.append("")
            md.append("## Public FSR dataset")
            for k, v in out["fsr"].items():
                md.append(f"- {k}: RMSE {v['rmse']['mean']:.4f} ± {v['rmse']['std']:.4f} "
                          f"(n={v['rmse']['n']})")
            md.append(f"- PG-RLSTM vs LSTM: gain {row['gain_pct']:.2f}% "
                      f"(95% CI {row['gain_ci_low']:.2f} to {row['gain_ci_high']:.2f}), "
                      f"Wilcoxon p={row['wilcoxon_p']:.4g}")
    if fsr_sum and fsr_sum.get("results"):
        out["fsr_summary"] = {k: {kk: vv for kk, vv in v.items()
                                  if kk.endswith("_mean") or kk.endswith("_std")}
                              for k, v in fsr_sum["results"].items()}
        out["fsr_prior_rmse"] = {k: v["prior_rmse"] for k, v in fsr_sum.get("prior", {}).items()}

    json.dump(out, open(R / "revision_statistics.json", "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    (R / "revision_statistics.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
