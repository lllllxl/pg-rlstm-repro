# -*- coding: utf-8 -*-
"""
实验 11：训练数据比例扫描的 LSTM 基线补跑（填补表 4 下半部分的空缺）。

问题
----
exp04 的 data_ratio 组只跑了 PG-RLSTM（experiments/exp04_robustness.py 第 189-215 行
只调用 run_single("pg_rlstm", ...)），没有 LSTM 基线。因此表 4 下半部分的
LSTM 列与 Gain 列在论文中显示为 "—"，且图 6 总题注声称"每个工况下 LSTM 基线均重新训练"
与 (d) 实际不符。

本实验
------
在与 exp04 data_ratio **完全相同**的设置下补跑 LSTM 基线：
    - 数据：generate_dataset(C.SIM, mismatch=0.05, seed=C.SEED)   ← 与 exp04 日志一致
    - 划分：split_groups(G, ratio, seed=C.SEED)，split["train_ratio"] = ratio
    - 种子：seed = C.SEED + 4000 * r                              ← 与 PG 完全配对
    - 预算：cfg_train = dict(C.TRAIN)（200 轮），repeats = C.REPEATS_ROBUSTNESS (5)
    - 目标：target="direct", include_prior=False                  ← 纯 LSTM 基线

配对保证：同数据、同划分、同种子、同预算，因此可直接用现有 PG 结果计算增益。

用法
----
    python -m experiments.exp11_data_ratio_lstm
    python -m experiments.exp11_data_ratio_lstm --quick
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.data_sim import generate_dataset
from src.dataset import split_groups, verify_no_leakage
from src.evaluate import summarize_runs, wilcoxon_test
from src.train import run_single

RATIOS = (0.1, 0.3, 0.5, 0.7)
MISMATCH = 0.05          # 与 exp04_full.log 记录一致
SEED_STRIDE = 4000       # 与 exp04 data_ratio 的 PG 种子步长一致


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-thermal", action="store_true")
    args = ap.parse_args()

    repeats = C.REPEATS_QUICK if args.quick else C.REPEATS_ROBUSTNESS
    cfg_train = dict(C.TRAIN)
    if args.quick:
        cfg_train["epochs"] = 20

    gov = C.make_governor(enabled=not args.no_thermal, verbose=True)
    print("=" * 74)
    print(f"实验 11 训练数据比例 LSTM 基线 | 重复 {repeats} 次 | δ={MISMATCH}")
    print("=" * 74)

    tag = "quick" if args.quick else "full"
    out_path = C.RESULTS_DIR / f"exp11_data_ratio_lstm_{tag}.json"
    partial_path = C.RESULTS_DIR / f"exp11_data_ratio_lstm_{tag}_partial.json"

    out, partial = {}, {}
    if out_path.exists():
        try:
            out = json.load(open(out_path, encoding="utf-8"))
            print(f"[续跑] 已有档位 {list(out.keys())}")
        except Exception:
            out = {}
    if partial_path.exists():
        try:
            partial = json.load(open(partial_path, encoding="utf-8"))
        except Exception:
            partial = {}

    def save():
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        partial_path.write_text(json.dumps(partial, indent=2, ensure_ascii=False),
                                encoding="utf-8")

    # 读取 exp04 已有的 PG 结果用于配对计算增益
    pg_src = C.RESULTS_DIR / "exp04_robustness_full.json"
    pg_all = {}
    if pg_src.exists():
        try:
            pg_all = json.load(open(pg_src, encoding="utf-8")).get("results",
                          json.load(open(pg_src, encoding="utf-8"))).get("data_ratio", {})
        except Exception as e:
            print(f"[警告] 读取 exp04 PG 结果失败：{e}")

    for ratio in RATIOS:
        key = str(ratio)
        if key in out:
            print(f"[跳过] ratio={ratio} 已完成")
            continue

        data = generate_dataset(C.SIM, mismatch=MISMATCH, seed=C.SEED)
        G = data["angle"].shape[0]
        split = dict(C.SPLIT)
        split["train_ratio"] = ratio
        tr, te = split_groups(G, ratio, seed=C.SEED)
        verify_no_leakage(tr, te)
        print(f"\n[ratio={ratio}] 训练 {len(tr)} 组 / 测试 {len(te)} 组", flush=True)

        lstm_runs = list(partial.get(key, []))
        if lstm_runs:
            print(f"  续跑：已有 {len(lstm_runs)}/{repeats} 轮", flush=True)
        for r in range(len(lstm_runs), repeats):
            o = run_single("lstm", data, tr, te, cfg_train, split,
                           seed=C.SEED + SEED_STRIDE * r,
                           target="direct", include_prior=False, governor=gov)
            lstm_runs.append(o["metrics"])
            partial[key] = lstm_runs
            save()
            print(f"    run {r + 1}/{repeats}  LSTM={o['metrics']['rmse']:.4f}", flush=True)

        s = summarize_runs(lstm_runs)
        rec = dict(lstm=s)
        if key in pg_all:
            pg = pg_all[key]
            gain = (s["rmse_mean"] - pg["rmse_mean"]) / s["rmse_mean"] * 100.0
            rec["pg_rlstm_rmse_mean"] = pg["rmse_mean"]
            rec["gain_pct"] = gain
            print(f"  ratio={ratio}  LSTM={s['rmse_mean']:.4f} ±{s['rmse_std']:.4f}"
                  f"  PG={pg['rmse_mean']:.4f}  提升={gain:+.1f}%", flush=True)
        else:
            print(f"  ratio={ratio}  LSTM={s['rmse_mean']:.4f} ±{s['rmse_std']:.4f}"
                  f"  （未找到配对 PG 结果）", flush=True)
        out[key] = rec
        partial.pop(key, None)
        save()

    print("\n" + "=" * 74)
    print(f"{'训练比例':<10}{'LSTM (°)':>20}{'PG-RLSTM (°)':>18}{'增益':>12}")
    print("-" * 74)
    for ratio in RATIOS:
        key = str(ratio)
        if key not in out:
            continue
        rec = out[key]
        l = rec["lstm"]["rmse_mean"]
        pg = rec.get("pg_rlstm_rmse_mean")
        g = rec.get("gain_pct")
        print(f"{ratio:<10.0%}{l:>14.4f} ±{rec['lstm']['rmse_std']:<5.4f}"
              f"{(f'{pg:.4f}' if pg else '—'):>18}"
              f"{(f'{g:+.1f}%' if g is not None else '—'):>12}")

    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
