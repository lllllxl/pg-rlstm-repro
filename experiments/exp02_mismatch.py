# -*- coding: utf-8 -*-
"""
实验 02：先验参数失配扫描（核心新增实验）。

为什么这是最重要的一步
----------------------
旧论文声称要解决"物理模型参数失配"，但先验 y_BW 用的是与数据完全相同的真实参数，
失配量为零 —— 先验等于无噪答案，属于上帝视角。审稿人一句话就能击穿：

    "The physical prior is computed with the exact same parameters used to generate
     the ground truth. The claimed improvement therefore stems largely from supplying
     the noise-free target as an input feature."

本实验让先验参数偏离真值（δ = 0 → 30%），回答真正的问题：
    物理引导在先验本身不准时，还剩多少收益？

实验设计要点
------------
`data_sim.generate_dataset` 使用互相独立的随机流，因此**除先验外，各 δ 档的
传感器读数 z、真实角度 θ、漂移、噪声完全一致**。这带来两个好处：

1. 横向对比干净 —— 唯一变量就是先验质量。
2. **LSTM 基线（不含先验）与 δ 无关，只需训练一次**，节省 50 次训练。

运行
----
    python -m experiments.exp02_mismatch
    python -m experiments.exp02_mismatch --quick
    python -m experiments.exp02_mismatch --only-baseline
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
from src.evaluate import summarize_runs
from src.train import run_single


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--levels", type=str, default=None,
                    help="逗号分隔的失配水平，默认用 config.MISMATCH_LEVELS")
    ap.add_argument("--only-baseline", action="store_true",
                    help="只跑 LSTM 基线（供中断后续跑时复用）")
    args = ap.parse_args()

    repeats = C.REPEATS_QUICK if args.quick else C.REPEATS
    cfg_train = dict(C.TRAIN)
    if args.quick:
        cfg_train["epochs"] = 20

    levels = ([float(x) for x in args.levels.split(",")]
              if args.levels else C.MISMATCH_LEVELS)

    print("=" * 76)
    print(f"实验 02 先验失配扫描 | δ ∈ {levels} | 重复 {repeats} 次")
    print(f"配置：batch={cfg_train['batch_size']} lr={cfg_train['lr']} "
          f"epochs={cfg_train['epochs']}")
    print("=" * 76, flush=True)

    tag = "quick" if args.quick else "full"
    base_path = C.RESULTS_DIR / f"exp02_baseline_lstm_{tag}.json"
    out_path = C.RESULTS_DIR / f"exp02_mismatch_{tag}.json"

    # ---------- LSTM 基线：与 δ 无关，只跑一次 ----------
    if base_path.exists():
        with open(base_path, encoding="utf-8") as f:
            s_lstm = json.load(f)
        print(f"\n[LSTM 基线] 复用已有结果 RMSE={s_lstm['rmse_mean']:.4f}")
    else:
        print("\n[LSTM 基线] 训练中（与 δ 无关，全局只跑一次）...", flush=True)
        data = generate_dataset(C.SIM, mismatch=0.0, seed=C.SEED)
        G = data["angle"].shape[0]
        train_idx, test_idx = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
        verify_no_leakage(train_idx, test_idx)

        lstm_runs = []
        for r in range(repeats):
            o = run_single("lstm", data, train_idx, test_idx, cfg_train, C.SPLIT,
                           seed=C.SEED + 1000 * r, target="direct", include_prior=False)
            lstm_runs.append(o["metrics"])
            print(f"  run {r + 1}/{repeats}  RMSE={o['metrics']['rmse']:.4f}"
                  f"  ({o['metrics']['train_seconds'] / 60:.1f} min)", flush=True)
        s_lstm = summarize_runs(lstm_runs)
        with open(base_path, "w", encoding="utf-8") as f:
            json.dump(s_lstm, f, indent=2, ensure_ascii=False)
        print(f"  → LSTM RMSE = {s_lstm['rmse_mean']:.4f} ± {s_lstm['rmse_std']:.4f}")

    if args.only_baseline:
        print(f"\n基线已保存：{base_path}")
        return

    # ---------- 各 δ 档只跑 PG-RLSTM ----------
    out = {}
    if out_path.exists():                     # 支持中断后续跑
        try:
            with open(out_path, encoding="utf-8") as f:
                out = json.load(f)
            print(f"\n已恢复 {len(out)} 个 δ 档结果：{list(out.keys())}")
        except Exception:
            out = {}

    for delta in levels:
        key = f"{delta:.2f}"
        if key in out:
            print(f"\n--- δ = {delta:.2f} 已完成，跳过 ---")
            continue

        print(f"\n--- δ = {delta:.2f} ---", flush=True)
        data = generate_dataset(C.SIM, mismatch=delta, seed=C.SEED)
        G = data["angle"].shape[0]
        train_idx, test_idx = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
        verify_no_leakage(train_idx, test_idx)

        pg_runs = []
        for r in range(repeats):
            o = run_single("pg_rlstm", data, train_idx, test_idx, cfg_train, C.SPLIT,
                           seed=C.SEED + 1000 * r, target="residual", include_prior=True)
            pg_runs.append(o["metrics"])
            print(f"  run {r + 1}/{repeats}  RMSE={o['metrics']['rmse']:.4f}"
                  f"  ({o['metrics']['train_seconds'] / 60:.1f} min)", flush=True)

        s_pg = summarize_runs(pg_runs)
        gain = (s_lstm["rmse_mean"] - s_pg["rmse_mean"]) / s_lstm["rmse_mean"] * 100.0
        out[key] = dict(lstm=s_lstm, pg_rlstm=s_pg, gain_pct=gain)

        # 每档跑完立即落盘，避免中途中断丢失进度
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

        print(f"  → PG-RLSTM {s_pg['rmse_mean']:.4f} ± {s_pg['rmse_std']:.4f}"
              f" | 相对 LSTM 提升 {gain:+.1f}%", flush=True)

    print("\n" + "=" * 76)
    print(f"{'δ':>8}{'LSTM RMSE':>16}{'PG-RLSTM RMSE':>18}{'相对提升':>14}")
    print("-" * 76)
    for k, v in out.items():
        print(f"{k:>8}{v['lstm']['rmse_mean']:>16.4f}"
              f"{v['pg_rlstm']['rmse_mean']:>18.4f}{v['gain_pct']:>13.1f}%")

    print(f"\n结果已保存：{out_path}")
    print("下一步：画「失配度 vs RMSE」曲线 —— 这就是论文的新贡献图。")


if __name__ == "__main__":
    main()
