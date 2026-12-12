# -*- coding: utf-8 -*-
"""
实验 01：主表对比（对应论文 Table 1）。

对比方法
--------
  mean_predict     朴素基线（训练集均值）
  kalman           固定噪声协方差卡尔曼滤波
  lstm             标准单层 LSTM（仅传感器读数）
  dim_matched_lstm 输入维度对等对照（第二通道全零）
  tcn              真膨胀因果卷积 TCN
  pa_lstm          并行注意力 LSTM
  pg_rlstm         本文方法（先验 + 残差）

运行
----
    python -m experiments.exp01_main            # 完整（REPEATS 次重复）
    python -m experiments.exp01_main --quick    # 调试（2 次重复、少量轮数）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.baselines import kalman_baseline, mean_predict_baseline
from src.data_sim import generate_dataset
from src.dataset import split_groups, verify_no_leakage
from src.evaluate import compute_metrics, summarize_runs, wilcoxon_test
from src.train import run_single


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="快速调试模式")
    ap.add_argument("--mismatch", type=float, default=C.MISMATCH_DEFAULT)
    ap.add_argument("--no-thermal", action="store_true", help="关闭 GPU 温度限流")
    args = ap.parse_args()

    repeats = C.REPEATS_QUICK if args.quick else C.REPEATS
    cfg_train = dict(C.TRAIN)
    if args.quick:
        cfg_train["epochs"] = 20

    # 温度限流器：只插入 sleep，不改变计算与随机数序列，结果逐位一致。
    gov = C.make_governor(enabled=not args.no_thermal, verbose=True)
    if gov is not None:
        print(f"温度限流已启用：目标 {C.THERMAL['target_c']}°C")

    print("=" * 68)
    print(f"实验 01 主表对比 | 先验失配 δ={args.mismatch} | 重复 {repeats} 次")
    print("=" * 68)

    data = generate_dataset(C.SIM, mismatch=args.mismatch, seed=C.SEED)
    G = data["angle"].shape[0]
    train_idx, test_idx = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(train_idx, test_idx)
    print(f"参数组 {G} 个 → 训练 {len(train_idx)} / 测试 {len(test_idx)}（按组划分，无泄漏）")

    window = C.SPLIT["window"]
    tag = "quick" if args.quick else "full"
    out_path = C.RESULTS_DIR / f"exp01_main_{tag}.json"

    # ---- 断点续跑：已完成的模型直接跳过 ----
    # 注意：raw_runs（每次重复的原始指标）也必须一并落盘/恢复，
    # 否则中断续跑后 Wilcoxon 检验会因缺少原始序列而被静默跳过。
    results, raw_runs = {}, {}
    if out_path.exists() and not args.quick:
        try:
            prev = json.load(open(out_path, encoding="utf-8"))
            results = {k: v for k, v in prev.items() if not k.startswith("_")}
            raw_runs = prev.get("_raw_runs", {})
            print(f"[续跑] 已完成 {list(results.keys())}")
            if raw_runs:
                print(f"[续跑] 已恢复原始重复序列 {list(raw_runs.keys())}")
        except Exception as e:
            print(f"[续跑] 读取失败，从头开始：{e}")
            results, raw_runs = {}, {}

    # ---- 非神经网络基线（确定性，无需重复） ----
    if "kalman" not in results or "mean_predict" not in results:
        kf_pred, kf_true, _ = kalman_baseline(data, test_idx, window)
        results["kalman"] = summarize_runs([compute_metrics(kf_true, kf_pred)])

        # 与滑窗样本严格对齐：build_windows 中 i ∈ range(T-window)，
        # t_now = i+window-1 ∈ [window-1, T-2]，故每组样本数 = T-window。
        # 取 [window-1 : -1] 才正好是 window-1 .. T-2（不能写成 [window-1:]，
        # 那会多取末位点 T-1，导致与预测数组长度不一致）。
        T = C.SIM["seq_len"]
        mean_val = float(data["angle"][train_idx].mean())
        mp_true = np.concatenate([data["angle"][g][window - 1:T - 1]
                                  for g in test_idx])
        mp_pred = mean_predict_baseline(data["angle"][train_idx], mp_true.size)
        results["mean_predict"] = summarize_runs([compute_metrics(mp_true, mp_pred)])

    # ---- 神经网络方法 ----
    specs = [
        ("lstm",             dict(target="direct",   include_prior=False)),
        ("dim_matched_lstm", dict(target="direct",   include_prior=True, dummy_prior=True)),
        ("tcn",              dict(target="direct",   include_prior=False)),
        ("pa_lstm",          dict(target="direct",   include_prior=False)),
        ("pg_rlstm",         dict(target="residual", include_prior=True)),
    ]

    def save():
        """落盘：汇总结果 + 原始重复序列（供续跑与 Wilcoxon 使用）。"""
        payload = dict(results)
        payload["_raw_runs"] = raw_runs
        tmp = out_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(out_path)          # 原子替换，避免写一半被读到

    for name, kw in specs:
        if name in results:
            continue
        # 恢复该模型已跑完的部分轮次（逐轮续跑）
        runs = list(raw_runs.get(name, []))
        if runs:
            print(f"\n[{name}] 续跑：已有 {len(runs)}/{repeats} 轮")
        else:
            print(f"\n[{name}]")
        for r in range(len(runs), repeats):
            out = run_single(name, data, train_idx, test_idx, cfg_train, C.SPLIT,
                             seed=C.SEED + 1000 * r, verbose=False, governor=gov, **kw)
            runs.append(out["metrics"])
            raw_runs[name] = runs
            print(f"  run {r + 1}/{repeats}  RMSE={out['metrics']['rmse']:.4f}"
                  f"  MAE={out['metrics']['mae']:.4f}  R2={out['metrics']['r2']:.4f}"
                  f"  ({out['metrics']['train_seconds']:.1f}s, {out['device']})",
                  flush=True)
            save()                      # 每轮落盘，崩溃最多损失一轮
        results[name] = summarize_runs(runs)
        save()
        print(f"  [已落盘] {out_path.name}", flush=True)

    # ---- 显著性检验：PG-RLSTM vs LSTM ----
    # 要求两个模型的原始序列都完整（各 repeats 轮），否则检验无意义。
    if (repeats >= 6
            and len(raw_runs.get("lstm", [])) == repeats
            and len(raw_runs.get("pg_rlstm", [])) == repeats):
        a = [m["rmse"] for m in raw_runs["lstm"]]
        b = [m["rmse"] for m in raw_runs["pg_rlstm"]]
        p = wilcoxon_test(a, b)
        results["_wilcoxon_pg_vs_lstm"] = p
        print(f"\nWilcoxon (PG-RLSTM vs LSTM) p = {p:.3e}")
    else:
        print("\n[跳过] Wilcoxon：原始重复序列不完整")

    # ---- 输出 ----
    print("\n" + "=" * 68)
    print(f"{'方法':<20}{'RMSE':>18}{'MAE':>18}{'R²':>16}")
    print("-" * 68)
    for name, s in results.items():
        if name.startswith("_"):
            continue
        print(f"{name:<20}"
              f"{s['rmse_mean']:>10.4f} ±{s['rmse_std']:<6.4f}"
              f"{s['mae_mean']:>10.4f} ±{s['mae_std']:<6.4f}"
              f"{s['r2_mean']:>10.4f}")

    save()
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
