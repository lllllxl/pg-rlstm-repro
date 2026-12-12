# -*- coding: utf-8 -*-
"""
实验 03：独立消融实验（对应论文 Table 2）。

旧论文的问题
------------
Table 2 中"移除物理先验"的 RMSE 为 4.0422°，与 Table 1 的 Vanilla LSTM 数值
完全一致 —— 说明消融不是独立重跑，只是把同一个实验列了两遍。审稿人一眼可见。

本实验
------
每个配置都独立训练、独立评测，并使用各自的种子：
  full              先验输入 + 残差目标          （本文方法）
  no_residual       先验输入 + 直接预测角度      （去掉残差形式）
  no_prior          无先验 + 直接预测角度        （= 纯 LSTM）
  dim_matched       全零第二通道 + 直接预测      （输入维度对等对照）
  prior_heavily_mismatched  先验 δ=0.30 + 残差   （先验严重失配）

这样才能真正分离出"物理信息"与"残差形式"各自的贡献。

运行
----
    python -m experiments.exp03_ablation
    python -m experiments.exp03_ablation --quick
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

    print("=" * 74)
    print(f"实验 03 独立消融 | 重复 {repeats} 次")
    print("=" * 74)

    # 主数据集（δ = 默认值）
    data = generate_dataset(C.SIM, mismatch=args.mismatch, seed=C.SEED)
    G = data["angle"].shape[0]
    train_idx, test_idx = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(train_idx, test_idx)

    # 严重失配数据集（δ = 0.30），仅用于最后一个配置
    data_bad = generate_dataset(C.SIM, mismatch=0.30, seed=C.SEED)

    configs = [
        ("full",             "pg_rlstm",         dict(target="residual", include_prior=True),  data),
        ("no_residual",      "lstm",             dict(target="direct",   include_prior=True),  data),
        ("no_prior",         "lstm",             dict(target="direct",   include_prior=False), data),
        ("dim_matched",      "dim_matched_lstm", dict(target="direct",   include_prior=True,
                                                      dummy_prior=True),                       data),
        ("prior_bad",        "pg_rlstm",         dict(target="residual", include_prior=True),  data_bad),
    ]

    out = {}
    tag = "quick" if args.quick else "full"
    path = C.RESULTS_DIR / f"exp03_ablation_{tag}.json"

    # ---- 断点续跑 ----
    # 汇总存 *_full.json，原始重复序列存 *_raw.json，两者分开，
    # 避免汇总文件被下游脚本读取时混入非统计字段。
    raw_path = C.RESULTS_DIR / f"exp03_ablation_{tag}_raw.json"
    if path.exists() and not args.quick:
        try:
            out = json.load(open(path, encoding="utf-8"))
            print(f"[续跑] 已完成 {list(out.keys())}")
        except Exception as e:
            print(f"[续跑] 读取失败，从头开始：{e}")
            out = {}
    else:
        out = {}

    raw = {}
    if raw_path.exists() and not args.quick:
        try:
            raw = json.load(open(raw_path, encoding="utf-8"))
        except Exception:
            raw = {}

    def save_all():
        """原子落盘：汇总 + 原始序列。"""
        for p, obj in ((path, out), (raw_path, raw)):
            tmp = p.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, ensure_ascii=False)
            tmp.replace(p)

    for tag_cfg, model_name, kw, d in configs:
        if tag_cfg in out:
            continue
        print(f"\n[{tag_cfg}] {model_name} {kw}", flush=True)
        runs = list(raw.get(tag_cfg, []))
        if runs:
            print(f"  续跑：已有 {len(runs)}/{repeats} 轮", flush=True)
        for r in range(len(runs), repeats):
            o = run_single(model_name, d, train_idx, test_idx, cfg_train, C.SPLIT,
                           seed=C.SEED + 2000 * r, governor=gov, **kw)
            runs.append(o["metrics"])
            raw[tag_cfg] = runs
            print(f"  run {r + 1}/{repeats}  RMSE={o['metrics']['rmse']:.4f}",
                  flush=True)
            save_all()                 # 每轮落盘
        out[tag_cfg] = summarize_runs(runs)
        save_all()
        print(f"  [已落盘] {path.name}", flush=True)

    if "full" not in out:
        print("\n[跳过] 汇总：full 配置未完成")
        return

    base = out["full"]["rmse_mean"]
    print("\n" + "=" * 74)
    print(f"{'配置':<26}{'RMSE':>20}{'相对完整模型':>16}")
    print("-" * 74)
    for tag_cfg, s in out.items():
        rel = (s["rmse_mean"] - base) / base * 100.0
        print(f"{tag_cfg:<26}{s['rmse_mean']:>12.4f} ±{s['rmse_std']:<6.4f}{rel:>15.1f}%")

    save_all()
    print(f"\n结果已保存：{path}")


if __name__ == "__main__":
    main()
