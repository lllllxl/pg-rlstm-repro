# -*- coding: utf-8 -*-
"""
实验 04：鲁棒性分析（对应论文 Table 3、Table 4）。

四个维度：弯曲速率、漂移幅度、SNR、训练数据比例。

旧论文的疑点
------------
Table 3 中 0.6 Hz / 1.0 Hz 的 RMSE 为 0.650° / 0.371°，比主表的 2.3351°
低一个量级，正文没有解释这个跳跃。本实验会同时输出"该条件下的 LSTM 基线"，
从而能看出这究竟是"条件变简单了"还是"方法特别有效"。

运行
----
    python -m experiments.exp04_robustness
    python -m experiments.exp04_robustness --quick
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.data_sim import generate_dataset
from src.dataset import split_groups, verify_no_leakage
from src.evaluate import summarize_runs
from src.train import run_single


def realized_snr_db(data):
    """实测信噪比（dB）：信号 RMS 与扰动（噪声+漂移）RMS 之比。

    论文旧图用 SNR (dB) 标注，而本实验扫的是 noise_base。必须换算成实测 SNR，
    否则图上的 dB 标注没有依据。
    """
    import numpy as np
    sig = data["y_true"]
    pert = data["z"] - data["y_true"]
    rms_s = float(np.sqrt(np.mean(sig ** 2)))
    rms_p = float(np.sqrt(np.mean(pert ** 2))) + 1e-12
    return 20.0 * np.log10(rms_s / rms_p)


def run_condition(cond_name, cond_value, sim_cfg, repeats, cfg_train, mismatch,
                  on_partial=None, resume=None, governor=None):
    """在单个条件下跑 LSTM 与 PG-RLSTM，返回两者汇总。

    on_partial(partial_dict): 每完成一轮回调一次，用于逐轮落盘，
    避免长条件（10 次训练）中途崩溃后全部白跑。
    resume(dict): {"lstm_runs": [...], "pg_runs": [...]} 已完成的轮次，用于续跑。
    governor: 温度限流器，只插入 sleep，不影响结果。
    """
    data = generate_dataset(sim_cfg, mismatch=mismatch, seed=C.SEED)
    G = data["angle"].shape[0]
    train_idx, test_idx = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(train_idx, test_idx)

    lstm_runs = list((resume or {}).get("lstm_runs", []))
    pg_runs = list((resume or {}).get("pg_runs", []))
    if lstm_runs:
        print(f"    续跑：已有 {len(lstm_runs)}/{repeats} 轮", flush=True)
    for r in range(len(lstm_runs), repeats):
        o1 = run_single("lstm", data, train_idx, test_idx, cfg_train, C.SPLIT,
                        seed=C.SEED + 3000 * r, target="direct", include_prior=False,
                        governor=governor)
        o2 = run_single("pg_rlstm", data, train_idx, test_idx, cfg_train, C.SPLIT,
                        seed=C.SEED + 3000 * r, target="residual", include_prior=True,
                        governor=governor)
        lstm_runs.append(o1["metrics"])
        pg_runs.append(o2["metrics"])
        print(f"    run {r + 1}/{repeats}  LSTM={o1['metrics']['rmse']:.4f}"
              f"  PG={o2['metrics']['rmse']:.4f}", flush=True)
        if on_partial is not None:
            on_partial(dict(lstm_runs=lstm_runs, pg_runs=pg_runs))

    s1, s2 = summarize_runs(lstm_runs), summarize_runs(pg_runs)
    gain = (s1["rmse_mean"] - s2["rmse_mean"]) / s1["rmse_mean"] * 100.0
    snr = realized_snr_db(data)
    print(f"  {cond_name}={cond_value}  LSTM={s1['rmse_mean']:.4f}"
          f"  PG-RLSTM={s2['rmse_mean']:.4f}  提升={gain:+.1f}%  实测SNR={snr:.1f} dB",
          flush=True)
    return dict(lstm=s1, pg_rlstm=s2, gain_pct=gain, snr_db=snr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mismatch", type=float, default=C.MISMATCH_DEFAULT)
    ap.add_argument("--no-thermal", action="store_true", help="关闭 GPU 温度限流")
    args = ap.parse_args()

    repeats = C.REPEATS_QUICK if args.quick else C.REPEATS_ROBUSTNESS
    cfg_train = dict(C.TRAIN)
    if args.quick:
        cfg_train["epochs"] = 20
    mismatch = args.mismatch

    # 温度限流器：只插入 sleep，不改变计算与随机数序列，结果逐位一致。
    gov = C.make_governor(enabled=not args.no_thermal, verbose=True)
    if gov is not None:
        print(f"温度限流已启用：目标 {C.THERMAL['target_c']}°C")

    print("=" * 74)
    print(f"实验 04 鲁棒性分析 | 重复 {repeats} 次 | 先验失配 δ={mismatch}")
    print("=" * 74)

    tag = "quick" if args.quick else "full"
    path = C.RESULTS_DIR / f"exp04_robustness_{tag}.json"

    # ---- 断点续跑 ----
    # out 存最终汇总；partial 存"条件 -> {lstm_runs, pg_runs}"的进行中序列，
    # 两者分开落盘，中断后可从已完成的那一轮接着跑。
    partial_path = C.RESULTS_DIR / f"exp04_robustness_{tag}_partial.json"
    out = {}
    if path.exists() and not args.quick:
        try:
            out = json.load(open(path, encoding="utf-8"))
            print(f"[续跑] 已有分组 {list(out.keys())}")
        except Exception as e:
            print(f"[续跑] 读取失败，从头开始：{e}")
            out = {}
    partial = {}
    if partial_path.exists() and not args.quick:
        try:
            partial = json.load(open(partial_path, encoding="utf-8"))
        except Exception:
            partial = {}

    def save():
        for p, obj in ((path, out), (partial_path, partial)):
            tmp = p.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2, ensure_ascii=False)
            tmp.replace(p)

    def make_partial_hook(group, key):
        """把进行中的原始序列写入 partial，供崩溃后续跑。"""
        def hook(d):
            partial.setdefault(group, {})[str(key)] = d
            save()
        return hook

    def run_group(group, label, items, build_sim, seed_tag="3000"):
        """跑完一个扫描维度的所有档位。"""
        print(f"\n[{label}]", flush=True)
        out.setdefault(group, {})
        for val in items:
            if str(val) in out[group]:
                continue
            sim = build_sim(val)
            resume = partial.get(group, {}).get(str(val))
            res = run_condition(label, val, sim, repeats, cfg_train, mismatch,
                                on_partial=make_partial_hook(group, val),
                                resume=resume, governor=gov)
            out[group][str(val)] = res
            partial.get(group, {}).pop(str(val), None)   # 已完成，清掉中间态
            save()
            print(f"  [已落盘] {label}={val}", flush=True)

    # --- 弯曲速率：固定单一频率 ---
    def sim_freq(f):
        sim = copy.deepcopy(C.SIM)
        sim["freq_choices"] = (f,)
        return sim
    run_group("rate", "freq", C.SIM["freq_choices"], sim_freq)

    # --- 漂移幅度：固定 ---
    def sim_drift(d):
        sim = copy.deepcopy(C.SIM)
        sim["drift_range"] = (d, d)
        return sim
    run_group("drift", "drift", (0.5, 1.0, 2.0, 3.0), sim_drift)

    # --- 噪声水平：按实测 SNR 标定档位 ---
    # 旧论文图 5(c) 用 5/10/15/20/25 dB 标注。本实验扫的是 noise_base，
    # 因此档位按实测 SNR 标定到 30/25/19/16/11 dB，图中直接标注实测值。
    def sim_noise(nb):
        sim = copy.deepcopy(C.SIM)
        sim["noise_base_range"] = (nb, nb)
        return sim
    run_group("noise", "noise_base", (0.2, 0.5, 1.2, 1.8, 3.2), sim_noise)

    # --- 训练数据比例 ---
    print("\n[训练数据比例]", flush=True)
    out.setdefault("data_ratio", {})
    for ratio in (0.1, 0.3, 0.5, 0.7):
        if str(ratio) in out["data_ratio"]:
            continue
        split = dict(C.SPLIT)
        split["train_ratio"] = ratio
        data = generate_dataset(C.SIM, mismatch=mismatch, seed=C.SEED)
        G = data["angle"].shape[0]
        tr, te = split_groups(G, ratio, seed=C.SEED)
        verify_no_leakage(tr, te)
        pg_runs = list(partial.get("data_ratio", {}).get(str(ratio), {}).get("pg_runs", []))
        if pg_runs:
            print(f"  ratio={ratio} 续跑：已有 {len(pg_runs)}/{repeats} 轮", flush=True)
        for r in range(len(pg_runs), repeats):
            o = run_single("pg_rlstm", data, tr, te, cfg_train, split,
                           seed=C.SEED + 4000 * r, target="residual", include_prior=True,
                           governor=gov)
            pg_runs.append(o["metrics"])
            partial.setdefault("data_ratio", {})[str(ratio)] = dict(pg_runs=pg_runs)
            save()
            print(f"    run {r + 1}/{repeats}  PG={o['metrics']['rmse']:.4f}",
                  flush=True)
        out["data_ratio"][str(ratio)] = summarize_runs(pg_runs)
        partial.get("data_ratio", {}).pop(str(ratio), None)
        save()
        print(f"  ratio={ratio}  PG-RLSTM={out['data_ratio'][str(ratio)]['rmse_mean']:.4f}"
              f"  [已落盘]", flush=True)

    save()
    print(f"\n结果已保存：{path}")


if __name__ == "__main__":
    main()
