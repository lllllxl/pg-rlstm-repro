# -*- coding: utf-8 -*-
"""
实验 09：公开 FSR 数据集上的信息匹配对照（回应第二轮审稿 Major 1）。

动机
----
审稿人指出：表 8 中 dimension-matched LSTM 相对普通 LSTM 改善 9.0%，而主仿真基准中
同一对照仅改善 0.8%，意味着真实数据上约五分之一的增益可归因于"多一个输入通道"本身。
要求在公开数据集上补做 low-pass 与 group-shuffled 两项信息匹配对照，或解释该 9.0% 的来源。

做法
----
复用 exp05 的样本划分、先验辨识、训练配置与随机种子序列（配对比较），
仅把先验通道替换为对照信号：
    ctrl_lowpass  : 因果一阶低通滤波的传感器读数（干净但无物理意义）
    ctrl_shuffle  : 真实 Bouc-Wen 先验，但跨样本（specimen）打乱（保持边缘分布，失去对应关系）

两者都用 direct target（与 exp05 的 dim_matched_lstm 一致），使比较口径统一。

用法
----
    python -m experiments.exp09_real_controls
    python -m experiments.exp09_real_controls --quick
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from experiments.exp05_real_data import (
    N_SPECIMEN, WINDOW, build_real_data, load_fsr,
)
from src.dataset import build_windows
from src.evaluate import compute_metrics, summarize_runs, wilcoxon_test
from src.models import build_model
from src.train import reconstruct_angle, resolve_device, set_seed, train_model


def causal_lowpass(z, alpha=0.10):
    """因果一阶低通：信息量相当但无物理意义的对照通道（与 exp08 同口径）。"""
    out = np.empty_like(z)
    out[:, 0] = z[:, 0]
    for t in range(1, z.shape[1]):
        out[:, t] = (1 - alpha) * out[:, t - 1] + alpha * z[:, t]
    return out


def apply_channel(data, channel):
    """把先验通道替换成对照信号（返回副本）。

    注意：在 FSR 数据集上，标称力序列对全部 256 行完全相同（数据集只提供
    一条力曲线，逐样本复制）。因此「跨样本打乱」无法破坏先验与被预测目标
    之间的对应关系（实测打乱后先验与真值相关性仍为 0.9421，与原始 0.9415
    几乎一致），该对照在此数据集上无效。

    改用「时间打乱」：在每条序列内部打乱时间顺序，保持先验的边缘分布不变
    （逐行排序后完全一致），但切断先验与当前时刻目标之间的对应关系
    （实测相关性降至 -0.0085）。
    """
    d = copy.deepcopy(data)
    if channel == "lowpass":
        d["y_prior"] = causal_lowpass(data["z"]).astype(np.float64)
    elif channel == "shuffle":
        rng = np.random.default_rng(C.SEED + 77)
        yp = data["y_prior"].copy()
        for i in range(yp.shape[0]):
            yp[i] = yp[i][rng.permutation(yp.shape[1])]
        d["y_prior"] = yp
    else:
        raise ValueError(f"未知对照通道：{channel}")
    return d


def run_config(name, data, train_idx, test_idx, cfg, device, repeats,
               direct=True, include_prior=True, dummy_prior=False):
    """训练一个配置，返回每次运行的指标列表。

    direct=True 时用 direct target，与 exp05 的 dim_matched_lstm / lstm 口径一致。
    include_prior / dummy_prior 与 exp05 的 build_windows 参数一一对应。
    """
    target = "direct" if direct else "residual"
    Xtr, ytr, _, _, _ = build_windows(data, train_idx, WINDOW, target,
                                      include_prior, dummy_prior)
    Xte, yte, pte_, thte_, _ = build_windows(data, test_idx, WINDOW, target,
                                             include_prior, dummy_prior)
    xm, xs = Xtr.mean(), Xtr.std() + 1e-8
    ym, ys = ytr.mean(), ytr.std() + 1e-8
    Xtr_t = torch.from_numpy((Xtr - xm) / xs).float().to(device)
    ytr_t = torch.from_numpy((ytr - ym) / ys).float().unsqueeze(1).to(device)
    Xte_t = torch.from_numpy((Xte - xm) / xs).float().to(device)
    yte_t = torch.from_numpy((yte - ym) / ys).float().unsqueeze(1).to(device)

    runs = []
    print(f"\n[{name}]")
    for r in range(repeats):
        set_seed(C.SEED + 5000 * r)      # 与 exp05 完全相同的种子序列 → 配对
        model = build_model("lstm", Xtr.shape[2], cfg, WINDOW).to(device)
        train_model(model, Xtr_t, ytr_t, Xte_t, yte_t, cfg, device)
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, Xte_t.shape[0], 8192):
                outs.append(model(Xte_t[i:i + 8192]).cpu().numpy().ravel())
        pred = reconstruct_angle(np.concatenate(outs), (ym, ys), pte_, target)
        m = compute_metrics(thte_, pred)
        runs.append(m)
        print(f"  run {r + 1}/{repeats}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}")
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", default=None,
                    help="只跑指定配置（逗号分隔），其余沿用已有结果文件")
    args = ap.parse_args()

    seqs = load_fsr()

    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(N_SPECIMEN)
    n_tr = int(round(N_SPECIMEN * 0.7))
    train_spec, test_spec = np.sort(perm[:n_tr]), np.sort(perm[n_tr:])
    print(f"样本划分：训练 {list(map(int, train_spec))} / 测试 {list(map(int, test_spec))}")

    data, spec_ids, _ = build_real_data(seqs, train_spec, seed=C.SEED)
    is_train = np.isin(spec_ids, train_spec)
    train_idx, test_idx = np.where(is_train)[0], np.where(~is_train)[0]

    repeats = C.REPEATS_QUICK if args.quick else C.REPEATS
    cfg = dict(C.TRAIN)
    cfg["batch_size"] = 128
    cfg["epochs"] = 60 if args.quick else 300
    cfg["lr"] = 2e-3
    if args.device:
        cfg["device"] = args.device
    device = resolve_device(cfg["device"])

    raw, results = {}, {}
    tag = "quick" if args.quick else "full"
    raw_path = C.RESULTS_DIR / f"exp09_real_controls_{tag}_raw.json"
    prev_raw = {}
    if raw_path.exists():
        try:
            prev_raw = json.load(open(raw_path, encoding="utf-8"))
        except Exception:
            prev_raw = {}
    only = set(args.only.split(",")) if args.only else None

    # 参照组：同种子、同口径重跑，保证与表 8 现有数值可直接比较
    specs = [
        # (name, channel, include_prior, dummy_prior)
        ("lstm_ref", None, False, False),            # 与 exp05 的 lstm 一致
        ("dim_matched_ref", None, True, True),       # 全零通道，与 exp05 一致
        ("ctrl_lowpass", "lowpass", True, False),    # 低通通道（干净但无物理）
        ("ctrl_shuffle", "shuffle", True, False),    # 时间打乱先验（无对应关系）
    ]
    for name, ch, inc, dum in specs:
        if only and name not in only and name in prev_raw:
            raw[name] = prev_raw[name]
            results[name] = summarize_runs(prev_raw[name])
            print(f"\n[{name}] 沿用已有结果（{len(prev_raw[name])} 次运行）")
            continue
        d = data if ch is None else apply_channel(data, ch)
        runs = run_config(name, d, train_idx, test_idx, cfg, device, repeats,
                          direct=True, include_prior=inc, dummy_prior=dum)
        raw[name] = runs
        results[name] = summarize_runs(runs)

    # 汇总
    print("\n" + "=" * 74)
    print(f"{'方法':<20}{'RMSE':>22}{'MAE':>20}")
    print("-" * 74)
    for k, s in results.items():
        print(f"{k:<20}{s['rmse_mean']:>14.4f} ±{s['rmse_std']:<6.4f}"
              f"{s['mae_mean']:>12.4f}")

    l = results["lstm_ref"]["rmse_mean"]
    for k in ("dim_matched_ref", "ctrl_lowpass", "ctrl_shuffle"):
        v = results[k]["rmse_mean"]
        print(f"{k:<20} 相对 LSTM：{(l - v) / l * 100:+.1f}%")

    stats = {}
    for k in ("dim_matched_ref", "ctrl_lowpass", "ctrl_shuffle"):
        stats[k] = dict(
            vs_lstm=wilcoxon_test([m["rmse"] for m in raw["lstm_ref"]],
                                  [m["rmse"] for m in raw[k]]),
            vs_dim=wilcoxon_test([m["rmse"] for m in raw["dim_matched_ref"]],
                                 [m["rmse"] for m in raw[k]]),
        )
        print(f"Wilcoxon {k}: vs LSTM p={stats[k]['vs_lstm']:.4f}  "
              f"vs dim-matched p={stats[k]['vs_dim']:.4f}")

    tag = "quick" if args.quick else "full"
    out = C.RESULTS_DIR / f"exp09_real_controls_{tag}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dict(results=results, wilcoxon=stats,
                       train_spec=list(map(int, train_spec)),
                       test_spec=list(map(int, test_spec))),
                  f, indent=2, ensure_ascii=False)
    with open(C.RESULTS_DIR / f"exp09_real_controls_{tag}_raw.json", "w",
              encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存：{out}")


if __name__ == "__main__":
    main()
