# -*- coding: utf-8 -*-
"""审稿大修补充实验：单作业执行器。

每个作业只负责一个「数据集 × 模型 × 种子方案」组合，结果写入
``results/rev/<job>.json``，逐轮原子落盘，可随时中断后续跑。

之所以拆成单作业，是为了能多进程并行 —— 单个训练进程 GPU 利用率仅约 15%
（模型小、受核函数启动开销限制），并行 4~5 个进程可近似线性提速。

运行
----
    python -m experiments.exp08_revision_jobs --job ext01_pg
    python -m experiments.exp08_revision_jobs --list
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.data_sim import generate_dataset, generate_structural_mismatch_dataset
from src.dataset import split_groups, verify_no_leakage
from src.train import run_single

REV_DIR = C.RESULTS_DIR / "rev"
REV_DIR.mkdir(parents=True, exist_ok=True)

# 种子方案：与已有实验保持一致，保证可以配对比较
SEED_SCHEMES = {
    "exp01": lambda r: C.SEED + 1000 * r,   # exp01 主表
    "exp03": lambda r: C.SEED + 2000 * r,   # exp03 消融
    "s3000": lambda r: C.SEED + 3000 * r,   # exp04 鲁棒性
    "s6000": lambda r: C.SEED + 6000 * r,   # 结构失配
    "s7000": lambda r: C.SEED + 7000 * r,   # 敏感性
    "s9000": lambda r: C.SEED + 9000 * r,   # 鲁棒性独立确认（与 exp04 不重叠）
}

DIRECT_NOPRIOR = dict(target="direct", include_prior=False)
DIRECT_PRIOR = dict(target="direct", include_prior=True)
RESIDUAL_PRIOR = dict(target="residual", include_prior=True)
DIRECT_DUMMY = dict(target="direct", include_prior=True, dummy_prior=True)

SENS_LEVELS = (0.05, 0.15, 0.30)
STRUCT_LEVELS = (0.00, 0.10, 0.20, 0.30)


def _wide_sim():
    s = copy.deepcopy(C.SIM)
    s.update(alpha_range=(0.2, 0.8), beta_range=(0.03, 0.35),
             gamma_range=(0.03, 0.30), A_range=(0.6, 1.4))
    return s


def _triangle_sim():
    s = copy.deepcopy(C.SIM)
    s["waveform"] = "triangle"
    return s


def _noisy_sim():
    s = copy.deepcopy(C.SIM)
    s["noise_base_range"] = (3.2, 3.2)
    return s


def build_jobs():
    jobs = {}

    def add(name, **spec):
        spec.setdefault("kind", "sim")
        # 注意：论文主实验（exp01 / exp03 / exp04）全部在 δ = 0.05 下运行
        # （见 results/exp01_full.log、exp04_full.log），因此扩展与对照作业必须
        # 沿用 δ = 0.05，否则与已有结果不可比。
        spec.setdefault("delta", 0.05)
        spec.setdefault("epochs", 200)
        spec.setdefault("start", 0)
        spec.setdefault("channel", None)
        spec.setdefault("sim", None)
        jobs[name] = spec

    # ---- A. 信息量匹配对照（δ=0.05，种子沿用 exp03，可与 no_residual 配对）----
    # 主表与消融不再扩展：现有 n=10 的配对效应量 dz≈5.8–8.0、功效≈1.0000，
    # 残差形式在 ±2% 等价界下已通过 TOST，因此无需为提高功效再补跑。
    add("ctrl_lowpass", model="lstm", kw=DIRECT_PRIOR, seeds="exp03", n=6, channel="lowpass")
    add("ctrl_shuffle", model="lstm", kw=DIRECT_PRIOR, seeds="exp03", n=6, channel="shuffle")

    # ---- B. 鲁棒性确认性重跑（最高噪声档 noise_base=3.2，全新种子，独立重复）----
    add("rob_lstm", model="lstm", kw=DIRECT_NOPRIOR, seeds="s9000", n=4, sim=_noisy_sim())
    add("rob_pg", model="pg_rlstm", kw=RESIDUAL_PRIOR, seeds="s9000", n=4, sim=_noisy_sim())

    # ---- E. 结构失配（Preisach 真值 + Bouc-Wen 先验，40 轮预算）----
    add("struct_lstm", kind="struct", delta=0.0, model="lstm", kw=DIRECT_NOPRIOR,
        seeds="s6000", n=4, epochs=40)
    for d in STRUCT_LEVELS:
        add(f"struct_pg_{int(round(d * 100)):03d}", kind="struct", delta=d,
            model="pg_rlstm", kw=RESIDUAL_PRIOR, seeds="s6000", n=4, epochs=40)

    # ---- F. 阈值敏感性（40 轮预算，含同预算参考组）----
    for tag, sim in (("ref", None), ("wide", _wide_sim()), ("tri", _triangle_sim())):
        add(f"{tag}_lstm", model="lstm", kw=DIRECT_NOPRIOR, seeds="s7000", n=4,
            epochs=40, delta=0.05, sim=sim)
        for d in SENS_LEVELS:
            add(f"{tag}_pg_{int(round(d * 100)):03d}", model="pg_rlstm", kw=RESIDUAL_PRIOR,
                seeds="s7000", n=4, epochs=40, delta=d, sim=sim)

    return jobs


JOBS = build_jobs()


def causal_lowpass(z, alpha=0.10):
    """因果一阶低通：作为「信息量相当但无物理意义」的对照通道。"""
    out = np.empty_like(z)
    out[:, 0] = z[:, 0]
    for t in range(1, z.shape[1]):
        out[:, t] = (1 - alpha) * out[:, t - 1] + alpha * z[:, t]
    return out


def apply_channel(data, channel):
    """把先验通道替换成对照信号（就地修改副本）。"""
    d = copy.deepcopy(data)
    if channel == "lowpass":
        d["y_prior"] = causal_lowpass(data["z"]).astype(np.float64)
    elif channel == "shuffle":
        rng = np.random.default_rng(C.SEED + 77)
        perm = rng.permutation(data["angle"].shape[0])
        d["y_prior"] = data["y_prior"][perm]
    else:
        raise ValueError(f"未知对照通道：{channel}")
    return d


def atomic_dump(path, obj):
    tmp = Path(path).with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def load(path):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


def is_done(name):
    spec = JOBS[name]
    prev = load(REV_DIR / f"{name}.json")
    return bool(prev) and len(prev.get("runs", [])) >= spec["n"]


def run_job(name, gov):
    spec = JOBS[name]
    path = REV_DIR / f"{name}.json"

    prev = load(path) or {}
    runs = list(prev.get("runs", []))

    sim = spec["sim"] if spec["sim"] is not None else C.SIM
    if spec["kind"] == "struct":
        data = generate_structural_mismatch_dataset(sim, mismatch=spec["delta"], seed=C.SEED)
    else:
        data = generate_dataset(sim, mismatch=spec["delta"], seed=C.SEED)
    if spec["channel"]:
        data = apply_channel(data, spec["channel"])

    G = data["angle"].shape[0]
    tr, te = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(tr, te)

    cfg = dict(C.TRAIN)
    cfg["epochs"] = spec["epochs"]

    meta = dict(
        job=name, model=spec["model"], kw={k: v for k, v in spec["kw"].items()},
        delta=spec["delta"], epochs=spec["epochs"], seeds=spec["seeds"],
        start=spec["start"], n=spec["n"], channel=spec["channel"],
        kind=spec["kind"], n_groups=int(G),
        sim_overrides=({k: v for k, v in sim.items() if C.SIM.get(k) != v}
                       if spec["sim"] is not None else {}),
    )

    seed_fn = SEED_SCHEMES[spec["seeds"]]
    for i in range(len(runs), spec["n"]):
        r = spec["start"] + i
        o = run_single(spec["model"], data, tr, te, cfg, C.SPLIT, seed_fn(r),
                       governor=gov, **spec["kw"])
        runs.append(o["metrics"])
        atomic_dump(path, dict(meta=meta, runs=runs))
        print(f"  [{name}] run {i + 1}/{spec['n']} (seed_idx={r}) "
              f"RMSE={o['metrics']['rmse']:.4f} MAE={o['metrics']['mae']:.4f} "
              f"({o['metrics']['train_seconds']:.0f}s)", flush=True)

    print(f"[done] {name} -> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-thermal", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, v in JOBS.items():
            print(f"{k:<20} model={v['model']:<16} delta={v['delta']:<5} "
                  f"epochs={v['epochs']:<4} n={v['n']:<3} start={v['start']} "
                  f"done={is_done(k)}")
        return

    if not args.job or args.job not in JOBS:
        raise SystemExit("需要 --job，且必须是 --list 中列出的作业名")

    t0 = time.time()
    gov = C.make_governor(enabled=not args.no_thermal, verbose=False)
    run_job(args.job, gov)
    print(f"[{args.job}] 总耗时 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
