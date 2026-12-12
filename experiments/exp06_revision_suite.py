# -*- coding: utf-8 -*-
"""审稿大修补充实验套件（可断点续跑）。

包含：
  main        主比较扩展到 n=20；新增 δ=0.05 的 no-residual 独立重跑
  controls    低通滤波通道、组间打乱先验通道对照
  structural  Preisach 真值 + Bouc-Wen 先验的结构失配实验
  sensitivity 参数范围与激励波形敏感性
  robustness  最高噪声条件的 n=10 确认性重跑

所有结果逐轮原子落盘；中断后再次运行会从已完成轮次继续。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from src.data_sim import generate_dataset, generate_structural_mismatch_dataset
from src.dataset import split_groups, verify_no_leakage
from src.evaluate import summarize_runs
from src.train import run_single

RESULTS = C.RESULTS_DIR


def atomic_dump(path, obj):
    tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def load(path, default):
    p = Path(path)
    if not p.exists():
        return copy.deepcopy(default)
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return copy.deepcopy(default)


def split(data):
    G = data["angle"].shape[0]
    tr, te = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(tr, te)
    return tr, te


def run_series(raw, key, repeats, runner, seed_fn):
    runs = list(raw.get(key, []))
    for r in range(len(runs), repeats):
        o = runner(r, seed_fn(r))
        runs.append(o["metrics"])
        raw[key] = runs
        print(f"  [{key}] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)
        yield raw
    return runs


def section_main(gov, repeats_main=20):
    path = RESULTS / "revision_main_raw.json"
    raw = load(path, {})
    data = generate_dataset(C.SIM, mismatch=0.05, seed=C.SEED)
    tr, te = split(data)
    cfg = dict(C.TRAIN)

    specs = {
        "lstm": lambda r, seed: run_single("lstm", data, tr, te, cfg, C.SPLIT, seed,
                                           target="direct", include_prior=False, governor=gov),
        "pg_rlstm": lambda r, seed: run_single("pg_rlstm", data, tr, te, cfg, C.SPLIT, seed,
                                               target="residual", include_prior=True, governor=gov),
        "no_residual": lambda r, seed: run_single("lstm", data, tr, te, cfg, C.SPLIT, seed,
                                                  target="direct", include_prior=True, governor=gov),
    }
    for key, runner in specs.items():
        runs = list(raw.get(key, []))
        for r in range(len(runs), repeats_main):
            o = runner(r, C.SEED + 1000 * r)
            runs.append(o["metrics"])
            raw[key] = runs
            atomic_dump(path, raw)
            print(f"  [{key}] run {r + 1}/{repeats_main} RMSE={o['metrics']['rmse']:.4f}", flush=True)
    atomic_dump(path, raw)
    print(f"[main] saved {path}", flush=True)


def causal_lowpass(z, alpha=0.10):
    out = np.empty_like(z)
    out[:, 0] = z[:, 0]
    for t in range(1, z.shape[1]):
        out[:, t] = (1 - alpha) * out[:, t - 1] + alpha * z[:, t]
    return out


def section_controls(gov, repeats=10):
    path = RESULTS / "revision_controls_raw.json"
    raw = load(path, {})
    base = generate_dataset(C.SIM, mismatch=0.05, seed=C.SEED)
    tr, te = split(base)
    cfg = dict(C.TRAIN)

    low = copy.deepcopy(base)
    low["y_prior"] = causal_lowpass(base["z"]).astype(np.float64)
    rng = np.random.default_rng(C.SEED + 77)
    perm = rng.permutation(base["angle"].shape[0])
    shuffled = copy.deepcopy(base)
    shuffled["y_prior"] = base["y_prior"][perm]

    specs = {
        "lowpass_control": (low, "lstm", dict(target="direct", include_prior=True)),
        "shuffled_prior_control": (shuffled, "lstm", dict(target="direct", include_prior=True)),
    }
    for key, (data, model, kw) in specs.items():
        runs = list(raw.get(key, []))
        for r in range(len(runs), repeats):
            o = run_single(model, data, tr, te, cfg, C.SPLIT, C.SEED + 1000 * r,
                           governor=gov, **kw)
            runs.append(o["metrics"])
            raw[key] = runs
            atomic_dump(path, raw)
            print(f"  [{key}] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)
    atomic_dump(path, raw)
    print(f"[controls] saved {path}", flush=True)


def section_structural(gov, repeats=5, epochs=40):
    path = RESULTS / "revision_structural_raw.json"
    raw = load(path, {})
    cfg = dict(C.TRAIN)
    cfg["epochs"] = epochs
    levels = (0.0, 0.10, 0.20, 0.30)

    data0 = generate_structural_mismatch_dataset(C.SIM, mismatch=0.0, seed=C.SEED)
    tr, te = split(data0)
    runs = list(raw.get("lstm", []))
    for r in range(len(runs), repeats):
        o = run_single("lstm", data0, tr, te, cfg, C.SPLIT, C.SEED + 6000 * r,
                       target="direct", include_prior=False, governor=gov)
        runs.append(o["metrics"])
        raw["lstm"] = runs
        atomic_dump(path, raw)
        print(f"  [structural lstm] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)

    for delta in levels:
        key = f"pg_{delta:.2f}"
        data = generate_structural_mismatch_dataset(C.SIM, mismatch=delta, seed=C.SEED)
        runs = list(raw.get(key, []))
        for r in range(len(runs), repeats):
            o = run_single("pg_rlstm", data, tr, te, cfg, C.SPLIT, C.SEED + 6000 * r,
                           target="residual", include_prior=True, governor=gov)
            runs.append(o["metrics"])
            raw[key] = runs
            atomic_dump(path, raw)
            print(f"  [structural {key}] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)
    atomic_dump(path, raw)
    print(f"[structural] saved {path}", flush=True)


def section_sensitivity(gov, repeats=5, epochs=40):
    path = RESULTS / "revision_sensitivity_raw.json"
    raw = load(path, {})
    cfg = dict(C.TRAIN)
    cfg["epochs"] = epochs
    levels = (0.05, 0.15, 0.30)

    settings = {}
    wide = copy.deepcopy(C.SIM)
    wide.update(alpha_range=(0.2, 0.8), beta_range=(0.03, 0.35),
                gamma_range=(0.03, 0.30), A_range=(0.6, 1.4))
    settings["wide_parameters"] = wide
    tri = copy.deepcopy(C.SIM)
    tri["waveform"] = "triangle"
    settings["triangle_excitation"] = tri

    for name, sim in settings.items():
        base = generate_dataset(sim, mismatch=0.05, seed=C.SEED)
        tr, te = split(base)
        runs = list(raw.get(f"{name}_lstm", []))
        for r in range(len(runs), repeats):
            o = run_single("lstm", base, tr, te, cfg, C.SPLIT, C.SEED + 7000 * r,
                           target="direct", include_prior=False, governor=gov)
            runs.append(o["metrics"])
            raw[f"{name}_lstm"] = runs
            atomic_dump(path, raw)
            print(f"  [{name} lstm] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)
        for delta in levels:
            key = f"{name}_pg_{delta:.2f}"
            data = generate_dataset(sim, mismatch=delta, seed=C.SEED)
            runs = list(raw.get(key, []))
            for r in range(len(runs), repeats):
                o = run_single("pg_rlstm", data, tr, te, cfg, C.SPLIT, C.SEED + 7000 * r,
                               target="residual", include_prior=True, governor=gov)
                runs.append(o["metrics"])
                raw[key] = runs
                atomic_dump(path, raw)
                print(f"  [{key}] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)
    atomic_dump(path, raw)
    print(f"[sensitivity] saved {path}", flush=True)


def section_robustness(gov, repeats=10):
    """最高噪声条件独立确认性重跑（n=10）。"""
    path = RESULTS / "revision_robustness_confirmatory_raw.json"
    raw = load(path, {})
    sim = copy.deepcopy(C.SIM)
    sim["noise_base_range"] = (3.2, 3.2)
    data = generate_dataset(sim, mismatch=C.MISMATCH_DEFAULT, seed=C.SEED)
    tr, te = split(data)
    cfg = dict(C.TRAIN)
    for key, model, kw in [
        ("noise3.2_lstm", "lstm", dict(target="direct", include_prior=False)),
        ("noise3.2_pg_rlstm", "pg_rlstm", dict(target="residual", include_prior=True)),
    ]:
        runs = list(raw.get(key, []))
        for r in range(len(runs), repeats):
            o = run_single(model, data, tr, te, cfg, C.SPLIT, C.SEED + 3000 * r,
                           governor=gov, **kw)
            runs.append(o["metrics"])
            raw[key] = runs
            atomic_dump(path, raw)
            print(f"  [{key}] run {r + 1}/{repeats} RMSE={o['metrics']['rmse']:.4f}", flush=True)
    atomic_dump(path, raw)
    print(f"[robustness] saved {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all",
                    choices=["all", "main", "controls", "structural", "sensitivity", "robustness"])
    ap.add_argument("--no-thermal", action="store_true")
    args = ap.parse_args()
    gov = C.make_governor(enabled=not args.no_thermal, verbose=True)
    sections = {
        "main": section_main, "controls": section_controls,
        "structural": section_structural, "sensitivity": section_sensitivity,
        "robustness": section_robustness,
    }
    order = list(sections) if args.section == "all" else [args.section]
    for name in order:
        print("\n" + "=" * 78)
        print(f"[revision suite] {name}")
        print("=" * 78, flush=True)
        sections[name](gov)


if __name__ == "__main__":
    main()
