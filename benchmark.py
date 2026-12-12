# -*- coding: utf-8 -*-
"""
基准测试：实测单次训练耗时，用于估算全量实验总时长。

用法
----
    python benchmark.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
from src.data_sim import generate_dataset
from src.dataset import split_groups, verify_no_leakage
from src.train import resolve_device, run_single


def main():
    dev = resolve_device("auto")
    print("=" * 66)
    print(f"基准测试 | device = {dev}")
    try:
        import torch
        print(f"torch {torch.__version__} | CUDA build {torch.version.cuda}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)} "
                  f"({torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)")
    except ImportError:
        print("torch 未安装")
    print("=" * 66)

    print("\n生成数据集...")
    t0 = time.time()
    data = generate_dataset(C.SIM, mismatch=C.MISMATCH_DEFAULT, seed=C.SEED)
    G = data["angle"].shape[0]
    tr, te = split_groups(G, C.SPLIT["train_ratio"], seed=C.SEED)
    verify_no_leakage(tr, te)
    print(f"  {G} 组，耗时 {time.time() - t0:.1f}s")

    cfg = dict(C.TRAIN)
    print(f"\n配置：batch={cfg['batch_size']}  lr={cfg['lr']}  epochs={cfg['epochs']}")

    # 缩短轮数测速，再按比例外推
    cfg_probe = dict(cfg)
    cfg_probe["epochs"] = 10

    print("\n测速（10 轮）...")
    for name, kw in [("lstm", dict(target="direct", include_prior=False)),
                     ("pg_rlstm", dict(target="residual", include_prior=True))]:
        out = run_single(name, data, tr, te, cfg_probe, C.SPLIT, seed=1, **kw)
        per_epoch = out["metrics"]["train_seconds"] / 10
        full = per_epoch * cfg["epochs"]
        print(f"  {name:<12} 10轮 {out['metrics']['train_seconds']:6.1f}s "
              f"→ 每轮 {per_epoch:5.2f}s → {cfg['epochs']}轮约 {full / 60:5.1f} 分钟")

    # 全量估算
    runs = dict(exp01=50, exp02=120, exp03=50, exp04=140)
    print("\n按实测速度估算全量耗时：")
    total = 0.0
    for k, n in runs.items():
        h = n * full / 3600
        total += h
        print(f"  {k}: {n:3d} 次训练 → {h:5.1f} 小时")
    print(f"  合计约 {total:.1f} 小时")

    print("\n建议执行顺序：exp02（核心）→ exp01（主表）→ exp03 → exp04")


if __name__ == "__main__":
    main()
