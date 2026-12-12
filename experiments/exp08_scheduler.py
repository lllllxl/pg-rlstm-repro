# -*- coding: utf-8 -*-
"""并行调度 exp08 的全部补充实验作业。

用法
----
    python -m experiments.exp08_scheduler --workers 4
    python -m experiments.exp08_scheduler --workers 4 --only ext01,ext03

特点
------
* 每个作业是独立子进程，独立日志、独立落盘，互不影响。
* 已完成的作业自动跳过，可反复执行以续跑。
* 按预估耗时从长到短排队，避免长作业拖尾。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from experiments.exp08_revision_jobs import JOBS, REV_DIR, is_done

LOG_DIR = REV_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEC_PER_200EPOCH_RUN = 310.0


def estimate(name):
    s = JOBS[name]
    return s["n"] * (s["epochs"] / 200.0) * SEC_PER_200EPOCH_RUN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="逗号分隔的作业名前缀过滤")
    ap.add_argument("--no-thermal", action="store_true")
    args = ap.parse_args()

    prefixes = [p for p in args.only.split(",") if p]
    names = [n for n in JOBS if not prefixes or any(n.startswith(p) for p in prefixes)]
    pending = [n for n in names if not is_done(n)]
    pending.sort(key=estimate, reverse=True)

    total_cost = sum(estimate(n) for n in pending)
    print(f"作业总数 {len(names)}，待跑 {len(pending)}，"
          f"预估串行耗时 {total_cost / 3600:.2f} h，"
          f"{args.workers} 并行约 {total_cost / 3600 / args.workers:.2f} h", flush=True)
    for n in pending:
        print(f"  - {n:<20} 预估 {estimate(n) / 60:.1f} min", flush=True)

    running = {}          # name -> (proc, log_handle, t0)
    done, failed = [], []
    queue = list(pending)
    t_start = time.time()

    while queue or running:
        while queue and len(running) < args.workers:
            name = queue.pop(0)
            cmd = [sys.executable, "-m", "experiments.exp08_revision_jobs", "--job", name]
            if args.no_thermal:
                cmd.append("--no-thermal")
            fh = open(LOG_DIR / f"{name}.log", "a", encoding="utf-8")
            fh.write(f"\n===== start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=str(C.ROOT), stdout=fh,
                                    stderr=subprocess.STDOUT)
            running[name] = (proc, fh, time.time())
            print(f"[start] {name}  (运行中 {len(running)})", flush=True)

        time.sleep(5)
        for name in list(running):
            proc, fh, t0 = running[name]
            if proc.poll() is None:
                continue
            fh.write(f"===== exit {proc.returncode} "
                     f"({time.time() - t0:.0f}s) =====\n")
            fh.close()
            del running[name]
            if proc.returncode == 0 and is_done(name):
                done.append(name)
                print(f"[done ] {name}  用时 {time.time() - t0:.0f}s  "
                      f"(已完成 {len(done)}/{len(pending)}, "
                      f"已过 {(time.time() - t_start) / 60:.1f} min)", flush=True)
            else:
                failed.append(name)
                print(f"[FAIL ] {name}  exit={proc.returncode}  "
                      f"见 {LOG_DIR / (name + '.log')}", flush=True)

    print("\n" + "=" * 70)
    print(f"全部结束：成功 {len(done)}，失败 {len(failed)}，"
          f"总用时 {(time.time() - t_start) / 60:.1f} min")
    if failed:
        print("失败作业：" + ", ".join(failed))
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
