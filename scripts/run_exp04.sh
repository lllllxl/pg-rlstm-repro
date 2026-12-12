#!/usr/bin/env bash
# exp04 单独续跑（带温度限流 80°C / 硬上限 84°C）
set -u
cd "$(dirname "$0")" || exit 1
PY=./.venv/Scripts/python.exe
LOG=results/chain.log
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
log "=== exp04 续跑启动（限流 80°C）==="
$PY -u -m experiments.exp04_robustness --mismatch 0.05 >> results/exp04_full.log 2>&1
log "exp04 结束，退出码 $?"
log "全部实验完成"
