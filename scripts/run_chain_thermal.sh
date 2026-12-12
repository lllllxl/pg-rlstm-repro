#!/usr/bin/env bash
# 接力链（带 GPU 温度限流）：exp03 续跑 → exp04
# exp01/exp02 已完成，本脚本只跑剩余两个。
# 限流只插入 sleep，不改变计算与随机数序列，结果与无限流时逐位一致；
# 休眠时间不计入 train_seconds。
set -u
cd "$(dirname "$0")" || exit 1
PY=./.venv/Scripts/python.exe
LOG=results/chain.log
DELTA=0.05

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "=== 带温度限流的接力链启动（续跑 exp03 → exp04）==="

log "启动 exp03 独立消融 (δ=$DELTA, 限流)"
$PY -u -m experiments.exp03_ablation --mismatch "$DELTA" >> results/exp03_full.log 2>&1
log "exp03 结束，退出码 $?"

log "启动 exp04 鲁棒性 (δ=$DELTA, 限流)"
$PY -u -m experiments.exp04_robustness --mismatch "$DELTA" >> results/exp04_full.log 2>&1
log "exp04 结束，退出码 $?"

log "全部实验完成"
