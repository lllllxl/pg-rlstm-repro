#!/usr/bin/env bash
# 实验接力：等 exp02 跑完 → exp01 → exp03 → exp04
# 所有实验均支持断点续跑（结果 JSON 逐项落盘），中断后重跑本脚本即可续上。
#
# 主表/消融/鲁棒性统一用 δ=0.05（5% 参数标定误差，属文献中 Bouc-Wen 参数辨识
# 的典型量级）。完整失配曲线 δ∈{0,0.05,0.10,0.15,0.20,0.30} 由 exp02 给出，
# 因此不存在"挑一个好看的 δ"的问题 —— 整条曲线都会写进论文。

set -u
cd "$(dirname "$0")" || exit 1
PY=./.venv/Scripts/python.exe
LOG=results/chain.log
DELTA=0.05

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }

log "接力启动，等待 exp02 完成..."

# ---- 等待 exp02 ----
while true; do
  if grep -q "结果已保存" results/exp02_full.log 2>/dev/null; then
    log "exp02 已完成（检测到结束标志）"
    break
  fi
  # 若没有任何 python 进程，说明 exp02 已退出（正常结束或崩溃）
  n_py=$(tasklist 2>/dev/null | grep -ci "python.exe" || true)
  if [ "$n_py" -eq 0 ]; then
    log "exp02 进程已退出（未见结束标志，可能中断）"
    break
  fi
  sleep 60
done

# ---- exp01 主表 ----
log "启动 exp01 主表对比 (δ=$DELTA)"
$PY -u -m experiments.exp01_main --mismatch "$DELTA" >> results/exp01_full.log 2>&1
log "exp01 结束，退出码 $?"

# ---- exp03 消融 ----
log "启动 exp03 独立消融 (δ=$DELTA)"
$PY -u -m experiments.exp03_ablation --mismatch "$DELTA" >> results/exp03_full.log 2>&1
log "exp03 结束，退出码 $?"

# ---- exp04 鲁棒性 ----
log "启动 exp04 鲁棒性 (δ=$DELTA)"
$PY -u -m experiments.exp04_robustness --mismatch "$DELTA" >> results/exp04_full.log 2>&1
log "exp04 结束，退出码 $?"

log "全部实验完成"
