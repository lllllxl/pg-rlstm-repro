#!/usr/bin/env bash
# 实验监视器：每 2 分钟巡检一次
#   1. 各实验日志中是否出现异常关键字（Traceback / Error / OOM / nan）
#   2. python 进程是否意外消失（链路中断）
#   3. GPU 温度 / 显存 / 利用率
#   4. 接力脚本 chain.log 的阶段推进
# 异常写入 results/monitor_alert.log（去重，只记新增），状态写入 results/monitor.log
set -u
cd "$(dirname "$0")" || exit 1

LOG=results/monitor.log
ALERT=results/monitor_alert.log
STATE=results/.monitor_state
INTERVAL=${INTERVAL:-120}

LOGS="results/exp02_full.log results/exp01_full.log results/exp03_full.log results/exp04_full.log results/exp05_full.log"
PAT='Traceback|Error|error:|RuntimeError|out of memory|CUDA error|AssertionError|ValueError|KeyError|FileNotFound|ModuleNotFound|nan|NaN|Inf'

ts() { date '+%m-%d %H:%M:%S'; }
say() { echo "[$(ts)] $*" >> "$LOG"; }
alrt() { echo "[$(ts)] $*" | tee -a "$ALERT" >> "$LOG"; }

touch "$STATE" "$ALERT"
say "监视器启动，间隔 ${INTERVAL}s"

while true; do
  # ---- 1. 异常关键字（去重） ----
  for f in $LOGS; do
    [ -f "$f" ] || continue
    n=$(grep -cE "$PAT" "$f" 2>/dev/null || echo 0)
    n=${n//$'\r'/}
    key="$f"
    prev=$(grep -F "$key " "$STATE" 2>/dev/null | tail -1 | awk '{print $NF}')
    prev=${prev:-0}
    if [ "$n" -gt "$prev" ] 2>/dev/null; then
      alrt "异常新增 $f : $prev -> $n 条"
      grep -nE "$PAT" "$f" | tail -n $((n - prev)) | while IFS= read -r line; do
        echo "        $line" >> "$ALERT"
      done
      # 更新计数
      grep -vF "$key " "$STATE" > "$STATE.tmp" 2>/dev/null || true
      echo "$key $n" >> "$STATE.tmp"
      mv "$STATE.tmp" "$STATE"
    fi
  done

  # ---- 2. 进程与 GPU ----
  n_py=$(tasklist 2>/dev/null | grep -ci "python.exe" || true)
  n_py=${n_py//$'\r'/}
  gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader,nounits 2>/dev/null | tr -d '\r')
  temp=$(echo "$gpu" | awk -F', *' '{print $4}')
  util=$(echo "$gpu" | awk -F', *' '{print $1}')

  # 判定当前阶段
  stage=$(tail -1 results/chain.log 2>/dev/null | tr -d '\r')
  last=$(for f in results/exp02_full.log results/exp01_full.log results/exp03_full.log results/exp04_full.log; do
           [ -f "$f" ] && echo "$(basename "$f"):$(tail -1 "$f" | tr -d '\r' | cut -c1-70)"
         done | tr '\n' '|')

  say "py=$n_py gpu_util=${util}% mem=${gpu} T=${temp}C | $stage | $last"

  # ---- 3. 温度告警 ----
  if [ -n "${temp:-}" ] && [ "$temp" -ge 93 ] 2>/dev/null; then
    alrt "GPU 温度过高 ${temp}C（>93），建议暂停降温"
  fi

  # ---- 4. 链路停滞检测 ----
  if grep -q "全部实验完成" results/chain.log 2>/dev/null; then
    say "链路已全部完成，监视器退出"
    break
  fi
  if [ "$n_py" -eq 0 ] && ! grep -q "全部实验完成" results/chain.log 2>/dev/null; then
    alrt "无 python 进程但链路未完成 —— 实验可能中断，需人工介入"
  fi

  sleep "$INTERVAL"
done
