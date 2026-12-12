# -*- coding: utf-8 -*-
"""
GPU 温度闭环限流器。

为什么需要
----------
RTX 3060 Laptop 在本工程负载下稳定 86–87°C。实测发现「利用率仅 32–38% 时温度
仍为 86°C」—— 说明这是笔记本散热模组的热平台，不是瞬时峰值，压低利用率本身
不足以降温，必须主动插入空闲时间让 GPU 真正歇下来。

硬件层面走不通（已实测）
------------------------
  nvidia-smi -lgc 1200   → "does not have permission to change clocks"（非管理员）
  nvidia-smi -pl 55      → "Changing power management limit is not supported
                            in current scope"（笔记本 GPU 不支持改功耗墙）
因此只能在训练循环里做占空比限流。

对结果零影响
------------
限流只插入 `time.sleep`，不改变任何计算、不改变随机数序列、不改变批次数与
更新步数。种子固定的结果与无限流时逐位一致。
休眠时间单独累计，**不计入** `train_seconds`，避免污染论文报告的训练耗时。

控制律
------
以「每轮训练后的空闲时长」为控制量，按温度偏差比例调节：
    T > 目标 + 死区  →  增加休眠
    T < 目标 - 死区  →  减少休眠（不低于 0）
带滞回避免抖动；单次休眠有上限，防止温度传感器偶发异常导致长时间卡死。
"""
from __future__ import annotations

import subprocess
import time


def read_gpu_temp(default=None):
    """读取 GPU 温度（摄氏度）。失败返回 default。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        s = out.stdout.strip().splitlines()[0].strip()
        return float(s)
    except Exception:
        return default


class ThermalGovernor:
    """按目标温度调节训练占空比。

    Parameters
    ----------
    target : float | None
        目标温度（°C）。None 表示不限流。
    deadband : float
        滞回死区（°C）。温度在 target±deadband 内不动作，避免抖动。
    gain : float
        每超出 1°C 增加的休眠比例（相对本轮训练耗时）。
    max_sleep : float
        单次休眠上限（秒），防止传感器异常导致长时间卡死。
    max_idle_ratio : float
        休眠时间相对训练耗时的上限。1.0 表示最坏情况训练慢一倍。
    """

    def __init__(self, target=60.0, hard_cap=None, deadband=1.5, gain=0.35,
                 max_sleep=8.0, max_idle_ratio=1.0, verbose=False):
        self.target = target
        self.hard_cap = hard_cap
        self.deadband = deadband
        self.gain = gain
        self.max_sleep = max_sleep
        self.max_idle_ratio = max_idle_ratio
        self.verbose = verbose

        self.idle_ratio = 0.0          # 当前休眠/训练时长比
        self.total_sleep = 0.0         # 累计休眠秒数（不计入训练耗时）
        self.n_adjust = 0
        self._last_temp = None

    @property
    def enabled(self):
        return self.target is not None

    def step(self, work_seconds):
        """一轮训练结束后调用。返回本轮应休眠的秒数（并已执行休眠）。

        Parameters
        ----------
        work_seconds : float
            本轮实际训练耗时（秒），作为调节基准。
        """
        if not self.enabled:
            return 0.0

        t = read_gpu_temp(default=self._last_temp)
        if t is None:
            return 0.0
        self._last_temp = t

        # ---- 比例控制 + 滞回 ----
        err = t - self.target
        if err > self.deadband:
            self.idle_ratio += self.gain * (err - self.deadband)
        elif err < -self.deadband:
            self.idle_ratio -= self.gain * (-err - self.deadband)
        # 死区内不动作

        # ---- 硬上限保险：逼近上限时强制拉满休眠 ----
        if self.hard_cap is not None and t >= self.hard_cap:
            self.idle_ratio = self.max_idle_ratio

        self.idle_ratio = max(0.0, min(self.max_idle_ratio, self.idle_ratio))
        self.n_adjust += 1

        sleep_s = min(self.max_sleep, self.idle_ratio * max(work_seconds, 1e-3))
        if sleep_s > 0.02:
            time.sleep(sleep_s)
            self.total_sleep += sleep_s
            if self.verbose and self.n_adjust % 20 == 0:
                print(f"      [thermal] T={t:.0f}C idle_ratio={self.idle_ratio:.2f}"
                      f" sleep={sleep_s:.2f}s", flush=True)
        return sleep_s

    def report(self):
        """返回可写入日志的统计。"""
        return dict(target_c=self.target,
                    total_sleep_s=round(self.total_sleep, 2),
                    final_idle_ratio=round(self.idle_ratio, 3),
                    last_temp_c=self._last_temp)
