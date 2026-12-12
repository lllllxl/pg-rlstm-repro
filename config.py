# -*- coding: utf-8 -*-
"""
全局配置：所有实验共用同一份超参数与随机种子，保证可复现。

设计原则（针对旧工程的问题）：
1. 唯一一处定义超参数 —— 论文正文只引用这里的值，杜绝"3.4 节写 3e-3、4.1.3 节写 5e-4"这类矛盾。
2. 固定随机种子 —— 任何一次重跑都应得到相同数字。
3. 路径集中管理 —— 换机器只改这里。
"""
from pathlib import Path

# ---------------------------------------------------------------- 路径
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 随机种子
# 主种子。所有随机性（参数采样、噪声、网络初始化、数据打乱）都从它派生。
SEED = 20261205

# ---------------------------------------------------------------- 仿真数据
SIM = dict(
    num_groups=300,        # 参数组数量（论文：300 组）
    seq_len=1000,          # 每组时间步数（论文：1000 步 @100Hz = 20 秒）
    fs=100.0,              # 采样率 Hz
    freq_choices=(0.3, 0.6, 1.0),   # 论文：正弦频率三选一
    amp_choices=(30.0, 45.0),       # 论文：幅度 30° 或 45°
    impulse_prob=0.002,    # 论文：偶发脉冲扰动的发生概率（每步）
    impulse_scale=3.0,     # 脉冲幅度（度）
    # Bouc-Wen 参数采样范围（论文 2.1 节）
    alpha_range=(0.3, 0.7),
    beta_range=(0.05, 0.25),
    gamma_range=(0.05, 0.2),
    A_range=(0.8, 1.2),
    n_exponent=1,          # 论文式(1) 中的 n
    # 扰动注入
    drift_range=(0.3, 1.0),        # 漂移幅度范围（度）
    noise_base_range=(0.3, 0.8),   # 噪声基准标准差
    noise_angle_gain=0.5,          # 论文：sigma = sigma0 * (1 + 0.5 * |theta|/theta_max)
    # 数值积分
    substeps=4,            # RK4 子步数，保证刚性条件下稳定
)

# ---------------------------------------------------------------- 先验失配
# 核心新增实验：先验参数相对真实参数的相对偏差。
#   0.00 = 上帝视角（旧工程的错误做法）
#   0.15 = 主实验默认值（真实部署中的典型标定误差）
MISMATCH_DEFAULT = 0.15
MISMATCH_LEVELS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)

# ---------------------------------------------------------------- 数据划分
SPLIT = dict(
    train_ratio=0.7,       # 论文：70% 训练 / 30% 测试
    window=30,             # 论文：时间窗 T=30
    # 关键：必须按"参数组"划分，而不是按滑窗样本随机划分。
    # 旧工程用 train_test_split 随机划分，滑窗重叠导致相邻样本同时出现在
    # 训练集和测试集 —— 严重数据泄漏，指标被虚高。
    group_wise=True,
)

# ---------------------------------------------------------------- 网络与训练
TRAIN = dict(
    lstm_hidden=64,        # 论文：LSTM 隐层 64
    tcn_channels=64,       # TCN 通道数
    tcn_kernel=3,
    tcn_dilations=(1, 2, 4),   # 真膨胀卷积（旧工程的"TCN"只有 2 层普通卷积）
    dropout=0.0,
    # batch 64 → 1024：数据常驻显存后，批次数降到 1/8。
    # 实测每更新步耗时恒定约 5–6 ms（核函数启动开销受限，与 batch 无关），
    # 所以加大 batch 的收益是"少走更新步"，而非"每步更快"。
    # 论文由我们定稿，所有方法统一使用本配置，并如实报告。
    batch_size=1024,
    # batch 放大 16 倍，lr 按 sqrt 缩放（5e-4 → 2e-3）。
    lr=2e-3,
    epochs=200,            # 固定训练预算，所有模型一致
    early_stopping=False,  # 关闭早停：所有模型同等训练预算，保证对比公平
    patience=40,           # 仅当 early_stopping=True 时生效
    weight_decay=0.0,
    grad_clip=5.0,
    device="auto",         # auto / cuda / cpu
)

# ---------------------------------------------------------------- 温度限流
# 硬件层面无法调功耗（实测：-lgc 权限不足；-pl 笔记本 GPU 不支持），
# 只能在训练循环里插入休眠做占空比控制。
#   target_c = None  → 关闭限流
# 限流只插入 sleep，不改变计算与随机数序列，结果逐位一致；
# 休眠时间不计入 train_seconds。
#
# 目标值依据实测确定（2026-12-05）：
#   训练满载 86–87°C（利用率仅 37% 但功耗 82–87 W、频率顶在 1897/2100 MHz，
#   说明这是散热模组的热平台而非瞬时峰值）
#   完全空闲 90 s 后稳定在 62°C —— 这是本机散热下限，60°C 物理上达不到
#   故取 70°C：距下限 8°C 留有余量，训练速度损失可控
THERMAL = dict(
    target_c=80.0,         # 目标 GPU 温度
    hard_cap_c=84.0,       # 硬上限：达到即强制加大休眠，确保不超 85°C
    deadband=1.0,          # 滞回死区（°C）
    gain=0.35,             # 每超出 1°C 增加的休眠/训练时长比
    max_sleep=8.0,         # 单次休眠上限（秒）
    max_idle_ratio=1.5,    # 休眠/训练时长比上限（1.5 = 最坏慢 2.5 倍）
)


def make_governor(enabled=True, verbose=False):
    """构造温度限流器。enabled=False 时返回 None（完全不限流）。"""
    if not enabled:
        return None
    from src.thermal import ThermalGovernor
    return ThermalGovernor(
        target=THERMAL["target_c"],
        hard_cap=THERMAL.get("hard_cap_c"),
        deadband=THERMAL["deadband"],
        gain=THERMAL["gain"],
        max_sleep=THERMAL["max_sleep"],
        max_idle_ratio=THERMAL["max_idle_ratio"],
        verbose=verbose,
    )

# ---------------------------------------------------------------- 重复实验
# 发论文必须用 10 次重复才能做 Wilcoxon 检验。
# 注意：n=2 时 Wilcoxon 不可能达到 p<0.001（旧工程 p_value=1.0 就是这个原因）。
REPEATS = 10
REPEATS_QUICK = 2         # 调试用
REPEATS_ROBUSTNESS = 5    # 鲁棒性是次要实验，5 次足够给出误差棒

# ---------------------------------------------------------------- 评测
METRICS = ("rmse", "mae", "r2")
