# PG-RLSTM — 可复现代码

本仓库收录了论文《When Is a Physical Prior Worth Embedding? Calibration-Error Boundaries
for Physics-Guided Hysteresis Compensation》的代码和原始运行记录。论文中每一个数值都能追溯到 `results/` 里对应的运行记录。

英文版见 **[README.md](README.md)**。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/` | 核心库：Bouc-Wen 与 Preisach 生成器、数据集构建与按组划分、模型定义（PG-RLSTM 及各基线）、训练循环、评估与统计检验。 |
| `experiments/` | 实验脚本，一个实验一个文件，`exp01`–`exp11`。 |
| `config.py` | 所有超参数、随机种子和失配水平的唯一配置源。 |
| `data/raw/` | 公开 FSR 迟滞数据集（Paredes-Madrid，Mendeley Data，DOI 10.17632/6zs576k4bc.2），下载链接见 `urls.txt`。主仿真基准由 `src/data_sim.py` 生成，不需下载。 |
| `results/` | 论文每张表、每张图背后的原始 JSON 和日志；`results/rev/` 是第二轮修订的实验记录。 |
| `figures/` | 最终图片（PNG / PDF / SVG / PPTX）及绘图脚本（`make_fig*.py`）。TIFF 版本为减小体积未收录。 |
| `scripts/` | 批量运行、监控和冒烟测试的 shell 脚本。 |
| `paper_utils/` | 撰写论文表格和回复审稿人时用的辅助脚本（复现实验不需要）。 |
| `requirements.txt` | Python 依赖。 |

## 安装

```bash
pip install -r requirements.txt
```

如需 GPU 训练，先安装 CUDA 版 PyTorch，例如：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 快速开始

```bash
# 约束自检（约 1 分钟）
python scripts/smoke_test.py

# 主实验快速跑（轮数和重复数取小值）
python -m experiments.exp01_main --quick
python -m experiments.exp02_mismatch --quick
```

## 完整复现

在仓库根目录运行。注意 `config.MISMATCH_DEFAULT = 0.15` 只是通用默认值；论文主表和鲁棒性
扫描用的是 **δ = 0.05**，因此这些脚本须显式加 `--mismatch 0.05`，否则结果与论文对不上。

```bash
python -m experiments.exp01_main --mismatch 0.05
python -m experiments.exp02_mismatch
python -m experiments.exp03_ablation --mismatch 0.05
python -m experiments.exp04_robustness --mismatch 0.05
python -m experiments.exp05_real_data
python -m experiments.exp06_revision_suite
python -m experiments.exp07_revision_statistics
python -m experiments.exp09_real_controls
python -m experiments.exp10_table5_unified
python -m experiments.exp11_data_ratio_lstm
```

所有随机种子固定在 `config.py`，每次运行使用明确的种子调度，因此结果可复现。
主比较 `REPEATS = 10`，鲁棒性扫描 `REPEATS_ROBUSTNESS = 5`，表 5 统一重跑为 `n = 6`。
每个结果实际使用的种子和设置都保存在 `results/` 的 JSON 里，如复现时对不上以那里为准。

## 实验索引

| 脚本 | 产出 |
|---|---|
| `exp01_main` | 各方法主比较（表 1）。 |
| `exp02_mismatch` | 校准误差 δ 扫描与临界点（图 4）。 |
| `exp03_ablation` | 物理先验通道与残差形式的独立消融（图 5）。 |
| `exp04_robustness` | 频率、漂移、噪声、训练数据比例扫描（图 6，表 3–4）。 |
| `exp05_real_data` | 公开 FSR 数据集验证。 |
| `exp06_revision_suite` / `exp07_revision_statistics` | 阈值、结构失配与统计检验（第 4.6–4.7 节）。 |
| `exp08_revision_jobs` / `exp08_scheduler` | 产生 `results/rev/` 修订实验的任务定义与调度器。 |
| `exp09_real_controls` | 公开 FSR 数据上的信息匹配对照（表 9）。 |
| `exp10_table5_unified` | 统一种子调度下的表 5 重跑。 |
| `exp11_data_ratio_lstm` | 训练数据比例实验中重新训练的 LSTM 基线（表 4）。 |

## 关键设置

- 仿真基准：300 个独立 Bouc-Wen 参数组，每组 1000 个时间步，100 Hz（10 秒）。
- 划分：210 组训练 / 90 组测试，在滑窗之前按组划分，因此没有窗口跨越训练集和测试集。
- 输入：长度 `T = 30`、步长 1 的滑动窗口，把带噪传感器读数 `z` 与 Bouc-Wen 先验 `y_p`
  叠成两通道，逐通道用训练集统计量归一化。
- 校准误差：先验参数按相对误差 δ 扰动，主实验参考值为 δ = 0.05。
- 模型：单层 LSTM、64 个隐藏单元，展平后接密集输出头产生归一化残差；残差用训练集统计量
  反归一化后，在网络外部加回先验。

## 数据可获取性

仿真基准完全由本仓库脚本生成。公开 FSR 数据集的说明见 `data/raw/meta.json` 和
`data/raw/urls.txt`（Paredes-Madrid，《Experimental data for the hysteresis assessment in
Force Sensing Resistors》，Mendeley Data，DOI 10.17632/6zs576k4bc.2，CC BY 4.0）。
