# -*- coding: utf-8 -*-
"""
模型定义。

修正点
------
1. TCN 换成真正的膨胀因果卷积 + 残差连接。旧工程的"TCN"只有两层普通 1D 卷积
   （kernel=3, 64 通道），没有膨胀也没有残差，严格说不是 TCN，基线偏弱。
2. 所有模型的输出头结构一致（同样的隐层维度、同样的两层 FC），
   保证对比的是"输入信息与目标形式"，而不是网络容量差异。
3. 提供 `DimMatchedLSTM`：输入补一个全零通道，使它与 PG-RLSTM 输入维度相同。
   这是消除"输入维度不对等"质疑的公平性对照。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _Head(nn.Module):
    """统一的输出头：Flatten → FC(ReLU) → FC。所有模型共用，保证容量一致。"""

    def __init__(self, in_features, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


class LSTMBaseline(nn.Module):
    """标准单层 LSTM 基线，直接预测目标（角度或残差）。"""

    def __init__(self, in_dim=1, hidden=64, window=30):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        self.head = _Head(hidden * window, hidden)

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H)
        return self.head(out.flatten(1))


class PGRLSTM(nn.Module):
    """物理引导残差 LSTM（本文方法）。

    输入为 [传感器读数窗口, 物理先验窗口]，网络只预测残差 r = θ − y_prior，
    最终角度估计由外部按论文式 (5) 还原：θ̂ = y_prior + r̂。

    之所以不在 forward 里直接加回先验，是因为先验的"当前步取值"在归一化之前，
    需要由训练循环按原始量纲处理，便于同时输出 RMSE/MAE/R²。
    """

    def __init__(self, in_dim=2, hidden=64, window=30):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        self.head = _Head(hidden * window, hidden)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out.flatten(1))


class DimMatchedLSTM(nn.Module):
    """输入维度对等对照：与 PG-RLSTM 同为 2 通道，但第二通道是全零。

    用于回答审稿人的质疑："提升是否只是因为输入多了一个通道？"
    """

    def __init__(self, hidden=64, window=30):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, num_layers=1, batch_first=True)
        self.head = _Head(hidden * window, hidden)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out.flatten(1))


class _CausalConv1d(nn.Module):
    """因果膨胀卷积：左侧补零，保证不看未来。"""

    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class _TCNBlock(nn.Module):
    """TCN 残差块：两层因果膨胀卷积 + 残差连接。"""

    def __init__(self, in_ch, out_ch, kernel, dilation, dropout=0.0):
        super().__init__()
        self.c1 = _CausalConv1d(in_ch, out_ch, kernel, dilation)
        self.c2 = _CausalConv1d(out_ch, out_ch, kernel, dilation)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.drop(self.relu(self.c1(x)))
        h = self.drop(self.relu(self.c2(h)))
        return self.relu(h + self.down(x))


class TCN(nn.Module):
    """真正的 TCN：多层膨胀因果卷积 + 残差连接。"""

    def __init__(self, in_dim=1, channels=64, kernel=3, dilations=(1, 2, 4), window=30,
                 dropout=0.0):
        super().__init__()
        blocks = []
        ch_in = in_dim
        for d in dilations:
            blocks.append(_TCNBlock(ch_in, channels, kernel, d, dropout))
            ch_in = channels
        self.blocks = nn.Sequential(*blocks)
        self.head = _Head(channels * window, channels)

    def forward(self, x):
        h = self.blocks(x.transpose(1, 2))     # (B, C, T)
        return self.head(h.flatten(1))


class PALSTM(nn.Module):
    """并行注意力 LSTM（对比方法）。

    结构：LSTM 时序编码分支 + 稠密特征嵌入分支并行融合 + Bahdanau 注意力。
    对应论文相关工作中的 PA-LSTM。旧工程的消融数据显示"去掉注意力反而更好"
    （0.898 → 0.803），因此它作为对比方法而非本文组件。
    """

    def __init__(self, in_dim=1, hidden=64, window=30):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        self.dense = nn.Linear(in_dim, hidden)
        self.attn_w = nn.Linear(hidden, hidden)
        self.attn_v = nn.Linear(hidden, 1, bias=False)
        self.head = _Head(hidden, hidden)

    def forward(self, x):
        seq, _ = self.lstm(x)                       # (B, T, H)
        dense = torch.relu(self.dense(x))           # (B, T, H)
        fused = seq + dense
        # Bahdanau 注意力
        score = self.attn_v(torch.tanh(self.attn_w(fused)))   # (B, T, 1)
        weight = torch.softmax(score, dim=1)
        context = (fused * weight).sum(dim=1)       # (B, H)
        return self.head(context)


MODEL_REGISTRY = {
    "lstm": LSTMBaseline,
    "pg_rlstm": PGRLSTM,
    "dim_matched_lstm": DimMatchedLSTM,
    "tcn": TCN,
    "pa_lstm": PALSTM,
}


def build_model(name, in_dim, cfg, window):
    """按名称构造模型。in_dim 由数据决定，避免手写不一致。"""
    hidden = cfg["lstm_hidden"]
    if name == "lstm":
        return LSTMBaseline(in_dim=in_dim, hidden=hidden, window=window)
    if name == "pg_rlstm":
        return PGRLSTM(in_dim=in_dim, hidden=hidden, window=window)
    if name == "dim_matched_lstm":
        return DimMatchedLSTM(hidden=hidden, window=window)
    if name == "tcn":
        return TCN(in_dim=in_dim, channels=cfg["tcn_channels"], kernel=cfg["tcn_kernel"],
                   dilations=cfg["tcn_dilations"], window=window, dropout=cfg["dropout"])
    if name == "pa_lstm":
        return PALSTM(in_dim=in_dim, hidden=hidden, window=window)
    raise KeyError(f"未注册的模型: {name}")
