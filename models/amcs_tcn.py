"""AMCS-TCN (Zhang et al., Complex & Intelligent Systems 12:146, 2026), FC head, as a baseline of main.py.

The building blocks (MCS_FMFA_Block, FCA_Block, TCN, AMCS_TCN_Base, AMCS_TCN_FC) are copied unchanged from
amsc-tcn/code/models/amcs_tcn.py and amcs_tcn_fc.py (fork of AMCS-TCN-by-BoYuan), original comments included.
Only the training recipe differs from that repo: here AMCS-TCN is trained with the recipe shared by every model
(Adam 1e-3, batch 32, 100 epochs, warmup 5 + cosine, no Gaussian jitter, no early stopping).

AMCS wraps it for the input of main.py, (B, R*S, T) stream-major (channel = r * S + s), and reshapes it to the
(B, R, T, S) input of AMCS-TCN: one MCS-FMFA stream per antenna (UT, SSHAR) or per RX (XRF55, 3 antennas x 30
sub = 90 channels per stream). The normalisation is done by the
loader (--sshar_norm / --ut_har_norm), as for the other baselines.
"""

import torch
import torch.nn as nn

# streams (RX or antenna), subcarriers of the input (B, streams * sub, T)
AMCS_CFG = {
    "ut_har": dict(n_streams=3, n_sub=30),
    "sshar_esp": dict(n_streams=3, n_sub=56),
    # one stream per RX, 90 channels = 3 antennas x 30 sub (loader order (RX, ant, sub)). Not 9 RX-antenna streams:
    # FCA multiplies every stream (each weighted ~1/n), 9 factors shrink f2 below the BatchNorm eps and the
    # model collapses to one class in eval mode (X1 check, 15 epochs). 3 streams as in the paper / SSHAR / UT.
    "xrf55": dict(n_streams=3, n_sub=90),
}
import torch.nn.functional as F


# ==========================================
# 1. 多尺度特征提取与特征图融合注意力 (FMFA)
# ==========================================
class MCS_FMFA_Block(nn.Module):
    def __init__(self, in_channels=1, out_channels=32):
        super().__init__()
        # 论文: 1x3, 1x5, 1x7 卷积核，padding='same' 保留时间分辨率
        self.conv_scale1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 1), padding='same')
        self.conv_scale2 = nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), padding='same')
        self.conv_scale3 = nn.Conv2d(in_channels, out_channels, kernel_size=(7, 1), padding='same')

        # FMFA 注意力权重生成：生成通道数为 1 的门控图
        self.attn_net1 = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(1, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.attn_net2 = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(1, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.attn_net3 = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(1, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 【特征图归一化层】拯救连乘后信号缩水的关键
        self.fusion_bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        m1 = self.conv_scale1(x)
        m2 = self.conv_scale2(x)
        m3 = self.conv_scale3(x)

        n1 = self.attn_net1(m1)
        n2 = self.attn_net2(m2)
        n3 = self.attn_net3(m3)

        # 防止除零错误
        sum_n = n1 + n2 + n3 + 1e-8
        n1_hat, n2_hat, n3_hat = n1 / sum_n, n2 / sum_n, n3 / sum_n

        # 论文公式(1): 逐元素连乘 (Product) 实现尺度特征过滤
        f1i = (n1_hat * m1) * (n2_hat * m2) * (n3_hat * m3)

        # 【拯救梯度】：将缩水的特征重新拉回标准分布
        f1i = self.fusion_bn(f1i)

        return f1i


# ==========================================
# 2. 特征通道注意力 (FCA)
# ==========================================
class FCA_Block(nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        # 类似 SE-Net，缩减比例 r=16
        reduced_channels = max(1, channels // reduction_ratio)

        self.mlp = nn.Sequential(
            nn.Linear(channels, reduced_channels),
            nn.ReLU(),
            nn.Linear(reduced_channels, 1)
        )

        # 【通道特征归一化层】拯救跨天线连乘缩水的关键
        self.fusion_bn = nn.BatchNorm2d(channels)

    def forward(self, f1_list):
        weights = []
        for f1i in f1_list:
            # GAP & GMP: 空间与时间维度的双重池化
            avg_pool = torch.mean(f1i, dim=(2, 3))
            max_pool = torch.amax(f1i, dim=(2, 3))

            avg_out = self.mlp(avg_pool)
            max_out = self.mlp(max_pool)

            # 两个池化分支相加后再经过 ReLU 和 Sigmoid
            w_i = torch.sigmoid(F.relu(avg_out + max_out))
            weights.append(w_i)

        # 跨天线维度归一化
        weights_tensor = torch.cat(weights, dim=1)
        weights_norm = weights_tensor / (torch.sum(weights_tensor, dim=1, keepdim=True) + 1e-8)

        # 论文公式(2): 天线特征逐元素连乘 (Product) 过滤受损物理链路 (支持任意天线数)
        f2 = f1_list[0] * weights_norm[:, 0:1, None, None]
        for i in range(1, len(f1_list)):
            f2 = f2 * (f1_list[i] * weights_norm[:, i:i + 1, None, None])

        # 【拯救梯度】：再次拉回分布，确保 TCN 能够接收到充沛的信号
        f2 = self.fusion_bn(f2)

        return f2


# ==========================================
# 3. 时间卷积网络底层组件 (TCN)
# ==========================================
class DepthwiseSeparableConv1d(nn.Module):
    """论文图 5 标注的 Separable Convolution 以降低参数量"""

    def __init__(self, in_channels, out_channels, kernel_size, padding, dilation):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size,
                                   padding=padding, dilation=dilation, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class TCN_ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation, kernel_size=3):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2

        # 图 5 结构: Tanh 激活分支
        self.branch_tanh = nn.Sequential(
            DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size, padding, dilation),
            nn.BatchNorm1d(out_channels),
            nn.Tanh()
        )

        # 图 5 结构: Sigmoid 门控分支
        self.branch_sig = nn.Sequential(
            DepthwiseSeparableConv1d(in_channels, out_channels, kernel_size, padding, dilation),
            nn.BatchNorm1d(out_channels),
            nn.Sigmoid()
        )

        # PyTorch 标准的 1D 空间 Dropout (直接丢弃整个特征通道)
        self.spatial_dropout = nn.Dropout1d(0.5)
        self.final_conv = nn.Conv1d(out_channels, out_channels, kernel_size=1)

        # 匹配残差连接的维度
        self.skip_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

        # 图 5 结构: Max Separable Pooling (连接在残差加和之后，执行时序降采样)
        self.max_pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        residual = x if self.skip_conv is None else self.skip_conv(x)

        # 门控激活机制 (Gated Activation)
        out_tanh = self.branch_tanh(x)
        out_sig = self.branch_sig(x)
        out = out_tanh * out_sig

        out = self.spatial_dropout(out)
        out = self.final_conv(out)

        out = out + residual
        out = self.max_pool(out)

        return F.relu(out)


class TCN_Backbone(nn.Module):
    def __init__(self, in_channels, tcn_channels=64, dilations=[1, 2, 4, 8]):
        super().__init__()
        layers = []
        for d in dilations:
            # 论文设定：TCN 通道数固定为 64，基础卷积核大小为 3
            layers.append(TCN_ResBlock(in_channels, tcn_channels, dilation=d, kernel_size=3))
            in_channels = tcn_channels
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================================
# 4. AMCS-TCN 主模型入口
# ==========================================
class AMCS_TCN_Base(nn.Module):
    """共享主干: 多天线 MCS+FMFA -> FCA -> TCN。子类只需定义分类头 (GAP 或 FC)。

    参数与 baselines 保持一致: num_classes, subcarriers, antennas, time_steps。
    输入: (Batch, antennas, time_steps, subcarriers)
    """

    def __init__(self, num_classes=7, subcarriers=30, antennas=3, time_steps=250,
                 cnn_channels=32, tcn_channels=64, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.antennas = antennas
        self.subcarriers = subcarriers
        self.time_steps = time_steps
        self.tcn_channels = tcn_channels
        self.dilations = list(dilations)

        # 每根天线一个独立的特征流
        self.antenna_streams = nn.ModuleList([MCS_FMFA_Block(1, cnn_channels) for _ in range(antennas)])

        # 跨天线特征融合
        self.fca_fusion = FCA_Block(cnn_channels, reduction_ratio=16)

        # TCN 时序建模
        tcn_in_channels = cnn_channels * subcarriers
        self.tcn = TCN_Backbone(in_channels=tcn_in_channels, tcn_channels=tcn_channels, dilations=self.dilations)

    def extract(self, x):
        if x.shape[1] != self.antennas or x.shape[3] != self.subcarriers:
            raise ValueError(f"Expected input (B, {self.antennas}, T, {self.subcarriers}), got {tuple(x.shape)}")

        # 1+2. 每根天线 (B, T, Sub) -> (B, 1, T, Sub)，独立多尺度特征提取与 FMFA 连乘融合
        f1_list = [stream(x[:, i].unsqueeze(1)) for i, stream in enumerate(self.antenna_streams)]

        # 3. 跨天线 FCA 评估与连乘过滤 -> 输出: (B, C, T, Sub)
        f2 = self.fca_fusion(f1_list)

        # 4. 展平空间维度，准备一维 TCN 输入
        B, C, T, Sub = f2.shape
        tcn_in = f2.permute(0, 1, 3, 2).reshape(B, C * Sub, T)

        # 5. TCN 时序特征提取 -> (B, tcn_channels, T // 2^len(dilations))
        return self.tcn(tcn_in)



class AMCS_TCN_FC(AMCS_TCN_Base):
    def __init__(self, num_classes=7, subcarriers=30, antennas=3, time_steps=250, fc_hidden=256, **kwargs):
        super().__init__(num_classes, subcarriers, antennas, time_steps, **kwargs)

        # 【修改点】：移除 GAP，改为全连接层 (FC)
        self.flatten = nn.Flatten()

        # 每个 TCN ResBlock 末尾 MaxPool1d(2, stride=2)，连续向下取整等价于 T // 2^n
        # 例: T=250, 4 层 -> 15，展平维度 64 * 15 = 960
        t_out = time_steps // (2 ** len(self.dilations))
        if t_out < 1:
            raise ValueError(f"time_steps={time_steps} too short for {len(self.dilations)} TCN pooling layers")

        # 添加一个带有 Dropout 的隐藏层以增强拟合能力并防止过拟合
        self.classifier = nn.Sequential(
            nn.Linear(self.tcn_channels * t_out, fc_hidden),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fc_hidden, num_classes)
        )

    def forward(self, x):
        tcn_out = self.extract(x)
        # 6. 【修改点】：展平后直接输入 FC 分类器
        return self.classifier(self.flatten(tcn_out))


class AMCS(nn.Module):
    """AMCS-TCN FC on the (B, R*S, T) input of main.py."""

    def __init__(self, input_shape, num_classes, dataset=None, **kwargs):
        super().__init__()
        if dataset not in AMCS_CFG:
            raise ValueError(f"AMCS: no configuration for dataset {dataset!r} (known: {list(AMCS_CFG)})")
        C, T = input_shape
        self.n_streams, self.n_sub = AMCS_CFG[dataset]["n_streams"], AMCS_CFG[dataset]["n_sub"]
        if C != self.n_streams * self.n_sub:
            raise ValueError(f"AMCS: input {input_shape} does not match {dataset} "
                             f"({self.n_streams} x {self.n_sub} channels)")
        self.net = AMCS_TCN_FC(num_classes=num_classes, subcarriers=self.n_sub, antennas=self.n_streams,
                               time_steps=T)

    def forward(self, x):
        B, _, T = x.shape
        x = x.reshape(B, self.n_streams, self.n_sub, T).permute(0, 1, 3, 2)     # (B, R, T, S)
        return self.net(x)
