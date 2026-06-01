import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv1d(nn.Module):
    """两层 1D 卷积，保持序列长度基本不变。"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down1d(nn.Module):
    """下采样：MaxPool1d + DoubleConv1d。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(kernel_size=2, stride=2),
            DoubleConv1d(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up1d(nn.Module):
    """
    上采样模块：
    1. 用 ConvTranspose1d 将长度放大 2 倍
    2. 与编码器对应层的 skip feature 在通道维拼接
    3. 用 DoubleConv1d 做特征融合
    """

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )
        self.conv = DoubleConv1d(out_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        diff = skip.size(-1) - x.size(-1)
        if diff > 0:
            x = F.pad(x, [diff // 2, diff - diff // 2])
        elif diff < 0:
            x = x[..., (-diff) // 2 : x.size(-1) - ((-diff) - (-diff) // 2)]

        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv1d(nn.Module):
    """输出层：用 1x1 卷积映射到目标通道数。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet1D(nn.Module):
    """适合一维时序信号的 U-Net。"""

    def __init__(self, in_channels=1, num_classes=1, base_channels=32):
        super().__init__()
        self.inc = DoubleConv1d(in_channels, base_channels)
        self.down1 = Down1d(base_channels, base_channels * 2)
        self.down2 = Down1d(base_channels * 2, base_channels * 4)
        self.down3 = Down1d(base_channels * 4, base_channels * 8)

        self.up1 = Up1d(base_channels * 8, base_channels * 4, base_channels * 4)
        self.up2 = Up1d(base_channels * 4, base_channels * 2, base_channels * 2)
        self.up3 = Up1d(base_channels * 2, base_channels, base_channels)
        self.outc = OutConv1d(base_channels, num_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return self.outc(x)


class UNetClassifier1D(nn.Module):
    """基于 1D U-Net 特征提取的序列分类器，接口与现有训练代码兼容。"""

    def __init__(
        self,
        in_channels=1,
        num_classes=2,
        base_channels=32,
        hidden_dim=64,
        dropout=0.3,
    ):
        super().__init__()

        self.backbone = UNet1D(
            in_channels=in_channels,
            num_classes=base_channels,
            base_channels=base_channels,
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

        fc_in = base_channels 
        self.classifier = nn.Sequential(
            nn.Linear(fc_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, ):
        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.backbone(x)
        x = self.pool(x).squeeze(-1)


        return self.classifier(x)
