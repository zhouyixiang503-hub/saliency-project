import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(Conv -> BN -> ReLU) * 2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """Downsample then DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsample then concat skip then DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # 用双线性上采样（更稳定，参数更少）
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)  # channel concat
        return self.conv(x)


class MiniUNet(nn.Module):
    """
    输入: [B,3,H,W]
    输出: [B,1,H,W] (sigmoid后是0~1显著图)
    """
    def __init__(self, base=32):
        super().__init__()
        self.inc = DoubleConv(3, base)            # 32
        self.down1 = Down(base, base*2)           # 64
        self.down2 = Down(base*2, base*4)         # 128

        self.bottleneck = DoubleConv(base*4, base*8)  # 256

        self.up2 = Up(base*8 + base*4, base*4)    # 256+128 -> 128
        self.up1 = Up(base*4 + base*2, base*2)    # 128+64  -> 64
        self.up0 = Up(base*2 + base, base)        # 64+32   -> 32

        self.outc = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)       # [B,32,H,W]
        x2 = self.down1(x1)    # [B,64,H/2,W/2]
        x3 = self.down2(x2)    # [B,128,H/4,W/4]

        x4 = F.max_pool2d(x3, 2)
        x4 = self.bottleneck(x4)  # [B,256,H/8,W/8]

        x = self.up2(x4, x3)
        x = self.up1(x,  x2)
        x = self.up0(x,  x1)

        x = self.outc(x)
        return torch.sigmoid(x)