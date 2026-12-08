"""LightFloodNet blocks and the G0 architecture."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .dysample import DySample


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution followed by BatchNorm and ReLU6."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)


class ChannelAttention(nn.Module):
    """CBAM channel-attention branch."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, _, _ = x.shape
        avg = self.avg_pool(x).view(batch, channels)
        max_ = self.max_pool(x).view(batch, channels)
        scale = self.fc(avg) + self.fc(max_)
        return self.sigmoid(scale).view(batch, channels, 1, 1)


class SpatialAttention(nn.Module):
    """CBAM spatial-attention branch."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("CBAM spatial kernel size must be 3 or 7.")
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, max_], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.ca = ChannelAttention(channels, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x: Tensor) -> Tensor:
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class EncoderBlock(nn.Module):
    """Two depthwise separable convolution layers followed by CBAM."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels),
            DepthwiseSeparableConv(out_channels, out_channels),
        )
        self.cbam = CBAM(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.cbam(self.conv(x))


class DecoderBlock(nn.Module):
    """Upsampling, skip concatenation, two DSConv layers, and CBAM."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(out_channels + skip_channels, out_channels),
            DepthwiseSeparableConv(out_channels, out_channels),
        )
        self.cbam = CBAM(out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.cbam(self.conv(x))


class LightFloodNet(nn.Module):
    """Lightweight CBAM-guided U-Net variant for SAR flood segmentation."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2) -> None:
        super().__init__()
        self.enc1 = EncoderBlock(in_channels, 32)
        self.enc2 = EncoderBlock(32, 64)
        self.enc3 = EncoderBlock(64, 128)
        self.enc4 = EncoderBlock(128, 256)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = nn.Sequential(
            DepthwiseSeparableConv(256, 512),
            DepthwiseSeparableConv(512, 512),
            CBAM(512),
        )
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 32, 32)
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class LearnedDown(nn.Sequential):
    def __init__(self, channels):
        super().__init__(nn.Conv2d(channels, channels, 3, stride=2, padding=1,
                                   groups=channels, bias=False),
                         nn.Conv2d(channels, channels, 1, bias=False),
                         nn.BatchNorm2d(channels), nn.ReLU6(inplace=True))


class DynamicUp(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.proj = nn.Conv2d(incoming, outgoing, 1)
        self.sample = DySample(outgoing, scale=2, style='lp', groups=4)

    def forward(self, x):
        # grid_sample works reliably in float32 under mixed precision.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.sample(self.proj(x.float()))


class CrossScaleHead(nn.Module):
    """Project encoder and decoder levels to a shared high-resolution grid."""

    def __init__(self) -> None:
        super().__init__()
        self.proj_e1 = nn.Conv2d(32, 16, 1, bias=False)
        self.proj_e2 = nn.Conv2d(64, 16, 1, bias=False)
        self.proj_d2 = nn.Conv2d(64, 16, 1, bias=False)
        self.proj_d1 = nn.Conv2d(32, 16, 1, bias=False)
        self.fuse = nn.Sequential(DepthwiseSeparableConv(64, 32),
                                  DepthwiseSeparableConv(32, 32))

    def forward(self, e1, e2, d2, d1):
        size = d1.shape[-2:]

        def up(x):
            return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

        joined = torch.cat([self.proj_e1(e1), up(self.proj_e2(e2)),
                            up(self.proj_d2(d2)), self.proj_d1(d1)], dim=1)
        return self.fuse(joined)


class G0(LightFloodNet):
    """LightFloodNet with learned downsampling, DySample and cross-scale fusion."""

    def __init__(self):
        # Preserve the historical initialization order and checkpoint keys.
        super().__init__()
        self.cross_scale_head = CrossScaleHead()
        self.fusion_gain = nn.Parameter(torch.tensor(0.1))
        self.down_e4 = LearnedDown(128)
        self.down_b = LearnedDown(256)
        self.dec4.up = DynamicUp(512, 256)
        self.dec3.up = DynamicUp(256, 128)
        self.dec2.up = DynamicUp(128, 64)
        self.dec1.up = DynamicUp(64, 32)

    def forward(self, x: Tensor) -> Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.down_e4(e3))
        bottleneck = self.bottleneck(self.down_b(e4))
        d4 = self.dec4(bottleneck, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        fusion = self.cross_scale_head(e1, e2, d2, d1)
        return self.head(d1 + self.fusion_gain * fusion)


def load_g0(checkpoint: Path, device: torch.device) -> G0:
    model = G0().to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()
