import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU (one U-Net 'level')."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),   # padding=1 keeps the size
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """U-Net (Ronneberger et al. 2015) with a switch for the skip connections.

    use_skips=False: every skip is replaced by zeros of the same shape, so both versions
    have exactly the same layers and parameters; only the encoder detail is cut off.
    """

    def __init__(self, in_ch=3, num_classes=3, base=32, use_skips=True):
        super().__init__()
        self.use_skips = use_skips
        c = [base, base * 2, base * 4, base * 8, base * 16]           # 32, 64, 128, 256, 512

        # encoder (down): learn WHAT is in the image
        self.enc1 = DoubleConv(in_ch, c[0])
        self.enc2 = DoubleConv(c[0], c[1])
        self.enc3 = DoubleConv(c[1], c[2])
        self.enc4 = DoubleConv(c[2], c[3])
        self.pool = nn.MaxPool2d(2)                                    # halves height and width
        self.bottleneck = DoubleConv(c[3], c[4])

        # decoder (up): decide WHERE, pixel by pixel
        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)        # doubles height and width
        self.dec4 = DoubleConv(c[3] * 2, c[3])                         # *2: up-sampled + skip, concatenated
        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.dec3 = DoubleConv(c[2] * 2, c[2])
        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.dec2 = DoubleConv(c[1] * 2, c[1])
        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.dec1 = DoubleConv(c[0] * 2, c[0])

        self.head = nn.Conv2d(c[0], num_classes, 1)                    # 1x1 conv: 3 scores per pixel

    def join(self, up, skip):
        """Concatenate the up-sampled features with the skip (or with zeros, if skips are off)."""
        if not self.use_skips:
            skip = torch.zeros_like(skip)
        return torch.cat([up, skip], dim=1)

    def forward(self, x):                                  # x: [B, 3, 128, 128]
        s1 = self.enc1(x)                                  # [B,  32, 128, 128]
        s2 = self.enc2(self.pool(s1))                      # [B,  64,  64,  64]
        s3 = self.enc3(self.pool(s2))                      # [B, 128,  32,  32]
        s4 = self.enc4(self.pool(s3))                      # [B, 256,  16,  16]
        b = self.bottleneck(self.pool(s4))                 # [B, 512,   8,   8]

        x = self.dec4(self.join(self.up4(b), s4))          # [B, 256,  16,  16]
        x = self.dec3(self.join(self.up3(x), s3))          # [B, 128,  32,  32]
        x = self.dec2(self.join(self.up2(x), s2))          # [B,  64,  64,  64]
        x = self.dec1(self.join(self.up1(x), s1))          # [B,  32, 128, 128]
        return self.head(x)                                # [B,   3, 128, 128]


def miou(pred, target, num_classes=3):
    """Mean Intersection-over-Union over the classes. pred, target: [N, H, W] integer masks."""
    ious = []
    for c in range(num_classes):
        p, t = pred == c, target == c
        inter = (p & t).sum().item()
        union = (p | t).sum().item()
        ious.append(inter / union if union > 0 else float("nan"))
    valid = [v for v in ious if v == v]                    # skip classes that never appear
    return sum(valid) / len(valid), ious


if __name__ == "__main__":
    x = torch.randn(2, 3, 128, 128)
    for skips in (True, False):
        m = UNet(use_skips=skips)
        params = sum(p.numel() for p in m.parameters())
        print(f"use_skips={skips}: params {params:,} | output {tuple(m(x).shape)}")

    # mIoU check on a tiny hand-made example
    t = torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 1, 1], [1, 1, 1, 1]]])
    p = torch.tensor([[[0, 1, 1, 1], [0, 0, 1, 1], [2, 1, 1, 1], [1, 1, 1, 1]]])
    m, per_class = miou(p, t)
    print("mIoU check:", [round(v, 3) for v in per_class], "-> mean", round(m, 3))
    print("expected:   [0.75, 0.833, 0.5] -> mean 0.694")
