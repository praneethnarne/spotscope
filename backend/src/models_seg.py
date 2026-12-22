"""EfficientNet-B0 encoder + light U-Net decoder for lesion segmentation."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SegNet(nn.Module):
    SKIPS = {1: 16, 2: 24, 3: 40, 5: 112}   # feature index -> channels (strides 2, 4, 8, 16)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        enc = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = enc.features
        self.dec4 = block(1280 + 112, 128)
        self.dec3 = block(128 + 40, 64)
        self.dec2 = block(64 + 24, 32)
        self.dec1 = block(32 + 16, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def load_backbone(self, classifier_state: dict) -> None:
        """Take encoder weights from a classification checkpoint (keys 'features.*')."""
        self.encoder.load_state_dict({k[len("features."):]: v for k, v in classifier_state.items()
                                      if k.startswith("features.")})

    def forward(self, x):
        size, skips = x.shape[-2:], {}
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if i in self.SKIPS:
                skips[i] = x
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)  # noqa: E731
        x = self.dec4(torch.cat([up(x, skips[5]), skips[5]], 1))
        x = self.dec3(torch.cat([up(x, skips[3]), skips[3]], 1))
        x = self.dec2(torch.cat([up(x, skips[2]), skips[2]], 1))
        x = self.dec1(torch.cat([up(x, skips[1]), skips[1]], 1))
        return F.interpolate(self.out(x), size=size, mode="bilinear", align_corners=False)


def dice_iou(logits, y, eps=1e-6):
    p = (logits > 0).float()
    inter = (p * y).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return (2 * inter + eps) / (union + eps), (inter + eps) / (union - inter + eps)
