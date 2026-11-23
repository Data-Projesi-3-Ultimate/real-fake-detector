"""
Yöntem 2 (Baseline 2): 2D Log-Mel Spektrogram + ResNet-18.

spek.py dosyasındaki 'sesi spektrogram görüntüsüne çevirip CNN ile sınıflandırma'
fikrinin kayıpsız, PNG diske yazmayan, uçtan uca PyTorch mimarisidir.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class SpectrogramResNet18(nn.Module):
    """
    Tek kanallı (1, n_mels, T) Log-Mel Spektrogram alan ResNet-18 sınıflandırıcısı.
    Çıkış: tek skaler logit (0=bonafide, 1=spoof -> BCEWithLogitsLoss ile eğitilir).
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            backbone = models.resnet18(weights=weights)
        except Exception:
            # İnternet yoksa veya önbellek erişilemezse sıfırdan başlat
            backbone = models.resnet18(weights=None)

        # İlk 3 kanallı RGB evrişim katmanını 1 kanallı spektrograma uyarla
        old_conv = backbone.conv1
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        if pretrained:
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = new_conv

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        self.net = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 1, n_mels, T)
        return: (B,) ham logit skorları
        """
        return self.net(x).squeeze(-1)
