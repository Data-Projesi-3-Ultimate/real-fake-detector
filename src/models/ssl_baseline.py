"""
Yöntem 3 (Baseline 3): Standart Ön-Eğitimli SSL Omurga (WavLM-Base+) + MLP.

Literatürdeki standart yaklaşımı temsil eder:
  - Ön-eğitimli WavLM-Base+ ağırlıkları dondurulur (frozen feature extractor).
  - Sadece son transformer katmanının (layer_12) zaman boyutunda ortalama + standart
    sapma (Mean+Std Statistics Pooling) vektörü çıkarılır.
  - 2 katmanlı MLP ile gerçek/sahte ikili sınıflandırma yapılır.

Yöntem 4 (Önerilen Model) ile adil karşılaştırma yapabilmemiz için temel SSL
referansıdır.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel


class WavLMBaseline(nn.Module):
    """Dondurulmuş WavLM-Base+ (son katman) + Mean/Std Pooling + MLP."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)

        # Baseline'da tüm SSL omurgasını donduruyoruz
        for param in self.backbone.parameters():
            param.requires_grad = False

        feat_dim = int(self.backbone.config.hidden_size)  # WavLM-Base+: 768
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        waveforms: (B, T_samples) float32 ham 16kHz dalga formu
        return: (B,) ham logit skorları
        """
        with torch.no_grad():
            outputs = self.backbone(input_values=waveforms)
            h = outputs.last_hidden_state  # (B, T_frames, D)

        # Sayısal kararlılık için float32'ye al (fp16 autocast altında güvenli)
        h = h.float()
        mean = h.mean(dim=1)
        std = torch.sqrt(h.var(dim=1, unbiased=False).clamp(min=1e-6))
        pooled = torch.cat([mean, std], dim=-1)  # (B, 2*D)
        return self.classifier(pooled).squeeze(-1)
