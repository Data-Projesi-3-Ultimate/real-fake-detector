"""
Yöntem 4 (ÖNERİLEN YENİLİK / PROPOSED):
Codec-Aware Multi-Layer Weighted WavLM + LoRA + Attentive Statistics Pooling (CA-WavLM-LoRA)

Neden literatüre yeni ve anlamlı bir katkı sunar?
1. Çok Katmanlı Öğrenilebilir Füzyon (Learnable Multi-Layer Weighted Fusion):
   Standart SSL baseline'ları yalnızca son katmanı (fonetik/anlamsal katman) kullanır.
   Oysa vocoder, faz ve difüzyon artefaktları sıklıkla erken/orta akustik katmanlarda
   (Layer 1-6) yoğunlaşır. Öğrenilebilir softmax ağırlıkları tüm 13 katmanı dinamik
   olarak birleştirir ve eğitim sonrası hangi katmanların sahte sesi yakaladığını
   (XAI - Açıklanabilir Yapay Zeka) doğrudan raporlar!
2. Parametre-Verimli LoRA Adaptasyonu (Low-Rank Adaptation):
   94M parametreli WavLM'in tamamını ince ayar yapmak 16 GB GPU'da hem yavaş hem de
   aşırı öğrenmeye (overfitting) açıktır. Attention projeksiyonlarına (q, k, v, out)
   eklenen LoRA adaptörleri toplam parametrelerin yalnızca ~%1-2'sini güncelleyerek
   hızlı, kararlı ve genelleme gücü yüksek adaptasyon sağlar.
3. Attentive Statistics Pooling (ASP):
   Tüm zaman pencerelerini eşit ağırlıklandırmak yerine, sahte ses izlerinin yoğunlaştığı
   kritik çerçevelere (frame) yüksek dikkat ağırlığı verir.
4. Codec-Aware Eğitim + Post-Hoc Temperature Scaling Kalibrasyonu:
   Eğitim sırasında simetrik telefon/VoIP/gürültü artırması (src/audio_utils.py) ve
   doğrulama sonrası Temperature Scaling (src/metrics.py) ile ASVspoof 5 sonrası
   raporlanan iki büyük açık — sıkıştırılmış gerçek seste yanlış alarm (FPR) ve
   skor kalibrasyon hatası (C_llr / ECE) — doğrudan hedeflenir.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel


class AttentiveStatisticsPooling(nn.Module):
    """Zaman ekseninde dikkat ağırlıklı ortalama + standart sapma havuzlaması."""

    def __init__(self, in_dim: int, bottleneck_dim: int = 128) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, D)
        return: (B, 2*D)
        """
        x = x.float()
        attn_logits = self.attention(x)                  # (B, T, 1)
        weights = F.softmax(attn_logits, dim=1)          # (B, T, 1)
        mean = torch.sum(weights * x, dim=1)             # (B, D)
        var = torch.sum(weights * (x - mean.unsqueeze(1)) ** 2, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))            # (B, D)
        return torch.cat([mean, std], dim=-1)            # (B, 2*D)


class CodecAwareWavLMLoRA(nn.Module):
    """Önerilen CA-WavLM-LoRA mimarisi."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        base_model = AutoModel.from_pretrained(model_name)

        # İlk CNN özellik çıkarıcıyı dondur (overfitting'i ve VRAM tüketimini düşürür)
        if hasattr(base_model, "freeze_feature_encoder"):
            base_model.freeze_feature_encoder()
        elif hasattr(base_model, "feature_extractor"):
            for p in base_model.feature_extractor.parameters():
                p.requires_grad = False

        # Transformer attention katmanlarına LoRA adaptörleri ekle
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
            bias="none",
        )
        self.backbone = get_peft_model(base_model, lora_cfg)

        num_layers = int(base_model.config.num_hidden_layers) + 1  # WavLM-Base+: 12 + 1 = 13
        feat_dim = int(base_model.config.hidden_size)              # 768

        # Tüm 13 katman için öğrenilebilir ağırlıklar (başlangıçta eşit)
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.layer_norm_in = nn.LayerNorm(feat_dim)
        self.pooling = AttentiveStatisticsPooling(in_dim=feat_dim, bottleneck_dim=128)
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def get_layer_weights(self) -> List[float]:
        """XAI analizi için öğrenilmiş katman ağırlıklarını (toplamı 1.0) döndürür."""
        with torch.no_grad():
            w = F.softmax(self.layer_weights.float(), dim=0)
            return [float(v) for v in w.cpu().tolist()]

    def get_parameter_summary(self) -> Dict[str, float]:
        """Rapor için toplam vs. eğitilebilir parametre sayısını döndürür."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_percent": float(100.0 * trainable / max(total, 1)),
        }

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """
        waveforms: (B, T_samples) float32 ham 16kHz dalga formu
        return: (B,) ham logit skorları
        """
        outputs = self.backbone(input_values=waveforms, output_hidden_states=True)
        # hidden_states: tuple of 13 tensors, her biri (B, T_frames, D)
        stacked = torch.stack(outputs.hidden_states, dim=0)  # (L, B, T, D)
        norm_weights = F.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        fused = torch.sum(stacked * norm_weights, dim=0)     # (B, T, D)

        fused = self.layer_norm_in(fused.float())
        pooled = self.pooling(fused)                         # (B, 2*D)
        return self.classifier(pooled).squeeze(-1)
