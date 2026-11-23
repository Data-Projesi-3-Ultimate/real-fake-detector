"""Derin öğrenme modelleri: 2D CNN ResNet-18, WavLM Baseline ve Önerilen CA-WavLM-LoRA."""

from src.models.cnn_resnet import SpectrogramResNet18
from src.models.ssl_baseline import WavLMBaseline
from src.models.proposed_ca_wavlm_lora import CodecAwareWavLMLoRA

__all__ = ["SpectrogramResNet18", "WavLMBaseline", "CodecAwareWavLMLoRA"]
