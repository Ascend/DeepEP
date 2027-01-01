# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import SymmBuffer, bf16_mega_moe, fp4_fp4_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .mixed_model import Mixed_model
from .mhc import mega_mhc, mhc_outputs, quantize_mhc_input
from .weights import prepare_weights_for_mega_moe
from ascend_deepep._store import StoreGroup

__all__ = [
    "SymmBuffer",
    "Mixed_model",
    "bf16_mega_moe",
    "StoreGroup",
    "mega_moe",
    "mega_mhc",
    "mhc_outputs",
    "quantize_mhc_input",
    "fp4_fp4_mega_moe",
    "fp8_fp4_mega_moe",
    "transform_weights_for_mega_moe",
    "prepare_weights_for_mega_moe",
]
