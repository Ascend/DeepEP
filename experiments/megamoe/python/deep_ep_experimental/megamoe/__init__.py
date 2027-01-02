# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .a3 import (
    A3PreparedWeight,
    a3_mega_moe_reference,
    compute_msd_bias,
    int8_int4_mega_moe,
    pack_int4_weights,
    transform_weights_for_a3_mega_moe,
    unpack_int4_weights,
)
from .api import SymmBuffer, bf16_mega_moe, fp4_fp4_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .mhc import mega_mhc, mhc_outputs, quantize_mhc_input
from .weights import prepare_weights_for_mega_moe
from ascend_deepep._store import StoreGroup

__all__ = [
    "A3PreparedWeight",
    "SymmBuffer",
    "a3_mega_moe_reference",
    "bf16_mega_moe",
    "compute_msd_bias",
    "StoreGroup",
    "mega_moe",
    "mega_mhc",
    "mhc_outputs",
    "quantize_mhc_input",
    "fp4_fp4_mega_moe",
    "fp8_fp4_mega_moe",
    "int8_int4_mega_moe",
    "pack_int4_weights",
    "transform_weights_for_a3_mega_moe",
    "transform_weights_for_mega_moe",
    "unpack_int4_weights",
    "prepare_weights_for_mega_moe",
]
