# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

# ruff: noqa: E402 -- the common source path must precede relative imports.
from pathlib import Path
from .. import common

# Resolve shared modules in this operator's namespace. In particular _engine's
# relative _C import and the BF16 timer must bind to this operator's library.
__path__.append(str(Path(common.__file__).with_name("moe")))

from . import api as _engine  # noqa: F401
from .api import SymmBuffer, bf16_mega_moe, fp4_fp4_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .mhc import mega_mhc, mhc_outputs, quantize_mhc_input
from .weights import prepare_weights_for_mega_moe
from deep_ep._store import StoreGroup

__all__ = [
    "SymmBuffer",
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
