# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

import importlib


def megamoe_capabilities():
    """Return native MegaMoE capabilities without initializing a device."""
    try:
        extension = importlib.import_module(__name__ + "._C")
    except BaseException as error:
        return {
            "available": False,
            "reason": f"{type(error).__name__}: {error}",
        }
    return {
        "available": True,
        "api_protocol": getattr(extension, "api_protocol", None),
        "quantized": bool(getattr(extension, "quantized_enabled", False)),
        "bf16": bool(getattr(extension, "bf16_enabled", False)),
        "ll": bool(getattr(extension, "ll_device_supported", lambda: False)()),
    }


def is_megamoe_available():
    """Return whether the installed wheel contains a loadable MegaMoE extension."""
    return bool(megamoe_capabilities()["available"])

from .api import SymmBuffer, bf16_mega_moe, fp4_fp4_mega_moe, fp8_fp4_mega_moe, mega_moe, transform_weights_for_mega_moe
from .mhc import mega_mhc, mhc_outputs, quantize_mhc_input
from .weights import prepare_weights_for_mega_moe
from .sessions import MegaMoESessions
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
    "MegaMoESessions",
    "megamoe_capabilities",
    "is_megamoe_available",
]
