# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Ascend MegaMoE Beta. No framework import or device initialization on import."""

from .api import (
    SymmBuffer,
    bf16_mega_moe,
    build_mode,
    fp4_fp4_mega_moe,
    fp8_fp4_mega_moe,
    mega_moe,
    prepare_quantized_w8a8_weights,
    prepare_shared_w8a8_weights,
    prepare_w8a8_weights,
    register_w8a8_weights,
    transform_weights_for_mega_moe,
)
from .mhc import mega_mhc, mhc_outputs, quantize_mhc_input
from .weights import prepare_weights_for_mega_moe
from ascend_deepep._store import StoreGroup


def _publish_training_signatures():
    # Framework adapters use inspect.signature to decide which optional
    # arguments to send. The factory accepts both the BF16 and W8A8 options.
    from inspect import signature
    from . import _w8a8_api

    w8a8 = signature(_w8a8_api.W8A8Buffer.__init__)
    params = dict(w8a8.parameters)
    for name, param in signature(SymmBuffer.__init__).parameters.items():
        params.setdefault(name, param)
    # Adapters may inspect either the factory or its unbound initializer.
    # In both cases keep the first parameter so inspect can bind it once.
    combined = w8a8.replace(parameters=params.values())
    SymmBuffer.__new__.__signature__ = combined
    SymmBuffer.__init__.__signature__ = combined
    for op in (
        prepare_w8a8_weights,
        prepare_shared_w8a8_weights,
        prepare_quantized_w8a8_weights,
        register_w8a8_weights,
    ):
        implementation = getattr(_w8a8_api, op.__name__)
        op.__signature__ = signature(implementation)
        op.__doc__ = implementation.__doc__


_publish_training_signatures()


def __getattr__(name):
    # Keep NumPy planning optional for ordinary BF16/quantized imports.
    from importlib import import_module

    if name == "FlexBalTrain":
        module = ".flexbal"
    elif name in (
        "BalancedBF16Buffer",
        "balanced_bf16_mega_moe",
        "fast_bf16_mega_moe",
        "allocate_vmm_weight",
        "vmm_granularity",
    ):
        module = ".balancing"
    elif name in ("FixedOwnerPlan", "identity_plan", "plan_expert_balance", "plan_from_quota"):
        module = ".balancing_plan"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


fp8_fp8_mega_moe = fp8_fp4_mega_moe

__all__ = [
    "fp8_fp8_mega_moe",
    "prepare_w8a8_weights",
    "prepare_shared_w8a8_weights",
    "prepare_quantized_w8a8_weights",
    "register_w8a8_weights",
    "FlexBalTrain",
    "SymmBuffer",
    "BalancedBF16Buffer",
    "balanced_bf16_mega_moe",
    "fast_bf16_mega_moe",
    "allocate_vmm_weight",
    "vmm_granularity",
    "FixedOwnerPlan",
    "identity_plan",
    "plan_expert_balance",
    "plan_from_quota",
    "bf16_mega_moe",
    "build_mode",
    "StoreGroup",
    "mega_moe",
    "mega_mhc",
    "mhc_outputs",
    "quantize_mhc_input",
    "fp4_fp4_mega_moe",
    "fp8_fp4_mega_moe",
    "prepare_weights_for_mega_moe",
    "transform_weights_for_mega_moe",
]
