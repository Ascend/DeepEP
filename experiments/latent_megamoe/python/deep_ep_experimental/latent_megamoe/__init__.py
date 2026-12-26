"""LatentMegaMoE quantized inference, with lazy framework initialization."""

# ruff: noqa: E402 -- the common source path must precede relative imports.
from pathlib import Path
from .. import common

# Resolve shared modules in this operator's namespace. In particular _engine's
# relative _C import must bind to this operator's library.
__path__.append(str(Path(common.__file__).with_name("moe")))

from deep_ep._store import StoreGroup
from .weights import prepare_weights_for_mega_moe as prepare_weights_for_latent_mega_moe
from .api import (
    fp8_fp4_latent_mega_moe,
    latent_mega_moe,
    transform_weights_for_latent_mega_moe,
)
from .buffer import LatentSymmBuffer

__all__ = [
    "LatentSymmBuffer",
    "StoreGroup",
    "fp8_fp4_latent_mega_moe",
    "latent_mega_moe",
    "prepare_weights_for_latent_mega_moe",
    "transform_weights_for_latent_mega_moe",
]
