# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Optional Ascend experiments; importing does not initialize devices."""

# Source checkouts keep the optional components in sibling directories.
# In an installed wheel setuptools places all of them under this package.
from pathlib import Path

if Path(__file__).resolve().parents[2].name in ("megamoe", "latent_megamoe"):
    for _name in ("common", "latent_megamoe", "megamoe"):
        _src = Path(__file__).resolve().parents[3] / _name / "python/deep_ep_experimental"
        if _src.is_dir() and str(_src) not in __path__:
            __path__.append(str(_src))
