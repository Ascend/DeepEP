# Copyright (c) 2026, Lu Lu

"""Read MegaMoE kernel sources for static inspection tests."""

from pathlib import Path

KERNELS = Path(__file__).resolve().parents[2] / "csrc/kernels/mega_moe"


def read_source(path, *, variant=None):
    """Read a kernel source file directly (single unified tree)."""
    return Path(path).read_text(encoding="utf-8")
