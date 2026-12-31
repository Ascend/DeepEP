# Copyright (c) 2026, Lu Lu

"""Use the production W8A8 include order for host tests without CANN."""

from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def w8a8_includes():
    dirs = [
        (ROOT / "csrc" / "kernels" / "mega_moe").resolve(),
        (ROOT / "csrc").resolve(),
        (ROOT.parents[1] / "csrc").resolve(),
    ]
    return {"native": dirs, "flexbal": dirs}
