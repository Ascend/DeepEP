# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Exercise the production epoch function at the phase counter rollover."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_epoch_zero_is_reserved_across_phase_rollover(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("A C++ compiler is required")
    root = Path(__file__).resolve().parents[2]
    text = (root / "deep_ep/include/deep_ep/layout/ep/dispatch_ep16.hpp").read_text()
    start = text.index("__aicore__ inline constexpr uint32_t Ep16EpochWord")
    end = text.index("\n}", start) + 2
    function = text[start:end].replace("__aicore__", "")
    source = tmp_path / "epoch.cpp"
    source.write_text(
        "#include <cstdint>\n#include <cassert>\n"
        + function
        + """
int main() {
    constexpr uint32_t phases[] = {UINT32_MAX - 2U, UINT32_MAX - 1U, UINT32_MAX, 1U, 2U};
    for (unsigned i = 0; i < 5; ++i) {
        assert(Ep16EpochWord(phases[i]) != 0U);
        for (unsigned j = i + 1; j < 5 && j <= i + 3; ++j)
            assert(Ep16EpochWord(phases[i]) != Ep16EpochWord(phases[j]));
    }
    static_assert(Ep16EpochWord(0U) == 0x9E3779B9U);
    static_assert(Ep16EpochWord(1U) == 0x3C6EF372U);
}
"""
    )
    binary = tmp_path / "epoch"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
