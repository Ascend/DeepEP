"""Check non-Flash path expectations without loading the NPU extension."""

from pathlib import Path
import re

import pytest

from deep_ep_experimental.megamoe.timer.w4a8 import protocol as p
from .general_paths_smoke import CASES, check_paths


def test_path_schema():
    header = Path(__file__).parents[2] / "csrc/kernels/mega_moe/quantized/common/ascend_timer_v2_device.hpp"
    fields = re.findall(r"(\w+) = 1U << (\d+),", header.read_text(encoding="utf-8"))
    assert {name: 1 << int(bit) for name, bit in fields} == {path.name: path.value for path in p.KernelPath}
    assert p.WAVE_ID_PER_CORE > len(p.FIXED_NAMES) + len(p.DYNAMIC_NAMES) * p.MAX_DYNAMIC_ITER
    indices = p.path_words(range(p.TOTAL_BUFFER_SIZE))
    assert len(indices) == 96 and indices[-1] == p.TOTAL_BUFFER_SIZE - 1
    assert indices[0] == p.WAVE_ID_OFFSET + p.WAVE_ID_PER_CORE - 1
    with pytest.raises(ValueError):
        p.path_words([])


def test_case_coverage():
    assert len(CASES) == 6
    assert {case.writers for case in CASES} == {0, 1, 3, 4, 6, 32}
    assert {case.kind for case in CASES} == {"fp8", "bf16"}
    assert {case.shared for case in CASES} == {0, 1, 2}
    assert {case.tagged for case in CASES} == {False, True}
    assert any(case.routing == "skewed" and case.shared for case in CASES)


@pytest.mark.parametrize("case", CASES)
def test_matrix(case):
    assert case.writers == min(32, ((case.bs + 255) // 256) * ((case.intermediate + 255) // 256)) * bool(case.shared)
    assert case.tagged == ((case.capacity or case.bs) * case.topk <= 65536)
    direct = (4 if case.kind == "fp8" else 8) if case.shared else 0
    poll = (64 if case.writers >= 4 else 128) if case.shared else 0
    words = []
    for block in range(32):
        words.extend([(case.writers << 16) | direct | poll, direct, 256 | (16 if block < case.writers else 0)])
    words[2] |= 1 if case.tagged else 2
    check_paths(words, case)
    for core, bit in [(0, 1 << 16), (1, 4), (0, 64), (2, 16), (2, 512), (2, 1), (5, 2 if case.tagged else 1)]:
        broken = words.copy()
        broken[core] ^= bit
        with pytest.raises(AssertionError):
            check_paths(broken, case)


def test_empty_rank_and_replay():
    skewed, no_shared = CASES[-2:]
    empty = [(1 << 16) | 4 | 128, 4, 0] * 32
    empty[2] = 16
    check_paths(empty, skewed, received=False)
    with pytest.raises(AssertionError):
        check_paths(empty, skewed, received=True)
    check_paths([0, 0, 512] * 32, no_shared, replay=True)
    with pytest.raises(AssertionError):
        check_paths([0, 0, 256] * 32, no_shared, replay=True)
    with pytest.raises(AssertionError):
        check_paths([0] * 96, no_shared)
    with pytest.raises(AssertionError):
        check_paths([0, 0, 256] * 32, no_shared)
