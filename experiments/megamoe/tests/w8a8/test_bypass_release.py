# Copyright (c) 2026, Lu Lu

from pathlib import Path
import re
import pytest

from experiments.megamoe.tests.w8a8._sources import read_source


ROOT = Path(__file__).resolve().parents[2] / "csrc"
KERNELS = ROOT / "kernels/mega_moe"


@pytest.mark.parametrize(
    "path, target",
    [
        ("stage/mega_moe_token_dispatch.hpp", "countTableReady"),
        ("mega_moe_wave_a8w8.hpp", "reinterpret_cast<__gm__ int32_t*>(SharedFlag(flag))"),
        ("common/mega_moe_gradient_tiles.hpp", "handoff->aiv0Done, OwnerReplyFor"),
        ("common/mega_moe_gradient_tiles.hpp", "handoff->aiv0Done, int32_t(OwnerComplete)"),
        ("stage/mega_moe_w8a8_vector_backward.hpp", "pair->mine, int32_t(next + OwnerDpTail::bias)"),
        ("mega_moe_bf16_backward.hpp", "DynamicOrderSlot(visit)"),
        ("mega_moe_bf16_backward.hpp", "W2StepSlot(visit)"),
        ("mega_moe_bf16_backward.hpp", "AicDoneSlot()"),
        ("stage/mega_moe_shared_bf16.hpp", "flags + worker"),
    ],
)
def test_cross_core_bypass_release_fences(path, target):
    text = read_source(KERNELS / path)
    start = text.index("WriteGmByPassDCache(" + target)
    end = text.index(";", start) + 1
    fence = r"DataSyncBarrier<(?:AscendC::)?MemDsbT::ALL>\(\);"
    assert re.search(fence, "\n".join(text[:start].splitlines()[-6:]))
    assert re.search(fence, "\n".join(text[end:].splitlines()[:3]))


def test_issued_counter_follows_fix_credit():
    text = (KERNELS / "common/gmm2_aiv_completion.hpp").read_text(encoding="utf-8")
    body = text.split("void Submit(", 1)[1].split("}", 1)[0]
    assert body.index("CrossCoreSetFlag") < body.index("WriteGmByPassDCache") < body.index("DataSyncBarrier")
