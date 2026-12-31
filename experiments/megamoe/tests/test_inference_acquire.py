# Copyright (c) 2026, Lu Lu

"""Readiness probes that replace the normal waits in quantized inference."""

import re
from pathlib import Path


_KERNEL = Path(__file__).resolve().parents[1] / "csrc/kernels/mega_moe"
_ACQUIRE = "DataSyncBarrier<MemDsbT::ALL>();"


def _function(path, marker):
    source = (_KERNEL / path).read_text(encoding="utf-8").replace("AscendC::", "")
    start = source.index(marker)
    body = source[start : source.index("\n}", start)]
    return " ".join(re.sub(r"//[^\n]*|/\*.*?\*/", "", body, flags=re.S).split())


def test_a8w4_probes_acquire_before_activation_and_combine():
    for name, consumer, reads in (
        ("TryRunReadyActivation", "RunReadyGmm1ActivationTileA8W4<", 2),
        ("TryRunReadyCombine", "RunTokenCombineSlice<true>", 1),
    ):
        body = _function("mega_moe_wave_a8w4.hpp", f"::{name}(")
        assert body.count("ReadGmByPassDCache(") == reads
        assert body.count(_ACQUIRE) == 1
        assert body.rindex("ReadGmByPassDCache(") < body.rindex("return false;") < body.index(_ACQUIRE)
        assert body.index(_ACQUIRE) < body.index(consumer)
        assert f"}} {_ACQUIRE}" in body


def test_shared_activation_acquires_once_when_a_tile_is_owned():
    body = _function("mega_moe_arch35.hpp", "::TryRunSharedExpertActivation(")
    assert body.index("ReadGmByPassDCache(") < body.index("cursor.gmm1Ready = true;")
    assert f"if (cursor.nextTile < cursor.tileCount) {_ACQUIRE} }} if (cursor.nextTile < cursor.tileCount)" in body
    assert body.index(_ACQUIRE) < body.index("RunReadyGmm1ActivationTileA8W4<")


def test_rail_input_acquires_after_all_markers_only_for_payload():
    body = _function("stage/mega_moe_send_mask.hpp", "int32_t WaitRailPacketArrival(")
    assert body.count(_ACQUIRE) == 1
    assert "while (ReadGmByPassDCache(marker) != firstMarker)" in body
    assert body.endswith(f"}} if (totalItems > 0) {_ACQUIRE} return totalItems;")
