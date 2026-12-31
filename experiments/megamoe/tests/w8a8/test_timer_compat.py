# Copyright (c) 2026, Lu Lu

"""CPU-only coverage for W8A8 and BF16 sharing the training Timer entry point."""

from array import array
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.megamoe.tests.w8a8._sources import read_source

from deep_ep_experimental.megamoe.timer.bf16 import protocol as p
from deep_ep_experimental.megamoe.timer.bf16.capture import TimerCapture
from deep_ep_experimental.megamoe.timer.bf16.trace_parser import decode


KERNELS = Path(__file__).resolve().parents[2] / "csrc/kernels/mega_moe"


def test_device_timer_enums():
    header = read_source(KERNELS / "timer/ascend_timer.hpp")
    for kind, expected in (("FixedTiming", p.UNIFIED_FIXED_NAMES), ("DynamicTimingType", p.dynamic_names(51))):
        body = re.search(r"enum " + kind + r"\s*\{(.*?)\};", header, re.S)[1]
        assert re.findall(r"^    ([A-Z0-9_]+)", body, re.M)[:-1] == expected


def test_planner_marks():
    header = (KERNELS / "balance/moonep_rank_layout.hpp").read_text(encoding="utf-8")
    common = header.split("#define DEEPEP_RANK_MARKS(X)", 1)[1].split("enum RankMark", 1)[0]
    assert tuple(re.findall(r"^    X\((\w+)\)", common, re.M)) == p.RANK_PLANNER_MARKS
    assert int(re.search(r"kRankBlocks = (\d+)", header)[1]) == p.RANK_PLANNER_LANES


def _binary(families, flags, *, fixed=30, index=None, core=1, tag=0):
    layout = p.layout(3, 1, fixed_count=fixed, dynamic_count=families)
    raw = array("q", [0]) * layout["elements"]
    raw[:16] = array("q", [p.MAGIC, 1, 3, 1, 1, fixed, families, 7, 37888, 4096, 3584, 1792, 16, 8, 1, flags])
    raw[16:18] = array("q", [1000, 2000])
    if index is not None:
        slot = 16 + core * layout["stride"] + 2 * (fixed + index)
        raw[slot : slot + 2] = array("q", [1010, 1020])
        raw[layout["counts"] + core * layout["count_stride"] + index] = 1
        pos = layout["metadata"] + 7 * (core * families + index)
        raw[pos : pos + 7] = array("q", [1 << 32, 128, 0, 0, 0, tag, 0])
    return raw


@pytest.mark.parametrize(
    "families,flags,fixed,index,tag,name",
    [
        (42, 0x10002, 30, 33, 0, "AIV_BW_OWNER_DW1_SUM"),
        (42, 0x10002, 30, 34, 0, "AIV_BW_OWNER_DW2_WAIT"),
        (42, 0x10002, 30, 34, 0x4501, "AIV_BW_OWNER_POLL"),
        (42, 2, 30, 36, 0, "AIV_REPLICA_W1"),
        (46, 0x10102, 30, 45, 0x88, "AIV_REPLICA_W1_PUBLISH"),
        (36, 0x10102, 30, 33, 0, "AIV_PIPELINE_WAIT"),
        (47, 1281, 30, 33, 0, "AIV_BW_OWNER_DW2_WAIT"),
        (44, 1281, 29, 33, 0, "AIV_BW_OWNER_DW2_WAIT"),
    ],
)
def test_event_numbers_come_from_writer(tmp_path, families, flags, fixed, index, tag, name):
    path = tmp_path / "rank_0_backward_time.bin"
    path.write_bytes(_binary(families, flags, fixed=fixed, index=index, tag=tag).tobytes())
    events, _ = decode(path, 0)
    assert events[-1]["name"] == name


def test_native_fixed_events_and_legacy_ambiguity(tmp_path):
    path = tmp_path / "rank_0_backward_time.bin"
    raw = _binary(32, 2)
    # Fixed slot 20 is AIV redispatch in W8A8, AIC shared inputs in BF16.
    slot = 16 + p.layout(3, 1, dynamic_count=32)["stride"] + 20 * 2
    raw[slot : slot + 2] = array("q", [1010, 1020])
    path.write_bytes(raw.tobytes())
    assert decode(path, 0)[0][-1]["name"] == "AIV_BW_REDISPATCH_X"
    path.write_bytes(_binary(36, 2, index=33).tobytes())
    # Old native detail and BF16 owner frames may have identical header values.
    assert decode(path, 0)[1]["detail"] is None
    for abi, name in [("native", "AIV_PIPELINE_WAIT"), ("bf16", "AIV_BW_OWNER_DW2_WAIT")]:
        (tmp_path / "rank_0_capture.json").write_text(json.dumps(dict(training_abi=abi)), encoding="utf-8")
        events, info = decode(path, 0)
        assert events[-1]["name"] == name and info["training_abi"] == abi


class _Tensor(np.ndarray):
    """CPU stand-in for the four device copy operations in TimerCapture.export."""

    def detach(self):
        return self

    cpu = contiguous = detach

    def numpy(self):
        return np.asarray(self)


@pytest.mark.parametrize(
    "w8a8,abi,placement",
    [
        (True, "w8a8", True),
        (True, "w8a8", False),
        (False, "bf16", True),
    ],
)
def test_capture_uses_writer_and_preserves_planner(tmp_path, monkeypatch, w8a8, abi, placement):
    from deep_ep_experimental.megamoe import api as megamoe_api

    host = tmp_path / "_C.so"
    soname = "libmegamoe_kernel.so"
    host.write_bytes(b"host")
    (tmp_path / soname).write_bytes(b"device")
    ext = SimpleNamespace(__name__="pkg._C", __file__=str(host), timer_enabled=True)
    monkeypatch.setattr(megamoe_api, "_extension", lambda: ext)
    op = SimpleNamespace(
        _w8a8_training=w8a8,
        _runtime=SimpleNamespace(rank=0, world_size=32),
        _check_ready=lambda: None,
        flexbal=placement,
    )
    with TimerCapture(op) as capture:
        raw = _binary(51, 0x10002, fixed=35)
        raw[4] = 0
        capture.forward = np.asarray(raw).view(_Tensor)
        if op.flexbal:
            words = 2 * p.RANK_PLANNER_LANES * len(p.RANK_PLANNER_MARKS)
            capture.rank_workspace = np.arange(64 + words + 32, dtype=np.int32).view(_Tensor)
    manifest = capture.export(tmp_path)
    assert manifest["training_abi"] == abi
    assert decode(tmp_path / "rank_0_forward_time.bin", 0)[1]["training_abi"] == abi
    for name, binary in [("host", host), ("device", tmp_path / soname)]:
        assert manifest["libraries"][name] == dict(
            path=str(binary), sha256=hashlib.sha256(binary.read_bytes()).hexdigest()
        )
    planner = tmp_path / "rank_0_planner_time.bin"
    assert planner.exists() == op.flexbal
    if op.flexbal:
        assert manifest["planner_marks"] == p.RANK_PLANNER_MARKS
        assert np.array_equal(np.fromfile(planner, dtype="<i4"), np.arange(64, 64 + words))
