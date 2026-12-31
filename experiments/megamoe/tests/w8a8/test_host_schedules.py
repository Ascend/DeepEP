# Copyright (c) 2026, Lu Lu

"""Host checks for the production FlexBal W8A8 scheduler, independent of CANN."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from experiments.megamoe.tests.w8a8._sources import read_source


HERE = Path(__file__).resolve().parent
MEGAMOE = HERE.parents[1]
FLEX = MEGAMOE / "csrc"


@pytest.fixture
def run_fixture(w8a8_includes, tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    command = [compiler] if compiler else [zig, "c++"]
    exe = tmp_path / ("pipeline.exe" if os.name == "nt" else "pipeline")

    def run(fixture, detail=False, product=False):
        flags = []
        if detail:
            flags.append("-DDEEPEP_MEGAMOE_TIMER_DETAIL")
        if fixture == "owner_sum":
            # The fixture implements the hardware operations and timer interfaces.
            for name in ("kernel_operator.h", "mc2_common/mc2_kernel_utils.hpp", "timer/ascend_timer_device.hpp"):
                (tmp_path / name).parent.mkdir(exist_ok=True)
                (tmp_path / name).touch()
        # Some compilers set NDEBUG with -O2. These fixtures use assert for device invariants.
        subprocess.run(
            [
                *command,
                "-std=c++17",
                "-O2",
                "-UNDEBUG",
                *flags,
                "-I" + str(tmp_path),
                *[f"-I{d}" for d in w8a8_includes["flexbal"]],
                "-iquote",
                str(MEGAMOE.parents[1]),
                str(HERE / f"{fixture}_test.cpp"),
                "-o",
                str(exe),
            ],
            cwd=tmp_path,
            check=True,
            timeout=120,
        )
        subprocess.run([str(exe)], cwd=tmp_path, check=True, timeout=45)

    return run


@pytest.mark.parametrize(
    "fixture",
    [
        "flex_backward_pipeline",
        "cube_schedule",
        "dz_done_readiness",
        "vector_pipeline",
        "owner_sum",
        "hp_pipe",
        "route_split",
        "gmm2_lag",
        "peer_cut",
        "replica_window",
        "balance_layout",
    ],
)
def test_device_schedules(run_fixture, fixture):
    run_fixture(fixture)


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("train_only,product", [(False, False), (True, False), (True, True)])
def test_backward_dp_overlap(tmp_path, run_fixture, detail, train_only, product):
    """Execute the actual page, donation, dX poll and scatter loops on the host."""
    stage = FLEX / "kernels/mega_moe/stage"
    vector = (stage / "mega_moe_w8a8_vector_backward.hpp").read_text(encoding="utf-8")
    send = (stage / "mega_moe_w8a8_send_backward.hpp").read_text(encoding="utf-8")
    # Include the production dP cache and storage selection before the loops.
    first = vector.index("__aicore__ inline bool CacheDpProducts(")
    end = vector.index("\n}", vector.index("__aicore__ inline uint64_t DpHighPlane(")) + 2
    definitions = ["#define DEEPEP_MEGAMOE_TRAIN_ONLY 1"] if train_only else []
    definitions.append(vector[first:end])
    for source, name in ((send, "LoadFlexDpMaps"), (send, "SendFlexDpRows"), (vector, "ComputeFlexDp")):
        start = source.index(f"__aicore__ inline void FusedTrain::{name}(")
        definitions.append(source[start : source.index("\n}", start) + 2])
    (tmp_path / "dp_overlap_device.hpp").write_text("\n".join(definitions), encoding="utf-8")
    run_fixture("dp_overlap", detail, product=product)


@pytest.mark.parametrize("detail", [False, True])
def test_forward_fix_carry(run_fixture, detail):
    run_fixture("fix_carry", detail)


@pytest.mark.parametrize("ub", [196608, 253952])
@pytest.mark.parametrize("product", [False, True])
def test_forward_shared_early(tmp_path, run_fixture, ub, product):
    # Execute the real reduction, waits, UB offsets and suffix on host mocks.
    stage = FLEX / "kernels/mega_moe/stage/mega_moe_w8a8_unpermute_forward.hpp"
    source = stage.read_text(encoding="utf-8")
    (tmp_path / "shared_early_device.hpp").write_text(source, encoding="utf-8")
    (tmp_path / "shared_early_ub.hpp").write_text(f"#define TEST_UB_SIZE {ub}U\n", encoding="utf-8")
    run_fixture("shared_early", product=product)


def test_forward_save_batch(tmp_path, run_fixture):
    # Compile the real save path including the legacy fallback. Stub only
    # the hardware vector ops and AscendC DMA/event primitives on the host.
    device = FLEX / "kernels/mega_moe"
    encoder = read_source(device / "epilogue/block_saved_gate_up_mxfp8.hpp")
    stage = read_source(device / "stage/mega_moe_gmm1_activation.hpp")
    head = encoder[
        encoder.index("namespace MegaMoeBF16Impl") : encoder.index("    __aicore__ inline void ComputeClipMasks")
    ]
    store = encoder[
        encoder.index("    __aicore__ inline void Store(") : encoder.index("    __aicore__ inline void Quantize(")
    ]
    entry = stage[stage.index("__aicore__ inline bool SaveCanonicalGateUp(") :]
    stub = """
    void ComputeClipMasks(LocalTensor<int16_t> g, LocalTensor<int16_t> u, uint16_t rows, uint16_t cols, float limit) {
        Masks(g, u, gateHigh_, upLow_, upHigh_, rows, cols, limit);
    }
"""
    (tmp_path / "save_batch_device.hpp").write_text(
        head + stub + store + "}; }\n" + entry[: entry.index("\n}") + 2], encoding="utf-8"
    )
    run_fixture("save_batch")


def test_fused_owner_drain(run_fixture):
    run_fixture("owner_sum", product=True)


@pytest.mark.parametrize("product", [False, True])
def test_dx_ready_rows(tmp_path, run_fixture, product):
    """Use actual dX selection, ready counters and per-lane cursor on both shapes."""
    device = FLEX / "kernels/mega_moe"
    header = (device / "mega_moe_w8a8_backward.hpp").read_text(encoding="utf-8")
    schedule = (device / "stage/mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    names = (
        "SaveMode",
        "DispatchBf16",
        "UsesBackwardUdma",
        "UsesReplicaSchedule",
        "UsesFlexVectorPath",
        "FlexPipeline",
        "UsesWholeDxRows",
        "UsesUdmaDxHalves",
        "UsesDxPutWindows",
        "UsesFlexTrainingProfile",
        "UsesAlignedFullDxReplay",
        "UsesDxTeam16",
        "UsesDxTeamBurst",
        "UsesDxTeams",
        "DxWindowPeers",
        "UsesXStripes",
    )
    methods = []
    for name in names:
        result = "uint32_t" if name in ("SaveMode", "DxWindowPeers") else "bool"
        start = header.index(f"    __aicore__ inline {result} {name}(")
        methods.append(header[start : header.index("\n    }", start) + 6])
    start = header.index("    struct DpDuringDxDrain")
    methods.append(header[start : header.index("    __aicore__ inline void ComputeDBTiles", start)])
    (tmp_path / "dx_methods.hpp").write_text("\n".join(methods), encoding="utf-8")
    start = schedule.index("__aicore__ inline bool FusedTrain::SendFlexDxGroup(")
    end = schedule.index("\n}", schedule.index("FusedTrain::SendNextDxRowGroup(", start)) + 2
    replay = []
    for name in ("PeerwiseSourceReady", "UsesReplayRowReady"):
        index = schedule.index(f"__aicore__ inline bool FusedTrain::{name}(")
        replay.append(schedule[index : schedule.index("\n}", index) + 2])
    (tmp_path / "dx_rows_device.hpp").write_text("\n".join([*replay, schedule[start:end]]), encoding="utf-8")
    run_fixture("dx_rows", product=product)


@pytest.mark.parametrize("detail", [False, True])
def test_dw1_stripe_poll(tmp_path, run_fixture, detail):
    stage = FLEX / "kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    start = source.index("__aicore__ inline bool FusedTrain::FindReadyDw1(")
    end = source.index("\n}", start) + 2
    prefix = "#define DEEPEP_MEGAMOE_TIMER 1\n" if detail else ""
    (tmp_path / "dw1_poll_device.hpp").write_text(prefix + source[start:end], encoding="utf-8")
    run_fixture("dw1_stripe", detail)
