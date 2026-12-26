"""Host-only coverage tests. FLEXBAL_TEST_META adds actual frozen placement matrices."""
import importlib.util
import os
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent


def helpers(file):
    spec = importlib.util.spec_from_file_location(file, HERE / (file + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fixture", [
    "flex_backward_pipeline", "early_guest_dx", "cube_schedule", "dz_done_readiness", "vector_pipeline",
    "dx_teams", "owner_sum", "dy_pipe", "hp_pipe",
])
def test_backward_device_cursors(tmp_path, fixture):
    _run_device_fixture(tmp_path, fixture)


@pytest.mark.parametrize("detail", [False, True])
@pytest.mark.parametrize("train_only,product", [(False, False), (True, False), (True, True)])
def test_backward_dp_overlap(tmp_path, detail, train_only, product):
    """Execute the actual page, donation, dX poll and scatter loops on the host."""
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage"
    vector = (stage / "mega_moe_w8a8_vector_backward.hpp").read_text(encoding="utf-8")
    send = (stage / "mega_moe_w8a8_send_backward.hpp").read_text(encoding="utf-8")
    # Include the production dP cache and storage selection before the loops.
    first = vector.index("__aicore__ inline bool CacheDpProducts(")
    end = vector.index("\n}", vector.index("__aicore__ inline uint64_t DpHighPlane(")) + 2
    definitions = ["#define DEEPEP_MEGAMOE_TRAIN_ONLY 1"] if train_only else []
    definitions.append(vector[first:end])
    for source, name in ((send, "LoadFlexDpMaps"), (send, "SendFlexDpRows"), (vector, "ComputeFlexDp")):
        start = source.index(f"__aicore__ inline void FusedTrain::{name}(")
        definitions.append(source[start:source.index("\n}", start) + 2])
    (tmp_path / "dp_overlap_device.hpp").write_text("\n".join(definitions), encoding="utf-8")
    _run_device_fixture(tmp_path, "dp_overlap", detail, product=product)


@pytest.mark.parametrize("detail", [False, True])
def test_forward_fix_carry(tmp_path, detail):
    _run_device_fixture(tmp_path, "fix_carry", detail)


@pytest.mark.parametrize("ub", [196608, 253952])
@pytest.mark.parametrize("product", [False, True])
def test_forward_shared_early(tmp_path, ub, product):
    # Execute the real reduction, waits, UB offsets and suffix on host mocks.
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage/mega_moe_w8a8_unpermute_forward.hpp"
    source = stage.read_text(encoding="utf-8")
    (tmp_path / "shared_early_device.hpp").write_text(source, encoding="utf-8")
    (tmp_path / "shared_early_ub.hpp").write_text(f"#define TEST_UB_SIZE {ub}U\n", encoding="utf-8")
    _run_device_fixture(tmp_path, "shared_early", product=product)


def test_forward_burst8(tmp_path):
    # Compile the real initial probes, GMM1/GMM2 lookahead and same-peer put loop.
    stages = HERE.parents[1] / "csrc/kernels/mega_moe/stage"
    for n, name in enumerate(("gmm1_activation", "gmm2_combine"), 1):
        source = (stages / f"mega_moe_{name}.hpp").read_text(encoding="utf-8")
        end = source.index("if (ready) blockMmad.PrefetchTile")
        start = source.rindex("bool ready = false;", 0, end)
        (tmp_path / f"probe{n}.inc").write_text(source[start:end], encoding="utf-8")
        if n == 1:
            lookahead = source.index("const uint32_t nextIdx = loopIdx + config.blockNum;", end)
            finish = source.index("\n        if (eagerPublish) {", lookahead)
            (tmp_path / "gmm1_next.inc").write_text(source[lookahead:finish], encoding="utf-8")
            wait = source.index("uint32_t waveIdx = mLoc / config.tileM;", end)
            (tmp_path / "gmm1_wait.inc").write_text(
                source[wait:source.index("\n        if (eagerPublish) {", wait)], encoding="utf-8")
            status = source.index("__aicore__ inline void WaitGmm1TileStatus(")
            (tmp_path / "gmm1_status.inc").write_text(source[status:source.index("\n}", status) + 2], encoding="utf-8")
        else:
            helper = source.index("template <typename Config>\n__aicore__ inline int32_t Gmm2InputTarget(")
            (tmp_path / "gmm2_target.inc").write_text(source[helper:source.index("\n}", helper) + 2], encoding="utf-8")
            # Include the reset even on iterations where the next stripe isn't visible.
            lookahead = source.index("prefetchedGroup = noGroup;", end)
            (tmp_path / "gmm2_next.inc").write_text(source[lookahead:source.index("\n#endif", lookahead)], encoding="utf-8")
    _run_device_fixture(tmp_path, "burst8")


def test_forward_route_split(tmp_path):
    _run_device_fixture(tmp_path, "route_split")


def test_forward_gmm2_lag(tmp_path):
    _run_device_fixture(tmp_path, "gmm2_lag")


def test_forward_peer_cut(tmp_path):
    _run_device_fixture(tmp_path, "peer_cut")


def test_forward_replica_window(tmp_path):
    _run_device_fixture(tmp_path, "replica_window")


def test_forward_save_batch(tmp_path):
    # Compile the real save path including the legacy fallback. Stub only
    # the hardware vector ops and AscendC DMA/event primitives on the host.
    device = HERE.parents[1] / "csrc/kernels/mega_moe"
    encoder = (device / "epilogue/block_saved_gate_up_mxfp8.hpp").read_text(encoding="utf-8")
    stage = (device / "stage/mega_moe_gmm1_activation.hpp").read_text(encoding="utf-8")
    head = encoder[encoder.index("namespace MegaMoeBF16Impl"):encoder.index("    __aicore__ inline void ComputeClipMasks")]
    store = encoder[encoder.index("    __aicore__ inline void Store("):encoder.index("    __aicore__ inline void Quantize(")]
    entry = stage[stage.index("__aicore__ inline bool SaveCanonicalGateUp("):]
    stub = """
    void ComputeClipMasks(LocalTensor<int16_t> g, LocalTensor<int16_t> u, uint16_t rows, uint16_t cols, float limit) {
        Masks(g, u, gateHigh_, upLow_, upHigh_, rows, cols, limit);
    }
"""
    (tmp_path / "save_batch_device.hpp").write_text(
        head + stub + store + "}; }\n" + entry[:entry.index("\n}") + 2], encoding="utf-8")
    _run_device_fixture(tmp_path, "save_batch")


def test_forward_save_batch_mx_groups():
    """Whole-row batching preserves MX32 scales, RINT saturation and raw clip bits."""
    torch = pytest.importorskip("torch")
    from experiments.megamoe.tests.bf16.npu_baseline import _mxfp8_saved_roundtrip

    def pack(values):
        rows = values.reshape(2, -1, 8, 32)
        maximum = rows.float().abs().amax(-1, keepdim=True)
        bits = maximum.contiguous().view(torch.int32)
        raw_biased = bits >> 23
        ceiled_biased = (bits + 0x001FFFFF) >> 23
        scales = torch.where(raw_biased == 255, 255, (ceiled_biased - 8).clamp_min(0))
        inv_scales = torch.where(scales == 255, 255, 254 - scales)
        factor = torch.where(scales == 0, 0.0, torch.exp2(inv_scales.float() - 127.0)).bfloat16()
        data = (rows * factor).bfloat16().float().clamp(-448, 448).to(torch.float8_e4m3fn)
        scale_val = torch.where(scales == 255, float("nan"), torch.exp2(scales.float() - 127.0))
        decoded = (data.float() * scale_val).bfloat16().reshape_as(values)
        assert torch.equal(decoded, _mxfp8_saved_roundtrip(values))
        gate, up = values
        masks = torch.stack([gate > 1, up < -1, up > 1])
        return data.view(torch.uint8), scales.byte(), masks

    generator = torch.Generator().manual_seed(1216)
    for size in (1, 63, 64, 65, 119, 128):
        x = torch.randn((2, size, 256), generator=generator).bfloat16()
        x[:, :, :32] = 0
        x[:, :, 32:36] = torch.tensor([1., -1., 1.9921875, -1.9921875])
        x[:, :, 64:66] = torch.tensor([448., -508.])
        # Canonical order is independent of the on-device, wave-ordered chunks.
        order = torch.randperm(size, generator=generator)
        reference = pack(x[:, order])
        batches = [pack(chunk) for chunk in x.split(64, dim=1)]
        for expected, pieces in zip(reference, zip(*batches)):
            assert torch.equal(torch.cat(pieces, dim=1)[:, order], expected)


def test_forward_dispatch_meta_batch(tmp_path):
    _run_device_fixture(tmp_path, "dispatch_meta_batch")


@pytest.mark.parametrize("detail", [False, True])
def test_fused_timer_records(tmp_path, detail):
    # Compare every cycle read, synchronization and GM write in order.
    reference = _run_device_fixture(tmp_path, "timer_records", detail)
    outlined = _run_device_fixture(tmp_path, "timer_records", detail, product=True)
    assert reference and reference == outlined


@pytest.mark.parametrize("product", [False, True])
def test_weight_output_dispatch(tmp_path, product):
    # Only the GEMM math is mocked. Compile the actual weight dispatch and
    # verify the selected result type, coordinates and transpose option.
    device = HERE.parents[1] / "csrc/kernels/mega_moe/catlass_gmm"
    code = (device / "mega_moe_w8a8_catlass_backward.hpp").read_text(encoding="utf-8")
    start = code.index("    __aicore__ inline void RunWeightPublishRange(")
    start = code.rindex("    template <class PublishTile>", 0, start)
    end = code.index("\n};", start)
    (tmp_path / "weight_dispatch.hpp").write_text(code[start:end], encoding="utf-8")
    _run_device_fixture(tmp_path, "weight_dispatch", product=product)


def test_fused_owner_drain(tmp_path):
    _run_device_fixture(tmp_path, "owner_sum", product=True)


@pytest.mark.parametrize("product", [False, True])
def test_replica_dy_dispatch(tmp_path, product):
    """Run the actual W2/dY scheduler with host event and publication checks."""
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    start = source.index("__aicore__ inline uint32_t FusedTrain::DispatchTiles(")
    end = source.index("\n}", start) + 2
    (tmp_path / "dispatch_tiles.inc").write_text(source[start:end], encoding="utf-8")
    start = source.rindex("const uint32_t home =", 0, source.index("const bool interleaveW2 ="))
    # Bound both slices by W2/dY operations, independent of surrounding replay and AIV0 work.
    plan = "PrepareWavePlans();"
    end = source.index(plan, start) + len(plan)
    dispatch = source.index("if (interleaveW2) {", end)
    last_call = source.index("DispatchTiles(0U, a.experts, 0U);", dispatch)
    finish = source.index("}", last_call) + 1
    (tmp_path / "dispatch_passes.inc").write_text(source[start:end] + "\n" + source[dispatch:finish], encoding="utf-8")
    _run_device_fixture(tmp_path, "replica_dy", product=product)


@pytest.mark.parametrize("product", [False, True])
def test_dx_ready_rows(tmp_path, product):
    """Use actual dX selection, ready counters and per-lane cursor on both shapes."""
    device = HERE.parents[1] / "csrc/kernels/mega_moe"
    header = (device / "mega_moe_w8a8_backward.hpp").read_text(encoding="utf-8")
    schedule = (device / "stage/mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    names = ("SaveMode", "DispatchBf16", "UsesBackwardUdma", "UsesReplicaSchedule",
             "UsesFlexVectorPath", "FlexPipeline", "UsesWholeDxRows", "UsesUdmaDxHalves", "UsesDxPutWindows",
             "UsesFlexTrainingProfile", "UsesAlignedFullDxReplay", "UsesDxTeam16", "UsesDxTeamBurst", "UsesDxTeams",
             "DxWindowPeers", "UsesXStripes")
    methods = []
    for name in names:
        result = "uint32_t" if name in ("SaveMode", "DxWindowPeers") else "bool"
        start = header.index(f"    __aicore__ inline {result} {name}(")
        methods.append(header[start:header.index("\n    }", start) + 6])
    start = header.index("    struct DpDuringDxDrain")
    methods.append(header[start:header.index("    __aicore__ inline void ComputeDBTiles", start)])
    (tmp_path / "dx_methods.hpp").write_text("\n".join(methods), encoding="utf-8")
    start = schedule.index("__aicore__ inline bool FusedTrain::SendFlexDxGroup(")
    end = schedule.index("\n}", schedule.index("FusedTrain::SendNextDxRowGroup(", start)) + 2
    replay = []
    for name in ("PeerwiseSourceReady", "UsesReplayRowReady"):
        index = schedule.index(f"__aicore__ inline bool FusedTrain::{name}(")
        replay.append(schedule[index:schedule.index("\n}", index) + 2])
    (tmp_path / "dx_rows_device.hpp").write_text("\n".join([*replay, schedule[start:end]]), encoding="utf-8")
    _run_device_fixture(tmp_path, "dx_rows", product=product)


def _run_device_fixture(tmp_path, fixture, detail=False, product=False):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    exe = tmp_path / ("pipeline.exe" if os.name == "nt" else "pipeline")
    command = [compiler] if compiler else [zig, "c++"]
    extra = ["-DDEEPEP_MEGAMOE_TIMER_DETAIL"] if detail else []
    if product:
        extra.append("-DDEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY=1")
    if fixture in ("db_retire", "dw1_stripe", "save_batch", "dp_overlap", "shared_early", "dx_rows", "weight_dispatch", "replica_dy"):
        extra.append("-I" + str(tmp_path))
    if fixture in ("db_retire", "peer_cut", "dx_rows", "timer_records", "replica_dy"):
        extra.extend(["-iquote", str(HERE.parents[3])])
    if fixture in ("dx_teams", "owner_sum", "burst8"):
        headers = (("mc2_common/mc2_kernel_utils.hpp", "timer/ascend_timer_device.hpp")
                   if fixture == "owner_sum" else ("shmem.h",))
        for name in ("kernel_operator.h", *headers):
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).touch()
        extra.append("-I" + str(tmp_path))
    # Zig c++ -O2 sets NDEBUG. The host fixtures check device invariants with assert.
    subprocess.run([*command, "-std=c++17", "-O2", "-UNDEBUG", *extra, "-I" + str(HERE.parents[1] / "csrc"),
                    str(HERE / f"{fixture}_test.cpp"), "-o", str(exe)], check=True, timeout=120)
    return subprocess.run([str(exe)], check=True, timeout=45,
                          stdout=subprocess.PIPE if fixture == "timer_records" else None).stdout


@pytest.mark.parametrize("detail", [False, True])
def test_dw1_stripe_poll(tmp_path, detail):
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    start = source.index("__aicore__ inline bool FusedTrain::FindReadyDw1(")
    end = source.index("\n}", start) + 2
    prefix = "#define DEEPEP_MEGAMOE_TIMER 1\n" if detail else ""
    (tmp_path / "dw1_poll_device.hpp").write_text(prefix + source[start:end], encoding="utf-8")
    _run_device_fixture(tmp_path, "dw1_stripe", detail)


def test_physical_wave_coverage():
    """Replay row-group ownership independent of hardware timings, including partial groups."""
    fwd = helpers("test_forward_pipeline")
    placement = helpers("test_owner_cost")
    rng = random.Random(1214)
    for name, initial in placement.cases():
        plans = [initial]
        alternative = placement.oc.owner_cost(initial)
        if not np.array_equal(initial, alternative):
            plans.append(alternative)
        for a in plans:
            for rank in range(32):
                home = a[rank * 8:rank * 8 + 8, rank]
                guests = a[np.arange(256)//8 != rank, rank]
                counts = np.r_[home, guests[guests > 0]]
                assert len(counts) <= 16
                groups = fwd.groups(counts)
                # A split final GMM1 wave and the six-group Dispatch cursor
                # must name identical rows even with holes in the home slots.
                produced, returned = [], []
                while len(produced) < len(groups):
                    index = len(produced)
                    width = 3 if len(groups) - index <= 6 else 6
                    produced.extend(groups[index:index + width])
                pending = 0
                for wave, first in enumerate(range(0, len(groups), 6)):
                    rows = groups[first:first + 6]
                    order, mask = fwd.turns(len(rows), [rng.randrange(5) for _ in rows], 2 + wave % 2)
                    assert not mask
                    for i, _ in order:
                        returned.append(rows[i])
                        # Rotated ownership sends at most ceil(valid / 32)
                        # rows per worker. Include one in-flight GET window.
                        pending += (rows[i][2] + 31) // 32
                        assert pending <= 192 and pending + 24 <= 216
                    if (wave + 1) % 4 == 0 or first + len(rows) == len(groups):
                        pending = 0
                assert pending == 0 and sorted(returned) == produced == groups, (name, rank)
                assert sum(n for _, _, n in returned) == int(a[:, rank].sum())
                # dP cannot borrow a page across a nonaligned home/guest split.
                split, total = int(sum(home)), int(sum(counts))
                first_guest = (split + 1023) // 1024 * 1024
                pages = list(range(first_guest, total - 1023, 1024)) + list(range(0, split - 1023, 1024))
                pages = pages[:rng.randrange(len(pages) + 1)]
                done = np.zeros(total, dtype=np.uint8)
                for page in pages:
                    assert page >= split or page + 1024 <= split
                    done[page:page+1024] += 1
                for start in range(0, total, 1024):
                    if start not in pages:
                        done[start:start+1024] += 1
                assert np.all(done == 1), (name, rank, split, total)


def test_db_delayed_publication(tmp_path):
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage"
    source = (stage / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    start = source.index("    auto retirePendingDb =")
    end = source.index("\n    };", start) + 7
    (tmp_path / "retire.hpp").write_text(source[start:end], encoding="utf-8")
    _run_device_fixture(tmp_path, "db_retire")


def test_g2_sequence_slot_isolation():
    """Verify G2_SEQUENCE handoff slots 0..5 cannot alias DB_SEQUENCE and host/device replay flags align."""
    stage = HERE.parents[1] / "csrc/kernels/mega_moe/stage/mega_moe_w8a8_schedule_backward.hpp"
    source = stage.read_text(encoding="utf-8")
    # Both ownerDp (slots 2,3,5) and ownerFold (slot 4) must require a.experts >= 6U.
    dp_decl = source[source.index("const bool ownerDp ="):source.index(";", source.index("const bool ownerDp ="))]
    fold_decl = source[source.index("const bool ownerFold ="):source.index(";", source.index("const bool ownerFold ="))]
    assert "a.experts >= 6U" in dp_decl, dp_decl
    assert "a.experts >= 6U" in fold_decl, fold_decl
    # Verify FlagAddress non-overlap for every legal experts >= 6.
    for experts in (6, 8, 16, 32):
        vcores = 64
        g2_lines = {(2 * experts + e) * vcores + w for e in range(6) for w in range(vcores)}
        db_lines = {(3 * experts + e) * vcores + w for e in range(experts) for w in range(vcores)}
        assert g2_lines.isdisjoint(db_lines), (experts, len(g2_lines & db_lines))
    # Verify a.pipeline zeroing matches backward.cpp has_replay_flags.
    assert "const bool hasReplayFlags = shared || (SaveMode() == kSaveNone && a.replaySourceX);" in source

