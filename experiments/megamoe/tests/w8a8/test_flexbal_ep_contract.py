# Copyright (c) 2026, Lu Lu

"""Exercise the proportional routing oracle across the product EP range."""

import re
from pathlib import Path

import numpy as np
import pytest

from experiments.megamoe.tests.w8a8._sources import read_source

from deep_ep_experimental.megamoe.balancing_plan import (
    _proportional_source_quota,
    plan_from_quota,
    remap_physical_ids,
)


@pytest.mark.parametrize("ep", (2, 4, 8, 16, 32, 64, 128))
def test_proportional_remap_conserves_tokens_with_hot_and_empty_experts(ep):
    experts, tokens, topk = 256, 4096, 8
    home = experts // ep
    # Use a scalar hotspot shared by every rank. Routes remain unique within
    # each token, and one logical expert has no routes anywhere.
    rows = np.arange(tokens * (topk - 1)).reshape(tokens, topk - 1)
    ids = np.empty((ep, tokens, topk), dtype=np.int32)
    ids[:, :, 0] = 0
    ids[:, :, 1:] = 1 + (rows + np.arange(ep)[:, None, None]) % (experts - 2)
    source = np.stack([np.bincount(routes.ravel(), minlength=experts) for routes in ids])
    destination = np.zeros((experts, ep), dtype=np.int64)
    totals = source.sum(axis=0)
    destination[np.arange(experts), np.arange(experts) // home] = totals
    destination[0, 0] //= 2
    destination[0, -1] = totals[0] - destination[0, 0]

    copies = np.full((ep, min(home, 32)), -1, dtype=np.int32)
    copies[-1, 0] = 0
    quota = _proportional_source_quota(source, destination)
    capacity = int(destination.sum(axis=0).max())
    plan = plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity)

    physical_to_logical = np.concatenate((np.arange(experts).reshape(ep, home), copies), axis=1).ravel()
    received = np.zeros(ep * plan.physical_slots, dtype=np.int64)
    for rank, routes in enumerate(ids):
        physical = remap_physical_ids(plan, rank, routes)
        np.testing.assert_array_equal(physical_to_logical[physical], routes)
        received += np.bincount(physical.ravel(), minlength=received.size)
    np.testing.assert_array_equal(received.reshape(ep, plan.physical_slots), plan.execution_counts)
    np.testing.assert_array_equal(received.reshape(ep, plan.physical_slots).sum(axis=1), destination.sum(axis=0))
    assert sum(received) == ep * tokens * topk
    assert plan.contributors[-1] == ()

    with pytest.raises(ValueError, match="capacity"):
        plan_from_quota(source, copies, quota, home_experts=home, max_recv_tokens=capacity - 1)


def test_cross_core_bypass_release_fences():
    """Guard against removing DataSyncBarrier<MemDsbT::ALL>() around cross-core bypass flag releases."""
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    root = csrc / "kernels" / "mega_moe"
    common = root
    checks = [
        (
            root / "mega_moe_wave_a8w8.hpp",
            "void SetSharedFlag(SharedWaveFlag flag, uint32_t worker, int32_t value, bool fence = true)",
            ("if (fence) DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_token_dispatch.hpp",
            "WriteGmByPassDCache(countTableReady, static_cast<int32_t>(1));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "common" / "mega_moe_gradient_tiles.hpp",
            "WriteGmByPassDCache(handoff->aiv0Done, OwnerReplyFor(share, handoff->fold));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "common" / "mega_moe_gradient_tiles.hpp",
            "WriteGmByPassDCache(handoff->aiv0Done, int32_t(OwnerComplete));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_vector_backward.hpp",
            "WriteGmByPassDCache(pair->mine, int32_t(next + OwnerDpTail::bias));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            common / "common" / "gmm2_aiv_completion.hpp",
            "AscendC::WriteGmByPassDCache(submitted, sequence);",
            ("AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();",),
            1,
        ),
        (
            root / "mega_moe_w8a8_backward.hpp",
            "AscendC::AtomicAdd(pending.dx, int32_t(1));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_schedule_backward.hpp",
            "FlagAddress(DISPATCH_ROW_READY, e, row / plan.tileM)",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_schedule_backward.hpp",
            "AscendC::AtomicAdd(DzStripeReady(e, col / 256), static_cast<int32_t>(rows));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_requantize_backward.hpp",
            "AscendC::AtomicAdd(line, static_cast<int32_t>(pendingCount));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_vector_backward.hpp",
            "AscendC::AtomicAdd(HpStripeLine(e, col / 256U), static_cast<int32_t>(batch));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_gmm1_activation.hpp",
            "AscendC::AtomicAdd(flagBase, 1);",
            ("AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();",),
            2,
        ),
        (
            root / "stage" / "mega_moe_w8a8_schedule_backward.hpp",
            "AscendC::AtomicAdd(ready + DxDoneWord(coord.n()), int32_t(1));",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            2,
        ),
        (
            common / "stage" / "mega_moe_send_mask.hpp",
            "PublishExpertCounts(common, winRankAddr, config, scratch, ownedExpertBegin, ownedExpertNum, arrivalEpoch);",
            ("DataSyncBarrier<MemDsbT::ALL>();",),
            1,
        ),
    ]
    for path, anchor, needles, min_count in checks:
        lines = read_source(path).splitlines()
        hits = [i for i, line in enumerate(lines) if anchor in line]
        assert len(hits) == 1, f"{path.name}: expected 1 anchor match for {anchor!r}, got {len(hits)}"
        window = "\n".join(lines[max(0, hits[0] - 8) : min(len(lines), hits[0] + 6)])
        total = sum(window.count(n) for n in needles)
        assert total >= min_count, f"{path.name}: expected >= {min_count} DSB ALL fences around {anchor!r}"


def test_no_ddr_barriers_or_normal_grad_l2_and_aligned_planner_slices() -> None:
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    root = csrc / "kernels" / "mega_moe"
    common = root
    grad_tiles = (root / "common" / "mega_moe_gradient_tiles.hpp").read_text(encoding="utf-8")
    assert "CACHE_MODE_NORMAL" not in grad_tiles, "GradientTiles must bypass L2 on reused weight_grad_out"

    planner = (common / "moonep_rank.cpp").read_text(encoding="utf-8")
    assert "MemDsbT::DDR" not in planner
    assert "RankRouteSlice(N, route_core_num, combineAdmission ? topk : 1)" in planner

    for tree in (root,):
        _check_flag_acquires(tree)


def _check_flag_acquires(root):
    utils = read_source(root / "common" / "mega_moe_utils.hpp")
    for fn in ("WaitUntilGmFlagIsNonZero", "WaitUntilGmFlagEquals", "WaitUntilGmFlagAtLeast"):
        idx = utils.index(f"void {fn}(")
        body = utils[idx : utils.index("\n}", idx)]
        assert "DataSyncBarrier<AscendC::MemDsbT::ALL>();" in body, f"{fn} missing acquire DSB ALL"


def test_small_bs_early_gmm2_guard_and_owner_phase0_acquire() -> None:
    root = Path(__file__).resolve().parents[2] / "csrc" / "kernels" / "mega_moe"
    wave = (root / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "if (gap && produce && lagGmm2 && !stageActivation && wave >= gmm2Queue.depth &&" in wave
    assert "gmm2Position.expertIdx > waveEndPosition.expertIdx" in wave

    bwd = (root / "stage" / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    idx = bwd.index("if (ownerLane) {")
    snippet = bwd[idx : idx + 1200]
    assert "if (replayByExpert) {" in snippet, "ownerLane must acquire phase-0 peers whenever replayByExpert is set"
    assert "WaitReplaySource(r);" in snippet
    assert "DataSyncBarrier<MemDsbT::ALL>();" in snippet

    schedule = root / "stage" / "mega_moe_w8a8_schedule_backward.hpp"
    guard = wave.index("gmm2Position.expertIdx > waveEndPosition.expertIdx")
    assert guard < wave.index("while (!IsSameExpertTokenPosition(gmm2Position, waveEndPosition)")
    text = schedule.read_text(encoding="utf-8")
    start = text.index("void FusedTrain::WaitReplaySource(")
    wait = text[start : text.index("\n}", start)]
    assert (
        wait.index("ReadGmByPassDCache(signal)")
        < wait.index("DataSyncBarrier<MemDsbT::ALL>();")
        < wait.index("cached |= bit;")
    )


def test_flexbal_plan_round_trips_through_public_remapper():
    from deep_ep_experimental.megamoe.balancing_plan import FixedOwnerPlan
    from deep_ep_experimental.megamoe.balancing_plan import remap_physical_ids as public_remap
    from deep_ep_experimental.megamoe.balancing_plan import identity_plan

    counts = np.ones((2, 4), dtype=np.int32)
    plan = identity_plan(counts, home_experts=2, replica_slots=2, max_recv_tokens=8)
    assert isinstance(plan, FixedOwnerPlan)
    ids = np.arange(4, dtype=np.int32).reshape(2, 2)
    np.testing.assert_array_equal(public_remap(plan, 0, ids), [[0, 1], [4, 5]])


def test_acquire_fast_paths_have_dsb_all() -> None:
    """Every bypass-flag acquire fast path must issue DSB ALL before consuming payload."""
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    flex = csrc / "kernels" / "mega_moe"
    wave = (flex / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "DataSyncBarrier<MemDsbT::ALL>();\n                        RunSharedMxDown(true);" in wave

    gmm1 = read_source(flex / "stage" / "mega_moe_gmm1_activation.hpp")
    assert (
        "if (ready) {\n                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                        prefetchedGroup = mLoc / config.tileM;"
    ) in gmm1
    assert "if (newWave && nextInputReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();" in gmm1
    assert (
        "if (ReadGmByPassDCache(statusAddr) == roundTag) {\n"
        "                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                return;\n            }"
    ) in gmm1

    gmm2 = read_source(flex / "stage" / "mega_moe_gmm2_combine.hpp")
    assert (
        "if (ready) {\n                        AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n"
        "                        prefetchedGroup = group;"
    ) in gmm2
    assert "if (nextAReady) AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();" in gmm2

    bwd = (flex / "stage" / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    for fn_name in (
        "FusedTrain::WaitFlagValue(",
        "FusedTrain::WaitWorkers(",
        "FusedTrain::WaitReplayRows(",
        "FusedTrain::WaitDhpInput(",
        "FusedTrain::PrepareDPrefix(",
    ):
        start = bwd.index(fn_name)
        end = bwd.index("\n}", start)
        assert "DataSyncBarrier<MemDsbT::ALL>();" in bwd[start:end], f"{fn_name} missing acquire DSB ALL"
    db = _body(bwd, "FusedTrain::ComputeDBTiles(")
    assert _body(db, "if (dyReady)") == _ACQUIRE
    assert f"if (nextReady) {_ACQUIRE}" in db

    bf16 = csrc / "kernels" / "mega_moe"
    bf16_fwd = (bf16 / "catlass_gmm" / "mega_moe_bf16_catlass_impl.hpp").read_text(encoding="utf-8")
    assert (
        bf16_fwd.count(
            "AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n                AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();"
        )
        == 1
    )
    assert (
        "AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n                    AscendC::SyncFunc<AscendC::HardEvent::S_MTE2>();"
        in bf16_fwd
    )
    bf16_bwd = (bf16 / "catlass_gmm" / "mega_moe_bf16_catlass_impl_backward.hpp").read_text(encoding="utf-8")
    assert (
        "if (AscendC::ReadGmByPassDCache(slot) >= required) {\n                AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();\n                return;\n            }"
        in bf16_bwd
    )
    bf16_grad = (bf16 / "common" / "mega_moe_bf16_gradient_tiles.hpp").read_text(encoding="utf-8")
    assert "while (ReadGmByPassDCache(flag) != epoch) {}\n        DataSyncBarrier<MemDsbT::ALL>();" in bf16_grad
    assert "DataSyncBarrier<MemDsbT::ALL>();\n        return true;" in bf16_grad
    bf16_wave = (bf16 / "mega_moe_wave_bf16.hpp").read_text(encoding="utf-8")
    assert (
        "if (ReadGmByPassDCache(sig_addr) != cmp_val) {\n                DataSyncBarrier<MemDsbT::ALL>();\n                return;\n            }"
        in bf16_wave
    )


_KERNELS = Path(__file__).resolve().parents[2] / "csrc" / "kernels" / "mega_moe"
_STAGE = _KERNELS / "stage"
_ACQUIRE = "DataSyncBarrier<MemDsbT::ALL>();"


def _body(source, marker):
    """Isolate a single function, lambda or branch, ignoring whitespace and comments."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    assert code.count(marker) == 1, marker
    start = code.index("{", code.index(marker) + len(marker))
    depth = 1
    for i in range(start + 1, len(code)):
        depth += (code[i] == "{") - (code[i] == "}")
        if not depth:
            return " ".join(code[start + 1 : i].split())
    raise AssertionError(f"Unclosed block after {marker}")


def test_early_dy_and_deferred_x_acquire_before_load():
    code = (_STAGE / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    consume = _body(code, "FusedTrain::ConsumeGradientTiles(")
    dy = _body(consume, "if (dyReady)")
    assert dy.startswith(f"PipeBarrier<PIPE_ALL>(); {_ACQUIRE} PrepareDExpert(e, true);")
    assert _ACQUIRE not in _body(consume.split("bool dyReady = true;")[1], "for (uint32_t r = 0; r < m; r += 256U)")

    # Only row-ready X is deferred. Both quantizers acquire each group before its first DMA.
    assert "UsesReplayRowReady(e) && !xReady(e)) deferredX = e;" in consume
    assert "PrepareXExpert(deferredX, false);" in _body(
        consume, "if (!sub && deferredX != UINT32_MAX && xReady(deferredX))"
    )
    assert "!forward && UsesReplayRowReady(e)" in _body(code, "FusedTrain::PrepareXExpert(")
    assert _body(code, "FusedTrain::WaitReplayRows(").endswith(f"}} {_ACQUIRE}")
    quant = (_STAGE / "mega_moe_w8a8_requantize_backward.hpp").read_text(encoding="utf-8")
    for name in ("RequantizeTokenTiles", "RequantizeToken"):
        body = _body(quant, f"FusedTrain::{name}(")
        assert body.index("if (waitReplay &&") < body.index("WaitReplayRows(") < body.index("DataCopyPad(")


def test_backward_gradient_acquires_are_on_success_only():
    code = (_STAGE / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    for name in ("CanBorrowDw2", "CanBorrowSharedGradient"):
        assert _ACQUIRE not in _body(code, f"FusedTrain::{name}(")
    dhp = _body(code, "FusedTrain::WaitDhpInput(")
    assert f"); {_ACQUIRE} RunGradientJob(params, dw2Job_, donor, 1);" in dhp
    shared = _body(code, "FusedTrain::RunSharedGradient(")
    assert shared.startswith(f"PipeBarrier<PIPE_ALL>(); {_ACQUIRE}")

    dw2 = _body(code, "FusedTrain::WaitDw2InputsWithDw1(")
    wait = _body(dw2, "const auto waitProducers =")
    assert wait.count(_ACQUIRE) == 1
    assert f"RetireBorrowedFix(credit); }} if (lines.count) {_ACQUIRE} return lines.count ==" in wait
    assert _ACQUIRE not in _body(wait, "while (!lines.Reached(ReadGmByPassDCache(ptr)))")

    local = _body(code, "FusedTrain::TryRunLocalDw1(")
    assert _ACQUIRE not in _body(local, "while (local.xReady < GetBlockNum())")
    assert f"); {_ACQUIRE} RunGradientJob(MakeDw1Params(e, k), local.job, e, 0);" in local
    dw1 = _body(code, "FusedTrain::RunReadyDw1Tile(")
    assert f"MakeDw1Params(e, k); {_ACQUIRE} RunGradientJob(dw1Params, job, e, 0, pending);" in dw1
    stripe = _body(dw1, "if (DzStripes())")
    assert stripe.endswith(f"if (nextReady) {_ACQUIRE}")
    assert dw1.index("DzStripeReady(") < dw1.index("if (nextReady)") < dw1.index("cubeGemm->PrefetchNext(")


def test_dx_and_dp_send_acquires_follow_successful_probes():
    code = (_STAGE / "mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    tile = _body(code, "FusedTrain::SendNextDxTile(")
    assert "WaitFlagValue(DX_SEQUENCE," in _body(tile, "if (wait)")
    assert f"return false; }} else {{ {_ACQUIRE} }}" in tile
    assert tile.index("ReadGmByPassDCache(") < tile.index(_ACQUIRE) < tile.index("SendTile(")
    group = _body(code, "FusedTrain::SendNextDxRowGroup(")
    band = _body(group, "if (band.count)")
    assert _ACQUIRE not in _body(band, "while (true)")
    assert f"}} }} {_ACQUIRE} SendDxRows(" in band
    wait = _body(band, "while (ReadGmByPassDCache(counters + 1) < columns)")
    assert f"{_ACQUIRE} dp->readyProducers = VCores();" in wait
    assert wait.index("FlagAddress(DZ_DONE,") < wait.index(_ACQUIRE) < wait.index("ComputeDp(")
    assert band.count(_ACQUIRE) == 2


def test_shared_down_and_input_handshake_acquire_before_load():
    code = (_STAGE / "mega_moe_unpermute.hpp").read_text(encoding="utf-8")
    tokens = _body(code, "void UnpermuteTokens(")
    fast = "if (!groupReady && ReadGmByPassDCache(context.sharedDownReady"
    assert _body(tokens, fast) == f"{_ACQUIRE} groupReady = true;"
    assert tokens.index(fast) < tokens.index("DataCopy(sharedBuf, sharedGm[")
    assert "WaitUntilGmFlagAtLeast(context.sharedDownReady" in _body(tokens, "if (!sharedIssued)")
    utils = read_source(_STAGE.parent / "common/mega_moe_utils.hpp")
    sync = _body(utils, "template <bool Aiv1Only>")
    arrival = "SyncTopkValidIndexSendCores(sendCoreSyncPtr, syncJob, ++phase);"
    assert sync.count(arrival) == 2 and sync.endswith(arrival)
    assert _body(utils, "void SyncTopkValidIndexSendCores(").endswith(_ACQUIRE)


def test_p2_host_and_diagnostic_guards() -> None:
    """Verify diagnostic stageActivation guard, 32B planner alignment checks, and late generation increments."""
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    wave = (csrc / "kernels" / "mega_moe" / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "if (!lagGmm2 && !stageActivation) finishWave(wave, current);" in wave

    bal = (csrc / "balance.cpp").read_text(encoding="utf-8")
    assert "(reinterpret_cast<uintptr_t>(t->data_ptr()) % 32) == 0" in bal

    bwd_path = csrc / "backward_w8a8.cpp"
    bwd_cpp = bwd_path.read_text(encoding="utf-8")
    gen_pos = bwd_cpp.index("a.generation = ++generation_;")
    alloc_pos = bwd_cpp.index("AllocateW8A8Timer(")
    launch_pos = bwd_cpp.index("mega_moe_w8a8_backward_do(")
    assert alloc_pos < gen_pos < launch_pos, f"{bwd_path}: generation_ must increment after checks/allocations"
