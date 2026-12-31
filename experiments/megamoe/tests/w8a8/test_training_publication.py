# Copyright (c) 2026, Lu Lu

"""Cross-core publication contracts shared by the training entry points."""

from pathlib import Path

from experiments.megamoe.tests.w8a8._sources import read_source


CSRC = Path(__file__).resolve().parents[2] / "csrc"
BF16 = CSRC / "kernels" / "mega_moe"
NATIVE = BF16


def test_bf16_active_table_precedes_peer_notification_and_owner_read():
    text = (BF16 / "mega_moe_bf16_backward.hpp").read_text(encoding="utf-8")
    replay = text[text.index("::PublishReplay()") : text.index("::FetchReplay()")]
    assert (
        replay.index("gradients_.Begin(")
        < replay.index("SyncAll<true>()")
        < replay.rindex("CrossRankSyncInWorldSize()")
    )
    process = text[text.index("::Process(bool dyPublishedDuringShared") :]
    start = process.index("const bool publishActive = gradients_.map && !DenseXRelayPipe()")
    publish = process.index("gradients_.Begin(", start)
    sync = process.index("if (!dyPublishedDuringShared || publishActive) SyncAll<true>()", publish)
    assert sync < process.index("if (!DenseXRelayPipe()) CrossRankSyncInWorldSize()", start)
    # Both split-vector schedules publish the same slot before the owner can collect.
    assert text.count("Aiv0CrossRankSync(2U)") == 2
    acquire = process.index("WaitUntilGmFlagAtLeast(Aiv0Arrivals(2U), static_cast<int32_t>(2U * blockNum_))")
    assert (
        process.index("deferredSharedGrads || doDispatchedDuringShared") < acquire < process.index("gradients_.Reduce(")
    )


def test_counter_and_fix_publication_order():
    for path, anchor in (
        (BF16 / "stage/mega_moe_gmm2_combine.hpp", "AscendC::AtomicAdd(gmmAddrInfo.combineRowsReady + pendingFixGroup"),
        (BF16 / "mega_moe_bf16_backward.hpp", "AtomicAdd(doReleased,"),
        (BF16 / "epilogue/block_epilogue_swiglu_bf16.hpp", "AscendC::AtomicAdd(groupFlagListGmAddr_"),
    ):
        lines = read_source(path).splitlines()
        (index,) = (i for i, line in enumerate(lines) if anchor in line)
        for offset in (-1, 1):
            assert "MemDsbT::ALL>" in lines[index + offset], (path, anchor, offset)
    for path in (BF16 / "common/mega_moe_fix_carry.hpp",):
        text = read_source(path)
        start = text.index("AscendC::WaitFlag<AscendC::HardEvent::FIX_S>")
        batch = text[start : text.index("count = 0;", start)]
        assert batch.index("MemDsbT::ALL>") < batch.index("if (tag)") < batch.rindex("MemDsbT::ALL>")


def test_native_lagged_wave_is_finished_once():
    wave = (BF16 / "mega_moe_wave_a8w8.hpp").read_text(encoding="utf-8")
    assert "gmm2Queue.Advance(wave, current, retiredEarly, finishWave);" in wave
    assert "gmm2Queue.Drain(wave, finishWave);" in wave
    assert "if (!lagGmm2 && !stageActivation) finishWave(wave, current);" in wave
