"""Exercise the W8A8 peer iterator and its unsaved dY caller without a device."""

from pathlib import Path
import os
import shutil
import subprocess

import pytest


CSRC = Path(__file__).resolve().parents[2] / "csrc"
REPO = Path(__file__).resolve().parents[4]


def _compile_and_run(tmp_path: Path, source: str, extra_includes: list[Path]):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    src_file = tmp_path / "harness.cpp"
    src_file.write_text(source, encoding="utf-8")
    exe = tmp_path / ("harness.exe" if os.name == "nt" else "harness")
    cmd = [compiler] if compiler else [zig, "c++"]
    inc_flags = [f"-I{p}" for p in extra_includes]
    subprocess.run(
        [*cmd, "-std=c++17", "-O2", "-UNDEBUG", *inc_flags, str(src_file), "-o", str(exe)], check=True, timeout=120
    )
    subprocess.run([str(exe)], check=True, timeout=45)


def test_replay_continuation_skips_all_synchronous_peers():
    root = CSRC / "kernels/mega_moe"
    replay = (root / "mega_moe_w8a8_backward.hpp").read_text(encoding="utf-8")
    start = replay.index("FusedTrain::ReplaySourceRows(")
    # A second remote span can require a continuation after all same-node
    # spans (including non-self peers) have already published their counts.
    remote = replay.index("initial->more = true;", start)
    guard = replay.index("if (!Prefetch && initial) return;", remote)
    copy = replay.index("copyBatch(base + row,", remote)
    publish = replay.index("PublishReplayRows(expert, first, end - first)", remote)
    assert guard < copy < publish


def test_sparse_backward_stage_ownership(tmp_path):
    root = CSRC / "kernels/mega_moe"
    schedule = (root / "stage/mega_moe_w8a8_schedule_backward.hpp").read_text(encoding="utf-8")
    start = schedule.index("template <bool Dy, class Visit>")
    end = schedule.index("\n}", start) + 2
    (tmp_path / "iterator.inc").write_text(schedule[start:end], encoding="utf-8")
    start = schedule.index("const uint32_t dyLanes =", end)
    end = schedule.index("PublishFlag(DISPATCH_EXPERT_DONE", start)
    (tmp_path / "unsaved.inc").write_text(schedule[start:end], encoding="utf-8")
    raw = (root / "mega_moe_w8a8_backward.hpp").read_text(encoding="utf-8")
    raw = raw[: raw.index("if (!a.replayRows ||", raw.index("FusedTrain::PrepareRawRows("))]
    raw = raw[raw.rindex("if (a.replaySourceX) {") :]
    # Only whole-rank copies may fall through to the separate quantization loop.
    raw += "\nassert(replayed.size() == 1 && replayed[0] == UINT32_MAX);\n"
    (tmp_path / "raw_replay.inc").write_text(raw, encoding="utf-8")
    send = (root / "stage/mega_moe_w8a8_send_backward.hpp").read_text(encoding="utf-8")
    start = send.index("const uint32_t sparseLanes =", send.index("FusedTrain::SendDxRows("))
    start = send.rindex("#ifdef DEEPEP_MEGAMOE_UDMA", 0, start)
    end = send.index("const uint32_t gFirst =", start)
    (tmp_path / "dx_ranges.inc").write_text(send[start:end], encoding="utf-8")
    source = r"""
#include <cassert>
#include <vector>
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#define __aicore__
#define DEEPEP_MEGAMOE_UDMA 1
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#include "kernels/mega_moe/common/mega_moe_udma_qp.hpp"
#include "kernels/mega_moe/common/mega_moe_replay_peer_range.hpp"

using namespace MegaMoeTransport;
using U = uint32_t;
namespace MegaMoeTrainTimer { constexpr U AIV_BW_REDISPATCH_X = 0; }
struct MegaMoeTrainTimerFixedScope { MegaMoeTrainTimerFixedScope(void*, U) {} };
struct FusedTrain {
    struct { U world, udmaStages, rank = 0, ranksPerNode = 8, maps = 0, mapStride = 1, saveMode = 0,
               experts = 3, replaySourceX = 1, dispatchQpPlan = 0; } a;
    U worker = 0;
    static constexpr U workers = 32, perPeer = 65;
    std::vector<U> count, replayed;
    U GetBlockNum() const { return workers; }
    bool HasSavedGateUp(U) const { return false; }
    template <class Args> bool UsesWaveBackwardParams(const Args&) const { return false; }
    U Begin(U) const { return 0; }
    U Rows(U e) const { return e == 1 ? 0 : a.world * perPeer; }
    U I32(U, uint64_t row) const { return row / perPeer; }
    U BackwardUdmaQueue() const {
        return MegaMoeImpl::W8A8UdmaQueueForOwner(worker, a.rank, a.world, a.ranksPerNode, workers);
    }
    template<bool Dy = false, class Visit> void ForEachExpertPeerRange(U, U, U, const Visit&) const;
    template<bool Dy> void checkSparsePeers() {
        count.assign(Rows(0), 0);
        for (worker = 0; worker < workers; ++worker) {
            const U owner = W8A8GetSourceWorker(a, worker, workers, Dy ? BackwardDispatch : BackwardRedispatch);
            U selfVisits = 0;
            ForEachExpertPeerRange<Dy>(0, owner, workers, [&](U p, U first, U end) {
                assert(first < end && first / perPeer == p && (end - 1U) / perPeer == p);
                if (p == a.rank) {
                    const auto band = MegaMoeImpl::GetBalancedTokenRange(perPeer, owner, workers);
                    assert(first == p * perPeer + band.start && end - first == band.count);
                    ++selfVisits;
                } else {
                    const auto mask = MegaMoeUdmaPlan::TokenPeerMask(a.rank, p, a.world, a.ranksPerNode, workers, 4U);
                    assert(mask & (1ULL << BackwardUdmaQueue()));
                }
                for (U i = first; i < end; ++i) assert(++count.at(i) == 1);
            });
            assert(selfVisits == 1);
        }
        for (U n : count) assert(n == 1);
    }
    void DispatchDy(U, U first, U n, U&, bool remote) {
        const U p = first / perPeer, lanes = SparseQpLanes(a.udmaStages);
        if (lanes && (a.udmaStages & BackwardDispatch)) {
            if (remote) {
                auto mask = MegaMoeUdmaPlan::TokenPeerMask(a.rank, p, a.world, 8, workers, lanes);
                assert(mask & (1ULL << BackwardUdmaQueue()));
            }
        } else {
            const U parts = workers / a.world, share = (perPeer + parts - 1) / parts;
            assert(worker == p * parts + (first % perPeer) / share);
            assert(first % perPeer == (worker % parts) * share);
        }
        for (U i = first; i < first + n; ++i) assert(++count.at(i) == 1);
    }
    void ReplaySourceRows(U w, U size, U e, bool wide = false) {
        assert(w == worker && size == workers && wide == (e != UINT32_MAX));
        replayed.push_back(e);
    }
    void replay() {
        void* timer_ = nullptr;
#include "raw_replay.inc"
    }
    void checkDx(U chunkRows, U group) {
        count.assign(chunkRows, 0);
        auto rec = [&](U row, U) { assert(row < chunkRows); return row / group; };
        const bool sparse = SparseQpLanes(a.udmaStages) && (a.udmaStages & BackwardCombine);
        const bool sparseSinglePeer = false;
        for (worker = 0; worker < (sparse ? workers : 1U); ++worker) {
#include "dx_ranges.inc"
                assert(end == chunkRows || rec(end, 0) != target);
                for (U i = first + subStart; i < first + subStart + span; ++i) {
                    assert(rec(i, 0) == target && ++count.at(i) == 1);
                }
                first = end;
            }
        }
        for (U n : count) assert(n == 1);
    }
    void run() {
        count.resize(Rows(0));
        for (; worker < workers; ++worker) {
            U e = 0, ping = 0, firstTask = W8A8GetSourceWorker(a, worker, workers, BackwardDispatch);
#include "unsaved.inc"
            replayed.clear();
            replay();
            const bool sparse = SparseQpLanes(a.udmaStages) && (a.udmaStages & BackwardRedispatch);
            assert(replayed == (sparse ? std::vector<U>{0, 2} : std::vector<U>{UINT32_MAX}));
        }
        for (U n : count) assert(n == 1);
        a.udmaStages |= BackwardCombine;
        for (U n : {1U, 65U, 127U, 128U, 255U, 256U})
            for (U group : {1U, 7U, 32U, 65U, 127U, 256U})
                if ((n - 1U) / group < a.world) checkDx(n, group);
    }
};
#include "iterator.inc"
int main() {
    const U sparse = WithSparseQpLanes(kW8A8Default | kW8A8UdmaTuning | kW8A8UdmaSchedule, 4U);
    for (U ep : {8U, 16U, 24U, 32U, 64U, 128U})
        for (U rank : {0U, ep / 2, ep - 1})
            for (U local : {4U, 8U}) {
                FusedTrain f{{ep, sparse, rank, local}};
                f.checkSparsePeers<true>();
                f.checkSparsePeers<false>();
            }
    for (U ep : {8U, 16U, 32U})
        for (U lanes : {0U, 4U})
            for (U stages : {0U, 4U, 8U, 12U})
                FusedTrain{{ep, WithSparseQpLanes(stages, lanes)}}.run();
}
"""
    includes = [tmp_path, CSRC, REPO, REPO / "csrc"]
    _compile_and_run(tmp_path, source, includes)
