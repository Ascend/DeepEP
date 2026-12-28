"""Exercise training transport and scheduling policies without an NPU or a PyTorch installation."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("udma,product", [(False, False), (True, False), (True, True)])
def test_training_udma_policy(tmp_path, udma, product):
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig and os.name != "nt":
        pytest.skip("C++17 compiler is required")
    # Substitute just the exception macro. The policy and device-side predicates are real headers.
    check = tmp_path / "c10/util/Exception.h"
    check.parent.mkdir(parents=True)
    check.write_text(
        "#include <stdexcept>\n"
        "#define TORCH_CHECK(ok, msg, ...) do { if (!(ok)) throw std::runtime_error(msg); } while (false)\n"
    )
    source = tmp_path / "policy.cpp"
    source.write_text(
        r'''
#if defined(_MSC_VER) && !defined(__clang__)
#define __attribute__(x)
#endif
#include "w8a8_udma_policy.hpp"
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "csrc/kernels/common/mega_moe_peer_rows.hpp"
#include "kernels/mega_moe/common/mega_moe_udma_qp.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"
#include "kernels/mega_moe/stage/mega_moe_staged_wave_backward.hpp"
#define __aicore__
#include "kernels/mega_moe/common/mega_moe_replay_peer_range.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_wgrad_schedule.hpp"
#undef __aicore__
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <vector>

struct Backward {
    uint32_t udmaStages, world = 32, ranksPerNode = 8;
    uint64_t dispatchQpPlan = 0;
};

// Exercise the actual replay and dY team iterators on an expert with holes,
// partial final tiles, a peer exceeding both replay windows, and uneven tails.
void checkRows(const Backward& a) {
    using namespace MegaMoeTransport;
    using namespace MegaMoeImpl;
    constexpr uint32_t workers = 32;
    constexpr uint32_t sizes[] = {0, 639, 1, 127, 129, 0, 1025, 255};
    std::vector<uint32_t> prefix(1, 0);
    for (uint32_t p = 0; p < a.world; ++p) prefix.push_back(prefix.back() + sizes[p % 8]);
    const uint32_t rows = prefix.back() - 3;  // clip the last peer
    prefix.back() = rows;
    StagedBackwardWavePlan<256> plan(rows, 1792, workers, prefix[3], 3, 2);
    std::vector<uint32_t> x(rows), dy(rows), ready(plan.tiles);
    const auto boundary = [&](uint32_t p) { return prefix[p]; };
    const auto receive = [&](uint32_t first, uint32_t count) {
        for (uint32_t i = first; i < first + count; ++i) {
            assert(i < rows && !dy[i]);
            dy[i]++;
            ready[i / 256]++;
        }
    };
    for (uint32_t w = 0; w < workers; ++w) {
        const auto replay = [&](const auto& visit) {
            VisitReplayPeerRanges(a.world, W8A8GetSourceWorker(a, w, workers, BackwardRedispatch),
                                  workers, boundary, visit);
        };
        uint32_t pending = a.world, next = 0;
        replay([&](uint32_t p, uint32_t first, uint32_t end) {
            if (pending != a.world) return;
            pending = p;
            next = std::min(first + 128U, end);
            for (uint32_t i = first; i < next; ++i) ++x[i];
        });
        replay([&](uint32_t p, uint32_t first, uint32_t end) {
            assert(prefix[p] <= first && first < end && end <= prefix[p + 1]);
            if (pending == p) first = next;
            for (uint32_t start = first; start < end; start += 256)
                for (uint32_t i = start; i < std::min(start + 256, end); ++i) ++x[i];
        });
        const uint32_t logical = W8A8GetSourceWorker(a, w, workers, BackwardDispatch);
        if (a.world <= workers) {
            const uint32_t parts = workers / a.world;
            const uint32_t p = logical / parts;
            const auto band = GetBalancedTokenRange(prefix[p+1] - prefix[p], logical % parts, parts);
            receive(prefix[p] + band.start, band.count);
        } else {
            plan.ForEach(logical, [&](uint32_t row, uint32_t extent, uint32_t member, uint32_t owners) {
                const auto band = GetBalancedTokenRange(extent, member, owners);
                receive(row + band.start, band.count);
            });
        }
    }
    for (uint32_t i = 0; i < rows; ++i) assert(x[i] == 1 && dy[i] == 1);
    for (uint32_t t = 0; t < plan.tiles; ++t) assert(ready[t] == std::min(256U, rows - 256U * t));
}

// The same weight-gradient schedules are used with and without UDMA.
void checkWeightGradSchedule() {
    using namespace MegaMoeTrainW8A8;
    // MX K tails of 64, 128 and 192 include the new scale block after K4096.
    for (uint32_t k : {64U, 128U, 192U, 256U, 4032U, 4096U, 4160U, 4224U, 4288U}) {
        assert(UseDualNWeightTile(256, 256, k));
        assert(UseDualNWeightTile(256, 128, k));
        assert(!UseDualNWeightTile(128, 256, k));
        assert(!UseDualNWeightTile(256, 64, k));
        assert(!UseDualNWeightTile(256, 256, k - 32));
    }
    assert(!UseDualNWeightTile(256, 256, 0));

    // dW1 cycles through active experts only. A missing expert can change
    // the phase even when the nominal expert count stays the same.
    assert(Dw1RotationPhase(196, 8, 32) == 0);
    assert(Dw1RotationPhase(196, 7, 32) == 16);
    assert(Dw1RotationPhase(504, 6, 32) == 16);
    assert(Dw1RotationPhase(504, 3, 32) == 16);
    assert(SharedDw1SplitTail(98, 196, 32) == 6);
    assert(SharedDw1SplitTail(252, 504, 32) == 0);
    assert(SharedDw1SplitTail(3, 6, 32) == 0);
    for (uint32_t cores : {16U, 24U, 32U}) {
        for (uint32_t jobs = 1; jobs <= 256; ++jobs) {
            const uint32_t tiles = 2 * jobs;
            const uint32_t split = SharedDw1SplitTail(jobs, tiles, cores);
            const uint32_t tail = (jobs + tiles) % cores;
            if (split) {
                assert(split == tail && split <= tiles && 2 * split <= cores);
                std::vector<int> halves(2 * tiles);
                for (uint32_t core = 0; core < cores; ++core) {
                    const uint32_t first = (core + cores - jobs % cores) % cores;
                    for (uint32_t j = first; j < tiles + split; j += cores) {
                        if (j < tiles - split) {
                            ++halves[2 * j];
                            ++halves[2 * j + 1];
                        } else {
                            ++halves[tiles - split + j];
                        }
                    }
                }
                assert(std::all_of(halves.begin(), halves.end(), [](int n) { return n == 1; }));
            }
            for (uint32_t active = 0; active <= 16; ++active) {
                const auto phase = Dw1RotationPhase(tiles, active, cores);
                if (phase != cores / 2) assert(phase == 0 && (tiles * active) % cores == 0);
            }
        }
    }
}

void checkDw2Tail() {
    const auto split = [](uint32_t jobs, const std::vector<uint32_t>& rows) {
        const auto active = std::count_if(rows.begin(), rows.end(), [](uint32_t n) { return n != 0; });
        const uint32_t k = (rows.back() + 63U) / 64U * 64U;
        return MegaMoeTrainW8A8::Dw2SplitTail(jobs, 32, active, k, rows.size() - 1,
                                               [&](uint32_t e) { return rows[e]; });
    };
    assert(split(98, std::vector<uint32_t>(8, 4096)) == 16);
    assert(split(98, {4090, 4047, 4070, 4030, 4137, 4122, 4110, 4109}) == 16);
    assert(split(98, {4096, 0, 4096, 4096, 4096, 4096, 4096, 4096}) == 14);
    assert(split(98, {7168, 4096, 4096, 4096, 1024, 4096, 4096, 4096}) == 0);
    assert(split(98, {1985, 4096}) == 4); // K pads to 2048, exactly half.
    assert(split(98, {1984, 4096}) == 0);
    assert(split(252, std::vector<uint32_t>(6, 4096)) == 0); // Local peak would grow.
    assert(split(252, std::vector<uint32_t>(3, 8192)) == 0); // 40 halves exceed 32 cores.
    assert(split(6, {4096, 4096}) == 0); // Would split tiles of a previous expert.
    assert(split(32, {4096}) == 0);
}

void checkTrainingQps() {
    using namespace MegaMoeImpl;
    for (uint32_t ep = 8; ep <= 128; ep += 8) {
        for (uint32_t w = 0; w < 32; ++w) {
            unsigned narrow = 0;
            for (uint32_t rank = 0; rank < 8; ++rank) {
                const auto q = W8A8UdmaQueueForOwner(w, rank, ep, 8, 32);
                const auto bf16 = TrainingUdmaQueueForOwner(w, rank, ep, 8, 32);
                const auto rotated = (w & ~3U) | ((w + 3U - rank % 4U) % 4U);
                assert(bf16 == (ep >= 32 ? rotated : w));
                assert(q == (ep >= 16 ? rotated : w));
                assert(q / 4 == w / 4);
                narrow += q % 4 == 3;
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 4, 32) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 8, 16) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 0, 32) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, 36, 8, 32) == w);
                assert(W8A8UdmaQueueForOwner(w, rank, ep, 16, 32) == w);
            }
            if (ep >= 16) assert(narrow == 2);
        }
    }
}

void check_backward_transport(int expected, bool defaults = false) {
    using namespace deepep::megamoe;
    using namespace MegaMoeTransport;
    using namespace MegaMoeTrainW8A8;
    TrainParams a{};
    a.ranksPerNode = 8;
    a.shared.f = a.ffn = 1792;
    a.world = 32; a.experts = 16; a.hidden = 3584; a.mapStride = 8;
    a.shared.quantizeBackwardTokens = 1;
    for (auto flex : {false, true}) {
        a.udmaStages = FlexLaunch(31, true, false, flex);
        assert(FlexBackwardTransport(a) == 0);  // Native or unsupported geometry
    }
    a.udmaStages = FlexLaunch(31, true, true, true);
    assert(W8A8StageMask(a.udmaStages) == 31 && flexBackwardMask == (a.udmaStages >> kFlexShift));
    auto other = a;
    other.shared.quantizeBackwardTokens = 0;
    assert(!FlexBackwardTransport(other));
    try {
        a.backwardTransportFlags = FlexBackwardTransport(a);
    } catch (const std::runtime_error&) {
        assert(expected == -1);
        return;
    }
    assert(expected >= 0 && a.backwardTransportFlags == uint32_t(expected));
    // Geometry filtering is independent of the exhaustive environment
    // parser. Exercise disabled and maximal compatible flag sets here.
    if (!expected || expected == 111407 || expected == (131071 ^ 16) || expected == (131071 ^ 1024)) {
        for (auto world : {8U, 16U, 32U, 64U, 128U}) for (auto fp32Topk : {0U, 1U}) {
            other = a;
            other.topkWeightType = fp32Topk;
            other.world = world;
            other.ranksPerNode = 4U;
            other.experts = 512U / world;
            uint32_t mask = expected;
            if (other.experts < 6U) mask &= ~kOwnerBalance;
            if (other.experts < 5U) mask &= ~kOwnerFold;
            assert(FlexBackwardTransport(other) == mask);
            other.fp32WeightGrad = 1;
            if (defaults && kW8A8Default == 31U) {
                assert(FlexBackwardTransport(other) == (2560516U | kOwnerAllPeerGet));
                if (world == 32U) {
                    auto train = other;
                    train.tokens = train.shared.m = 4096;
                    train.topk = 8; train.limit = 10; train.flexbalFastPath = 1;
                    train.saveMode = kSaveMxFp8;
                    train.shared.fp32WeightGrad = 1;
                    train.shared.quantizeBackwardTokens = 0;
                    train.shared.mxDy.data = train.shared.mxDy.scale = 1;
                    train.shared.mxXToken = train.shared.mxDyToken = train.shared.mxDy;
                    auto policy = (flexbal::kBackwardPolicy & ~kOwnerSum) | kReuseOwnerList | kOwnerAllPeerGet;
                    assert(FlexBackwardTransport(train) == policy && policy == 2732815U);
                    assert((policy & kOwnerGetMask) == kOwnerAllPeerGet);
                    train.saveMode = kSaveBf16;
                    assert(FlexBackwardTransport(train) == policy);
                    train.saveMode = kSaveNone;
                    assert(FlexBackwardTransport(train) == (2560516U | kOwnerAllPeerGet));
                    train.saveMode = kSaveBf16;
                    train.shared.transposeWeightGrad = 1;
                    assert(FlexBackwardTransport(train) == policy);
                    train.shared.transposeWeightGrad = 0;
                    train.shared.recompute = 1;
                    assert(FlexBackwardTransport(train) == (2560516U | kOwnerAllPeerGet));
                    train.shared.recompute = 0;
                    train.shared.mxXToken.scale = 0;
                    assert(!FlexBackwardTransport(train));
                }
                other.transposeWeightGrad = 1;
                assert((FlexBackwardTransport(other) & kOwnerGetMask) == kOwnerGetMask);
                other.ffn -= 128;
                assert(!(FlexBackwardTransport(other) & kOwnerGetMask));
            } else {
                assert(FlexBackwardTransport(other) == (mask & ~(kOwnerSum | kOwnerPrefetch | kPackedPartials)));
            }
        }
        other = a;
        other.hidden = 7168; other.ffn = other.shared.f = 2304;
        other.experts = 6; other.world = 128; other.topk = 6;
        assert(FlexBackwardTransport(other) == (uint32_t(expected) & ~(kDx32 | kDxWide | kGuestPipe | kTailX)));
        other.experts = 2;
        assert(!(FlexBackwardTransport(other) & (kOwnerDp | kOwnerBalance | kOwnerFold | kDpHandoff)));
        other = a;
        other.ffn = 3072;
        assert(!(FlexBackwardTransport(other) & (kOwnerDp | kGradFirst | kDpOverlap)));
    }
    assert(bool(a.backwardTransportFlags & kReplicaW1Mte) == bool(expected & 2));
    assert(bool(a.backwardTransportFlags & kOwnerDp) == bool(expected & 4));
    assert(bool(a.backwardTransportFlags & kOwnerFold) == bool(expected & 8));
    assert(bool(a.backwardTransportFlags & kDx32) == bool(expected & 16));
    assert(bool(a.backwardTransportFlags & kOwnerSum) == bool(expected & 32));
    assert(bool(a.backwardTransportFlags & kGuestPipe) == bool(expected & 64));
    assert(bool(a.backwardTransportFlags & kDyPipe) == bool(expected & 128));
    assert(bool(a.backwardTransportFlags & kOwnerBalance) == bool(expected & 256));
    assert(bool(a.backwardTransportFlags & kHpPipe) == bool(expected & 512));
    assert(bool(a.backwardTransportFlags & kDxWide) == bool(expected & 1024));
    assert(bool(a.backwardTransportFlags & kPackedPartials) == bool(expected & 2048));
    assert(bool(a.backwardTransportFlags & kGradFirst) == bool(expected & 4096));
    assert(bool(a.backwardTransportFlags & kDpHandoff) == bool(expected & 8192));
    assert(bool(a.backwardTransportFlags & kOwnerPrefetch) == bool(expected & 16384));
    assert(bool(a.backwardTransportFlags & kTailX) == bool(expected & 32768));
    assert(bool(a.backwardTransportFlags & kDpOverlap) == bool(expected & 65536));
    static_assert(sizeof(a.backwardTransportFlags) == sizeof(uint32_t));
    const TrainParams device = a;
    flexBackwardTransportFlags.store(device.backwardTransportFlags, std::memory_order_relaxed);
    assert(flexBackwardTransportFlags.load(std::memory_order_relaxed) == uint32_t(expected));
    for (uint32_t rank = 0; rank < 32; ++rank) {
        uint32_t seen = 0;
        for (uint32_t worker = 0; worker < 32; ++worker) {
            const auto base = MegaMoeImpl::W8A8UdmaQueueForOwner(worker, rank, 32, 8, 32);
            const auto qp = BackwardTokenQueue(base, a.backwardTransportFlags);
            assert(qp == ((expected & 1) ? (base + 4) % 32 : base));
            assert(qp < 32 && qp % 4 == base % 4);
            seen |= 1U << qp;
        }
        assert(seen == UINT32_MAX);
    }
}

// Replay every placement of the first eight four-wave boundaries relative
// to the next Dispatch. Include short final batches and full 48-row workers.
void check_forward_drain() {
    using namespace MegaMoeTransport;
    static_assert(ForwardCombineDrain::kWaves == 4U);
    for (bool pipeline : {false, true}) {
        for (uint32_t pattern = 0; pattern < 256; ++pattern) {
            for (uint32_t count = 0; count <= 32U; ++count) {
                ForwardCombineDrain drain{};
                uint32_t pending = 0, published = 0;
                auto retire = [&] { published += pending; pending = 0; };
                for (uint32_t wave = 0; wave < count; ++wave) {
                    assert(!drain.pending);  // no PUT while a flush is due
                    pending += 48U;
                    const bool next = (pattern >> (wave / 4U)) & 1U;
                    const bool batch = wave % 4U == 3U;
                    const bool now = drain.FinishWave(wave, pipeline, next);
                    assert(now == (!pipeline || (batch && !next)));
                    if (now) retire();
                    if (next) {
                        assert(pending + kLegacyDispatchWindowRows <= 216U);
                        const bool later = drain.AfterDispatch();
                        assert(later == (pipeline && batch));
                        if (later) {
                            assert(pending == 192U);
                            retire();
                        }
                    }
                    assert(!drain.AfterDispatch());
                    assert(published == 48U * (pipeline ? (wave + 1U) / 4U * 4U : wave + 1U));
                }
                retire();  // final synchronous drain
                assert(published == count * 48U);
            }
        }
    }
}

void check_dispatch_turns() {
    using namespace MegaMoeTransport;
    using namespace MegaMoeImpl;
    constexpr uint32_t mode = kFlexFrontload | kFlexDirectRows;
    static_assert(UseForwardFrontload(mode, 1, 32, 24, 11, 1547, 1547));
    static_assert(!UseForwardFrontload(mode, 0, 32, 24, 11, 1547, 1547));  // unbroken first wave
    static_assert(!UseForwardFrontload(mode, 1, 32, 24, 11, 1547, 1546));  // clipped workspace
    static_assert(!UseForwardFrontload(mode, 1, 32, 48, 11, 1547, 1547));
    static_assert(!UseForwardFrontload(mode, 1, 16, 24, 11, 1547, 1547));
    static_assert(!UseForwardFrontload(kFlexFrontload, 1, 32, 24, 11, 1547, 1547));
    static_assert(!UseForwardFrontload(kFlexDirectRows, 1, 32, 24, 11, 1547, 1547));
    for (uint32_t first = 0; first < 32; ++first) {
        for (uint32_t rows = 0; rows <= 1537; ++rows) {
            const bool enabled = UseForwardFrontload(mode, 3, 32, 24, first, first + rows, 4096);
            assert(enabled == (rows >= 800 && rows <= 1536));
            uint32_t heads = 0, suffixes = 0;
            for (uint32_t j = 0; j < 32; ++j) {
                const auto old = GetRotatedBalancedTokenRange(rows, j, 32, first);
                uint32_t total = 0;
                for (uint32_t i = 0; i < 2; ++i) {
                    const auto t = GetDispatchTurn(j, first, 24U * i, enabled);
                    if (!enabled) {
                        assert(t.worker == j && t.offset == 24U * i);
                        continue;
                    }
                    assert(((t.worker - first) & 16U) == 16U * i);
                    assert((t.worker % 4) == (j % 4));
                    auto& mask = t.offset ? suffixes : heads;
                    assert(!(mask & (1U << t.worker)));
                    mask |= 1U << t.worker;
                    const auto range = GetRotatedBalancedTokenRange(rows, t.worker, 32, first);
                    assert(t.offset < range.count && (t.offset == 0U || t.offset == 24U));
                    total += std::min(24U, range.count - t.offset);
                }
                if (enabled) assert(total == old.count);
            }
            if (enabled) assert(heads == UINT32_MAX && suffixes == UINT32_MAX);
        }
    }
}

// Walk the actual peer cursor over a regular full wave, exhausted peers,
// empty home slots, home-to-guest transitions, and partial expert ends.
// Both layouts must consume each canonical source row in the same wave.
void check_dispatch_peers(bool uneven) {
    using namespace MegaMoeTransport;
    using namespace MegaMoeImpl;
    struct Counts {
        uint32_t n[32]{}, base[33]{};
        uint32_t Get(uint32_t p) const { return n[p]; }
    };
    const uint32_t sizes[] = {4096, 0, 17, 0, 0, 0, 0, 699, 1373, 0, 1520, 97};
    std::vector<Counts> experts;
    std::vector<uint32_t> starts{0}, waves{0};
    uint32_t groups = 0;
    for (uint32_t size : sizes) {
        Counts counts;
        for (uint32_t i = 0; i < size; ++i) ++counts.n[uneven ? ((i * 11U + i / 5U) % 23U) : i % 32U];
        for (unsigned p = 0; p < 32; ++p) counts.base[p + 1] = counts.base[p] + counts.n[p];
        for (uint32_t i = 0; i < size; i += 256)
            if (++groups % 6U == 0U) waves.push_back(starts.back() + std::min(i + 256U, size));
        experts.push_back(counts);
        starts.push_back(starts.back() + size);
    }
    if (waves.back() != starts.back()) waves.push_back(starts.back());
    auto replay = [&](uint32_t mode) {
        std::vector<int> canonical(starts.back(), -1), dest(starts.back(), -1);
        for (uint32_t w = 0; w + 1 < waves.size(); ++w) {
            const uint32_t first = waves[w], last = waves[w + 1];
            const bool enabled = UseForwardFrontload(mode, w, 32, 24, first, last, starts.back());
            for (uint32_t lane = 0; lane < 32; ++lane) {
                const uint32_t job = (last - first) % 256U ? lane :
                    (lane & ~3U) | ((lane + lane / 4U + w) & 3U);
                for (uint32_t offset = 0;; offset += 24) {
                    assert(offset <= 24);
                    const auto turn = GetDispatchTurn(job, first, offset, enabled);
                    const auto range = GetRotatedBalancedTokenRange(last - first, turn.worker, 32, first);
                    if (turn.offset >= range.count) break;
                    const auto left = range.count - turn.offset;
                    const auto lo = first + range.start + turn.offset, hi = lo + std::min(24U, left);
                    for (unsigned e = 0; e < experts.size(); ++e) {
                        const auto beg = starts[e], end = starts[e + 1];
                        if (std::max(lo, beg) >= std::min(hi, end)) continue;
                        const auto& counts = experts[e];
                        PeerTransferCursor<Counts> cursor(counts, GetPeerRowLimits(counts, 32),
                            std::max(first, beg) - beg, std::min(last, end) - beg,
                            std::max(lo, beg) - beg, std::min(hi, end) - beg, 32, 12, 8);
                        PeerTransfer t{};
                        while (cursor.Next(t)) {
                            assert(t.sourceOrdinalBegin + t.rowCount <= counts.Get(t.sourceRank));
                            for (uint32_t i = 0; i < t.rowCount; ++i) {
                                auto src = beg + counts.base[t.sourceRank] + t.sourceOrdinalBegin + i;
                                auto dst = beg + t.destinationRow + i;
                                assert(dst >= lo && dst < hi && src < end);
                                assert(dest[dst] == -1 && canonical[src] == -1);
                                canonical[src] = int(dst);
                                dest[dst] = int(t.rowCount - i);
                            }
                        }
                    }
                    if (enabled ? offset != 0 : left <= 24) break;
                }
            }
        }
        assert(std::find(dest.begin(), dest.end(), -1) == dest.end());
        assert(std::find(canonical.begin(), canonical.end(), -1) == canonical.end());
        return std::make_pair(canonical, dest);
    };
    assert(replay(kFlexDirectRows) == replay(kFlexDirectRows | kFlexFrontload));
}

void check_forward_quiet(int expected, int frontload = 0, int cutoff = 0, int carry = 0, int batch = 0,
                         int finalPacked = 0, int guestPrefix = 0, int peerCut = 0, int saveBatch = 0, int lag2 = 0,
                         int routeSplit = 0, int burst8 = 0, int sharedEarly = 0) {
    using namespace MegaMoeTransport;
    using namespace deepep::megamoe;
    assert(!(FlexLaunch(31U, true, true, true) & kFlexDeferQuiet));
    assert(!(FlexLaunch(31U, false, false, true) & kFlexDeferQuiet));
    assert(!(FlexLaunch(31U, false, true, false) & kFlexDeferQuiet));
    assert(!(FlexLaunch(30U, false, true, true) & kFlexDeferQuiet));
    assert(!(FlexLaunch(31U, true, true, true) & (kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 | kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly)));
    assert(!(FlexLaunch(31U, false, false, true) & (kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 | kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly)));
    assert(!(FlexLaunch(31U, false, true, false) & (kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 | kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly)));
    assert(!(FlexLaunch(30U, false, true, true) & (kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 | kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly)));
    try {
        const uint32_t fwd = FlexLaunch(31U, false, true, true);
        assert(expected >= 0 && bool(fwd & kFlexDeferQuiet) == bool(expected));
        assert(bool(fwd & kFlexFrontload) == bool(frontload));
        assert(bool(fwd & kFlexFoldCutoff) == bool(cutoff));
        assert(bool(fwd & kFlexFixCarry) == bool(carry));
        assert(bool(fwd & kFlexMetaBatch) == bool(batch));
        assert(bool(fwd & kFlexFinalPacked) == bool(finalPacked));
        assert(bool(fwd & kFlexGuestPrefix) == bool(guestPrefix));
        assert(bool(fwd & kFlexPeerCut) == bool(peerCut));
        assert(bool(fwd & kFlexSaveBatch) == bool(saveBatch));
        assert(bool(fwd & kFlexGmm2Lag2) == bool(lag2));
        assert(bool(fwd & kFlexRouteSplit) == bool(routeSplit));
        assert(bool(fwd & kFlexBurst8) == bool(burst8));
        assert(bool(fwd & kFlexSharedEarly) == bool(sharedEarly));
        assert(!((fwd & kFlexFoldCutoff) && (fwd & kFlexFinalPacked)));
        assert(flexForwardTransportFlags == ((fwd & kFlexDirectRows ? 1U : 0U) |
                                             (expected ? 2U : 0U) | (frontload ? 4U : 0U) |
                                             (cutoff ? 8U : 0U) | (carry ? 16U : 0U) | (batch ? 32U : 0U) |
                                             (finalPacked ? 64U : 0U) | (guestPrefix ? 128U : 0U) | (peerCut ? 256U : 0U) |
                                             (saveBatch ? 512U : 0U) | (lag2 ? 1024U : 0U) | (routeSplit ? 2048U : 0U) |
                                             (burst8 ? 4096U : 0U) | (sharedEarly ? 8192U : 0U)));
        if (expected) {
            assert(flexForwardMask == 31U && W8A8StageMask(fwd) == 31U);
            assert(UseW8A8DirectRows(fwd) && !UseW8A8UdmaSchedule(fwd));
            const auto flags = flexForwardTransportFlags.load();
            const auto bf = FlexForwardCapabilities(32, 16, 4096, 8, 3584, 1792, 32, 6, false);
            assert(FlexLaunch(31U, false, true, true, false, bf) == (fwd & ~kFlexSaveBatch));
            assert(flexForwardMask == 31U && flexForwardTransportFlags == (flags & ~512U));
            const auto p1 = FlexForwardCapabilities(128, 6, 4096, 6, 7168, 2304, 32, 4, false);
            const auto large = FlexLaunch(31U, false, true, true, false, p1);
            assert(UseW8A8DirectRows(large) && flexForwardMask == 31U);
            constexpr auto fold = kFlexFold | kFlexFinalPacked | kFlexFoldCutoff | kFlexSharedEarly;
            assert((large & fold) == (fwd & fold));
            assert(!(large & (kFlexMetaBatch | kFlexSaveBatch | kFlexPeerCut | kFlexRouteSplit)));
            const auto dense = FlexForwardCapabilities(16, 32, 8192, 10, 3584, 1792, 32, 6, false);
            const auto noTags = FlexLaunch(31U, false, true, true, false, dense);
            assert((noTags & kFlexFinalPacked) && !(noTags & kFlexFoldCutoff));
            // Return to the original launch without stale masked flags.
            assert(FlexLaunch(31U, false, true, true) == fwd);
            assert(flexForwardMask == 31U && flexForwardTransportFlags == flags);
        }
    } catch (const std::runtime_error&) {
        assert(expected < 0 && flexForwardMask == 0U);
    }
}

// Exercise the same physical, saved-Gate/Up layout in both training builds.
// The capacity of the 32-entry row-group bitset is inclusive at M8192.
void check_training_schedule() {
    using namespace deepep::megamoe;
    using namespace MegaMoeTransport;
    using namespace MegaMoeTrainW8A8;
    static_assert(flexbal::FitsTrainingShape(32, 16, 256, 8, 3584, 1792));
    static_assert(!flexbal::FitsTrainingShape(32, 16, 0, 8, 3584, 1792));
    static_assert(!flexbal::FitsTrainingShape(32, 16, 8191, 8, 3584, 1792));
    static_assert(!flexbal::FitsTrainingShape(32, 16, 8448, 8, 3584, 1792));
    static_assert(FitsFlexFold(32, 16, 8192, 8, 3584));
    static_assert(!FitsFlexFold(32, 16, 8192, 9, 3584));
    static_assert(!FitsFlexFold(32, 16, 8193, 8, 3584));
    for (uint32_t world : {8U, 32U}) for (uint32_t m : {2048U, 4096U, 6144U, 8192U}) {
        TrainParams a{};
        a.world = world; a.experts = 512U / world; a.ranksPerNode = 8; a.mapStride = 8;
        a.tokens = a.shared.m = m; a.hidden = 3584; a.ffn = a.shared.f = 1792;
        a.topk = 8; a.limit = 10; a.topkWeightType = 1;
        a.flexbalFastPath = a.fp32WeightGrad = a.shared.fp32WeightGrad = 1;
        a.shared.quantizeBackwardTokens = 1;
        assert(flexbal::FitsTrainingShape(world, a.experts, m, 8, a.hidden, a.ffn));
        const auto caps = FlexForwardCapabilities(world, a.experts, m, 8, a.hidden, a.ffn, 32, 6, false);
        assert((caps & kFlexFinalPacked) && !(caps & kFlexSaveBatch));
        {
            const auto fwd = FlexLaunch(31, false, true, true, false, caps, true);
            assert((fwd & kFlexFinalPacked) && (fwd & kFlexGmm2Lag2));
            assert(!(fwd & kFlexPeerCut));
            assert(bool(fwd & kFlexSharedEarly) && !(fwd & kFlexSaveBatch));
        }
        a.udmaStages = FlexLaunch(31, true, true, true);
        for (auto save : {kSaveBf16, kSaveMxFp8}) for (bool transposed : {false, true}) {
            a.transposeWeightGrad = transposed;
            a.saveMode = save;
            const auto flags = FlexBackwardTransport(a);
            assert((flags & kReplicaW1Mte) && !(flags & kMixedW1Pull));
            assert((flags & kOwnerGetMask) == kOwnerAllPeerGet);
            assert(!(flags & (kOwnerSum | kOwnerPrefetch | kPackedPartials)));
            constexpr auto pair = kOwnerBalance | kOwnerFold | kDpHandoff | kTailX;
            assert((flags & pair) == pair);
            a.shared.recompute = 1;
            assert(!(FlexBackwardTransport(a) & (pair | kReplicaW1Mte)));
            a.shared.recompute = 0;
        }
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "training") {
        check_training_schedule();
        return 0;
    }
#ifdef DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY
    using namespace deepep::megamoe;
    using namespace MegaMoeTransport;
    using namespace MegaMoeTrainW8A8;
    static_assert(!flexbal::FitsTrainingShape(2, 128, 4096, 8, 3584, 1792));
    static_assert(!flexbal::FitsTrainingShape(4, 256, 4096, 8, 3584, 1792));
    static_assert(flexbal::FitsTrainingShape(32, 16, 4096, 8, 3584, 2560));
    static_assert(flexbal::FitsTrainingShape(64, 12, 6144, 6, 7168, 2304));
    static_assert(flexbal::FitsTrainingShape(16, 6, 2048, 2, 1024, 256));
    static_assert(!flexbal::FitsTrainingShape(32, 16, 8192, 9, 3584, 1792));
    for (uint32_t world : {2, 4, 8, 16, 32, 64, 128}) {
        for (bool large : {false, true}) {
            TrainParams a{};
            a.shared.quantizeBackwardTokens = 1;
            a.experts = 512 / world;
            a.hidden = large ? 7168 : 3584;
            a.ffn = large ? 2560 : 1792;
            a.mapStride = 8;
            assert(flexbal::FitsTrainingShape(world, a.experts, 4096, 8, a.hidden, a.ffn));
            auto cap = FlexForwardCapabilities(world, a.experts, 4096, 8, a.hidden, a.ffn, 32, 6, true);
            auto fw = FlexLaunch(31, false, true, true, false, cap);
            a.udmaStages = FlexLaunch(31, true, true, true);
            assert((fw & 31U) == 31U && (a.udmaStages & 31U) == 31U);
            assert(flexForwardMask == 31U && flexBackwardMask == 15U);
            uint32_t expectedFwd = large ? 7927U : 16119U;
            if (world > 32) expectedFwd &= ~2048U;
            assert(flexForwardTransportFlags == expectedFwd);
            constexpr auto finalFold = kFlexFold | kFlexFinalPacked;
            assert((fw & finalFold) == finalFold && !(fw & kFlexFoldCutoff));
            // A partial custom mask must never enter the fused kernel.
            // This includes the asymmetric case where fold alone survives.
            for (auto missing : {uint32_t(kFlexFold), kFlexFinalPacked}) {
                try {
                    (void)FlexLaunch(31, false, true, true, false, cap & ~missing);
                    assert(false);
                } catch (const std::runtime_error&) {}
            }
            uint32_t expectedBwd = large ? 78639U : 111407U;
            if (world < 8) expectedBwd = kRotateTokenQp4 | kReplicaW1Mte | kOwnerSum | kHpPipe;
            if (world == 128) expectedBwd &= ~(kOwnerBalance | kOwnerFold);
            assert(FlexBackwardTransport(a) == expectedBwd);
            // BF16 saved activations have no MXFP8 batch to store. Neither
            // activation clipping nor FP32 probabilities disables transfer overlap.
            const auto bf = FlexForwardCapabilities(world, a.experts, 4096, 8, a.hidden, a.ffn, 32, 6, false);
            const auto launch = FlexLaunch(31, false, true, true, false, bf, true);
            assert(launch == (fw & ~kFlexSaveBatch));
            assert(flexForwardTransportFlags == (expectedFwd & ~(kFlexSaveBatch >> 16U)));
            auto fp = a;
            fp.world = world;
            fp.limit = 10.0f;
            fp.topkWeightType = 1;
            assert(FlexBackwardTransport(fp) == expectedBwd);
            fp.fp32WeightGrad = 1;
            uint32_t expectedFp32 = (world < 8 ? 2490880U : 2560516U) | kOwnerAllPeerGet;
            assert(FlexBackwardTransport(fp) == expectedFp32);
            assert(!(expectedFp32 & (kOwnerSum | kReplicaW1Mte)));
            fp.transposeWeightGrad = 1;
            assert(FlexBackwardTransport(fp) == expectedFp32);
            if (world == 32 && !large) {
                a.shared.quantizeBackwardTokens = 0;
                a.shared.mxDy = {1, 2};
                a.shared.mxXToken = {3, 4};
                a.shared.mxDyToken = {5, 0};
                assert(FlexBackwardTransport(a) == 0);
                a.shared.mxDyToken.scale = 6;
                assert(FlexBackwardTransport(a) == expectedBwd);
                fp.transposeWeightGrad = 0;
                fp.tokens = 4096; fp.topk = 8; fp.flexbalFastPath = 1;
                fp.shared = a.shared;
                fp.shared.f = fp.ffn; fp.shared.m = fp.tokens; fp.shared.fp32WeightGrad = 1;
                for (auto saved : {kSaveBf16, kSaveMxFp8}) {
                    fp.saveMode = saved;
                    assert(FlexBackwardTransport(fp) == 2732815U);
                    assert((FlexBackwardTransport(fp) & kOwnerGetMask) == kOwnerAllPeerGet);
                }
                assert(flexForwardTransportFlags == 15607U);
                a.shared.useRoutedQuantizedInput = 1;
                assert(FlexBackwardTransport(a) == 0);
            }
        }
    }
    try {
        (void)FlexLaunch(30, true, true, true);
        assert(false);
    } catch (const std::runtime_error&) {}
    return 0;
#endif
    using namespace MegaMoeTransport;
    if (argc == 2) {
        if (std::string_view(argv[1]) == "defaults") {
            static_assert(2 * MegaMoeTrainW8A8::kOwnerGetLanes * MegaMoeTrainW8A8::kOwnerGetTileBytes == 6U * 1024U * 1024U);
            check_backward_transport(kW8A8Default == 31U ? 111407 : 0, true);
        } else {
            check_backward_transport(std::stoi(argv[1]));
        }
        return 0;
    }
    if (std::string_view(argv[1]) == "masks") {
        // Sweep the environment in one process. Change only the flipped bits
        // so stale/cached flags are caught as well as malformed combinations.
        const int bits = argc - 2;
        assert(bits == 17);
        for (int mask = 0; mask < (1 << bits); ++mask) {
            for (int i = 0; i < bits; ++i) {
                if (mask && !((mask ^ (mask - 1)) & (1 << i))) continue;
                const char* value = (mask & (1 << i)) ? "1" : "0";
#ifdef _WIN32
                const int rc = _putenv_s(argv[i + 2], value);
#else
                const int rc = setenv(argv[i + 2], value, 1);
#endif
                assert(rc == 0);
            }
            const bool valid = (!(mask & (256 | 4096 | 8192)) || (mask & 4)) && !(mask & 1024 && mask & 16) &&
                               (!(mask & 16384) || ((mask & 32) && (mask & 2048)));
            check_backward_transport(kW8A8Default != 31U ? 0 : valid ? mask : -1);
        }
        return 0;
    }
    if (std::string_view(argv[1]) == "turns") {
        check_dispatch_turns();
        check_dispatch_peers(false);
        check_dispatch_peers(true);
        return 0;
    }
    if (std::string_view(argv[1]) == "quiet") {
        check_forward_quiet(std::stoi(argv[2]));
        check_forward_drain();
        return 0;
    }
    if (std::string_view(argv[1]) == "paired") {
        using namespace deepep::megamoe;
        const int frontload = std::stoi(argv[4]);
        auto toggle = [](const char* key, int enabled) {
#ifdef _WIN32
            const int rc = _putenv_s(key, enabled ? "1" : "0");
#else
            const int rc = setenv(key, enabled ? "1" : "0", 1);
#endif
            assert(rc == 0);
        };
        for (int pair = 0; pair < 4; ++pair) {
            const int burst = pair & 1, early = pair >> 1;
            toggle("DEEPEP_MEGAMOE_FLEXBAL_FWD_BURST8", burst);
            toggle("DEEPEP_MEGAMOE_FLEXBAL_FWD_SHARED_EARLY", early);
            check_forward_quiet(std::stoi(argv[2]), frontload, std::stoi(argv[5]), std::stoi(argv[6]),
                                std::stoi(argv[7]), argc > 8 ? std::stoi(argv[8]) : 0,
                                argc > 9 ? std::stoi(argv[9]) : 0, argc > 10 ? std::stoi(argv[10]) : 0,
                                argc > 11 ? std::stoi(argv[11]) : 0, argc > 12 ? std::stoi(argv[12]) : 0,
                                argc > 13 ? std::stoi(argv[13]) : 0, kW8A8Default == 31U ? burst : 0,
                                kW8A8Default == 31U && argc > 8 && std::stoi(argv[8]) ? early : 0);
        }
        check_backward_transport(std::stoi(argv[3]));
        const bool enabled = kW8A8Default == 31U;
        const uint32_t bwd = FlexLaunch(31U, true, true, true);
        assert(!(bwd & (kFlexDirectRows | kFlexDeferQuiet | kFlexFrontload | kFlexFoldCutoff | kFlexFixCarry | kFlexMetaBatch | kFlexFinalPacked | kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 | kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly)));
        assert(flexForwardMask == (enabled ? 31U : 0U));
        assert(flexBackwardMask == (enabled ? 15U : 0U));
        for (Stage stage : {BackwardDispatch, BackwardRedispatch})
            assert(W8A8MxRowBytes(bwd, stage, 3584U, false) == (enabled ? 3712U : 0U));
        checkRows(Backward{bwd});
        return 0;
    }
    checkTrainingQps();
    checkWeightGradSchedule();
    checkDw2Tail();
    const std::string_view expected = argv[1];
    const bool legacy = std::string_view(argv[2]) == "legacy";
    struct Tiling {
        uint32_t udmaStages;
        bool topkWeightsPrefetch;
        uint32_t mGroupsPerWave = 6, scratchWaveSlots = 0;
        uint32_t bs = 4096, topK = 8, moeExpertPerRank = 8, hiddenDim = 2 * 1792, aicNum = 32, h = 3584;
    };
    auto configure = [](Tiling t) {
        deepep::megamoe::ConfigureW8A8Dispatch(t);
        return t;
    };
    for (uint32_t mask = 0; mask < 256; ++mask) {
        uint8_t stages;
        try {
            stages = deepep::megamoe::W8A8TrainingTransport(mask);
        } catch (const std::runtime_error&) {
            return expected == "error" ? 0 : 1;
        }
        assert(expected != "error");
        const bool tuned = expected != "off";
        const bool scheduled = expected == "on";
        assert(stages == ((mask & 31U) | (tuned ? kW8A8UdmaTuning : 0U) | (scheduled ? kW8A8UdmaSchedule : 0U)));
        assert(UseW8A8UdmaTuning(stages) == tuned);
        assert(UseW8A8UdmaSchedule(stages) == scheduled);
        for (Stage stage : {BackwardRedispatch, BackwardDispatch}) {
            using deepep::megamoe::W8A8MxRowBytes;
            const bool packed = scheduled && (mask & stage);
            assert(W8A8MxRowBytes(stages, stage, 3584, false) == (packed ? 3712U : 0U));
            assert(W8A8MxRowBytes(stages, stage, 7168, false) == (packed ? 7424U : 0U));
            assert(!W8A8MxRowBytes(stages, stage, 3584, true));
            assert(!W8A8MxRowBytes(stages, stage, 1056, false));
            for (uint32_t h = 1024; h <= 8192; h += 64) {
                const uint32_t pitch = W8A8MxRowBytes(stages, stage, h, false);
                if (!packed) {
                    assert(!pitch);
                    continue;
                }
                assert(pitch >= h + h/32 && pitch - h - h/32 < 128 && pitch % 128 == 0);
                assert(pitch <= 2*h);  // Both symmetric source regions and per-expert dY storage.
            }
        }
        for (uint32_t ep : {16U, 32U, 48U, 64U, 128U}) {
            const Backward a{stages, ep};
            if (scheduled && mask == (BackwardDispatch | BackwardRedispatch)) checkRows(a);
            for (Stage stage : {BackwardRedispatch, BackwardDispatch}) {
                const bool swap = scheduled && (mask & stage);
                uint32_t seen = 0;
                for (uint32_t w = 0; w < 32; ++w) {
                    const uint32_t owner = W8A8GetSourceWorker(a, w, 32, stage);
                    assert(owner == (swap ? (w ^ (ep == 16 ? 8U : 4U)) : w));
                    assert(W8A8GetSourceWorker(a, owner, 32, stage) == w);
                    seen |= 1U << owner;
                    const auto qp = [&](uint32_t lane) {
                        return MegaMoeImpl::W8A8UdmaQueueForOwner(lane, 13, ep, 8, 32);
                    };
                    assert(qp(owner) % 4 == qp(w) % 4);
                    for (uint32_t task = w; task < std::max(ep, 32U); task += 32) {
                        const uint32_t parts = ep == 16 ? 2U : 1U;
                        const uint32_t mapped = task - w + owner;
                        assert(mapped % parts == task % parts);
                        assert(mapped / parts == ((task / parts) ^ (swap ? 4U : 0U)));
                    }
                    for (Backward b : {Backward{stages, 8}, Backward{stages, 24}, Backward{stages, 32, 4},
                                       Backward{stages, 32, 8, 1}, Backward{stages, 34}})
                        assert(W8A8GetSourceWorker(b, w, 32, stage) == w);
                }
                assert(seen == 0xffffffffU);
            }
        }
        assert(UseTunedDispatchWindow(Tiling{stages, true}) == (tuned && (mask & ForwardDispatch)));
        assert(!UseTunedDispatchWindow(Tiling{stages, false}));
        // The upstream schedule and the two FlexBal masks occupy disjoint
        // bits. A large native receive window must never enter the four-wave
        // delayed-quiet path. Widening source-owned dY is independent.
        if (mask == 31U) {
            using namespace deepep::megamoe;
            const bool active = !legacy && kW8A8Default == 31U;
            assert(FlexLaunch(mask, false, false, false) == stages);
            const uint32_t fwd = FlexLaunch(mask, false, true, true);
            const uint32_t bwd = FlexLaunch(mask, true, true, true);
            const uint32_t exposed = (fwd & ~(kFlexDirectRows | kFlexDeferQuiet | kFlexFrontload | kFlexFoldCutoff | kFlexFixCarry | kFlexMetaBatch | kFlexFinalPacked | kFlexGuestPrefix | kFlexPeerCut | kFlexSaveBatch | kFlexGmm2Lag2 | kFlexRouteSplit | kFlexBurst8 | kFlexSharedEarly)) >> kFlexShift;
            assert(exposed == (active ? 31U : 0U));
            assert(bool(fwd & kFlexDeferQuiet) == (active && scheduled));
            assert(flexForwardTransportFlags == (active && scheduled ? 15863U : 0U));
            if (active && scheduled) {
                const auto caps = FlexForwardCapabilities(32, 16, 4096, 8, 3584, 1792, 32, 6, true);
                FlexLaunch(mask, false, true, true, false, caps, true);
                assert(flexForwardTransportFlags == 16119U);
                const auto bf = FlexForwardCapabilities(32, 16, 4096, 8, 3584, 1792, 32, 6, false);
                FlexLaunch(mask, false, true, true, false, bf, true);
                assert(flexForwardTransportFlags == 15607U);
                const auto p1 = FlexForwardCapabilities(128, 6, 4096, 6, 7168, 2304, 32, 4, false);
                const auto reduced = FlexLaunch(mask, false, true, true, false, p1);
                assert(!(reduced & (kFlexPeerCut | kFlexMetaBatch | kFlexRouteSplit)));
                assert((reduced & kFlexGmm2Lag2) && flexForwardTransportFlags == 13527U);
                const auto ep64 = FlexForwardCapabilities(64, 12, 4096, 6, 7168, 2304, 32, 4, false);
                assert(FlexLaunch(mask, false, true, true, false, ep64) == reduced);
                const auto shortBatch = FlexForwardCapabilities(64, 12, 511, 6, 7168, 2304, 32, 4, false);
                assert(!(FlexLaunch(mask, false, true, true, false, shortBatch) & kFlexGmm2Lag2));
                const auto noFold = FlexForwardCapabilities(64, 12, 4096, 6, 7168, 2304, 24, 4, false);
                assert(!(FlexLaunch(mask, false, true, true, false, noFold) & kFlexGmm2Lag2));
                assert(FlexLaunch(mask, false, true, true) == fwd);
            }
            assert((bwd >> kFlexShift) == (active ? 15U : 0U));
            assert(flexForwardMask == exposed && flexBackwardMask == (bwd >> kFlexShift));
            assert(!UseW8A8UdmaSchedule(fwd));
            assert(UseW8A8DirectRows(fwd) == (active && scheduled));
            assert(!UseW8A8DirectRows(FlexLaunch(mask, false, false, true)));
            const auto fixedFlex = configure({fwd, true, 6, 0, 4096, 8, 16});
            assert(fixedFlex.mGroupsPerWave == 6 && !UsePhasedDispatch(fixedFlex));
            assert(TunedDispatchWindowRows(fixedFlex) == 24U);
            assert(UseW8A8UdmaSchedule(bwd) == (active && scheduled));
            assert(!UseW8A8UdmaSchedule(FlexLaunch(mask, true, false, true)));
            assert(flexBackwardMask == 0);
            const auto alone = FlexLaunch(mask, true, false, true, true);
            assert(UseW8A8UdmaSchedule(alone) == (active && scheduled));
            assert(flexBackwardMask == 0 && (alone >> kFlexShift) == 0);
            for (auto stage : {BackwardDispatch, BackwardRedispatch}) {
                assert(W8A8MxRowBytes(alone, stage, 3584, false) == (active && scheduled ? 3712U : 0U));
            }
            assert(FlexLaunch(mask, true, true, true, true) == bwd);
            assert(FlexLaunch(mask, false, false, true, true) == FlexLaunch(mask, false, false, true));
        }
        const bool wide = scheduled && (mask & ForwardDispatch);
        const uint32_t fixed = scheduled ? 48U : 24U;
        for (uint32_t ep : {16U, 32U, 64U, 128U}) {
            const auto p2 = configure({stages, true, 6, 0, 4096, 8, 256U / ep});
            const auto p1 = configure({stages, true, 4, 0, 4096, 6, 384U / ep, 2 * 2304, 32, 7168});
            const bool join = wide && ep >= 32;
            assert(UsePhasedDispatch(p1) == join && UsePhasedDispatch(p2) == join);
            assert(p2.mGroupsPerWave == (join ? 16U : wide ? 8U : 6U));
            assert(p1.mGroupsPerWave == (join ? 8U : 4U));
            assert(TunedDispatchWindowRows(p2) == (join ? 128U : wide ? 64U : fixed));
            assert(TunedDispatchWindowRows(p1) == (join ? 64U : fixed));
        }
        assert(configure({stages, false}).mGroupsPerWave == 6);
        assert(configure({stages, true, 6, 3}).mGroupsPerWave == 6);  // ring stride fixed at plan time
        assert(configure({stages, true, 6, 0, 4095}).mGroupsPerWave == 6);
        const auto regular = configure({stages, true, 6, 0, 6144});
        assert(regular.mGroupsPerWave == (wide ? 12U : 6U));
        assert(TunedDispatchWindowRows(regular) == (wide ? 96U : fixed));
        const auto eight = configure({stages, true, 8, 3});
        assert(!UsePhasedDispatch(eight) && TunedDispatchWindowRows(eight) == (scheduled ? 64U : 24U));
        const auto natural = configure({stages, true, 16});
        assert(!UsePhasedDispatch(natural));
        assert(TunedDispatchWindowRows(natural) == fixed);
        Tiling extra_round{stages, true};
        extra_round.aicNum = 24;
        assert(configure(extra_round).mGroupsPerWave == 6);
        assert(configure({stages, true, 0}).mGroupsPerWave == 0);
    }
}
'''
    )
    csrc = Path(__file__).resolve().parents[2] / "csrc"
    output = tmp_path / ("policy.exe" if os.name == "nt" else "policy")
    flags = ["-DDEEPEP_MEGAMOE_UDMA"] if udma else []
    if product:
        flags.append("-DDEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY=1")
    if compiler or zig:
        driver = [compiler] if compiler else [zig, "c++"]
        cmd = [*driver, "-std=c++17", *flags, f"-I{tmp_path}", f"-I{csrc}", "-iquote", str(csrc.parents[2]),
               str(source), "-o", str(output)]
    else:
        scripts = sorted(Path(os.environ["ProgramFiles"]).glob("Microsoft Visual Studio/*/*/VC/Auxiliary/Build/vcvars64.bat"))
        if not scripts and not shutil.which("cl"):
            pytest.skip("C++17 compiler is required")
        init = "" if shutil.which("cl") else f'call "{scripts[-1]}" >nul || exit /b 1\n'
        (tmp_path / "build.cmd").write_text(
            init + f'cl /nologo /std:c++17 /utf-8 /O2 /EHsc {" ".join(flags)} /I. /I"{csrc}" '
            f'/I"{csrc.parents[2]}" policy.cpp /Fe:policy.exe\n'
        )
        cmd = ["cmd.exe", "/d", "/c", "build.cmd"]
    subprocess.run(cmd, cwd=tmp_path, check=True, timeout=90)
    tuning = "DEEPEP_MEGAMOE_W8A8_UDMA_TUNING"
    schedule = "DEEPEP_MEGAMOE_W8A8_UDMA_SCHEDULE"
    prefix = "DEEPEP_MEGAMOE_FLEXBAL_"
    clean = {k: v for k, v in os.environ.items() if not k.startswith(prefix) and k not in (tuning, schedule)}
    if udma:
        subprocess.run([str(output), "training"], env=clean, check=True, timeout=10)
    if product:
        # Diagnostic environment settings must not affect a production launch.
        env = {**clean, prefix + "PIPELINE": "legacy", prefix + "BWD_W1_MTE": "0", tuning: "0", schedule: "0"}
        subprocess.run([str(output)], env=env, check=True, timeout=10)
        return
    for qp4, mte, expected in ((None, None, "defaults"), ("0", "0", 0), ("1", "0", 1), ("0", "1", 2),
                               ("1", "1", 3), ("bad", "1", -1), ("1", "bad", -1)):
        env = clean.copy()
        if qp4 is not None:
            env[prefix + "BWD_QP4"] = qp4
            env[prefix + "BWD_W1_MTE"] = mte
        subprocess.run([str(output), str(expected if udma else 0)], env=env, check=True, timeout=10)
    bits = ("BWD_QP4", "BWD_W1_MTE", "BWD_OWNER_DP", "BWD_OWNER_FOLD", "BWD_DX_32", "BWD_OWNER_SUM",
            "BWD_GUEST_PIPE", "BWD_DY_PIPE", "BWD_OWNER_BALANCE", "BWD_HP_PIPE", "BWD_DX_WIDE",
            "BWD_PACKED_PARTIALS", "BWD_GRAD_FIRST", "BWD_DP_HANDOFF", "BWD_OWNER_PREFETCH", "BWD_TAIL_X",
            "BWD_DP_OVERLAP")
    subprocess.run([str(output), "masks", *(prefix + name for name in bits)], env=clean, check=True, timeout=180 if os.name == "nt" else 60)
    for name in bits[2:]:
        env = {**clean, prefix + name: "bad"}
        subprocess.run([str(output), "-1" if udma else "0"], env=env, check=True, timeout=10)
    # Pair every forward state with all backward bits off and both maximal
    # legal masks. Each pair runs forward then backward in the same process.
    subprocess.run([str(output), "turns", "0"], env=clean, check=True, timeout=10)
    all_bits = (1 << len(bits)) - 1
    for state in range(2048):
        defer, frontload, cutoff, carry, batch, final, guest, cut, save, lag2, split = (
            (state >> bit) & 1 for bit in range(11))
        env = {**clean, prefix + "FWD_DEFER_QUIET": str(defer), prefix + "FWD_FRONTLOAD": str(frontload),
               prefix + "FWD_FOLD_CUTOFF": str(cutoff), prefix + "FWD_FIX_CARRY": str(carry),
               prefix + "FWD_META_BATCH": str(batch), prefix + "FWD_FINAL_PACKED": str(final),
               prefix + "FWD_GUEST_PREFIX": str(guest), prefix + "FWD_PEER_CUT": str(cut),
               prefix + "FWD_SAVE_BATCH": str(save), prefix + "FWD_GMM2_LAG2": str(lag2),
               prefix + "FWD_ROUTE_SPLIT": str(split)}
        for flags in (0, all_bits ^ 1024, all_bits ^ 16):
            env.update({prefix + name: str((flags >> i) & 1) for i, name in enumerate(bits)})
            args = (defer, flags, frontload, 0 if final else cutoff, carry, batch, final, guest, cut, save,
                    lag2, split)
            subprocess.run([str(output), "paired", *(str(v if udma else 0) for v in args)],
                           env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_SHARED_EARLY": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_BURST8": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_ROUTE_SPLIT": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_GMM2_LAG2": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_SAVE_BATCH": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_PEER_CUT": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_GUEST_PREFIX": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_FINAL_PACKED": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env.update({prefix + "DISABLE": "fold", prefix + "FWD_DEFER_QUIET": "0"})
    subprocess.run([str(output), "quiet", "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_META_BATCH": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_FIX_CARRY": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    env.update({prefix + "DISABLE": "fix", prefix + "FWD_DEFER_QUIET": "0"})
    subprocess.run([str(output), "quiet", "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_FOLD_CUTOFF": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    # Ablating fold must not parse or enable the cutoff. Disable deferred
    # quiet in this case to avoid requiring the full five-bit pipeline mask.
    env.update({prefix + "DISABLE": "fold", prefix + "FWD_DEFER_QUIET": "0"})
    subprocess.run([str(output), "quiet", "0"], env=env, check=True, timeout=10)
    env = {**clean, prefix + "FWD_FRONTLOAD": "bad"}
    subprocess.run([str(output), "quiet", "-1" if udma else "0"], env=env, check=True, timeout=10)
    for key, value in (("PIPELINE", "legacy"), ("DISABLE", "grad")):
        env = {**clean, **{prefix + name: "1" for name in bits}, prefix + key: value}
        subprocess.run([str(output), "0"], env=env, check=True, timeout=10)
    for value, expected in (("0", 0), ("1", 1), ("bad", -1)):
        env = {**clean, prefix + "FWD_DEFER_QUIET": value}
        subprocess.run([str(output), "quiet", str(expected if udma else 0)], env=env, check=True, timeout=10)
    for key, value in (("PIPELINE", "legacy"), ("DISABLE", "produce"), ("DISABLE", "combine"),
                       ("DIAGNOSTIC", "inputs"), ("DIAGNOSTIC", "activation"), ("DIAGNOSTIC", "publish")):
        env = {**clean, prefix + "FWD_DEFER_QUIET": "bad", prefix + "FWD_FRONTLOAD": "bad",
               prefix + "FWD_FOLD_CUTOFF": "bad", prefix + "FWD_FIX_CARRY": "bad", prefix + "FWD_META_BATCH": "bad",
               prefix + "FWD_FINAL_PACKED": "bad", prefix + "FWD_GUEST_PREFIX": "bad",
               prefix + "FWD_PEER_CUT": "bad", prefix + "FWD_SAVE_BATCH": "bad",
               prefix + "FWD_GMM2_LAG2": "bad", prefix + "FWD_ROUTE_SPLIT": "bad", prefix + "FWD_BURST8": "bad",
               prefix + "FWD_SHARED_EARLY": "bad",
               prefix + key: value}
        subprocess.run([str(output), "quiet", "0"], env=env, check=True, timeout=10)
    for mode in (None, "auto", "1", "0", "bad"):
        for policy in (None, "1", "0", "bad"):
            env = clean.copy()
            for key, value in ((tuning, mode), (schedule, policy)):
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            if not udma:
                expected = "off"
            elif mode in ("auto", "bad") or policy == "bad":
                expected = "error"
            elif mode == "0":
                expected = "off"
            else:
                expected = "legacy" if policy == "0" else "on"
            for pipeline in ("auto", "legacy", "optimized"):
                env["DEEPEP_MEGAMOE_FLEXBAL_PIPELINE"] = pipeline
                subprocess.run([str(output), expected, pipeline], env=env, check=True, timeout=10)
