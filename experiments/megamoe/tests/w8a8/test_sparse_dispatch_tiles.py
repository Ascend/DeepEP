"""Exercise production sparse span splitting, cross-tile batching, quartet hash, and 3-octet replica window without CANN."""

from pathlib import Path
import os
import shutil
import subprocess

import pytest


def test_sparse_dispatch_long_unaligned_turn(tmp_path):
    root = Path(__file__).resolve().parents[2] / "csrc"
    header = (root / "kernels/mega_moe/stage/mega_moe_token_dispatch.hpp").read_text(encoding="utf-8")
    start = header.index("DispatchRouteBatch batch{};", header.index("void DispatchSparseExpertSlice("))
    end = header.index("const bool usePeerBalanced", start)
    (tmp_path / "span.inc").write_text(header[start:end], encoding="utf-8")
    source = r"""
#include <cassert>
#include <cstddef>
#include <vector>
#define DEEPEP_MEGAMOE_UDMA 1
#include "kernels/common/mega_moe_peer_rows.hpp"
#include "kernels/common/mega_moe_wave_math.hpp"
#include "runtime/megamoe_udma_plan.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_peer_cut.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_replica_window.hpp"
using namespace MegaMoeImpl;
using U = uint32_t;
#define __aicore__
#define __gm__
constexpr U PipelineTileM = 256, INT_CACHELINE = 8, SYNC_EVENT_ID5 = 5;
constexpr U expertIdx = 0, expertGlobalRowBegin = 0, rpn = 8, workers = 32;
U sparseLanes = 4;
constexpr U winRankAddr = 0, scratch = 0;
struct { U receiveRows = 24; } context;
struct { U rankId = 0, worldSize = 16; } common;
struct { U dispatchFlagSlotCountPerExpert = 0; } syncLayout;
struct { struct { int32_t* flagDispatchToGmm1Ptr; } workspaceInfo; } params;
using ActivationType = int;
using QuantScaleType = int;
constexpr bool TopkWeightsPrefetch = true;
struct DispatchRouteBatch {};
struct DispatchCopyProgress {};
std::vector<int32_t> counts;
std::vector<U> copied;
std::vector<U> queuedPerTile;
U queuedTotal, phase, flushes, publications;
bool batchHasRemote, batchHasLocal;
template<class, class, bool, class... Args>
void DispatchRankTokens(decltype(context), decltype(common), decltype(params), U, U, U, int32_t, U sourceRank, int32_t row,
                        int32_t first, int32_t end, Args&&...) {
    assert(phase == 0 && first < end);
    if (sourceRank == common.rankId) batchHasLocal = true;
    else batchHasRemote = true;
    assert(!(batchHasRemote && batchHasLocal));
    for (; first < end; ++first, ++row) {
        assert(first == row + 17 && ++copied.at(row) == 1);
        U tile = U(row) / PipelineTileM;
        if (tile >= queuedPerTile.size()) queuedPerTile.resize(tile + 1, 0);
        ++queuedPerTile[tile];
        ++queuedTotal;
    }
}
template<class, class, bool, class... Args> void FlushDispatchRouteBatch(Args&&...) {
    assert(queuedTotal && phase == 0);
    ++flushes;
    batchHasRemote = batchHasLocal = false;
    phase = 1;
}
template<class, class, bool, class... Args> void DrainDispatchCopyBuffers(Args&&...) {
    assert(phase == 1); phase = 2;
}
namespace AscendC {
enum class HardEvent { MTE3_S };
enum class MemDsbT { ALL };
template<MemDsbT> void DataSyncBarrier() {
    assert(phase == 3 || phase == 4);
    if (phase == 3) {
        phase = 4;
    } else {
        assert(queuedTotal == 0);
        phase = 0;
    }
}
void AtomicAdd(int32_t* ptr, int32_t rows) {
    assert(phase == 4 && rows > 0);
    size_t idx = size_t(ptr - counts.data());
    assert(idx % INT_CACHELINE == 0);
    U tile = U(idx / INT_CACHELINE);
    assert(tile < queuedPerTile.size() && queuedPerTile[tile] == U(rows));
    queuedPerTile[tile] = 0;
    queuedTotal -= U(rows);
    *ptr += rows;
    ++publications;
}
}
template<AscendC::HardEvent, U> void SyncFuncStatic() { assert(phase == 2); phase = 3; }

void run(U offset, U n, U peer, U rotation, U lanes = 4) {
    sparseLanes = lanes;
    const U limit = offset + n;
    counts.assign((limit / PipelineTileM + 1) * INT_CACHELINE, 0);
    copied.assign(limit, 0);
    queuedPerTile.assign(limit / PipelineTileM + 1, 0);
    params.workspaceInfo.flagDispatchToGmm1Ptr = counts.data();
    for (U owner = 0; owner < workers; ++owner) {
        const U qp = owner, lanePhase = lanes == 4 ? rotation : 0U;
        publications = flushes = 0;
        batchHasRemote = batchHasLocal = false;
#include "span.inc"
        handleSpan(peer, offset, offset + 17, n);
        flushAndPublish();
        U lane = owner;
        bool active = peer == common.rankId || MegaMoeUdmaPlan::TokenPeerLane(
            common.rankId, peer, qp, common.worldSize, rpn, workers, sparseLanes, lane);
        if (active) {
            const auto part = peer == common.rankId ? GetBalancedTokenRange(n, owner, workers)
                                                    : GetBalancedTokenRange(n, (lane + lanePhase) % lanes, lanes);
            const U start = offset + part.start;
            assert(publications == (part.count ? (start + part.count - 1) / PipelineTileM - start / PipelineTileM + 1 : 0));
        } else assert(!publications && !flushes);
        assert(phase == 0 && queuedTotal == 0);
    }
    for (U r = 0; r < limit; ++r) {
        assert(copied.at(r) == (r >= offset));
        counts.at((r / PipelineTileM) * INT_CACHELINE) -= copied.at(r);
    }
    for (auto v : counts) assert(!v);
}

void test_cross_tile_multipeer_batching() {
    common.rankId = 0;
    common.worldSize = 32;
    sparseLanes = 4;
    // Two remote peers in the same quartet across Tile 0 (row 0..47) and Tile 1 (row 256..303),
    // 48 rows each => 12 rows/lane => 24 rows total <= receiveRows (24) => MUST merge into 1 flush!
    U peerA = 0, peerB = 0;
    for (U p = 1; p < 32; ++p) {
        if (MegaMoeUdmaPlan::SparsePeerQuartet(0, p, 8) == 1) {
            if (!peerA) peerA = p;
            else { peerB = p; break; }
        }
    }
    assert(peerA && peerB && peerA != peerB);
    counts.assign(4 * INT_CACHELINE, 0);
    copied.assign(1024, 0);
    queuedPerTile.assign(4, 0);
    params.workspaceInfo.flagDispatchToGmm1Ptr = counts.data();
    for (U owner = 0; owner < workers; ++owner) {
        const U qp = owner, lanePhase = 0;
        publications = flushes = 0;
        batchHasRemote = batchHasLocal = false;
#include "span.inc"
        handleSpan(peerA, 0, 17, 48);
        handleSpan(peerB, 256, 256 + 17, 48);
        flushAndPublish();
        if (owner / 4 == 1) {
            assert(flushes == 1);        // Merged across Tile 0 & Tile 1 into 1 multiPeerDirect flush!
            assert(publications == 2);   // Published both Tile 0 and Tile 1 in that single flush.
        } else {
            assert(flushes == 0 && publications == 0);
        }
    }
    assert(counts[0 * INT_CACHELINE] == 48 && counts[1 * INT_CACHELINE] == 48);
}

void test_quartet_hash_balance_and_inverse() {
    for (U world : {8U, 16U, 32U, 64U, 128U}) {
        for (U rank = 0; rank < world; ++rank) {
            // 1. Symmetry and per-node bijection + backward inverse exactness.
            for (U node = 0; node < world; node += 8U) {
                U seen = 0;
                const U group = MegaMoeUdmaPlan::SparsePeerQuartet(rank, node, 8U);
                for (U k = 0; k < 8U; ++k) {
                    const U peer = node + k;
                    const U q = MegaMoeUdmaPlan::SparsePeerQuartet(rank, peer, 8U);
                    assert(q == MegaMoeUdmaPlan::SparsePeerQuartet(peer, rank, 8U));
                    assert(q < 8U && ((seen >> q) & 1U) == 0U);
                    seen |= (1U << q);
                    // Backward inverse: node + (group ^ q) == peer.
                    assert(node + (group ^ q) == peer);
                }
                assert(seen == 0xFFU);
            }
            // 2. EP32, EP64 & EP128: every block of 8 consecutive GetDispatchPeer peers hits all 8 quartets!
            if (world == 32U || world == 64U || world == 128U) {
                for (U base = 0; base < world; base += 8U) {
                    U seen = 0;
                    for (U j = 0; j < 8U; ++j) {
                        const U peer = GetDispatchPeer(base + j, rank, world, 8U);
                        seen |= 1U << MegaMoeUdmaPlan::SparsePeerQuartet(rank, peer, 8U);
                    }
                    assert(seen == 0xFFU);
                }
            }
            // 3. EP16: every block of 4 consecutive GetDispatchPeer peers hits 4 distinct quartets!
            if (world == 16U) {
                for (U base = 0; base < world; base += 4U) {
                    U seen = 0;
                    for (U j = 0; j < 4U; ++j) {
                        const U peer = GetDispatchPeer(base + j, rank, world, 8U);
                        const U q = MegaMoeUdmaPlan::SparsePeerQuartet(rank, peer, 8U);
                        assert(((seen >> q) & 1U) == 0U);
                        seen |= 1U << q;
                    }
                }
            }
        }
    }
}

void test_sparse_3octet_replica_window() {
    using MegaMoeBalance::ForwardReplicaWindow;
    constexpr U home = 8, slots = 16, ffn = 1792, hidden = 3584, weightWorkers = 24, cubes = 32;
    // 8 guest replicas balanced across all 3 octets (3 in oct 0, 3 in oct 1, 2 in oct 2 for rank 0):
    // owners 8(oct1), 9(oct0), 11(oct2), 16(oct2), 17(oct0), 19(oct1), 24(oct0), 26(oct1).
    const int32_t map[slots - home] = {64, 72, 88, 128, 136, 152, 192, 208};
    U lines[2][slots][cubes]{};
    ForwardReplicaWindow win[weightWorkers];
    U submitted[weightWorkers][slots][2]{};
    for (U w = 0; w < weightWorkers; ++w) {
        win[w] = ForwardReplicaWindow{home};
        const U myOctet = w / 8U;
        for (U s = home; s < slots; ++s) {
            const U owner = U(map[s - home]) / home;
            const U oct = MegaMoeUdmaPlan::SparsePeerWeightOctet(0, owner, 8U);
            if (oct != myOctet) {
                ForwardReplicaWindow::PublishLines(w, weightWorkers, cubes, [&](U line) {
                    lines[0][s][line] = ffn / 256;
                    lines[1][s][line] = hidden / 256;
                });
            }
        }
    }
    // Simulate 19 home waves (endSlot < home): 3 slots x 6 steps + 1 final retire = 19 waves
    // (vs 49 waves under serial 1-slot window). All 3 octets advance concurrently!
    for (U wave = 0; wave < 19; ++wave) {
        for (bool before : {true, false}) {
            for (U w = 0; w < weightWorkers; ++w) {
                const U myOctet = w / 8U;
                auto lookup = [&](U s) -> int32_t {
                    int32_t e = map[s - home];
                    U oct = MegaMoeUdmaPlan::SparsePeerWeightOctet(0, U(e) / home, 8U);
                    return oct == myOctet ? e : -1;
                };
                auto submit = [&](U s, int32_t, U m, U a, U b) {
                    assert(submitted[w][s][m] == a && a < b);
                    submitted[w][s][m] = b;
                };
                auto retire = [&](U s, int32_t, U m, U a, U b) {
                    assert(submitted[w][s][m] == b && a < b);
                    ForwardReplicaWindow::PublishLines(w, weightWorkers, cubes, [&](U line) {
                        assert(lines[m][s][line] == a / 256);
                        lines[m][s][line] = b / 256;
                    });
                };
                win[w].Advance(before, 0, 0, slots, ffn, hidden, lookup, submit, retire, 0);
            }
        }
        // After wave 0, ALL 3 octets must already have started pulling 3 distinct slots!
        if (wave == 0) {
            U activeSlots = 0;
            for (U s = home; s < slots; ++s) {
                bool any = false;
                for (U w = 0; w < weightWorkers; ++w) any |= (submitted[w][s][0] > 0);
                activeSlots += any;
            }
            assert(activeSlots == 3);
        }
    }
    // By wave 18 (still inside home waves!), ALL 8 replicas must be 100% ready on all 32 AIC lines!
    for (U s = home; s < slots; ++s) {
        for (U c = 0; c < cubes; ++c) {
            assert(lines[0][s][c] == ffn / 256);
            assert(lines[1][s][c] == hidden / 256);
        }
    }
}

void test_weight_half_zero_collision() {
    for (U world : {8U, 16U, 32U, 64U, 128U}) {
        for (U rank = 0; rank < world; ++rank) {
            for (U peer = 0; peer < world; ++peer) {
                const U h = MegaMoeUdmaPlan::SparsePeerWeightHalf(rank, peer, 8U);
                assert(h < 2U && h == MegaMoeUdmaPlan::SparsePeerWeightHalf(peer, rank, 8U));
            }
            for (U base = 0; base < world; base += 2U) {
                const U p0 = GetDispatchPeer(base, rank, world, 8U);
                const U p1 = GetDispatchPeer(base + 1U, rank, world, 8U);
                assert(MegaMoeUdmaPlan::SparsePeerWeightHalf(rank, p0, 8U) !=
                       MegaMoeUdmaPlan::SparsePeerWeightHalf(rank, p1, 8U));
            }
        }
    }
}

void test_forward_peer_cut_n_exact() {
    struct VecPrefix {
        std::vector<int32_t> v;
        int32_t GetValue(U idx) const { return v[idx]; }
    };
    struct VecCounts {
        VecPrefix prefix;
        U expertRankBegin;
        U Get(U p) const {
            const U idx = expertRankBegin + p;
            return U(prefix.GetValue(idx)) - (idx ? U(prefix.GetValue(idx - 1U)) : 0U);
        }
    };
    for (U peers : {8U, 16U, 32U, 64U}) {
        VecCounts c{{}, 0};
        U acc = 0;
        for (U p = 0; p < peers; ++p) {
            U cnt = (p == 0 || p == 3) ? 0U : (p == 1 ? 317U : (p * 13U) % 41U + 1U);
            acc += cnt;
            c.prefix.v.push_back(int32_t(acc));
        }
        const PeerRowLimits limits = GetPeerRowLimits(c, peers);
        for (U r = 0; r <= limits.total; r += 37U) {
            const PeerRowCut a = ForwardPeerCutN(c, limits, peers, r);
            const PeerRowCut b = GetPeerRowCut(c, peers, limits, r);
            assert(a.rounds == b.rounds && a.extraPeers == b.extraPeers);
        }
    }
}

int main() {
    test_quartet_hash_balance_and_inverse();
    test_weight_half_zero_collision();
    test_forward_peer_cut_n_exact();
    test_cross_tile_multipeer_batching();
    test_sparse_3octet_replica_window();
    common.rankId = 0;
    common.worldSize = 16;
    for (U offset : {0U, 1U, 255U, 256U, 511U})
        for (U n : {0U, 1U, 31U, 255U, 256U, 257U, 32768U, 32769U, 131073U})
            for (U rotation = 0; rotation < 4; ++rotation)
                run(offset, n, 8U, rotation, 4U);
    run(255U, 32 * 33 * PipelineTileM + 7, 0U, 0U, 4U);
}
"""
    compiler = shutil.which("g++") or shutil.which("clang++")
    zig = os.environ.get("ZIG_EXE")
    if not compiler and not zig:
        pytest.skip("Need a C++17 compiler")
    src_file = tmp_path / "sparse_tiles.cpp"
    src_file.write_text(source, encoding="utf-8")
    exe = tmp_path / ("sparse_tiles.exe" if os.name == "nt" else "sparse_tiles")
    cmd = [compiler] if compiler else [zig, "c++"]
    repo = Path(__file__).resolve().parents[4]
    subprocess.run(
        [
            *cmd,
            "-std=c++17",
            "-O2",
            "-UNDEBUG",
            f"-I{tmp_path}",
            f"-I{repo}",
            f"-I{repo / 'csrc'}",
            f"-I{repo / 'experiments/megamoe/csrc'}",
            f"-I{repo / 'experiments/megamoe/csrc/kernels/mega_moe/common'}",
            str(src_file),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(exe)], check=True, timeout=15)
