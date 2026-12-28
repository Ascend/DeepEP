// CPU-only: exercise the real ready-group cursor and indexed PUT batching.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_vector_pipeline.hpp"

// Replace device qualifiers and SHMEM only. Count rows posted to each
// UB batch. No claim about the device completion latency.
#define __aicore__
#define __gm__
#define __ubuf__
constexpr uint32_t PIPE_S = 0, EVENT_ID7 = 7;
struct aclshmemx_submit_state_t { uint32_t pending_count = 0; };
struct Request { aclshmemx_submit_state_t& state; bool submit; };
Request aclshmemx_defer_t(aclshmemx_submit_state_t& s) { return {s, false}; }
Request aclshmemx_submit_t(aclshmemx_submit_state_t& s) { return {s, true}; }
template<class T, uint32_t Pipe>
void aclshmemx_udma_qp_put_nbi(T*, T*, T*, uint32_t, int, uint32_t) { assert(false); }
void aclshmemx_udma_qp_quiet(int, uint32_t) { assert(false); }
constexpr uint32_t rowBytes = 3584 * 2;
uint8_t source[32 * rowBytes], dest[32 * rowBytes], wqe[16 * 64 + 1];
uint32_t batchLimit = 8;
uint32_t issued = 0, submitted = 0, batches = 0;
int expectedPeer = 13;
template<class T>
void aclshmemx_udma_qp_put_nbi(T* dst, T* src, T* scratch, uint32_t bytes, int peer, uint32_t qp,
                              uint32_t event, Request request)
{
    assert(peer == expectedPeer && qp == 11 && event == 3 && scratch == wqe && bytes == rowBytes);
    assert(src == source + issued * rowBytes && dst == dest + (31U - issued) * rowBytes);
    auto& pending = request.state.pending_count;
    assert(pending == issued - submitted && pending < batchLimit);
    std::fill_n(scratch + pending * 64U, 64U, uint8_t(issued));
    ++issued;
    ++pending;
    if (request.submit) {
        submitted += pending;
        pending = 0;
        ++batches;
    }
}
#include "kernels/mega_moe_urma/mega_moe_combine.hpp"

// One lane has a fixed physical QP. Track completions independently for
// every remote peer; poison the WQE scratch immediately after submission.
void checkPeerWindows(uint32_t peers, uint32_t maxBand, bool burst16 = false)
{
    using P = MegaMoeTrainW8A8::FlexDxPeers;
    batchLimit = burst16 ? 16U : 8U;
    struct Window { int32_t peer = -1; uint32_t rows = 0; };
    Window table[P::wide]{};
    uint32_t live[32]{}, victim = 0, maximum = 0, posted = 0, retired = 0;
    const auto verify = [&]() {
        uint32_t seen = 0, total = 0;
        for (uint32_t i = 0; i < P::wide; ++i) {
            const auto w = table[i];
            if (w.peer < 0) {
                assert(!w.rows);
                continue;
            }
            assert(i < peers && w.peer < 32 && w.rows > 0 && w.rows <= P::Limit(peers));
            assert(!(seen & (1U << w.peer)));
            seen |= 1U << w.peer;
            assert(live[w.peer] == w.rows);
            total += w.rows;
        }
        assert(total <= 128 && total + retired == posted);
        maximum = std::max(maximum, total);
    };
    const auto quiet = [&](uint32_t slot) {
        auto& w = table[slot];
        if (w.peer < 0) return;
        assert(w.rows == live[w.peer]);
        live[w.peer] = 0;
        retired += w.rows;
        w = {};
    };
    const auto replay = [&](uint32_t peer) {
        const uint32_t slot = P::Find(table, peers, peer);
        if (slot < peers) quiet(slot);
        assert(!live[peer]);  // no same-(peer, QP) PUT survives into the GET
        verify();
    };
    const auto issue = [&](uint32_t peer, uint32_t n) {
        uint32_t slot = P::Find(table, peers, peer);
        if (slot == peers) {
            const uint32_t old = victim;
            slot = P::Evict(victim, peers);
            assert(slot == old && victim == (old + 1U) % peers);
            quiet(slot);
        }
        auto& w = table[slot];
        if (w.rows + n > P::Limit(peers)) quiet(slot);
        assert(n && n <= maxBand && (w.peer < 0 || uint32_t(w.peer) == peer));
        issued = submitted = batches = 0;
        expectedPeer = int(peer);
        wqe[batchLimit * 64U] = 0xaa;
        MegaMoeUrma::PutIndexedRows<false>(dest, source, n, rowBytes, rowBytes, expectedPeer, 11, wqe, 3,
                                           [](uint32_t i) { return 31U - i; }, batchLimit);
        assert(issued == n && submitted == n && batches == (n + batchLimit - 1U) / batchLimit);
        assert(wqe[batchLimit * 64U] == 0xaa);
        std::fill_n(wqe, sizeof(wqe), uint8_t(posted));
        w.peer = int32_t(peer);
        w.rows += n;
        live[peer] += n;
        posted += n;
        verify();
    };
    for (uint32_t i = 0; i < peers; ++i)
        for (uint32_t j = 0; j < P::Limit(peers); j += maxBand) issue(i, maxBand);
    assert(maximum == 128U);
    replay(0);
    // A matching live slot wins over an earlier hole, even above slot 3.
    assert(P::Find(table, peers, peers - 1) == peers - 1);
    issue(peers - 1, 1);
    replay(peers - 1);
    for (uint32_t i = 0; i < 8192; ++i) {
        issue((i * 13U) % 31U, i % maxBand + 1U);
        if (i % 7U == 0) replay((i * 13U + 18U) % 31U);
        if (i % 11U == 0) replay(31U);
        if (i % 127U == 0) {
            for (uint32_t j = 0; j < peers; ++j) quiet(j);
            verify();
        }
    }
    for (uint32_t i = 0; i < peers; ++i) quiet(i);
    assert(posted == retired);
    for (auto n : live) assert(!n);
}

template <uint32_t Size>
void checkTeams();

int main()
{
    using MegaMoeTrainW8A8::FlexDxWindow;
    using MegaMoeTrainW8A8::FlexDxPeers;
    static_assert(!FlexDxWindow::CanUseTeams(0U, false));
    static_assert(FlexDxWindow::CanUseTeams(0U | 1024U | 3072U, false));
    static_assert(!FlexDxWindow::CanUseTeams(4096U | 4095U, false));
    static_assert(!FlexDxWindow::CanUseTeams(2048U | 256U, false));
    static_assert(!FlexDxWindow::CanUseTeams(2048U, true));
    for (uint32_t a = 0; a <= 8192; ++a) {
        for (uint32_t b : {0U, 1U, 256U, 768U, 1024U, 2048U, 4096U, 8191U}) {
            const bool full = (a || b) && a % 1024 == 0 && b % 1024 == 0;
            assert(FlexDxWindow::CanUseTeams(a | b, false) == full);
            assert(!FlexDxWindow::CanUseTeams(a | b, true));
        }
    }
    checkPeerWindows(FlexDxPeers::normal, 32U);
    checkPeerWindows(FlexDxPeers::normal, 32U, true);
    checkPeerWindows(FlexDxPeers::normal, 8U);
    checkPeerWindows(FlexDxPeers::wide, 8U);
    static_assert(FlexDxWindow::pairTeamSize == 16U && FlexDxWindow::pairRows == 16U);
    checkPeerWindows(FlexDxPeers::normal, FlexDxWindow::pairRows, true);
    batchLimit = 8U;
    expectedPeer = 13;
    for (uint32_t count = 1; count <= 32; ++count) {
        issued = submitted = batches = 0;
        MegaMoeUrma::PutIndexedRows<false>(dest, source, count, rowBytes, rowBytes, 13, 11, wqe, 3,
                                           [](uint32_t i) { return 31U - i; });
        assert(issued == count && submitted == count && batches == (count + 7U) / 8U);
    }
    checkTeams<FlexDxWindow::teamSize>();
    checkTeams<FlexDxWindow::pairTeamSize>();
}

template <uint32_t Size>
void checkTeams()
{
    using MegaMoeTrainW8A8::FlexDxWindow;
    for (uint32_t rank = 0; rank < 32; ++rank) {
        std::array<FlexDxWindow, 32> lanes{};
        std::array<uint32_t, 32> full{};
        for (uint32_t rows : {1024U, 0U, 3072U, 2048U, 4096U, 1U, 255U, 256U, 257U, 31U, 511U, 1536U, 15621U, 78080U}) {
            const uint32_t groups = (rows + 255U) / 256U;
            std::vector<uint8_t> hits(rows);
            for (uint32_t w = 0; w < 32; ++w) {
                auto& cursor = lanes[w];
                uint32_t head = 0;
                // Each sender observes different ready holes. Reordering may
                // change the issue time but may never change tile ownership.
                for (uint32_t turn = 0; turn < groups; ++turn) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        const uint32_t delta = (turn + rank + 3U * w + j) % 4U;
                        if (head + delta >= groups || cursor.Done(delta)) continue;
                        const auto tile = cursor.Tile(head + delta, groups, rank, rank % 2U);
                        const uint32_t n = std::min(256U, rows - tile * 256U);
                        const auto team = n == 256 ? Size : 32U;
                        const auto member = n == 256 ? cursor.TeamWorker<Size>(tile, w) : w;
                        if (member < team) {
                            const auto begin = tile * 256U + member * (n / team) + std::min(member, n % team);
                            const auto size = n / team + (member < n % team);
                            assert(size <= 256U / Size && begin + size <= rows);
                            if (n == 256) ++full[w];
                            for (uint32_t i = 0; i < size; ++i) ++hits[begin + i];
                        }
                        cursor.Retire(head, delta);
                        break;
                    }
                }
                assert(head == groups && !cursor.sent);
                cursor.FinishExpert(rows);
            }
            assert(std::count(hits.begin(), hits.end(), 1) == rows);
            const auto limits = std::minmax_element(full.begin(), full.end());
            assert(*limits.second - *limits.first <= 1U);
        }
    }
}
