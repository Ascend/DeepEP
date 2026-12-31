// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__)
#define DENSE_X_RELAY_INLINE __aicore__ inline
#else
#define DENSE_X_RELAY_INLINE inline
#endif

namespace DenseXRelay {
// Rank order is node-major. The source's local lane selects exactly one
// fixed proxy on every remote node. Its source node selects the storage slot.
struct Layout {
    uint64_t base;
    uint32_t host, hosts, width, lane;

    DENSE_X_RELAY_INLINE bool Remote(uint32_t src) const
    {
        return base != 0 && src / width != host;
    }

    DENSE_X_RELAY_INLINE uint32_t Proxy(uint32_t src) const
    {
        return host * width + src % width;
    }

    DENSE_X_RELAY_INLINE uint64_t Offset(uint32_t src, uint64_t bytes) const
    {
        return base + (src / width) * bytes;
    }
};

DENSE_X_RELAY_INLINE Layout MakeLayout(uint64_t base, uint32_t rank, uint32_t world, uint32_t width)
{
    if (!base || !width) return {0, 0, 0, 1, 0};
    return {base, rank / width, world / width, width, rank % width};
}

// Both the forward and backward replay publish X. All rows are sent in
// disjoint strips, avoiding token masks and dynamic proxy directories.
template<class IO>
DENSE_X_RELAY_INLINE void Post(const Layout& layout, IO& io, uint32_t rank, uint32_t worker,
                               uint32_t workers, uint32_t rows, uint32_t rowBytes)
{
    const uint32_t begin = uint64_t(worker) * rows / workers;
    const uint32_t end = uint64_t(worker + 1U) * rows / workers;
    const uint64_t from = uint64_t(begin) * rowBytes;
    const uint64_t to = layout.Offset(rank, uint64_t(rows) * rowBytes) + from;
    for (uint32_t i = 0; i + 1U < layout.hosts; ++i) {
        const auto dst = (layout.host + 1U + (i + worker) % (layout.hosts - 1U)) % layout.hosts;
        io.SendSpan(dst * layout.width + layout.lane, to, from, (end - begin) * rowBytes);
    }
}

template<class IO>
DENSE_X_RELAY_INLINE void Drain(const Layout& layout, IO& io)
{
    for (uint32_t h = 0; h < layout.hosts; ++h) {
        if (h != layout.host) io.Finish(h * layout.width + layout.lane);
    }
}

template<class Token, class PostRun>
DENSE_X_RELAY_INLINE void GatherRuns(uint32_t rows, Token token, PostRun post)
{
    if (!rows) return;
    uint32_t start = 0, base = token(0), queued = 0;
    for (uint32_t i = 1; i <= rows; ++i) {
        const uint32_t next = i < rows ? token(i) : 0U;
        if (i < rows && next == base + i - start) continue;
        ++queued;
        const bool submit = queued == 32U || i == rows;
        post(start, base, i - start, submit);
        if (submit) queued = 0;
        start = i;
        base = next;
    }
}

#if defined(DEEPEP_MEGAMOE_UDMA) && (defined(__NPU_DEVICE__) || defined(__ASC_NPU_HOST__))
// Each worker owns one queue. Keep the X storage alive through Drain().
struct DeviceIO {
    GM_ADDR window;
    GM_ADDR source;
    uint32_t qp;

    DENSE_X_RELAY_INLINE void SendSpan(uint32_t dst, uint64_t to, uint64_t from, uint32_t bytes) const
    {
        MegaMoeUrma::PutSpan<false>(window + to, source + from, bytes, dst, qp);
    }

    DENSE_X_RELAY_INLINE void Finish(uint32_t dst) const { aclshmemx_udma_qp_quiet(dst, qp); }
};

template<class Token>
DENSE_X_RELAY_INLINE void GetRuns(GM_ADDR dst, GM_ADDR src, uint32_t n, uint32_t bytes, uint32_t peer,
                                  uint32_t qp, __ubuf__ uint8_t* work, Token token)
{
    aclshmemx_submit_state_t state{};
    GatherRuns(n, token, [&](uint32_t out, uint32_t in, uint32_t len, bool ring) __aicore__ {
        auto* to = dst + uint64_t(out) * bytes;
        auto* from = src + uint64_t(in) * bytes;
        if (ring) {
            aclshmemx_udma_qp_get_nbi<uint8_t>(to, from, work, len * bytes, peer, qp, EVENT_ID5,
                                              aclshmemx_submit_t(state));
            state = aclshmemx_submit_state_t{};
        } else {
            aclshmemx_udma_qp_get_nbi<uint8_t>(to, from, work, len * bytes, peer, qp, EVENT_ID5,
                                              aclshmemx_defer_t(state));
        }
    });
}

// Both directions borrow the caller's 32-entry WQE scratch. Only proxy
// reads coalesce partial runs. The caller owns the peer completion boundary.
template<class Token>
DENSE_X_RELAY_INLINE void GetBatch(GM_ADDR dst, GM_ADDR src, uint32_t count, uint32_t rowBytes, uint32_t peer,
                                   uint32_t qp, __ubuf__ uint8_t* work, bool via, Token token)
{
    if (!count) return;
    const uint32_t first = token(0);
    bool dense = count > 1U && token(count - 1U) == first + count - 1U;
    for (uint32_t i = 1; dense && i + 1U < count; ++i) dense = token(i) == first + i;
    if (dense) {
        aclshmemx_udma_qp_get_nbi<uint8_t, PIPE_S>(
            dst, src + uint64_t(first) * rowBytes, nullptr, count * rowBytes, peer, qp);
    } else if (via) {
        GetRuns(dst, src, count, rowBytes, peer, qp, work, token);
    } else {
        MegaMoeUrma::GetIndexedRows<32U, false>(dst, src, count, rowBytes, peer, qp, work, EVENT_ID5, token);
    }
}
#endif
}  // namespace DenseXRelay

#undef DENSE_X_RELAY_INLINE
