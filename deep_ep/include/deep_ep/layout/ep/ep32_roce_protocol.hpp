#pragma once
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/layout/ep/token.hpp>

namespace deep_ep::ep32_roce {
constexpr uint32_t qps = 8U;
// Forwarders 0..27 retain their original queue and Count assignments.
// Four quantizers join after releasing their inputs. Leave 28..35 free
// to publish the expert prefixes as soon as Count records arrive.
constexpr uint32_t forwarders = 32U;
constexpr uint32_t firstHelper = 36U;
constexpr uint32_t helpers = 4U;
constexpr __aicore__ __forceinline__ bool ForwardHelper(uint32_t core)
{
    return core >= firstHelper && core < firstHelper + helpers;
}
constexpr uint32_t shortRows = 128U;
// A tagged task names one immutable (source,token) image and its original
// K slot. Untagged tasks retain the large-source expert/ordinal layout.
constexpr uint32_t frameTag = 1U << 31U, mixedTag = 1U << 30U;
constexpr uint32_t inlineHits = 12U;
// A local 512-byte publication carries a 32-byte header and compact
// source/token/K tasks. The upper tag is implicit for a pure short group.
constexpr uint32_t inlineRows = (512U - 32U) / sizeof(uint16_t);
constexpr __aicore__ __forceinline__ uint32_t FrameRow(uint32_t rank, uint32_t token)
{
    // Tile by 32 tokens so the first wave uses a compact region across
    // sources. XOR rotates the four tile positions without changing K.
    return ((token >> 5U) << 10U) | ((rank << 5U) ^ token);
}
constexpr __aicore__ __forceinline__ uint32_t FrameTask(uint32_t rank, uint32_t entry)
{
    return frameTag | (rank << 10U) | entry;
}
constexpr __aicore__ __forceinline__ bool IsFrame(uint32_t position)
{
    return (position & frameTag) != 0U;
}
// The first word of each core's control line keeps its original bank bit.
// Only paired kernels advance the second word, which tags reusable packets.
constexpr __aicore__ __forceinline__ uint32_t NextEpoch(uint32_t previous, uint32_t bank)
{
    const uint32_t generation = (previous & ~1U) + 2U;
    return (generation ? generation : 2U) | bank;
}
// Start primary stripes before mirror consumers even when AIVs are shared.
constexpr __aicore__ __forceinline__ uint32_t ExpandRole(uint32_t task)
{
    const uint32_t phase = task / qps;
    return phase < 2U ? 2U * phase : (phase == 2U ? 3U : 1U);
}
// The two generations are exactly representable in FP32. Their negative
// partners cancel in the expert receiver's eight-word frame sum.
constexpr __aicore__ __forceinline__ uint32_t GenerationWord(uint32_t half)
{
    return 0x47800000U | ((half & 65535U) << 7U);
}
constexpr __aicore__ __forceinline__ bool CurrentStripe(uint32_t low, uint32_t high, uint32_t epoch)
{
    return low == GenerationWord(epoch) && high == GenerationWord(epoch >> 16U);
}
struct Stripe {
    uint32_t begin, end;
};
constexpr __aicore__ __forceinline__ Stripe Partition(uint32_t tokens, uint32_t qp)
{
    return {uint32_t(uint64_t(tokens) * qp / qps), uint32_t(uint64_t(tokens) * (qp + 1U) / qps)};
}
constexpr __aicore__ __forceinline__ Stripe Producer(uint32_t b, uint32_t i, uint32_t n)
{
    const uint32_t extra = b % n;
    const uint32_t begin = i * (b / n) + (i < extra ? i : extra);
    return {begin, begin + b / n + (i < extra ? 1U : 0U)};
}
// Rotate alternate strips by half a team so neighbouring experts do not
// leave a single worker with most of the cross-host contributions.
constexpr __aicore__ __forceinline__ Stripe ScatterStrip(uint32_t rows, uint32_t worker, uint32_t team, uint32_t strip,
                                                         uint32_t strips)
{
    const uint32_t lane = (strip & 1U) ? (worker + team / 2U) % team : worker;
    return Producer(rows, strip * team + lane, strips * team);
}
// Six quantizers feed each paired QP. Keep logical rows consecutive per
// producer for the expert ordinal histogram. Store their three fragments in
// phase order so a whole phase is a single contiguous RDMA write.
constexpr uint32_t packLanes = 6U, phases = 3U;
constexpr __aicore__ __forceinline__ uint32_t PhaseLimit(uint32_t n, uint32_t phase)
{
    return !phase        ? 0U
           : phase == 1U ? (n + 23U) / 24U
           : phase == 2U ? (5U * n + 47U) / 48U
                         : (n + packLanes - 1U) / packLanes;
}
constexpr __aicore__ __forceinline__ uint32_t PhaseEnd(uint32_t n, uint32_t phase)
{
    const uint32_t stop = PhaseLimit(n, phase) * packLanes;
    return n < stop ? n : stop;
}
constexpr __aicore__ __forceinline__ Stripe Quantizer(uint32_t bs, uint32_t worker)
{
    const auto stripe = Partition(bs, worker / packLanes);
    const auto part = Producer(stripe.end - stripe.begin, worker % packLanes, packLanes);
    return {stripe.begin + part.begin, stripe.begin + part.end};
}
constexpr __aicore__ __forceinline__ uint32_t WireStart(uint32_t n, uint32_t lane, uint32_t phase)
{
    const uint32_t begin = Producer(n, lane, packLanes).begin;
    const uint32_t before = PhaseLimit(n, phase), limit = PhaseLimit(n, phase + 1U);
    return PhaseEnd(n, phase) + (begin < limit * lane ? begin : limit * lane) - before * lane;
}
// Invert the balanced Producer partition. Empty stripes depend on no core.
constexpr __aicore__ __forceinline__ uint32_t ProducerId(uint32_t t, uint32_t base, uint32_t extra)
{
    const uint32_t split = extra * (base + 1U);
    return t < split ? t / (base + 1U) : extra + (t - split) / base;
}
constexpr __aicore__ __forceinline__ Stripe Producers(Stripe s, uint32_t b, uint32_t n)
{
    if (s.begin == s.end) return {0U, 0U};
    if (b < n) return s;
    const uint32_t base = b / n, extra = b % n;
    return {ProducerId(s.begin, base, extra), ProducerId(s.end - 1U, base, extra) + 1U};
}
// Reserve AIV 0..7 for the paired QPs. Interleave remaining cores across
// stripes so each QP has producers from several parts of the chip.
constexpr __aicore__ __forceinline__ uint32_t PrepackWorker(uint32_t core, uint32_t workers)
{
    const uint32_t i = core - qps;
    return Producer(workers, i % qps, qps).end - 1U - i / qps;
}
// The first row of senders after the eight data QPs runs the last
// quantizer of each stripe. Borrow the last one only if it has no input.
constexpr __aicore__ __forceinline__ uint32_t DirectoryOwner(uint32_t tokens, uint32_t workers)
{
    return workers >= qps && tokens < workers ? 2U * qps - 1U : 0U;
}
struct PrepackLayout {
    uint64_t rx, done, tx, ready, mirror, mirrorDone, routeReady, routeTx, routeRx, routeMirror, end;
};
constexpr __aicore__ __forceinline__ PrepackLayout PlanPrepack(EpServerDedupDataLayout data, uint32_t capacity,
                                                               uint32_t senders)
{
    const uint64_t rx = data.relayOffset;
    // Short routes end with the common QP0 ticket. Long routes still
    // write disjoint segments from the front of routeRx.
    const uint64_t routeRx = rx + uint64_t(capacity) * data.tokenStride;
    const uint64_t size = DispatchDedupAlign(capacity * 32U + 32U, 512U);
    const uint64_t done = routeRx + size - 32U;
    const uint64_t tx = done + 32U + uint64_t(qps) * 512U;
    const uint64_t ready = tx + uint64_t(capacity) * data.tokenStride;
    const uint64_t mirror = DispatchDedupAlign(ready + uint64_t(senders) * phases * 32U, 512U) + qps * 512U;
    const uint64_t mirrorDone = mirror + 2ULL * capacity * data.tokenStride;
    const uint64_t routeReady = mirrorDone + 2U * qps * 512U;
    const uint64_t routeTx = DispatchDedupAlign(routeReady + senders * 32U, 512U);
    return {rx,
            done,
            tx,
            ready,
            mirror,
            mirrorDone,
            routeReady,
            routeTx,
            routeRx,
            routeTx + size,
            routeTx + size + capacity * 32U};
}
constexpr __aicore__ __forceinline__ uint32_t RouteEntry(uint32_t expert, uint32_t ordinal)
{
    return expert | (ordinal << 16U);
}
constexpr __aicore__ __forceinline__ uint32_t RouteExpert(uint32_t word)
{
    return word & 0xffffU;
}
constexpr __aicore__ __forceinline__ uint32_t RouteOrdinal(uint32_t word)
{
    return word >> 16U;
}
// Compare five rank bits for all eight K slots in parallel.
constexpr __aicore__ __forceinline__ uint32_t RankSlots(uint32_t low, uint32_t mask, uint32_t rank)
{
    const uint32_t want = ((rank & 1U) | ((rank & 2U) << 7U) | ((rank & 4U) << 14U) | ((rank & 8U) << 21U)) * 255U;
    const uint32_t diff = low ^ want;
    const uint32_t halves = diff | (diff >> 16U);
    const uint32_t upper = (mask >> 8U) ^ (0U - (rank >> 4U));
    return mask & ~(halves | (halves >> 8U) | upper) & 255U;
}
// Match both expert and source-local ordinal. Distinct slots can target
// the same rank and a repeated expert can have multiple physical rows.
template <class Index>
__aicore__ __forceinline__ uint32_t SharedSlot(Index index, uint32_t mask, uint32_t position, uint32_t capacity,
                                               uint32_t localExperts, uint32_t rank)
{
    const uint32_t key = RouteEntry(rank * localExperts + (position / capacity) % localExperts, position % capacity);
    for (uint32_t i = 0U; mask; ++i, mask &= mask - 1U)
        if (index[2U * i] == key) return uint32_t(__builtin_ctz(mask));
    return UINT32_MAX;
}
// Each group of eight reduces to the lane with the source's low three bits.
// The two rank bits above the lane distinguish the four disjoint source sets.
constexpr __aicore__ __forceinline__ uint32_t Role(uint32_t rank, uint32_t source)
{
    return (rank ^ source) >> 3U;
}
// All offsets are relative to the selected symmetric window. Never use a
// rank's actual BS as a pitch. Keep immutable TX records until the SQ drains.
struct ReduceLayout {
    // Each column tile owns independent receive slots, including the two
    // half-group partials and the full-size raw fallback for every K slot.
    static constexpr uint32_t rows = 512U, slots = 8U;
    static constexpr uint32_t frameStride = 17U * 512U;
    static constexpr uint32_t txStride = frameStride, returnStride = frameStride;
    static constexpr uint64_t member = 3ULL << 30U;
    static constexpr uint64_t tx = member + 2ULL * rows * frameStride;
    static constexpr uint64_t rx = tx + rows * txStride;
    static constexpr uint64_t frames = rx + rows * returnStride;
    static constexpr uint64_t bytes = frames + 4ULL * rows * slots * frameStride - member;
    static constexpr __aicore__ __forceinline__ uint32_t Slot(uint32_t role, uint32_t t, uint32_t k)
    {
        return (role * rows + t) * slots + k;
    }
};
static_assert(ReduceLayout::member + 2ULL * ReduceLayout::bytes <= kEpServerDedupWindowUsableBytes);

// EP32 direct rows never need the legacy FIRST_HOP index. Keep the four
// source lengths and their immutable, lane-major folds in that handle tensor.
// Capacity sets the pitch even when a different source supplies every role.
// Each source has its own writer and a full DMA block, including empty sources.
constexpr uint32_t foldHeaderBytes = 4U * 32U;
constexpr __aicore__ __forceinline__ uint32_t FoldPitch(uint32_t capacity)
{
    const uint32_t rows = capacity <= 32U ? (capacity + 7U) / 8U : ((capacity + 63U) / 64U) * 8U;
    return (rows * 40U + 31U) & ~31U;
}
constexpr __aicore__ __forceinline__ uint32_t FoldLane(uint32_t capacity, uint32_t role, uint32_t q)
{
    return foldHeaderBytes + (role * (capacity < qps ? capacity : qps) + q) * FoldPitch(capacity);
}
constexpr __aicore__ __forceinline__ uint32_t FoldRow(uint32_t capacity, uint32_t role, uint32_t n, uint32_t t)
{
    const uint32_t lane = n <= 32U ? t & 7U : (t >> 3U) & 7U;
    const uint32_t row = n <= 32U ? t >> 3U : (t >> 6U) * 8U + (t & 7U);
    return FoldLane(capacity, role, lane) + 40U * row;
}
}  // namespace deep_ep::ep32_roce
