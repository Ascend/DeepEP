#pragma once
#include <cstdint>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>

namespace deep_ep {

constexpr uint32_t kEp16MaxTokens = 512U;
// The benchmark uses a small capacity for BS1-10 and M512 for large batches.
// Both host initialization and device specialization use this one threshold.
constexpr uint32_t kEp16MteCapacityLimit = 80U;
__aicore__ inline constexpr bool Ep16UsesMte(uint32_t capacity)
{
    return capacity <= kEp16MteCapacityLimit;
}

constexpr uint64_t kPair8ShapeStripe = 96ULL << 20U;
constexpr uint32_t kPair8HandleTag = 0x50325831U;

// EP16 owns disjoint Dispatch, MEM Combine, URMA and final flag regions.
// URMA already contains its own ping-pong banks; only MEM's remainder is split.
constexpr uint64_t kEp16DispatchBytes = 1ULL << 30U;
constexpr uint32_t kEp16DispatchBanks = 3U;
constexpr uint64_t kEp16DispatchBankBytes = 256ULL << 20U;
static_assert(kEp16DispatchBanks * kEp16DispatchBankBytes < kEp16DispatchBytes);
constexpr uint64_t kEp16CombineUrmaBytes = 512ULL << 20U;
constexpr uint64_t kEp16FlagTailBytes = DISPATCH_DEDUP_FLAG_BUFF_BYTES;
constexpr uint64_t kEp16CombineUrmaBase = kEpServerDedupPeerBytes - kEp16FlagTailBytes - kEp16CombineUrmaBytes;
constexpr uint64_t kEp16CombineMemBase = kEp16DispatchBytes;
constexpr uint64_t kEp16CombineMemBankBytes = (kEp16CombineUrmaBase - kEp16CombineMemBase) / 2U;
constexpr uint64_t kEp16MaxPeerBiasBytes = (kNumMaxRanksPerGroup - 1ULL) * 1024U;
static_assert(kEp16CombineMemBase + 2U * kEp16CombineMemBankBytes == kEp16CombineUrmaBase);
static_assert(kEp16CombineUrmaBase + kEp16CombineUrmaBytes + kEp16FlagTailBytes == kEpServerDedupPeerBytes);

// sender 逐 token 发送，16 个槽分成四组，仅在复用槽位时按组等待 DMA 完成。
constexpr uint32_t kLocalBatchTokens = 16U, kReceiverSlots = 8U, kReceiverBanks = 2U;
constexpr uint32_t kSenderGroupSlots = 4U, kRelayTileRows = 8U;
static_assert(kLocalBatchTokens == 4U * kSenderGroupSlots, "sender slots cover four completion groups");
constexpr uint32_t kEp16TokenSentinel = 0x7F807FFFU;  // BF16/FP8 NaN and symmetric INT8's reserved -128.
constexpr uint32_t kEp16CountTokenShift = 16U, kEp16CountValueMask = 0xFFFFU;
static_assert(kEp16MaxTokens * 8U <= kEp16CountValueMask);
static_assert((kEp16TokenSentinel >> kEp16CountTokenShift) > kEp16MaxTokens);
constexpr uint32_t kSenderCount = 8U, kRelayCount = 16U, kReceiverCount = 32U;
constexpr uint32_t kReceiverBegin = kSenderCount + kRelayCount;
constexpr uint32_t kEp16ReorderShards = (kReceiverCount + kSenderCount + 15U) / 16U;
constexpr uint32_t kEp16ReorderCountWords = 64U, kEp16ReorderCountStride = 512U;
constexpr uint32_t kEp16ReorderCountReadyWord = kEp16ReorderCountWords;
static_assert((kEp16ReorderCountReadyWord + 1U) * sizeof(uint32_t) <= kEp16ReorderCountStride);
constexpr uint32_t kEp16UrmaPeerQueues = 8U, kEp16UrmaQueueCapacity = 32U;
constexpr uint32_t kEp16UrmaWqeBytes = 64U;
constexpr uint32_t kCountProducerBegin = 40U, kCountProducerEnd = kCountProducerBegin + 16U;
constexpr uint32_t kCountRelayBegin = 28U, kCountRelayEnd = kCountRelayBegin + 8U;
static_assert(kCountProducerBegin >= kReceiverBegin &&
              kCountProducerEnd == kSenderCount + kRelayCount + kReceiverCount);
static_assert(kCountRelayBegin >= kReceiverBegin && kCountRelayEnd <= kCountProducerBegin);
constexpr uint32_t kRelayPairedRankBit = 8U;

// Each core owns a separate 512 B GM slot for its phase.
// Count/token readiness never compares the phase.
constexpr uint32_t kEp16PhaseOffset = 32U, kEp16PhaseStride = 512U;
constexpr uint64_t kEp16CountWatermarkOffset = 64ULL << 10U;
static_assert(kEp16PhaseOffset + uint64_t(kSenderCount + kRelayCount + kReceiverCount) * kEp16PhaseStride <=
              kEp16CountWatermarkOffset);
static_assert(kEp16CountWatermarkOffset + sizeof(uint32_t) <= kEpServerDedupControlBytes);

struct Ep16PeerSenderPlan {
    uint32_t peer_index;
    uint32_t shard;
    uint32_t shards;
};

// Each nonempty peer gets a sender first. Assign remaining cores to the peer
// with the largest tokens/core ratio; paired wins ties and is scheduled first.
// Counts use the Sender's existing 32 B scratch rows.
__aicore__ inline Ep16PeerSenderPlan Ep16PlanPeerSender(uint32_t core, __ubuf__ const uint32_t* counts,
                                                        uint32_t paired_index)
{
    uint32_t workers[kEp16UrmaPeerQueues]{}, allocated = 0U;
    for (uint32_t peer = 0U; peer < kEp16UrmaPeerQueues; ++peer) {
        workers[peer] = uint32_t(counts[peer * 8U] != 0U);
        allocated += workers[peer];
    }
    if (!allocated) return {paired_index, core, kSenderCount};
    while (allocated < kSenderCount) {
        uint32_t best = kEp16UrmaPeerQueues;
        for (uint32_t offset = 0U; offset < kEp16UrmaPeerQueues; ++offset) {
            const uint32_t peer = (paired_index + offset) & (kEp16UrmaPeerQueues - 1U);
            if (workers[peer] &&
                (best == kEp16UrmaPeerQueues || counts[peer * 8U] * workers[best] > counts[best * 8U] * workers[peer]))
                best = peer;
        }
        ++workers[best];
        ++allocated;
    }
    uint32_t first = 0U;
    for (uint32_t offset = 0U; offset < kEp16UrmaPeerQueues; ++offset) {
        const uint32_t peer = (paired_index + offset) & (kEp16UrmaPeerQueues - 1U);
        if (core < first + workers[peer]) return {peer, core - first, workers[peer]};
        first += workers[peer];
    }
    return {paired_index, core, kSenderCount};
}

__aicore__ inline constexpr uint32_t Ep16PeerShardOffset(uint32_t tokens, uint32_t shard, uint32_t shards)
{
    return shard * (tokens / shards) + math::min(shard, tokens % shards);
}

struct Ep16PeerRelayPlan {
    uint32_t peer_index;
    uint32_t shard;
    uint32_t shards;
};

// CountRelay includes self. Never assign more workers than selected tokens;
// excess Relay cores remain idle and still retire their previous SQ records.
__aicore__ inline Ep16PeerRelayPlan Ep16PlanPeerRelay(uint32_t core, __ubuf__ const uint32_t* counts,
                                                      uint32_t first_peer)
{
    uint32_t workers[kEp16UrmaPeerQueues]{}, allocated = 0U;
    for (uint32_t peer = 0U; peer < kEp16UrmaPeerQueues; ++peer) {
        workers[peer] = uint32_t(counts[peer * 8U] != 0U);
        allocated += workers[peer];
    }
    while (allocated < kRelayCount) {
        uint32_t best = kEp16UrmaPeerQueues;
        for (uint32_t offset = 0U; offset < kEp16UrmaPeerQueues; ++offset) {
            const uint32_t peer = (first_peer + offset) & (kEp16UrmaPeerQueues - 1U);
            if (workers[peer] && workers[peer] < counts[peer * 8U] &&
                (best == kEp16UrmaPeerQueues || counts[peer * 8U] * workers[best] > counts[best * 8U] * workers[peer]))
                best = peer;
        }
        if (best == kEp16UrmaPeerQueues) break;
        ++workers[best];
        ++allocated;
    }
    uint32_t first = 0U;
    for (uint32_t offset = 0U; offset < kEp16UrmaPeerQueues; ++offset) {
        const uint32_t peer = (first_peer + offset) & (kEp16UrmaPeerQueues - 1U);
        if (core < first + workers[peer]) return {peer, core - first, workers[peer]};
        first += workers[peer];
    }
    return {first_peer, 0U, 0U};
}

// Compact only the ordinal interval, keeping the original GM token identity.
__aicore__ inline uint32_t Ep16CompactPeerRelayTokens(__ubuf__ uint32_t* output, __ubuf__ const uint32_t* bitmap,
                                                      uint32_t first, uint32_t count, uint32_t bs)
{
    uint32_t ordinal = 0U, selected = 0U;
    for (uint32_t token = 0U; token < bs && selected < count; ++token) {
        if (!(bitmap[token / 32U] & (1U << (token % 32U)))) continue;
        if (ordinal++ >= first) output[selected++] = token;
    }
    return selected;
}

__aicore__ inline constexpr uint32_t Ep16NextBank(uint32_t bank)
{
    return bank + 1U == kEp16DispatchBanks ? 0U : bank + 1U;
}

__aicore__ inline constexpr uint32_t Ep16PreviousBank(uint32_t bank)
{
    return bank == 0U ? kEp16DispatchBanks - 1U : bank - 1U;
}

__aicore__ inline constexpr uint32_t Ep16EpochWord(uint32_t invocation)
{
    // Phase UINT32_MAX closes bank 0 before the counter restarts at phase 1.
    // Reuse phase 0's nonzero stamp; zero remains the uninitialized value.
    const uint32_t cycle = invocation == UINT32_MAX ? 0U : invocation;
    return (cycle + 1U) * 0x9E3779B9U;
}

__aicore__ inline constexpr bool is_sender(uint32_t core)
{
    return core < kSenderCount;
}

template <uint32_t Capacity>
struct Ep16PrepackPlan {
    static constexpr uint32_t kWorkers = 48U, kFirst = 3U, kGroup = 4U;
    static constexpr uint32_t kEach = Capacity / kWorkers, kExtra = Capacity % kWorkers;
    __aicore__ inline static constexpr uint32_t first(uint32_t p)
    {
        return p * kEach + math::min(p, kExtra);
    }
    __aicore__ inline static constexpr uint32_t rows(uint32_t count, uint32_t group)
    {
        const uint32_t start = group ? kFirst + (group - 1U) * kGroup : 0U;
        return count > start ? math::min(count - start, group ? kGroup : kFirst) : 0U;
    }
    __aicore__ inline static constexpr uint32_t prefix(uint32_t p, uint32_t group)
    {
        return p * rows(kEach, group) + math::min(p, kExtra) * (rows(kEach + 1U, group) - rows(kEach, group));
    }
    __aicore__ inline static constexpr uint32_t base(uint32_t group)
    {
        return group ? prefix(kWorkers, 0U) + (group > 1U ? prefix(kWorkers, 1U) : 0U) : 0U;
    }
    __aicore__ inline static constexpr uint32_t owner(uint32_t token)
    {
        const uint32_t split = kExtra * (kEach + 1U);
        return token < split ? token / (kEach + 1U) : kExtra + (token - split) / math::max(kEach, 1U);
    }
    __aicore__ inline static constexpr uint32_t active_prefix(uint32_t bs, uint32_t p, uint32_t group)
    {
        if (!bs) return 0U;
        const uint32_t last = owner(bs - 1U);
        return prefix(math::min(p, last), group) + (p > last ? rows(bs - first(last), group) : 0U);
    }
    __aicore__ inline static constexpr uint32_t slot(uint32_t token, uint32_t& run)
    {
        const uint32_t p = owner(token), row = token - first(p);
        const uint32_t group = row < kFirst ? 0U : (row < kFirst + kGroup ? 1U : 2U);
        const uint32_t start = group ? kFirst + (group - 1U) * kGroup : 0U;
        run = math::min(run, rows(kEach + uint32_t(p < kExtra), group) - (row - start));
        return base(group) + prefix(p, group) + row - start;
    }
    __aicore__ inline static constexpr uint32_t partition(uint32_t core)
    {
        return core >= kCountProducerBegin                         ? core - kCountProducerBegin
               : core >= kCountRelayBegin && core < kCountRelayEnd ? 16U + core - kCountRelayBegin
               : core < kReceiverBegin                             ? 24U + core - kSenderCount
               : core < kCountRelayBegin                           ? 40U + core - kReceiverBegin
                                                                   : 44U + core - kCountRelayEnd;
    }
};

template <uint32_t Capacity>
struct Ep16ActivePrepackPlan {
    static constexpr uint32_t kWorkers = 48U, kFirst = 3U, kGroup = 4U;
    uint32_t kEach, kExtra;
    __aicore__ inline constexpr explicit Ep16ActivePrepackPlan(uint32_t count)
        : kEach(count / kWorkers), kExtra(count % kWorkers)
    {
    }
    __aicore__ inline constexpr uint32_t first(uint32_t p) const
    {
        return p * kEach + math::min(p, kExtra);
    }
    __aicore__ inline static constexpr uint32_t rows(uint32_t count, uint32_t group)
    {
        const uint32_t start = group ? kFirst + (group - 1U) * kGroup : 0U;
        return count > start ? math::min(count - start, group ? kGroup : kFirst) : 0U;
    }
    __aicore__ inline constexpr uint32_t prefix(uint32_t p, uint32_t group) const
    {
        return p * rows(kEach, group) + math::min(p, kExtra) * (rows(kEach + 1U, group) - rows(kEach, group));
    }
    __aicore__ inline constexpr uint32_t base(uint32_t group) const
    {
        return group ? prefix(kWorkers, 0U) + (group > 1U ? prefix(kWorkers, 1U) : 0U) : 0U;
    }
    __aicore__ inline constexpr uint32_t owner(uint32_t token) const
    {
        const uint32_t split = kExtra * (kEach + 1U);
        return token < split ? token / (kEach + 1U) : kExtra + (token - split) / math::max(kEach, 1U);
    }
    __aicore__ inline constexpr uint32_t active_prefix(uint32_t bs, uint32_t p, uint32_t group) const
    {
        if (!bs) return 0U;
        const uint32_t last = owner(bs - 1U);
        return prefix(math::min(p, last), group) + (p > last ? rows(bs - first(last), group) : 0U);
    }
    __aicore__ inline constexpr uint32_t slot(uint32_t token, uint32_t& run) const
    {
        const uint32_t p = owner(token), row = token - first(p);
        const uint32_t group = row < kFirst ? 0U : (row < kFirst + kGroup ? 1U : 2U);
        const uint32_t start = group ? kFirst + (group - 1U) * kGroup : 0U;
        run = math::min(run, rows(kEach + uint32_t(p < kExtra), group) - (row - start));
        return base(group) + prefix(p, group) + row - start;
    }
    __aicore__ inline static constexpr uint32_t partition(uint32_t core)
    {
        return core >= kCountProducerBegin                         ? core - kCountProducerBegin
               : core >= kCountRelayBegin && core < kCountRelayEnd ? 16U + core - kCountRelayBegin
               : core < kReceiverBegin                             ? 24U + core - kSenderCount
               : core < kCountRelayBegin                           ? 40U + core - kReceiverBegin
                                                                   : 44U + core - kCountRelayEnd;
    }
};

namespace layout {

enum class InputMode : uint32_t { Fp8 = 1U, SharedSmoothInt8 = 2U };

__aicore__ inline constexpr uint32_t ceil_log2(uint32_t n)
{
    uint32_t bits = 0U;
    for (uint32_t v = n - 1U; v; v >>= 1U) ++bits;
    return bits;
}

template <bool Sampled = false>
struct TokenLayout {
    uint64_t num_hidden_bytes, num_sf_bytes;
    uint64_t aligned_sf_bytes, metadata_offset, payload_probes, physical_probes, probe_count, metadata_bytes,
        sample_bytes;
    uint8_t* base;

    __aicore__ inline constexpr TokenLayout(uint32_t h, InputMode mode, uint8_t* ptr = nullptr)
        : num_hidden_bytes(h),
          num_sf_bytes(mode == InputMode::Fp8 ? (static_cast<uint64_t>(h) + 127U) / 128U * 4U
                                              : (mode == InputMode::SharedSmoothInt8 ? 4U : 0U)),
          aligned_sf_bytes(math::align<uint64_t>(num_sf_bytes, 32U)),
          metadata_offset(h),
          payload_probes((get_full_num_bytes() + 511U) / 512U),
          physical_probes((get_wire_bytes() + 511U) / 512U),
          probe_count(physical_probes),
          metadata_bytes(aligned_sf_bytes + 64U),
          sample_bytes(payload_probes * 32U + metadata_bytes),
          base(ptr)
    {
    }

    __aicore__ inline constexpr uint32_t get_wire_bytes() const
    {
        return static_cast<uint32_t>(math::align<uint64_t>(get_payload_bytes(), 512U));
    }
    __aicore__ inline constexpr uint32_t get_payload_bytes() const
    {
        const uint64_t full = get_full_num_bytes();
        const uint64_t tail = full % 512U;
        const uint64_t padded = full - tail + (tail == 0U ? 0U : (tail <= 128U ? 128U : 512U));
        const uint64_t saved = full / 512U;
        const uint64_t tail_saved = saved > 4U ? saved - 4U : 0U;
        const uint64_t gap_words = (512U - tail - 4U) / 4U;
        const uint64_t minimum = full + 4U * (tail_saved + uint64_t(tail_saved > gap_words)) + 8U;
        // Every token is also a possible SGE / MTE request boundary. Keeping
        // the wire stride aligned makes arbitrary actual-BS shards safe and
        // keeps each in-band epoch in the same atomic packet as its payload.
        const uint64_t payload = math::max(padded, math::align<uint64_t>(minimum, 128U));
        return static_cast<uint32_t>(payload % 512U > 128U ? math::align<uint64_t>(payload, 512U) : payload);
    }
    __aicore__ inline constexpr uint32_t get_num_bytes() const
    {
        return static_cast<uint32_t>(Sampled ? sample_bytes : get_wire_bytes());
    }
    __aicore__ inline constexpr uint32_t get_valid_bytes() const
    {
        return static_cast<uint32_t>(get_full_num_bytes());
    }
    __aicore__ inline constexpr uint32_t get_gm_stride() const
    {
        return static_cast<uint32_t>(math::align<uint64_t>(get_wire_bytes(), 512U));
    }
    __aicore__ inline constexpr uint32_t get_probe_offset(uint32_t probe) const
    {
        return probe * 512U;
    }
    __aicore__ inline constexpr uint32_t get_sample_probe_offset(uint32_t probe) const
    {
        return probe * 32U;
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_base_ptr() const
    {
        return math::advance_ptr<T>(base, 0);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_hidden_ptr() const
    {
        static_assert(!Sampled, "probe samples do not contain the hidden payload");
        return get_base_ptr<T>();
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_metadata_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_expert_ids_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_expert_ordinals_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes + 16U));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_sf_ptr() const
    {
        return get_metadata_ptr<T>();
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_global_id_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes + 32U));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_probe_ptr(uint32_t probe) const
    {
        return math::advance_ptr<T>(base, Sampled ? get_sample_probe_offset(probe) : get_probe_offset(probe));
    }

private:
    __aicore__ inline constexpr uint64_t get_full_num_bytes() const
    {
        return num_hidden_bytes + aligned_sf_bytes + 64U;
    }

    __aicore__ inline constexpr uint64_t get_metadata_offset(uint64_t wire_offset) const
    {
        return Sampled ? payload_probes * 32U + wire_offset - metadata_offset : wire_offset;
    }
};

constexpr uint64_t kEp16MaxSlotBytes = TokenLayout<>(8192U, InputMode::Fp8).get_gm_stride();
struct DispatchGMLayout {
    uint64_t recv, mirror, count_recv, count_relay, end;

    // Fixed maximum reservations keep data and count addresses stable
    // when H/M/K change on the same Session.
    __aicore__ inline constexpr DispatchGMLayout(uint32_t bank, uint32_t ranks = 16U)
        : recv(uint64_t(bank) * kEp16DispatchBankBytes + kEpServerDedupControlBytes),
          mirror(recv + uint64_t(ranks) * kEp16MaxTokens * kEp16MaxSlotBytes),
          count_recv(mirror + uint64_t(kEp16MaxTokens) * kEp16MaxSlotBytes),
          count_relay(count_recv + uint64_t(ranks) * 512U),
          end(count_relay + 8U * 512U)
    {
    }

    __aicore__ inline constexpr bool Fits(uint32_t bank) const
    {
        return bank < kEp16DispatchBanks && end + kEp16MaxPeerBiasBytes <= uint64_t(bank + 1U) * kEp16DispatchBankBytes;
    }

    // Source and Relay can write the same peer concurrently. Each role owns
    // eight independent dense packet arrays, retained until bank retirement.
    __aicore__ inline constexpr uint64_t ReorderOffset(bool relay, uint32_t peer_index, uint32_t ordinal,
                                                       uint32_t wire_bytes) const
    {
        return math::align<uint64_t>(end, 512U) +
               (uint64_t(relay ? kEp16UrmaPeerQueues : 0U) + peer_index) * kEp16MaxTokens * wire_bytes +
               uint64_t(ordinal) * wire_bytes;
    }

    __aicore__ inline constexpr uint64_t ReorderCountOffset(uint32_t source, uint32_t shard, uint32_t wire_bytes) const
    {
        // Local histogram rows follow both staging roles. Each row keeps its
        // 256 B counts separate from the ready stamp and from other workers.
        return ReorderOffset(true, kEp16UrmaPeerQueues - 1U, kEp16MaxTokens, wire_bytes) +
               (uint64_t(source) * kEp16ReorderShards + shard) * kEp16ReorderCountStride;
    }

    __aicore__ inline constexpr bool ReorderFits(uint32_t bank, uint32_t wire_bytes) const
    {
        return bank < kEp16DispatchBanks && ReorderCountOffset(16U, 0U, wire_bytes) + kEp16MaxPeerBiasBytes <=
                                                uint64_t(bank + 1U) * kEp16DispatchBankBytes;
    }
};

// These are storage types, not offset tables. The count frame is shared by GM
// and UB; token payloads and compact probe samples have separate address views.
struct alignas(32) CountFrame {
    // counts[0] packs source BS in its high 16 bits. The low 16 bits
    // retain expert zero's count, keeping all expert counts aligned.
    uint32_t counts[64];
    uint32_t card_bitmap[16];
    uint32_t card_tokens;
    uint32_t num_tokens;
    uint32_t reserved[46];
};
static_assert(sizeof(CountFrame) == 512U && offsetof(CountFrame, counts) == 0U &&
              offsetof(CountFrame, card_bitmap) == 256U && offsetof(CountFrame, card_tokens) == 320U &&
              offsetof(CountFrame, num_tokens) == 324U && offsetof(CountFrame, reserved) == 328U);

template <uint32_t NumRanks>
struct alignas(256) CountPollUBLayout {
    uint32_t flags[NumRanks][8];
    uint32_t result[64];
};

struct alignas(256) Ep16UrmaQueueUBLayout {
    uint32_t entries[kEp16UrmaPeerQueues][kEp16UrmaQueueCapacity];
    uint32_t counts[kEp16UrmaPeerQueues];
    uint64_t remote_bases[kEp16UrmaPeerQueues];
    uint8_t headers[kEp16UrmaPeerQueues][kEp16UrmaWqeBytes];
    uint8_t wqes[kEp16UrmaQueueCapacity][kEp16UrmaWqeBytes];
};
static_assert(sizeof(Ep16UrmaQueueUBLayout) == 3840U);

template <typename State, uint32_t Hidden, uint32_t Stride, InputMode Mode>
struct UBLayoutWithBuffer;

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) UBLayoutWithBuffer<State, Hidden, Stride, InputMode::Fp8> {
    State state;
    uint8_t tokens[State::kTokenSlots][Stride];
};

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) UBLayoutWithBuffer<State, Hidden, Stride, InputMode::SharedSmoothInt8> {
    State state;
    float smooth[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
    // uint16_t keeps this layout available to the host without CANN's BF16 type.
    uint16_t input[2][math::align<uint64_t>(uint64_t(Hidden) * 2U, 256U) / 2U];
    float products[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
    float scalar[64];
    // Quantization writes directly into the acquired token slot.
    uint8_t tokens[State::kTokenSlots][Stride];
};

__aicore__ inline constexpr uint32_t ReceiverSlotCount(uint32_t hidden, uint32_t, uint32_t, uint32_t, InputMode)
{
    return hidden > 4096U ? 8U : 16U;
}

__aicore__ inline constexpr bool RelayReorderPipelineEnabled(uint32_t, uint32_t, uint32_t, uint32_t, InputMode)
{
    return true;
}

template <uint32_t NumRanks = 16U>
__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    InputMode mode)
{
    // Host admission mirrors the sizes of the actual arrays below. No host
    // consumer needs UB member offsets.
    const TokenLayout<> token(hidden, mode);
    const uint32_t receiver_slots = ReceiverSlotCount(hidden, capacity, experts, topk, mode);
    const uint64_t routes =
        math::align<uint64_t>(math::max(uint64_t(capacity) * topk, uint64_t(80U + capacity)) * 4U, 256U);
    const uint64_t poll = 256U;
    const uint64_t reset = token.probe_count * 32U;
    const uint64_t sender_state =
        math::align<uint64_t>(routes + math::align<uint64_t>(uint64_t(math::max(experts, capacity)) * 4U, 256U) + poll +
                                  (kLocalBatchTokens / 2U) * 32U + sizeof(Ep16UrmaQueueUBLayout) +
                                  math::align<uint64_t>(uint64_t(capacity) * 4U, 256U),
                              256U);
    const uint64_t quantization = mode == InputMode::SharedSmoothInt8
                                      ? 2U * math::align<uint64_t>(uint64_t(hidden) * 4U, 256U) +
                                            2U * math::align<uint64_t>(uint64_t(hidden) * 2U, 256U) + 256U
                                      : 0U;
    const uint64_t sender =
        sender_state + quantization +
        math::max(uint64_t(kLocalBatchTokens),
                  (uint64_t(capacity) * kEp16UrmaWqeBytes + token.get_num_bytes() - 1U) / token.get_num_bytes()) *
            token.get_num_bytes();
    const uint32_t relay_slots = hidden > 4096U ? 9U : kLocalBatchTokens;
    const uint64_t relay = math::align<uint64_t>(
        sender_state + 2U * relay_slots * token.get_num_bytes() + capacity * (sizeof(uint32_t) + 32U), 256U);
    const uint64_t staging = math::max(math::max(routes, uint64_t(NumRanks) * 512U),
                                       uint64_t(kReceiverBanks * receiver_slots) * token.get_num_bytes());
    const uint64_t receiver = math::align<uint64_t>(
        staging + math::align<uint64_t>(uint64_t(experts) * 4U, 256U) + receiver_slots * 32U +
            uint64_t(sizeof(CountPollUBLayout<NumRanks>)) + math::align<uint64_t>(uint64_t(experts / 16U) * 8U, 256U) +
            256U + receiver_slots * 32U +
            math::align<uint64_t>(
                uint64_t(math::max(32U, (capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount)) * 4U, 256U) +
            kReceiverBanks * receiver_slots * topk * 32U + kReceiverBanks * receiver_slots * 32U +
            receiver_slots * 32U + kReceiverBanks * receiver_slots * 32U,
        256U);
    return math::max(math::max(math::max(sender, relay), receiver), uint64_t(8192U)) + sizeof(CountFrame) +
           math::align<uint64_t>(64U + reset, 256U);
}

__aicore__ inline constexpr uint64_t QuantPackBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    InputMode mode)
{
    const uint64_t stride = TokenLayout<>(hidden, mode).get_num_bytes();
    const uint64_t routes =
        math::align<uint64_t>(math::max(uint64_t(capacity) * topk, uint64_t(80U + capacity)) * 4U, 256U);
    const uint64_t input =
        math::align<uint64_t>(mode == InputMode::SharedSmoothInt8 ? 36ULL * hidden : 6ULL * hidden + 4U, 32U);
    // Match only the packets a producer can own plus its route scratch.
    const uint64_t slots = (capacity + 47U) / 48U;
    return math::align<uint64_t>(
        input + 1024U + slots * stride + routes + 88U * 4U + math::align<uint64_t>(uint64_t(experts) * 4U, 256U), 256U);
}

template <class L, uint32_t Stride>
struct BufferLayout {
    void* base;
    uint32_t rows, tokens_per_row;

    __aicore__ inline BufferLayout(void* ptr, uint32_t num_rows, uint32_t tokens)
        : base(ptr), rows(num_rows), tokens_per_row(tokens)
    {
    }
    __aicore__ inline uint64_t get_num_bytes() const
    {
        return static_cast<uint64_t>(rows) * tokens_per_row * Stride;
    }
    __aicore__ inline void* get_buffer_end_ptr() const
    {
        return math::advance_ptr<void>(base, get_num_bytes());
    }
    __aicore__ inline TokenLayout<> get_token_buffer(uint64_t slot) const
    {
        return TokenLayout<>(L::kHiddenElems, L::kInputMode, math::advance_ptr<uint8_t>(base, slot * Stride));
    }
    __aicore__ inline TokenLayout<> get_token_buffer(uint32_t row, uint32_t token) const
    {
        return get_token_buffer(static_cast<uint64_t>(row) * tokens_per_row + token);
    }
};

template <class L>
using GmTokenBuffer = BufferLayout<L, L::kTokenGmStride>;
template <class L>
using UbTokenBuffer = BufferLayout<L, L::kTokenUbStride>;

template <class L>
struct EPWorkspaceLayout : DispatchGMLayout {
    __aicore__ inline constexpr EPWorkspaceLayout(uint32_t bank) : DispatchGMLayout(bank, L::kNumRanks) {}

    __aicore__ inline GmTokenBuffer<L> get_recv_buffer(__gm__ uint8_t* peer) const
    {
        return GmTokenBuffer<L>(math::advance_ptr<void>(peer, recv), L::kNumRanks, L::kCapacity);
    }
    __aicore__ inline GmTokenBuffer<L> get_mirror_buffer(__gm__ uint8_t* peer) const
    {
        return GmTokenBuffer<L>(math::advance_ptr<void>(peer, mirror), 1U, L::kCapacity);
    }
    __aicore__ inline __gm__ CountFrame* get_count_recv_ptr(__gm__ uint8_t* peer, uint32_t source = 0U) const
    {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_recv + static_cast<uint64_t>(source) * 512U);
    }
    __aicore__ inline __gm__ CountFrame* get_count_relay_ptr(__gm__ uint8_t* peer, uint32_t index) const
    {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_relay + static_cast<uint64_t>(index) * 512U);
    }
    __aicore__ inline __gm__ uint32_t* get_reorder_count_ptr(__gm__ uint8_t* peer, uint32_t source,
                                                             uint32_t shard) const
    {
        return math::advance_ptr<__gm__ uint32_t>(peer, ReorderCountOffset(source, shard, L::kTokenWireBytes));
    }
};

template <uint32_t HiddenElems, uint32_t Capacity, uint32_t Experts, uint32_t Topk, InputMode Mode,
          uint32_t NumRanks = 16U, uint32_t NumVecCores = 56U>
struct DispatchLayout {
    static_assert(HiddenElems > 0U && HiddenElems <= 8192U && HiddenElems % 32U == 0U);
    static_assert(NumRanks == 16U, "EP16 uses 16 ranks");
    static_assert(NumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 core partition requires 8 send, 16 relay, and 32 receiver cores");
    static_assert(Experts >= NumRanks && Experts <= 1024U && Experts % NumRanks == 0U);
    static_assert(Topk > 0U && Topk <= 8U && Topk <= Experts);
    static_assert(Capacity > 0U && Capacity <= kEp16MaxTokens);
    static_assert(Capacity * Topk < 0xFFFFU, "expert ordinals leave the invalid value reserved");

    static constexpr uint32_t kHiddenElems = HiddenElems;
    static constexpr uint32_t kCapacity = Capacity;
    static constexpr uint32_t kNumRanks = NumRanks;
    static constexpr uint32_t kNumVecCores = NumVecCores;
    static constexpr uint32_t kNumExperts = Experts;
    static constexpr uint32_t kExpertsPerRank = Experts / NumRanks;
    static constexpr uint32_t kTopK = Topk;
    static constexpr InputMode kInputMode = Mode;
    static constexpr uint32_t kReceiverSlots = ReceiverSlotCount(HiddenElems, Capacity, Experts, Topk, Mode);
    static constexpr TokenLayout<> kTokenLayout{HiddenElems, Mode};
    static constexpr uint32_t kHiddenBytes = uint32_t(kTokenLayout.num_hidden_bytes);
    static constexpr uint32_t kScaleBytes = static_cast<uint32_t>(kTokenLayout.num_sf_bytes);
    static constexpr uint32_t kScalesOffset = HiddenElems;
    static constexpr uint32_t kWeightBytes = Topk * 4U;
    static constexpr uint32_t kLocalFragmentBytes = 512U;
    static constexpr uint32_t kLocalFragments = uint32_t(kTokenLayout.physical_probes);
    // Every 512 B segment ends with an epoch word; the final segment can be short.
    static constexpr uint32_t kTokenProbeCount = uint32_t(kTokenLayout.probe_count);
    static constexpr uint32_t kPayloadProbeCount = uint32_t(kTokenLayout.payload_probes);
    static constexpr uint32_t kTokenWireBytes = kTokenLayout.get_num_bytes();
    static constexpr uint32_t kSlotBytes = kTokenLayout.get_payload_bytes();
    static constexpr uint16_t kProbeWordShift = 7U;
    static constexpr uint32_t kTokenValidBytes = kTokenLayout.get_valid_bytes();
    static constexpr uint32_t kTokenGmStride = kTokenLayout.get_gm_stride();
    static_assert(kTokenGmStride <= kEp16MaxSlotBytes, "EP16 packet fits the fixed GM reservation");
    static constexpr uint32_t kTokenUbStride = kTokenWireBytes;
    static constexpr bool kSplitNetwork =
        kHiddenBytes % 512U == 0U && kSlotBytes == kHiddenBytes + 128U && kSlotBytes < kTokenWireBytes;
    static constexpr uint64_t kNetworkMetaOffset = uint64_t(Capacity) * kHiddenBytes;
    __aicore__ inline static constexpr uint32_t NetworkShardOffset(uint32_t count, uint32_t shard, uint32_t shards)
    {
        if constexpr (kSplitNetwork)
            return math::min(count, Ep16PeerShardOffset((count + 7U) / 8U, shard, shards) * 8U);
        return Ep16PeerShardOffset(count, shard, shards);
    }
    static_assert(!kSplitNetwork || kNetworkMetaOffset + math::align<uint64_t>(Capacity, 4U) * 128U <=
                                        uint64_t(Capacity) * kTokenGmStride);

    static constexpr bool kLocalReorder = true;
    __aicore__ inline static constexpr bool LocalReorderEnabled(uint32_t)
    {
        return true;
    }
    __aicore__ inline static constexpr uint32_t ReceiverPacketStride(uint32_t entry, uint32_t compact_sources)
    {
        return compact_sources & (1U << (entry / Capacity)) ? kTokenWireBytes : kTokenGmStride;
    }
    __aicore__ inline static constexpr uint64_t ReceiverPacketOffset(uint32_t entry, uint32_t compact_sources)
    {
        return uint64_t(entry / Capacity) * Capacity * kTokenGmStride +
               uint64_t(entry % Capacity) * ReceiverPacketStride(entry, compact_sources);
    }
    static constexpr uint32_t kSampledMetadataOffset = kPayloadProbeCount * 32U;
    static constexpr uint32_t kSampledMetadataBytes = static_cast<uint32_t>(kTokenLayout.metadata_bytes);
    static constexpr uint32_t kTokenSampleBytes = static_cast<uint32_t>(kTokenLayout.sample_bytes);
    static constexpr uint32_t kTokenPayloadReadBytes = kScaleBytes > 0U ? kScalesOffset + kScaleBytes : kHiddenBytes;
    __aicore__ inline static constexpr uint32_t get_token_probe_offset(uint32_t probe)
    {
        return kTokenLayout.get_probe_offset(probe);
    }
    static constexpr uint32_t kTailProbeOffset = get_token_probe_offset(kTokenProbeCount - 1U);
    struct Wire {
        static constexpr uint16_t kInvalidExpertId = 0xFFFFU;
        static constexpr uint16_t kInvalidExpertOrdinal = 0xFFFFU;
        static constexpr uint32_t kExpertIdPhysical = HiddenElems + uint32_t(kTokenLayout.aligned_sf_bytes);
        static constexpr uint32_t kExpertOrdinalPhysical = kExpertIdPhysical + 16U;
        static constexpr uint32_t kExpertOrdinalBytes = 8U * sizeof(uint16_t);
        static constexpr uint32_t kGlobalIdPhysical = kExpertIdPhysical + 32U;
        struct alignas(32) RoutingIdentity {
            uint16_t expert_id[8];
            uint16_t expert_ordinal[8];
            uint32_t global_id;
            uint32_t reserved[7];
        };

        // Two groups of eight: ranks 0-7 and 8-15. Intra-group peers are written
        // directly; every inter-group peer is sent to the same-index card in the
        // other group (rank ^ 8), which relays to its group.
        __aicore__ inline static constexpr bool is_two_hop(uint32_t source, uint32_t target)
        {
            return ((source ^ target) & 8U) != 0U;
        }

        __aicore__ inline static constexpr uint32_t get_two_hop_target_rank(uint32_t source, uint32_t index)
        {
            return ((source ^ 8U) & 8U) | (index & 7U);
        }

        __aicore__ inline static constexpr uint32_t get_relay_index(uint32_t source, uint32_t target)
        {
            static_cast<void>(source);
            return target & 7U;
        }
    };

    // Epoch-based packet reuse: the last word of every 512 B segment carries the
    // invocation epoch, so stale banks never need a token-by-token reset. The
    // overwritten payload words are saved in unused metadata/tail bytes.
    static constexpr uint32_t kEpochStampOffset = kSlotBytes - 4U;
    static constexpr uint32_t kEpochSkipOffset = kSlotBytes - 8U;
    static constexpr uint32_t kMirrorTailOffset = kSlotBytes - 32U;
    static constexpr uint32_t kEpochSavedCount = kTokenValidBytes / 512U;
    static constexpr uint32_t kEpochReservedBase = Wire::kGlobalIdPhysical + 12U;
    static constexpr uint32_t kEpochTailPadBase = kTokenValidBytes;
    // The fifth reserved word can itself be an epoch; tail saves skip that hole.
    static constexpr uint32_t kEpochReservedWords = 4U;
    static constexpr uint32_t kEpochTailGapWords = (512U - kTokenValidBytes % 512U - 4U) / 4U;
    static constexpr uint32_t kEpochTailPadWords =
        (kTokenWireBytes - 8U - kTokenValidBytes) / 4U -
        uint32_t(kTokenWireBytes - 8U > kTokenValidBytes + kEpochTailGapWords * 4U);
    static_assert(kTokenWireBytes >= 32U && kTokenWireBytes >= kTokenValidBytes + 8U,
                  "epoch stamps require tail padding");
    static_assert(kTokenValidBytes - kEpochReservedBase == 20U, "routing reserved bytes");
    static_assert(kEpochReservedWords + kEpochTailPadWords >= kEpochSavedCount,
                  "epoch saved words fit unused metadata bytes");
    __aicore__ inline static constexpr uint32_t get_epoch_stamp_offset(uint32_t segment)
    {
        return (segment + 1U == kTokenProbeCount ? kSlotBytes : (segment + 1U) * 512U) - 4U;
    }
    __aicore__ inline static constexpr uint32_t get_epoch_saved_offset(uint32_t word)
    {
        const uint32_t tail = word - kEpochReservedWords;
        return word < kEpochReservedWords ? kEpochReservedBase + word * 4U
                                          : kEpochTailPadBase + (tail + uint32_t(tail >= kEpochTailGapWords)) * 4U;
    }

    static_assert(sizeof(CountFrame::counts) / sizeof(uint32_t) >= kExpertsPerRank);
    static_assert(sizeof(CountFrame::card_bitmap) * 8U >= Capacity);
    static_assert(sizeof(typename Wire::RoutingIdentity) == 64U);
    static_assert(Wire::kGlobalIdPhysical % 32U == 0U && Wire::kGlobalIdPhysical + 32U == kTokenValidBytes);
    static_assert(kTokenGmStride >= kTokenWireBytes && kTokenGmStride % 512U == 0U, "GM token base alignment");
    static_assert(kTokenWireBytes % 512U == 0U, "token requests use atomic 512 B packets");
    static_assert(kTokenUbStride >= kTokenWireBytes && kTokenUbStride % 32U == 0U, "UB token DMA alignment");
    static_assert(kSampledMetadataBytes >= 32U && kSampledMetadataBytes <= 512U, "one possibly short metadata block");
    static_assert(kTailProbeOffset + 32U <= kTokenWireBytes, "the last segment fits the wire packet");
    static_assert(kTokenProbeCount <= 64U, "sentinel probes fit one vector");
    static_assert(kTokenLayout.get_sample_probe_offset(kTokenProbeCount - 1U) + 32U <= kTokenSampleBytes);
    static_assert(kTokenPayloadReadBytes >= kHiddenBytes &&
                      math::align<uint64_t>(kTokenPayloadReadBytes, 32U) <= kTokenUbStride,
                  "one padded hidden/scale load stays inside its UB slot");

    static constexpr uint32_t kRouteWords =
        uint32_t(math::align<uint64_t>(math::max(uint64_t(Capacity) * Topk, uint64_t(80U + Capacity)) * 4U, 256U) / 4U);
    static constexpr uint32_t kSampleStride = uint32_t(math::align<uint64_t>(kTokenSampleBytes, 256U));
    static constexpr uint32_t kMaxTasks = math::max(32U, (Capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount);
    using CountPollUB = CountPollUBLayout<NumRanks>;

    struct alignas(256) SenderUBLayout {
        uint32_t routes[kRouteWords];
        uint32_t seen[math::align<uint64_t>(uint64_t(math::max(Experts, Capacity)) * 4U, 256U) / 4U];
        struct alignas(256) {
            uint32_t result[64];
        } poll;
        uint32_t packet_tails[kLocalBatchTokens / 2U][8];
        Ep16UrmaQueueUBLayout urma;
        alignas(256) uint32_t selected[math::align<uint64_t>(uint64_t(Capacity) * 4U, 256U) / 4U];
        static constexpr uint32_t kTokenSlots =
            math::max(kLocalBatchTokens, (Capacity * kEp16UrmaWqeBytes + kTokenUbStride - 1U) / kTokenUbStride);
    };
    using SenderUB = UBLayoutWithBuffer<SenderUBLayout, HiddenElems, kTokenUbStride, Mode>;
    static constexpr bool kRelayReorderPipeline =
        RelayReorderPipelineEnabled(HiddenElems, Capacity, Experts, Topk, Mode);
    struct alignas(256) RelayReorderUBLayout {
        // Queue and token-list fields retain the Sender state's exact offsets.
        SenderUBLayout state;
        uint8_t tokens[2U][HiddenElems > 4096U ? 9U : kLocalBatchTokens][kTokenUbStride];
        uint32_t probes[Capacity];
        uint32_t results[Capacity][8];
    };

    struct alignas(256) ReceiverUBLayout {
        // 路由计算完成后可复用 staging；接收 Count 快照在加载 payload 前退役。
        union {
            struct alignas(256) {
                uint32_t routes[kRouteWords];
            } counts;
            CountFrame received_counts[NumRanks];
            uint8_t tokens[kReceiverBanks * kReceiverSlots][kTokenUbStride];
        } staging;
        uint32_t prefix[math::align<uint64_t>(uint64_t(Experts) * 4U, 256U) / 4U];
        uint32_t probe_results[kReceiverSlots][8];
        struct {
            CountPollUB count;
        } control;
        int64_t totals[math::align<uint64_t>(uint64_t(kExpertsPerRank) * 8U, 256U) / 8U];
        uint32_t source_prefix[64];
        uint32_t pending[math::align<uint64_t>(uint64_t(kMaxTasks) * 4U, 256U) / 4U];
        // Ready snapshot row index; each record has its own 32 B stride.
        uint32_t ready[kReceiverSlots][8];
        uint32_t row_meta[kReceiverBanks * kReceiverSlots][Topk][8];
        uint32_t row_keys[kReceiverBanks * kReceiverSlots][8];
        uint32_t packet_tails[kReceiverSlots][8];
        uint32_t output_meta[kReceiverBanks * kReceiverSlots][8];
    };
    struct alignas(256) DispatchUBLayout {
        union {
            SenderUB sender;
            RelayReorderUBLayout relay_reorder;
            ReceiverUBLayout receiver;
            uint32_t init_pattern[2048];
        } workspace;
        // 每核只生产或转发一次 Count，源帧保留到 kernel 结束，不与 workspace 复用。
        CountFrame count_frame;
        alignas(256) uint32_t bitmap[16];
        uint32_t reset_pattern[kTokenProbeCount][8];
    };
    static_assert(sizeof(DispatchUBLayout) == WorkspaceBytes<NumRanks>(HiddenElems, Capacity, Experts, Topk, Mode),
                  "host admission and actual UB storage agree");
    static_assert(offsetof(DispatchUBLayout, count_frame) >= sizeof(SenderUB) &&
                      offsetof(DispatchUBLayout, count_frame) >= sizeof(RelayReorderUBLayout) &&
                      offsetof(DispatchUBLayout, count_frame) >= sizeof(ReceiverUBLayout),
                  "Count DMA source stays outside sender/receiver workspace");
    static_assert(kTokenUbStride == kTokenWireBytes, "UB buffer views use the compact wire stride");
    static_assert(kSampledMetadataOffset + kSampledMetadataBytes <= kSampleStride);
    static_assert(offsetof(SenderUBLayout, packet_tails) % 32U == 0U &&
                      offsetof(ReceiverUBLayout, packet_tails) % 32U == 0U,
                  "tail probe DMA alignment");
    static_assert(offsetof(ReceiverUBLayout, prefix) >= kReceiverBanks * kReceiverSlots * kTokenUbStride,
                  "payload loads do not overwrite row bases");

    inline static constexpr EPWorkspaceLayout<DispatchLayout> kBanks[kEp16DispatchBanks]{{0U}, {1U}, {2U}};
    static_assert(!kLocalReorder ||
                      (kBanks[0].ReorderFits(0U, kTokenWireBytes) && kBanks[1].ReorderFits(1U, kTokenWireBytes) &&
                       kBanks[2].ReorderFits(2U, kTokenWireBytes)),
                  "source and Relay staging must fit every Dispatch bank including peer bias");
};

}  // namespace layout
}  // namespace deep_ep

// Original MTE template; no Combine metadata work.
namespace deep_ep::ep16_mte {

constexpr uint32_t kEp16MaxTokens = 512U;
constexpr uint64_t kPair8ShapeStripe = 96ULL << 20U;
constexpr uint32_t kPlanTokens = 7U, kPlanRecordBytes = 64U;
constexpr uint64_t kPlanAreaBytes = ((kEp16MaxTokens + kPlanTokens - 1U) / kPlanTokens) * 512U;
constexpr uint32_t kPair8HandleTag = 0x50325831U;

// EP16 owns disjoint Dispatch, MEM Combine, URMA and final flag regions.
// URMA already contains its own ping-pong banks; only MEM's remainder is split.
constexpr uint64_t kEp16DispatchBytes = 1ULL << 30U;
constexpr uint32_t kEp16DispatchBanks = 3U;
constexpr uint64_t kEp16DispatchBankBytes = 256ULL << 20U;
static_assert(kEp16DispatchBanks * kEp16DispatchBankBytes < kEp16DispatchBytes);
constexpr uint64_t kEp16CombineUrmaBytes = 512ULL << 20U;
constexpr uint64_t kEp16FlagTailBytes = DISPATCH_DEDUP_FLAG_BUFF_BYTES;
constexpr uint64_t kEp16CombineUrmaBase = kEpServerDedupPeerBytes - kEp16FlagTailBytes - kEp16CombineUrmaBytes;
constexpr uint64_t kEp16CombineMemBase = kEp16DispatchBytes;
constexpr uint64_t kEp16CombineMemBankBytes = (kEp16CombineUrmaBase - kEp16CombineMemBase) / 2U;
constexpr uint64_t kEp16MaxPeerBiasBytes = (kNumMaxRanksPerGroup - 1ULL) * 1024U;
static_assert(kEp16CombineMemBase + 2U * kEp16CombineMemBankBytes == kEp16CombineUrmaBase);
static_assert(kEp16CombineUrmaBase + kEp16CombineUrmaBytes + kEp16FlagTailBytes == kEpServerDedupPeerBytes);

constexpr uint32_t kLocalBatchTokens = 8U, kReceiverSlots = 8U, kReceiverBanks = 2U;
constexpr uint32_t kEp16TokenSentinel = 0x7F807FFFU;  // BF16/FP8 NaN and symmetric INT8's reserved -128.
constexpr uint32_t kEp16CountTokenShift = 16U, kEp16CountValueMask = 0xFFFFU;
static_assert(kEp16MaxTokens * 8U <= kEp16CountValueMask);
static_assert((kEp16TokenSentinel >> kEp16CountTokenShift) > kEp16MaxTokens);
constexpr uint32_t kSenderCount = 12U, kRelayCount = 12U, kReceiverCount = 32U;
constexpr uint32_t kReceiverBegin = kSenderCount + kRelayCount;
constexpr uint32_t kCountProducerEnd = kSenderCount + 16U, kCountRelayEnd = kCountProducerEnd + 6U;
static_assert(kCountProducerEnd - kSenderCount == 16U);
constexpr uint32_t kRelayPairedRankBit = 2U;

// Each core owns a separate 512 B GM slot for its Scalar bank state.
// This selects addresses only; count/plan/token readiness never compares it.
constexpr uint32_t kEp16PhaseOffset = 32U, kEp16PhaseStride = 512U;
static_assert(kEp16PhaseOffset + sizeof(uint32_t) <= kEp16PhaseStride);
static_assert(kEp16PhaseOffset + uint64_t(kSenderCount + kRelayCount + kReceiverCount) * kEp16PhaseStride <=
              kEpServerDedupControlBytes);

__aicore__ inline constexpr uint32_t Ep16NextBank(uint32_t bank)
{
    return bank + 1U == kEp16DispatchBanks ? 0U : bank + 1U;
}

__aicore__ inline constexpr uint32_t Ep16PreviousBank(uint32_t bank)
{
    return bank == 0U ? kEp16DispatchBanks - 1U : bank - 1U;
}

__aicore__ inline constexpr bool is_sender(uint32_t core)
{
    return core < kSenderCount;
}

namespace layout {

enum class InputMode : uint32_t { Fp8 = 1U, SharedSmoothInt8 = 2U };

__aicore__ inline constexpr uint32_t ceil_log2(uint32_t n)
{
    uint32_t bits = 0U;
    for (uint32_t v = n - 1U; v; v >>= 1U) ++bits;
    return bits;
}

template <bool Sampled = false>
struct TokenLayout {
    uint64_t num_hidden_bytes, num_sf_bytes;
    uint64_t aligned_sf_bytes, metadata_offset, payload_probes, physical_probes, probe_count, metadata_bytes,
        sample_bytes;
    uint8_t* base;

    __aicore__ inline constexpr TokenLayout(uint32_t h, InputMode mode, uint8_t* ptr = nullptr)
        : num_hidden_bytes(h),
          num_sf_bytes(mode == InputMode::Fp8 ? (static_cast<uint64_t>(h) + 127U) / 128U * 4U
                                              : (mode == InputMode::SharedSmoothInt8 ? 4U : 0U)),
          aligned_sf_bytes(math::align<uint64_t>(num_sf_bytes, 32U)),
          metadata_offset(h),
          payload_probes((get_full_num_bytes() + 511U) / 512U),
          physical_probes((get_full_num_bytes() + 511U) / 512U),
          probe_count(physical_probes),
          metadata_bytes(aligned_sf_bytes + 64U),
          sample_bytes(payload_probes * 32U + metadata_bytes),
          base(ptr)
    {
    }

    __aicore__ inline constexpr uint32_t get_num_bytes() const
    {
        const uint64_t full = get_full_num_bytes();
        const uint64_t tail = full % 512U;
        return static_cast<uint32_t>(Sampled ? sample_bytes
                                             : full - tail + (tail == 0U ? 0U : (tail <= 128U ? 128U : 512U)));
    }
    __aicore__ inline constexpr uint32_t get_valid_bytes() const
    {
        return static_cast<uint32_t>(get_full_num_bytes());
    }
    __aicore__ inline constexpr uint32_t get_gm_stride() const
    {
        return static_cast<uint32_t>(math::align<uint64_t>(get_full_num_bytes(), 512U));
    }
    __aicore__ inline constexpr uint32_t get_probe_offset(uint32_t probe) const
    {
        return probe * 512U;
    }
    __aicore__ inline constexpr uint32_t get_sample_probe_offset(uint32_t probe) const
    {
        return probe * 32U;
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_base_ptr() const
    {
        return math::advance_ptr<T>(base, 0);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_hidden_ptr() const
    {
        static_assert(!Sampled, "probe samples do not contain the hidden payload");
        return get_base_ptr<T>();
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_metadata_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_expert_ids_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_expert_ordinals_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes + 16U));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_sf_ptr() const
    {
        return get_metadata_ptr<T>();
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_global_id_ptr() const
    {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes + 32U));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_probe_ptr(uint32_t probe) const
    {
        return math::advance_ptr<T>(base, Sampled ? get_sample_probe_offset(probe) : get_probe_offset(probe));
    }

private:
    __aicore__ inline constexpr uint64_t get_full_num_bytes() const
    {
        return num_hidden_bytes + aligned_sf_bytes + 64U;
    }

    __aicore__ inline constexpr uint64_t get_metadata_offset(uint64_t wire_offset) const
    {
        return Sampled ? payload_probes * 32U + wire_offset - metadata_offset : wire_offset;
    }
};

constexpr uint64_t kEp16MaxSlotBytes = TokenLayout<>(8192U, InputMode::Fp8).get_gm_stride();
constexpr uint64_t kPair8PlanInbox =
    kEpServerDedupControlBytes + (kNumMaxRanksPerGroup + 1ULL) * kEp16MaxTokens * kEp16MaxSlotBytes + 22ULL * 512U;
static_assert(kPair8PlanInbox + kPlanAreaBytes + kEp16MaxPeerBiasBytes <= kEp16DispatchBankBytes);

__aicore__ inline constexpr uint64_t Ep16PlanInbox(uint32_t bank, uint32_t block)
{
    return uint64_t(bank) * kEp16DispatchBankBytes + kPair8PlanInbox + uint64_t(block) * 512U;
}

struct DispatchGMLayout {
    uint64_t recv, mirror, count_recv, count_relay, end;

    // Fixed maximum reservations keep data, count and plan addresses stable
    // when H/M/K change on the same Session.
    __aicore__ inline constexpr DispatchGMLayout(uint32_t bank, uint32_t ranks = 16U)
        : recv(uint64_t(bank) * kEp16DispatchBankBytes + kEpServerDedupControlBytes),
          mirror(recv + uint64_t(ranks) * kEp16MaxTokens * kEp16MaxSlotBytes),
          count_recv(mirror + uint64_t(kEp16MaxTokens) * kEp16MaxSlotBytes),
          count_relay(count_recv + uint64_t(ranks) * 512U),
          end(count_relay + 6U * 512U + kPlanAreaBytes)
    {
    }

    __aicore__ inline constexpr bool Fits(uint32_t bank) const
    {
        return bank < kEp16DispatchBanks && end + kEp16MaxPeerBiasBytes <= uint64_t(bank + 1U) * kEp16DispatchBankBytes;
    }
};

// These are storage types, not offset tables. The count frame is shared by GM
// and UB; token payloads and compact probe samples have separate address views.
struct alignas(32) CountFrame {
    // counts[0] packs source BS in its high 16 bits. The low 16 bits
    // retain expert zero's count, keeping all expert counts aligned.
    uint32_t counts[64];
    uint32_t card_bitmap[16];
    uint32_t card_tokens;
    uint32_t num_tokens;
    uint32_t reserved[46];
};
static_assert(sizeof(CountFrame) == 512U && offsetof(CountFrame, counts) == 0U &&
              offsetof(CountFrame, card_bitmap) == 256U && offsetof(CountFrame, card_tokens) == 320U &&
              offsetof(CountFrame, num_tokens) == 324U && offsetof(CountFrame, reserved) == 328U);

template <uint32_t NumRanks>
struct alignas(256) CountPollUBLayout {
    uint32_t flags[NumRanks][8];
    uint32_t result[64];
};

template <typename State, uint32_t Hidden, uint32_t Stride, InputMode Mode>
struct UBLayoutWithBuffer;

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) UBLayoutWithBuffer<State, Hidden, Stride, InputMode::Fp8> {
    State state;
    uint8_t tokens[kLocalBatchTokens][Stride];
};

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) UBLayoutWithBuffer<State, Hidden, Stride, InputMode::SharedSmoothInt8> {
    State state;
    float smooth[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
    // uint16_t keeps this layout available to the host without CANN's BF16 type.
    uint16_t input[2][math::align<uint64_t>(uint64_t(Hidden) * 2U, 256U) / 2U];
    float products[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
    float scalar[64];
    // Quantization writes directly into the acquired token slot.
    uint8_t tokens[kLocalBatchTokens][Stride];
};

template <uint32_t NumRanks = 16U>
__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    InputMode mode)
{
    // Host admission mirrors the sizes of the actual arrays below. No host
    // consumer needs UB member offsets.
    const TokenLayout<> token(hidden, mode);
    const uint64_t routes = math::align<uint64_t>(uint64_t(capacity) * topk * 4U, 256U);
    const uint64_t poll = 256U;
    const uint64_t reset = token.probe_count * 32U;
    const uint64_t sender_state = routes + math::align<uint64_t>(uint64_t(experts) * 4U, 256U) + poll;
    const uint64_t quantization = mode == InputMode::SharedSmoothInt8
                                      ? 2U * math::align<uint64_t>(uint64_t(hidden) * 4U, 256U) +
                                            2U * math::align<uint64_t>(uint64_t(hidden) * 2U, 256U) + 256U
                                      : 0U;
    const uint64_t sender = sender_state + quantization + kLocalBatchTokens * token.get_num_bytes();
    const uint64_t plan_frames = math::ceil_div(math::ceil_div(capacity, kPlanTokens), NumRanks);
    const uint64_t count_publish = math::align<uint64_t>(routes + 512U + plan_frames * 512U, 256U);
    const uint64_t staging = math::max(math::max(count_publish, uint64_t(NumRanks) * 512U),
                                       uint64_t(kReceiverBanks * kReceiverSlots) * token.get_num_bytes());
    const uint64_t receiver = math::align<uint64_t>(
        staging + math::align<uint64_t>(uint64_t(experts) * 4U, 256U) + 256U +
            uint64_t(sizeof(CountPollUBLayout<NumRanks>)) + math::align<uint64_t>(uint64_t(experts / 16U) * 8U, 256U) +
            512U +
            math::align<uint64_t>(uint64_t((capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount) * 4U, 256U) +
            kReceiverBanks * kReceiverSlots * topk * 32U + kReceiverBanks * kReceiverSlots * 32U,
        256U);
    return math::max(math::max(sender, receiver), uint64_t(8192U)) + math::align<uint64_t>(64U + reset, 256U);
}

template <class L, uint32_t Stride>
struct BufferLayout {
    void* base;
    uint32_t rows, tokens_per_row;

    __aicore__ inline BufferLayout(void* ptr, uint32_t num_rows, uint32_t tokens)
        : base(ptr), rows(num_rows), tokens_per_row(tokens)
    {
    }
    __aicore__ inline uint64_t get_num_bytes() const
    {
        return static_cast<uint64_t>(rows) * tokens_per_row * Stride;
    }
    __aicore__ inline void* get_buffer_end_ptr() const
    {
        return math::advance_ptr<void>(base, get_num_bytes());
    }
    __aicore__ inline TokenLayout<> get_token_buffer(uint64_t slot) const
    {
        return TokenLayout<>(L::kHiddenElems, L::kInputMode, math::advance_ptr<uint8_t>(base, slot * Stride));
    }
    __aicore__ inline TokenLayout<> get_token_buffer(uint32_t row, uint32_t token) const
    {
        return get_token_buffer(static_cast<uint64_t>(row) * tokens_per_row + token);
    }
};

template <class L>
using GmTokenBuffer = BufferLayout<L, L::kTokenGmStride>;
template <class L>
using UbTokenBuffer = BufferLayout<L, L::kTokenUbStride>;

template <class L>
struct EPWorkspaceLayout : DispatchGMLayout {
    __aicore__ inline constexpr EPWorkspaceLayout(uint32_t bank) : DispatchGMLayout(bank, L::kNumRanks) {}

    __aicore__ inline GmTokenBuffer<L> get_recv_buffer(__gm__ uint8_t* peer) const
    {
        return GmTokenBuffer<L>(math::advance_ptr<void>(peer, recv), L::kNumRanks, L::kCapacity);
    }
    __aicore__ inline GmTokenBuffer<L> get_mirror_buffer(__gm__ uint8_t* peer) const
    {
        return GmTokenBuffer<L>(math::advance_ptr<void>(peer, mirror), 1U, L::kCapacity);
    }
    __aicore__ inline __gm__ CountFrame* get_count_recv_ptr(__gm__ uint8_t* peer, uint32_t source = 0U) const
    {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_recv + static_cast<uint64_t>(source) * 512U);
    }
    __aicore__ inline __gm__ CountFrame* get_count_relay_ptr(__gm__ uint8_t* peer, uint32_t index) const
    {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_relay + static_cast<uint64_t>(index) * 512U);
    }
    __aicore__ inline __gm__ uint8_t* get_plan_ptr(__gm__ uint8_t* peer, uint32_t block) const
    {
        return math::advance_ptr<__gm__ uint8_t>(peer, count_relay + 6ULL * 512U + uint64_t(block) * 512U);
    }
};

template <uint32_t HiddenElems, uint32_t Capacity, uint32_t Experts, uint32_t Topk, InputMode Mode,
          uint32_t NumRanks = 16U, uint32_t NumVecCores = 56U>
struct DispatchLayout {
    static_assert(HiddenElems > 0U && HiddenElems <= 8192U && HiddenElems % 32U == 0U);
    static_assert(NumRanks == 16U, "EP16 uses 16 ranks");
    static_assert(NumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 core partition requires 12 send, 12 relay, and 32 receiver cores");
    static_assert(Experts >= NumRanks && Experts <= 1024U && Experts % NumRanks == 0U);
    static_assert(Topk > 0U && Topk <= 8U && Topk <= Experts);
    static_assert(Capacity > 0U && Capacity <= kEp16MaxTokens);
    static_assert(Capacity * Topk < 0xFFFFU, "expert ordinals leave the invalid value reserved");

    static constexpr uint32_t kHiddenElems = HiddenElems;
    static constexpr uint32_t kCapacity = Capacity;
    static constexpr uint32_t kNumRanks = NumRanks;
    static constexpr uint32_t kNumVecCores = NumVecCores;
    static constexpr uint32_t kNumExperts = Experts;
    static constexpr uint32_t kExpertsPerRank = Experts / NumRanks;
    static constexpr uint32_t kTopK = Topk;
    static constexpr bool kPair8 = true;
    static constexpr InputMode kInputMode = Mode;
    static constexpr TokenLayout<> kTokenLayout{HiddenElems, Mode};
    static constexpr uint32_t kHiddenBytes = uint32_t(kTokenLayout.num_hidden_bytes);
    static constexpr uint32_t kScaleBytes = static_cast<uint32_t>(kTokenLayout.num_sf_bytes);
    static constexpr uint32_t kScalesOffset = HiddenElems;
    static constexpr uint32_t kWeightBytes = Topk * 4U;
    static constexpr uint32_t kLocalFragmentBytes = 512U;
    static constexpr uint32_t kLocalFragments = uint32_t(kTokenLayout.physical_probes);
    // Every transmitted 512 B packet, including the padded 128 B tail,
    // uses its first 32 B as data-as-flag. Padding follows all valid bytes.
    static constexpr uint32_t kTokenProbeCount = uint32_t(kTokenLayout.probe_count);
    static constexpr uint32_t kPayloadProbeCount = uint32_t(kTokenLayout.payload_probes);
    static constexpr uint32_t kTokenWireBytes = kTokenLayout.get_num_bytes();
    static constexpr uint32_t kSlotBytes = kTokenWireBytes;
    static constexpr uint16_t kProbeWordShift = 7U;
    static constexpr uint32_t kTokenValidBytes = kTokenLayout.get_valid_bytes();
    static constexpr uint32_t kTokenGmStride = kTokenLayout.get_gm_stride();
    static_assert(kTokenGmStride <= kEp16MaxSlotBytes, "EP16 packet fits the fixed GM reservation");
    static constexpr uint32_t kTokenUbStride = kTokenWireBytes;
    static constexpr uint32_t kSampledMetadataOffset = kPayloadProbeCount * 32U;
    static constexpr uint32_t kSampledMetadataBytes = static_cast<uint32_t>(kTokenLayout.metadata_bytes);
    static constexpr uint32_t kTokenSampleBytes = static_cast<uint32_t>(kTokenLayout.sample_bytes);
    static constexpr uint32_t kTokenPayloadReadBytes = kScaleBytes > 0U ? kScalesOffset + kScaleBytes : kHiddenBytes;
    __aicore__ inline static constexpr uint32_t get_token_probe_offset(uint32_t probe)
    {
        return kTokenLayout.get_probe_offset(probe);
    }
    struct Wire {
        static constexpr uint16_t kInvalidExpertId = 0xFFFFU;
        static constexpr uint16_t kInvalidExpertOrdinal = 0xFFFFU;
        static constexpr uint32_t kExpertIdPhysical = HiddenElems + uint32_t(kTokenLayout.aligned_sf_bytes);
        static constexpr uint32_t kExpertOrdinalPhysical = kExpertIdPhysical + 16U;
        static constexpr uint32_t kExpertOrdinalBytes = 8U * sizeof(uint16_t);
        static constexpr uint32_t kGlobalIdPhysical = kExpertIdPhysical + 32U;
        struct alignas(32) RoutingIdentity {
            uint16_t expert_id[8];
            uint16_t expert_ordinal[8];
            uint32_t global_id;
            uint32_t reserved[7];
        };

        __aicore__ inline static constexpr bool is_two_hop(uint32_t source, uint32_t target)
        {
            return ((source ^ target) & 2U) != 0U && source / 4U != target / 4U;
        }

        __aicore__ inline static constexpr uint32_t get_two_hop_target_rank(uint32_t source, uint32_t index)
        {
            const uint32_t group = source / 4U, g = index / 2U;
            return ((g + uint32_t(g >= group)) << 2U) | ((source ^ 2U) & 2U) | (index & 1U);
        }

        __aicore__ inline static constexpr uint32_t get_relay_index(uint32_t source, uint32_t target)
        {
            const uint32_t source_group = source / 4U, target_group = target / 4U;
            return (target_group - static_cast<uint32_t>(target_group > source_group)) * 2U + (target & 1U);
        }
    };

    static_assert(sizeof(CountFrame::counts) / sizeof(uint32_t) >= kExpertsPerRank);
    static_assert(sizeof(CountFrame::card_bitmap) * 8U >= Capacity);
    static_assert(sizeof(typename Wire::RoutingIdentity) == 64U);
    static_assert(Wire::kGlobalIdPhysical % 32U == 0U && Wire::kGlobalIdPhysical + 32U == kTokenValidBytes);
    static_assert(kTokenGmStride >= kTokenWireBytes && kTokenGmStride % 512U == 0U, "GM token base alignment");
    static_assert(kTokenWireBytes % 32U == 0U, "token DMA alignment");
    static_assert(kTokenUbStride >= kTokenWireBytes && kTokenUbStride % 32U == 0U, "UB token DMA alignment");
    static_assert(kSampledMetadataBytes >= 32U && kSampledMetadataBytes <= 512U, "one possibly short metadata block");
    static_assert(static_cast<uint64_t>(get_token_probe_offset(kTokenProbeCount - 1U)) + 32U <= kTokenWireBytes,
                  "the last probe stays inside its token slot");
    static_assert(kTokenProbeCount <= 64U, "sentinel probes fit one vector");
    static_assert(kTokenLayout.get_sample_probe_offset(kTokenProbeCount - 1U) + 32U <= kTokenSampleBytes);
    static_assert(kTokenPayloadReadBytes >= kHiddenBytes &&
                      math::align<uint64_t>(kTokenPayloadReadBytes, 32U) <= kTokenUbStride,
                  "one padded hidden/scale load stays inside its UB slot");

    static constexpr uint32_t kRouteWords = uint32_t(math::align<uint64_t>(uint64_t(Capacity) * Topk * 4U, 256U) / 4U);
    static constexpr uint32_t kSampleStride = uint32_t(math::align<uint64_t>(kTokenSampleBytes, 256U));
    static constexpr uint32_t kMaxTasks = (Capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount;
    static constexpr uint32_t kPlanPublishFrames = math::ceil_div(math::ceil_div(Capacity, kPlanTokens), NumRanks);
    using CountPollUB = CountPollUBLayout<NumRanks>;

    struct alignas(256) SenderUBLayout {
        uint32_t routes[kRouteWords];
        uint32_t seen[math::align<uint64_t>(uint64_t(Experts) * 4U, 256U) / 4U];
        struct alignas(256) {
            uint32_t result[64];
        } poll;
    };
    using SenderUB = UBLayoutWithBuffer<SenderUBLayout, HiddenElems, kTokenUbStride, Mode>;

    struct alignas(256) ReceiverUBLayout {
        // Count production/forwarding finishes before prefix construction;
        // the count snapshot is retired before any payload slot is loaded.
        union {
            struct alignas(256) {
                uint32_t routes[kRouteWords];
                CountFrame frame;
                uint8_t plans[kPlanPublishFrames][512];
            } counts;
            CountFrame received_counts[NumRanks];
            uint8_t tokens[kReceiverBanks * kReceiverSlots][kTokenUbStride];
        } staging;
        uint32_t prefix[math::align<uint64_t>(uint64_t(Experts) * 4U, 256U) / 4U];
        uint32_t probe_results[kReceiverSlots][8];
        struct {
            CountPollUB count;
        } control;
        int64_t totals[math::align<uint64_t>(uint64_t(kExpertsPerRank) * 8U, 256U) / 8U];
        uint32_t source_prefix[64];
        uint32_t pending[math::align<uint64_t>(uint64_t(kMaxTasks) * 4U, 256U) / 4U];
        // Ready snapshot row index; each record has its own 32 B stride.
        uint32_t ready[kReceiverSlots][8];
        uint32_t row_meta[kReceiverBanks * kReceiverSlots][Topk][8];
        uint32_t row_keys[kReceiverBanks * kReceiverSlots][8];
    };
    struct alignas(256) DispatchUBLayout {
        union {
            SenderUB sender;
            ReceiverUBLayout receiver;
            uint32_t init_pattern[2048];
        } workspace;
        alignas(256) uint32_t bitmap[16];
        uint32_t reset_pattern[kTokenProbeCount][8];
    };
    static_assert(sizeof(DispatchUBLayout) == WorkspaceBytes<NumRanks>(HiddenElems, Capacity, Experts, Topk, Mode),
                  "host admission and actual UB storage agree");
    static_assert(kTokenUbStride == kTokenWireBytes, "UB buffer views use the compact wire stride");
    static_assert(kSampledMetadataOffset + kSampledMetadataBytes <= kSampleStride);
    static_assert(offsetof(ReceiverUBLayout, prefix) >= kReceiverBanks * kReceiverSlots * kTokenUbStride,
                  "payload loads do not overwrite row bases");

    inline static constexpr EPWorkspaceLayout<DispatchLayout> kBanks[kEp16DispatchBanks]{{0U}, {1U}, {2U}};
};

}  // namespace layout
}  // namespace deep_ep::ep16_mte
