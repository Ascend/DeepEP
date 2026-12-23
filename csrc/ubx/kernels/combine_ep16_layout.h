// Copyright (c) 2026, Lu Lu
#pragma once
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

namespace UbxCombine::Ep16::Layout {
constexpr uint64_t stripeBytes = 96ULL << 20U;
// Subtotal staging follows the wave mailbox control and scan areas.
constexpr uint64_t subtotalStageOffset = deep_ep::kEp16CombineUrmaBytes - (16ULL << 20U);
constexpr uint32_t maxTile = 4096, slots = 8, contexts = 4;
constexpr uint32_t txLanes = 4U;
constexpr uint32_t maxStripedTokens = 8U, waveTokens = 64U;

__aicore__ inline constexpr uint32_t WaveCount(uint32_t tokens)
{
    return (tokens + waveTokens - 1U) / waveTokens;
}

enum class Transport { Raw, Packed, Network };

// The largest valid source determines the schedule on every rank.
// Neither local output capacity nor the number of expert rows selects a wire format.
__aicore__ inline constexpr Transport SelectTransport(uint32_t high, bool packed, bool network)
{
    if (!packed || high <= maxStripedTokens) return Transport::Raw;
    if (network && high > 384U) return Transport::Network;
    return Transport::Packed;
}

struct Schedule {
    uint32_t waves, relays;
    bool prefetch;
};

// Receiver work is split locally only after all ranks agree on a transport.
__aicore__ inline constexpr Schedule MakeSchedule(uint32_t bs, uint32_t peer, uint32_t low, uint32_t high)
{
    const bool prefetch = low != high && high > 256U;
    const bool skew = prefetch && low * 2U <= high;
    uint32_t relays = 16U;
    if (skew) {
        if (peer > bs && peer >= 2U * bs)
            relays = 24U;
        else if (bs > peer && bs >= 2U * peer)
            relays = 8U;
        // Twelve final workers can cache 384 route records. Larger batches
        // keep the even split so retries can reuse those records.
        else if (bs >= 256U && bs <= 12U * 32U && peer >= 256U)
            relays = 20U;
    }
    return {high <= 1U ? 0U : (high + 31U) / 32U, relays, prefetch};
}

constexpr uint32_t blockBytes = 512, markerBytes = 32, tileRows = 128;
constexpr uint32_t mailboxBlocks = maxTile * 2 / blockBytes + 1;
constexpr uint32_t mailboxBytes = mailboxBlocks * blockBytes;
constexpr uint32_t rowsPerStripe = (2 * slots + 1) * deep_ep::kEp16MaxTokens;
static_assert(uint64_t(rowsPerStripe) * mailboxBytes <= stripeBytes);
static_assert(deep_ep::kEpServerDedupControlBytes + 2 * stripeBytes + deep_ep::kEp16MaxPeerBiasBytes <=
              deep_ep::kEp16CombineMemBankBytes);

__aicore__ inline constexpr uint64_t CounterOffset(uint32_t core)
{
    // Persistent MEM bank state belongs only to C0's control prefix.
    return deep_ep::kEp16CombineMemBase + uint64_t(core) * 512U;
}
__aicore__ inline constexpr uint64_t BankOffset(uint32_t bank)
{
    return deep_ep::kEp16CombineMemBase + uint64_t(bank) * deep_ep::kEp16CombineMemBankBytes +
           deep_ep::kEpServerDedupControlBytes;
}

__aicore__ inline constexpr uint32_t Tiles(uint32_t h)
{
    return (h + maxTile - 1) / maxTile;
}
__aicore__ inline constexpr uint32_t TileWidth(uint32_t h)
{
    // One complete 512-byte fragment per 256 FP16/BF16 elements.
    return ((h + Tiles(h) * 256U - 1) / (Tiles(h) * 256U)) * 256U;
}

// GM rows are dense. Split wide rows evenly on a 32-byte DMA boundary.
// Only the register loops round a tile up to a whole vector group.
template <uint32_t Hidden>
struct RowLayout {
    static constexpr uint32_t bytes = 2U * Hidden;
    static constexpr uint32_t tiles = Tiles(Hidden);
    static constexpr uint32_t elements = Hidden / tiles;
    static constexpr uint32_t payload = 2U * elements;
    static constexpr uint32_t width = TileWidth(Hidden);
    static_assert(payload % 32U == 0U && payload * tiles == bytes && width <= maxTile);

    // Each small-batch frame ends in a 32-byte epoch. Split a remaining
    // 512 bytes evenly instead of giving the last worker just 32 bytes.
    static constexpr bool splitLast = payload > 480U && payload % 480U == 32U;
    static constexpr uint32_t full = payload / 480U - uint32_t(splitLast);
    static constexpr uint32_t tail = splitLast ? 256U : payload % 480U;
    static constexpr uint32_t frames = full + (splitLast ? 2U : uint32_t(tail != 0U));
    static_assert(full * 480U + (frames - full) * tail == payload && frames <= 18U);

    static constexpr uint32_t groups = width / 256U;
    static constexpr uint32_t palette = width + 3U * groups * 32U;
    static constexpr uint32_t body = palette + 8U + groups * 4U;
    // URMA uses an ordered notification for the whole write, including a partial block.
    static constexpr uint32_t packedBytes = groups * 384U;
    static constexpr uint32_t minFrames = (body + 503U) / 504U;
    static constexpr uint32_t rawFrames = (payload + 503U) / 504U;
    static_assert(minFrames <= rawFrames && rawFrames <= mailboxBlocks && body <= packedBytes);
};

__aicore__ inline constexpr uint32_t PacketBytes(uint32_t width)
{
    return width * 2 + blockBytes;
}
// A larger tile keeps long sender slices in one pass. Skewed inputs
// continue through the tile loop regardless of the total row count.
__aicore__ inline constexpr uint32_t SendTileRows(uint32_t waves)
{
    return waves > 8U ? 2U * tileRows : tileRows;
}
__aicore__ inline constexpr uint32_t ArenaBytes(uint32_t width, uint32_t waves)
{
    const uint32_t rows = SendTileRows(waves);
    const uint32_t send = txLanes * PacketBytes(width) + rows * 12 + rows / 32 * (waves + 1) * markerBytes;
    const uint32_t recv = (contexts * 4 + 2 * 2 + 2) * width + PacketBytes(width) + contexts * 512 +
                          slots * mailboxBlocks * markerBytes + 256 + mailboxBlocks * markerBytes;
    return send > recv ? send : recv;
}
}  // namespace UbxCombine::Ep16::Layout

namespace UbxCombine::Ep16::Urma {
constexpr uint32_t kRowBytes = Layout::maxTile * 2U;
constexpr uint32_t kMaxTokens = deep_ep::kEp16MaxTokens;
constexpr uint32_t kSlots = 8U;
constexpr uint32_t kWaveTokens = Layout::waveTokens;
constexpr uint32_t kMaxWaveWrites = kWaveTokens * kSlots;
constexpr uint32_t kMaxWaves = (kMaxTokens + kWaveTokens - 1U) / kWaveTokens;
constexpr uint32_t kRanks = 16U;
constexpr uint32_t kCores = 56U;
constexpr uint32_t kReducers = 32U;
constexpr uint32_t kLine = 32U;
constexpr uint32_t kStageRingRows = 2048U;
constexpr uint32_t kMaxMatched = kMaxTokens * kSlots * 2U;
constexpr uint32_t kScanMaxPerReducer = 2048U;
constexpr uint32_t kScanCompactStride = 32U;
constexpr uint32_t kScanChunkRows = 256U;
// Complete URMA arena follows both MEM banks, before the single 4 MiB flag tail.
// Its internal ping-pong banks and control offsets are independent of MEM.
constexpr uint64_t kUrmaBase = deep_ep::kEp16CombineUrmaBase;
// Keep adjacent epochs disjoint even when successive calls change hidden size.
constexpr uint64_t kDirectBankBytes = uint64_t(kMaxTokens) * kSlots * kRowBytes;
constexpr uint64_t kRelayBankBytes = uint64_t(kMaxTokens) * kSlots * kRowBytes;
constexpr uint64_t kStageBankBytes = uint64_t(kMaxTokens) * kRowBytes;
constexpr uint64_t kReturnBankBytes = uint64_t(kMaxTokens) * kRowBytes;
constexpr uint64_t kExpertStageBankBytes = 7ULL * kStageRingRows * kRowBytes;
constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kStageOffset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kReturnOffset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kExpertStageOffset = kReturnOffset + 2ULL * kReturnBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kExpertStageOffset + 2ULL * kExpertStageBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Layout::subtotalStageOffset);
constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kSubtotalReadyCtrl = 98304ULL;
constexpr uint64_t kPartialDoneCtrl = 114688ULL;
constexpr uint64_t kPartialWaveReadyCtrl = 163840ULL;
constexpr uint64_t kWaveRelayReadyCtrl = 196608ULL;
constexpr uint64_t kWaveFinalReadyCtrl = 229376ULL;
constexpr uint64_t kScanMetaCtrl = 327680ULL;
// Keep each replica's two banks and eight waves together. Concurrent
// polls of different replicas then address different 512-byte regions.
constexpr uint64_t kReplicaStride = 2ULL * kMaxWaves * kLine;
static_assert(kWaveRelayReadyCtrl + kReducers * kReplicaStride <= kWaveFinalReadyCtrl);
static_assert(kWaveFinalReadyCtrl + 2ULL * kReducers * kReplicaStride <= kScanMetaCtrl);
constexpr uint32_t kUbBytes = 192U * 1024U;
constexpr uint32_t kFinalBanks = 2U;
static_assert(kWaveTokens == 2U * kReducers && 2U % kFinalBanks == 0U);

// A blocked first NIC wave may yield to the following native prefix.
// Reuse the normal poll on every pass. Never probe two waves in one pass.
struct FinalCursor {
    static constexpr uint32_t first = 3U;
    // Do not let a bypass consume the final wave before the held wave.
    static constexpr uint32_t stop = 6U;
    uint32_t next = first + 1U;
    bool probing = false;
    __aicore__ inline void Miss(uint32_t& w, uint32_t readyEnd)
    {
        if (probing) {
            w = first;
            probing = false;
        } else if (w == first && next < stop && next < readyEnd) {
            w = next;
            probing = true;
        }
    }
    // Resume the held wave and skip any later waves already consumed.
    __aicore__ inline uint32_t Following(uint32_t w) const
    {
        return probing ? first : (w == first ? next : w + 1U);
    }
    // Following() can jump over several completed waves. Both input
    // slots must be live before the pipelined two-token prefetch.
    __aicore__ static constexpr bool FullWave(uint32_t wave, uint32_t tokens)
    {
        return wave < tokens / kWaveTokens;
    }
    __aicore__ inline void Done(uint32_t& w)
    {
        if (probing) {
            ++next;
            w = first;
            probing = false;
        } else {
            w = w == first ? next : w + 1U;
        }
    }
};

__aicore__ inline constexpr uint16_t RouteRows(uint32_t length, uint32_t lane)
{
    return (length + kReducers - 1U - lane) / kReducers;
}

__aicore__ inline constexpr uint32_t WaveRows(uint32_t length, uint32_t wave)
{
    const uint32_t first = wave * kWaveTokens;
    if (length <= first) return 0U;
    return length - first < kWaveTokens ? length - first : kWaveTokens;
}

struct Mailbox {
    __aicore__ static constexpr uint64_t DirectOffset(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kDirectOffset + uint64_t(bank) * kDirectBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RelayOffset(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kRelayOffset + uint64_t(bank) * kRelayBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOffset(uint32_t bank, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t ReturnOffset(uint32_t bank, uint32_t t)
    {
        return kReturnOffset + uint64_t(bank) * kReturnBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t ExpertStageOffset(uint32_t bank, uint32_t senderCore, uint32_t slot)
    {
        return kExpertStageOffset + uint64_t(bank) * kExpertStageBankBytes +
               (uint64_t(senderCore) * kStageRingRows + slot) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t EpochOffset(uint32_t c)
    {
        return kControlOffset + kEpochCtrl + uint64_t(c) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayOffset(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveRelayCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectOffset(uint32_t b, uint32_t sender, uint32_t w)
    {
        sender &= 7U;
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t SubtotalReadyOffset(uint32_t b, uint32_t w)
    {
        return kControlOffset + kSubtotalReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOffset(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOffset(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayReadyOffset(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveRelayReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveFinalReadyOffset(uint32_t b, uint32_t w, uint32_t rep)
    {
        // Adjacent subtotal and DIRECT lines can be sampled in one DMA.
        return kControlOffset + kWaveFinalReadyCtrl + (uint64_t(b) * kReducers + rep) * kReplicaStride +
               (2U * w + 1U) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOffset(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
    }
    __aicore__ static constexpr uint64_t ScanDataOffset(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanDataOffset + uint64_t(b) * kScanDataBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanMaxPerReducer * sizeof(uint32_t);
    }
    __aicore__ static constexpr uint64_t ScanCompactOffset(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanCompactOffset + uint64_t(b) * kScanCompactBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanCompactStride * sizeof(uint32_t);
    }
};
}  // namespace UbxCombine::Ep16::Urma
