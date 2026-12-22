// Copyright (c) 2026, Lu Lu
#pragma once
#include <ubx/kernels/combine_pair8_layout.h>

namespace UbxCombine::Pair8Urma {
constexpr uint32_t kRowBytes = Pair8Layout::maxTile * 2U;
constexpr uint32_t kMaxTokens = deep_ep::kEp16MaxTokens;
constexpr uint32_t kSlots = 8U;
constexpr uint32_t kWaveTokens = Pair8Layout::waveTokens;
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
constexpr uint64_t kRetBankBytes = uint64_t(kMaxTokens) * kRowBytes;
constexpr uint64_t kExpertStageBankBytes = 7ULL * kStageRingRows * kRowBytes;
constexpr uint64_t kDirectOffset = 0ULL;
constexpr uint64_t kRelayOffset = kDirectOffset + 2ULL * kDirectBankBytes;
constexpr uint64_t kStageOffset = kRelayOffset + 2ULL * kRelayBankBytes;
constexpr uint64_t kRetOffset = kStageOffset + 2ULL * kStageBankBytes;
constexpr uint64_t kExpertStageOffset = kRetOffset + 2ULL * kRetBankBytes;
// Fixed hidden-independent offsets so switching H (e.g. H=4096 <-> H=3840) on the same
// ElasticBuffer never overlaps data buffers with epoch/control/scan regions.
constexpr uint64_t kControlOffset = 480ULL << 20U;
constexpr uint64_t kScanDataOffset = 482ULL << 20U;
constexpr uint64_t kScanDataBankBytes = uint64_t(kRanks) * kReducers * kScanMaxPerReducer * sizeof(uint32_t);
constexpr uint64_t kScanCompactOffset = 492ULL << 20U;
constexpr uint64_t kScanCompactBankBytes = uint64_t(kRanks) * kReducers * kScanCompactStride * sizeof(uint32_t);
static_assert(kExpertStageOffset + 2ULL * kExpertStageBankBytes <= kControlOffset);
static_assert(kScanDataOffset + 2ULL * kScanDataBankBytes <= kScanCompactOffset);
static_assert(kScanCompactOffset + 2ULL * kScanCompactBankBytes <= Pair8Layout::dafStageOffset);
constexpr uint64_t kEpochCtrl = 0ULL;
constexpr uint64_t kWaveRelayCtrl = 32768ULL;
constexpr uint64_t kWaveDirectCtrl = 65536ULL;
constexpr uint64_t kWaveStage1Ctrl = 98304ULL;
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
    // Keep the prefetch window independent of the NIC placement.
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
    __aicore__ static constexpr uint64_t DirectOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kDirectOffset + uint64_t(bank) * kDirectBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RelayOff(uint32_t bank, uint32_t t, uint32_t k)
    {
        return kRelayOffset + uint64_t(bank) * kRelayBankBytes + (uint64_t(t) * kSlots + k) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t StageOff(uint32_t bank, uint32_t t)
    {
        return kStageOffset + uint64_t(bank) * kStageBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t RetOff(uint32_t bank, uint32_t t)
    {
        return kRetOffset + uint64_t(bank) * kRetBankBytes + uint64_t(t) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t ExpertStageOff(uint32_t bank, uint32_t senderCore, uint32_t slot)
    {
        return kExpertStageOffset + uint64_t(bank) * kExpertStageBankBytes +
               (uint64_t(senderCore) * kStageRingRows + slot) * kRowBytes;
    }
    __aicore__ static constexpr uint64_t EpochOff(uint32_t c)
    {
        return kControlOffset + kEpochCtrl + uint64_t(c) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        return kControlOffset + kWaveRelayCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveDirectOff(uint32_t b, uint32_t sender, uint32_t w)
    {
        sender &= 7U;
        return kControlOffset + kWaveDirectCtrl + ((uint64_t(b) * kMaxWaves + w) * kRanks + sender) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveStage1Off(uint32_t b, uint32_t w)
    {
        return kControlOffset + kWaveStage1Ctrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialDoneOff(uint32_t b, uint32_t r, uint32_t w)
    {
        return kControlOffset + kPartialDoneCtrl + ((uint64_t(b) * kMaxWaves + w) * kReducers + r) * kLine;
    }
    __aicore__ static constexpr uint64_t PartialWaveReadyOff(uint32_t b, uint32_t w)
    {
        return kControlOffset + kPartialWaveReadyCtrl + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveRelayReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        return kControlOffset + kWaveRelayReadyCtrl + rep * kReplicaStride + (uint64_t(b) * kMaxWaves + w) * kLine;
    }
    __aicore__ static constexpr uint64_t WaveFinalReadyOff(uint32_t b, uint32_t w, uint32_t rep)
    {
        // Adjacent subtotal and DIRECT lines can be sampled in one DMA.
        return kControlOffset + kWaveFinalReadyCtrl + (uint64_t(b) * kReducers + rep) * kReplicaStride +
               (2U * w + 1U) * kLine;
    }
    __aicore__ static constexpr uint64_t ScanMetaOff(uint32_t b, uint32_t r)
    {
        return kControlOffset + kScanMetaCtrl + (uint64_t(b) * kReducers + r) * 64ULL;
    }
    __aicore__ static constexpr uint64_t ScanDataOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanDataOffset + uint64_t(b) * kScanDataBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanMaxPerReducer * sizeof(uint32_t);
    }
    __aicore__ static constexpr uint64_t ScanCompactOff(uint32_t b, uint32_t owner, uint32_t r)
    {
        return kScanCompactOffset + uint64_t(b) * kScanCompactBankBytes +
               (uint64_t(owner) * kReducers + r) * kScanCompactStride * sizeof(uint32_t);
    }
};
}  // namespace UbxCombine::Pair8Urma
