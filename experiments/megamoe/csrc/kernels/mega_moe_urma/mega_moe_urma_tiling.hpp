// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>

namespace MegaMoeUrma {
// Fixed descriptor/cache capacity. The active communicator is Config::world.
constexpr uint32_t kWorld = 16;
constexpr uint32_t kMinWorld = 4;
constexpr uint32_t kExperts = 2048;  // capacity only; active E = world * localExperts
constexpr uint32_t kMaxLocalExperts = 128;
constexpr uint32_t kAic = 28;
constexpr uint32_t kMinAic = 16;
constexpr uint32_t kMaxAic = 64;
constexpr uint32_t kLocalWorkers = 2U * kAic;
// EP16 bounds/defaults; active work partitions are derived from Config::world.
constexpr uint32_t kCommunicationWorkers = kWorld - 1U;
constexpr uint32_t kActivationWorkers = kAic - kCommunicationWorkers;
// Host planner limit and per-peer Combine scan metadata capacity.
constexpr uint32_t kMaxTokensPerRank = 16384U;
constexpr uint32_t kMaxPeerChunks = kMaxTokensPerRank * 8U / 128U;
// One source contributes at most BS16384 * TopK8 rows; every reorder span
// contains at least one row. Each peer therefore needs at most 16KiB of bits.
constexpr uint32_t kMaxPeerReorderSpans = kMaxTokensPerRank * 8U;
constexpr uint64_t kFlagBytes = 128;
// Per-invocation counters in localFlags, cleared before the start handshake.
constexpr uint32_t kLocalFlagDispatchDone = 0U;
constexpr uint32_t kLocalFlagAicDone = 1U;
constexpr uint32_t kLocalFlagIncomingDone = 2U;
constexpr uint32_t kLocalFlagPackDone = 3U;
constexpr uint32_t kLocalFlagReorderDone = 4U;
constexpr uint32_t kLocalFlagSharedGmm1Done = 5U;
constexpr uint32_t kLocalFlagRouteSummaryDone = 6U;
constexpr uint32_t kLocalFlagRouteSourcesDone = 7U;  // committed AIV0 source snapshots
#if defined(__NPU_DEVICE__)
#define MEGAMOE_URMA_TILING_INLINE __aicore__ inline
#else
#define MEGAMOE_URMA_TILING_INLINE inline
#endif

// Separate cache lines: per-core L1 ownership handoff shared W8 -> routed W4 -> shared W8.
// Slots 16..31 are reserved for per-peer multi-QP Combine secondary completion counters.
constexpr uint32_t kLocalFlagCombineSecondaryDone = 16U;  // slots 16..31 (up to kWorld peers)
constexpr uint32_t kLocalFlagSharedL1Released = 32U;
MEGAMOE_URMA_TILING_INLINE constexpr uint32_t LocalFlagRoutedPrologueReleased(uint32_t cubeCores)
{
    return kLocalFlagSharedL1Released + cubeCores;
}
MEGAMOE_URMA_TILING_INLINE constexpr uint32_t SharedLocalFlagCount(uint32_t cubeCores)
{
    return kLocalFlagSharedL1Released + 2U * cubeCores;
}
constexpr uint32_t kLocalFlagRoutedPrologueReleased = LocalFlagRoutedPrologueReleased(kAic);
constexpr uint32_t kSharedLocalFlagCount = SharedLocalFlagCount(kAic);
constexpr uint32_t kLocalFlagRouteExpertsDone = 8U;  // committed AIV0 expert shards
constexpr uint32_t kLocalFlagAivRouteSync1 = 9U;     // AIV-only barrier after Reset/Quant/RouteOwnedExperts
constexpr uint32_t kLocalFlagAivRouteSync2 = 10U;    // AIV-only barrier after RouteExpertPrefix
// Reduce dependency values are uint64 bit patterns stored in an int64 tensor.
// Low values address a producer/CV completion flag; tagged values address a
// local GMM2 group that writes its self return rows directly.
constexpr uint64_t kReduceSelfDependency = uint64_t{1} << 63U;
constexpr uint32_t kProtocol = 1;
constexpr uint32_t kDeviceRoutingProtocol = 8;
#define MEGAMOE_URMA_ROUTE_REORDER 1
MEGAMOE_URMA_TILING_INLINE constexpr uint32_t TimerCores(uint32_t cubeCores)
{
    return cubeCores * 3U;
}
constexpr uint32_t kTimerCores = TimerCores(kAic);
constexpr uint32_t kTimerPhases = 8U;
constexpr uint32_t kTimerRecordElements = 16U;
MEGAMOE_URMA_TILING_INLINE constexpr uint64_t TimerElements(uint32_t cubeCores)
{
    return static_cast<uint64_t>(TimerCores(cubeCores)) * kTimerPhases * kTimerRecordElements;
}
constexpr uint64_t kTimerElements = TimerElements(kAic);
#undef MEGAMOE_URMA_TILING_INLINE

// Detailed traces have independent, bounded single-writer slices per engine.
// A slice contains a 128B header followed by capacity 128B event records.
constexpr uint32_t kTraceSchema = 1U;
constexpr uint32_t kTraceRecordElements = 16U;
constexpr uint32_t kTraceHeaderElements = 16U;
constexpr uint32_t kTraceMaxCapacity = 65536U;
constexpr uint64_t kTraceUnknown = UINT64_MAX;

enum class TraceEvent : uint32_t {
    Pack = 0,
    DispatchPutX,
    DispatchPutScale,
    DispatchQuiet,
    DispatchPublish,
    SelfDispatch,  // Reserved: Pack now writes self input directly.
    WaitStartPeer,
    PublishStart,
    WaitLocalDispatch,
    WaitCombineReady,
    CombinePut,
    CombineQuiet,
    SelfCombine,  // Reserved: GMM2 now writes self return rows directly.
    FinalPeerHandshake,
    WaitDispatch,
    Gmm1Tile,
    Gmm1TileDrain,
    Gmm1Dequant,
    WaitActivation,
    Gmm2Tile,
    Gmm2Dequant,
    Gmm2Drain,
    WaitGmm1,
    ActivationSlice,
    RankBarrier,
    Reduce,
    LocalSync,
    Gmm1Drain,
    InputScaleGather,
    WaitInputScale,
    CombinePublish,
    WaitReduceReady,  // Reserved for historical per-token Reduce traces.
    ReduceDrain,      // Reserved: the Reduce envelope now includes its drain.
    // IDs 33..39 are reserved for historical JSON-only GMM envelopes.
    Gmm2Reorder = 40U,
    WaitGmm2Reorder,
    CombineSendComplete,
    DispatchSendComplete,  // Reserved here, shared coarse event IDs start at 44.
    CoarsePack,
    CoarseLocalSyncStart,
    CoarseGMM,
    CoarseDequant,
    CoarseDispatch,
    CoarseCombine,
    CoarseActivation,
    CoarseReduce,
    CoarseLocalSyncEnd,
    CoarseDispatchSubmit,
    PackRetire,
    SharedGmm1Tile,
    SharedGmm1Drain,
    SharedActivation,
    SharedGmm2Tile,
    SharedGmm2Drain,
    SharedAdd,
    CoarseSharedCombineSubmit,
    RoutePrepare,
    RouteSummary,
    WaitRouteSummary,
    DispatchReceiveComplete
};

struct TraceMeta {
    uint64_t peer = kTraceUnknown;
    uint64_t cv = kTraceUnknown;
    uint64_t fragment = kTraceUnknown;
    uint64_t expert = kTraceUnknown;
    uint64_t row = kTraceUnknown;
    uint64_t rows = kTraceUnknown;
    uint64_t tileM = kTraceUnknown;
    uint64_t tileN = kTraceUnknown;
    uint64_t columns = kTraceUnknown;
    uint64_t bytes = 0U;
};

// One expert-major M<=256 group, gathering rows across source/CV boundaries.
struct Fragment {
    uint32_t expert;
    uint32_t segmentBegin;
    uint64_t rowBegin;
    uint32_t rows;
    uint32_t segmentCount;
    uint64_t gmm1TileBegin;
    uint64_t gmm2TileBegin;
};

// One contiguous input/output run inside a compute group and a transport CV.
// receiveRow addresses source-major input/GMM2 output. returnRow is the source's
// expanded-row offset, including direct self output in the local return window.
struct RowSegment {
    uint32_t sourceRank;
    uint32_t cv;
    uint64_t receiveRow;
    uint64_t returnRow;
    uint32_t tileRow;
    uint32_t rows;
    uint32_t inputReadyIndex;
    uint32_t reserved;
};

// Full-width row copies owned by the communication core for this peer/CV.
struct PeerReorderSpan {
    uint64_t sourceRow;
    uint64_t destinationRow;
    uint32_t fragmentIndex;
    uint32_t rows;
};
struct PeerReorderRange {
    uint32_t spanBegin;
    uint32_t spanCount;
};

// One batch per local expert, including an empty range for an empty expert.
struct ComputeBatch {
    uint32_t fragmentBegin;
    uint32_t fragmentCount;
};

enum class ComputeBatchStage : uint32_t { None = 0U, Gmm1 = 1U, Gmm2 = 2U };

// Host-planned order shared by each AIC and its paired AIV0. Whole expert
// batches retain their existing context and global tile ownership boundaries.
struct ComputeBatchTask {
    ComputeBatchStage stage;
    uint32_t batchIndex;
};

// Send chunks use local expanded-row offsets. Receive chunks describe the
// corresponding source-major input and full-width GMM2 output interval.
// A receive chunk's fragmentBegin/Count index chunkGroupIndices, not fragments:
// all referenced compute groups must finish before the contiguous return PUT.
struct Chunk {
    uint32_t peer;
    uint32_t cv;
    uint64_t localRow;
    uint64_t remoteRow;
    uint32_t rows;
    uint32_t fragmentBegin;
    uint32_t fragmentCount;
    uint32_t reserved;
};

// A fixed Pack round contains CV r for every destination, including self.
// Empty peer streams retain their fixed peer slot with rows=0. The device
// divides the concatenated virtual row interval equally among Pack workers.
struct PackRound {
    Chunk chunks[kWorld];
    uint64_t rows;
};

struct Config {
    uint32_t topkWeightsType, dispatchScaleStride;
    uint32_t bs;
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t topk;
    uint32_t localExperts;
    uint32_t cvRows;
    uint32_t rank;
    uint32_t world = kWorld;
    uint32_t maxPeerChunks;
    uint32_t fragmentCount;
    uint32_t sendChunkCount;
    uint32_t recvChunkCount;
    uint32_t gmm1AheadMGroups = 12U;
    uint32_t computeTaskCount;
    uint32_t packRoundCount;
    uint64_t receiveRows;
    uint64_t gmm1Tiles;
    uint64_t gmm2Tiles;
    uint64_t epoch;
    uint64_t receiveXOffset;
    uint64_t receiveScaleOffset;
    uint64_t returnYOffset;
    uint64_t dispatchReadyOffset;
    uint64_t combineReadyOffset;
    uint64_t barrierOffset;
    uint64_t symmetricBytes;
    // One rank's self routes form a contiguous interval in each row layout.
    // They need no intermediate expanded/GMM2-output copy.
    uint64_t selfSendRow;
    uint64_t selfRecvRow;
    uint64_t selfRows;
    uint64_t sourceRowCapacity;  // fixed pitch; no receiver offset reply
    uint64_t routeInboxOffset, routeEntryOffset, routeReadyOffset, epochOffset;
    uint32_t routeSegmentCount, routeLinkCount;
    uint32_t cubeCores = kAic;
    uint32_t vectorCores = 2U * kAic;
    uint32_t inputIsBf16 = 0U;
    uint32_t sharedMode = 0U;  // 0: FP8 ND, 1: BF16 ND, 2: FP8 NZ
    uint32_t isPerExpertWeightTensor = 0U;
    uint32_t sharedWeightList = 0U;
    uint64_t receiveXPeerRows = 0U;  // padded per-peer row stride for receiveX (HBM/L2 bank skew)
};

// This POD is copied as kernel launch arguments; every address is device GM.
struct Arguments {
    Config config;
    uint64_t symmetric;
    uint64_t x;
    uint64_t xScale;
    uint64_t order;
    uint64_t reduceIndex;
    uint64_t reduceDependencies;  // Cached token-major [BS,K] ready descriptors.
    uint64_t weights;
    uint64_t weight1;
    uint64_t weight2;
    uint64_t weightScale1;
    uint64_t weightScale2;
    uint64_t output;
    uint64_t expandedX;
    uint64_t expandedScale;
    uint64_t gatheredInputScale;
    uint64_t gatheredRouteWeights;
    uint64_t gmm1Output;
    uint64_t activation;
    uint64_t activationScale;
    uint64_t gmm2Output;
    uint64_t gmm2Contiguous;  // Expert-major BF16 scratch; not visible to Combine.
    uint64_t fragments;
    uint64_t segments;
    uint64_t computeBatches;
    uint64_t computeTasks;
    uint64_t chunkGroupIndices;
    uint64_t peerReorderRanges;
    uint64_t peerReorderSpans;
    uint64_t sendChunks;
    uint64_t recvChunks;
    uint64_t packRounds;
    uint64_t packReady;  // Local int32 completed rows per peer/CV, 128B slots.
    uint64_t gmm1Done;
    uint64_t inputScaleDone;
    uint64_t activationDone;
    uint64_t gmm2Done;        // Completed N tiles per M-group, BEFORE peer row reorder.
    uint64_t gmm2MatmulDone;  // Reserved, zero: paired direct Reorder needs no intermediate GM flag.
    uint64_t localFlags;
    uint64_t timer;
    uint64_t trace;
    uint64_t traceCapacity;
    uint64_t coarseTrace;
    uint64_t systemWorkspace;
    uint64_t ffts;
    uint32_t sharedExperts, sharedIntermediate;
    float activationClamp;
    uint64_t sharedWeight1, sharedWeight2, sharedScale1, sharedScale2;
    uint64_t sharedGmm1, sharedActivation, sharedActivationScale, sharedOutput;
    uint64_t sharedGmm1Done, sharedActivationDone;
    uint64_t topkIds, routeHistogram, routeInfo, routeConfig, routeCounts, routeOffsets;
    uint64_t expertCountsOutput;
    uint32_t topkIdBytes;
    uint64_t sharedRoutedOutput;    // S1 FP32 routed sum; round only after adding shared result.
    uint64_t gmmIssued;             // per-AIC monotonic routed output submission count
    uint64_t expertRoutes;          // int32 [384, sourceRowCapacity], one owner per expert
    uint64_t rawBf16X;              // BF16 [BS, H] input (original x when inputIsBf16, or dequantized for BF16 shared)
    uint64_t quantX;                // workspace FP8 E4M3 [maxTokens, H] for on-the-fly quantization
    uint64_t quantXScale;           // workspace E8M0 [maxTokens, H/32] for on-the-fly quantization
    uint64_t directUrmaChannels;    // device ChannelHandle table[world] for widest UBC_CTP plane
    uint64_t directUrmaEpoch;       // Per-worker source for ready notifications, one epoch per QP.
    uint64_t gmm2SlotFree;          // per-(remotePeer, ringSlot) CQE-retired CV counter (128B slots)
    uint32_t activationRingGroups;  // 0=linear, 64=M-group ring window for activation & gathered scales
    uint32_t gmm2RingCvs;           // 0=linear, 16=per-peer CQE-recycled CV ring for gmm2Output
    uint32_t scaleMultiSge;         // Send scales via multi-SGE when no routing weights need packing.
    uint32_t zeroReorderMode;       // 0=mainline Reorder, 1=Zero-Reorder when receiveRows <= gmm2CapacityRows
    uint32_t gmm2CapacityRows;      // Linear row capacity of gmm2Output for runtime Zero-Reorder guard
    uint32_t zeroPackFlags;   // bit0=relaxHead,1=dualQP,2=wave12,3=asymForce128,4=contigWave,5..7=wMode,8..10=asymMode
    uint32_t asymSchedFlags;  // Periodic AIV1 dequant/comm duty-cycle + early startup control flags
};
#if defined(__NPU_DEVICE__)
#define MEGAMOE_URMA_MODE_INLINE __aicore__ inline
#else
#define MEGAMOE_URMA_MODE_INLINE inline
#endif
constexpr uint32_t kZeroPackFlagRelaxSharedHead = 1U << 0;
constexpr uint32_t kZeroPackFlagSmallBsDualQp = 1U << 1;
constexpr uint32_t kZeroPackFlagWave12 = 1U << 2;
constexpr uint32_t kZeroPackFlagAsymForce128 = 1U << 3;
constexpr uint32_t kZeroPackFlagContiguousWave = 1U << 4;
constexpr uint32_t kZeroPackCommWeightShift = 5U;
constexpr uint32_t kZeroPackCommWeightMask = 0x7U;
constexpr uint32_t kZeroPackAsymShift = 8U;
constexpr uint32_t kZeroPackAsymMask = 0x7U;
constexpr uint32_t kZeroPackAsymAuto = 7U;
constexpr uint32_t kZeroPackFlagMultiSgeToken = 1U << 11;
constexpr uint32_t kZeroPackFlagMteScale = 1U << 12;
constexpr uint32_t kZeroPackFlagMteMeshQp = 1U << 13;
constexpr uint32_t kZeroPackFlagWideGmm2 = 1U << 14;
constexpr uint32_t kZeroPackFlagNoLatePreReduce = 1U << 15;
constexpr uint32_t kZeroPackMteMaxShift = 16U;
constexpr uint32_t kZeroPackMteMaxMask = 0xFFU;
constexpr uint32_t kZeroPackWaveShift = 24U;
constexpr uint32_t kZeroPackWaveMask = 0x1FU;
constexpr uint32_t kZeroPackWaveFat4 = 30U;  // Fat-Middle 4-wave [W0, mid, W_tail1, W_tail2]
constexpr uint32_t kZeroPackWaveFat3 = 31U;  // Fat-Middle 3-wave [W0, mid, W_tail]
constexpr uint32_t kZeroPackFlagDeferSharedFix = 1U << 29;
constexpr uint32_t kZeroPackFlagDispatch2CvDb = 1U << 30;
constexpr uint32_t kZeroPackFlagCombine128 = 1U << 31;

// The host encodes the schedule once per plan. The shift/mask pairs below are
// shared with the device. Zero disables optional work on the single-AIV path.
// Comm and helper startup values 0..6 count tiles, while 7 selects automatic scheduling.
// Combine periods 5, 6 and 7 select the special policies in IsGmm2DetourTile.
constexpr uint32_t kAsymSchedTailSkipShift = 0U;
constexpr uint32_t kAsymSchedTailSkipMask = 0x3U;
constexpr uint32_t kAsymSchedInitCommShift = 2U;
constexpr uint32_t kAsymSchedInitCommMask = 0x7U;
constexpr uint32_t kAsymSchedInitHelperShift = 5U;
constexpr uint32_t kAsymSchedInitHelperMask = 0x7U;
constexpr uint32_t kAsymSchedCombPeriodShift = 8U;
constexpr uint32_t kAsymSchedCombPeriodMask = 0x7U;
constexpr uint32_t kAsymSchedFlagNoStep0PreGather = 1U << 11;
constexpr uint32_t kAsymSchedFlagEarlyStartup = 1U << 12;
constexpr uint32_t kAsymSchedFlagEarlyCv0 = 1U << 13;
constexpr uint32_t kAsymSchedFlagHelperGmm2Gather = 1U << 14;
constexpr uint32_t kAsymSchedDispPeriodShift = 15U;
constexpr uint32_t kAsymSchedDispPeriodMask = 0x3U;
constexpr uint32_t kAsymSchedGmm2StyleShift = 17U;
constexpr uint32_t kAsymSchedGmm2StyleMask = 0x3U;
constexpr uint32_t kAsymSchedGmm1BoostShift = 19U;
constexpr uint32_t kAsymSchedGmm1BoostMask = 0x3U;
constexpr uint32_t kAsymSchedFlagFastCommCombine = 1U << 21;
constexpr uint32_t kAsymSchedFlagEarlySharedAct = 1U << 22;
constexpr uint32_t kAsymSchedHeadShared2Shift = 23U;
constexpr uint32_t kAsymSchedHeadShared2Mask = 0x3U;
constexpr uint32_t kAsymSchedFlagRowAdaptHead = 1U << 25;
constexpr uint32_t kAsymSchedFlagCostSliceWave = 1U << 26;
constexpr uint32_t kAsymSchedFlagGmm2FullUb = 1U << 27;
constexpr uint32_t kAsymSchedFlagCoalesceDispCv = 1U << 28;
constexpr uint32_t kAsymSchedFlagDeferSharedAct = 1U << 29;
constexpr uint32_t kAsymSchedFlagSkipCommShared2 = 1U << 30;
constexpr uint32_t kAsymSchedFlagUbXScaleDisp = 1U << 31;

MEGAMOE_URMA_MODE_INLINE constexpr uint64_t ReceiveXPeerRows(const Config& c)
{
    return c.receiveXPeerRows != 0U ? c.receiveXPeerRows : c.sourceRowCapacity;
}

MEGAMOE_URMA_MODE_INLINE constexpr uint64_t ReceiveXRow(const Config& c, uint32_t peer, uint64_t peerLocalRow)
{
    return static_cast<uint64_t>(peer) * ReceiveXPeerRows(c) + peerLocalRow;
}

MEGAMOE_URMA_MODE_INLINE bool ZeroPackActive(const Arguments& a)
{
    return a.directUrmaChannels != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool MultiSgeTokenActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagMultiSgeToken) != 0U && a.directUrmaChannels != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool MteScaleActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagMteScale) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool MteMeshQpActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagMteMeshQp) != 0U;
}

MEGAMOE_URMA_MODE_INLINE uint64_t MteSmallPayloadMaxBytes(const Arguments& a)
{
    const uint32_t units64k = (a.zeroPackFlags >> kZeroPackMteMaxShift) & kZeroPackMteMaxMask;
    return static_cast<uint64_t>(units64k) * 65536ULL;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool ZeroPackUseMultiSge(const Arguments& a)
{
    return ZeroPackActive(a) && a.scaleMultiSge != 0U && S::kWeightsType == 0U;
}

MEGAMOE_URMA_MODE_INLINE bool ZeroReorderActive(const Arguments& a)
{
    return a.zeroReorderMode != 0U && a.directUrmaChannels != 0U && a.config.receiveRows <= a.gmm2CapacityRows;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t AvgRowsPerLocalExpert(const Arguments& a)
{
    return (a.config.bs * S::kTopK + S::kLocalExperts - 1U) / S::kLocalExperts;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool WaveScheduleActive(const Arguments& a)
{
    // Wave batching activates when each local expert has at most half a compute M256 tile
    // (M_e <= kComputeTileM/2 = 128), so single-group experts benefit from cross-expert waves
    // across all EP sizes (including EP4 BS=2048 where M_e=128).
    return ((a.zeroPackFlags & kZeroPackFlagWave12) != 0U && AvgRowsPerLocalExpert<S>(a) <= 128U);
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t ResolveAsymDequantMode(const Arguments& a, uint32_t activeComm)
{
    if (!ZeroPackActive(a) || !ZeroReorderActive(a)) return 0U;
    if constexpr (S::kWeightsType != 0U) return 0U;
    if (activeComm == 0U || activeComm >= S::kCubeCores) return 0U;
    const uint32_t helpers = S::kCubeCores - activeComm;
    // Require at least half of CubeCores as helpers so FullMesh small-BS runs stay balanced
    // and high-comm CLOS=1 runs (e.g. 28 comm / 4 helpers) remain on uniform Single-AIV0.
    if (helpers * 2U < S::kCubeCores) return 0U;
    const uint32_t rawMode = (a.zeroPackFlags >> kZeroPackAsymShift) & kZeroPackAsymMask;
    if (rawMode == 0U) return 0U;
    const uint32_t avgRows = AvgRowsPerLocalExpert<S>(a);
    const uint32_t alignedAvgM = ((avgRows + 15U) / 16U) * 16U;
    // Closed-form L1A-resident roofline gate: asymmetric AIV0:AIV1 dequantization only has HBM
    // headroom when activation A stays L1-resident across N-tiles (alignedM * H <= 160 KiB,
    // matching ComputeFastSmallM's small-M resident cap). Above that threshold Single-AIV0 already
    // saturates HBM/L2 (~4000 GB/s) and extra AIV1 readers thrash L2.
    const bool force128 = (a.zeroPackFlags & kZeroPackFlagAsymForce128) != 0U;
    const bool withinRoofline = force128 ? (avgRows <= 128U) : (alignedAvgM * S::kHidden <= 160U * 1024U);
    if (!withinRoofline || a.config.bs * S::kTopK > 6144U) return 0U;
    if (rawMode == kZeroPackAsymAuto) {
        // Closed-form default on 950DT: mode 3 (GMM1 head=6 13:7 alternating, intermediate GMM2
        // mode 5 6:3 via ResolveTileAsymMode, with final-wave AIV1 detach for Reduce/Combine overlap).
        return 3U;
    }
    return rawMode <= 5U ? rawMode : 0U;
}

// Comm cores join Asymmetric AIV0:AIV1 at step 0 immediately after Dispatch completes,
// eliminating Wave-0 Single-AIV0 HBM starvation and Wave-0->1 transition stalls.
template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t CommAsymJoinStep(const Arguments& a, uint32_t activeComm)
{
    (void)a;
    (void)activeComm;
    return 0U;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool StreamingDualAivActive(const Arguments& a, uint32_t activeComm = S::kEp - 1U)
{
    return ResolveAsymDequantMode<S>(a, activeComm) != 0U;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE bool ContiguousWaveActive(const Arguments& a)
{
    return (a.zeroPackFlags & kZeroPackFlagContiguousWave) != 0U && ZeroReorderActive(a) &&
           AvgRowsPerLocalExpert<S>(a) <= 128U;
}

MEGAMOE_URMA_MODE_INLINE uint32_t ResolveFatWaveMode(const Arguments& a)
{
    const uint32_t raw = (a.zeroPackFlags >> kZeroPackWaveShift) & kZeroPackWaveMask;
    if (raw == kZeroPackWaveFat4) return 1U;
    if (raw == kZeroPackWaveFat3) return 2U;
    return 0U;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t ResolveWaveGroups(const Arguments& a)
{
    const uint32_t explicitWg = (a.zeroPackFlags >> kZeroPackWaveShift) & kZeroPackWaveMask;
    if (explicitWg != 0U && explicitWg < kZeroPackWaveFat4) return explicitWg;
    // Closed-form wave sizing: partition local experts into ~6 balanced waves,
    // aligned to a multiple of 4 in [4, 16] (e.g. L_e=48 -> 8, L_e=96 -> 16, L_e=64 -> 12).
    constexpr uint32_t kTargetWaves = 6U;
    constexpr uint32_t raw = (S::kLocalExperts + kTargetWaves - 1U) / kTargetWaves;
    constexpr uint32_t aligned = ((raw + 3U) / 4U) * 4U;
    return aligned < 4U ? 4U : (aligned > 16U ? 16U : aligned);
}

MEGAMOE_URMA_MODE_INLINE uint32_t AsymTailSkipMode(const Arguments& a)
{
    return (a.asymSchedFlags >> kAsymSchedTailSkipShift) & kAsymSchedTailSkipMask;
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t AsymInitCommDetour(const Arguments& a)
{
    const uint32_t raw = (a.asymSchedFlags >> kAsymSchedInitCommShift) & kAsymSchedInitCommMask;
    if (raw != 7U) return raw;
    const uint32_t avgRows = AvgRowsPerLocalExpert<S>(a);
    return (avgRows <= 16U) ? 1U : ((avgRows <= 32U) ? 2U : 3U);
}

template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t AsymInitHelperDetour(const Arguments& a)
{
    const uint32_t raw = (a.asymSchedFlags >> kAsymSchedInitHelperShift) & kAsymSchedInitHelperMask;
    if (raw != 7U) return raw;
    // Closed-form auto Clean Late-Join for Helpers: skip Wave-0 Tile #0 ONLY when SharedGmm1 spans
    // multiple waves (> kCubeCores tiles), hiding Pack/Gather behind AIV0's Tile #0 while keeping
    // single-wave SharedGmm1 (e.g. BS=128) on full Dual-AIV from Tile #0.
    if (a.sharedExperts == 0U || a.sharedIntermediate < 256U) return 0U;
    const uint32_t stm = (a.config.bs <= 256U) ? 128U : 256U;
    const uint32_t groups = (a.config.bs + stm - 1U) / stm;
    const uint32_t shG1Tiles = groups * 2U * (a.sharedIntermediate / 256U);
    return (shG1Tiles > S::kCubeCores) ? 1U : 0U;
}

MEGAMOE_URMA_MODE_INLINE uint32_t AsymCombDetourPeriod(const Arguments& a)
{
    return (a.asymSchedFlags >> kAsymSchedCombPeriodShift) & kAsymSchedCombPeriodMask;
}

MEGAMOE_URMA_MODE_INLINE uint32_t AsymDispDetourPeriod(const Arguments& a)
{
    return (a.asymSchedFlags >> kAsymSchedDispPeriodShift) & kAsymSchedDispPeriodMask;
}

MEGAMOE_URMA_MODE_INLINE uint32_t AsymGmm2Style(const Arguments& a)
{
    return (a.asymSchedFlags >> kAsymSchedGmm2StyleShift) & kAsymSchedGmm2StyleMask;
}

MEGAMOE_URMA_MODE_INLINE uint32_t AsymGmm1Boost(const Arguments& a)
{
    return (a.asymSchedFlags >> kAsymSchedGmm1BoostShift) & kAsymSchedGmm1BoostMask;
}

MEGAMOE_URMA_MODE_INLINE bool AsymNoStep0PreGather(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagNoStep0PreGather) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymEarlyStartup(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagEarlyStartup) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymEarlyCv0(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagEarlyCv0) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymHelperGmm2Gather(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagHelperGmm2Gather) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymFastCommCombine(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagFastCommCombine) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymEarlySharedAct(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagEarlySharedAct) != 0U;
}

MEGAMOE_URMA_MODE_INLINE uint32_t AsymHeadShared2Mode(const Arguments& a)
{
    return (a.asymSchedFlags >> kAsymSchedHeadShared2Shift) & kAsymSchedHeadShared2Mask;
}

MEGAMOE_URMA_MODE_INLINE bool AsymRowAdaptHead(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagRowAdaptHead) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymCostSliceWave(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagCostSliceWave) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymGmm2FullUb(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagGmm2FullUb) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymCoalesceDispCv(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagCoalesceDispCv) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymDeferSharedAct(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagDeferSharedAct) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymSkipCommShared2(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagSkipCommShared2) != 0U;
}

MEGAMOE_URMA_MODE_INLINE bool AsymUbXScaleDisp(const Arguments& a)
{
    return (a.asymSchedFlags & kAsymSchedFlagUbXScaleDisp) != 0U;
}

// Compute the first step where AIV1 permanently detaches from hard-synced dequantization
// (Helper enters Reduce early; Comm finishes trailing Combine). Identical across AIC/AIV0/AIV1.
MEGAMOE_URMA_MODE_INLINE uint32_t ResolveAsymDetachStep(const Arguments& a, uint32_t fullAsymMode,
                                                        uint32_t computeTaskCount, uint32_t lastGmm1Step)
{
    const uint32_t tailMode = AsymTailSkipMode(a);
    if (tailMode == 1U) {
        return (computeTaskCount > 1U && computeTaskCount - 1U > lastGmm1Step) ? (computeTaskCount - 1U)
                                                                               : (lastGmm1Step + 1U);
    }
    if (tailMode == 2U) {
        return lastGmm1Step + 1U;
    }
    if (tailMode == 3U) {
        return computeTaskCount;
    }
    // tailMode == 0 (legacy): GMM1-only modes 1..4 detach after lastGmm1Step; mode 5 stays for all steps.
    return (fullAsymMode >= 1U && fullAsymMode <= 4U) ? (lastGmm1Step + 1U) : computeTaskCount;
}

MEGAMOE_URMA_MODE_INLINE bool IsGmm2DetourTile(const Arguments& a, bool isComm, uint32_t step, uint32_t idx,
                                               uint32_t coreTilesInStep)
{
    if (isComm) {
        const uint32_t cp = AsymCombDetourPeriod(a);
        if (cp == 6U) {
            // Post-detach-only Combine: zero mid-kernel Comm stalls during GMM1/GMM2;
            // all Combine CVs drain overlapped with the final GMM2 wave after detachStep.
            return false;
        }
        if (cp == 5U) {
            // Early-tile Combine detour: send the previous wave's already-ready Combine CV
            // on Tile #0 of each GMM2 wave (step >= 4), completely ahead of the next GMM1 wave.
            return (idx == 0U && step >= 4U);
        }
        if (cp == 7U) {
            // A short schedule (at most three GMM1/GMM2 pairs) leaves Combine
            // to the final GMM2 wave. For longer schedules, poll on the last
            // tile of each intermediate GMM2 wave to cover skewed traffic.
            if (a.config.computeTaskCount <= 6U) return false;
            return (idx + 1U == coreTilesInStep);
        }
        if (cp != 0U) return (((idx + 1U) % (cp + 1U)) == 0U);
    } else if (AsymHelperGmm2Gather(a)) {
        return (idx + 1U == coreTilesInStep);
    }
    return false;
}

// Pure deterministic per-tile AIV0:AIV1 synchronization policy shared identically by AIC, AIV0, and AIV1.
// Because IsAiv1TileSlot guarantees kIdx < 4 ALWAYS belongs to AIV0 on anchor tiles (and mode 13/15 uses
// explicit nextAsymMode routing within a GMM2 wave), switching between 0 (AIV1 detour) and >0 requires zero drain.
template <class S>
MEGAMOE_URMA_MODE_INLINE uint32_t ResolveTileAsymMode(const Arguments& a, uint32_t core, uint32_t activeComm,
                                                      uint32_t fullAsymMode, uint32_t step, uint32_t detachStep,
                                                      uint32_t localTileIdx, uint32_t coreTilesInStep, bool isGmm1,
                                                      bool allowFullAltGmm2 = false, uint32_t fragmentRows = 0U)
{
    if (fullAsymMode == 0U || step >= detachStep) return 0U;
    const bool isComm = (core < activeComm);
    const uint32_t tailMode = AsymTailSkipMode(a);
    if (step == 0U && isGmm1) {
        const uint32_t dInit = isComm ? AsymInitCommDetour<S>(a) : AsymInitHelperDetour<S>(a);
        if (localTileIdx < dInit) return 0U;
    }
    if (isGmm1) {
        if (isComm && step <= 1U) {
            const uint32_t dp = AsymDispDetourPeriod(a);
            if (dp != 0U) {
                const uint32_t dInit = (step == 0U) ? AsymInitCommDetour<S>(a) : 0U;
                const uint32_t p = (dp == 1U) ? 3U : ((dp == 2U) ? 2U : 4U);
                if (localTileIdx >= dInit && (((localTileIdx - dInit) % (p + 1U)) == p)) return 0U;
            }
        }
        const uint32_t g1Boost = AsymGmm1Boost(a);
        uint32_t m = fullAsymMode;
        if (g1Boost == 1U)
            m = 11U;
        else if (g1Boost == 2U)
            m = 12U;
        else if (g1Boost == 3U)
            m = 4U;
        // Heavy hot-expert fragments (rows > 48) have heavier UbRoutedActivation: widen AIV1's
        // activation window from head<8 to head=8 (mode 2) so AIC never stalls at k=6 under skew.
        if (AsymRowAdaptHead(a) && fragmentRows > 48U && (m == 3U || m == 4U || m == 11U || m == 12U)) {
            return 2U;
        }
        return m;
    }
    // Intermediate GMM2 wave (step < detachStep):
    if (tailMode == 0U && fullAsymMode >= 1U && fullAsymMode <= 4U) {
        // Legacy GMM1-only behavior (IsAiv1TileSlot returns false on short-K GMM2).
        return fullAsymMode;
    }
    if (IsGmm2DetourTile(a, isComm, step, localTileIdx, coreTilesInStep)) return 0U;
    // Full-alternating 50/50 GMM2 (Pure-GMM effSched=95 parity lock, zero L1 half-bank conflict):
    // tile 0 (or any tile immediately after a detour) uses mode 5 (k<4 AIV0, ends on 8:AIV1);
    // subsequent contiguous tiles lock exact even/odd parity across tile boundaries (mode 13/15).
    if (AsymGmm2Style(a) == 1U && allowFullAltGmm2 && localTileIdx > 0U &&
        !IsGmm2DetourTile(a, isComm, step, localTileIdx - 1U, coreTilesInStep) && S::kIntermediate >= 1024U &&
        coreTilesInStep > 1U) {
        if constexpr (((S::kIntermediate / 256U) & 1U) != 0U) {
            // Track contiguous run length since last mode-5 anchor (odd run -> 13 [1,3,5,7], even -> 15 [0,2,4,6,8]).
            uint32_t run = 0U;
            for (uint32_t j = localTileIdx; j > 0U && !IsGmm2DetourTile(a, isComm, step, j - 1U, coreTilesInStep);
                 --j) {
                ++run;
            }
            return (run & 1U) ? 13U : 15U;
        } else {
            return 15U;
        }
    }
    // Default hard-synced GMM2 cooperation (mode 5: k=4,6,8 -> 33% AIV1, k<4 always AIV0).
    return 5U;
}
#undef MEGAMOE_URMA_MODE_INLINE
static_assert(sizeof(Fragment) == 40);
static_assert(sizeof(RowSegment) == 40);
static_assert(sizeof(PeerReorderSpan) == 24);
static_assert(sizeof(PeerReorderRange) == 8);
static_assert(sizeof(ComputeBatch) == 8);
static_assert(sizeof(ComputeBatchTask) == 8);
static_assert(sizeof(Chunk) == 40);
static_assert(sizeof(PackRound) == kWorld * sizeof(Chunk) + sizeof(uint64_t));
}  // namespace MegaMoeUrma
