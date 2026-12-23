// Lossless BF16 packets with MTE transport and per-fragment readiness.
#pragma once
#include <c_api/sync/sync.h>
#include <ubx/kernels/combine_ep16_codec.h>

namespace UbxCombine::Ep16::Packed {
inline constexpr uint32_t encodedCountOffset = 512U - sizeof(uint32_t);
constexpr uint32_t rawFrames = Row::rawFrames;
// At H3840 the 11-frame prefix leaves only 196 bytes for literals.
constexpr uint32_t minFrames = EP16_HIDDEN == 3840 ? 12U : Row::minFrames;
static_assert(minFrames >= Row::minFrames && minFrames <= rawFrames);
constexpr uint32_t rawStride = Layout::maxTile * 2U;
constexpr uint32_t nicRow = Layout::mailboxBlocks + 1U;
// A pair of 32-bit words at byte 504 in each 512-byte frame.
__simd_callee__ inline vector_uint32_t FrameTailOffsets(vector_uint32_t lane, vector_bool all)
{
    vector_uint32_t frames, offset, index;
    asc_shiftright_scalar(frames, lane, int16_t(1), all);
    asc_mul_scalar(offset, frames, 126U, all);
    asc_add_scalar(index, lane, 126U, all);
    asc_add(index, index, offset, all);
    return index;
}
__simd_callee__ inline void StampFrameTails(__ubuf__ uint8_t* packet, uint32_t epoch, uint32_t frames)
{
    const auto words = asc_create_mask_b32(PAT_ALL);
    asc_mem_bar(VST_VLD);
    auto lane32 = asc_arange(int32_t(-6));
    const auto tail = asc_lt_scalar(reinterpret_cast<vector_uint32_t&>(lane32), 2U, words);
    // Lanes 0..31 save displaced words, 32..63 replace the same words
    // with epoch/count. At most 16 nonterminal frames, including raw rows.
    auto* base = reinterpret_cast<__ubuf__ uint32_t*>(packet);
    vector_int32_t ids = asc_arange(0);
    auto lane = reinterpret_cast<vector_uint32_t&>(ids);
    const auto slot = asc_and(lane, asc_duplicate_scalar(31U), words);
    const auto offsets = FrameTailOffsets(slot, words);
    const uint32_t used = 2U * (frames - 1U);
    const auto save = asc_lt_scalar(lane, used, words);
    const auto live = asc_lt_scalar(slot, used, words);
    const auto odd = asc_eq_scalar(asc_and(slot, asc_duplicate_scalar(1U), words), 1U, words);
    const auto marker = asc_select(asc_duplicate_scalar(frames), asc_duplicate_scalar(epoch), odd);
    const auto spill = asc_add_scalar(slot, frames * 126U, words);
    const auto dst = asc_select(spill, offsets, save);
    const auto original = asc_gather(base, offsets, save);
    // A single dependent scatter cannot overwrite the tails before the gather.
    asc_scatter(base, asc_select(original, marker, save), dst, live);
    asc_storealign(base + frames * 128U - 8U, marker, tail);
}
__simd_vf__ inline void EncodeRow(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* packet, uint32_t epoch)
{
    uint32_t frames = rawFrames;
    if constexpr (minFrames < rawFrames) {
        WaveCodec::EncodeBody<true>(raw, packet, nullptr);
        asc_mem_bar(VST_LD);
        const auto misses = reinterpret_cast<__ubuf__ uint32_t*>(packet)[WaveCodec::body / 4U - 1U];
        const uint32_t candidate = (WaveCodec::body + misses + 503U) / 504U;
        if (candidate < rawFrames) frames = candidate;
        if constexpr (minFrames > Row::minFrames) frames = frames < minFrames ? minFrames : frames;
    }
    if (frames == rawFrames) {
        const auto bytes = asc_create_mask_b8(PAT_ALL);
        if constexpr (minFrames < rawFrames) asc_mem_bar(VST_VST);
        for (uint16_t i = 0; i < Row::payload / 256U; ++i) {
            vector_uint8_t v;
            asc_loadalign(v, raw + 256U * i);
            asc_storealign(packet + 256U * i, v, bytes);
        }
        if constexpr (Row::payload % 256U) {
            constexpr uint32_t offset = Row::payload / 256U * 256U;
            uint32_t n = Row::payload - offset;
            vector_uint8_t v;
            asc_loadalign(v, raw + offset);
            asc_storealign(packet + offset, v, asc_update_mask_b8(n));
        }
    }
    StampFrameTails(packet, epoch, frames);
}
__aicore__ inline void EncodeStart(AscendC::LocalTensor<uint8_t> raw, AscendC::LocalTensor<uint8_t> packet,
                                   uint32_t epoch)
{
    EncodeRow(reinterpret_cast<__ubuf__ uint8_t*>(raw.GetPhyAddr()),
              reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()), epoch);
}
__aicore__ inline uint32_t EncodeFinish(AscendC::LocalTensor<uint8_t> packet)
{
    return packet.ReinterpretCast<uint32_t>().GetValue(encodedCountOffset / 4U);
}
template <bool Flush = true>
__simd_callee__ inline void RestoreFrameTails(__ubuf__ uint8_t* packet, uint32_t n)
{
    uint32_t words = 2U * (n - 1U);
    const auto active = asc_update_mask_b32(words);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t saved;
    asc_load(saved, reinterpret_cast<__ubuf__ uint32_t*>(packet + 504U * n));
    vector_int32_t lanes = asc_arange(0);
    auto lane = reinterpret_cast<vector_uint32_t&>(lanes);
    const auto index = FrameTailOffsets(lane, all);
    asc_scatter(reinterpret_cast<__ubuf__ uint32_t*>(packet), saved, index, active);
    if constexpr (Flush) asc_mem_bar(VST_VLD);
}
template <bool First>
__simd_vf__ inline void DecodeReadyPair(__ubuf__ uint8_t* a, __ubuf__ uint8_t* b, __ubuf__ float* accum, uint32_t na,
                                        uint32_t nb, float wa, float wb)
{
    RestoreFrameTails<false>(a, na);
    RestoreFrameTails(b, nb);
    WaveCodec::DecodePairBody<true, true, First>(a, b, accum, wa, wb);
}
template <bool First, bool Unit>
__simd_vf__ inline void DecodeAddRow(__ubuf__ uint8_t* packet, __ubuf__ float* accum, float weight, uint32_t n)
{
    if constexpr (rawFrames > 1U) {
        if (n < nicRow) RestoreFrameTails(packet, n);
    }
    WaveCodec::DecodeBody<First, Unit>(packet, accum, weight, n < rawFrames);
}
template <bool First, bool Unit>
__aicore__ inline void DecodeAddFused(AscendC::LocalTensor<uint8_t> packet, AscendC::LocalTensor<float> accum,
                                      float weight, uint32_t n)
{
    DecodeAddRow<First, Unit>(reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr()), weight, n);
}
using namespace AscendC;
constexpr uint32_t width = Row::width, slotBytes = Layout::mailboxBytes, cap = 512U;
// Keep the RoCE witness at the fixed end of the slot even when H changes.
constexpr uint32_t nicBytes = Row::width * 2U, nicStart = slotBytes - nicBytes - 512U;
static_assert(nicStart % 512U == 0U && nicBytes % 512U == 0U);
constexpr uint32_t stages = 6U;
constexpr uint32_t rxStride = 9216U;
constexpr uint32_t txStride = WaveCodec::scratch;
constexpr uint32_t txCores = 24U;
constexpr uint32_t reducers = (56U - txCores) / 2U;
constexpr uint32_t memberBase = cap * 8U, subtotalBase = 2U * memberBase;
constexpr uint32_t probeFrames = 17U;
constexpr uint32_t tileRows = 256U;
constexpr uint32_t classes = 16U;  // Two roles per 64-token wave.
constexpr uint32_t rxSlots = 4U;
// Two RoCE writers each take two Clos peers. Limit the bypass to three
// 64-token waves. K6 uses slots 0..63 and K7 uses 64..255, even on a
// longer replay. The rest of the rows stay on MTE.
constexpr uint32_t peersPerCore = 2U, netFirst = 64U, tailFirst = 192U, netEnd = 256U;
constexpr uint32_t peerRows = netEnd, peerMask = 12U;
__aicore__ inline constexpr uint32_t NicSlot(uint32_t token, uint32_t k)
{
    return k == 6U ? token - tailFirst : token;
}
constexpr uint32_t ubBytes = 192U * 1024U;
constexpr uint32_t rawSlots = 4U;
constexpr uint32_t txBase = rawSlots * rawStride;
constexpr uint32_t tableBase = txBase + stages * txStride;
constexpr uint32_t routeWords = 8U;
constexpr uint32_t maskBase = tableBase + tileRows * routeWords * 4U;
// The helper cores use the route table as their receive queue after sending.
// Keep their input and output slots below the probes for both load depths.
constexpr uint32_t rxBase = 4U * Layout::maxTile * 4U + (rawSlots - 2U) * rawStride;
constexpr uint32_t outBase = rxBase + rxSlots * rxStride;
constexpr uint32_t tmp = outBase + 2U * txStride;
constexpr uint32_t flagsBase = tmp, readyBase = flagsBase + 4U * 9U * 17U * 32U;
constexpr uint32_t stateReserve = 2048U;
constexpr uint32_t localState = ubBytes - stateReserve, scan = localState + 256U;
constexpr uint64_t control = deep_ep::kEp16CombineMemBase + (256ULL << 10U);
constexpr uint64_t planePitch = Layout::stripeBytes;
constexpr uint64_t plane = Layout::BankOffset(0U) + 2U * planePitch;
static_assert(control + 56U * 32U <= deep_ep::kEp16CombineMemBase + deep_ep::kEpServerDedupControlBytes);
static_assert(uint64_t(subtotalBase + cap) * slotBytes <= planePitch);
static_assert(plane + 2U * planePitch + deep_ep::kEp16MaxPeerBiasBytes <= Layout::BankOffset(1U));
static_assert(readyBase + 256U <= localState && maskBase + tileRows * classes <= localState);
static_assert(scan + 3U * 32U <= ubBytes);
static_assert(!EP16_FP16 && EP16_TOPK == 8 && rawFrames - minFrames <= 5U);
__aicore__ inline void PrefetchEpoch(GM_ADDR local, uint32_t core)
{
    LocalTensor<uint8_t> state(TPosition::VECCALC, localState, 32U);
    DataCopy(state, UbxTransport::Tensor(local + control + core * 32U, true), 32U);
}
__simd_callee__ inline void OffloadWindow(vector_bool& selected, vector_uint32_t owner, vector_uint32_t token,
                                          uint32_t rank, vector_bool live)
{
    auto pair = asc_and(owner, asc_duplicate_scalar(2U), live);
    auto early = asc_eq_scalar(pair, rank & 2U, live);
    auto open = asc_or(early, asc_ge_scalar(token, netFirst + 64U, live), live);
    auto inside = asc_and(asc_ge_scalar(token, netFirst, live), asc_lt_scalar(token, netEnd, live), live);
    selected = asc_and(open, inside, live);
}
__simd_callee__ inline void IncludeTail(vector_bool& selected, vector_uint32_t token, vector_uint32_t k,
                                        vector_bool live)
{
    auto extra = asc_and(asc_eq_scalar(k, 6U, live), asc_ge_scalar(token, tailFirst, live), live);
    selected = asc_or(selected, extra, live);
}
__simd_vf__ inline void NetworkMask(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes, uint32_t n, uint32_t peer)
{
    vector_int32_t lane = asc_arange(0);
    uint32_t one = 1U;
    const auto first = asc_update_mask_b32(one);
    for (uint16_t b = 0; b < (n + 31U) / 32U; ++b) {
        uint32_t count = n - b * 32U;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t offsets, ones, bits, zeros, choice, sum;
        asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), routeWords, live);
        auto owner = asc_gather(routes + b * 32U * routeWords, offsets, live);
        auto t = asc_gather(routes + b * 32U * routeWords + 1U, offsets, live);
        asc_add_scalar(offsets, offsets, 2U, live);
        auto k = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        auto channel = asc_and(owner, asc_duplicate_scalar(13U), live);
        auto remoteK = asc_eq_scalar(k, 7U, live);
        IncludeTail(remoteK, t, k, live);
        auto remote = asc_and(asc_eq_scalar(channel, peer & 13U, live), remoteK, live);
        vector_bool window;
        OffloadWindow(window, owner, t, peer, live);
        auto match = asc_and(remote, window, live);
        asc_select(choice, bits, zeros, match);
        asc_reduce_sum(sum, choice, live);
        asc_storealign(out + b * 8U, sum, first);
    }
}
template <bool hasNic>
__simd_vf__ inline void Classify(__ubuf__ uint32_t* out, __ubuf__ uint32_t* routes, uint32_t n, uint32_t sender,
                                 uint32_t bands)
{
    const uint32_t halfRank = sender / 8U;
    vector_int32_t lane = asc_arange(0);
    uint32_t one = 1;
    const auto first = asc_update_mask_b32(one);
    for (uint16_t b = 0; b < (n + 31U) / 32U; ++b) {
        uint32_t count = n - b * 32U;
        if (count > 32U) count = 32U;
        const auto live = asc_update_mask_b32(count);
        vector_uint32_t offsets, half, wave, ones, bits, zeros, key, direct, choice, sum;
        asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), routeWords, live);
        auto owner = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_shiftright_scalar(half, owner, int16_t(3), live);
        asc_add_scalar(offsets, offsets, 1U, live);
        auto token = asc_gather(routes + b * 32U * routeWords, offsets, live);
        asc_shiftright_scalar(wave, token, int16_t(6), live);
        asc_duplicate_scalar(ones, 1U, live);
        asc_duplicate_scalar(zeros, 0U, live);
        asc_shiftleft(bits, ones, lane, live);
        asc_select(direct, ones, zeros, asc_eq_scalar(half, halfRank, live));
        asc_mul_scalar(key, wave, 2U, live);
        asc_add(key, key, direct, live);
        asc_add_scalar(offsets, offsets, 1U, live);
        auto slotK = asc_gather(routes + b * 32U * routeWords, offsets, live);
        static_assert(maskBase + tileRows * (classes + 2U) <= localState);
        asc_select(choice, bits, zeros, asc_lt_scalar(slotK, 4U, live));
        asc_reduce_sum(sum, choice, live);
        asc_storealign(out + tileRows * (classes + 1U) / 4U + b * 8U, sum, first);
        if constexpr (hasNic) {
            auto group = asc_and(owner, asc_duplicate_scalar(peerMask), live);
            auto eligibleK = asc_eq_scalar(slotK, 7U, live);
            IncludeTail(eligibleK, token, slotK, live);
            auto eligible = asc_and(asc_eq_scalar(group, (sender ^ 4U) & peerMask, live), eligibleK, live);
            vector_bool window;
            OffloadWindow(window, owner, token, sender, live);
            const auto net = asc_and(eligible, window, live);
            asc_select(key, asc_duplicate_scalar(bands), key, net);
            asc_select(choice, bits, zeros, net);
            asc_reduce_sum(sum, choice, live);
            asc_storealign(out + tileRows * classes / 4U + b * 8U, sum, first);
        }
        for (uint16_t band = 0; band < bands; ++band) {
            asc_select(choice, bits, zeros, asc_eq_scalar(key, uint32_t(band), live));
            asc_reduce_sum(sum, choice, live);
            asc_storealign(out + (b * classes + band) * 8U, sum, first);
        }
    }
}
__simd_vf__ inline void ReadyLengths(__ubuf__ uint32_t* out, __ubuf__ uint32_t* words, uint32_t count, uint32_t epoch)
{
    const auto live = asc_update_mask_b32(count);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, stampIndex, countIndex, lengths, zero;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), probeFrames * 8U, live);
    asc_add_scalar(stampIndex, offsets, 6U, live);
    asc_add_scalar(countIndex, offsets, 7U, live);
    auto wire = asc_gather(words, countIndex, live);
    auto n = wire;
    asc_duplicate_scalar(zero, 0U, live);
    auto bad = asc_or(asc_lt_scalar(n, minFrames, live), asc_gt_scalar(n, rawFrames, live), live);
    auto head = asc_gather(words, stampIndex, live);
    bad = asc_or(bad, asc_ne_scalar(head, epoch, live), live);
    for (uint16_t i = 1; i < minFrames; ++i) {
        auto stamp = asc_gather(words + i * 8U, stampIndex, live);
        bad = asc_or(bad, asc_ne_scalar(stamp, epoch, live), live);
    }
    asc_select(lengths, zero, n, bad);
    asc_storealign(out, lengths, live);
}
template <bool hasNic>
class Kernel {
    const __gm__ UbxDispatch::CommArgs* comm_;
    LocalTensor<uint8_t> mem_;
    uint32_t rank_, core_, epoch_;
    uint64_t bank_;
    static constexpr uint32_t rawBase = readyBase + 256U, rawLimit = ((cap + reducers - 1U) / reducers) * 96U;
    static_assert(rawBase + rawLimit <= localState);
    GM_ADDR weights_;
    static constexpr uint32_t halfExperts = EP16_EXPERTS / 2U;
    uint32_t weightBase_;
    Reduction::InputQueue<rxSlots> inputs_;
    uint32_t inputBase_ = rxBase;
    __aicore__ inline GM_ADDR Ptr(uint32_t peer, uint64_t offset) const
    {
        return comm_->peerMems[peer] + offset;
    }
    __aicore__ inline GM_ADDR Slot(uint32_t peer, uint32_t row) const
    {
        return Ptr(peer, bank_ + uint64_t(row) * slotBytes);
    }
    __aicore__ inline void SendBody(uint32_t peer, uint32_t row, LocalTensor<uint8_t> packet, uint32_t event)
    {
        WaitFlag<HardEvent::V_MTE3>(event);
        DataCopy(UbxTransport::Tensor(Slot(peer, row), true), packet, minFrames * 512U);
    }
    __aicore__ inline void SendTail(uint32_t peer, uint32_t row, LocalTensor<uint8_t> packet, uint32_t frames)
    {
        if (frames > minFrames) {
            constexpr uint32_t prefix = minFrames * 512U;
            DataCopy(UbxTransport::Tensor(Slot(peer, row) + prefix, true), packet[prefix], (frames - minFrames) * 512U);
        }
    }
    static constexpr uint32_t mteSenders = hasNic ? txCores - 2U : txCores;
    static constexpr uint64_t inbox = planePitch - cap * slotBytes;
    static constexpr uint32_t netProbe = localState - 160U, netReset = localState - 32U;
    static_assert(cap == 512U && txCores == 24U);
    static_assert(rawBase + rawLimit <= netProbe);
    static constexpr uint32_t net6Probe = netProbe - 9U * 32U;
    static_assert(rawBase + rawLimit <= net6Probe);
    __aicore__ inline GM_ADDR Inbox(uint32_t t) const
    {
        return Ptr(rank_, bank_ + inbox + t * slotBytes);
    }
    __aicore__ inline void SendRoce(GM_ADDR expert, GM_ADDR dest, uint32_t rows)
    {
        constexpr uint32_t tile = 256U, tasksAt = tile * 32U + 256U;
        constexpr uint32_t masksAt = tile * 32U, tableAt = 0U;
        constexpr uint32_t pad = tasksAt + peersPerCore * peerRows * 4U, raw = pad + 512U, chunk = 6U;
        constexpr uint32_t scratchAt = raw + chunk * rawStride + 64U;
        static_assert(scratchAt + 64U + cap * 128U <= localState && routeWords == 8U);
        const uint32_t lane = core_ - mteSenders, peer = rank_ ^ (4U + lane);
        constexpr uint32_t queues = 4U / peersPerCore, stride = (peerRows / queues) * 128U + 512U;
        static_assert(peerRows % queues == 0 && scratchAt + 4U * stride <= localState);
        constexpr uint64_t storage = Layout::BankOffset(1U) + 2U * planePitch;
        static_assert(storage + 2ULL * peersPerCore * cap * slotBytes + deep_ep::kEp16MaxPeerBiasBytes <
                      deep_ep::kEp16CombineUrmaBase);
        auto table = mem_[tableAt].template ReinterpretCast<uint32_t>();
        auto masks = mem_[masksAt].template ReinterpretCast<uint32_t>();
        auto tasks = mem_[tasksAt].template ReinterpretCast<uint32_t>();
        GlobalTensor<uint32_t> routes;
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dest));
        uint32_t sizes[peersPerCore]{};
        for (uint32_t start = 0; start < rows; start += tile) {
            const uint32_t n = rows - start < tile ? rows - start : tile;
            if (start) UbxTransport::Sync<HardEvent::S_MTE2>(7);
            DataCopyPad(table, routes[3U * start], {uint16_t(n), 12U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
            UbxTransport::Sync<HardEvent::MTE2_V>(7);
            NetworkMask(reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, peer);
            UbxTransport::Sync<HardEvent::V_S>(7);
            for (uint32_t g = 0U; g < (n + 31U) / 32U; ++g) {
                for (uint32_t bits = masks.GetValue(g * 8U); bits; bits &= bits - 1U) {
                    const uint32_t i = g * 32U + __builtin_ctz(bits);
                    const uint32_t list = ((table.GetValue(i * routeWords) ^ peer) >> 1U) & 1U;
                    uint32_t slot = table.GetValue(i * routeWords + 1U);
                    slot = NicSlot(slot, table.GetValue(i * routeWords + 2U));
                    tasks.SetValue(list * peerRows + sizes[list]++, ((start + i) << 9U) | slot);
                }
            }
        }
        auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(mem_[scratchAt].GetPhyAddr());
        if (!(sizes[0] | sizes[1])) return;
        Duplicate(mem_[pad].template ReinterpretCast<uint32_t>(), Row::payload < nicBytes ? 2U : 1U, 128U);
        UbxTransport::Sync<HardEvent::V_MTE3>(7);
        for (uint32_t list = 0U; list < peersPerCore; ++list) {
            const uint32_t active = sizes[list], dst = peer ^ (list * 2U);
            auto stage = Ptr(rank_, storage + (lane + 2U * list) * cap * slotBytes);
            auto* inboxBase = Ptr(rank_, bank_ + inbox) - uint64_t(rank_) * 1024U + uint64_t(dst) * 1024U;
            auto jobs = tasks[list * peerRows];
            aclshmemx_submit_state_t state[queues]{};
            for (uint32_t start = 0U; start < active; start += chunk) {
                const uint32_t n = active - start < chunk ? active - start : chunk;
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t row = jobs.GetValue(start + j) >> 9U;
                    DataCopy(mem_[raw + j * rawStride], UbxTransport::Tensor(expert + uint64_t(row) * Row::bytes), Row::payload);
                }
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t t = jobs.GetValue(start + j) & (cap - 1U);
                    auto data = mem_[raw + j * rawStride];
                    // Reserve 0 for not-ready and 1 for the padded raw row.
                    // A payload ending with either value gets a separate trailer.
                    uint32_t skip = 512U;
                    if constexpr (Row::payload == nicBytes)
                        skip = uint32_t(data.template ReinterpretCast<uint32_t>().GetValue(nicBytes / 4U - 1U) > 1U) * 512U;
                    auto local = stage + t * slotBytes + nicStart + skip;
                    DataCopy(UbxTransport::Tensor(local, true), data, Row::payload);
                    if constexpr (Row::payload < nicBytes)
                        DataCopy(UbxTransport::Tensor(local + Row::payload, true), mem_[pad], nicBytes - Row::payload);
                    else if (!skip)
                        DataCopy(UbxTransport::Tensor(local + nicBytes, true), mem_[pad], 512U);
                    jobs.SetValue(start + j, t | skip);
                }
                const uint32_t limit = start + n;
                const uint32_t terminal = active > queues ? active - queues : 0U;
                for (uint32_t i = start; i < limit && i < terminal; ++i) {
                    const uint32_t q = i % queues;
                    const uint32_t task = jobs.GetValue(i), skip = task & 512U;
                    const uint32_t off = (task & (cap - 1U)) * slotBytes + nicStart + skip;
                    aclshmemx_roce_qp_put_nbi(inboxBase + off, stage + off, scratch + (list * queues + q) * stride,
                                              slotBytes - nicStart - skip, dst, 1U + q, 6U, aclshmemx_defer_t(state[q]));
                }
                UbxTransport::Sync<HardEvent::MTE3_S>(7);
                for (uint32_t i = start > terminal ? start : terminal; i < limit; ++i) {
                    const uint32_t q = i % queues;
                    const uint32_t task = jobs.GetValue(i), skip = task & 512U;
                    const uint32_t off = (task & (cap - 1U)) * slotBytes + nicStart + skip;
                    aclshmemx_roce_qp_put_nbi(inboxBase + off, stage + off, scratch + (list * queues + q) * stride,
                                              slotBytes - nicStart - skip, dst, 1U + q, 6U, aclshmemx_submit_t(state[q]));
                }
            }
        }
        for (uint32_t list = 0U; list < peersPerCore; ++list) {
            for (uint32_t q = 0; q < queues && q < sizes[list]; ++q) {
                const uint32_t sq = list * queues + q;
                aclshmemx_roce_qp_quiet(peer ^ (list * 2U), 1U + q, scratch + sq * stride, 6U);
            }
        }
    }
    struct Transfer {
        uint32_t peer, row;
    };
    struct Sender {
        Transfer loaded[rawSlots];
        Transfer encoded;
        uint32_t slot;
        uint32_t loadedCount, total;
    };
    __aicore__ inline void Submit(Sender& q, uint32_t index)
    {
        const uint32_t p = q.slot;
        const auto& packetRoute = q.encoded;
        auto packet = mem_[txBase + p * txStride];
        SendBody(packetRoute.peer, packetRoute.row, packet, p);
        WaitFlag<HardEvent::V_S>(p);
        const uint32_t n = EncodeFinish(packet);
        SendTail(packetRoute.peer, packetRoute.row, packet, n);
        if (index + stages < q.total) SetFlag<HardEvent::MTE3_V>(p);
    }
    __aicore__ inline void Pack(Sender& q, uint32_t index)
    {
        const uint32_t raw = index % rawSlots, p = index % stages;
        WaitFlag<HardEvent::MTE2_V>(raw);
        if (index >= stages) WaitFlag<HardEvent::MTE3_V>(p);
        EncodeStart(mem_[raw * rawStride], mem_[txBase + p * txStride], epoch_);
        if (index + rawSlots < q.total) SetFlag<HardEvent::V_MTE2>(raw);
        SetFlag<HardEvent::V_S>(p);
        SetFlag<HardEvent::V_MTE3>(p);
        if (index) Submit(q, index - 1U);
        q.encoded = q.loaded[raw];
        q.slot = p;
    }
    __aicore__ inline uint32_t LoadExpert(Sender& q, GlobalTensor<uint16_t>& src, uint32_t row)
    {
        const uint32_t r = q.loadedCount % rawSlots;
        if (q.loadedCount >= rawSlots) WaitFlag<HardEvent::V_MTE2>(r);
        DataCopy(mem_[r * rawStride].template ReinterpretCast<uint16_t>(), src[uint64_t(row) * EP16_HIDDEN], Row::elements);
        SetFlag<HardEvent::MTE2_V>(r);
        return r;
    }
    __aicore__ inline void QueueExpert(Sender& q, uint32_t r, Transfer batch)
    {
        q.loaded[r] = batch;
        ++q.loadedCount;
        if (q.loadedCount >= rawSlots) Pack(q, q.loadedCount - rawSlots);
    }
    __aicore__ inline void FinishSend(Sender& q)
    {
        if (q.loadedCount) {
            const uint32_t firstPending = q.loadedCount >= rawSlots ? q.loadedCount - rawSlots + 1U : 0U;
            for (uint32_t index = firstPending; index < q.loadedCount; ++index) Pack(q, index);
            Submit(q, q.loadedCount - 1U);
        }
    }
    __aicore__ inline uint32_t StripeRow(uint32_t s, uint32_t full, uint32_t tailLane) const
    {
        if constexpr (hasNic) return s * mteSenders + (s < full ? (s + core_) % mteSenders : tailLane);
        return s * mteSenders + core_;
    }
    __aicore__ inline void StageStripes(LocalTensor<uint32_t> table, GlobalTensor<uint32_t> routes, uint32_t tile,
                                        uint32_t n, uint32_t full, uint32_t tailLane)
    {
        if constexpr (!hasNic) {
            DataCopyPad(table, routes[3U * StripeRow(tile, full, tailLane)],
                        {uint16_t(n), 12U, (mteSenders - 1U) * 12U, 0U, 0U}, {false, 0U, 0U, 0});
            return;
        }
        // Rotate the sender assignment one lane per stripe. A run ends at
        // the wrap, where the next row is no longer width + 1 rows away.
        for (uint32_t i = 0; i < n;) {
            const uint32_t s = tile + i, row = StripeRow(s, full, tailLane);
            uint32_t run = 1U;
            if (s < full) {
                run = mteSenders - (row - s * mteSenders);
                if (run > full - s) run = full - s;
                if (run > n - i) run = n - i;
            }
            DataCopyPad(table[i * routeWords], routes[3U * row], {uint16_t(run), 12U, mteSenders * 12U, 0U, 0U},
                        {false, 0U, 0U, 0});
            i += run;
        }
    }
    __aicore__ inline void Send(GM_ADDR expert, GM_ADDR dest, uint32_t rows, uint32_t high)
    {
        const uint32_t full = rows / mteSenders, tail = rows % mteSenders;
        const uint32_t end = full + uint32_t(core_ < tail);
        const uint32_t tailLane = hasNic && core_ < tail ? (full + core_) % tail : 0U;
        if (!end) return;
        GlobalTensor<uint16_t> src;
        GlobalTensor<uint32_t> routes;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(expert));
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dest));
        auto table = mem_[tableBase].template ReinterpretCast<uint32_t>();
        Sender q{};
        q.total = end;
        auto masks = mem_[maskBase].template ReinterpretCast<uint32_t>();
        const uint32_t bands = 2U * Layout::WaveCount(high);
        for (uint32_t tile = 0U; tile < end; tile += tileRows) {
            const uint32_t n = end - tile < tileRows ? end - tile : tileRows;
            if (tile) UbxTransport::Sync<HardEvent::S_MTE2>(7);
            StageStripes(table, routes, tile, n, full, tailLane);
            UbxTransport::Sync<HardEvent::MTE2_V>(7);
            Classify<hasNic>(reinterpret_cast<__ubuf__ uint32_t*>(masks.GetPhyAddr()),
                             reinterpret_cast<__ubuf__ uint32_t*>(table.GetPhyAddr()), n, rank_, bands);
            UbxTransport::Sync<HardEvent::V_S>(7);
            static_assert(maskBase + tileRows * (classes + 1U) <= localState);
            // For a multi-tile scan the final drain consumes unused credits.
            if (hasNic && n == end) {
                for (uint32_t g = 0U; g < (n + 31U) / 32U; ++g)
                    q.total -= __builtin_popcount(masks.GetValue(tileRows * classes / 4U + g * 8U));
            }
            // Keep the input and packet rings running across the two passes.
            for (uint32_t pass = 0; pass < bands * 2U; ++pass) {
                const uint32_t b = pass >> 1U;
                const uint32_t invert = 0U - (pass & 1U);
                for (uint32_t g = 0; g < (n + 31U) / 32U; ++g) {
                    uint32_t bits = masks.GetValue((g * classes + b) * 8U);
                    bits &= masks.GetValue(tileRows * (classes + 1U) / 4U + g * 8U) ^ invert;
                    while (bits) {
                        const uint32_t i = 32U * g + __builtin_ctz(bits);
                        bits &= bits - 1U;
                        const uint32_t owner = table.GetValue(routeWords * i);
                        const uint32_t t = table.GetValue(routeWords * i + 1U), k = table.GetValue(routeWords * i + 2U);
                        const uint32_t row = StripeRow(tile + i, full, tailLane);
                        const uint32_t r = LoadExpert(q, src, row);
                        const bool relay = (b & 1U) == 0U;
                        const Transfer batch{relay ? owner ^ 8U : owner, (relay ? memberBase : 0U) + t * 8U + k};
                        QueueExpert(q, r, batch);
                    }
                }
            }
        }
        FinishSend(q);
        for (uint32_t i = q.loadedCount; i < q.total && i < q.loadedCount + rawSlots; ++i)
            if (i >= rawSlots) WaitFlag<HardEvent::V_MTE2>(i % rawSlots);
        for (uint32_t i = q.loadedCount; i < q.total && i < q.loadedCount + stages; ++i)
            if (i >= stages) WaitFlag<HardEvent::MTE3_V>(i % stages);
    }
    struct Token {
        uint32_t index, remaining, net;
        uint32_t seen;
        uint64_t lengths;
        uint32_t subtotalLength;
        bool subtotal, active;
        uint32_t probe, subtotalProbe;
        bool first;
    };
    struct Input {
        uint32_t lane, frames;
        float weight;
    };
    __aicore__ inline void Open(Token& x, uint32_t c, bool relay, uint32_t t)
    {
        auto ids = mem_[rawBase + x.index * 64U].template ReinterpretCast<uint32_t>();
        const uint32_t first = (rank_ >> 3U) * halfExperts;
        uint32_t todo = 0U, other = 0U;
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t id = ids.GetValue(2U * k);
            const uint32_t mine = uint32_t(id - first < halfExperts);
            todo |= mine << k;
            other |= uint32_t(id < halfExperts * 2U) & (1U - mine);
        }
        x.subtotalLength = 0U;
        x.seen = 0U;
        x.lengths = 0U;
        if constexpr (hasNic) {
            const uint32_t target = ((rank_ ^ 4U) & peerMask) * (halfExperts / 8U);
            const uint32_t delta = ids.GetValue(14U) - target;
            const uint32_t second = (delta >= halfExperts / 4U) ^ ((rank_ >> 1U) & 1U);
            const bool eligible = !relay && t < netEnd;
            x.net = eligible && delta < halfExperts / 2U && t >= netFirst + 64U * second ? 128U : 0U;
            x.net |= uint32_t(eligible && t >= tailFirst && ids.GetValue(12U) - target < halfExperts / 2U) << 6U;
        }
        x.remaining = todo;
        x.subtotal = !relay && other;
        if (relay && !x.remaining) return;
        x.first = true;
        if (!x.remaining && !x.subtotal) {
            Duplicate(mem_[c * width * 4U].template ReinterpretCast<float>(), 0.0f, width);
            PipeBarrier<PIPE_V>();
        }
        x.active = true;
    }
    __aicore__ inline void IssueProbe(uint32_t offset, GM_ADDR addr, uint32_t rows)
    {
        const uint32_t frames = (rows - 1U) * probeFrames + minFrames;
        DataCopy(mem_[flagsBase + offset * probeFrames * 32U], UbxTransport::Tensor(addr + 480U, true),
                 {uint16_t(frames), 1U, 15U, 0U});
    }
    __aicore__ inline void IssueSpans(uint32_t& rows, uint32_t base, uint32_t todo)
    {
        while (todo) {
            const uint32_t first = __builtin_ctz(todo);
            const uint32_t span = __builtin_ctz(~(todo >> first));
            IssueProbe(rows, Slot(rank_, base + first), span);
            rows += span;
            todo &= todo + (1U << first);
        }
    }
    __aicore__ inline void ProbeFour(Token* tok, uint32_t count, uint32_t worker, bool relay)
    {
        uint32_t rows = 0U, tails = 0U;
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        for (uint32_t c = 0; c < 4U; ++c) {
            auto& x = tok[c];
            if (x.index >= count) continue;
            const uint32_t t = worker + x.index * reducers;
            if (!x.active) Open(x, c, relay, t);
            x.probe = rows;
            uint32_t todo = x.remaining & ~x.seen;
            if (hasNic && (todo & x.net & 64U)) {
                DataCopy(mem_[net6Probe + c * 32U], UbxTransport::Tensor(Inbox(t & 63U) + slotBytes - 32U, true), 32U);
                todo ^= 64U;
                ++tails;
            }
            if (hasNic && (todo & x.net)) {
                DataCopy(mem_[netProbe + c * 32U], UbxTransport::Tensor(Inbox(t) + slotBytes - 32U, true), 32U);
                todo ^= 128U;
                ++tails;
            }
            IssueSpans(rows, (relay ? memberBase : 0U) + t * 8U, todo);
            if (x.subtotal && !x.subtotalLength) {
                x.subtotalProbe = rows;
                IssueProbe(rows++, Slot(rank_, subtotalBase + t), 1U);
            }
        }
        if (!rows) {
            if (tails) UbxTransport::Sync<HardEvent::MTE2_S>(7);
            return;
        }
        UbxTransport::Sync<HardEvent::MTE2_V>(7);
        ReadyLengths(reinterpret_cast<__ubuf__ uint32_t*>(mem_[readyBase].GetPhyAddr()),
                     reinterpret_cast<__ubuf__ uint32_t*>(mem_[flagsBase].GetPhyAddr()), rows, epoch_);
        UbxTransport::Sync<HardEvent::V_S>(7);
    }
    __aicore__ inline uint32_t VerifyExtra(LocalTensor<uint8_t> marks, uint32_t n)
    {
        auto words = marks.ReinterpretCast<uint32_t>();
        for (uint32_t i = 0; i < n - minFrames; ++i) {
            if (words.GetValue(i * 8U + 6U) != epoch_) return 0U;
        }
        return n;
    }
    __aicore__ inline uint32_t CompleteFrames(uint32_t row, uint32_t n)
    {
        constexpr uint32_t prefix = minFrames;
        if (n <= prefix) return n;
        // A longer expert row can be checked while another token still
        // references the last five marks in its cached subtotal probe.
        constexpr uint32_t scratch = netProbe - 5U * 32U;
        static_assert(rawBase + rawLimit <= scratch);
        auto marks = mem_[scratch];
        const uint32_t extra = n - prefix;
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        const auto suffix = Slot(rank_, row) + prefix * 512U;
        DataCopy(marks, UbxTransport::Tensor(suffix + 480U, true), {uint16_t(extra), 1U, 15U, 0U});
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
        return VerifyExtra(marks, n);
    }
    __aicore__ inline Input Load(GM_ADDR addr, uint32_t n, float w)
    {
        const uint32_t lane = inputs_.Acquire();
        DataCopy(mem_[inputBase_ + lane * rxStride], UbxTransport::Tensor(addr, true),
                 hasNic && n >= nicRow ? Row::payload : n * 512U);
        inputs_.Loaded(lane);
        return {lane, n, w};
    }
    __aicore__ inline Input LoadReady(GM_ADDR start, LocalTensor<float> weights, uint32_t t, uint32_t k, uint32_t n)
    {
        auto source = hasNic && n >= nicRow ? Inbox(NicSlot(t, k)) + nicStart + (n == nicRow ? 512U : 0U)
                                        : start + k * slotBytes;
        return Load(source, n, weights.GetValue(k));
    }
    template <bool unit = false>
    __aicore__ inline void Add(Input row, LocalTensor<float> accum, Token& x)
    {
        inputs_.WaitLoaded(row.lane);
        auto packet = mem_[inputBase_ + row.lane * rxStride];
        if (x.first)
            DecodeAddFused<true, unit>(packet, accum, row.weight, row.frames);
        else
            DecodeAddFused<false, unit>(packet, accum, row.weight, row.frames);
        x.first = false;
        PipeBarrier<PIPE_V>();
        inputs_.Release(row.lane);
    }
    static_assert(rxSlots == 4U);
    struct ReadyPair {
        Input a, b;
    };
    __aicore__ inline ReadyPair LoadPair(uint32_t& prefix, const Token& x, GM_ADDR start, LocalTensor<float> weights,
                                         uint32_t t)
    {
        uint32_t k = __builtin_ctz(prefix);
        prefix &= prefix - 1U;
        const auto a = LoadReady(start, weights, t, k, (x.lengths >> (k * 8U)) & 255U);
        if (!prefix) return {a, {}};
        k = __builtin_ctz(prefix);
        prefix &= prefix - 1U;
        return {a, LoadReady(start, weights, t, k, (x.lengths >> (k * 8U)) & 255U)};
    }
    __aicore__ inline void Add(ReadyPair rows, LocalTensor<float> accum, Token& x)
    {
        const auto a = rows.a;
        const auto b = rows.b;
        if (!b.frames || a.frames >= rawFrames || b.frames >= rawFrames) {
            Add(a, accum, x);
            if (b.frames) Add(b, accum, x);
            return;
        }
        inputs_.WaitLoaded(a.lane);
        inputs_.WaitLoaded(b.lane);
        auto* pa = reinterpret_cast<__ubuf__ uint8_t*>(mem_[inputBase_ + a.lane * rxStride].GetPhyAddr());
        auto* pb = reinterpret_cast<__ubuf__ uint8_t*>(mem_[inputBase_ + b.lane * rxStride].GetPhyAddr());
        auto* sum = reinterpret_cast<__ubuf__ float*>(accum.GetPhyAddr());
        if (x.first)
            DecodeReadyPair<true>(pa, pb, sum, a.frames, b.frames, a.weight, b.weight);
        else
            DecodeReadyPair<false>(pa, pb, sum, a.frames, b.frames, a.weight, b.weight);
        x.first = false;
        PipeBarrier<PIPE_V>();
        inputs_.Release(a.lane);
        inputs_.Release(b.lane);
    }
    uint32_t writes_ = 0U;
    uint32_t pendingToken_ = cap;
    __aicore__ inline void SubmitSubtotal()
    {
        if (pendingToken_ == cap) return;
        const uint32_t slot = (writes_ - 1U) & 1U;
        auto packet = mem_[outBase + slot * txStride];
        SendBody(rank_ ^ 8U, subtotalBase + pendingToken_, packet, 6U);
        WaitFlag<HardEvent::V_S>(6);
        const uint32_t frames = EncodeFinish(packet);
        SendTail(rank_ ^ 8U, subtotalBase + pendingToken_, packet, frames);
        SetFlag<HardEvent::MTE3_V>(slot);
        pendingToken_ = cap;
    }
    __aicore__ inline void Finish(LocalTensor<float> accum, uint32_t t, GM_ADDR dest, bool relay, Token& x)
    {
        if (relay) SubmitSubtotal();
        const uint32_t slot = writes_ & 1U;
        if (writes_ >= 2U) {
            WaitFlag<HardEvent::MTE3_V>(slot);
        }
        auto packet = mem_[inputBase_ + rxSlots * rxStride + slot * txStride];
        if (relay) {
            auto local = mem_[tmp];
            Cast(local.template ReinterpretCast<Reduction::Element>(), accum, RoundMode::CAST_RINT, width);
            PipeBarrier<PIPE_V>();
            EncodeStart(local, packet, epoch_);
            SetFlag<HardEvent::V_S>(6);
            SetFlag<HardEvent::V_MTE3>(6);
            pendingToken_ = t;
        } else {
            Cast(packet.template ReinterpretCast<Reduction::Element>(), accum, RoundMode::CAST_RINT, width);
            UbxTransport::Sync<HardEvent::V_MTE3>(7);
            DataCopy(UbxTransport::Tensor(dest + uint64_t(t) * Row::bytes), packet, Row::payload);
            if (hasNic && (x.net & 64U))
                DataCopy(UbxTransport::Tensor(Inbox(t & 63U) + slotBytes - 32U, true), mem_[netReset], 32U);
            if (hasNic && (x.net & 128U))
                DataCopy(UbxTransport::Tensor(Inbox(t) + slotBytes - 32U, true), mem_[netReset], 32U);
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        ++writes_;
    }
    __aicore__ inline void ObserveExperts(Token& x, uint32_t c, uint32_t t, bool relay, LocalTensor<uint32_t> ready)
    {
        uint32_t probe = x.probe;
        for (uint32_t todo = x.remaining & ~x.seen; todo; todo &= todo - 1U) {
            const uint32_t bit = __builtin_ctz(todo);
            uint32_t frames;
            if (hasNic && ((1U << bit) & x.net)) {
                const uint32_t witness = bit == 6U ? net6Probe : netProbe;
                const auto last = mem_[witness + c * 32U].template ReinterpretCast<uint32_t>().GetValue(7U);
                frames = last ? nicRow + uint32_t(last == 1U) : 0U;
            } else {
                frames = CompleteFrames((relay ? memberBase : 0U) + t * 8U + bit, ready.GetValue(probe++));
            }
            x.lengths |= uint64_t(frames) << (bit * 8U);
            x.seen |= uint32_t(frames != 0U) << bit;
        }
    }
    __aicore__ inline bool Advance(Token& x, uint32_t c, uint32_t t, bool relay, GM_ADDR output)
    {
        if (!x.active) return true;
        auto accum = mem_[c * width * 4U].template ReinterpretCast<float>();
        auto ready = mem_[readyBase].template ReinterpretCast<uint32_t>();
        if (x.subtotal && !x.subtotalLength)
            x.subtotalLength = CompleteFrames(subtotalBase + t, ready.GetValue(x.subtotalProbe));
        if (x.remaining) {
            auto start = Slot(rank_, (relay ? memberBase : 0U) + t * 8U);
            auto weights = mem_[weightBase_ + x.index * 32U].template ReinterpretCast<float>();
            ObserveExperts(x, c, t, relay, ready);
            // Only take the ready K prefix. An isolated row never waits for a partner.
            const uint32_t missing = x.remaining & ~x.seen;
            uint32_t prefix = x.remaining & ((missing & (0U - missing)) - 1U);
            if (!prefix) {
                return false;
            }
            x.remaining ^= prefix;
            ReadyPair pending = LoadPair(prefix, x, start, weights, t);
            while (prefix) {
                // Both slots of the following pair can fill before this VF retires.
                const auto next = LoadPair(prefix, x, start, weights, t);
                Add(pending, accum, x);
                pending = next;
            }
            // The last DIRECT row is still queued. Enqueue the already
            // observed subtotal in the next slot, never wait for it here.
            if (!x.remaining && x.subtotalLength) {
                const Input partial = Load(Slot(rank_, subtotalBase + t), x.subtotalLength, 1.0f);
                Add(pending, accum, x);
                Add<true>(partial, accum, x);
                x.subtotal = false;
            } else
                Add(pending, accum, x);
            if (x.remaining) {
                return false;
            }
        }
        if (x.subtotal) {
            auto addr = Slot(rank_, subtotalBase + t);
            const uint32_t n = x.subtotalLength;
            if (!n) {
                return false;
            }
            Add<true>(Load(addr, n, 1.0f), accum, x);
        }
        Finish(accum, t, output, relay, x);
        return true;
    }
    __aicore__ inline void AdvanceBatch(Token* tok, uint32_t count, uint32_t worker, bool relay, GM_ADDR output)
    {
        bool again;
        do {
            again = false;
            ProbeFour(tok, count, worker, relay);
            for (uint32_t c = 0; c < 4U; ++c) {
                auto& x = tok[c];
                if (x.index >= count) continue;
                const uint32_t t = worker + x.index * reducers;
                if (Advance(x, c, t, relay, output)) {
                    x.index += 4U;
                    x.active = false;
                }
                again |= x.index < count;
            }
            if (relay) SubmitSubtotal();
        } while (again);
    }
    static constexpr uint32_t routerPitch = 9U * 512U, routerTag = routerPitch - 32U;
    static_assert(rawLimit <= routerTag && routerTag + 32U <= routerPitch);
    __aicore__ inline GM_ADDR RouterInbox(uint32_t rank, uint32_t worker)
    {
        constexpr uint64_t base = uint64_t(subtotalBase + cap) * slotBytes;
        static_assert(base + reducers * routerPitch <= planePitch && (base % 512U) == 0U);
        static_assert(base + reducers * routerPitch <= inbox);
        return Ptr(rank, bank_ + base + worker * routerPitch);
    }
    __aicore__ inline void SourceInputs(GM_ADDR ids, uint32_t worker, uint32_t count, bool publish)
    {
        if (publish && count <= 5U) {
            Duplicate(mem_[rawBase].template ReinterpretCast<uint32_t>(), epoch_, 128U);
            UbxTransport::Sync<HardEvent::V_MTE2>(7);
        }
        DataCopy(mem_[rawBase], UbxTransport::Tensor(ids + worker * 64U),
                 {uint16_t(count), 2U, uint16_t((reducers - 1U) * 2U), 0U});
        DataCopy(mem_[weightBase_], UbxTransport::Tensor(weights_ + worker * 32U),
                 {uint16_t(count), 1U, uint16_t(reducers - 1U), 0U});
        if (publish) {
            auto wire = UbxTransport::Tensor(RouterInbox(rank_ ^ 8U, worker), true);
            UbxTransport::Sync<HardEvent::MTE2_MTE3>(7);
            if (count <= 5U) {
                DataCopy(wire[routerPitch - 512U], mem_[rawBase], 512U);
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
                return;
            }
            DataCopy(wire, mem_[rawBase], count * 96U);
            UbxTransport::Sync<HardEvent::MTE3_S>(7);
            asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
            DataCopy(wire[routerTag], mem_[localState], 32U);
        } else {
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
        }
    }
    __aicore__ inline void PairedInputs(uint32_t worker, uint32_t count)
    {
        auto wire = UbxTransport::Tensor(RouterInbox(rank_, worker), true);
        if (count <= 5U) {
            auto local = mem_[rawBase].template ReinterpretCast<uint32_t>();
            do {
                UbxTransport::Sync<HardEvent::S_MTE2>(7);
                DataCopy(mem_[rawBase], wire[routerPitch - 512U], 512U);
                UbxTransport::Sync<HardEvent::MTE2_S>(7);
            } while (local.GetValue(120U) != epoch_);
            return;
        }
        auto tag = mem_[scan].template ReinterpretCast<uint32_t>();
        do {
            UbxTransport::Sync<HardEvent::S_MTE2>(7);
            DataCopy(mem_[scan], wire[routerTag], 32U);
            UbxTransport::Sync<HardEvent::MTE2_S>(7);
        } while (tag.GetValue(0U) != epoch_);
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        DataCopy(mem_[rawBase], wire, count * 96U);
        UbxTransport::Sync<HardEvent::MTE2_S>(7);
    }
    __aicore__ inline void Receive(GM_ADDR routes, GM_ADDR output, uint32_t own, uint32_t peer)
    {
        const uint32_t end = own > reducers ? own - reducers : own;
        const bool helper = core_ < txCores;
        const uint32_t worker = helper ? end + core_ : (core_ - txCores) % reducers;
        const bool relay = !helper && core_ < txCores + reducers;
        const uint32_t bs = relay ? peer : (helper ? own : end);
        const uint32_t sourceN = relay ? peer : own;
        if (worker >= sourceN) return;
        const uint32_t sourceRows = 1U + (sourceN - 1U - worker) / reducers;
        weightBase_ = rawBase + sourceRows * 64U;
        if (relay)
            PairedInputs(worker, sourceRows);
        else
            SourceInputs(routes, worker, sourceRows, !helper);
        if (worker >= bs) return;
        if (hasNic && !relay) Duplicate(mem_[netReset].template ReinterpretCast<uint32_t>(), 0U, 8U);
        const uint32_t count = 1U + (bs - 1U - worker) / reducers;
        Token tok[4]{};
        for (uint32_t i = 0; i < 4U; ++i) tok[i].index = i;
        AdvanceBatch(tok, count, worker, relay, output);
        inputs_.Drain();
        for (uint32_t i = 0U; i < 2U && i < writes_; ++i) WaitFlag<HardEvent::MTE3_V>(i);
    }

public:
    __aicore__ inline void Run(GM_ADDR comm, GM_ADDR expert, GM_ADDR dest, GM_ADDR routes, GM_ADDR output, uint32_t own,
                               uint32_t peer, uint32_t high, uint32_t rows, GM_ADDR routerWeights, uint32_t tile)
    {
        comm_ = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
        rank_ = comm_->rank;
        weights_ = routerWeights;
        core_ = GetBlockIdx();
        mem_ = LocalTensor<uint8_t>(TPosition::VECCALC, 0U, ubBytes);
        auto state = mem_[localState].template ReinterpretCast<uint32_t>();
        const uint64_t mine = control + core_ * 32U;
        if (!tile) {
            epoch_ = state.GetValue(0U) + 1U;
            if (epoch_ == 0U) {
                Trap();
                return;
            }
            state.SetValue(0U, epoch_);
            UbxTransport::Sync<HardEvent::S_MTE3>(7);
            DataCopy(UbxTransport::Tensor(Ptr(rank_, mine), true), mem_[localState], 32U);
        } else {
            epoch_ = state.GetValue(0U);
        }
        // The general route inbox occupies stripe 4. Tiles use stripes 2/3 and 5/6.
        static_assert(plane + 5U * planePitch + deep_ep::kEp16MaxPeerBiasBytes <= Layout::BankOffset(1U));
        bank_ = plane + (3U * tile + (epoch_ & 1U)) * planePitch;
        if (core_ < txCores) {
            if (hasNic && core_ >= mteSenders)
                SendRoce(expert, dest, rows);
            else
                Send(expert, dest, rows, high);
            if (core_ < reducers && own > reducers) {
                static_assert(tableBase + rxSlots * rxStride + width * 2U <= flagsBase);
                inputBase_ = tableBase;
                Receive(routes, output, own, peer);
            }
        } else {
            Receive(routes, output, own, peer);
        }
        PipeBarrier<PIPE_ALL>();
    }
};
}  // namespace UbxCombine::Ep16::Packed
