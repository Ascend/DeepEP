#pragma once

#include "kernels/mega_moe_urma/stage/mega_moe_int4_dispatch.hpp"
#include "kernels/mega_moe_urma/stage/mega_moe_int4_input_quant.hpp"

namespace liquid256 {
// 小批量时用一组线程共同扫描路由表，确定每行摆放的位置和每个专家的结束行。
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteSmall(__gm__ const int32_t* ids, __gm__ int32_t* inverse,
                                                                    __gm__ int32_t* ends, int experts, int slots,
                                                                    __ubuf__ int32_t* targets)
{
    // 数清本组内每个线程负责的编号，分头统计同一批路由。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    constexpr int warps = threads / 32;
    // 按核和线程组分摊任务，每个输入位置或专家边界只算一次。
    for (int item = Simt::GetBlockIdx() * warps + tid / 32; item < slots + experts; item += blocks * warps) {
        const bool slot = item < slots;
        const int32_t id = slot ? ids[item] : item - slots;
        // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
        const int key = id >= 0 && id < experts ? id : experts;
        const int limit = slot ? item : slots;
        int count = 0;
        for (int j = lane; j < slots; j += 32) {
            const int32_t other = ids[j];
            // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
            const int dest = other >= 0 && other < experts ? other : experts;
            count += dest < key || (dest == key && j < limit);
        }
        // 汇总各线程数出的排在前面的行数，得到当前行的位置或专家的结束位置。
        const int prefix = Simt::WarpReduceAddSync(count);
        if (lane == 0) {
            if (slot) {
                inverse[item] = prefix;
                targets[tid / 32] = key < experts ? prefix : slots;
            } else {
                ends[key] = prefix;
            }
        }
    }
}

// 每个核处理一小段连续的路由。用一个整数的低 16 位存总数，高 16 位存前面几段的数量。
// 即使所有输入都被屏蔽，最多也只有 4096 个位置，两种计数都放得下。
constexpr int routeStripe = 80;
constexpr int maxSlots = 512 * 8;
static_assert(maxSlots < (pullBit >> routeBits));
constexpr int maxExperts = 640;
constexpr int stripeUnit = 1 << 16;
constexpr int countMask = stripeUnit - 1;
static_assert(blocks * routeStripe >= maxSlots);
static_assert(maxSlots < stripeUnit / 2);
static_assert(16 * maxSlots <= (1U << routeBits));

// 前 4 KiB 用来求累计行数。目标行号写完以前，原始编号和每组计数需要分开放。
constexpr int countsOffset = 4096;
constexpr int stripeIdsOffset = countsOffset + 2 * maxExperts * sizeof(uint16_t);
constexpr int routeIdsOffset = 8192;
constexpr int mapOffset = 3072;
static_assert((maxExperts + 1 + routeStripe + maxExperts / 32) * sizeof(int32_t) <= mapOffset);
static_assert(stripeIdsOffset + routeStripe * sizeof(uint32_t) <= routeIdsOffset);

#ifdef __DAV_C310_VEC__
// 每 128 个专家分成一组。先用高位选组再用低位计数，避免被屏蔽的编号误算进有效专家。
__simd_callee__ inline void CountBank(Reg::RegTensor<uint16_t>& counts, Reg::RegTensor<uint32_t>& bank,
                                      Reg::RegTensor<uint32_t>& keys, uint32_t index, Reg::MaskReg& words)
{
    using namespace AscendC::Reg;
    MaskReg selected;
    // 筛出属于当前这组专家的编号，避免不同组中相同的低位编号混在一起。
    Compares<uint32_t, CMPMODE::EQ>(selected, bank, index, words);
    // 统计每个专家编号出现了几次，每次出现就代表该专家多了一行输入。
    Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::FREQUENCY>(
        counts, reinterpret_cast<RegTensor<uint8_t>&>(keys), selected);
}

// 在当前分片起点前后分别统计每个专家的行数，最后一次读取只处理有效编号。
__simd_vf__ inline void MergedRouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts, uint32_t first,
                                          uint32_t slots)
{
    using namespace AscendC::Reg;
    // 每组包含 128 个专家，确保这 128 个计数位置都会参与统计。
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2;
    // 清零专家 0 到 127的行数，避免沿用上一次的计数。
    Duplicate(bank0, uint16_t(0), bins);
    // 清零专家 128 到 255的行数，避免沿用上一次的计数。
    Duplicate(bank1, uint16_t(0), bins);
    // 清零专家 256 到 383的行数，避免沿用上一次的计数。
    Duplicate(bank2, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    // 保留编号低七位，用来找它在每组 128 个专家里的位置。
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < first; start += 64) {
        uint32_t remaining = first - start;
        // 最后一轮可能不足一整组，只允许剩余的有效编号参加统计。
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        // 一次读入一组专家编号，后面按编号同时给多个专家计数。
        LoadAlign(values, ids + start);
        // 用编号高位判断它属于哪一组专家，屏蔽值也会被排除。
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        // 取出组内编号，以它作为该专家的计数位置。
        And(keys, values, low, words);
        // 分别统计专家 0 到 127在这些编号里各出现了几次。
        CountBank(bank0, bank, keys, 0, words);
        // 分别统计专家 128 到 255在这些编号里各出现了几次。
        CountBank(bank1, bank, keys, 1, words);
        // 分别统计专家 256 到 383在这些编号里各出现了几次。
        CountBank(bank2, bank, keys, 2, words);
    }
    // 保存专家 0 到 127在当前分片之前的命中数，决定本片从哪一行接着写。
    StoreAlign(counts + maxExperts, bank0, bins);
    // 保存专家 128 到 255在当前分片之前的命中数，决定本片从哪一行接着写。
    StoreAlign(counts + maxExperts + 128, bank1, bins);
    // 保存专家 256 到 383在当前分片之前的命中数，决定本片从哪一行接着写。
    StoreAlign(counts + maxExperts + 256, bank2, bins);
    for (uint32_t start = first; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        // 最后一轮可能不足一整组，只允许剩余的有效编号参加统计。
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        // 一次读入一组专家编号，后面按编号同时给多个专家计数。
        LoadAlign(values, ids + start);
        // 用编号高位判断它属于哪一组专家，屏蔽值也会被排除。
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        // 取出组内编号，以它作为该专家的计数位置。
        And(keys, values, low, words);
        // 分别统计专家 0 到 127在这些编号里各出现了几次。
        CountBank(bank0, bank, keys, 0, words);
        // 分别统计专家 128 到 255在这些编号里各出现了几次。
        CountBank(bank1, bank, keys, 1, words);
        // 分别统计专家 256 到 383在这些编号里各出现了几次。
        CountBank(bank2, bank, keys, 2, words);
    }
    // 保存专家 0 到 127在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts, bank0, bins);
    // 保存专家 128 到 255在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 128, bank1, bins);
    // 保存专家 256 到 383在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 256, bank2, bins);
}

// 统计分片内每个专家的命中次数，为大批量路由的前缀扫描准备输入。
__simd_vf__ inline void RouteCounts(__ubuf__ uint32_t* ids, __ubuf__ uint16_t* counts, uint32_t experts, uint32_t slots,
                                    uint32_t first)
{
    using namespace AscendC::Reg;
    // 每组包含 128 个专家，确保这 128 个计数位置都会参与统计。
    auto bins = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> bank0, bank1, bank2, bank3, bank4;
    // 清零专家 0 到 127的行数，避免沿用上一次的计数。
    Duplicate(bank0, uint16_t(0), bins);
    // 清零专家 128 到 255的行数，避免沿用上一次的计数。
    Duplicate(bank1, uint16_t(0), bins);
    // 清零专家 256 到 383的行数，避免沿用上一次的计数。
    Duplicate(bank2, uint16_t(0), bins);
    // 清零专家 384 到 511的行数，避免沿用上一次的计数。
    Duplicate(bank3, uint16_t(0), bins);
    // 清零专家 512 到 639的行数，避免沿用上一次的计数。
    Duplicate(bank4, uint16_t(0), bins);
    RegTensor<uint32_t> low;
    // 保留编号低七位，用来找它在每组 128 个专家里的位置。
    Duplicate(low, 127U);
    for (uint32_t start = 0; start < slots; start += 64) {
        uint32_t remaining = slots - start;
        // 最后一轮可能不足一整组，只允许剩余的有效编号参加统计。
        auto words = UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> values, bank, keys;
        // 一次读入一组专家编号，后面按编号同时给多个专家计数。
        LoadAlign(values, ids + start);
        // 用编号高位判断它属于哪一组专家，屏蔽值也会被排除。
        ShiftRights(bank, values, static_cast<int16_t>(7), words);
        // 取出组内编号，以它作为该专家的计数位置。
        And(keys, values, low, words);
        // 分别统计专家 0 到 127在这些编号里各出现了几次。
        CountBank(bank0, bank, keys, 0, words);
        // 分别统计专家 128 到 255在这些编号里各出现了几次。
        CountBank(bank1, bank, keys, 1, words);
        // 分别统计专家 256 到 383在这些编号里各出现了几次。
        CountBank(bank2, bank, keys, 2, words);
        if (experts == 640) {
            // 分别统计专家 384 到 511在这些编号里各出现了几次。
            CountBank(bank3, bank, keys, 3, words);
            // 分别统计专家 512 到 639在这些编号里各出现了几次。
            CountBank(bank4, bank, keys, 4, words);
        }
        // 在条带的第一个向量之前截取计数快照。
        if (start + 64 == first) {
            // 保存专家 0 到 127在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts, bank0, bins);
            // 保存专家 128 到 255在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 128, bank1, bins);
            // 保存专家 256 到 383在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 256, bank2, bins);
            // 保存专家 384 到 511在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 384, bank3, bins);
            // 保存专家 512 到 639在当前分片之前的命中数，决定本片从哪一行接着写。
            StoreAlign(counts + maxExperts + 512, bank4, bins);
        }
    }
    // 保存专家 0 到 127在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts, bank0, bins);
    // 保存专家 128 到 255在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 128, bank1, bins);
    // 保存专家 256 到 383在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 256, bank2, bins);
    // 保存专家 384 到 511在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 384, bank3, bins);
    // 保存专家 512 到 639在整个批次中的命中总数，决定各自占多少行。
    StoreAlign(counts + 512, bank4, bins);
}
#endif

// 把各组统计的行数依次加起来，算出每个专家的起止位置，再把每行的编号和比例放到对应位置。
__simt_vf__ __aicore__ LAUNCH_BOUND(384) inline void ScanMergedStripe(__gm__ int32_t* inverse, __gm__ int32_t* ends,
                                                                      __ubuf__ int32_t* starts,
                                                                      __ubuf__ uint16_t* counts, __gm__ int32_t* scales,
                                                                      __ubuf__ const int32_t* rowScales, __gm__ const int32_t* weights, int stripe,
                                                                      int slots)
{
    // 数清本组内每个线程负责的编号，分头统计同一批路由。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    // 用核编号确定本核从哪个路由位置开始，避免多核重复处理。
    const int block = Simt::GetBlockIdx();
    const int first = block * stripe;
    // 临时行号、12 组小计和当前片的编号要放入前 8 KiB，避开各核保存目标位置的区域。
    static_assert((384 + 12 + 12 + routeStripe) * sizeof(int32_t) <= mapOffset);
    auto* bins = starts + 384;
    auto* valid = bins + 12;
    auto* keys = valid + 12;
    if (tid < stripe) {
        // 本片末尾超出真实输入的部分按无效位置处理。
        const int id = first + tid < slots ? reinterpret_cast<__ubuf__ const int32_t*>(stripeIdsOffset)[tid] : -1;
        keys[tid] = static_cast<unsigned>(id) < 384 ? id : 384;
    }
    const int n = counts[tid];
    const int prior = block ? counts[maxExperts + tid] : 0;
    // 统计当前这组专家在本片之前收到的有效行，后面要据此排除被屏蔽的位置。
    const int validCount = Simt::WarpReduceAddSync(prior);
    int prefix = n;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
        const int prev = Simt::WarpShflUpSync(prefix, delta);
        if (lane >= delta) prefix += prev;
    }
    starts[tid] = prefix - n + prior;
    if (lane == 31) {
        bins[warp] = prefix;
        valid[warp] = validCount;
    }
    // 等各组写好自己的总数，再合并成覆盖全部专家的行边界。
    Simt::ThreadBarrier();
    int before = lane < 12 ? bins[lane] : 0;
    // 汇总各组在本片之前的有效行数，用它算出已有多少个位置被屏蔽。
    const int validBefore = Simt::WarpReduceAddSync(lane < 12 ? valid[lane] : 0);
#pragma unroll
    for (int delta = 1; delta < 12; delta *= 2) {
        // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    if (block == warp) {
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int earlier = Simt::WarpShflSync(before, warp ? warp - 1 : 0);
        const int end = (warp ? earlier : 0) + prefix;
        ends[tid] = end;
        // 先扣除本片之前命中的行数，才能让不同线程组算出同一个报文起点。
        const int peer = tid / 24;
        const int base = peer * 24;
        const int chunk = base / 32;
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int left = Simt::WarpShflSync(before, chunk ? chunk - 1 : 0);
        const int origin = (chunk ? left : 0) + starts[base] - (block ? counts[maxExperts + base] : 0);
        auto* header = scales + fieldsPerRow * origin + 32 * peer;
        const int column = tid - base;
        if (column < 8) header[column] = column == 7 ? origin : 0;
        header[column + 8] = end;
    }
    if (tid >= stripe * 4) return;
    // 同一专家收到多行时按原输入顺序摆放，被屏蔽的位置统一排在最后。
    const int i = tid / 4;
    const int key = keys[i];
    const int sublane = tid % 4;
    int ordinal = 0;
#pragma unroll
    for (int j = 0; j < routeStripe; j += 4) {
        ordinal += (j + sublane < i) && (keys[j + sublane] == key);
    }
    // 汇合四个线程找到的相同编号，算出当前输入在同一专家中的次序。
    ordinal += Simt::WarpShflDownSync(ordinal, 2);
    // 再合并相邻线程的计数，得到当前行在同一专家中的排位。
    ordinal += Simt::WarpShflDownSync(ordinal, 1);
    const int bin = key / 32;
    // 取前面几组专家的累计行数，转换成本组在整批中的起点。
    const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
    const int start = (bin ? earlier : 0) + (key == 384 ? first - validBefore : starts[key]);
    if (!sublane && first + i < slots) {
        const int row = start + ordinal;
        inverse[first + i] = row;
        starts[mapOffset / sizeof(int32_t) + i] = key == 384 ? slots : row;
        if (key < 384) {
            // 按相同的行序发送比例和路由权重，接收端无需再次按专家查找权重。
            const int field = fieldsPerRow * row + 32 * (key / 24 + 1);
            scales[field] = rowScales[(i / 8) * 8];
            if constexpr (jointMode) scales[field + 1] = weights[first + i];
        }
    }
}

// 合并各组统计的行数，记下每条输入选中的每个专家在排序后对应哪一行。
template <int stripe>
__simt_vf__ __aicore__ LAUNCH_BOUND(threads) inline void RouteLarge(__gm__ const int32_t* ids, __gm__ int32_t* inverse,
                                                                    __gm__ int32_t* ends, __ubuf__ int32_t* histogram,
                                                                    int experts, int slots, __ubuf__ uint16_t* counts)
{
    // 数清本组内每个线程负责的编号，分头统计同一批路由。
    const int tid = Simt::GetThreadIdx<0>();
    const int lane = tid % 32;
    const int warp = tid / 32;
    // 用核编号确定本核从哪个路由位置开始，避免多核重复处理。
    const int first = Simt::GetBlockIdx() * stripe;
    auto* keys = histogram + maxExperts + 1;
    const int aligned = first / 64 * 64;
    int earlierValid = 0;
    for (int e = tid; e < experts; e += threads) {
        const int earlier = aligned && first < slots ? counts[maxExperts + e] : 0;
        histogram[e] = counts[e] + earlier * stripeUnit;
        earlierValid += earlier;
    }
    if (!tid) histogram[experts] = first < slots ? aligned * stripeUnit : 0;
    // 等其他线程把计数表准备好，再开始往表里累加。
    Simt::ThreadBarrier();
    // 合计本组线程找到的有效行数，扣除它们后就知道有多少空位要放到末尾。
    const int validInWarp = Simt::WarpReduceAddSync(earlierValid);
    // 从本片之前的位置数里扣掉有效行，剩下的就是被屏蔽的数量。
    if (!lane && validInWarp) Simt::AtomicAdd(histogram + experts, -validInWarp * stripeUnit);
    const int j = aligned + tid;
    if (j < slots && j < first + stripe) {
        const int32_t id = ids[j];
        // 把被屏蔽的编号放在最后一个有效专家之后，以免占用正常输入的位置。
        const int key = id >= 0 && id < experts ? id : experts;
        if (j < first)
            // 补上分片起点前未满一整组的命中，避免两片把结果写到同一行。
            Simt::AtomicAdd(histogram + key, stripeUnit);
        else
            keys[j - first] = key;
    }
    // 等所有线程都数完，再把每个专家的行数换算成结束位置。
    Simt::ThreadBarrier();
    // 对每组 32 个专家分别求累计行数，保留高 16 位记录的前面分片的数量。
    constexpr int warps = threads / 32;
    auto* bins = keys + stripe;
    const int binCount = experts / 32;
    for (int bin = warp; bin < binCount; bin += warps) {
        const int e = bin * 32 + lane;
        const int value = histogram[e];
        int prefix = value & countMask;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
            const int prev = Simt::WarpShflUpSync(prefix, delta);
            if (lane >= delta) prefix += prev;
        }
        histogram[e] = (value & ~countMask) | prefix;
        if (lane == 31) bins[bin] = prefix;
    }
    // 等各组写好自己的总数，再合并成覆盖全部专家的行边界。
    Simt::ThreadBarrier();
    int before = lane < binCount ? bins[lane] : 0;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        // 向前取相邻线程的部分和，逐步算出排在本组之前的行数。
        const int prev = Simt::WarpShflUpSync(before, delta);
        if (lane >= delta) before += prev;
    }
    // 分摊各组结束行的写入工作，每个专家只由一个线程写入。
    for (int bin = Simt::GetBlockIdx() * warps + warp; bin < binCount; bin += blocks * warps) {
        const int e = bin * 32 + lane;
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        ends[e] = (bin ? earlier : 0) + (histogram[e] & countMask);
    }
    for (int i = warp; i < stripe && first + i < slots; i += warps) {
        const int key = keys[i];
        const int bin = key / 32;
        // 取前面几组专家的累计行数，转换成本组在整批中的起点。
        const int earlier = Simt::WarpShflSync(before, bin ? bin - 1 : 0);
        const int start = (bin ? earlier : 0) + (key % 32 ? histogram[key - 1] & countMask : 0);
        int count = 0;
        for (int j = lane; j < i; j += 32) count += keys[j] == key;
        // 把同一专家在本片中更早出现的次数加到起始行上，重复命中时仍按原顺序排列。
        const int row = start + Simt::WarpReduceAddSync(count) + histogram[key] / stripeUnit;
        if (lane == 0) {
            inverse[first + i] = row;
            histogram[mapOffset / sizeof(int32_t) + i] = key < experts ? row : slots;
        }
    }
}
}  // namespace liquid256
