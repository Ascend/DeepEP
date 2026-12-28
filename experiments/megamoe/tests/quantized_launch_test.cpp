// Exercise the production C++ launch adapter with host memory and recording C symbols.
#include <array>
#include <cassert>
#include <type_traits>
#include <utility>

#include "quantized_launch.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_constants_quant.hpp"

using namespace deepep::megamoe;

namespace {

// A common driver must not change the dispatch metadata or the decode handshake.
static_assert(MegaMoeImpl::WEIGHT_INDEX == 3);
static_assert(MegaMoeOptimizedImpl::WEIGHT_INDEX == 7);
static_assert(MegaMoeImpl::SelectSharedExpertPolicy(true, 1, 256).decode);
static_assert(MegaMoeImpl::SelectSharedExpertPolicy(true, 1, 257).routeAiv1Only);
using MegaMoeOptimizedImpl::InputPreparationMode;
using MegaMoeOptimizedImpl::SelectInputPreparationMode;
static_assert(SelectInputPreparationMode(true, 1, 256) == InputPreparationMode::CountEpoch);
static_assert(SelectInputPreparationMode(true, 1, 257) == InputPreparationMode::Aiv1RouteOverlap);
static_assert(SelectInputPreparationMode(true, 0, 257) == InputPreparationMode::AllAivRankBarrier);
static_assert(SelectInputPreparationMode(false, 0, 256) == InputPreparationMode::AllAivRankBarrier);

// Use brace initialization, including references, exactly as Plan::forward does.
template <typename Request, typename... Args>
auto Accepts(int) -> decltype(Request{std::declval<Args>()...}, std::true_type{});
template <typename Request, typename... Args>
auto Accepts(...) -> std::false_type;

template <typename Request, typename... Args>
constexpr bool accepts = decltype(Accepts<Request, Args...>(0))::value;

using Legacy = const MegaMoeTilingData&;
using Optimized = const MegaMoeOptimizedTilingData&;
static_assert(accepts<LegacyLaunch, Legacy, SharedWeightType>);
static_assert(!accepts<LegacyLaunch, Legacy, bool>);
static_assert(!accepts<LegacyLaunch, Legacy, ComputeMode>);
static_assert(!accepts<LegacyLaunch, Optimized, SharedWeightType>);
static_assert(accepts<OptimizedLaunch, Optimized, ComputeMode, uint8_t*, uint8_t*>);
static_assert(!accepts<OptimizedLaunch, Optimized, bool, uint8_t*, uint8_t*>);
static_assert(!accepts<OptimizedLaunch, Optimized, SharedWeightType, uint8_t*, uint8_t*>);
static_assert(!accepts<OptimizedLaunch, Legacy, ComputeMode, uint8_t*, uint8_t*>);

struct Recording {
    unsigned legacy_count = 0;
    unsigned optimized_count = 0;
    const uint8_t* tiling = nullptr;
    bool fp8 = false;
    bool replay = false;
    uint8_t* packed = nullptr;
    uint8_t* packed_sf = nullptr;
    std::array<uint8_t*, 17> pointers{};
};

Recording call;
uint8_t data[19];
constexpr uint64_t ffts = 0x100000002ULL;

}  // namespace

extern "C" void mega_moe_kernel_do(uint32_t blocks, uint32_t ub, void* stream, bool w4, uint8_t* context, uint8_t* x,
                                   uint8_t* xs, uint8_t* ids, uint8_t* weights, uint8_t* w1, uint8_t* w2, uint8_t* s1,
                                   uint8_t* s2, uint8_t* sw1, uint8_t* sw2, uint8_t* ss1, uint8_t* ss2, uint8_t* y,
                                   uint8_t* counts, uint8_t* workspace, uint8_t* timer, const uint8_t* tiling,
                                   uint64_t addr, bool fp8)
{
    assert(blocks == 32 && ub == 256 * 1024 && stream == data && w4 && addr == ffts);
    call.pointers = {context, x, xs, ids, weights, w1, w2, s1, s2, sw1, sw2, ss1, ss2, y, counts, workspace, timer};
    ++call.legacy_count;
    call.tiling = tiling;
    call.fp8 = fp8;
}

extern "C" void mega_moe_optimized_kernel_do(uint32_t blocks, uint32_t ub, void* stream, bool w4, uint8_t* context,
                                             uint8_t* x, uint8_t* xs, uint8_t* ids, uint8_t* weights, uint8_t* w1,
                                             uint8_t* w2, uint8_t* s1, uint8_t* s2, uint8_t* sw1, uint8_t* sw2,
                                             uint8_t* ss1, uint8_t* ss2, uint8_t* y, uint8_t* counts,
                                             uint8_t* workspace, uint8_t* timer, const uint8_t* tiling, uint64_t addr,
                                             bool replay, uint8_t* packed, uint8_t* packed_sf)
{
    assert(blocks == 32 && ub == 256 * 1024 && stream == data && w4 && addr == ffts);
    call.pointers = {context, x, xs, ids, weights, w1, w2, s1, s2, sw1, sw2, ss1, ss2, y, counts, workspace, timer};
    ++call.optimized_count;
    call.tiling = tiling;
    call.replay = replay;
    call.packed = packed;
    call.packed_sf = packed_sf;
}

int main()
{
    QuantizedInputs in{32,
                       256 * 1024,
                       data,
                       true,
                       data,
                       data + 1,
                       data + 2,
                       data + 3,
                       data + 4,
                       {data + 5, data + 6, data + 7, data + 8},
                       {data + 9, data + 10, data + 11, data + 12},
                       data + 13,
                       data + 14,
                       data + 15,
                       data + 16,
                       ffts};

    MegaMoeTilingData legacy{};
    legacy.sharedExpertNum = 1;
    LaunchQuantized(in, LegacyLaunch{legacy, SharedWeightType::FP8});
    assert(call.legacy_count == 1 && call.optimized_count == 0 && call.fp8);
    assert(call.tiling == reinterpret_cast<const uint8_t*>(&legacy));
    for (std::size_t i = 0; i < call.pointers.size(); ++i) assert(call.pointers[i] == data + i);

    MegaMoeOptimizedTilingData optimized{};
    optimized.sharedExpertNum = 1;
    LaunchQuantized(in, OptimizedLaunch{optimized, ComputeMode::Normal, nullptr, nullptr});
    assert(call.legacy_count == 1 && call.optimized_count == 1 && !call.replay);
    assert(call.tiling == reinterpret_cast<const uint8_t*>(&optimized));
    for (std::size_t i = 0; i < call.pointers.size(); ++i) assert(call.pointers[i] == data + i);

    LaunchQuantized(in, LegacyLaunch{legacy, SharedWeightType::FP4});
    assert(!call.fp8);
    in.shared = {};
    legacy.sharedExpertNum = 0;
    LaunchQuantized(in, LegacyLaunch{legacy, SharedWeightType::None});
    assert(call.legacy_count == 3 && !call.fp8 && !call.pointers[9]);

    optimized.sharedExpertNum = 0;
    LaunchQuantized(in, OptimizedLaunch{optimized, ComputeMode::Replay, nullptr, nullptr});
    assert(call.replay && !call.packed && !call.packed_sf);

    LaunchQuantized(in, OptimizedLaunch{optimized, ComputeMode::Normal, data + 17, data + 18});
    assert(!call.replay && call.packed == data + 17 && call.packed_sf == data + 18);

    int64_t table[4 * 3]{};
    in.routed = WeightAddresses::FromTable(table, 3);
    auto local = optimized;
    local.isPerExpertWeightTensor = true;
    LaunchQuantized(in, OptimizedLaunch{local, ComputeMode::Normal, nullptr, nullptr});
    for (int i = 0; i < 4; ++i) assert(call.pointers[5 + i] == reinterpret_cast<uint8_t*>(table + i * 3));
    assert(call.tiling == reinterpret_cast<const uint8_t*>(&local) && !optimized.isPerExpertWeightTensor);
}
