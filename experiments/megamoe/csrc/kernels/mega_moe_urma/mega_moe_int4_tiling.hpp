#pragma once

#include <cstdint>
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"

// 主机 Plan 和编译后的入口共用这份参数表。所有地址均由 Plan 或调用方持有。
namespace MegaMoeUrma {
// 主机和设备共用参数布局。设备编译时用地址空间标记区分全局内存和片上内存。
#ifdef __NPU_DEVICE__
template <typename T> using Int4Ptr = __gm__ T*;
#else
template <typename T> using Int4Ptr = T*;
#endif

constexpr int kInt4GroupSize = 64;
constexpr int kInt4TopK = 8;
constexpr int kInt4MaxTokens = 512;
constexpr int kInt4TraceLanes = kAic + kLocalWorkers;

// 主机校验、对称区容量、设备寻址共用这两种模型规格。
struct Int4Shape {
    int hidden;
    int intermediate;
    int local;
    int standalone;
};
constexpr Int4Shape kInt4Case3{3840, 1280, 24, 16};
constexpr Int4Shape kInt4Case4{4096, 1536, 40, 80};

#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr Int4Shape Int4Model(int local)
{
    return local == kInt4Case3.local ? kInt4Case3 : kInt4Case4;
}

// 分发侧和主机调度必须使用相同的短批量上限，否则会等待另一侧没有发送的数据。
#ifdef __NPU_DEVICE__
__aicore__
#endif
constexpr int Int4StandaloneRows(int local)
{
    return local == kInt4Case3.local ? kInt4Case3.standalone : kInt4Case4.standalone;
}

struct Int4Workspace {
    Int4Ptr<int32_t> inverse;
    Int4Ptr<int32_t> ends;
    Int4Ptr<int8_t> packed;
    Int4Ptr<float> packedScale;
    Int4Ptr<int64_t> groups;
    Int4Ptr<int32_t> index;
    Int4Ptr<int32_t> expertIds;
    Int4Ptr<int32_t> completion;
    Int4Ptr<int8_t> rx;
    Int4Ptr<float> rxScale;
    Int4Ptr<int8_t> tx;
    Int4Ptr<float> txScale;
    Int4Ptr<int8_t> activation;
    Int4Ptr<float> activationScale;
    Int4Ptr<int32_t> dot;
};

struct Int4Arguments {
    Int4Workspace workspace;
    Int4Ptr<uint8_t> base;
    Int4Ptr<void> input;
    Int4Ptr<float> inputScale;
    Int4Ptr<int32_t> ids;
    Int4Ptr<float> weights;
    Int4Ptr<uint8_t> w1;
    Int4Ptr<uint8_t> params1;
    Int4Ptr<float> channels1;
    Int4Ptr<float> smooth1;
    Int4Ptr<uint8_t> w2;
    Int4Ptr<uint8_t> params2;
    Int4Ptr<float> channels2;
    Int4Ptr<float> smooth2;
    Int4Ptr<void> output;
    Int4Ptr<int32_t> stats;
    Int4Ptr<int64_t> trace;
    int rank;
    int bs;
    int capacity;
    int local;
    bool merged;
    bool splitReads;
    uint64_t ffts;
};
}  // namespace MegaMoeUrma
