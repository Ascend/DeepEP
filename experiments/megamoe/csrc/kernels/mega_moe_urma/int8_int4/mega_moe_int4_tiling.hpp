#pragma once

#include <cstdint>

// 主机 Plan 和编译后的入口共用这份参数表。所有地址均由 Plan 或调用方持有。
namespace MegaMoeUrma {
struct Int4Workspace {
    int32_t* inverse;
    int32_t* ends;
    int8_t* packed;
    float* packedScale;
    int64_t* groups;
    int32_t* index;
    int32_t* expertIds;
    int32_t* completion;
    int8_t* rx;
    float* rxScale;
    int8_t* tx;
    float* txScale;
    int8_t* activation;
    float* activationScale;
    int32_t* dot;
};

struct Int4Arguments {
    Int4Workspace workspace;
    uint8_t* base;
    void* input;
    float* inputScale;
    int32_t* ids;
    float* weights;
    uint8_t* w1;
    uint8_t* params1;
    float* channels1;
    float* smooth1;
    uint8_t* w2;
    uint8_t* params2;
    float* channels2;
    float* smooth2;
    void* output;
    int32_t* stats;
    int64_t* trace;
    int rank;
    int bs;
    int capacity;
    int local;
    bool merged;
};
}  // namespace MegaMoeUrma
