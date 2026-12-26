// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_CONSTANTS_H
#define MEGA_MOE_CONSTANTS_H

#include <cstdint>
#include "mega_moe_shared_policy.hpp"

namespace MegaMoeImpl {

enum class MegaMoeActMode : uint8_t {
    SWIGLU = 0U,
    SITU = 1U,
    SWIGLU_STEP = 2U,
    SWIGLU_OAI = 3U,
};

enum class MegaMoeActSubMode : uint8_t {
    DEFAULT = 0U,
    LINEAR = 1U,
};

constexpr uint64_t M_VALUE = 0UL;
constexpr uint64_t N_VALUE = 1UL;
constexpr uint64_t K_VALUE = 2UL;
constexpr uint64_t IDX_A_OFFSET = 0UL;
constexpr uint64_t IDX_B_OFFSET = 1UL;
constexpr uint64_t IDX_A_SCALE_OFFSET = 2UL;
constexpr uint64_t IDX_B_SCALE_OFFSET = 3UL;
constexpr uint64_t IDX_C_OFFSET = 5UL;
constexpr uint64_t IDX_C_SCALE_OFFSET = 6UL;
constexpr uint64_t IDX_FLAG_OFFSET = 7UL;
constexpr uint64_t IDX_B2_OFFSET = 8UL;
constexpr uint64_t IDX_B2_SCALE_OFFSET = 9UL;
constexpr uint64_t IDX_Y2_OFFSET = 10UL;
constexpr uint64_t IDX_M_OFFSET = 11UL;
constexpr uint64_t IDX_GMM1_OFFSET = 12UL;
constexpr uint64_t IDX_GMM2_OFFSET = 13UL;

constexpr int32_t INT_CACHELINE = 16;
constexpr uint32_t RANK_SYNC_COUNTER_OFFSET_BYTES = 48U * 1024U;
constexpr uint32_t RANK_SYNC_COUNTER_SLOT_BYTES = 64U;
constexpr uint64_t INT32_PER_256B = 8U;
constexpr uint32_t BITS_PER_BYTE = 8U;
constexpr int32_t MXFP_DIVISOR_SIZE = 64;
constexpr int32_t MXFP_SCALE_GROUP_NUM = 32;
constexpr int32_t MXFP_MULTI_BASE_SIZE = 2;
constexpr int64_t ALIGN_32 = 32LL;
constexpr int64_t ALIGN_128 = 128LL;
constexpr int64_t ALIGN_256 = 256LL;
constexpr int64_t ALIGN_512 = 512LL;
constexpr uint32_t HCCL_MAX_RANK_SIZE = 1024U;
constexpr uint32_t DOUBLE_BUFFER = 2U;
constexpr uint32_t RANK_ID = 0U;
constexpr uint32_t TOKEN_ID = 1U;
constexpr uint32_t TOPK_INDEX = 2U;
constexpr uint32_t SYNC_EVENT_ID0 = 0;
constexpr uint32_t SYNC_EVENT_ID1 = 1;
constexpr uint32_t SYNC_EVENT_ID2 = 2;
constexpr uint32_t SYNC_EVENT_ID3 = 3;
constexpr uint32_t SYNC_EVENT_ID4 = 4;
constexpr uint32_t SYNC_EVENT_ID5 = 5;
constexpr int64_t GM_FLAG_POLL_BACKOFF_CYCLES = 200;
constexpr int64_t E5M2_QUANT = 3U;
constexpr int64_t E2M1_QUANT = 5U;
constexpr int64_t OVERFLOW_MODE_CTRL = 60U;
constexpr uint8_t COMBINE_NO_QUANT = 0;
constexpr uint8_t MXFP8_E4M3_COMM_QUANT = 4;
constexpr uint32_t META_INFO_SIZE = 8U;
constexpr uint8_t GROUPED_MATMUL_MODE_GENERAL = 0U;
constexpr uint8_t GROUPED_MATMUL_MODE_A8W4 = 1U;
constexpr uint8_t GROUPED_MATMUL_MODE_A8W8_NZ = 2U;
// a4w4 混合场景：GMM1 走 generic a4w4，GMM2 走 A8W4。
constexpr uint8_t GROUPED_MATMUL_MODE_A4W4 = 3U;

constexpr uint32_t L1_TILE_M_256 = 256U;
constexpr uint32_t L1_TILE_M_128 = 128U;
constexpr uint32_t L1_TILE_N = 256U;
constexpr uint32_t L0_TILE_K = 128U;
constexpr uint32_t ACTIVATION_N_HALF = 2U;
// 路由 W4A8 GMM1：逻辑 gate/up 各 128 列，物理 GEMM 仍为 N256。
constexpr uint32_t GMM1_FUSED_TILE_N = L1_TILE_N / ACTIVATION_N_HALF;
constexpr uint32_t W4A8_SMALL_BATCH_MAX_TOKENS = MegaMoeImpl::SHARED_DECODE_MAX_BS;

// Dispatch metadata differs between the legacy and optimized wire formats.
constexpr uint32_t WEIGHT_INDEX = 3U;
constexpr uint8_t GROUPED_MATMUL_MODE_A4W4_NZ = 4U;
}  // namespace MegaMoeImpl

namespace MegaMoeOptimizedImpl {
// Explicit declarations keep the wire constants unambiguous next to AscendC.
using MegaMoeImpl::ACTIVATION_N_HALF;
using MegaMoeImpl::ALIGN_128;
using MegaMoeImpl::ALIGN_256;
using MegaMoeImpl::ALIGN_32;
using MegaMoeImpl::ALIGN_512;
using MegaMoeImpl::BITS_PER_BYTE;
using MegaMoeImpl::COMBINE_NO_QUANT;
using MegaMoeImpl::DOUBLE_BUFFER;
using MegaMoeImpl::E2M1_QUANT;
using MegaMoeImpl::E5M2_QUANT;
using MegaMoeImpl::GM_FLAG_POLL_BACKOFF_CYCLES;
using MegaMoeImpl::GMM1_FUSED_TILE_N;
using MegaMoeImpl::GROUPED_MATMUL_MODE_A4W4;
using MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4;
using MegaMoeImpl::GROUPED_MATMUL_MODE_A8W8_NZ;
using MegaMoeImpl::GROUPED_MATMUL_MODE_GENERAL;
using MegaMoeImpl::HCCL_MAX_RANK_SIZE;
using MegaMoeImpl::IDX_A_OFFSET;
using MegaMoeImpl::IDX_A_SCALE_OFFSET;
using MegaMoeImpl::IDX_B2_OFFSET;
using MegaMoeImpl::IDX_B2_SCALE_OFFSET;
using MegaMoeImpl::IDX_B_OFFSET;
using MegaMoeImpl::IDX_B_SCALE_OFFSET;
using MegaMoeImpl::IDX_C_OFFSET;
using MegaMoeImpl::IDX_C_SCALE_OFFSET;
using MegaMoeImpl::IDX_FLAG_OFFSET;
using MegaMoeImpl::IDX_GMM1_OFFSET;
using MegaMoeImpl::IDX_GMM2_OFFSET;
using MegaMoeImpl::IDX_M_OFFSET;
using MegaMoeImpl::IDX_Y2_OFFSET;
using MegaMoeImpl::INT32_PER_256B;
using MegaMoeImpl::INT_CACHELINE;
using MegaMoeImpl::K_VALUE;
using MegaMoeImpl::L0_TILE_K;
using MegaMoeImpl::L1_TILE_M_128;
using MegaMoeImpl::L1_TILE_M_256;
using MegaMoeImpl::L1_TILE_N;
using MegaMoeImpl::M_VALUE;
using MegaMoeImpl::MegaMoeActMode;
using MegaMoeImpl::MegaMoeActSubMode;
using MegaMoeImpl::META_INFO_SIZE;
using MegaMoeImpl::MXFP8_E4M3_COMM_QUANT;
using MegaMoeImpl::MXFP_DIVISOR_SIZE;
using MegaMoeImpl::MXFP_MULTI_BASE_SIZE;
using MegaMoeImpl::MXFP_SCALE_GROUP_NUM;
using MegaMoeImpl::N_VALUE;
using MegaMoeImpl::OVERFLOW_MODE_CTRL;
using MegaMoeImpl::RANK_ID;
using MegaMoeImpl::RANK_SYNC_COUNTER_OFFSET_BYTES;
using MegaMoeImpl::RANK_SYNC_COUNTER_SLOT_BYTES;
using MegaMoeImpl::SYNC_EVENT_ID0;
using MegaMoeImpl::SYNC_EVENT_ID1;
using MegaMoeImpl::SYNC_EVENT_ID2;
using MegaMoeImpl::SYNC_EVENT_ID3;
using MegaMoeImpl::SYNC_EVENT_ID4;
using MegaMoeImpl::SYNC_EVENT_ID5;
using MegaMoeImpl::TOKEN_ID;
using MegaMoeImpl::TOPK_INDEX;
using MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;

constexpr uint32_t WEIGHT_INDEX = 7U;
// Post-quant A8W4 Wave 覆盖 decode 侧的完整 BS 范围，等长调用仍保留原快路径.
constexpr uint32_t W4A8_WAVE_MAX_TOKENS = 1024U;
constexpr uint32_t W4A8_GMM2_LAG_MIN_TOKENS = 257U;
// 覆盖接口允许的全部BS；保留导出名供Python/本地计算选权重，不再以4096切换planar。
// 这是输入上限，不替代各shape的GM/SHMEM/UB容量检查。
constexpr uint32_t W4A8_PAIRED_GATE_UP_MAX_TOKENS = 65536U;
}  // namespace MegaMoeOptimizedImpl

#endif  // MEGA_MOE_CONSTANTS_H
