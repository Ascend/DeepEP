#pragma once

// Optional instrumentation shared by the LiquidQuant and exchange kernels.
// In the normal build every trace macro expands to nothing, preserving the
// production launch ABI and avoiding device clock reads.
namespace liquid256 {
// Twelve activation lanes can each retain 15 rows and both channel
// vectors in UB. Larger or empty experts use the multi-tile schedule.
constexpr int streamMaxRows = 12 * 15;
}  // namespace liquid256

// The normal JIT has neither an extra launch argument nor any clock reads.
// A trace stores the last replay only. One writer per (stage, logical lane).
#ifdef DEEPEP_LIQUID_TRACE
#include <c_api/asc_simd.h>

#define LIQUID_TRACE_PARAM , __gm__ int64_t* trace
#define LIQUID_TRACE_HOST_PARAM , int64_t* trace
#define LIQUID_TRACE_ARG , trace
#define LIQUID_TRACE_SCOPE(stage, lane) liquid256::TraceSpan timer(trace, stage, lane)
#define LIQUID_TRACE_MARK(index) timer.mark(index)

// Extra storage is only present in the extended trace ABI.
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
#define LIQUID_SAMPLE_PARAM , __gm__ int64_t* sample = nullptr
#define LIQUID_PROBE_PARAM , bool probe = false
#define LIQUID_SAMPLE_ARG(address) , address
#else
#define LIQUID_SAMPLE_PARAM
#define LIQUID_PROBE_PARAM
#define LIQUID_SAMPLE_ARG(address)
#endif

namespace liquid256 {
enum class TraceStage {
    Route,
    InputQuant,
    Pack,
    Dispatch,
    Map,
    Gather,
    Gmm1,
    ActivationQuant,
    Gmm2,
    ReturnQuant,
    Return,
    Combine
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
// Keep in sync with int4_urma.py. The AIC task count is bounded by
// ceil((65536 / 256 + 40) * 16 / 28) for the two supported EP16 shapes.
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
// Per block: AIV0 issues at most 390 K128 halves. AIV1 processes
// at most 15 activation rows and 180 return rows for each of 24 experts.
constexpr int detailStride = 5824;
constexpr int activationOffset = 512;
constexpr int activationWords = 24;
constexpr int returnOffset = 1152;
constexpr int returnWords = 192;
constexpr int tailOffset = 5760;
constexpr int tailWords = 8;
static_assert(400 + 390 / 10 < activationOffset);
static_assert(activationWords >= 4 + streamMaxRows / 12 + 1 && returnWords >= 4 + streamMaxRows + 1 &&
              tailWords >= 4 + 3 + 1);
static_assert(28 * detailStride <= 12 * 84 * 192);
static_assert(activationOffset + 24 * activationWords <= returnOffset);
static_assert(returnOffset + 24 * returnWords <= tailOffset);
static_assert(tailOffset + 2 * tailWords <= detailStride);

// 在阶段时间表之后定位指定核的细粒度打点区。
__aicore__ inline __gm__ int64_t* Detail(__gm__ int64_t* trace, int block)
{
    return trace + 12 * 84 * 192 + detailStride * block;
}

// 将当前设备时钟写入指定打点槽。
__aicore__ inline void Tick(__gm__ int64_t* address)
{
    asc_store_dev(address, asc_get_system_cycle());
}

// The enclosing span supplies the high bits. Store both VF issue
// timestamps in a single GM write, including a possible 32-bit wrap.
// 将一次向量指令提交的起止时钟低位合并写出，减少打点对流水的扰动。
__aicore__ inline void RecordIssue(__gm__ int64_t* address, int64_t begin)
{
    const uint64_t end = asc_get_system_cycle();
    asc_store_dev(address, static_cast<int64_t>((end << 32) | static_cast<uint32_t>(begin)));
}

// Use a single producer per expert for a fenced observation. The other
// lanes retain their ordinary asynchronous dependencies.
// 在采样核上等待向量指令完成，使结束时间包含实际执行而非仅提交。
__aicore__ inline void FinishVector()
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(6);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(6);
}

// 记录标量等待搬运事件的起止时刻，用于分析写回数据可读前的等待。
__aicore__ inline void SampleFix(__gm__ int64_t* sample)
{
    const int64_t begin = asc_get_system_cycle();
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
    const int64_t end = asc_get_system_cycle();
    if (sample) {
        asc_store_dev(sample, begin);
        asc_store_dev(sample + 1, end);
    }
}
#endif

struct TraceSpan {
    static constexpr int lanes = 84;
    static constexpr int words = 192;
    __gm__ int64_t* record;
    int64_t start;

    // 选定当前阶段和核的记录区，保存进入作用域时的设备时钟。
    __aicore__ inline TraceSpan(__gm__ int64_t* data, TraceStage stage, int lane)
        : record(data + (static_cast<int>(stage) * lanes + lane) * words), start(asc_get_system_cycle())
    {
    }

    // 在阶段内部记录指定里程碑的设备时钟。
    __aicore__ inline void mark(int index)
    {
        asc_store_dev(record + index, asc_get_system_cycle());
    }

    // 退出作用域时成对写入开始与结束时刻，覆盖提前返回的路径。
    __aicore__ inline ~TraceSpan()
    {
        const int64_t end = asc_get_system_cycle();
        asc_store_dev(record, start);
        asc_store_dev(record + 1, end);
    }
};
#endif
}  // namespace liquid256
#else
#define LIQUID_SAMPLE_PARAM
#define LIQUID_PROBE_PARAM
#define LIQUID_SAMPLE_ARG(address)
#define LIQUID_TRACE_PARAM
#define LIQUID_TRACE_HOST_PARAM
#define LIQUID_TRACE_ARG
#define LIQUID_TRACE_SCOPE(stage, lane)
#define LIQUID_TRACE_MARK(index)
#endif
