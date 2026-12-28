#pragma once

// 把每个核开始工作、等待和结束的时间记下来，用来绘制流水图。关闭打点时这些记录操作会在编译时移除。
namespace liquid256 {
// 12 个负责激活的核各能暂存 15 行。专家没有输入或超过 180 行时，改用分批计算。
constexpr int streamMaxRows = 12 * 15;
}  // namespace liquid256

// 每个阶段的每个核各写一份记录，下一次运行会覆盖上一次的时间。
#ifdef DEEPEP_LIQUID_TRACE
#include <c_api/asc_simd.h>

#define LIQUID_TRACE_PARAM , __gm__ int64_t* trace
#define LIQUID_TRACE_HOST_PARAM , int64_t* trace
#define LIQUID_TRACE_ARG , trace
#define LIQUID_TRACE_SCOPE(stage, lane) liquid256::TraceSpan timer(trace, stage, lane)
#define LIQUID_TRACE_MARK(index) timer.mark(index)

// 只有需要细看每次搬运、计算和等待时，才额外传入保存这些时间的位置。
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
// 画图的脚本 int4_urma.py 也按相同大小分配空间。两种模型下，每个矩阵核最多要记录的任务数为
// ceil((65536 / 256 + 40) * 16 / 28)，也就是把所有任务分给 28 个核后向上取整。
#if defined(DEEPEP_LIQUID_TRACE_DETAIL) && defined(__DAV_C310_VEC__)
// 每个计算小组最多记录 390 次半块权重展开。另一个向量核分别记录 24 个专家的激活和回传量化。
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
    // 读出设备当前时钟并存到指定位置，供画图时还原先后顺序。
    asc_store_dev(address, asc_get_system_cycle());
}

// 将一次向量计算的起止时刻合并存放，减少写显存的次数。高位可以从这一阶段的完整时间还原。
__aicore__ inline void RecordIssue(__gm__ int64_t* address, int64_t begin)
{
    // 取提交结束时刻，与调用方传入的开始时刻配对。
    const uint64_t end = asc_get_system_cycle();
    // 开始和结束各存低 32 位，只写一次显存就能保存这一段时间。
    asc_store_dev(address, static_cast<int64_t>((end << 32) | static_cast<uint32_t>(begin)));
}

// 只让采样核等到向量计算真正结束。其他核继续搬运和计算，减少计时本身的影响。
__aicore__ inline void FinishVector()
{
    // 在已经排队的向量计算之后放一个完成标记。
    AscendC::SetFlag<AscendC::HardEvent::V_S>(6);
    // 等这个标记到达再读时钟，才能把实际运算时间也计入样本。
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(6);
}

// 记录标量等待搬运事件的起止时刻，用于分析写回数据可读前的等待。
__aicore__ inline void SampleFix(__gm__ int64_t* sample)
{
    // 在等待矩阵结果前读一次时钟，作为等待的起点。
    const int64_t begin = asc_get_system_cycle();
    // 等搬运单元确认矩阵结果已经可以读取。
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(7);
    // 记录刚刚可以继续工作的时刻，与起点相减就是等待时间。
    const int64_t end = asc_get_system_cycle();
    if (sample) {
        // 分开保存开始和结束，图上就能显示这段等待发生在哪里。
        asc_store_dev(sample, begin);
        // 在相邻位置记下结束时刻，减去前一项就得到等待时长。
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
        // 按阶段和核编号找到专属记录区，进入这一段代码时立即读时钟。
        : record(data + (static_cast<int>(stage) * lanes + lane) * words), start(asc_get_system_cycle())
    {
    }

    // 在阶段内部记录指定里程碑的设备时钟。
    __aicore__ inline void mark(int index)
    {
        // 在本阶段中途记录一次时间，便于区分搬运、等待和计算。
        asc_store_dev(record + index, asc_get_system_cycle());
    }

    // 退出作用域时成对写入开始与结束时刻，覆盖提前返回的路径。
    __aicore__ inline ~TraceSpan()
    {
        // 离开这段代码时先取结束时间，避免把写日志的时间也算进去。
        const int64_t end = asc_get_system_cycle();
        // 保存进入时读到的时钟，作为图中这一段的起点。
        asc_store_dev(record, start);
        // 紧接着存下结束时刻，便于计算这次任务的持续时间。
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
