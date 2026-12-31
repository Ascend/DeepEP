#pragma once

#include "kernels/mega_moe_urma/mega_moe_int4_tiling.hpp"
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include <simt_api/device_functions.h>
#include "kernels/mega_moe_urma/common/mega_moe_int4_timer.hpp"

// 量化就是把一行浮点数压成一组小整数，并记下一个比例。把整数乘回这个比例，就能近似还原原来的数值。
// 矩阵乘的每个结果都是把两组数一一相乘再相加得到的，下文称为点积。
// 这里负责压缩输入和两层计算的输出，矩阵核只需要处理整数。
// 独立算子和融合算子共用这些步骤，保证两种执行方式在相同的位置舍入。
namespace MegaMoeInt4 {
using namespace AscendC;

constexpr int groupsPerTile = 256 / MegaMoeUrma::kInt4GroupSize;
constexpr int threads = 256;
constexpr int blocks = MegaMoeUrma::kLocalWorkers;
constexpr int maxSlots = MegaMoeUrma::kInt4MaxTokens * MegaMoeUrma::kInt4TopK;
// 归并区按 8 个路由比例和一组路由权重各留 32 字节。
constexpr int metaBytes = 9 * 32;
constexpr int case3Width = MegaMoeUrma::kInt4Case3.hidden;
constexpr int case3Local = MegaMoeUrma::kInt4Case3.local;
constexpr int case3Experts = case3Local * MegaMoeUrma::kWorld;
// 短包到第 10 行切换为按专家分核，超过 10 行后压缩片上专家编号。
constexpr int ownerBatch = 10;
constexpr int wideMapLimit = 10;
constexpr int firstReadExpert = 6;
constexpr int firstRowsPerSource = 84;
// 路由记录的低 16 位保存结果要回到哪张卡、哪一行。
constexpr int routeBits = 16;
constexpr int routeMask = (1 << routeBits) - 1;
// 两层使用同一写回方式。模式 0 写回 INT32，1 用 Fixpipe 缩放，2 还会提前加权和确认回传。
constexpr bool useFixpipe = DEEPEP_EP16_FIXPIPE_MODE != 0;
constexpr bool jointMode = DEEPEP_EP16_FIXPIPE_MODE == 2;
constexpr int fieldsPerRow = jointMode ? 2 : 1;
constexpr int maxRoutes = 1 << routeBits;

enum Stage { Activation, Return };
}  // namespace MegaMoeInt4

// 第一层（FC1）算出两组数，用其中一组控制另一组保留多少，这一步叫 SwiGLU。第二层（FC2）把结果变回输入的宽度。
// 一次只算矩阵中的一小块。向量核（AIV）在核内临时空间（UB）整理数据，再通过一级缓存（L1）把权重交给矩阵核（AIC）。
// 每个计算小组有一个矩阵核和两个向量核。矩阵核负责算两层矩阵乘。
// 第一个向量核把压缩的权重展开，第二个向量核取输入、算两层之间的中间结果，再把最终结果发回去。
// 每块存储空间都有可写和可读的通知，谁要用这块空间谁再等，其他核可以继续工作。
namespace MegaMoeInt4::gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = groupsPerTile * tile * 2;
// 每次读取半个权重块，每个通道对应两组 G64 参数。
struct WeightLayout {
    static constexpr uint32_t paramBytes = metaBytes / 2;
    static constexpr uint32_t inputBytes = packedBytes + paramBytes;
};

// 融合计算时由一个向量核准备前后两半权重，独立计算时由两个核各准备一半。
template <uint32_t banks, bool single>
constexpr uint32_t inputBanks = single ? 4 : banks;
template <uint32_t banks, bool single>
constexpr uint32_t outputBanks = single ? 3 : banks;
// 权重多预留一块位置，这样即使激活晚到一点，准备权重的核也能继续工作。
constexpr uint32_t stages = 5;
// 预取激活继续使用双缓冲。最后一个 64 KiB 区域留给按列打包的缩放系数。
constexpr uint32_t actBanks = (useFixpipe ? 7 : 8) - stages;
constexpr uint32_t emptyFlag = stages;
// 按行分四批计算。某张卡首批行数过多时，优先只发第一个专家。
constexpr int parts = 4;
// case3 每卡累计的路由行数。满 12 个行块才尝试固定切分，满 8 块才对齐热点专家。
constexpr int balancedWaveRows = 12 * tile;
constexpr int hotWaveRows = 8 * tile;
// 尾批至少留出 3 块，才值得增加一次回传通知。
constexpr int minTailRows = 3 * tile;
constexpr int headDivisor = 8;
// 超过均分行数两倍时，缩小第一批，让最早几行尽快送到。
constexpr int headLoadDivisor = 16 * headDivisor / 2;
// 确定第一段之后的发送边界。分布均匀时，前八个专家够第一层计算 80 个输出列块。
__aicore__ inline int MiddleExperts(int experts)
{
    return experts == 24 ? 8 : experts / 4 + 1;
}

// 选择下一段要发到哪个专家，让后面的第一层计算按需等数据。
__aicore__ inline int SecondExperts(int experts)
{
    return experts == 24 ? 14 : 21;
}

// 0 到 7 表示送给矩阵核的输入已经就绪，8 到 14 用于反向通知向量核读取结果。
constexpr int headFlag = 0;
constexpr int gatherFlag = headFlag + 1;
constexpr int activationFlag = gatherFlag + 3;
constexpr int sendFlag = activationFlag + parts;
constexpr int upFlag = 8;
constexpr int downFlag = upFlag + parts;
constexpr int sharedWave = parts - 2;
static_assert(activationFlag + parts <= upFlag && downFlag + parts <= 16);

struct Boundary {
    int expert;
    int row;
};

// 用实际收到的行数划分四批，切点落在现有矩阵块边界上，避免为同一块再次展开权重。
// 即使一批恰好没有输入，也要发出完成通知。
__aicore__ inline Boundary WaveEnd(__gm__ int64_t* ends, int experts, int wave)
{
    const int rows = ends[experts - 1];
    if (wave == parts - 1) return {experts, rows};
    // 如果前八个专家占总行数的三分之一到八分之三，按 8、6、5、5 个专家分批。
    // 让第一批多算一会儿，给第二批输入的搬运留出时间。
    if (experts == 24 && rows >= balancedWaveRows && ends[7] * 3 >= rows && ends[7] * 8 <= rows * 3) {
        constexpr int boundaries[] = {8, 14, 19};
        const int count = boundaries[wave];
        return {count, static_cast<int>(ends[count - 1])};
    }
    const int target = ((wave + 1) * rows + parts - 1) / parts;
    int e = 0;
    while (e + 1 < experts && ends[e] < target) ++e;
    const int begin = e ? ends[e - 1] : 0;
    // 第一个专家太忙时，把不足一整块的行放在最前面，后续各批就可以整块处理。
    int aligned = begin + (target - begin + tile - 1) / tile * tile;
    if (experts == 24 && rows >= hotWaveRows && e == 0 && ends[0] * 3 >= rows)
        aligned = ends[0] - (ends[0] - target) / tile * tile;
    if (aligned >= ends[e]) return {e + 1, static_cast<int>(ends[e])};
    return {e, aligned};
}

constexpr int singleExpertStreamDisabled = 1 << 30;

// 根据本卡每个专家收到的行数，判断能否逐专家穿插执行两层计算。
// 同一张卡上的矩阵核、向量核和回传任务都要得出相同结论，其他卡可以按自己的行数选择。
__aicore__ inline bool ExpertStream(__gm__ int64_t* ends, int experts, int merged)
{
    if (!merged || experts != 24 || ends[24] != ends[2]) return false;
    // 每个专家都要有输入，且它分给每个核的那部分都要能放进片上空间。
    bool fits = true;
    int previous = 0;
#pragma unroll 4
    for (int e = 0; e < 24; ++e) {
        const int next = ends[e];
        fits &= static_cast<uint32_t>(next - previous - 1) < streamMaxRows;
        previous = next;
    }
    return fits;
}

constexpr int streamLead = 4;
constexpr int streamExperts = case3Local;
// 如果最后一批两侧都有足够多的行，就在已有块边界处分开，先发已经算好的那部分。
__aicore__ inline int TailFrontier(__gm__ int64_t* ends, int experts, int begin, bool merged)
{
    const int rows = ends[experts - 1];
    if (!merged || experts != 24 || rows - begin < minTailRows || begin >= ends[18] || ends[0] * 3 < rows) return 0;
    const int target = begin + (rows - begin) * 43 / 100;
    int first = begin;
    for (int e = 0; e < experts; ++e) {
        const int end = ends[e];
        if (end <= begin) continue;
        if (end > target) {
            const int point = first + (target - first + tile - 1) / tile * tile;
            const int cut = point < end ? point : end;
            return cut < rows && cut > begin ? cut : 0;
        }
        first = end;
    }
    return 0;
}

// 从表里读出首批能送进第一层的行数。某个专家收到的行太多时，先算其中一部分。
__aicore__ inline int HeadRows(__gm__ int64_t* ends, int experts)
{
    // 建表时已经把本卡先准备好的输入计入首批。
    const int rows = ends[experts] & ~singleExpertStreamDisabled;
    // 第一位专家数据很多时，先用各卡已经送到的行算最多六个行块，再等剩余行。
    const int limit = experts == 24 && rows <= ends[0] ? 6 * static_cast<int>(tile) : 768;
    return rows < limit ? rows : limit;
}

static_assert((stages + actBanks) * tileBytes <= 512 * 1024);

static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// 用编号区分两半权重何时写好、整块空间何时能重用。
// 单核展开时，0 到 4 和 10 到 14 分别标记前后两半，5 到 9 表示矩阵核已用完这一整块。
__aicore__ inline uint32_t PeerFlag(uint32_t producer, uint32_t id)
{
    return (producer << 4) | id;
}
}  // namespace MegaMoeInt4::gmm
