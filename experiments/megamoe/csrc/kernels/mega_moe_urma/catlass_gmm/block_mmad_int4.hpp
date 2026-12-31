#pragma once

#include "kernels/mega_moe_urma/common/mega_moe_int4_compute_contract.hpp"

namespace MegaMoeInt4::gmm {
#ifdef __DAV_C310_CUBE__
// 按行块和 K 分段将量化激活预取到 L1。
__aicore__ inline void LoadActivation(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence)
{
    const uint32_t slot = sequence % actBanks;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + slot) * tileBytes);
    // 等矩阵核取完旧输入，才用同一块一级缓存装新输入。
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
    // 设置输入行在一级缓存中的间距，让不同小块落到正确位置。
    asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
    // 从显存取输入的同时改成矩阵核需要的分块顺序，省去单独重排。
    asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, m, tile, 0, false);
    // 输入转成矩阵核需要的排列后，通知下一步可以取走。
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
}

// 把沿输入方向的 256 个数拆成两次各 128 个的乘法。中途保留 32 位整数和，最后一次乘完再写出。
template <bool single>
__aicore__ inline void Consume(uint32_t k, uint32_t m, uint32_t sequence, uint32_t group, __gm__ int64_t* sample = nullptr)
{
    const uint32_t slot = sequence % stages;
    const uint32_t activation = sequence % actBanks;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>((stages + activation) * tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    // 等这一块激活完整地搬入一级缓存，才能送进乘法单元。
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(activation);
    for (uint32_t part = 0; part < 2; ++part) {
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        // 等上一次乘法用完这块内部存储，避免下一次搬运覆盖它。
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        // 把这半块输入送到矩阵乘法的左侧，行数由本专家实际收到的输入决定。
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        // 为当前半块选择通知编号，确保等待方拿到的是同一块权重。
        const uint32_t ready = single ? PeerFlag(0, part * 2 * stages + slot) : PeerFlag(part, slot);
        // 只等本次要算的半块权重，另一半还可以继续展开。
        asc_sync_intra_wait(PIPE_MTE1, ready);
        // 把对应的半块权重送到矩阵乘法的右侧。
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        // 两半都取走后，通知准备权重的核可以覆盖这个位置。
        if (!single || part == 1) asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(single ? 0 : part, emptyFlag + slot));
        // 让乘法单元在左右两份数据都准备好之后收到通知。
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        // 等左右两侧的数据都到齐，再开始本次矩阵乘。
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        // 只有最后一段乘完才能把整块结果转回按行排列的格式并写出。
        const bool finalProduct = (group + 1) * tile == k && part == 1;
        const auto flag = finalProduct ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
#ifdef DEEPEP_LIQUID_TRACE_DETAIL
        if (sample && sequence == 0 && part == 0) {
            // 确认第一个 MTE1 -> M 依赖关系，每个 Cube 仅确认一次。
            // 在矩阵单元上设置时间观察点，区分指令提交与实际开始执行。
            AscendC::SetFlag<AscendC::HardEvent::M_S>(1);
            // 打点时确认矩阵单元已通过第一次等待，区分等数据和实际计算。
            AscendC::WaitFlag<AscendC::HardEvent::M_S>(1);
            // 记录矩阵核真正拿到第一批输入的时刻，便于定位开头的等待。
            asc_store_dev(sample, asc_get_system_cycle());
        }
#endif
        // 每次沿输入方向算 128 个数的乘积和，第一段清零，后续各段接着累加。
        asc_mmad(acc, left, right, m, 128, tile, flag, true, false, group == 0 && part == 0);
        // 本次乘法用完左右两块输入后，可以搬入下一对数据。
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
    }
    // 矩阵核已取完这块激活，一级缓存中对应位置可以重新填充。
    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(activation);
}
#endif
}  // namespace MegaMoeInt4::gmm
