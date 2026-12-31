#pragma once

#include "forward.hpp"
#include "kernels/mega_moe_urma/mega_moe_int4_tiling.hpp"
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace deepep::megamoe {
// 每个 Plan 持有最大批量的中间张量。执行图会记住这些地址，切换 BS 只改变有效行数。
struct Int4Plan {
    MegaMoeUrma::Int4Workspace workspace{};
    std::vector<torch::Tensor> buffers;
    MegaMoeUrma::Int4Shape model;
    int rank;
    bool split_reads;

    // 收发、激活和点积同时在流水中使用，各自保留独立的对齐地址。
    Int4Plan(const torch::Tensor& example, int64_t capacity, int64_t local, int64_t intermediate)
        : model(MegaMoeUrma::Int4Model(local))
    {
        rank = aclshmem_my_pe();
        TORCH_CHECK(rank >= 0 && rank < 16 && aclshmem_n_pes() == 16, "Expected EP16 runtime");
        const bool grouped = local == MegaMoeUrma::kInt4Case3.local;
        const int64_t slots = capacity * MegaMoeUrma::kInt4TopK;
        const int64_t rows = 16 * slots;
        const int64_t hidden = example.size(1);
        auto reserve = [&]<typename T>(T*& address, int64_t elements) {
            buffers.push_back(torch::empty({elements}, example.options().dtype(c10::CppTypeToScalarType<T>::value)));
            address = buffers.back().data_ptr<T>();
        };
        auto& ws = workspace;
        reserve(ws.inverse, slots);
        reserve(ws.ends, local * 16);
        reserve(ws.packed, slots * hidden);
        reserve(ws.packedScale, 2 * slots + 16 * 32);
        reserve(ws.groups, local + 1);
        // 短包额外记录每条路由的反向映射和权重。
        reserve(ws.index, std::max(rows, 3 * std::min<int64_t>(rows, 16 * 16 * 8)));
        reserve(ws.expertIds, rows);
        reserve(ws.completion, 32);
        reserve(ws.rx, rows * hidden);
        // 联合加权的三段比例按 16 位路由编号寻址。
        reserve(ws.rxScale, grouped ? 3 * (1 << 16) : rows);
        reserve(ws.tx, rows * hidden);
        reserve(ws.txScale, rows);
        reserve(ws.activation, rows * intermediate);
        reserve(ws.activationScale, rows);
        reserve(ws.dot, rows * hidden);
        // 建链完成后只查询一次实际队列数。支持三条队列时，让相邻两组 GET 分开排队。
        uint32_t queues = 0;
        split_reads = grouped && aclshmemx_get_qp_num(ACLSHMEM_DATA_OP_UDMA, &queues) == 0 && queues >= 3;
    }

    // 输入行数足以容纳 15 个对端的路由头时，直接在计算阶段分组读取输入。
    void launch(MegaMoeUrma::Int4Arguments& args, const Int4Weights& weights, int stages)
    {
        args.workspace = workspace;
        args.rank = rank;
        // 每张远端卡占 32 个表头字段。空间不足时改为独立收发，避免覆盖打包数据。
        constexpr int headers = MegaMoeUrma::kCommunicationWorkers * 32;
        args.merged = args.inputScale && model.local == MegaMoeUrma::kInt4Case3.local &&
                      args.bs * MegaMoeUrma::kInt4TopK >= headers;
        // 只有融合协议携带了每条路由的加权系数，才能在第二层提前加权。
        const int mode = args.merged ? 2 : 0;
        const auto bind = [&](const Int4Projection& layer, int64_t n, int64_t k, uint8_t*& params,
                              float*& smooth, float*& channels) {
            const auto& [metadata, multiplier, encoded] = layer;
            TORCH_CHECK(metadata.numel() == args.local * n * (k / MegaMoeUrma::kInt4GroupSize) * 2 && multiplier.numel() == k,
                        "Invalid INT4 parameters");
            params = metadata.data_ptr<uint8_t>();
            smooth = multiplier.data_ptr<float>();
            if (mode) {
                TORCH_CHECK(encoded && encoded->numel() == args.local * n && encoded->element_size() == 8,
                            "Missing packed Fixpipe scales");
                channels = static_cast<float*>(encoded->data_ptr());
            }
        };
        const int h = model.hidden;
        const int i = model.intermediate;
        bind(std::get<0>(weights), 2 * i, h, args.params1, args.smooth1, args.channels1);
        bind(std::get<1>(weights), h, i, args.params2, args.smooth2, args.channels2);
        args.splitReads = args.merged && split_reads;
        launch_int4(c10_npu::getCurrentNPUStream().stream(), args, mode, stages);
    }
};
}  // namespace deepep::megamoe
