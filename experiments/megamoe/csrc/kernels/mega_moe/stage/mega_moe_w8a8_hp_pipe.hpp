// Copyright (c) 2026, Lu Lu

// Included inside MegaMoeTrainW8A8. The caller must preserve dGate/dUp
// and pin CTRL[60]. Both credits are passed on to feature dZ.
#pragma once

__aicore__ inline bool CanPipeHp(bool readyGrad, bool enabled, uint32_t rows, uint32_t columns, uint32_t stride)
{
    return readyGrad && enabled && rows == 128U && columns == 256U && stride == 256U;
}

__aicore__ inline void QuantizeFullHp(LocalTensor<bfloat16_t> hp, GM_ADDR q, GM_ADDR scale, uint32_t pitch,
                                      uint32_t row, uint32_t column)
{
    using Layout = HpPipeUbLayout;
    static_assert(Layout::totalBytes + 128U * sizeof(float) <= Catlass::Arch::Ascend950::UB_SIZE,
                  "Leave the packed route weights at the top of UB untouched");
    LocalTensor<uint16_t> transposed{TPosition::VECCALC, Layout::transpose, Layout::kElements};
    MegaMoeTrainW8A8Vec::TrainMxQuantWithLayout<Layout, false> hpQuant;
    SetFlag<HardEvent::MTE3_V>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
    const uint64_t dstBase = reinterpret_cast<uint64_t>(transposed.GetPhyAddr());
    for (uint32_t slot = 0; slot < 2U; ++slot) {
        const uint32_t band = slot * 128U;
        const uint64_t srcBase = reinterpret_cast<uint64_t>(hp.GetPhyAddr()) + band * 2U;
        uint64_t dstList[16], srcList[16];
        PipeBarrier<PIPE_V>();
        for (uint32_t block = 0; block < 8U; ++block) {
            for (uint32_t i = 0; i < 16U; ++i) {
                srcList[i] = srcBase + uint64_t(block * 16U + i) * 256U * 2U;
                dstList[i] = dstBase + (i * 128U + block * 16U) * 2U;
            }
            TransDataTo5HD<uint16_t>(dstList, srcList, TransDataTo5HDParams{false, false, 8, 128, 1});
        }
        // All 128 rows have been read before slot 1 overwrites any Hp.
        // Each new row joins two previous 64-token rows on an MX boundary.
        PipeBarrier<PIPE_V>();
        hpQuant.QuantizeTileSlot(slot, transposed.ReinterpretCast<bfloat16_t>(), q, scale, 128U, 128U, pitch,
                                 uint64_t(column + band) * pitch + row, true, true);
    }
    // Feature dZ scratch reuses the transpose. Retire V reads and retain
    // the original protection for future MTE2 loads. No MTE3->V drain here.
    PipeBarrier<PIPE_V>();
    SyncFunc<HardEvent::MTE3_MTE2>();
}
