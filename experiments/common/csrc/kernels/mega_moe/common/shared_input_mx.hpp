#pragma once

#include "mega_moe_mxfp8_utils.hpp"

namespace MegaMoeImpl {
using namespace AscendC;

template <uint32_t Base = 0, uint32_t Rows = 1>
__aicore__ inline void QuantSharedRows(GM_ADDR x, GM_ADDR q, GM_ADDR scales, uint32_t bs, uint32_t h)
{
    GlobalTensor<bfloat16_t> input;
    GlobalTensor<uint8_t> output, sf;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    output.SetGlobalBuffer(q);
    sf.SetGlobalBuffer(scales);
    // MX groups contain 32 channels. Rows start on group boundaries, so a
    // contiguous burst has the same scales and rounding as individual rows.
    static_assert(Rows == 1 || Rows == 4);
    constexpr uint32_t width = 8192 * Rows;
    LocalTensor<bfloat16_t> src(TPosition::VECCALC, Base, width);
    LocalTensor<uint8_t> dst(TPosition::VECCALC, Base + 2 * width, width);
    LocalTensor<uint16_t> work(TPosition::VECCALC, Base + 3 * width, 2048);
    LocalTensor<uint8_t> scale(TPosition::VECCALC, Base + 3 * width + 4096, 1024);
    const uint32_t lanes = GetBlockNum() * 2U;
    const uint32_t worker = GetBlockIdx();
    const uint32_t batch = Rows == 1 || bs < 2 * lanes ? 1U : (bs < 4 * lanes ? 2U : Rows);
    for (uint32_t row = worker * batch; row < bs; row += lanes * batch) {
        const uint32_t elements = (bs - row < batch ? bs - row : batch) * h;
        PipeBarrier<PIPE_ALL>();
        DataCopy(src, input[row * h], elements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Mxfp8::ComputeFp8Token<bfloat16_t, fp8_e4m3fn_t>(
            (__ubuf__ bfloat16_t*)src.GetPhyAddr(), (__ubuf__ uint16_t*)work.GetPhyAddr(),
            (__ubuf__ uint16_t*)scale.GetPhyAddr(), (__ubuf__ uint16_t*)work[1024].GetPhyAddr(),
            (__ubuf__ int8_t*)dst.GetPhyAddr(), elements, elements / 32);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(output[row * h], dst, elements);
        DataCopyPad(sf[row * (h / 32)], scale, {1, elements / 32, 0U, 0U, 0U});
    }
}

}  // namespace MegaMoeImpl
