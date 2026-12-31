// Copyright (c) 2026, Lu Lu

// Run both production save schedules, including DMA pitches, fences and CTRL[60].
// Numerical vector intrinsics are replaced with independent 32-value groups.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_transport.hpp"
#define __aicore__
#define __gm__
using bfloat16_t = int16_t;
using fp8_e4m3fn_t = int8_t;
using GM_ADDR = int8_t*;

namespace AscendC {
enum class HardEvent {V_S, V_MTE3, MTE3_V, MTE2_MTE3};
constexpr uint32_t ONE_BLK_SIZE = 32;
enum class TPosition {VECCALC, VECOUT};
enum class CacheMode {CACHE_MODE_DISABLE};
constexpr int SYNC_EVENT_ID5 = 5;
alignas(64) uint8_t ub[248 * 1024];
int pending = -1, step, encoded, writes, ctrl, expected;
GM_ADDR gm, limit;
template <HardEvent Event> void SetFlag(int slot) {
    assert(slot == SYNC_EVENT_ID5 && pending < 0);
    pending = int(Event);
}
template <HardEvent Event> void WaitFlag(int slot) {
    assert(slot == SYNC_EVENT_ID5 && pending == int(Event));
    pending = -1;
    if constexpr (Event == HardEvent::MTE2_MTE3) {
        assert(step == 0);
        step = 4;
    } else if constexpr (Event == HardEvent::V_S) {
        assert(step == 2 && ctrl == 0);
        ++encoded;
        step = 3;
    } else if constexpr (Event == HardEvent::V_MTE3) {
        assert(step == 3 && ctrl == expected);
        step = 4;
    } else {
        assert(step == 5 || (step == 4 && writes == 0));
        step = 0;
    }
}
template <HardEvent E> void SyncFunc() { assert(false); }
template <HardEvent E,int Id> void SyncFuncStatic() { SetFlag<E>(Id); WaitFlag<E>(Id); }
template <int,int> int64_t GetCtrlSpr() { assert(step == 0); return ctrl; }
template <int,int> void SetCtrlSpr(int64_t v) { assert(step == 0 || step == 3); ctrl = int(v); }
template <typename T> struct LocalTensor {
    T* data;
    uint32_t count;
    LocalTensor(TPosition, uint32_t start, uint32_t n): data(reinterpret_cast<T*>(ub + start)), count(n) {
        assert(start % 32 == 0 && start + n*sizeof(T) <= sizeof(ub));
    }
    LocalTensor(T* p, uint32_t n): data(p), count(n) {}
    LocalTensor operator[](uint32_t i) const { assert(i<count); return {data+i, count-i}; }
    T GetValue(uint32_t i) const { assert(i<count); return data[i]; }
};
template <typename T> struct GlobalTensor {
    T* data;
    void SetGlobalBuffer(T* p) { data=p; }
    GlobalTensor operator[](uint64_t i) const { return {data+i}; }
    void SetL2CacheHint(CacheMode) {}
};
struct DataCopyExtParams { uint32_t count, length, srcGap, dstGap, reserved; };
void DataCopyPad(GlobalTensor<int8_t> out, LocalTensor<int8_t> in, DataCopyExtParams p) {
    assert((step == 4 || step == 5) && p.count && !p.srcGap && !p.reserved);
    assert(uintptr_t(in.data) % 32 == 0);
    const auto pitch=(p.length+31U)/32U*32U;
    for (uint32_t r=0;r<p.count;++r) {
        assert(r*pitch+p.length<=in.count && out.data>=gm && out.data+p.length<=limit);
        std::memcpy(out.data, in.data+r*pitch, p.length);
        if (r+1<p.count) out.data+=p.length+p.dstGap;
    }
    step=5;
    ++writes;
}
void DataCopyPad(GlobalTensor<bfloat16_t> out, LocalTensor<bfloat16_t> in, DataCopyExtParams p) {
    assert((step == 4 || step == 5) && p.count && !p.reserved);
    auto* dst = reinterpret_cast<GM_ADDR>(out.data);
    const uint32_t pitch = p.length + p.srcGap * ONE_BLK_SIZE;
    assert(pitch == 256 * sizeof(bfloat16_t));
    for (uint32_t r = 0; r < p.count; ++r) {
        assert(r * pitch + p.length <= in.count * sizeof(bfloat16_t) && dst >= gm && dst + p.length <= limit);
        std::memcpy(dst, reinterpret_cast<GM_ADDR>(in.data) + r * pitch, p.length);
        if (r + 1 < p.count) dst += p.length + p.dstGap;
    }
    step = 5;
    ++writes;
}
// Deliberately saturating integer test payloads. These stand in for the
// vector op only; all addresses and fence calls come from the real encoder.
void Quantize(LocalTensor<int16_t> in, LocalTensor<int8_t> data, LocalTensor<int8_t> scales,
              uint16_t rows, uint16_t columns) {
    assert(ctrl==0 && step<=1 && rows<=64 && columns%32==0);
    ++step;
    for (uint32_t row=0;row<rows;++row) for (uint32_t c=0;c<columns;c+=32) {
        auto first=row*columns+c;
        int maxAbs=0;
        for (int i=0;i<32;++i) maxAbs=std::max(maxAbs, std::abs(int(in.GetValue(first+i))));
        scales.data[row*32+c/32]=int8_t(maxAbs%127);
        for (int i=0;i<32;++i)
            data.data[first+i]=int8_t(std::clamp(int(in.GetValue(first+i)), -127, 127));
    }
}
void Masks(LocalTensor<int16_t> g, LocalTensor<int16_t> u, LocalTensor<int8_t> gh,
           LocalTensor<int8_t> ul, LocalTensor<int8_t> uh, uint16_t rows, uint16_t columns, float clip) {
    assert(step==0);
    for (int i=0;i<rows*columns;++i) {
        auto bit=i%8;
        auto p=i/columns*32+i%columns/8;
        if (!bit) gh.data[p]=ul.data[p]=uh.data[p]=0;
        gh.data[p]|=(g.GetValue(i)>clip)<<bit;
        ul.data[p]|=(u.GetValue(i)<-clip)<<bit;
        uh.data[p]|=(u.GetValue(i)>clip)<<bit;
    }
}
} // namespace AscendC
using namespace AscendC;
using namespace MegaMoeTransport;
constexpr uint32_t L1_TILE_N=256, INT32_PER_256B=8, SAVED_ROW_INDEX=4, SAVED_RUN_LENGTH_INDEX=5;
struct GMMAddrInfo {
    uint32_t forwardPipeline;
    GM_ADDR savedGateUp;
    uint32_t savedPlaneRows;
    float savedClampLimit;
    bool saveGateUpBf16;
};
#include "save_batch_device.hpp"

int main() {
    std::mt19937 rng(1216);
    constexpr uint32_t slots=273, width=1792, plane=slots*width;
    LocalTensor<int32_t> meta(TPosition::VECCALC,128*1024,128*8);
    for (uint32_t trial=0;trial<260;++trial) {
        const auto rows=trial<130?trial%129:128U;
        const auto columns=trial<250?256U:96U;
        const auto n=trial%7*256U;
        const float clip=trial%3==0?-1.f:trial%3==1?0.f:44.f;
        expected=ctrl=trial%2;
        auto* in=reinterpret_cast<int16_t*>(ub);
        for (int i=0;i<2*128*256;++i) in[i]=i%17==0?int16_t(rng()):int16_t(int(rng()%255)-127);
        uint32_t runs=0;
        for (uint32_t i=0;i<rows;) {
            uint32_t run=trial%5==0?1:trial%5==1?180:trial%5==2?23:1+rng()%31;
            const uint32_t len=std::min(run,rows-i);
            // Adjacent wave segments can come from distant canonical slots.
            uint32_t saved=slots-i-len;
            for (uint32_t j=0;j<len;++j) {
                meta.data[(i+j)*8+4]=saved+j;
                meta.data[(i+j)*8+5]=run-j;
            }
            ++runs;
            i+=len;
        }
        std::vector<uint8_t> original(ub,ub+160*1024);
        auto execute=[&](uint32_t mode) {
            std::vector<int8_t> out(plane*2+plane/16+plane*3/8, int8_t(0xa7));
            gm=out.data(); limit=gm+out.size(); encoded=writes=0;
            std::memset(ub+160*1024, trial+mode/65536, sizeof(ub)-160*1024);
            assert(!SaveCanonicalGateUp({mode,gm,slots,clip,false},meta,rows,columns,n,width));
            assert(std::equal(original.begin(),original.end(),ub));
            assert(step==0 && pending==-1 && ctrl==expected);
            bool batched=columns==256 && (mode&kFlexDirectRows) && (mode&kFlexSaveBatch);
            if (batched) assert(encoded==int((rows+63)/64));
            else if (columns!=256) assert(encoded==int(rows));
            else assert(encoded>=int(runs));
            assert(writes%(clip<0?4:7)==0);
            return out;
        };
        auto originalGm=execute(kFlexDirectRows);
        assert(execute(kFlexDirectRows|kFlexSaveBatch)==originalGm);
        assert(execute(kFlexSaveBatch)==originalGm);

        // The BF16 path writes two unquantized planes and defers the final
        // MTE3 fence to the caller so the activation can start immediately.
        std::vector<bfloat16_t> raw(2 * plane, -17), reference(raw);
        gm = reinterpret_cast<GM_ADDR>(raw.data());
        limit = gm + raw.size() * sizeof(bfloat16_t);
        encoded = writes = 0;
        assert(SaveCanonicalGateUp({kFlexDirectRows | kFlexSaveBatch,gm,slots,clip,true},
                                   meta,rows,columns,n,width));
        WaitFlag<HardEvent::MTE3_V>(SYNC_EVENT_ID5);
        assert(step == 0 && pending == -1 && ctrl == expected && encoded == 0 && writes == int(2 * runs));
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t saved = meta.GetValue(row * 8 + 4);
            for (uint32_t side = 0; side < 2; ++side)
                std::copy_n(in + (side * 128 + row) * 256, columns,
                            reference.begin() + side * plane + saved * width + n);
        }
        assert(raw == reference && std::equal(original.begin(),original.end(),ub));
    }
}
