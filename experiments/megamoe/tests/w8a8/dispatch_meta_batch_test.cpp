// CPU replay of the actual direct-row eligibility, suffix gather and metadata stores.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#define __gm__
#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace AscendC {
enum class CacheMode { CACHE_MODE_DISABLE };
enum class HardEvent { MTE2_S, S_MTE3, MTE3_MTE2 };
enum { IDLE, GATHERED, SCALAR, WRITING, WROTE_ONE, WROTE_BOTH };
int phase = IDLE;
template<class T> struct LocalTensor {
    T* data;
    uint32_t count;
    T GetValue(uint32_t i) { assert(phase == SCALAR && i < count); return data[i]; }
    void SetValue(uint32_t i, T x) { assert(phase == SCALAR && i < count); data[i] = x; }
};
template<class T> struct GlobalTensor {
    T* data;
    bool bypass = false;
    void SetGlobalBuffer(T* p) { data = p; }
    void SetL2CacheHint(CacheMode) { bypass = true; }
    GlobalTensor operator[](uint64_t i) const { return {data + i, bypass}; }
};
struct Copy { uint16_t rows; uint32_t bytes, srcGap, dstGap, reserved; };
struct Pad { bool enable; int left, right, value; };
void DataCopyPad(LocalTensor<int32_t> dst, GlobalTensor<int32_t> src, Copy c, Pad p) {
    assert(phase == IDLE && src.bypass && c.rows > 0 && c.rows <= 24 && c.bytes == 32);
    assert(c.srcGap == 3840 - 32 && c.dstGap == 0 && !p.enable && c.rows * 8 <= dst.count);
    for (unsigned i = 0; i < c.rows; ++i)
        std::copy_n(src.data + i * (c.bytes + c.srcGap) / 4, 8, dst.data + 8 * i);
    phase = GATHERED;
}
void DataCopy(GlobalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t items) {
    assert((phase == WRITING || phase == WROTE_ONE) && items <= src.count);
    std::copy_n(src.data, items, dst.data);
    ++phase;
}
}
namespace MegaMoeImpl {
using namespace AscendC;
constexpr uint32_t RANK_ID=0, TOKEN_ID=1, TOPK_INDEX=2, WEIGHT_INDEX=3, SAVED_ROW_INDEX=4, SAVED_RUN_LENGTH_INDEX=5;
constexpr uint64_t INT32_PER_256B=8;
constexpr int SYNC_EVENT_ID0=0;
template<HardEvent e, int id> void SyncFuncStatic() {
    static_assert(id == SYNC_EVENT_ID0);
    if (e == HardEvent::MTE2_S) { assert(phase == GATHERED); phase = SCALAR; }
    if (e == HardEvent::S_MTE3) { assert(phase == SCALAR); phase = WRITING; }
    if (e == HardEvent::MTE3_MTE2) { assert(phase == WROTE_BOTH); phase = IDLE; }
}
}
#include "kernels/mega_moe/common/mega_moe_dispatch_meta_batch.hpp"

struct Context {
    uint32_t quantTokenAlignBytes=3584, quantScaleAlignBytes=128, wireBytes=3744, slotBytes=3744, receiveRows=24;
};
struct Tiling {
    uint32_t udmaStages=MegaMoeTransport::kFlexMetaBatch | MegaMoeTransport::kFlexDirectRows;
    uint32_t topK=8, bf16Dispatch=0, scratchWaveSlots=0;
};
struct Workspace {
    uint8_t* dispatchRevDataPtr;
    int32_t *metaInfoPtr, *savedRoutesPtr;
    uint32_t dispatchRowPitch=3840, trainingRank=2;
    int64_t waveRowDelta=0;
    bool dispatchStaging=true, savedGateUpPtr=true;
    bool savedDispatchBf16Ptr=false, savedDispatchFp8Ptr=false, savedDispatchScalePtr=false;
};
struct Params { Workspace workspaceInfo; Tiling* tilingData; };
struct Segment { uint32_t sourceRank; int32_t dstRow, savedRow; uint32_t indexOffset; int32_t rowCount; };

int main() {
    using namespace MegaMoeImpl;
    constexpr int sentinel=0x12345678;
    constexpr unsigned n=310, pitch=3840/4, offset=3712/4;
    std::vector<int32_t> packed(n*pitch), indices(n), meta(n*8), saved(n*8), ub(24*8+1);
    const uint32_t patterns[]={0x80000000u, 0x7fc12345u, 0x7f800000u, 0xff800000u, 0x00000001u,
                               0x3f800000u, 0xbfc00000u, 0x7f7fffffu};
    for (unsigned i=0; i<n; ++i) {
        indices[i] = int32_t((i*127%4096)*8 + i%8);
        for (unsigned j=0; j<pitch; ++j)
            packed[i*pitch+j]=int32_t((j>=offset && j<offset+8) ? patterns[(j-offset+i/8)%8] : i*13+j);
    }
    const auto before=packed;
    Context c;
    Tiling tiling;
    Params p{{reinterpret_cast<uint8_t*>(packed.data()),meta.data(),saved.data()},&tiling};
    Segment seg{10,7,31,13,24};
    assert(UseDispatchMetaBatch(c,p,seg));
    for (int i=0; i<16; ++i) {
        auto ctx=c; auto params=p; auto t=tiling; auto s=seg; params.tilingData=&t;
        auto& ws=params.workspaceInfo;
        switch (i) {
            case 0: t.udmaStages &= ~MegaMoeTransport::kFlexMetaBatch; break;
            case 1: t.udmaStages &= ~MegaMoeTransport::kFlexDirectRows; break;
            case 2: t.topK=6; break;
            case 3: t.bf16Dispatch=1; break;
            case 4: t.scratchWaveSlots=3; break;
            case 5: ws.dispatchStaging=false; break;
            case 6: ws.savedDispatchBf16Ptr=true; break;
            case 7: ws.savedDispatchFp8Ptr=true; break;
            case 8: ws.savedDispatchScalePtr=true; break;
            case 9: ws.savedRoutesPtr=nullptr; break;
            case 10: s.sourceRank=ws.trainingRank; break;
            case 11: s.rowCount=1; break;
            case 12: ctx.receiveRows=64; break;
            case 13: ctx.slotBytes=512; break;
            case 14: ws.dispatchRowPitch=3712; break;
            case 15: ws.waveRowDelta=-2; break;
        }
        assert(!UseDispatchMetaBatch(ctx,params,s));
    }
    for (unsigned peer : {3U, 10U})  // remote rank on the same or a different node
    for (bool gate : {false,true})
    for (int len=2; len<=257; ++len) {
        seg.rowCount=len;
        seg.sourceRank=peer;
        p.workspaceInfo.savedGateUpPtr=gate;
        assert(UseDispatchMetaBatch(c,p,seg));
        std::fill(meta.begin(),meta.end(),sentinel);
        std::fill(saved.begin(),saved.end(),sentinel);
        std::fill(ub.begin(),ub.end(),sentinel);
        auto expected=meta;
        auto canonical=saved;
        for (int done=0; done<len; done+=24) {
            const uint32_t rows=std::min(24,len-done);
            StoreDispatchMetaBatch(c,p.workspaceInfo,seg,{indices.data(),n},{ub.data(),24*8},done,rows);
            assert(phase==IDLE && ub.back()==sentinel);
        }
        for (int i=0; i<len; ++i) {
            int index=indices[seg.indexOffset+i];
            const int32_t row[]={int32_t(peer),index/8,index%8,
                packed[(seg.dstRow+i)*pitch+offset+index%8],seg.savedRow+i,gate?len-i:0,0,0};
            std::copy_n(row,8,expected.begin()+(seg.dstRow+i)*8);
            std::copy_n(row,8,canonical.begin()+(seg.savedRow+i)*8);
        }
        assert(meta==expected && saved==canonical && packed==before);
    }
}
