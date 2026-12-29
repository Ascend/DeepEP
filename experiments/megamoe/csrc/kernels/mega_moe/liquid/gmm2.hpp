// Copyright (c) 2026, Lu Lu
#pragma once
// Cube pipeline adapted from c32f0b6006382b5d93ef85df666cd15abdad2e45.
#include <kernel_operator.h>
#include <c_api/asc_simd.h>
#include "layout.hpp"
#include "cycle_trace.hpp"
#include "a2_local_cols.hpp"
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
#include "wave_fix.hpp"
#endif

namespace MegaMoeLiquid::Gmm {
constexpr uint32_t tile = 256;
constexpr uint32_t tileBytes = tile * tile;
constexpr uint32_t halfBytes = tileBytes / 2;
constexpr uint32_t packedBytes = halfBytes / 2;
constexpr uint32_t metaBytes = tile * 4;
constexpr uint32_t inputBytes = packedBytes + metaBytes;
constexpr uint32_t stages = 3;
constexpr uint32_t emptyFlag = 4;
static_assert(stages*tileBytes==LocalA2::resident && 2*(inputBytes+halfBytes)<=LocalA2::smoothAt);
static_assert(2 * stages * tileBytes <= 512 * 1024);
static_assert(2 * (inputBytes + halfBytes) <= 248 * 1024);
static_assert(tileBytes * sizeof(int32_t) <= 256 * 1024);

// Each AIV owns four contiguous K32 planes of [K32, N256, 32].
// Bit 4 selects the producer on the Cube side of an intra-block event.
__aicore__ inline uint32_t PeerFlag(uint32_t producer, uint32_t id)
{
    return (producer << 4) | id;
}

#ifdef __DAV_C310_VEC__

using namespace AscendC::Reg;

// Each packed K64 group stores low k=j / high k=j+32, matching golden G64.
// Decode in Vector registers so UB remains available to the MTE3 pipeline.
template <uint16_t plane>
__simd_callee__ inline void ExpandPlane(
    __ubuf__ uint8_t* input, __ubuf__ uint8_t* output, AddrReg& src, AddrReg& dst,
    RegTensor<uint16_t>& step, RegTensor<uint16_t>& offset,
    RegTensor<uint8_t>& nibbles, RegTensor<uint16_t>& signBits,
    RegTensor<uint16_t>& byteMask, RegTensor<uint16_t>& highMask,
    RegTensor<uint16_t>& lowOffset, MaskReg& bytes, MaskReg& pairs)
{
    RegTensor<uint8_t> packed;
    RegTensor<uint16_t> value, carry;
    LoadAlign<uint8_t, LoadDist::DIST_NORM>(packed, input + (plane / 2) * tile * 32, src);
    if constexpr (plane % 2 != 0)
        ShiftRights(packed, packed, static_cast<int16_t>(4), bytes);
    And(packed, packed, nibbles, bytes);
    Mul(value, reinterpret_cast<RegTensor<uint16_t>&>(packed), step, pairs);
    Add(value, value, offset, pairs);
    // Each byte wraps independently in the golden W4G64 decoder. Remove
    // the carry from the low byte before interpreting the adjacent weight.
    And(carry, reinterpret_cast<RegTensor<uint16_t>&>(packed), byteMask, pairs);
    Mul(carry, carry, step, pairs);
    Add(carry, carry, lowOffset, pairs);
    And(carry, carry, highMask, pairs);
    Sub(value, value, carry, pairs);
    Xor(value, value, signBits, pairs);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + plane * tile * 32,
        reinterpret_cast<RegTensor<uint8_t>&>(value), dst, bytes);
}

__simd_vf__ inline void ExpandK128(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output, bool valid)
{
    auto bytes = CreateMask<uint8_t, MaskPattern::ALL>();
    if (!valid) {
        RegTensor<uint8_t> zero;
        Duplicate<uint8_t, MaskMergeMode::ZEROING>(zero, 0, bytes);
        for (uint16_t i = 0; i < halfBytes / 256; ++i)
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(output + i * 256, zero, bytes);
        return;
    }
    auto pairs = CreateMask<uint16_t, MaskPattern::ALL>();
    auto* params = reinterpret_cast<__ubuf__ uint16_t*>(input + packedBytes);
    RegTensor<uint8_t> nibbles;
    RegTensor<uint16_t> meta, step, offset, byteMask, highMask, lowOffset, signBits;
    Duplicate<uint8_t, MaskMergeMode::ZEROING>(nibbles, 15, bytes);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(byteMask, 255, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(highMask, 0xff00, pairs);
    Duplicate<uint16_t, MaskMergeMode::ZEROING>(signBits, 0x8080, pairs);
    for (uint16_t i = 0; i < tile / 8; ++i) {
        auto metadata = CreateAddrReg<uint16_t>(i, 8);
        auto src = CreateAddrReg<uint8_t>(i, 256);
        auto dst = CreateAddrReg<uint8_t>(i, 256);
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params, metadata);
        And(step, meta, byteMask, pairs);
        ShiftRights(lowOffset, meta, static_cast<int16_t>(8), pairs);
        Muls(offset, lowOffset, static_cast<uint16_t>(257), pairs);
        ExpandPlane<0>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
        ExpandPlane<1>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
        LoadAlign<uint16_t, LoadDist::DIST_E2B_B16>(meta, params + tile, metadata);
        And(step, meta, byteMask, pairs);
        ShiftRights(lowOffset, meta, static_cast<int16_t>(8), pairs);
        Muls(offset, lowOffset, static_cast<uint16_t>(257), pairs);
        ExpandPlane<2>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
        ExpandPlane<3>(input, output, src, dst, step, offset, nibbles, signBits, byteMask, highMask, lowOffset, bytes, pairs);
    }
}
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
// Eight columns per register: 16 table entries per column, 32 packed input bytes.
// Narrowing each entry to its low byte implements G64 modulo 256 for all byte steps.
__simd_vf__ inline void ExpandTable(__ubuf__ uint8_t* input, __ubuf__ uint8_t* output){
    auto bytes=CreateMask<uint8_t,MaskPattern::ALL>();auto words=CreateMask<uint16_t,MaskPattern::ALL>();
    RegTensor<int16_t> seq;RegTensor<uint16_t> k,nibble,groups,limit,base,byteMask,sign;
    Arange(seq,int16_t(0));Duplicate(limit,uint16_t(15));And(nibble,reinterpret_cast<RegTensor<uint16_t>&>(seq),limit,words);
    Duplicate(groups,uint16_t(0x70));And(k,reinterpret_cast<RegTensor<uint16_t>&>(seq),groups,words);Muls(base,k,uint16_t(257),words);
    RegTensor<uint8_t> lowMask;Duplicate(lowMask,uint8_t(15));Duplicate(byteMask,uint16_t(255));Duplicate(sign,uint16_t(128));
    auto* params=reinterpret_cast<__ubuf__ uint16_t*>(input+packedBytes);
    for(uint16_t j=0;j<2;++j){
        for(uint16_t i=0;i<tile/8;++i){
            auto md=CreateAddrReg<uint16_t>(i,8);auto data=CreateAddrReg<uint8_t>(i,256);
            RegTensor<uint16_t> meta,step,values;RegTensor<uint8_t> table,packed,lo,hi,vlo,vhi;
            LoadAlign<uint16_t,LoadDist::DIST_E2B_B16>(meta,params+j*tile,md);
            And(step,meta,byteMask,words);ShiftRights(values,meta,int16_t(8),words);Xor(values,values,sign,words);
            MulAddDst(values,nibble,step,words);Pack<uint8_t,uint16_t,HighLowPart::LOWEST>(table,values);
            LoadAlign<uint8_t,LoadDist::DIST_NORM>(packed,input+j*tile*32,data);
            And(lo,packed,lowMask,bytes);ShiftRights(hi,packed,int16_t(4),bytes);
            Or(lo,lo,reinterpret_cast<RegTensor<uint8_t>&>(base),bytes);Or(hi,hi,reinterpret_cast<RegTensor<uint8_t>&>(base),bytes);
            Gather(vlo,table,lo);Gather(vhi,table,hi);
            StoreAlign<uint8_t,StoreDist::DIST_NORM_B8>(output+2*j*tile*32,vlo,data,bytes);
            StoreAlign<uint8_t,StoreDist::DIST_NORM_B8>(output+(2*j+1)*tile*32,vhi,data,bytes);
        }
    }
}

#endif
template<class Timer>
__aicore__ inline void Produce(__gm__ uint8_t* packed, __gm__ uint8_t* params,
                               uint32_t group, uint32_t sequence, bool valid, bool streamWeight,
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
                               const Timer& timer, uint32_t expert, uint32_t row, uint32_t col, bool tableDecode=false)
#else
                               const Timer& timer, uint32_t expert, uint32_t row, uint32_t col)
#endif
{
    const uint32_t producer = get_subblockid();
    const uint32_t bank = sequence % 2;
    const uint32_t slot = sequence % stages;
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(bank * inputBytes);
    auto* output = reinterpret_cast<__ubuf__ uint8_t*>(2 * inputBytes + bank * halfBytes);
    auto* l1 = reinterpret_cast<__cbuf__ uint8_t*>(slot * tileBytes + producer * halfBytes);
    timer.Detail(FinePoint::W2InputBankBegin,expert,row,col,sequence);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
    timer.Detail(FinePoint::W2InputBankEnd,expert,row,col,sequence);
    timer.Detail(FinePoint::W2LoadBegin,expert,row,col,sequence);
    if (valid) {
        copy_gm_to_ubuf_align_v2(input, packed + uint64_t(group) * tile * 32,
                                 0, 1, packedBytes, 0, 0, false,
                                 streamWeight ? uint8_t(asc_load_l2_cache_mode::NOTALLOC_KEEP) : 0, 0, 0);
        copy_gm_to_ubuf_align_v2(input + packedBytes, params + uint64_t(group) * tile * 2,
                                 0, 1, metaBytes, 0, 0, false, 0, 0, 0);
    }
    timer.Detail(FinePoint::W2LoadEnd,expert,row,col,sequence);
    timer.Detail(FinePoint::W2ReadyBegin,expert,row,col,sequence);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    timer.Detail(FinePoint::W2ReadyEnd,expert,row,col,sequence);
    timer.Detail(FinePoint::W2ExpandBegin,expert,row,col,sequence);
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
    if(tableDecode && valid)ExpandTable(input,output);
    else ExpandK128(input, output, valid);
#else
    ExpandK128(input, output, valid);
#endif
    timer.Detail(FinePoint::W2ExpandEnd,expert,row,col,sequence);
    timer.Detail(FinePoint::W2L1Begin,expert,row,col,sequence);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(bank);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(bank);
    asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    copy_ubuf_to_cbuf(l1, output, 0, 1, halfBytes / 32, 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    asc_sync_intra_arrive(PIPE_MTE3, PeerFlag(producer, slot));
    timer.Detail(FinePoint::W2L1End,expert,row,col,sequence);
}
#endif

#ifdef __DAV_C310_CUBE__
template<bool UnitFlag,bool Resident=false,class Timer>
__aicore__ inline void Consume(__gm__ int8_t* x, uint32_t k, uint32_t m, uint32_t sequence, bool first, bool last,
                               const Timer& timer, uint32_t expert, uint32_t row, uint32_t col,uint32_t group=0)
{
    const uint32_t slot = sequence % stages;
    const uint32_t mBlocks = (m + 15) / 16;
    auto* a = reinterpret_cast<__cbuf__ int8_t*>(Resident?LocalA2::resident+group*tile*mBlocks*16:(stages+slot)*tileBytes);
    auto* b = reinterpret_cast<__cbuf__ int8_t*>(slot * tileBytes);
    auto* acc = reinterpret_cast<__cc__ int32_t*>(0);
    timer.Detail(FinePoint::A2L1Begin,expert,row,col,sequence);
    if constexpr(!Resident){
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_set_gm2l1_nz_para(1, 1, mBlocks * 16, 0);
        asc_copy_gm2l1_nd2nz(a, x, k, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, m, tile, 0, false);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }
    timer.Detail(FinePoint::A2L1End,expert,row,col,sequence);
    for (uint32_t part = 0; part < 2; ++part) {
        timer.Detail(FinePoint::L0MmadBegin,expert,row,col,sequence*2+part);
        auto* left = reinterpret_cast<__ca__ int8_t*>(part * halfBytes);
        auto* right = reinterpret_cast<__cb__ int8_t*>(part * halfBytes);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(part);
        asc_copy_l12l0a(left, a, 0, part * 4, mBlocks, 4, mBlocks, mBlocks);
        asc_sync_intra_wait(PIPE_MTE1, PeerFlag(part, slot));
        asc_copy_l12l0b(right, b, 0, part * 4, 16, 4, 16, 16);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(part, emptyFlag + slot));
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(part);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(part);
        const auto flag = !UnitFlag ? asc_unit_flag_mode::DISABLE :
            (last && part == 1 ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP);
        asc_mmad(acc, left, right, m, 128, tile, flag, true, false, first && part == 0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(part);
        timer.Detail(FinePoint::L0MmadEnd,expert,row,col,sequence*2+part);
    }
    if constexpr(!Resident)AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
}
#endif

#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// A hint is published only after the local FIX pipe has retired every column in the prefix.
__aicore__ inline void PostPrefix(__gm__ uint32_t* progress,uint32_t level){
#ifdef __DAV_C310_CUBE__
    AscendC::SetFlag<AscendC::HardEvent::FIX_S>(5);AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(5);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::WriteGmBypassDCache(progress+16*AscendC::GetBlockIdx(),level);
#endif
}
struct NoSlice{__aicore__ inline void operator()(uint32_t) const {}};
template<bool Sparse=false,bool UnitFlag=false,bool Resident=false,bool Mirror=false,bool PublishHead=false,class Timer,class Slice=NoSlice>
#else
template<bool Sparse=false,bool UnitFlag=false,bool Resident=false,bool Mirror=false,class Timer>
#endif
__aicore__ inline void Run(
    __gm__ int8_t* x, __gm__ uint8_t* packed, __gm__ uint8_t* params, __gm__ int32_t* starts,
    __gm__ int32_t* dot, const Config& c, const Layout& layout, const Timer& timer, __gm__ int32_t* expertIds = nullptr, uint32_t rows = 0,
    uint32_t firstExpert = 0, uint32_t lastExpert=0,uint32_t firstCore=0,GM_ADDR y1=nullptr,GM_ADDR smooth=nullptr,GM_ADDR scales=nullptr,GM_ADDR segments=nullptr
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    ,Slice slice={}
#endif
    ) {
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
    const uint32_t experts = c.experts, n = layout.paddedH, k = c.intermediate;
#ifdef __DAV_C310_CUBE__
    for (uint32_t slot = 0; slot < stages; ++slot) {
        if constexpr(!Resident)AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(0, emptyFlag + slot));
        asc_sync_intra_arrive(PIPE_MTE1, PeerFlag(1, emptyFlag + slot));
    }
    if constexpr(Resident)for(uint32_t sub=0;sub<2;++sub)asc_sync_intra_arrive(PIPE_MTE1,PeerFlag(sub,LocalA2::free));
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(bank);
    if constexpr (!UnitFlag) AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
    asc_set_l0c_copy_nz_para(1, 0, 0);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS

#endif
#else
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
#endif
#ifdef __DAV_C310_VEC__
    if constexpr(Resident)LocalA2::Smooth(smooth);
#endif
    // All three peers walk the same device prefixes on every replay. Empty
    // experts consume neither a task ID nor a slot, including an empty rank.
    const uint32_t columns = n / tile;
    const uint32_t groups = (k + tile - 1) / tile;
    uint32_t task = AscendC::GetBlockIdx() / AscendC::GetTaskRation() - firstCore;
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
#ifdef __DAV_C310_VEC__
    const bool tableDecode=c.world==16 && c.cores==28 && c.topk==8 && c.rotate==256 && c.hidden==3840 && c.intermediate==1280 && c.experts==24 && (c.bs==1 || c.bs==10 || c.bs==448 || c.bs==512);
#endif
#endif
    const uint32_t groupId=task;uint32_t limit=~0U;bool launched=false;
#if defined(DEEPEP_LIQUID_PRIVATE_ROWS) && defined(__DAV_C310_CUBE__)
    uint32_t scaleCount=1,scaleIx=0;bool bulkScales=false;uint32_t headEnd=0,readyLevel=0;bool firstFix=true;int64_t firstClock=0;
    if constexpr(PublishHead){
        const uint32_t total=AscendC::ReadGmBypassDCache(starts+c.experts);
        headEnd=RowCut(starts,2,total);
        bulkScales=AscendC::ReadGmBypassDCache(starts+25)!=0;
        if(bulkScales){scaleCount=1+(24*15-1-groupId)/28;AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(6);}
        static_assert(WaveFix::scaleL1+13*256*8<=512*1024);
    }
#endif
#if defined(__DAV_C310_VEC__) && defined(DEEPEP_LIQUID_PRIVATE_ROWS)
    uint32_t nextVisit=0,issuedVisit=0;bool regularWriter=false;
    if constexpr(PublishHead)regularWriter=AscendC::ReadGmBypassDCache(starts+25)!=0;
#endif
    uint32_t sequence = 0;
    uint32_t begin = firstExpert ? AscendC::ReadGmByPassDCache(starts + firstExpert) : 0;
    for(uint32_t it=firstExpert;it<(Resident?2U:(lastExpert?lastExpert:experts));++it){
        uint32_t e=it;
        if constexpr (Sparse) {
            if (begin == rows) break;
            e = AscendC::ReadGmByPassDCache(expertIds + begin);it=e;
        }
        uint32_t end,tasks;
        if constexpr(Resident){
            const uint32_t word=AscendC::ReadGmBypassDCache(reinterpret_cast<__gm__ uint32_t*>(segments)+groupId*2+it);
            if(!word)break;begin=word&2047U;end=begin+((word>>11)&255U)+1;e=(word>>19)&31U;
            task=(word>>24)&15U;limit=word>>28;tasks=columns;
        }else{end=AscendC::ReadGmByPassDCache(starts+e+1);tasks=(end-begin+tile-1)/tile*columns;}
        const uint32_t entry=task;
        for (; task<tasks && (!Resident || task<limit); task+=Resident?1U:c.cores) {
            const uint32_t row = begin + task / columns * tile;
            const uint32_t col = task % columns;
            const uint32_t m=end-row<tile?end-row:tile;
#if defined(DEEPEP_LIQUID_PRIVATE_ROWS) && defined(__DAV_C310_CUBE__)
            if constexpr(PublishHead){
                const uint32_t level=row+m<=headEnd?1U:2U;
                if(level>readyLevel){
                    auto* published=(__gm__ uint32_t*)((__gm__ uint8_t*)x+layout.sc-layout.a2)+(level-1)*7*16;
                    for(uint32_t group=0;group<7;++group)
                        while(AscendC::ReadGmBypassDCache(published+group*16)<8U){}
                    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();readyLevel=level;
                }
                auto* words=(__gm__ uint64_t*)WaveFix::Coeff((GM_ADDR)x-layout.a2,layout);
                if(bulkScales){
                    if(!scaleIx)WaveFix::Prefetch(words+groupId*tile,scaleCount);
                }
                if constexpr(std::is_same_v<Timer,CycleTrace<true>>)if(firstFix)firstClock=timer.RouteClock();
            }
#endif
            if constexpr(Resident){if(task==entry || !col){
#ifdef __DAV_C310_VEC__
                timer.Detail(FinePoint::ActivationBegin,e,row,col*tile);LocalA2::Fill<Mirror>(y1,reinterpret_cast<GM_ADDR>(x),scales,row,m,col==0);
                timer.Detail(FinePoint::ActivationEnd,e,row,col*tile);if(!launched)timer.Mark(CyclePoint::SwiGluQuant);
#else
                for(uint32_t sub=0;sub<2;++sub)asc_sync_intra_wait(PIPE_MTE1,PeerFlag(sub,LocalA2::ready));
#endif
                if(!launched){timer.Mark(CyclePoint::SwiGluSync);launched=true;}
            }}
            timer.Detail(FinePoint::Gmm2TileBegin,e,row,col*tile);
#ifdef __DAV_C310_CUBE__
            if constexpr (!UnitFlag) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
#endif
            for (uint32_t g = 0; g < groups; ++g, ++sequence) {
#ifdef __DAV_C310_VEC__
                // Groups are numbered from zero inside the call; expertBase selects the weights.
                Produce(packed, params, ((e * columns + col) * (k / 64) + g * 4 + get_subblockid() * 2),
                        sequence, g * 256 + get_subblockid() * 128 < k,
                        end - begin <= tile && c.world == 16 && c.topk == 8 &&
                        c.bs >= 448 && c.bs <= 512 &&
                        ((c.hidden == 3840 && c.intermediate == 1280 && c.experts == 24) ||
#ifndef DEEPEP_LIQUID_PRIVATE_ROWS
                         (c.hidden == 4096 && c.intermediate == 1536 && c.experts == 40)), timer,e,row,col*tile,tableDecode);
#else
                         (c.hidden == 4096 && c.intermediate == 1536 && c.experts == 40)), timer,e,row,col*tile);
                // Three K panels have now been queued for the next real FC2 tile.
                // Return one previously released pair while its Cube consumes those panels.
                if constexpr(PublishHead)if(g+1==stages){if(regularWriter){if(e>=4)slice(4+e);}else if(issuedVisit<nextVisit)slice(issuedVisit++);}
#endif
#else
                Consume<UnitFlag,Resident>(x + uint64_t(row) * layout.paddedI + g * tile, layout.paddedI, m, sequence, g == 0, g + 1 == groups, timer,e,row,col*tile,g);
#endif
            }
#ifdef __DAV_C310_CUBE__
            if constexpr(Resident)if(col+1==columns || task+1==limit)for(uint32_t sub=0;sub<2;++sub)asc_sync_intra_arrive(PIPE_MTE1,PeerFlag(sub,LocalA2::free));
            timer.Detail(FinePoint::Gmm2FixBegin,e,row,col*tile);
            if constexpr (!UnitFlag) {
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
            }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            if(PublishHead && bulkScales){
                WaveFix::Store((__gm__ half*)dot+uint64_t(row)*n+col*tile,n,m,scaleIx,scaleCount);
                ++scaleIx;
            }else
#endif
            asc_copy_l0c2gm(dot + uint64_t(row) * n + col * tile, reinterpret_cast<__cc__ int32_t*>(0),
                tile, m, n, (m + 15) / 16 * 16, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                UnitFlag ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::DISABLE, QuantMode_t::NoQuant, asc_relu_pre_mode::NONE, false, true, false, false);
            if constexpr (!UnitFlag) AscendC::SetFlag<AscendC::HardEvent::FIX_M>(0);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            if constexpr(PublishHead && std::is_same_v<Timer,CycleTrace<true>>)if(firstFix){
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(3);AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(3);
                timer.RouteSpan(firstClock,static_cast<RouteStage>(36),e,m);firstFix=false;
            }
#endif
            timer.Detail(FinePoint::Gmm2FixEnd,e,row,col*tile);
#endif
            timer.Detail(FinePoint::Gmm2TileEnd,e,row,col*tile);
        }
#if defined(__DAV_C310_CUBE__) && defined(DEEPEP_LIQUID_PRIVATE_ROWS)
        // Every Cube arrives, including one with no assigned column in this expert.
        // The notification covers every N256 FIX from experts [0,4).
        if constexpr(PublishHead){
            if(bulkScales){
                if(e==3 || e==11)PostPrefix((__gm__ uint32_t*)((__gm__ uint8_t*)x+layout.sc-layout.a2)+14*16,e==3?1U:2U);
            }else if(e==3){
                asc_sync_inter_arrive(PIPE_FIX,12);asc_sync_inter_wait(PIPE_FIX,12);
                asc_sync_intra_arrive(PIPE_FIX,PeerFlag(0,12));asc_sync_intra_arrive(PIPE_FIX,PeerFlag(1,12));
            }
        }
#endif
#if defined(DEEPEP_LIQUID_PRIVATE_ROWS) && defined(__DAV_C310_VEC__)
        if constexpr(PublishHead){if(!regularWriter && nextVisit<4){
            const uint32_t first=5+4*nextVisit,final=first+3;
            if(e>=first && (entry>=tasks || e==final))++nextVisit;
        }}
#endif
        if constexpr(!Resident){task-=tasks;begin=end;}
    }
#if defined(DEEPEP_LIQUID_PRIVATE_ROWS) && defined(__DAV_C310_VEC__)
    // An empty suffix has no later tile. Retire its scheduled sends exactly once.
    if constexpr(PublishHead)while(issuedVisit<nextVisit)slice(issuedVisit++);
#endif
#ifdef __DAV_C310_CUBE__
    timer.Detail(FinePoint::Gmm2DrainBegin,firstExpert);
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    if(PublishHead && bulkScales)AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(6);
#endif
    if constexpr (UnitFlag) {
        AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
    } else AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(0);
    for (uint32_t bank = 0; bank < 2; ++bank) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(bank);
    if constexpr(!Resident)for (uint32_t slot = 0; slot < stages; ++slot) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
#else
    timer.Detail(FinePoint::Gmm2DrainBegin,firstExpert);
    for (uint32_t bank = 0; bank < 2; ++bank) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(bank);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(bank);
    }
    for (uint32_t slot = 0; slot < stages; ++slot) asc_sync_intra_wait(PIPE_MTE3, emptyFlag + slot);
    if constexpr(Resident){asc_sync_intra_wait(PIPE_MTE3,LocalA2::free);AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(3);AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(3); }
#endif
    if constexpr(Resident)if(!launched){
#ifdef __DAV_C310_VEC__
        timer.Mark(CyclePoint::SwiGluQuant);
#endif
        timer.Mark(CyclePoint::SwiGluSync); }
    timer.Detail(FinePoint::Gmm2DrainEnd,firstExpert);
#endif

}
}  // namespace MegaMoeLiquid::Gmm
