// Copyright (c) 2026, Lu Lu
#pragma once
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/block/block_mmad.hpp"
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_PV_SPLIT_ROW_TLA_HPP
#undef CATLASS_GEMM_BLOCK_BLOCK_MMAD_HSTU_QK_SPLIT_ROW_TLA_HPP
#include "catlass/gemm/tile/tile_copy.hpp"
#include "block_mmad_mx.hpp"
#include "layout.hpp"
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
#include <c_api/asc_simd.h>
#endif
#include "cycle_trace.hpp"
#include "gather_packet.hpp"

namespace MegaMoeLiquid {
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
// Round each quarter to a boundary already used by the MXFP4 FC1 scheduler.
// The short first-pass M128 and later M192 exceptions are decided identically on all lanes.
__aicore__ inline uint32_t RowCut(__gm__ int32_t* starts,uint32_t band,uint32_t rows){
    if(band==3)return rows;
    const uint32_t eight=AscendC::ReadGmByPassDCache(starts+8);
    if(rows>=3072 && eight*3>=rows && eight*8<=rows*3){uint32_t e=band==0?8:band==1?14:19;return AscendC::ReadGmByPassDCache(starts+e);}
    const uint32_t target=((band+1)*rows+3)/4;uint32_t begin=0,assigned=0;
    for(uint32_t e=0;e<24;++e){uint32_t end=AscendC::ReadGmByPassDCache(starts+e+1),n=end-begin;
        uint32_t m=assigned>=28 && n>128 && n<=192?192:128;
        if(target<=end){uint32_t stop=begin+(target-begin+m-1)/m*m;return stop<end?stop:end;}
        assigned+=(n+m-1)/m*10;begin=end;
    }
    return rows;
}
__aicore__ inline void PublishBand(uint32_t flag){
#ifdef __DAV_C310_CUBE__
    asc_sync_inter_arrive(PIPE_FIX,flag);asc_sync_inter_wait(PIPE_FIX,flag);
    asc_sync_intra_arrive(PIPE_FIX,flag);asc_sync_intra_arrive(PIPE_FIX,16+flag);
#endif
}

#endif
#ifdef __DAV_C310_CUBE__
template <typename Element, typename L>
__aicore__ inline auto Tensor(GM_ADDR p, const L& layout) {
    AscendC::GlobalTensor<Element> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(p));
    return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
}

#ifdef DEEPEP_SMALL_W1_DISPATCH
template<bool Wave, bool WideK = false, bool Sparse = false, bool ReadyBand = false, bool LeadDispatch = false, class Timer>
#else
template<bool Wave, bool WideK = false, bool Sparse = false, bool ReadyBand = false, class Timer>
#endif
__aicore__ inline void Gmm1(GM_ADDR w1, GM_ADDR sf1, GM_ADDR workspace, const Config& c, const Layout& l, const Timer& timer,
                           uint32_t headExperts = 0, uint32_t rows = 0,
                           uint32_t firstExpert = 0, uint32_t lastExpert = 0) {
    using Arch = Catlass::Arch::Ascend950;
    using A = fp4x2_e2m1_t;
    using S = AscendC::fp8_e8m0_t;
    using Row = Catlass::layout::RowMajor;
    using NZ = Catlass::layout::nZ;
    using SA = decltype(tla::MakeMxScaleLayout<S, Row, false>(uint32_t{}, uint32_t{}));
    using SB = decltype(tla::MakeMxScaleLayout<S, Row, true>(uint32_t{}, uint32_t{}));
    using Copy = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch,A,Row,A,NZ,S,SA,S,SB,bfloat16_t,Row,void>;
    using Policy = Catlass::Gemm::MmadMx<Arch, false, 1, 1, false, 2, 2, 2, 2>;
    using L1 = tla::Shape<tla::Int<ReadyBand?192:128>,tla::Int<256>,tla::Int<WideK ? 1024 : 256>>;
    using L0 = tla::Shape<tla::Int<ReadyBand?192:128>,tla::Int<256>,tla::Int<WideK ? 256 : 128>>;
    using Block = Catlass::Gemm::Block::MegaMoeBlockMmadMx<Policy,L1,L0,A,A,bfloat16_t,void,Copy>;
    Catlass::Gemm::Block::MegaMoeResource resource;
    Block mm(resource);
    const uint32_t n = 2 * c.intermediate, scales = c.hidden / 32, columns = n / 256;
    auto* starts = reinterpret_cast<__gm__ int32_t*>(workspace + l.starts);
    uint32_t task = AscendC::GetBlockIdx();
    static_assert(128 % GatherPacket::chunk == 0);
    bool first=true;
#ifdef DEEPEP_SMALL_W1_DISPATCH
    static_assert(!LeadDispatch || (!Wave && WideK));
    auto rendezvous=[&](uint32_t expert,uint32_t row,uint32_t col) __aicore__ {
        timer.Detail(FinePoint::NativeDispatchSyncBegin,expert,row,col);AscendC::SyncAll<false>();
        timer.Detail(FinePoint::NativeDispatchSyncEnd,expert,row,col);timer.Mark(CyclePoint::DispatchSync);
    };
#endif
    uint32_t nextRow = 0, assigned = 0;
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
    const bool releaseBands=Wave && ReadyBand && c.cores==28 && c.hidden==3840 && c.experts==24 && c.rotate==256 && c.world==16 && c.topk==8 && c.intermediate==1280 && (c.bs==448 || c.bs==512);
    uint32_t band=0,bandRows=0,cut=0,bandStart=0;
    if(releaseBands){bandRows=AscendC::ReadGmByPassDCache(starts+24);cut=RowCut(starts,0,bandRows);}
#endif
    for (uint32_t e = firstExpert; e < (lastExpert ? lastExpert : c.experts); ++e) {
        uint32_t begin;
        if constexpr (Sparse) {
            if (nextRow == rows) break;
            auto* ids = reinterpret_cast<__gm__ int32_t*>(workspace + l.expertIds);
            e = AscendC::ReadGmByPassDCache(ids + nextRow);
            begin = nextRow;
        } else begin = AscendC::ReadGmByPassDCache(starts + e);
        uint32_t end = AscendC::ReadGmByPassDCache(starts + e + 1);
        // Keep the first round of Cube assignments on the shorter gather frontier.
        // Later, coalesce only experts where a single tile removes a second W1 traversal.
        const uint32_t extent = end - begin;
        const uint32_t tileM = ReadyBand && assigned >= c.cores && extent > 128 && extent <= 192 ? 192U : 128U;
        const uint32_t tasks = (extent + tileM - 1) / tileM * columns;
        if constexpr(ReadyBand)assigned+=tasks;
        for (; task < tasks; task += c.cores) {
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            if(releaseBands)while(band<4 && cut<=begin+task/columns*tileM){PublishBand(8+band);bandStart=cut;if(++band<4)cut=RowCut(starts,band,bandRows);}
#endif
            uint32_t row = begin + task / columns * tileM, col = task % columns * 256;
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            // Keep each published FC1 band intact. Four M tiles can request the
            // same W1 column together; a partial or cross-band group keeps its old order.
            if(releaseBands && extent>3*tileM){
                const uint32_t tileBase=(task/columns)&~3U,firstRow=begin+tileBase*tileM;
                if(firstRow>=bandStart && firstRow+3*tileM<cut && firstRow+3*tileM<end){
                    const uint32_t q=task-tileBase*columns;
                    row=firstRow+(q&3U)*tileM;col=(q>>2)*256;
                }
            }
#endif
            uint32_t m = end - row < tileM ? end - row : tileM;
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
            // Keep all twenty original task ordinals (and every subsequent expert's rotation).
            // For selected columns one complete M<=192 substitutes both first-expert M128 slices.
            // With >=1024 rows, the earliest four-wave cut is beyond this expert.
            if constexpr(ReadyBand){if(releaseBands && e==0 && bandRows>=1024 && extent>128 && extent<=192 && (task%columns)%5>=0U){
                if(row!=begin)continue;
                m=extent;
            }}
#endif
            if constexpr (Wave) {
                timer.Detail(FinePoint::Gmm1ReadyBegin,e,row,col);
                GatherPacket::Wait(workspace,l,row,m,e);
                timer.Detail(FinePoint::Gmm1ReadyEnd,e,row,col);
                if (first) { timer.Mark(CyclePoint::FirstGmm1Start); first = false; }
            }
            auto a = Tensor<A>(workspace + l.a1 + uint64_t(row) * c.hidden / 2, tla::MakeLayout<A,Row>(m,c.hidden));
            auto b = Tensor<A>(w1 + uint64_t(e) * n * c.hidden / 2, tla::MakeLayout<A,NZ>(c.hidden,n));
            auto sa = Tensor<S>(workspace + l.sa1 + uint64_t(row) * scales,
                               tla::MakeMxScaleLayout<S,Row,false>(m,scales));
            auto sb = Tensor<S>(sf1 + (uint64_t(e) * n + col) * scales,
                               tla::MakeMxScaleLayout<S,Row,true>(scales,256U));
            auto out = Tensor<bfloat16_t>(workspace + l.y1 + uint64_t(row) * n * 2,
                                         tla::MakeLayout<bfloat16_t,Row>(m,n));
            auto at = tla::GetTile(a,tla::MakeCoord(0U,0U),tla::MakeShape(m,c.hidden));
            auto bt = tla::GetTile(b,tla::MakeCoord(0U,col),tla::MakeShape(c.hidden,256U));
            auto sat = tla::GetTile(sa,tla::MakeCoord(0U,0U),tla::MakeShape(m,scales));
            auto sbt = tla::GetTile(sb,tla::MakeCoord(0U,0U),tla::MakeShape(scales,256U));
            auto ct = tla::GetTile(out,tla::MakeCoord(0U,col),tla::MakeShape(m,256U));
            timer.Detail(FinePoint::Gmm1TileBegin,e,row,col);
#ifdef DEEPEP_SMALL_W1_DISPATCH
            if constexpr(LeadDispatch){
                if(first){auto gate=[&]() __aicore__ {rendezvous(e,row,col);};
                    mm(at,bt,ct,Catlass::GemmCoord{m,256U,c.hidden},sat,sbt,Catlass::EmptyClass{},gate);first=false;
                }else mm(at,bt,ct,Catlass::GemmCoord{m,256U,c.hidden},sat,sbt);
            }else mm(at,bt,ct,Catlass::GemmCoord{m,256U,c.hidden},sat,sbt);
#else
            mm(at,bt,ct,Catlass::GemmCoord{m,256U,c.hidden},sat,sbt);
#endif
            timer.Detail(FinePoint::Gmm1TileEnd,e,row,col);
        }
#ifdef DEEPEP_LIQUID_PRIVATE_ROWS
        if(releaseBands)while(band<4 && cut<=end){PublishBand(8+band);bandStart=cut;if(++band<4)cut=RowCut(starts,band,bandRows);}
#endif
        task -= tasks;
        if constexpr (Sparse) nextRow = end;
        if constexpr (Wave) {
            if (headExperts != 0 && e + 1 == headExperts) {
                // No later FIX writes target these rows. Retire this Cube's
                // complete gate/up stripes before sharing its ready word.
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                auto* ready = reinterpret_cast<__gm__ uint32_t*>(workspace + l.sc);
                timer.Mark(CyclePoint::Gmm1HeadPublish);
                AscendC::WriteGmBypassDCache(ready + AscendC::GetBlockIdx() * 16, 1U);
            }
        }
    }
#ifdef DEEPEP_SMALL_W1_DISPATCH
    if constexpr(LeadDispatch)if(first)rendezvous(c.experts,0,0);
#endif
}
#endif
}  // namespace MegaMoeLiquid
