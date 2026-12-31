// Adapted from benchmarks/liquid_e640/capi/liquid.asc (packTail).
// One projection tile per issue. The EP32 wave owns expert offsets and readiness.
#pragma once
namespace MegaMoeImpl::Liquid::Packed {
constexpr unsigned BSLOTS=2, ASLOTS=6, A0=131072U, FB0=512*1024-4096;
static_assert(A0+ASLOTS*208*256<=FB0 && A0+5*256*256<=FB0);
struct Mat { GM_ADDR x; GM_ADDR w; GM_ADDR s; GM_ADDR y; };
struct Range { unsigned start,count,stride; };
struct Rows {
    unsigned count;
    __aicore__ inline unsigned operator[](unsigned e) const {return e*count;}
};
template<pipe_t P,pipe_t Q> __aicore__ inline void give(unsigned i) {
    asc_sync_notify(P,Q,static_cast<event_t>(i));
}
template<pipe_t P,pipe_t Q> __aicore__ inline void take(unsigned i) {
    asc_sync_wait(P,Q,static_cast<event_t>(i));
}
#ifdef __DAV_C310_VEC__
// Four independent packed K32 planes. Each u16 lane handles two no-carry bytes.
template<unsigned W> __simd_vf__ inline void decode(__ubuf__ uint8_t* in, __ubuf__ uint16_t* meta,
                               __ubuf__ uint8_t* out, uint16_t shift) {
    auto u8=asc_create_mask_b8(PAT_ALL);
    auto u16=asc_create_mask_b16(PAT_ALL);
    vector_uint16_t mask,lowbyte,sign;
    vector_uint8_t nib;
    asc_duplicate_scalar(mask,uint16_t(15)); asc_duplicate_scalar(lowbyte,uint16_t(255));
    asc_duplicate_scalar(sign,uint16_t(0x8080)); asc_duplicate_scalar(nib,uint8_t(15));
    for(uint16_t i=0;i<W/8;++i) {
        vector_uint16_t s,m,a,b,t,v,c,d;
        vector_uint8_t x,y,p,q;
        asc_loadalign_brc_elem2datablock(s,meta+i*8);
        asc_loadalign_brc_elem2datablock(m,meta+W+i*8);
        asc_loadalign(x,in+i*256);
        asc_loadalign(y,in+W*32+i*256);

        asc_and(a,m,lowbyte,u16);
        asc_shiftright_scalar(c,m,int16_t(8),u16);
        asc_mul_scalar(a,a,uint16_t(257),u16);
        asc_mul_scalar(c,c,uint16_t(257),u16);

        asc_and(t,s,lowbyte,u16);
        asc_shiftright_scalar(v,s,int16_t(8),u16);

        b=a; d=c;
        asc_and(p,x,nib,u8); asc_and(q,y,nib,u8);
        asc_shiftright_scalar(x,x,int16_t(4),u8);
        asc_shiftright_scalar(y,y,int16_t(4),u8);
        asc_mula(a,reinterpret_cast<vector_uint16_t&>(p),t,u16);
        asc_mula(b,reinterpret_cast<vector_uint16_t&>(x),t,u16);
        asc_mula(c,reinterpret_cast<vector_uint16_t&>(q),v,u16);
        asc_mula(d,reinterpret_cast<vector_uint16_t&>(y),v,u16);
        asc_xor(a,a,sign,u16); asc_xor(b,b,sign,u16);
        asc_xor(c,c,sign,u16); asc_xor(d,d,sign,u16);
        asc_storealign(out+i*256,reinterpret_cast<vector_uint8_t&>(a),u8);
        asc_storealign(out+i*256+W*32,reinterpret_cast<vector_uint8_t&>(b),u8);
        asc_storealign(out+i*256+W*64,reinterpret_cast<vector_uint8_t&>(c),u8);
        asc_storealign(out+i*256+W*96,reinterpret_cast<vector_uint8_t&>(d),u8);
    }
}
struct Producer {

    static constexpr unsigned ahead=3;

    unsigned head=0,slot=0;
    __aicore__ inline void open() {
        for(unsigned i=0;i<4;++i){give<PIPE_V,PIPE_MTE2>(i);give<PIPE_MTE3,PIPE_V>(i);}
    }
    __aicore__ inline void close() {
        for(unsigned i=0;i<BSLOTS;++i) asc_sync_intra_wait(PIPE_MTE3,8+i);
        for(unsigned i=0;i<4;++i){take<PIPE_V,PIPE_MTE2>(i);take<PIPE_MTE3,PIPE_V>(i);}
    }
    template<unsigned W> __aicore__ inline void emit(unsigned seq) {
        const unsigned bank=seq&3, half=seq&1;

        auto* data=(__ubuf__ uint8_t*)(uintptr_t)(bank*17408U);
        auto* param=(__ubuf__ uint16_t*)(data+16384U);
        auto* result=(__ubuf__ uint8_t*)(uintptr_t)(69632U+32768U*bank);

        take<PIPE_MTE2,PIPE_V>(bank);
        take<PIPE_MTE3,PIPE_V>(bank);
        asc_vf_call<decode<W>>(data,param,result,uint16_t(8*half));
        give<PIPE_V,PIPE_MTE2>(bank);
        give<PIPE_V,PIPE_MTE3>(bank); take<PIPE_V,PIPE_MTE3>(bank);
        if(!half) asc_sync_intra_wait(PIPE_MTE3,8+slot);
        asc_copy_ub2l1((__cbuf__ void*)(uintptr_t)(slot*65536U+half*W*128U),result,1,W*4U,0,0);
        give<PIPE_MTE3,PIPE_V>(bank);
        if(half) {
            asc_sync_intra_arrive(PIPE_MTE3,slot);
            slot=slot+1==BSLOTS?0:slot+1;
        }
    }
    template<unsigned N,unsigned K,unsigned W=256,unsigned Start=0>
    __aicore__ inline void run(Mat mat,Range range) {
        for(unsigned j=0;j<range.count;++j) {
            unsigned t=range.start+range.stride*j;
            unsigned e=t/(N/256),col=t%(N/256);

            auto* w=mat.w+t*(K/128*17408U);

            for(unsigned i=0;i<K/128;++i,++head) {
                unsigned bank=head&3;
                take<PIPE_V,PIPE_MTE2>(bank);

                auto* dst=(__ubuf__ uint8_t*)(uintptr_t)(bank*17408U);
                if constexpr(W!=256) {
                    auto* src=w+i*17408;
                    asc_copy_gm2ub_align(dst,src+Start*32,2,W*32,0,0,false,
                                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,8192,W*32);
                    asc_copy_gm2ub_align(dst+16384,src+16384+Start*2,2,W*2,0,0,false,
                                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,512,W*2);
                } else asc_copy_gm2ub_align(dst,w+i*17408,1,17408,0,0,false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,17408,17408);

                give<PIPE_MTE2,PIPE_V>(bank);
                if(head>=ahead) emit<W>(head-ahead);
            }
        }
    }
    template<unsigned W=256> __aicore__ inline void drain(){for(unsigned i=head-ahead;i<head;++i)emit<W>(i);head=0;}
};


#else
struct Consumer {
    unsigned slot=0,bank=0,fix=0;
    __aicore__ inline void open() {
        asc_set_mmad_direction_n();
        asc_set_l0c_copy_nz_para(1,0,0);
        for(unsigned i=0;i<BSLOTS;++i)asc_sync_intra_arrive(PIPE_MTE1,8+i);
        for(unsigned i=0;i<ASLOTS;++i)give<PIPE_MTE1,PIPE_MTE2>(i);
        for(unsigned i=0;i<2;++i){give<PIPE_M,PIPE_MTE1>(i);give<PIPE_FIX,PIPE_MTE2>(i);}
    }
    __aicore__ inline void close() {
        for(unsigned i=0;i<ASLOTS;++i)take<PIPE_MTE1,PIPE_MTE2>(i);
        for(unsigned i=0;i<2;++i){take<PIPE_M,PIPE_MTE1>(i);take<PIPE_FIX,PIPE_MTE2>(i);}
        asc_set_mmad_direction_m();
    }
    template<unsigned K>
    __aicore__ inline void fetch(__gm__ int8_t* x,unsigned rows,unsigned i,unsigned b) {
        take<PIPE_MTE1,PIPE_MTE2>(b);
        asc_copy_gm2l1_nd2nz((__cbuf__ int8_t*)(uintptr_t)(A0+b*(rows<=208?208U:256U)*256U),x+i*256,K,
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,rows,256,0,false);
        give<PIPE_MTE2,PIPE_MTE1>(b);
    }
    template<unsigned N,unsigned K,unsigned W=256,unsigned Start=0>
    __aicore__ inline void run(Mat mat,Range range,Rows starts) {

        // Fixed E640: rows differ by at most one and the aligned M pitch is constant.
        static_assert(ASLOTS>1 && ASLOTS<=6);
        // Each call consumes all A credits before the next expert may change pitch.
        const unsigned slots = starts.count<=208 ? ASLOTS : 5;
        bank=0;
        unsigned next=bank;
        const unsigned firstE=range.start/(N/256);
        const unsigned firstM=starts[firstE], firstRows=starts[firstE+1]-firstM;
        asc_set_gm2l1_nz_para(1,1,(firstRows+15)/16*16,0);
        for(unsigned i=0;i<slots-1;++i) {
            fetch<K>((__gm__ int8_t*)mat.x+firstM*K,firstRows,i,next);
            next=next+1==slots?0:next+1;
        }

        for(unsigned j=0;j<range.count;++j) {
            unsigned t=range.start+range.stride*j;
            unsigned e=t/(N/256),col=t%(N/256)*256+Start;
            unsigned m=starts[e],rows=starts[e+1]-m,mb=(rows+15)/16;
            auto* x=(__gm__ int8_t*)mat.x+m*K;
            auto* acc=(__cc__ int32_t*)0;
            auto* scale=(__cbuf__ void*)(uintptr_t)(FB0+fix*2048);

            auto* q=mat.s+(e*N+col)*8;

            take<PIPE_FIX,PIPE_MTE2>(fix);
            asc_copy_gm2l1_align((__cbuf__ uint8_t*)scale,q,1,W*8,0,0,false,asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,W*8,W*8);
            give<PIPE_MTE2,PIPE_FIX>(fix);

            unsigned nextE=(j+1<range.count ? t+range.stride : t)/(N/256);
            unsigned nx=starts[nextE], nr=starts[nextE+1]-nx;
            constexpr bool reuse=false,hold=false;

            for(unsigned i=0;i<K/256;++i) {
                if(!reuse && i+slots-1<K/256) {
                    fetch<K>(x,rows,i+slots-1,next);next=next+1==slots?0:next+1;
                }

                else if(j+1<range.count) {
                    fetch<K>((__gm__ int8_t*)mat.x+nx*K,nr,i+slots-1-K/256,next);
                    next=next+1==slots?0:next+1;
                }

                auto* a=(__cbuf__ int8_t*)(uintptr_t)(A0+bank*(rows<=208?208U:256U)*256U);
                auto* b=(__cbuf__ int8_t*)(uintptr_t)(slot*65536U);
                if(!reuse) take<PIPE_MTE2,PIPE_MTE1>(bank);

#pragma unroll
                for(unsigned p=0;p<2;++p) {
                    auto* l=(__ca__ int8_t*)(uintptr_t)(p*32768U);
                    auto* r=(__cb__ int8_t*)(uintptr_t)(p*32768U);
                    take<PIPE_M,PIPE_MTE1>(p);
                    asc_copy_l12l0a(l,a,0,p*4,mb,4,mb,mb);
                    if(!p) asc_sync_intra_wait(PIPE_MTE1,slot);
                    asc_copy_l12l0b(r,b,0,p*4,W/16,4,W/16,W/16);
                    if(p) {
                        asc_sync_intra_arrive(PIPE_MTE1,8+slot);
                        if(!hold) give<PIPE_MTE1,PIPE_MTE2>(bank);
                    }
                    give<PIPE_MTE1,PIPE_M>(p); take<PIPE_MTE1,PIPE_M>(p);
                    bool last=i+1==K/256 && p;
                    asc_mmad(acc,l,r,rows,128,W,last?asc_unit_flag_mode::ENABLE_UPDATE:
                        asc_unit_flag_mode::ENABLE_KEEP,true,false,i==0&&!p);
                    give<PIPE_M,PIPE_MTE1>(p);
                }
                bank=bank+1==slots?0:bank+1;
                slot=slot+1==BSLOTS?0:slot+1;
            }
            take<PIPE_MTE2,PIPE_FIX>(fix);
            asc_copy_l12fb((__fbuf__ void*)0,scale,1,W/8,0,0);
            asc_set_l0c_copy_config(0,0,false);
            asc_sync_pipe(PIPE_FIX);
            asc_copy_l0c2gm((__gm__ bfloat16_t*)mat.y+m*N+col,acc,W,rows,N,mb*16,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,asc_unit_flag_mode::ENABLE_UPDATE,
                asc_quant_mode::VQS322BF16_PRE,asc_relu_pre_mode::NONE,false,true,false,false);
            give<PIPE_FIX,PIPE_MTE2>(fix);fix^=1;
        }
    }
};



#endif
struct Pipeline {
#ifdef __DAV_C310_VEC__
    Producer engine;
#else
    Consumer engine;
#endif
    __aicore__ inline void Begin() {engine.open();}
    __aicore__ inline void End() {engine.close();}
    __aicore__ inline void Produce(GM_ADDR weights, GM_ADDR meta, unsigned n, unsigned k, unsigned col, unsigned cols) {
#ifdef __DAV_C310_VEC__
        if (cols!=256 || col%256) trap();
        Mat mat{nullptr,weights,meta,nullptr};
        Range tile{col/256,1,1};
        if (k==4096) engine.run<3072,4096>(mat,tile);
        else engine.run<4096,1536>(mat,tile);
        engine.drain();
#endif
    }
    __aicore__ inline void Compute(GM_ADDR x, GM_ADDR meta, GM_ADDR y, unsigned n, unsigned k, unsigned m,
                                   unsigned col, unsigned outCol, unsigned rows, unsigned cols) {
#ifdef __DAV_C310_CUBE__
        if (rows>256 || cols!=256 || col%256 || outCol!=col) trap();
        Mat mat{x+m*k,nullptr,meta+(k/32-8)*n,y+m*n*2};
        Range tile{col/256,1,1};
        if (k==4096) engine.run<3072,4096>(mat,tile,{rows});
        else engine.run<4096,1536>(mat,tile,{rows});
#endif
    }
};
} // namespace MegaMoeImpl::Liquid::Packed
