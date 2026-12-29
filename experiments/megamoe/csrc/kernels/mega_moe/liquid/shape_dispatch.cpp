#include "layout.hpp"
extern "C" void mega_moe_liquid_kept_do(uint32_t blocks, void* stream, uint8_t* peers, uint8_t* scratch, uint8_t* x, uint8_t* xScale,
uint8_t* ids, uint8_t* probabilities, uint8_t* w1, uint8_t* sf1, uint8_t* w2, uint8_t* meta2,
uint8_t* s1, uint8_t* smooth, uint8_t* y, uint8_t* stats, uint8_t* cycles,
bool ids64, MegaMoeLiquid::Config config);
extern "C" void mega_moe_liquid_small_do(uint32_t blocks, void* stream, uint8_t* peers, uint8_t* scratch, uint8_t* x, uint8_t* xScale,
uint8_t* ids, uint8_t* probabilities, uint8_t* w1, uint8_t* sf1, uint8_t* w2, uint8_t* meta2,
uint8_t* s1, uint8_t* smooth, uint8_t* y, uint8_t* stats, uint8_t* cycles,
bool ids64, MegaMoeLiquid::Config config);
extern "C" void mega_moe_liquid_large_do(uint32_t blocks, void* stream, uint8_t* peers, uint8_t* scratch, uint8_t* x, uint8_t* xScale,
uint8_t* ids, uint8_t* probabilities, uint8_t* w1, uint8_t* sf1, uint8_t* w2, uint8_t* meta2,
uint8_t* s1, uint8_t* smooth, uint8_t* y, uint8_t* stats, uint8_t* cycles,
bool ids64, MegaMoeLiquid::Config config);
extern "C" void mega_moe_liquid_kernel_do(uint32_t blocks, void* stream, uint8_t* peers, uint8_t* scratch, uint8_t* x, uint8_t* xScale,
uint8_t* ids, uint8_t* probabilities, uint8_t* w1, uint8_t* sf1, uint8_t* w2, uint8_t* meta2,
uint8_t* s1, uint8_t* smooth, uint8_t* y, uint8_t* stats, uint8_t* cycles,
bool ids64, MegaMoeLiquid::Config config) {
    const bool shape=!ids64 && config.rotate==256 && config.world==16 && config.topk==8 && config.experts==24 && config.hidden==3840 && config.intermediate==1280;
    if(shape && config.bs==10 && config.cores==28)mega_moe_liquid_small_do(blocks,stream,peers,scratch,x,xScale,ids,probabilities,w1,sf1,w2,meta2,s1,smooth,y,stats,cycles,ids64,config);
    else if(shape && config.cores==28 && (config.bs==448 || config.bs==512))mega_moe_liquid_large_do(blocks,stream,peers,scratch,x,xScale,ids,probabilities,w1,sf1,w2,meta2,s1,smooth,y,stats,cycles,ids64,config);
    else mega_moe_liquid_kept_do(blocks,stream,peers,scratch,x,xScale,ids,probabilities,w1,sf1,w2,meta2,s1,smooth,y,stats,cycles,ids64,config);
}
