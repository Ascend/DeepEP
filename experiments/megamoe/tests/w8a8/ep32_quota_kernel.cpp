// Copyright (c) 2026, Lu Lu

// Build as a separate test library so the actual internal SIMT function runs
// on one device without exporting a test entry from the production library.
#include "moonep_rank.cpp"

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void test_ep32_quota(
    GM_ADDR sources, GM_ADDR allocation, GM_ADDR boundaries, int32_t rank)
{
#if defined(__NPU_DEVICE__)
    InitSocState();
    PlanningResource resource;
    auto scratch = resource.ubBuf.template GetBufferByByte<int32_t>(0);
    const int first = (get_block_idx() * get_subblockdim() + get_subblockid()) * 8;
    asc_vf_call<BuildEp32ProportionalBoundaries>(
        dim3(256), reinterpret_cast<__gm__ int32_t*>(sources),
        reinterpret_cast<__gm__ int32_t*>(allocation), reinterpret_cast<__gm__ int32_t*>(boundaries),
        (__ubuf__ int32_t*)scratch.GetPhyAddr(), first, rank);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
#endif
}

extern "C" __attribute__((visibility("default"))) void launch_ep32_quota(
    void* stream, uint8_t* sources, uint8_t* allocation, uint8_t* boundaries)
{
    for (int rank = 0; rank < 32; ++rank) {
        test_ep32_quota<<<32, 216 * 1024, stream>>>(
            sources, allocation, boundaries + rank * 256 * 32 * sizeof(int32_t), rank);
    }
}
