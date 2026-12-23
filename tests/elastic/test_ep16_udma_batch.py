# Copyright (c) 2026, Lu Lu

"""Exercise multi-SGE builders, deferred CQ batches and SDK epoch credit checks."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


ROOT = Path(__file__).resolve().parents[2]


def structs(source, *names):
    definitions = []
    for name in names:
        begin = source.index(f"struct {name} {{")
        definitions.append(source[begin : source.index("};", begin) + len("};")])
    return "\n".join(definitions) + "\n"


def public_contexts():
    header = (ROOT / "third-party/shmem/include/device/gm2gm/engine/shmem_device_udma.h").read_text()
    return structs(header, "aclshmemx_udma_qp_context_t", "aclshmemx_udma_qp_epoch_t", "aclshmemx_udma_qp_pending_t")


def run_cpp(tmp_path, source):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    path = tmp_path / "model.cpp"
    path.write_text(source)
    binary = tmp_path / "model"
    compiled = subprocess.run(
        [compiler, "-std=c++17", "-O1", "-fsanitize=address,undefined", str(path), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    executed = subprocess.run([str(binary)], capture_output=True, text=True)
    assert executed.returncode == 0, executed.stdout + executed.stderr


def test_sge_epoch_credit_and_context_mapping(tmp_path):
    dispatch = (ROOT / "deep_ep/include/deep_ep/impls/ep/dispatch_ep16.hpp").read_text()
    layout = (ROOT / "deep_ep/include/deep_ep/layout/ep/dispatch_ep16.hpp").read_text()
    sdk = (ROOT / "third-party/shmem/src/device/gm2gm/engine/shmem_device_udma.hpp").read_text()
    source = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#define __simt_vf__
#define __aicore__
#define __launch_bounds__(n)
#define __ubuf__
#define __gm__
#define ACLSHMEM_DEVICE
#define EP_DEVICE_ASSERT(x) assert(x)
constexpr bool ACLSHMEM_UDMA_SUPPORTED = true;
constexpr uint32_t ACLSHMEMX_UDMA_PREPARED_BB_BYTES = 64;
constexpr uint32_t ACLSHMEM_UDMA_AGGREGATE_CREDIT_GUARD = 10;
namespace shm { constexpr uint32_t UDMA_SQ_BASKBLK_CNT = 32768; }
namespace math {
template<class T> T min(T a, T b) { return std::min(a,b); }
template<class T> T align(T a, T b) { return (a+b-1)/b*b; }
template<class T> T max(T a, T b) { return std::max(a,b); }
}
constexpr uint32_t kCountProducerBegin = 40, kCountRelayBegin = 28, kCountRelayEnd = 36;
constexpr uint32_t kReceiverBegin = 24, kSenderCount = 8, EVENT_ID5 = 5;
constexpr uint32_t kEp16PhaseOffset = 32, kEp16PhaseStride = 512, kEp16CountWatermarkOffset = 65536;
constexpr uint64_t kEp16UrmaPeerBiasBytes = 1024;
enum Pipe { PIPE_V, PIPE_S };
template<Pipe From, Pipe To> static void ep16_sync(uint32_t) {
    assert(From == PIPE_V && To == PIPE_S);
}
struct { uint32_t x; } threadIdx;
struct aclshmemi_udma_queue_state_t { uint32_t sq_head, sq_tail, cqe_cnt, cq_tail; };
struct aclshmemi_udma_wq_ctx_t { uint64_t state_addr, buf_addr, db_addr; };
namespace AscendC {
enum class TPosition { VECOUT };
template<class T> struct LocalTensor {
    struct { uint8_t logicPos; uint64_t bufferAddr; } address_;
};
}
namespace __asc_aicore { template<class T> static void asc_dcci_single(T*) {} }
static void trap() { throw std::runtime_error("device trap"); }
static void dcci_cachelines(uint8_t*, uint32_t) {}
static uint32_t copies, waits, doorbells;
static aclshmemi_udma_queue_state_t* active_state;
static void aclshmemi_udma_copy_wqe_from_ub_async(
    uint8_t* dst, AscendC::LocalTensor<uint8_t>& src, uint32_t bytes, uint32_t) {
    assert(bytes && bytes % 64 == 0); ++copies;
    std::memcpy(dst, reinterpret_cast<void*>(src.address_.bufferAddr), bytes);
}
static void aclshmemi_udma_publish_queue_state(aclshmemi_udma_queue_state_t* s, uint32_t h, uint32_t c) {
    assert(copies && !waits && !doorbells); s->sq_head = h; s->cqe_cnt = c;
}
static void aclshmemi_udma_wait_wqe_copy_from_ub(uint32_t) { assert(copies); ++waits; }
static void st_dev(uint32_t value, uint32_t* address, uint32_t) {
    assert(waits == 1 && active_state->sq_head == value); *address = value; ++doorbells;
}
"""
    source += public_contexts()
    source += r"""
aclshmemx_udma_qp_pending_t aclshmemx_udma_qp_prepare_put_batch(
    aclshmemx_udma_qp_context_t&, uint8_t*, uint32_t, uint32_t, bool, uint32_t = 0U);
"""
    source += structs(sdk, "aclshmemi_udma_epoch_end_t", "aclshmemi_udma_epoch_state_t")
    source += cpp_functions(
        sdk,
        "aclshmemx_udma_qp_epoch_init",
        "aclshmemx_udma_qp_epoch_reclaim",
        "aclshmemx_udma_qp_epoch_record",
        "aclshmemx_udma_qp_submit_remote_epoch",
        "aclshmemx_udma_qp_prepare_put_batch",
        "aclshmemx_udma_qp_publish_put_batch",
        "aclshmemx_udma_qp_submit_put_batch",
    )
    source += cpp_functions(dispatch, "ep16_build_reorder_sge8_vf", "ep16_reorder_sge8_blocks")
    begin = layout.index("template <uint32_t Capacity>\nstruct Ep16PrepackPlan")
    source += layout[begin : layout.index("\nnamespace layout {", begin)]
    source += cpp_functions(dispatch, "ep16_build_contiguous_wqes_vf")
    source += r"""
namespace layout { struct Ep16UrmaQueueUBLayout { uint64_t remote_bases[8]; uint8_t headers[8][64]; }; }
static aclshmemi_udma_queue_state_t physical[32];
static aclshmemi_udma_wq_ctx_t physical_sq[32];
static std::vector<uint64_t> physical_rings[32];
static uint32_t physical_dbs[32];
static std::vector<uint32_t> mapped;
static uint64_t aclshmemx_udma_qp_identity(uint32_t, uint32_t qp) {
    return reinterpret_cast<uint64_t>(physical+qp);
}
static void aclshmemx_udma_qp_prepare_put(
    aclshmemx_udma_qp_context_t& c, uint8_t*, uint8_t*, uint32_t, uint32_t qp) {
    physical_rings[qp].resize(shm::UDMA_SQ_BASKBLK_CNT*8);
    physical_sq[qp] = {reinterpret_cast<uint64_t>(physical+qp),
                      reinterpret_cast<uint64_t>(physical_rings[qp].data()),
                      reinterpret_cast<uint64_t>(physical_dbs+qp)};
    c.opaque[0] = reinterpret_cast<uint64_t>(physical_sq+qp); mapped.push_back(qp);
}
"""
    begin = dispatch.index("class Ep16UrmaQueues {")
    source += dispatch[begin : dispatch.index("\n};", begin) + len("\n};")]
    source += r"""
int main() {
    constexpr uint32_t depth = shm::UDMA_SQ_BASKBLK_CNT, wire = 4608;
    struct Layout { enum : uint32_t { kCapacity = 512, kTokenWireBytes = wire }; };
    std::vector<uint64_t> ring(depth*8);
    aclshmemi_udma_queue_state_t state{};
    uint32_t sq_db = 0;
    aclshmemi_udma_wq_ctx_t sq{reinterpret_cast<uint64_t>(&state), reinterpret_cast<uint64_t>(ring.data()),
                             reinterpret_cast<uint64_t>(&sq_db)};
    active_state = &state;
    aclshmemx_udma_qp_context_t context{};
    auto prepare = [&] {
        context.opaque[0] = reinterpret_cast<uint64_t>(&sq);
        copies = waits = doorbells = 0;
    };
    for (uint32_t queues : {1U, 2U, 4U}) {
        uint64_t headers[32]{};
        for (uint32_t q=0; q<4; ++q) headers[q*8+5] = 0x2200000000ULL;
        uint32_t total = 0;
        for (uint32_t group=0; group<3; ++group) {
            uint64_t paired[32]{};
            for (threadIdx.x=0; threadIdx.x<128; ++threadIdx.x)
                ep16_build_contiguous_wqes_vf<Layout, true>(paired, headers, 0x1100000000ULL,
                                                           1024, group, 512, queues);
            for (uint32_t q=0; q<(queues == 4 ? 4U : 2U); ++q) {
                assert(paired[q*8+6] > 0 && paired[q*8+6] % wire == 0);
                assert(paired[q*8+5] - 0x2200000000ULL - 1024 == paired[q*8+7] - 0x1100000000ULL);
                total += paired[q*8+6]/wire;
            }
        }
        assert(total == 512);
    }
    for (uint32_t rows=1; rows<=512; ++rows) {
        const uint32_t n = (rows+7)/8, bb = ep16_reorder_sge8_blocks(rows);
        std::vector<uint32_t> tokens(rows);
        for (uint32_t i=0; i<rows; ++i) tokens[i] = (i*73)%512;
        std::vector<uint64_t> ub(n*24, UINT64_MAX);
        const uint64_t local = 0x1100000000ULL, remote = 0x2200000000ULL;
        uint32_t header[12]{};
        header[0] = 5U << 16; header[2] = 0x00123456;
        header[10] = uint32_t(remote); header[11] = remote >> 32;
        for (threadIdx.x=0; threadIdx.x<128; ++threadIdx.x)
            ep16_build_reorder_sge8_vf(reinterpret_cast<uint32_t*>(ub.data()), header,
                                      tokens.data(), local, 1024, 7, rows, wire);
        uint32_t block=0, consumed=0;
        while (consumed<rows) {
            auto* wqe = reinterpret_cast<uint32_t*>(ub.data())+block*16;
            const uint32_t sges = wqe[2] >> 24;
            assert(sges == std::min(8U, rows-consumed) && (wqe[2]&0xFFFFFF) == 0x123456);
            assert(wqe[0] == (5U << 16));
            assert((uint64_t(wqe[10]) | uint64_t(wqe[11]) << 32) ==
                   remote+1024+uint64_t(7+consumed)*wire);
            for (uint32_t s=0; s<sges; ++s) {
                assert((uint64_t(wqe[12+s*4]) | uint64_t(wqe[13+s*4]) << 32) == wire);
                assert((uint64_t(wqe[14+s*4]) | uint64_t(wqe[15+s*4]) << 32) ==
                       local+uint64_t(tokens[consumed+s])*wire);
            }
            consumed+=sges; block+=(48+sges*16+63)/64;
        }
        assert(block == bb);
        const auto saved = ub;
        for (uint32_t head : {0U, depth-1, depth-2, depth-3, UINT32_MAX-1}) {
            state = {head, head, 17, 17}; prepare();
            aclshmemx_udma_qp_submit_remote_epoch(context, reinterpret_cast<uint8_t*>(ub.data()), bb, 5);
            assert(state.sq_head == uint32_t(head+bb) && state.cqe_cnt == 17 && state.cq_tail == 17);
            assert(doorbells == 1 && waits == 1 && copies == ((head%depth)+bb>depth ? 2U : 1U));
            assert(context.opaque[0] == reinterpret_cast<uint64_t>(&sq) && ub == saved);
            for (uint32_t i=0; i<bb*8; ++i)
                assert(ring[(uint64_t(head%depth)*8+i)%(depth*8)] == ub[i]);
        }
    }
    aclshmemx_udma_qp_epoch_t epoch;
    aclshmemx_udma_qp_epoch_init(&epoch);
    uint64_t ub[8]{};
    uint32_t generation = UINT32_MAX-2;
    state = {UINT32_MAX-1, UINT32_MAX-1, 0, 0};
    // Record/reclaim three bank cycles, crossing both generation and SQ counter wrap.
    for (uint32_t i=0; i<1000; ++i) {
        aclshmemx_udma_qp_epoch_reclaim(&epoch, generation);
        const uint32_t old_tail = state.sq_tail, head = state.sq_head;
        prepare();
        aclshmemx_udma_qp_submit_remote_epoch(context, reinterpret_cast<uint8_t*>(ub), 1, 5);
        aclshmemx_udma_qp_epoch_record(&epoch, &context, 1, generation, generation);
        assert(state.sq_tail == old_tail && state.sq_head == uint32_t(head+1));
        // Same or older watermark is not a completion proof.
        aclshmemx_udma_qp_epoch_reclaim(&epoch, generation);
        aclshmemx_udma_qp_epoch_reclaim(&epoch, generation-1);
        assert(state.sq_tail == old_tail);
        generation = generation == UINT32_MAX ? 1 : generation+1;
    }
    aclshmemx_udma_qp_epoch_reclaim(&epoch, generation);
    assert(state.sq_head == state.sq_tail);
    auto* saved = reinterpret_cast<aclshmemi_udma_epoch_state_t*>(&epoch);
    // Future and stale SQ end records must never grant unsubmitted credits or regress a tail.
    for (uint32_t end : {101U, 19U, UINT32_MAX}) {
        state = {100, 20, 0, 0}; prepare();
        aclshmemx_udma_qp_epoch_record(&epoch, &context, 1, 10, 10);
        saved->entries[10%3][0].end_head = end;
        aclshmemx_udma_qp_epoch_reclaim(&epoch, 11);
        assert(state.sq_tail == 20 && !saved->valid_banks);
    }
    state = {100, 20, 0, 0}; prepare();
    aclshmemx_udma_qp_epoch_record(&epoch, &context, 1, 12, 12);
    try { aclshmemx_udma_qp_epoch_record(&epoch, &context, 1, 15, 12); assert(false); }
    catch (const std::runtime_error&) { assert(saved->generations[0] == 12 && state.sq_tail == 20); }
    try { aclshmemx_udma_qp_epoch_record(&epoch, &context, 16, 15, 13); assert(false); }
    catch (const std::runtime_error&) {}
    aclshmemx_udma_qp_epoch_reclaim(&epoch, 13);
    assert(state.sq_tail == 100);
    for (uint32_t count : {0U, 1U, depth-10, UINT32_MAX}) {
        state = {depth-11, 0, 0, 0}; prepare();
        try { aclshmemx_udma_qp_submit_remote_epoch(context, reinterpret_cast<uint8_t*>(ub), count, 5); assert(false); }
        catch (const std::runtime_error&) { assert(!copies && !doorbells && state.sq_head == depth-11); }
    }
    // Dispatch's logical Relay peer index maps to a single per-core SDK context.
    alignas(8) uint8_t workspace[70000]{};
    layout::Ep16UrmaQueueUBLayout queue_ub{};
    for (uint32_t peer=0; peer<8; ++peer) {
        Ep16UrmaQueues relay; mapped.clear();
        relay.init(&queue_ub, 8+peer, reinterpret_cast<uint64_t>(workspace), 0);
        relay.bind(peer, peer, 1000+peer);
        active_state = physical+8+peer; copies = waits = doorbells = 0;
        relay.submit_wqes(peer, reinterpret_cast<uint8_t*>(ub), 1, 1, true);
        relay.finish();
        assert(mapped == std::vector<uint32_t>{8+peer} && queue_ub.remote_bases[peer] == 1000+peer);
        assert(physical[8+peer].sq_head == 1 && physical[8+peer].sq_tail == 0);
        assert(physical[8+peer].cqe_cnt == 1 && physical[8+peer].cq_tail == 0);
    }
    Ep16UrmaQueues paired; mapped.clear();
    paired.init(&queue_ub, 0, reinterpret_cast<uint64_t>(workspace), 0);
    paired.bind(0, 8, 2000);
    for (uint32_t i=1; i<4; ++i) paired.bind(i, 8, 2000, i);
    for (uint32_t i=0; i<4; ++i) {
        active_state = physical+i; copies = waits = doorbells = 0;
        paired.submit_wqes(i, reinterpret_cast<uint8_t*>(ub), 1, 1, true);
    }
    paired.finish();
    assert((mapped == std::vector<uint32_t>{0,1,2,3}));
    // An empty Dispatch does not retire the previous operator's CQEs.
    Ep16UrmaQueues next;
    next.init(&queue_ub, 0, reinterpret_cast<uint64_t>(workspace), 0);
    next.finish();
    for (uint32_t i=0; i<4; ++i)
        assert(physical[i].sq_head == 1 && physical[i].cqe_cnt == 1 && physical[i].sq_tail == 0);
    // Preparing a paired WQE reserves credit but leaves its doorbell unpublished.
    Ep16UrmaQueues deferred;
    deferred.init(&queue_ub, 7, reinterpret_cast<uint64_t>(workspace), 0);
    deferred.bind(0, 8, 3000);
    active_state = physical+7; copies = waits = doorbells = 0;
    ub[0] = 5U << 16;
    deferred.prepare_one_wqe(0, reinterpret_cast<uint8_t*>(ub), true);
    assert(copies == 1 && !waits && !doorbells);
    assert(physical[7].sq_head == 1 && physical[7].cqe_cnt == 1 && physical[7].sq_tail == 0);
    assert(ub[0] == ((5U << 16) | (1U << 21)));
    deferred.publish_prepared_wqe(0);
    deferred.finish();
    assert(waits == 1 && doorbells == 1 && physical_dbs[7] == 1 && physical[7].cq_tail == 0);
}
"""
    run_cpp(tmp_path, source)


def test_prepared_queue_address_cache(tmp_path):
    sdk = (ROOT / "third-party/shmem/src/device/gm2gm/engine/shmem_device_udma.hpp").read_text()
    source = r"""
#include <cassert>
#include <cstdint>
#include <stdexcept>
#define __ubuf__
#define __gm__
#define ACLSHMEM_DEVICE
constexpr bool ACLSHMEM_UDMA_SUPPORTED = true;
constexpr uint32_t ACLSHMEMX_UDMA_PREPARED_HEADER_BYTES = 48, ACLSHMEMX_UDMA_PREPARED_SGE_BYTES = 16;
constexpr uint32_t ACLSHMEMX_UDMA_PREPARED_BB_BYTES = 64, ACLSHMEMX_UDMA_ODR_RO = 5;
namespace shm { constexpr uint32_t UDMA_SQ_BASKBLK_CNT = 32768; }
struct aclshmemi_sqe_ctx_t { uint64_t words[6]; };
struct aclshmemi_sge_ctx_t { uint64_t words[2]; };
struct aclshmemi_udma_queue_state_t { uint32_t sq_head, sq_tail, cqe_cnt, cq_tail; };
struct aclshmemi_udma_wq_ctx_t { uint64_t state_addr, buf_addr, db_addr; uint32_t wqe_size, depth; };
struct aclshmemi_udma_cq_ctx_t { uint64_t state_addr; };
struct aclshmemi_udma_addr_ctx_t { uint64_t heap_base, remote_mr_base; };
struct aclshmemx_udma_op_config_t { uint32_t cqe, se, fence, odr; };
enum class aclshmemi_udma_opcode_t { UDMA_OP_WRITE };
struct Info { uint32_t qp_num; uint64_t scq_ptr; } info;
struct Memory { uint64_t addr; } memory[4];
struct DeviceState { uint8_t* heap_base; } device;
static aclshmemi_udma_wq_ctx_t sq[4];
static aclshmemi_udma_cq_ctx_t cq[4];
static uint32_t translated;
static void trap() { throw std::runtime_error("device trap"); }
static Info* aclshmemi_udma_qp_info_fetch() { return &info; }
static Info* aclshmemi_udma_active_table(Info* value) { return value; }
static uint32_t aclshmemi_udma_compute_slot(uint32_t pe, uint32_t relay) {
    assert(pe < 2 && relay == UINT32_MAX); return pe;
}
static aclshmemi_udma_wq_ctx_t* aclshmemi_udma_get_qp_ctx(Info* value, uint32_t slot, uint32_t qp) {
    return sq + slot * value->qp_num + qp;
}
static Memory* aclshmemi_udma_get_mem_info(Info* value, uint32_t slot, uint32_t qp) {
    translated = slot * value->qp_num + qp; return memory + translated;
}
static DeviceState* aclshmemi_get_state() { return &device; }
template<class T, aclshmemi_udma_opcode_t Op, class Header, const aclshmemx_udma_op_config_t& Config>
static void aclshmemi_udma_fill_sqe_base_ctx(
    Header header, uint8_t* base, Memory* mem, uint32_t index, aclshmemi_udma_addr_ctx_t translation) {
    assert(Config.cqe == 0 && Config.odr == 5 && index == 0);
    assert(translation.heap_base == reinterpret_cast<uint64_t>(device.heap_base));
    assert(translation.remote_mr_base == mem->addr);
    header->words[0] = reinterpret_cast<uint64_t>(base);
}
"""
    source += public_contexts()
    source += cpp_functions(sdk, "aclshmemx_udma_qp_prepare_put", "aclshmemx_udma_qp_identity")
    source += r"""
int main() {
    info = {2, reinterpret_cast<uint64_t>(cq)};
    device.heap_base = reinterpret_cast<uint8_t*>(0x10000000ULL);
    aclshmemi_udma_queue_state_t states[4]{};
    for (uint32_t i=0; i<4; ++i) {
        states[i] = {UINT32_MAX-i, 0, 17+i, 0};
        sq[i] = {reinterpret_cast<uint64_t>(states+i), 0x20000000ULL+i*4096, 0x30000000ULL+i*64, 64, 32768};
        cq[i].state_addr = sq[i].state_addr; memory[i].addr = 0x40000000ULL+i*4096;
        aclshmemx_udma_qp_context_t context{};
        aclshmemi_sqe_ctx_t header{};
        auto* base = reinterpret_cast<uint8_t*>(0x50000000ULL+i*4096);
        aclshmemx_udma_qp_prepare_put(context, reinterpret_cast<uint8_t*>(&header), base, i/2, i%2);
        assert(translated == i && header.words[0] == reinterpret_cast<uint64_t>(base));
        assert(context.opaque[0] == reinterpret_cast<uint64_t>(sq+i));
        assert(aclshmemx_udma_qp_identity(i/2, i%2) == sq[i].state_addr);
    }
    sq[1].state_addr = sq[0].state_addr;
    assert(aclshmemx_udma_qp_identity(0,0) == aclshmemx_udma_qp_identity(0,1));
    aclshmemx_udma_qp_context_t context{};
    aclshmemi_sqe_ctx_t header{};
    assert(!aclshmemx_udma_qp_identity(0,2));
    try { aclshmemx_udma_qp_prepare_put(context, reinterpret_cast<uint8_t*>(&header), nullptr, 0, 2); assert(false); }
    catch (const std::runtime_error&) {}
    for (uint32_t invalid=0; invalid<3; ++invalid) {
        const auto saved_sq = sq[0]; const auto saved_cq = cq[0];
        if (invalid == 0) sq[0].state_addr = 0;
        if (invalid == 1) sq[0].wqe_size = 128;
        if (invalid == 2) sq[0].depth = 1024;
        try { aclshmemx_udma_qp_prepare_put(context, reinterpret_cast<uint8_t*>(&header), nullptr, 0, 0); assert(false); }
        catch (const std::runtime_error&) {}
        sq[0] = saved_sq; cq[0] = saved_cq;
    }
}
"""
    run_cpp(tmp_path, source)
