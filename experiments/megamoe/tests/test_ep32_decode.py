"""Exercise EP32 specialization and compact scale windows without an NPU runtime."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("token_epoch", [False, True])
def test_ep32_bs512_arena(tmp_path, token_epoch):
    """Check real control/payload offsets and the last token's Combine storage."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    headers = {
        "kernel_tiling/kernel_tiling.h": "",
        "op_common/op_host/util/math_util.h": r"""
#pragma once
namespace Ops::Base {
template<class T> inline T CeilDiv(T a, T b) { return (a + b - 1) / b; }
template<class T> inline T CeilAlign(T a, T b) { return CeilDiv(a, b) * b; }
}
""",
    }
    for name, content in headers.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    combine = (ROOT / "csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_combine.hpp").read_text()
    state = combine[combine.index("struct HierarchicalCombineProgress"):combine.index("\n};") + 3]
    source = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include "csrc_ep32/arena.hpp"
using namespace MegaMoeImpl;
"""
    source += state
    source += r"""
int main() {
    static_assert(HIERARCHICAL_MAX_TOKENS == 512);
    static_assert(HIERARCHICAL_NATIVE_MAX_TOKENS == 256);
    static_assert(HierarchicalCombineProgress::capacity == 512);
    HierarchicalCombineProgress progress{};
    for (unsigned token = 0; token < 512; ++token) {
        progress.pendingTopkMasks[token] = 0xffffffffU;
        progress.tokens[token] = token;
    }
    for (int64_t tokens : {256, 257, 448, 512}) {
        for (int64_t experts : {11, 20, 128}) for (int64_t topk : {8, 32}) for (int64_t h : {4096, 8192}) {
            MegaMoeArenaOffsets out{};
            int64_t control, payload;
            const auto bytes = LayoutArena(32, experts, tokens, topk, h, 16, 0, 0, 0, out, control, payload);
            assert(bytes >= 16 * control + payload && bytes % (2 << 20) == 0);
            LayoutArena(32, experts, tokens, topk, h, 16, 0, 0, bytes, out, control, payload);
            const auto dump = EXCEPTION_DUMP_REGION_SIZE;
            assert(dump + out.compact + (2 * tokens + 1) * 4 <= dump + out.gather);
            assert(dump + out.gather + 32 * CalcRailTopkIdsSlotDataBytes(tokens, topk) <= dump + out.closure);
            const auto plain = CalcQuantTokenScaleBytes(h, 1, topk, false);
            const auto packet = Ops::Base::CeilDiv(plain, int64_t{480}) * 512;
            const auto row = CalcGatewayCombinePacketRowBytes(h);
            const int64_t offsets[] = {out.route, out.quant, out.combine, out.relay, out.packetSend,
                                      out.gateway, out.partialSend, out.partialRecv};
            const int64_t sizes[] = {Ops::Base::CeilAlign(tokens, int64_t{32}) * 4 * experts * 32,
                                    tokens * plain, tokens * topk * h * 2, tokens * packet, tokens * packet,
                                    tokens * topk * row, tokens * h * 4, tokens * h * 4};
            for (unsigned i = 0; i < 8; ++i) {
                const auto begin = dump + offsets[i], end = begin + sizes[i];
                assert(begin >= bytes - payload && begin % 512 == 0 && end <= bytes);
                if (i + 1 < 8) assert(end <= dump + offsets[i + 1]);
            }
            MegaMoeTilingData t{};
            t.bs = tokens; t.epWorldSize = 32; t.dispatchRanksPerNode = 16;
            t.topoType = TOPO_TYPE_MTE_ROCE; t.groupedMatmulMode = GROUPED_MATMUL_MODE_A8W4;
            t.blockAivNum = 56;
            assert(UseDecodeRailRouting(&t));
            t.aicNum = 28;
            t.h = h;
            t.hiddenDim = 3072;
            t.topK = topk;
            t.moeExpertPerRank = experts;
            auto owners = HierarchicalCombineOwnerCount(&t);
#ifdef DEEPEP_EP32_TOKEN_EPOCH
            if (h != 4096 || topk != 8 || experts != 20 || tokens < 448) continue;
            assert(owners == 28 && UnpermuteJobCount(&t) == 28);
            assert(PLAN_FLAG_SLOTS >= 98);
            assert(out.commit + 512 <= out.compact);
            const auto stride = PartialStride(h) * sizeof(float);
            assert(stride % 512 == 0 && stride >= h + 32);
            assert((tokens - 1) * stride + h + 32 <= tokens * h * 4);
            for (unsigned j=0; j<28; ++j) {
                assert(HierarchicalCombineLane(&t, 2*j+1)==j);
                assert(!IsHierarchicalCombineOwner(&t, 2*j));
            }
#else
            assert(owners == (tokens > 256 && h == 4096 && topk == 8 && experts == 20 ?
                              HIERARCHICAL_COMBINE_QPS : 16U));
#endif
            unsigned jobs = 0;
            for (unsigned j = 0; j < 56; ++j) {
                if (!IsHierarchicalCombineOwner(&t, j)) assert(UnpermuteJobIndex(&t, j) == jobs++);
            }
            assert(jobs == UnpermuteJobCount(&t));
            if (tokens >= 448 && h == 4096 && topk == 8 && experts == 20) {
                t.numMaxTokensPerRank = tokens;
                t.maxOutputSize = tokens * topk * 32;
                t.bf16Decode = true;
                WorkspaceInfo w(nullptr, &t);
                assert(w.flagRoutedFfnDonePtr && !w.sharedExpertResultPtr);
                assert(w.flagRoutedFfnDonePtr + 5 * INT_CACHELINE * sizeof(int32_t) ==
                       w.flagActivationToGmm2Ptr + w.flagResetElementCount * sizeof(int32_t));
            }
        }
    }
}
"""
    if token_epoch:
        source = "#define DEEPEP_EP32_TOKEN_EPOCH 1\n#define DEEPEP_EP32_PACK_GROUP 1\n" + source
    exe = tmp_path / "arena"
    subprocess.run([compiler, "-std=c++17", "-DDEEPEP_MEGAMOE_ROCE", "-I.", "-Icsrc",
                    f"-I{tmp_path}", "-x", "c++", "-", "-o", exe],
                   cwd=ROOT, input=source, text=True, check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("timer", [False, True])
def test_ep32_decode(tmp_path, timer):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    # Compile the production source generator with a recording launch backend.
    jit = (ROOT / "csrc/jit/mega_moe_jit.cpp").read_text()
    runs = (ROOT / "csrc/kernels/mega_moe_ep32/stage/mega_moe_combine_vf.hpp").read_text()
    assert runs.count("uint32_t TakeSlotRun(") == 1
    source = r"""
#include <array>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <utility>
#include "csrc/jit/mega_moe_jit.hpp"
#define __aicore__
#define DEEPEP_EP32_N256
#include "kernels/mega_moe/catlass_gmm/a8w4_k_plan.hpp"

"""
    source += runs[runs.index("__aicore__ inline uint32_t TakeSlotRun"):runs.index("constexpr AscendC::Reg::CastTrait GATEWAY_COMBINE_CAST_TO_FP32")]
    start = runs.index("__aicore__ inline uint32_t ConsecutiveSlots")
    source += runs[start:runs.index("\n}", start) + 2]
    source += r"""
namespace deepep::megamoe {
struct MteLaunchArgs { const unsigned char* tiling; };
void EnsureMegaJit() {}
std::string code;
int CompiledKernel(std::string, std::string src, bool, bool, bool) { code = src; return 0; }
void LaunchMte(int, unsigned, unsigned, void*, const MteLaunchArgs&, std::array<uint64_t,46>) {}
"""
    source += jit[jit.index("std::string MteParameters"):jit.index("// Fixed plan capacity")]
    source += jit[jit.index("std::string launch_ep32_jit"):jit.index("void launch_mega_moe_urma_jit")]
    source += r"""
}
using namespace deepep::megamoe;
using namespace deepep::megamoe_ep32;

template<unsigned K> void check_supply() {
    unsigned next = 0, loaded = 0;
    MegaMoeImpl::GmmKernel::CompactL1::Supply<K>(
        [&](unsigned i, bool refresh, bool prefetch) {
            assert(i == next && i < loaded && refresh == (i % 10 == 0));
            assert(prefetch == (i + 2 < K));
            ++next;
        },
        [&](unsigned begin, unsigned count) {
            assert(begin == next && begin == loaded && count && count <= 10);
            loaded += count;
        });
    assert(next == K && loaded == K);
    if constexpr (K > 1) check_supply<K-1>();
}

int main() {
    check_supply<32>();
    for (unsigned mask = 0; mask < 256; ++mask) for (unsigned limit : {2U, 6U, 32U}) {
        for (unsigned bits : {mask, mask << 24, mask * 0x01010101U}) {
            unsigned offset = 0;
            const auto span = ConsecutiveSlots(bits, offset);
            if (bits) {
                unsigned copy = bits, begin;
                unsigned length = TakeSlotRun(copy, begin);
                assert(offset == begin && span == (copy ? 0U : length));
            } else assert(!span);
            while (bits) {
                unsigned before = bits, start, k = 0;
                while (!(before & (1U << k))) ++k;
                unsigned n = TakeSlotRun(bits, start, limit);
                assert(start == k && n && n <= limit && n <= 32 - k);
                for (unsigned j = 0; j < n; ++j) before ^= 1U << (k + j);
                assert(before == bits && (n == limit || k+n == 32 || !(bits & (1U << (k+n)))));
            }
        }
    }
    static_assert(UseNativePlan(true, 0, false) && !UseNativePlan(true, 1, false));
    unsigned char data[368]{};
    auto has = [](const char* s) { return code.find(s) != std::string::npos; };
    static_assert(!LargeDirect(448,11,8,4096,1536,1) && !LargeDirect(256,20,8,4096,1536,0));
#ifndef DEEPEP_MEGAMOE_TIMER
    for (unsigned b : {448U,512U}) {
        assert(LargeDirect(b,20,8,4096,1536,0));
        Ep32Geometry large{20,8,4096,1536,0,true,SelectDecode(true,true,true,true),false,b};
        for (bool stats : {false,true}) {
            auto name = launch_ep32_jit(28,248*1024,nullptr,{data},false,true,true,stats,large);
            assert(name == "mega_moe_ep32_fp8_bs" + std::to_string(b) + "_n256_direct_i64" + (stats ? "_acc" : ""));
            assert(has("direct96/entry.hpp") && !has("EP32_FLEX"));
            assert(has("EP32_NATIVE_S 0U") && has("EP32_NATIVE_E 20U") && has("EP32_NATIVE_T 8U"));
            assert(has(b == 448 ? "DIRECT_BATCH 448U" : "DIRECT_BATCH 512U"));
        }
    }
#endif
    Ep32Geometry token{20,8,4096,1536,0,false,{},true,512,true,true};
    assert(launch_ep32_jit(28,248*1024,nullptr,{data},false,true,false,false,token)=="mega_moe_ep32_i8_token");
    assert(has("EP32_TOKEN_INT8") && has("EP32_PACKTAIL") && !has("EP32_NATIVE"));
    assert(!has("DEEPEP_EP32_BALANCED_PACKTAIL"));
    token.balancedPackTail = true;
    std::string single_schedule;
    for (unsigned b : {1U, 2U, 63U, 64U, 96U, 255U, 256U, 257U, 448U, 512U}) {
        token.batch = b;
        for (bool stats : {false,true}) {
            launch_ep32_jit(28,248*1024,nullptr,{data},false,true,false,stats,token);
            assert(has("DEEPEP_EP32_BALANCED_PACKTAIL") && has("EP32_TOKEN_INT8"));
            assert(has("EP32_ACCUMULATE")==stats);
            if (!stats) {
                if (single_schedule.empty()) single_schedule=code;
                assert(single_schedule==code);
            }
        }
    }
    for (unsigned b : {0U, 448U, 513U}) {
        token.batch=b;
        bool rejected=false;
        try {
            launch_ep32_jit(28,248*1024,nullptr,{data},false,b!=448,false,false,token);
        } catch (const std::invalid_argument&) { rejected=true; }
        assert(rejected);
    }
    token.balancedPackTail=false;
    token.tokenInt8=false;
    assert(launch_ep32_jit(28,248*1024,nullptr,{data},false,true,false,false,token)=="mega_moe_ep32_packtail");
    assert(!has("EP32_TOKEN_INT8"));
    Ep32Geometry shapes[] = {{13,6,5120,2304,1}, {12,3,5120,2304,1}, {1,1,1024,256,0},
                             {8,4,4096,1664,2}, {128,32,8192,4096,8}, {4,3,1088,384,1},
                             {13,6,2304,2304,1}};
    for (auto s : shapes) for (bool tiled : {false,true}) for (bool fp8 : {false,true}) {
        if (tiled && s.h % 256) continue;
        s.fp8 = fp8;
        std::string generic;
        for (unsigned b = 1; b <= 256; ++b) {
            bool fixed = fp8 && b == 96 && s.experts == 13 && s.h == 5120;
            bool direct = fixed && tiled;
#ifdef DEEPEP_MEGAMOE_TIMER
            direct = false;
#endif
            s.plan = SelectDecode(true, fp8, tiled,
                b == FixedBatch(s.experts, s.topk, s.h, s.intermediate, s.shared));
            auto name = launch_ep32_jit(28, 248*1024, nullptr, {data}, true, true, tiled, true, s);
            assert(s.plan.fixedBatch == fixed && s.plan.fixedLayout == direct);
            assert(has("direct96/entry.hpp") == direct && has("EP32_BS96") == fixed);
            assert(has("EP32_N256") == tiled && has("EP32_FLEX") == (tiled && !direct));
            assert(has("EP32_BF16_INPUT") == !fp8 && has("EP32_ACCUMULATE"));
            assert(has("EP32_STORE12") == tiled);
            assert(name.find("_i64_acc") != std::string::npos && has("SK_BIND("));
            if (b == 1) generic = code;
            assert((code != generic) == fixed);
        }
        s.plan = SelectDecode(false, fp8, tiled, true);
        launch_ep32_jit(28, 248*1024, nullptr, {data}, true, false, tiled, false, s);
        assert(!has("EP32_NATIVE") && !has("direct96/entry.hpp") && !has("EP32_ACCUMULATE"));
    }
}
"""
    exe = tmp_path / "decode"
    flags = ["-DDEEPEP_EP32_VEC3510", "-DDEEPEP_EP32_STORE12"]
    if timer:
        flags.append("-DDEEPEP_MEGAMOE_TIMER")
    subprocess.run([compiler, "-std=c++17", "-I.", "-Icsrc", *flags, "-x", "c++", "-", "-o", exe],
                   cwd=ROOT, input=source, text=True, check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("k", [256, 384, 1536, 1664, 2304, 4096, 5120, 8192])
def test_n256_scale_roundtrip(k):
    import numpy as np
    from deep_ep_experimental.megamoe.weights import _encode_scales

    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(k)
    # Two physical N tiles. Each projection chooses its own exponent width.
    original = [rng.integers(100, 100 + 2**bits if bits < 8 else 254, (1, 512, k // 64, 2), dtype=np.uint8)
                for bits in (2, 4, 8)]
    slots = [torch.from_numpy(a.copy()) for a in original]
    _encode_scales(slots)
    for bits, slot, expected in zip((2, 4, 8), slots, original):
        if k % 256:
            np.testing.assert_array_equal(slot.numpy(), expected)
            continue
        raw = slot.numpy().ravel()
        base = 0
        if bits < 8:
            assert raw[:4].tolist() == [100, int(bits == 2), 255, 1]
            base = raw[0]
            raw = raw[32:32 + raw.size // 2]
        restored = []
        start = 0
        for offset in range(0, k, 512):
            pairs = min(k - offset, 512) // 64
            count = pairs * 64 * bits
            data = raw.reshape(2, -1)[:, start:start + count]
            shifts = np.arange(0, 8, bits, dtype=np.uint8)
            values = ((data[..., None] >> shifts) & ((1 << bits) - 1)) + base
            restored.append(values.reshape(2, 16, pairs, 16, 2).transpose(0, 1, 3, 2, 4))
            start += pairs * (512 if bits == 8 else 256)
        np.testing.assert_array_equal(np.concatenate(restored, axis=3).reshape(expected.shape), expected)


def test_direct_lane_geometry(tmp_path):
    compiler = shutil.which('g++')
    if not compiler:
        pytest.skip('requires g++')
    code = r"""
#include <cassert>
#include "kernels/mega_moe_ep32/direct96/geometry.hpp"
using namespace MegaMoeImpl::Direct96;
template<class G> void check() {
    for (unsigned id = 0; id < G::hostExperts*2; ++id)
        assert(((id * G::rankMultiplier) >> G::rankShift) == id / G::experts);
    for (unsigned i=0; i<G::items; ++i)
        assert((((G::experts-1) << G::positionBits | i) & G::positionMask) == i);
}
int main(){
    static_assert(Original::row==5632 && Original::rail==2560 && Original::partial==20992);
    static_assert(Original::targets==64 && Original::needs==72);
    using A=Geometry<448,20,8,4096,1536>;
    using B=Geometry<512,20,8,4096,1536>;
    static_assert(A::laneRows==28 && B::laneRows==32 && B::positionMask==4095);
    static_assert(A::row==4608 && B::rail==16896 && B::slots==532);
    check<Original>();check<A>();check<B>();
}
"""
    exe = tmp_path/'direct_geometry'
    subprocess.run([compiler,'-std=c++17','-Icsrc','-x','c++','-','-o',exe],cwd=ROOT,input=code,text=True,check=True)
    subprocess.run([exe],check=True)


def test_ready_return_grouping(tmp_path):
    """Run the device batching code with a recording transport."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    header = (ROOT / "csrc/kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp").read_text()
    start = header.index("struct ReadyReturns {")
    code = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#define __aicore__
#define __ubuf__
using GM_ADDR = uint8_t*;
constexpr unsigned RETURN_BYTES=4128;
uint8_t rx[512*8192],tx[512*8192];
struct Mem {GM_ADDR combinePartialRecvPtr=rx,combinePartialSendPtr=tx;};
struct Params {Mem peermemInfo;};
int writes[512], calls;
void RocePutBytes(GM_ADDR dst,GM_ADDR src,unsigned bytes,unsigned peer,GM_ADDR,unsigned qp) {
    assert(dst-rx==src-tx && peer==16 && qp==8 && bytes%RETURN_BYTES==0);
    const auto n=bytes/RETURN_BYTES;
    assert(n==1 || n==2 || n==4);
    ++calls;
    for(unsigned i=0;i<n;++i) assert(++writes[(dst-rx)/RETURN_BYTES+i]==1);
}
"""
    code += header[start:header.index("\n};",start)+3]
    code += r"""
int main() {
    for(unsigned mask=1;mask<256;++mask) {
        if (__builtin_popcount(mask)>4) continue;
        std::array<unsigned,4> group{};
        unsigned count=0;
        for(unsigned i=0;i<8;++i) if(mask>>i&1) group[count++]=504+i;
        do {
            std::fill(writes,writes+512,0);
            calls=0;
            ReadyReturns batch;
            for(unsigned j=0;j<count;++j) batch.Add(group[j]);
            batch.Flush(Params{},7,16,nullptr);
            assert(!batch.used);
            for(unsigned i=0;i<8;++i)
                assert(writes[504+i]==int(mask>>i&1));
            if (mask==15) assert(calls==1);
            if (mask==7) assert(calls==2);
            if (mask==85) assert(calls==4);
        } while(std::next_permutation(group.begin(),group.begin()+count));
    }
}
"""
    exe = tmp_path/"ready"
    subprocess.run([compiler,"-std=c++17","-x","c++","-","-o",exe],input=code,text=True,check=True)
    subprocess.run([exe],check=True)


def test_ep32_remote_first_stripes(tmp_path):
    """Every source row must be sent once, including short and rotated tiles."""
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++17")
    header = (ROOT / "csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp").read_text()
    start = header.index("    template <class Job>\n    __aicore__ inline WorkRange RemoteFirst")
    code = r"""
#include <cassert>
#include <cstdint>
#define __aicore__
struct Job { uint32_t jobIndex, totalJobs; };
struct WorkRange { uint32_t start, count; };
struct Owner {
    struct { unsigned rankId; } commonConfig_;
""" + header[start:header.index("#endif", start)] + r"""
};
int main() {
    for (unsigned rank=0; rank<32; rank+=16)
    for (unsigned rows=0; rows<=256; ++rows)
    for (unsigned prefix=0; prefix<28; ++prefix) {
        unsigned hits[256]{};
        Owner owner{{rank}};
        for (unsigned i=0; i<28; ++i) {
            const Job job{i,28};
            const auto range=owner.RemoteFirst(job,rows,prefix);
            const int step=owner.RemoteStep(job);
            for (unsigned j=0; j<range.count; ++j) {
                const int t=int(range.start)+int(j)*step;
                assert(t>=0 && unsigned(t)<rows && ++hits[t]==1);
                assert((rank ? unsigned(t) : rows-1-t)/28==j);
            }
        }
        for (unsigned i=0; i<rows; ++i) assert(hits[i]==1);
    }
}
"""
    exe = tmp_path / "remote_stripes"
    subprocess.run([compiler, "-std=c++17", "-x", "c++", "-", "-o", exe], input=code, text=True, check=True)
    subprocess.run([exe], check=True)
