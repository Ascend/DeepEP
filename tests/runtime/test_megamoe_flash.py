"""Compile the actual MegaMoE route encoding and resident memory policy without an NPU SDK."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_flash_route_positions_and_resident_capacity(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("MegaMoE host policy checks require a C++17 compiler")
    common = Path(__file__).resolve().parents[2] / "experiments/megamoe/csrc/kernels/mega_moe/quantized/common"
    source = r"""
#include "aiv1_async_events.hpp"
#include "mega_moe_aiv1_ub_layout.hpp"
#include "mega_moe_route_tag.hpp"
#include "mega_moe_shared_policy.hpp"
#include "mega_moe_schedule_policy.hpp"
#include "mega_moe_wave_schedule.hpp"
using namespace MegaMoeOptimizedImpl;

// A tag replaces the first three fields, not the eight-word record. The
// other two words may still contain data from a previous, untagged launch.
constexpr bool checkRoute(uint32_t peer, uint32_t flat) {
    const uint32_t tag = PackRouteTag(peer, flat);
    uint32_t reads = 0;
    const auto route = CombineImpl::ReadCombineRoute(6U, [&](uint32_t field) {
        ++reads;
        return field == RANK_ID ? tag : 0xffffffffU;
    });
    return reads == 1 && route.dstRankId == peer && route.dstRow == flat;
}
constexpr bool checkTags() {
    for (uint32_t peer = 0; peer < 128; ++peer) {
        if (!checkRoute(peer, 0) || !checkRoute(peer, 6143) || !checkRoute(peer, 65535)) return false;
    }
    for (uint32_t flat = 0; flat < 1024 * 6; ++flat) {
        if (!checkRoute(flat % 64, flat)) return false;
    }
    return true;
}
static_assert(checkTags());
static_assert(PackRouteTag(13U, 100U * 6U + 4U) == 0x800d025cU);
static_assert(META_INFO_SIZE == 8U && WEIGHT_INDEX == 3U);
constexpr uint32_t legacy[META_INFO_SIZE] = {127U, 65535U, 31U, 0x3f800000U};
constexpr auto fallback = CombineImpl::ReadCombineRoute(32U, [](uint32_t field) { return legacy[field]; });
static_assert(fallback.dstRankId == 127U && fallback.dstRow == 65536U * 32U - 1U);

// Epoch, count and both flattened positions share a 32-bit word.
// The highest legal position is 256 tokens * 6 experts - 1.
constexpr bool roundTrip() {
    for (uint32_t i = 0; i < 1536; ++i) {
        const uint32_t one = PackFlashPositions(i, 0, false);
        const uint32_t two = PackFlashPositions(i, 1535 - i, true);
        if ((one >> 22) != 2 || (two >> 22) != 3) return false;
        if (FlashPosition(one | 0xff000000U, 0) != i) return false;
        if (FlashPosition(two | 0x80000000U, 0) != i || FlashPosition(two, 1) != 1535 - i) return false;
    }
    return true;
}
static_assert(roundTrip());

// Both halves carry the epoch even when the positions live in the
// separate route array. Validate the maximum flattened position and
// splits in the middle of a 3- or 4-element row.
constexpr bool checkWide() {
    constexpr uint32_t input[] = {0, 1, 1024, 1535};
    for (uint32_t epoch = 128; epoch < 256; ++epoch) {
        for (uint32_t n = 0; n <= 5; ++n) {
            auto words = PackFlashQuad(epoch << 24, n, input[0], input[1], input[2], input[3]);
            if ((words.low >> 24) != epoch || (words.high >> 24) != epoch) return false;
            auto payload = words.low & 0xffffffu;
            if (n == 0 || n > 4) {
                if (payload != n || (words.high & 0xffffffu)) return false;
                continue;
            }
            if (payload < FLASH_SINGLE || (payload >> 22) + 1 != n) return false;
            auto packed = FlashQuadPositions(words.low, words.high);
            for (uint32_t i = 0; i < n; ++i) {
                if (((packed >> (11*i)) & 2047u) != input[i]) return false;
            }
        }
    }
    uint32_t pair = 0xff000000U;
    if (!AppendFlashPair(pair,0) || !AppendFlashPair(pair,1535)) return false;
    if (AppendFlashPair(pair,1) || pair != (0xff000000U | PackFlashPositions(0,1535,true))) return false;
    return true;
}
static_assert(checkWide());
struct Shape {
    uint32_t moeExpertPerRank,numMaxTokensPerRank,bs,variableTokenCounts=0;
    uint32_t epWorldSize=64,aicNum=32,blockAivNum=64,h=5120,hiddenDim=4608,topK=6,sharedExpertNum=1;
    uint32_t groupedMatmulMode=GROUPED_MATMUL_MODE_A8W4,topoType=0;
};

// Exercise the real dispatch and shared-input guards independently of Flash.
constexpr bool checkGeneralPaths() {
    Shape t{2, 32768, 17, 1};
    t.h=1024; t.hiddenDim=1536; t.topK=2; t.sharedExpertNum=2;
    for (uint32_t ep=2; ep<=128; ep*=2) {
        t.epWorldSize=ep;
        if (FlashShape(&t) || !CanUseRouteTag(&t) || !CanReuseSharedInput(&t,true)) return false;
    }
    t.epWorldSize=129;
    if (CanUseRouteTag(&t)) return false;
    t.epWorldSize=8;
    t.numMaxTokensPerRank++;
    if (CanUseRouteTag(&t) || !CanReuseSharedInput(&t,true)) return false;
    t.numMaxTokensPerRank=0x80000001U;
    if (CanUseRouteTag(&t)) return false;
    t.numMaxTokensPerRank=1024;
    if (CanReuseSharedInput(&t,false) || !CanUseRouteTag(&t)) return false;
    t.h=1056;
    if (CanReuseSharedInput(&t,true)) return false;
    t.h=1024;
    t.sharedExpertNum=0;
    if (CanReuseSharedInput(&t,true) || !CanUseRouteTag(&t)) return false;
    t.sharedExpertNum=1;
    t.groupedMatmulMode=GROUPED_MATMUL_MODE_A8W8_NZ;
    return !CanUseRouteTag(&t) && !CanReuseSharedInput(&t,true);
}
static_assert(checkGeneralPaths());
static_assert(SharedActivationTiles(129,4608)==9 && SharedActivationTiles(256,4608)==9);
static_assert(SharedActivationTiles(257,4608)==18 && SharedActivationTiles(513,4608)==27);
static_assert(SharedWriterCount(SharedActivationTiles(1024,4608),32)==32);
static_assert(SharedWriterCount(SharedActivationTiles(257,768),8)==4);
static_assert(SharedWriterCount(SharedActivationTiles(1,512),32)==1);
static_assert(!GroupSharedPoll(3) && GroupSharedPoll(4) && GroupSharedPoll(32));

constexpr bool checkPoll() {
    for (uint32_t n=1; n<=32; ++n) {
        for (uint32_t missing=0; missing<n; ++missing) {
            uint32_t confirmed=0, reads=0;
            bool invalid=false;
            const bool ready=PollSharedLines(confirmed,n,[&](uint32_t line) {
                invalid |= line>=n;
                ++reads;
                return line==missing ? 0 : 1;
            });
            uint32_t tail=n-n%4;
            if (ready || invalid || confirmed!=(missing<tail ? missing-missing%4 : missing)) return false;
            uint32_t restart=confirmed;
            if (reads!=(missing<tail ? restart+4 : missing+1)) return false;
            if (!PollSharedLines(confirmed,n,[&](uint32_t line) {
                invalid |= line!=restart++;
                return 1;
            }) || invalid || confirmed!=n || restart!=n) return false;
        }
    }
    return true;
}
static_assert(checkPoll());

// Three peers per expert. Empty leading/middle experts, a multi-wave
// expert and a tail clipped inside the last expert by maxOutputSize.
constexpr bool checkPrefix() {
    constexpr uint32_t ends[]={0,0,0, 17,200,600, 600,600,600, 601,700,1000, 1001,1024,1025};
    auto read=[&](uint32_t i) { return ends[i]; };
    uint32_t used=0;
    auto a=PlanPrefixRange<256>(5,3,650,1,used,{},read);
    if (a.begin.expertIdx!=1 || a.end.tokenIndexInExpert!=256 || used!=1) return false;
    auto full=PlanPrefixRange<256>(5,3,650,1,used,a.end,read);
    if (full.end.globalTokenIndex!=256 || used!=1) return false;
    used=0;
    auto b=PlanPrefixRange<256>(5,3,650,3,used,a.end,read);
    if (b.end.globalTokenIndex!=600 || b.end.expertIdx!=2 || used!=2) return false;
    auto c=PlanPrefixRange<256>(5,3,650,3,used,b.end,read);
    if (c.begin.expertIdx!=3 || c.end.globalTokenIndex!=650 || c.end.expertIdx!=4 || used!=3) return false;
    used=0;
    auto empty=PlanPrefixRange<256>(5,3,650,1,used,c.end,read);
    return empty.begin.expertIdx==5 && empty.end.globalTokenIndex==650 && used==0;
}
static_assert(checkPrefix());

constexpr bool checkProtocols() {
    Shape six{6,160,32}, seven{7,186,128};
    if (FlashWideCounts(&six) || FlashWideCounts(&seven)) return false;
    ++six.numMaxTokensPerRank;
    ++seven.numMaxTokensPerRank;
    if (!FlashWideCounts(&six) || !FlashWideCounts(&seven)) return false;
    seven.variableTokenCounts = 1;
    if (FlashWideCounts(&seven)) return false;
    Shape reused{6,1025,256};
    if (!FlashDecode(&reused) || !FlashWideCounts(&reused)) return false;
    reused.bs = 257;
    if (FlashDecode(&reused) || !FlashPrefill(&reused) || !FlashWideCounts(&reused)) return false;
    reused.bs = 1025;
    return !IsFlashEp64(&reused) && FlashWideCounts(&reused);
}
static_assert(checkProtocols());
constexpr bool checkOwners(uint32_t e, uint32_t bs) {
    uint64_t peers = 0;
    for (uint32_t core = 0; core < 32; ++core) {
        if (FlashPeer(core,0,bs,e) != core) return false;
        peers |= 1ULL << core;
        peers |= 1ULL << FlashPeer(core,1,bs,e);
    }
    return peers == ~0ULL;
}
static_assert(checkOwners(6,32) && checkOwners(7,32) && checkOwners(7,33));
static_assert(FlashPeer(31,1,32,6)==32 && FlashPeer(31,1,32,7)==33 && FlashPeer(31,1,33,7)==63);

constexpr auto limit = Aiv1ResidentUbLayout::MaxBytes;
constexpr auto combine = Aiv1AsyncEvents::CombineSlots;
constexpr auto flash = FitAiv1Dispatch(5120, 64, 7, 1024, 6, 5312, combine, limit);
constexpr auto small = MakeAiv1ResidentUbLayout(5120,64,7,256,6,5312,combine);
static_assert(small.dispatchCopyBase - small.routeIndicesBase >= 64 * 16 * sizeof(uint32_t));
static_assert(flash.slots == 6 && flash.routeItems == 1024);

// The 128-row activation tile leaves less room for large route buffers.
// Keep all six copy slots and the largest aligned batch that still fits.
constexpr auto wide = FitAiv1Dispatch(8192, 64, 6, 8192, 6, 8480, combine, limit);
static_assert(wide.slots == 6 && wide.routeItems > 0 && wide.routeItems % 256 == 0);
static_assert(MakeAiv1ResidentUbLayout(8192, 64, 6, wide.routeItems, wide.slots, 8480, combine).end <= limit);
static_assert(MakeAiv1ResidentUbLayout(8192, 64, 6, wide.routeItems + 256, wide.slots, 8480, combine).end > limit);

constexpr auto large = FitAiv1Dispatch(8192, 128, 128, 8192, 6, 8480, combine, limit);
static_assert(large.slots == 1);
static_assert(MakeAiv1ResidentUbLayout(8192, 128, 128, large.routeItems, large.slots, 8480, combine).end <= limit);
"""
    check = tmp_path / "flash.cpp"
    check.write_text(source, encoding="utf-8")
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(common), "-c", str(check), "-o", str(tmp_path / "flash.o")],
        check=True,
        timeout=60,
    )
