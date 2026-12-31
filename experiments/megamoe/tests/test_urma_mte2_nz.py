"""Exercise the device register shadow with recording intrinsics on a host."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_mte2_nz_writes_and_transfers(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("C++17 compiler unavailable")
    headers = Path(__file__).resolve().parents[1] / "csrc/kernels/mega_moe_urma/catlass_gmm"
    binary = tmp_path / "check_nz"
    source = r"""
#include <cassert>
#include <cstdint>
#define __aicore__
#define __gm__
#define __cbuf__
using half = uint16_t;
uint64_t spr;
int writes, transfers;
void set_mte2_nz_para(uint64_t bits) { ++writes; spr = bits; }
void copy_gm_to_cbuf_multi_nd2nz(int8_t*, int8_t*, int, uint64_t pitch, int cache,
                                int rows, int k, uint64_t next, bool small) {
    assert(spr == 0x0000008000010001ULL && pitch == 5120 && k == 256);
    assert(rows == (transfers % 2 ? 85 : 43) && !next && !cache && !small);
    ++transfers;
}
void copy_gm_to_cbuf_multi_nd2nz(half*, half*, int, uint64_t pitch, int cache,
                                int rows, int k, uint64_t next, bool small) {
    assert(spr == 0x0020000200010010ULL && pitch == 512 && next == 1024);
    assert(rows == 2 && k == 256 && !cache && !small);
    ++transfers;
}
void copy_gm_to_cbuf_multi_dn2nz(half*, half*, int, uint64_t pitch, int cache,
                                int rows, int k, uint64_t next, bool small) {
    assert(spr == 0x0020000200010010ULL && pitch == 72 && next == 4);
    assert(rows == 2 && k == 256 && !cache && !small);
    ++transfers;
}
#include "mte2_nz.hpp"
template<class T> struct Ptr { T* GetPhyAddr() const { return nullptr; } };
struct Descriptor {
    uint16_t ndNum = 16, dnNum = 16, nValue = 2, dValue = 256, srcDValue = 256;
    uint16_t srcNdMatrixStride = 512, srcDnMatrixStride = 2;
    uint16_t dstNzC0Stride = 2, dstNzNStride = 1, dstNzMatrixStride = 512;
};
int main() {
    UrmaMegaMoeImpl::GmmKernel::Mte2NzState state{};
    Ptr<uint8_t> a;
    for (int i = 0; i < 8; ++i) {
        state.Configure(1, 1, 128, 0);
        state.CopyA(a, a, 5120, 43, 256);
        state.CopyA(a, a, 5120, 85, 256);
    }
    assert(writes == 1 && transfers == 16);
    Ptr<half> scale;
    Descriptor desc;
    state.CopyScale<true>(scale, scale, desc);
    desc.srcDValue = 36;
    state.CopyScale<false>(scale, scale, desc);
    assert(writes == 2 && transfers == 18);
    state.Invalidate();
    state.CopyScale<false>(scale, scale, desc);
    assert(writes == 3 && transfers == 19);
    state.Configure(2, 1, 2, 32);
    state.Configure(2, 2, 2, 32);
    state.Configure(2, 2, 4, 32);
    state.Configure(2, 2, 4, 16);
    assert(writes == 7 && spr == 0x0010000400020002ULL);
}
"""
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(headers), "-x", "c++", "-", "-o", str(binary)],
        input=source,
        text=True,
        check=True,
    )
    subprocess.run([str(binary)], check=True)
