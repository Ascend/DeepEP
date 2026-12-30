# Copyright (c) 2026, FlexBal contributors
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("fast_path", [0, 1])
def test_bf16_first_peer_band_matches_whole_slice_cursor(tmp_path, fast_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[4]
    source = tmp_path / "peer_band.cpp"
    binary = tmp_path / "peer_band"
    source.write_text(r"""
#include <array>
#include <cassert>
#include <random>
#include "experiments/megamoe/csrc/kernels/mega_moe/common/mega_moe_bf16_first_peer_band.hpp"

struct Counts {
    std::array<uint32_t, 32> values{};
    uint32_t Get(uint32_t source) const { return values[source]; }
};
int main()
{
    using namespace MegaMoeImpl;
    using MegaMoeBF16Impl::Wave::SelectFirstPeerBand;
    std::mt19937 random(982461);
    for (uint32_t rank = 0; rank < 32; ++rank) {
        for (uint32_t expert = 0; expert < 16; ++expert) {
            for (uint32_t rows = 0; rows <= 64; ++rows) {
                Counts counts;
                for (uint32_t row = 0; row < rows; ++row) {
                    const auto peer = rows % 3 == 0 ? row % 32 : (rows % 3 == 1 ? random() % 32 : rank);
                    ++counts.values[peer];
                }
                const auto limits = GetPeerRowLimits(counts, 32);
                PeerTransferCursor<Counts> reference(counts, limits, 0, rows, 0, rows, 32, rank, 8);
                std::array<int, 64> expected{};
                PeerTransfer span{};
                while (reference.Next(span)) {
                    assert(span.sourceOrdinalBegin == 0);
                    for (uint32_t i = 0; i < span.rowCount; ++i) expected[span.destinationRow + i] = span.sourceRank;
                }
                std::array<int, 64> writers{};
                std::array<int, 32> peerWriters{};
                for (uint32_t worker = 0; worker < 32; ++worker) {
                    const auto band = SelectFirstPeerBand(counts, expert, worker, rank);
                    assert(band.begin + band.rows <= rows);
                    if (!band.rows) continue;
                    PeerTransferCursor<Counts> actual(counts, limits, 0, rows, band.begin, band.begin + band.rows,
                                                      32, rank, 8);
                    while (actual.Next(span)) {
                        assert(span.sourceOrdinalBegin == 0 && span.rowCount == counts.Get(span.sourceRank));
                        ++peerWriters[span.sourceRank];
                        for (uint32_t i = 0; i < span.rowCount; ++i) {
                            const uint32_t row = span.destinationRow + i;
                            assert(row < rows && expected[row] == static_cast<int>(span.sourceRank));
                            ++writers[row];
                        }
                    }
                }
                for (uint32_t row = 0; row < rows; ++row) assert(writers[row] == 1);
                for (uint32_t peer = 0; peer < 32; ++peer) assert(peerWriters[peer] == (counts.Get(peer) != 0));
            }
        }
    }
}
""")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-DMEGAMOE_PREFILL_PEER_FAST_PATH={fast_path}",
            f"-I{root}",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=90)
