// Copyright (c) 2026, FlexBal contributors
#include <cassert>
#include <cstdint>
#include <cstdio>

#include "kernels/mega_moe/common/mega_moe_w8a8_replica_window.hpp"

namespace {
using MegaMoeBalance::ForwardReplicaWindow;
constexpr uint32_t home = 8, slots = 16, cubes = 32;

struct WaveEnd {
    uint32_t slot, row;
};

void CheckGuestPrefixes(uint32_t workers)
{
    using MegaMoeBalance::ForwardReplicaPrefixes;
    // Reuse the same physical slots after the launch boundary. Each
    // consumer must observe the new epoch, including partial publications.
    for (uint32_t epoch = 0; epoch < 3; ++epoch) {
        ForwardReplicaPrefixes prefix{}, otherCube{};
        uint32_t lines[cubes]{};
        for (uint32_t s = home; s < slots; s += 2) {
            assert(!prefix.Get(0, s) && !prefix.Get(1, s));
            for (uint32_t m = 0; m < 2; ++m) {
                const uint32_t full = m ? 14U : 7U;
                const uint32_t partial = 1U + epoch;
                for (uint32_t w = 0; w < workers; ++w) {
                    ForwardReplicaWindow::PublishLines(w, workers, cubes, [&](uint32_t i) {
                        lines[i] = (w + 1 == workers) ? partial : full;
                    });
                }
                uint32_t scans = 0;
                auto read = [&](uint32_t required) {
                    if (prefix.Get(m, s) < required) {
                        ++scans;
                        uint32_t minimum = UINT32_MAX;
                        for (const auto line : lines) {
                            assert(line >= required);
                            if (line < minimum) minimum = line;
                        }
                        prefix.Observe(m, s, minimum);
                    }
                    return prefix.Get(m, s);
                };
                assert(read(1) == partial);
                assert(read(partial) == partial && scans == 1);
                assert(prefix.Get(m, s) < partial + 1);
                assert(!otherCube.Get(m, s));
                assert(!prefix.Get(m, s - home));  // Rebased weight slot.
                assert(!prefix.Get(m, s + 1));     // A hole or a different guest.
                assert(prefix.Get(m ^ 1U, s) == (m ? 7U : 0U));
                ForwardReplicaWindow::PublishLines(workers - 1, workers, cubes,
                                                    [&](uint32_t i) { lines[i] = full; });
                assert(read(partial + 1) == full);
                for (uint32_t next = full; next > 0; --next) assert(read(next) == full);
                assert(scans == 2);
                if (s > home) {
                    assert(!prefix.Get(m, s - 2));
                    if (!m) assert(prefix.Get(1, s - 2) == 14U);  // W2 still lags W1.
                }
            }
        }
    }
}

void CheckGetRanges(uint32_t workers, uint32_t hidden, uint32_t ffn)
{
    using MegaMoeBalance::ForwardReplicaGetRows;
    using MegaMoeBalance::ForwardReplicaSlice;
    const bool window = MegaMoeBalance::UseForwardReplicaWindow(workers, hidden, ffn);
    const bool merge = window && DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE;
    for (uint32_t m = 0; m < 2; ++m) {
        const uint32_t rows = m ? hidden : ffn, depth = m ? ffn : hidden;
        const uint32_t step = ForwardReplicaGetRows(workers, hidden, ffn, m);
        assert(step % 256 == 0 && step <= (m ? 1024U : 512U) && (merge || step == 256));
        if (hidden == 3584 && ffn == 1792 && workers >= 16 && merge)
            assert(step == (m ? 1024U : 512U));
        // Include every possible prefix, short tail and forced catch-up range.
        for (uint32_t begin = 0; begin < rows; begin += 256) {
            for (uint32_t end = begin + 256; end <= rows; end += 256) {
                for (uint32_t scale = 0; scale < 2; ++scale) {
                    const uint32_t stride = scale ? depth / 32 : depth;
                    uint32_t next = begin * stride;
                    for (uint32_t row = begin; row < end; row += step) {
                        const uint32_t count = end - row < step ? end - row : step;
                        for (uint32_t w = 0; w < workers; ++w) {
                            const auto slice = ForwardReplicaSlice(count * stride, w, workers);
                            assert(row * stride + slice.offset == next);
                            assert(slice.bytes && slice.bytes % 32 == 0);
                            if (window) assert(slice.bytes <= 112 * 1024);
                            next += slice.bytes;
                        }
                        assert(next == (row + count) * stride);
                    }
                    assert(next == end * stride);
                }
            }
        }
    }
}

// Replay PlanWave's 6 x 256-row groups, padding each physical slot separately.
void BuildWaves(const uint32_t (&rows)[slots], WaveEnd (&waves)[23])
{
    WaveEnd p{};
    for (auto& end : waves) {
        assert(p.slot < slots);
        uint32_t groups = 0;
        while (p.slot < slots && groups < 6) {
            if (p.row < rows[p.slot]) {
                p.row += 256;
                ++groups;
            }
            if (p.row >= rows[p.slot]) {
                ++p.slot;
                p.row = 0;
            }
        }
        end = p;
    }
    assert(p.slot == slots);
}

// The same QP cannot carry two owners or projections across quiet. Track
// submitted and visible prefixes independently to detect gaps and rewrites.
void Check(const int32_t (&experts)[slots - home], const WaveEnd* waves, uint32_t count,
           uint32_t ffn, uint32_t hidden, uint32_t workers, bool r22 = false, uint32_t shortNode = UINT32_MAX)
{
    uint32_t lines[slots][2][cubes]{};
    for (uint32_t worker = 0; worker < workers; ++worker) {
        ForwardReplicaWindow window{home};
        uint32_t issued[slots][2]{}, visible[slots][2]{};
        uint32_t pending = UINT32_MAX;
        auto lookup = [&](uint32_t slot) {
            assert(home <= slot && slot < slots);
            return experts[slot - home];
        };
        for (uint32_t wave = 0; wave < count; ++wave) {
            const auto end = waves[wave];
            const uint32_t required = end.slot + (end.row != 0);
            for (int phase = 0; phase < 2; ++phase) {
                const bool before = phase == 0;
                const auto submit = [&](uint32_t s, int32_t e, uint32_t m, uint32_t a, uint32_t b) {
                    assert(e >= 0 && e == lookup(s) && m < 2);
                    assert(a == issued[s][m] && a < b && b <= (m ? hidden : ffn));
                    assert(a % 256 == 0 && b % 256 == 0);
                    assert(pending == UINT32_MAX || pending == 2 * s + m);
                    if (before) assert(s < required);
                    const uint32_t rows = m ? hidden : ffn;
                    if (s < required) {
                        assert(b == rows);  // Force the outstanding projection's full tail.
                    } else {
                        const bool local = shortNode != UINT32_MAX && uint32_t(e) / home / 8 == shortNode;
                        const uint32_t step = local ? (m ? 1024U : 256U) : (m ? 2048U : 512U);
                        assert(b == (a + step < rows ? a + step : rows));
                    }
                    if (m) assert(visible[s][0] == ffn);
                    for (uint32_t i = home; i < s; ++i) {
                        if (lookup(i) >= 0) assert(visible[i][1] == hidden);
                    }
                    issued[s][m] = b;
                    pending = 2 * s + m;
                };
                const auto retire = [&](uint32_t s, int32_t e, uint32_t m, uint32_t a, uint32_t b) {
                    assert(!before && e == lookup(s) && pending == 2 * s + m);
                    assert(a == visible[s][m] && a < b && b == issued[s][m]);
                    pending = UINT32_MAX;
                    visible[s][m] = b;
                    ForwardReplicaWindow::PublishLines(worker, workers, cubes, [&](uint32_t line) {
                        assert(lines[s][m][line] == a / 256);
                        lines[s][m][line] = b / 256;
                    });
                };
                window.Advance(before, end.slot, end.row, slots, ffn, hidden, lookup, submit, retire, shortNode);
                if (r22 && wave == 5 && before) {
                    assert(visible[8][0] == ffn && issued[8][1] == hidden);
                    assert(issued[9][0] == 0 && issued[9][1] == 0);
                }
            }
            if (r22 && wave == 1) assert(visible[8][0] == 512 && issued[8][0] == 1024);
            for (uint32_t s = home; s < required; ++s) {
                if (lookup(s) >= 0) assert(visible[s][0] == ffn && visible[s][1] == hidden);
            }
        }
        assert(pending == UINT32_MAX && window.slot == slots);
        // The last worker is deliberately late. No full-slot ready prefix
        // may be visible to a Cube while it has outstanding segments.
        for (uint32_t s = home; s < slots; ++s) {
            for (uint32_t m = 0; m < 2; ++m) {
                const uint32_t stripes = experts[s - home] < 0 ? 0 : (m ? hidden : ffn) / 256;
                for (uint32_t line = 0; line < cubes; ++line) {
                    assert(lines[s][m][line] == (line % workers <= worker ? stripes : 0));
                }
            }
        }
    }
}
}  // namespace

int main()
{
    using MegaMoeBalance::UseForwardReplicaWindow;
    using MegaMoeBalance::ForwardReplicaGetRows;
    static_assert(ForwardReplicaGetRows(15, 3584, 1792, 0) == 256);
    using MegaMoeBalance::ForwardReplicaOutstanding;
    constexpr bool window = DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW;
    constexpr bool merge = window && DEEPEP_MEGAMOE_W8A8_REPLICA_COALESCE;
    static_assert(ForwardReplicaGetRows(24, 7168, 2304, 0) == 256);
    static_assert(ForwardReplicaGetRows(24, 7168, 2304, 1) == (merge ? 1024 : 256));
    static_assert(ForwardReplicaGetRows(16, 7168, 2304, 1) == (merge ? 512 : 256));
    static_assert(ForwardReplicaGetRows(32, 7168, 2304, 0) == (merge ? 512 : 256));
    static_assert(ForwardReplicaGetRows(0, 3584, 1792, 1) == 256);
    static_assert(UseForwardReplicaWindow(24, 3584, 1792) == bool(DEEPEP_MEGAMOE_W8A8_REPLICA_WINDOW));
    static_assert(!UseForwardReplicaWindow(0, 3584, 1792));
    static_assert(UseForwardReplicaWindow(32, 7168, 2304) == window);
    static_assert(UseForwardReplicaWindow(32, 3584, 1536) == window);
    static_assert(!UseForwardReplicaWindow(15, 7168, 2304));
    static_assert(!UseForwardReplicaWindow(32, 3584, 1920));
    static_assert(!UseForwardReplicaWindow(32, 3584, 0));
    static_assert(ForwardReplicaOutstanding(24, 32, 3584, 1792) == (window ? 28 : 32 * 56));
    static_assert(ForwardReplicaOutstanding(24, 3, 7168, 2304) == (window ? 56 : 3 * 92));
    static_assert(ForwardReplicaOutstanding(15, 3, 7168, 2304) == 3 * 92);
    // EP32 P90, six M groups per wave. R22 first needs the replica partway
    // through wave 5. R6 finishes wave 8 exactly on the Home boundary.
    WaveEnd r22[23], r6[23];
    BuildWaves({1654, 2387, 452, 678, 64, 1993, 247, 284, 22867, 2142}, r22);
    BuildWaves({239, 288, 301, 29, 1046, 911, 9486, 6, 13051, 7411}, r6);
    assert(r22[5].slot == home && r22[5].row == 512);
    assert(r6[8].slot == home && r6[8].row == 0);
    using MegaMoeBalance::ForwardReplicaShortNode;
    constexpr auto node = ForwardReplicaShortNode(true, 32, 18, 8, home, slots, 3584, 1792);
    static_assert(node == 2);
    static_assert(ForwardReplicaShortNode(false, 32, 18, 8, home, slots, 3584, 1792) == UINT32_MAX);
    static_assert(ForwardReplicaShortNode(true, 32, 18, 8, 12, 24, 7168, 3072) == 2);
    static_assert(ForwardReplicaShortNode(true, 64, 18, 8, 6, 12, 7168, 3072) == 2);
    static_assert(ForwardReplicaShortNode(true, 16, 12, 8, 16, 32, 3584, 1792) == 1);
    static_assert(ForwardReplicaShortNode(true, 8, 3, 8, 8, 16, 3584, 1792) == UINT32_MAX);
    static_assert(ForwardReplicaShortNode(true, 32, 18, 4, home, slots, 3584, 1792) == UINT32_MAX);
    // P50corr rank 18 has enough home work to prefetch both full projections.
    WaveEnd r18[23];
    BuildWaves({774, 6241, 1567, 7032, 4087, 2569, 7548, 2312, 638}, r18);
    // Synthetic local/remote transitions across holes. Force W2 of the first
    // and W1 of the last guest, including the exact half-open slot boundary.
    constexpr int32_t mixed[] = {-1, 174, -1, 192, -1, -1, 191, -1};
    constexpr WaveEnd mixedWaves[] = {
        {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}, {9, 1536},
        {9, 3072}, {9, 4608}, {9, 6144}, {11, 0}, {11, 1536}, {14, 0}, {16, 0}};
    constexpr WaveEnd shortPrefix[] = {{8, 0}, {8, 1}, {12, 0}, {16, 0}};
    constexpr WaveEnd oneWave[] = {{16, 0}};
    constexpr int32_t holes[] = {1, -1, 522, 1016, -1, -1, -1, 9};
    for (uint32_t workers = 1; workers <= cubes; ++workers) {
        CheckGuestPrefixes(workers);
        Check({174, -1, -1, -1, -1, -1, -1, -1}, r18, 23, 1792, 3584, workers, false, node);
        Check(mixed, mixedWaves, 16, 1792, 3584, workers, false, node);
        Check(mixed, mixedWaves, 16, 1792, 3584, workers);
        CheckGetRanges(workers, 3584, 1792);
        CheckGetRanges(workers, 7168, 2304);
        CheckGetRanges(workers, 8192, 1024);
        Check({155, 156, -1, -1, -1, -1, -1, -1}, r22, 23, 1792, 3584, workers, true);
        Check({39, 35, -1, -1, -1, -1, -1, -1}, r6, 23, 1792, 3584, workers);
        Check({-1, -1, -1, -1, -1, -1, -1, -1}, oneWave, 1, 1792, 3584, workers);
        Check(holes, oneWave, 1, 256, 256, workers);
        Check(holes, shortPrefix, 4, 2560, 7168, workers);
        Check(holes, shortPrefix, 4, 2304, 7168, workers);
    }
    std::puts("PASS forward replica windows, per-slot quiet and all-worker prefix coverage");
}
