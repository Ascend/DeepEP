// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_cube_schedule.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_dw1_ready.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_early_dx.hpp"

namespace {
using namespace MegaMoeTrainW8A8;
constexpr uint32_t kOwnerDxCols = 3584 / 256;
constexpr uint32_t kDw1Tiles200B = 196;

void CheckWeightRotation()
{
    static_assert(FitsWeightRotation(32, 3584, 1792));
    static_assert(FitsWeightRotation(32, 4352, 512));
    static_assert(FitsWeightRotation(32, 7168, 3072));
    static_assert(FitsWeightRotation(32, 7168, 2560));
    static_assert(FitsWeightRotation(32, 5120, 2304));
    static_assert(!FitsWeightRotation(32, 6144, 2048));
    static_assert(!FitsWeightRotation(32, 3584, 1920));
    static_assert(!FitsWeightRotation(16, 3584, 1792));
    // Verify generalized WeightStartForShape bijectively covers all tiles for DS Pro (rem=16), P1 (rem=24), Flash (rem=20).
    for (uint32_t dw2Tiles : {336U, 280U, 180U}) {
        const uint32_t rem = dw2Tiles % 32U;
        for (uint32_t order = 0; order < 16; ++order) {
            for (bool dw1 : {false, true}) {
                const uint32_t tiles = dw1 ? 2U * dw2Tiles : dw2Tiles;
                std::vector<int> hits(tiles);
                for (uint32_t cube = 0; cube < 32; ++cube) {
                    const uint32_t first = WeightStartForShape(cube, order, dw1, rem);
                    for (uint32_t job = first; job < tiles; job += 32) ++hits[job];
                }
                for (auto n : hits) assert(n == 1);
            }
        }
    }
    std::array<int, 32> heavyRemainders{};
    for (uint32_t order = 0; order < 32; ++order) {
        for (bool dw1 : {false, true}) {
            const uint32_t tiles = dw1 ? kDw1Tiles200B : 98U;
            std::vector<int> hits(tiles);
            for (uint32_t cube = 0; cube < 32; ++cube) {
                const uint32_t first = WeightStart200B(cube, order, dw1);
                if (order < 5 && first < tiles % 32) assert(++heavyRemainders[cube] == 1);
                for (uint32_t job = first; job < tiles; job += 32) ++hits[job];
            }
            for (auto n : hits) assert(n == 1);
        }
    }
    assert(std::count(heavyRemainders.begin(), heavyRemainders.end(), 1) == 30);
}

void CheckGuestPhase()
{
    for (uint32_t groups = 32; groups < 64; ++groups) {
        const uint32_t extra = groups * kOwnerDxCols % 32U;
        const uint32_t phase = GuestWeightPhase(groups, kLargeGuestRows, kOwnerDxCols);
        assert(GuestWeightPhase(groups, kLargeGuestRows - 1, kOwnerDxCols) == 0);
        if (extra > 26) assert(phase == 0);
        for (uint32_t order = 0; order < 16; ++order) {
            for (bool dw1 : {false, true}) {
                const uint32_t end = dw1 ? kDw1Tiles200B : 98U;
                std::vector<int> hits(end);
                for (uint32_t cube = 0; cube < 32; ++cube) {
                    const uint32_t first = WeightStart200B((cube + 32U - phase) % 32U, order, dw1);
                    if (!order && extra <= 26 && first < end % 32) assert(cube >= extra);
                    for (uint32_t j = first; j < end; j += 32) ++hits[j];
                }
                for (auto count : hits) assert(count == 1);
            }
        }
    }
}

// Replay each worker against the ordinary Finished predicate. The look-ahead
// must identify the next live tile even when the borrowed prefix exceeds 32.
void CheckGuestDrain(uint32_t end, uint32_t first, uint32_t prefix, uint32_t mask, bool dx)
{
    EarlyDxCursor early{first};
    for (uint32_t i = 0; i < prefix && early.next < end; ++i) early.Retire(early.next, 32);
    const uint32_t base = early.next;
    for (uint32_t i = 0; i < 32 && base + i * 32 < end; ++i)
        if (mask & (1U << i)) early.Retire(base + i * 32, 32);
    std::vector<uint32_t> expected, published;
    for (uint32_t j = first; j < end; j += 32)
        if (!early.Finished(j, true, 32)) expected.push_back(j);
    PendingTiles live{dx ? early.retired : mask};
    uint32_t slot = 0, pending[2] = {UINT32_MAX, UINT32_MAX};
    const auto retire = [&](uint32_t s) {
        if (pending[s] == UINT32_MAX) return;
        published.push_back(pending[s]);
        pending[s] = UINT32_MAX;
    };
    uint32_t i = 0;
    for (uint32_t j = live.Next(dx ? early.next : first, 32); j < end;) {
        assert(i < expected.size() && j == expected[i]);
        const uint32_t next = live.Next(j + 32, 32);
        ++i;
        assert(i == expected.size() ? next >= end : next == expected[i]);
        assert(pending[slot] == UINT32_MAX);
        pending[slot] = j;
        slot ^= 1U;
        retire(slot);
        j = next;
    }
    retire(slot ^ 1U);
    retire(slot);
    assert(published == expected);
}

void CheckGuestPipe()
{
    CheckGuestPhase();
    for (uint32_t first = 0; first < 32; ++first) {
        for (uint32_t mask = 0; mask < 256; ++mask) {
            for (uint32_t end : {98U, kDw1Tiles200B}) CheckGuestDrain(end, first, 0, mask, false);
            for (uint32_t rows : {8192U, 15621U, 78080U})
                for (uint32_t prefix : {0U, 6U, 27U, 63U})
                    CheckGuestDrain((rows + 255U) / 256U * kOwnerDxCols, first, prefix, mask, true);
        }
        for (uint32_t mask : {0xffffffffU, 0x80000000U, 0x55555555U})
            CheckGuestDrain(4096, first, 1, mask, true);
    }
}

// Vary the number of borrowed tiles independently on every Cube. Empty and
// shared-home slots must be skipped in both the borrower and the final drain.
void CheckHandoff(uint32_t skip)
{
    for (uint32_t stop = 0; stop <= 56; ++stop) {
        std::array<std::array<int, kDw1Tiles200B>, 8> hits{};
        for (uint32_t cube = 0; cube < 32; ++cube) {
            LocalDw1Cursor local;
            uint32_t budget = (stop + cube) % 57;
            while (local.expert < hits.size() && budget) {
                if (skip & (1U << local.expert)) {
                    local.NextExpert();
                    continue;
                }
                if (local.job == UINT32_MAX) local.job = WeightStart200B(cube, local.expert, true);
                local.xReady = 32;
                ++hits[local.expert][local.job];
                local.RetireTile(kDw1Tiles200B);
                if (local.job == UINT32_MAX) assert(local.xReady == 0);
                --budget;
            }
            for (uint32_t e = local.expert; e < hits.size(); ++e) {
                if (skip & (1U << e)) continue;
                const uint32_t first = local.Resume(e, WeightStart200B(cube, e, true));
                for (uint32_t job = first; job < kDw1Tiles200B; job += 32) ++hits[e][job];
            }
        }
        for (uint32_t e = 0; e < hits.size(); ++e)
            for (auto count : hits[e]) assert(count == ((skip & (1U << e)) ? 0 : 1));
    }
}

void CheckSparseDw1()
{
    for (uint32_t first = 0; first < 32U; ++first) {
        const uint32_t owned = OwnedTileMask(first, kDw1Tiles200B);
        for (uint32_t mask = 0; mask <= owned; ++mask) {
            ReadyDw1State queue;
            std::array<uint32_t, 7> hits{};
            queue.expert = 15;
            queue.owned = owned;
            queue.first[15] = first;
            // Reverse completion order. The first unready tile cannot
            // authorize a persistent run through a later retired tile.
            for (uint32_t n = 7; n > 0; --n) {
                if (!(mask & (1U << (n - 1U)))) continue;
                queue.job = first + 32U * (n - 1U);
                assert(queue.job < kDw1Tiles200B);
                ++hits[n - 1U];
                queue.Retire();
            }
            assert(queue.retired[15] == mask && queue.retired[0] == 0);
            assert(queue.exhausted == (mask == owned ? 1U << 15U : 0U));
            uint32_t done = queue.retired[15], job = first;
            for (; done; job += 32, done >>= 1U)
                if (!(done & 1U)) ++hits[job / 32U];
            for (; job < kDw1Tiles200B; job += 32) ++hits[job / 32U];
            for (uint32_t n = 0; n < hits.size(); ++n)
                assert(hits[n] == uint32_t(first + 32U * n < kDw1Tiles200B));
        }
    }
}

void CheckOwnerRows(uint32_t rows, uint32_t offset)
{
    const uint32_t jobs = ((rows + 255U) / 256U) * kOwnerDxCols;
    std::vector<int> hits(jobs);
    std::vector<int> ready(jobs / kOwnerDxCols);
    for (uint32_t base = 0; base < jobs; base += 32 * kOwnerDxBatch) {
        for (uint32_t cube = 0; cube < 32; ++cube) {
            const uint32_t first = base + (cube + 32U - offset) % 32U;
            const uint32_t end = std::min(first + 32 * kOwnerDxBatch, jobs);
            for (uint32_t j = first; j < end; j += 32) assert(++hits[j] == 1);
            for (uint32_t j = first; j < end; j += 32) ++ready[j / kOwnerDxCols];
        }
        const auto published = std::min(base + 32 * kOwnerDxBatch, jobs);
        for (uint32_t group = 0; group < ready.size(); ++group)
            assert((ready[group] == int(kOwnerDxCols)) == ((group + 1) * kOwnerDxCols <= published));
    }
    for (auto n : hits) assert(n == 1);
}
void CheckDw1Sharing()
{
    assert(!ShouldShareDw1(32, 24, 0, 196, 4096));
    assert(!ShouldShareDw1(32, 24, UINT32_MAX, 196, 4096));
    assert(!ShouldShareDw1(32, 16, 4, 196, 4096));
    assert(!ShouldShareDw1(32, 24, 4, 31, 4096));
    assert(!ShouldShareDw1(32, 24, 1, 196, 4096));
    assert(ShouldShareDw1(32, 24, 4, 196, 4096));
    for (uint32_t cubes : {8U, 16U, 24U, 32U, 48U}) {
        const uint32_t lanes = 3U * cubes / 4U;
        for (uint32_t jobs : {cubes, cubes + 1U, 196U, 504U}) {
            for (uint32_t offset = 0; offset < cubes; ++offset) {
                std::vector<unsigned> hits(jobs, 0U);
                for (uint32_t cube = 0; cube < cubes; ++cube) {
                    const uint32_t first = (cube + offset) % cubes;
                    if (cube < lanes) {
                        for (uint32_t j = first; j < jobs; j += cubes) ++hits[j];
                    }
                    auto range = Dw1Share(cube, first, jobs, cubes, lanes);
                    assert(range.begin <= range.end && range.end <= jobs);
                    if (cube >= 2U * (cubes - lanes)) assert(range.begin == range.end);
                    for (uint32_t j = range.begin; j < range.end; j += cubes) ++hits[j];
                }
                for (auto v : hits) assert(v == 1U);
            }
        }
    }
}
}  // namespace

int main()
{
    CheckDw1Sharing();
    CheckWeightRotation();
    CheckGuestPipe();
    CheckSparseDw1();
    static_assert(LowBits(32) == UINT32_MAX && LowBits(0) == 0);
    static_assert(FitsReadyQueue(32, 32, 8192, 4096) && !FitsReadyQueue(32, 34, 3584, 1792));
    static_assert(!FitsReadyQueue(32, 16, 8192, 4352));
    for (auto slots : {4U, 6U, 8U, 12U, 16U, 24U, 32U}) {
        for (auto jobs : {196U, 504U, 1024U}) {
            ReadyDw1State queue{};
            for (uint32_t e = 0; e < slots; ++e) {
                queue.expert = e;
                queue.owned = OwnedTileMask(e, jobs);
                for (uint32_t j = e; j < jobs; j += 32U) {
                    queue.job = j;
                    queue.Retire();
                }
                assert(queue.retired[e] == queue.owned && queue.exhausted == LowBits(e + 1U));
            }
        }
    }
    for (uint32_t skip = 0; skip < 256; ++skip) CheckHandoff(skip);
    for (uint32_t rows : {4096U, 4097U, 15477U, 32768U, 78080U})
        for (uint32_t offset = 0; offset < 32; ++offset) CheckOwnerRows(rows, offset);
    std::cout << "Cube weight rotation, local dW1 handoff and owner dX row prefixes passed\n";
}
