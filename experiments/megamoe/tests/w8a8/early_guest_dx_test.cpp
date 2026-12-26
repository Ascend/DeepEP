// Copyright (c) 2026, FlexBal contributors
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#include "kernels/mega_moe/common/mega_moe_w8a8_early_dx.hpp"

namespace {
using namespace MegaMoeTrainW8A8;

void CheckAliasing(uint32_t rows, uint32_t hidden)
{
    const uint64_t base = uint64_t(hidden) * 2 * 121;
    const uint64_t qEnd = base + uint64_t(rows) * hidden;
    const uint64_t scaleEnd = qEnd + uint64_t(rows) * (hidden / 32);
    const uint64_t nextBase = base + uint64_t(rows) * 2 * hidden;
    const auto groups = (rows + 255) / 256;
    for (uint32_t group = 0; group < groups; ++group) {
        const uint64_t begin = base + uint64_t(group) * 256 * 2 * hidden;
        const uint64_t end = base + uint64_t(std::min(rows, (group + 1) * 256)) * 2 * hidden;
        const bool intersectsQ = begin < qEnd && end > base;
        const bool intersectsScale = begin < scaleEnd && end > qEnd;
        assert(EarlyDxAliasFree(rows, hidden, group) == (!intersectsQ && !intersectsScale));
        assert(end <= nextBase && begin >= base);
    }
    assert(!EarlyDxAliasFree(rows, hidden, groups));
}

void CheckHotDy(uint32_t rows, uint32_t hidden, uint32_t pitch)
{
    const uint32_t marks = HotDyReads::Marks(rows, hidden, pitch);
    const uint32_t bands = hidden / 256U;
    const uint32_t tasks = ((rows + 127U) / 128U) * bands;
    const uint32_t span = HotDyReads::rowsPerMark / 128U * bands;
    for (uint32_t worker = 0; worker < 32U; ++worker) {
        uint32_t mark = 0, boundary = span;
        for (uint32_t task = (worker + 19U) % 32U; task < tasks; task += 32U) {
            if (mark < marks && task + 32U >= boundary) {
                assert(task < boundary);
                assert((task + 32U) / bands * 128U >= (mark + 1U) * HotDyReads::rowsPerMark);
                ++mark;
                boundary += span;
            }
        }
        assert(mark == marks);
    }
    const uint32_t dyBytes = pitch ? pitch : hidden + hidden / 32U;
    const uint32_t free = uint64_t(rows) * (2U * hidden - dyBytes) / (512U * hidden);
    const uint64_t base = 155U * 2ULL * hidden;
    const uint64_t q = base + uint64_t(free) * 512U * hidden;
    const uint64_t s = q + (pitch ? hidden : uint64_t(rows) * hidden);
    for (uint32_t group = 0; group * 256U < rows; ++group) {
        const auto mark = HotDyReads::Required(group, free);
        if (mark > marks) continue;  // full dY store fence
        const uint64_t consumed = uint64_t(mark) * HotDyReads::rowsPerMark;
        assert(consumed < rows);
        const uint64_t end = base + std::min(rows, (group + 1U) * 256U) * 2ULL * hidden;
        assert(end <= q + consumed * (pitch ? pitch : hidden));
        assert(end <= s + consumed * (pitch ? pitch : hidden / 32U));
    }
}

void CheckCursor(uint32_t groups, uint32_t workers)
{
    const uint32_t jobs = groups * 14;
    // Alternate physical row order between column bands to exercise eligible
    // jobs interspersed with normal jobs in each worker's stream.
    const auto eligible = [&](uint32_t job) {
        const auto column = job / groups;
        const auto ordinal = job % groups;
        const auto group = (column % 2) ? groups - ordinal - 1 : ordinal;
        return EarlyDxAliasFree(groups * 256, 3584, group);
    };
    std::vector<uint32_t> hits(jobs, 0);
    for (uint32_t owner = 0; owner < workers; ++owner) {
        EarlyDxCursor cursor{owner};
        for (uint32_t attempt = 0; attempt < owner % 11; ++attempt) {
            cursor.Seek(jobs, workers, eligible);
            if (cursor.next >= jobs) break;
            assert(eligible(cursor.next) && cursor.next % workers == owner);
            // Re-enter while the first eligible job is not retired. More
            // Seek calls cannot pass it or allow the normal phase to skip it.
            const auto waiting = cursor.next;
            cursor.Seek(jobs, workers, eligible);
            assert(cursor.next == waiting && !cursor.Finished(waiting, eligible(waiting)));
            ++hits[waiting];
            cursor.next += workers;
            assert(cursor.Finished(waiting, eligible(waiting)));
        }
        for (uint32_t job = owner; job < jobs; job += workers) {
            if (!cursor.Finished(job, eligible(job))) ++hits[job];
        }
    }
    for (auto hit : hits) assert(hit == 1);
}

void CheckSplitBand()
{
    constexpr uint32_t hidden = 3584U, capacity = 78080U;
    constexpr std::array<uint32_t, 16> slots = {
        257, 0, 3103, 511, 1024, 4015, 129, 5069, 15621, 0, 304, 17, 0, 2878, 0, 0};
    uint32_t live = 0;
    for (auto r : slots) live += r;
    assert(live == 32928U);
    SplitDyLayout layout;
    layout.Plan(capacity, live, hidden, slots.size(), 8, slots[8]);
    uint64_t end = uint64_t(live) * hidden * 2U;
    uint32_t begin = 0;
    for (uint32_t e = 0; e < slots.size(); ++e) {
        assert(layout.Contains(e));
        const uint64_t data = layout.Offset(live, hidden, e, begin);
        assert(data >= end && data % 512U == 0);
        const uint64_t scale = data + uint64_t(slots[e]) * hidden;
        end = scale + uint64_t(slots[e]) * (hidden / 32U);
        assert(end <= uint64_t(capacity) * hidden * 2U);
        begin += slots[e];
    }
    layout.Plan(17000, 12000, hidden, slots.size(), 7, 9000);
    for (uint32_t e = 0; e < slots.size(); ++e) assert(layout.Contains(e) == (e == 7));
    assert(layout.Offset(12000, hidden, 7, 3000) == uint64_t(12000) * hidden * 2U);
    // Exactly one more BF16 row is required to fit the scale tail.
    constexpr uint32_t fit = 12000U + (9000U * 33U + 63U) / 64U;
    layout.Plan(fit, 12000, hidden, 16, 7, 9000);
    assert(layout.Contains(7));
    for (auto cap : {fit - 1U, 12000U}) {
        layout.Plan(cap, 12000, hidden, 16, 7, 9000);
        for (uint32_t e = 0; e < slots.size(); ++e) assert(!layout.Contains(e));
    }
}

void CheckPackedDy()
{
    constexpr uint32_t h = 3584, pitch = 3712, live = 12000, rows = 9000;
    const auto packedBytes = [=](uint32_t count) { return uint64_t(count) * pitch; };
    const auto capacityFor = [&](uint64_t bytes) { return live + uint32_t((bytes + 2*h - 1) / (2*h)); };
    SplitDyLayout layout;
    const uint32_t allFit = capacityFor(packedBytes(live) + 16U * 512U);
    layout.Plan(allFit, live, h, 16, 7, rows, pitch);
    assert(layout.all);
    uint64_t end = uint64_t(live) * 2 * h;
    uint32_t begin = 0;
    for (uint32_t e = 0; e < 16; ++e) {
        const uint32_t count = e == 7 ? rows : (e == 15 ? live - begin : 201U);
        const uint64_t base = layout.Offset(live, h, e, begin);
        assert(base % 512U == 0 && base >= end);
        end = base + packedBytes(count);
        assert(end <= uint64_t(allFit) * 2 * h);
        begin += count;
    }
    assert(begin == live);
    const uint32_t justOne = capacityFor(packedBytes(rows));
    layout.Plan(justOne, live, h, 16, 7, rows, pitch);
    assert(!layout.all && layout.Contains(7));
    layout.Plan(justOne - 1, live, h, 16, 7, rows, pitch);
    assert(!layout.all && !layout.Contains(7));
    // 495 rows fit the compact format before group one, but padding would overwrite the last row.
    assert(EarlyDxAliasFree(495, h, 1) && !EarlyDxAliasFree(495, h, 1, pitch));
    for (uint32_t n = 1; n <= 32768; ++n) {
        for (uint32_t group = 0; group * 256 < n; ++group) {
            const uint64_t first = uint64_t(group) * 256 * 2 * h;
            assert(FlexDxAliasFree(n, h, group, 0, pitch) == (first >= packedBytes(n)));
        }
    }
}

void CheckReplicaPrefix()
{
    std::array<int32_t, 32> lanes{};
    const auto read = [&](uint32_t w) { return lanes[w]; };
    for (uint32_t late = 0; late < lanes.size(); ++late) {
        lanes.fill(14);
        uint32_t known = 0;
        for (int32_t ready = 0; ready <= 14; ++ready) {
            lanes[late] = ready;
            known = CommonW1Prefix(known, 14, lanes.size(), read);
            assert(known == uint32_t(ready));
            for (uint32_t n = 0; n < 14; ++n)
                assert((known >= n + 1U) == (n < uint32_t(ready)));
        }
    }
}

void CheckWindow()
{
    constexpr uint32_t step = 32, jobs = 62U * 14U;
    for (uint32_t first = 0; first < step; ++first) {
        for (uint32_t stop = 0; stop <= 32; ++stop) {
            EarlyDxCursor cursor{first};
            std::array<int, jobs> hits{};
            const auto eligible = [=](uint32_t j) { return (j / step) % 5 != 2; };
            // Starve the head until the rest of each eight-tile window runs.
            for (uint32_t n = 0; n < stop; ++n) {
                auto job = cursor.Find(jobs, step, 8, eligible, [&](uint32_t j) { return j != cursor.next; });
                if (job == UINT32_MAX)
                    job = cursor.Find(jobs, step, 8, eligible, [](uint32_t) { return true; });
                if (job == UINT32_MAX) break;
                assert(job % step == first && job >= cursor.next && job < cursor.next + 8 * step);
                assert(eligible(job) && !hits[job] && !cursor.Finished(job, true, step));
                ++hits[job];
                cursor.Retire(job, step);
                for (uint32_t j = first; j < jobs; j += step)
                    assert(cursor.Finished(j, eligible(j), step) == bool(hits[j]));
            }
            for (uint32_t j = first; j < jobs; j += step) {
                if (!cursor.Finished(j, eligible(j), step)) ++hits[j];
                assert(hits[j] == 1);
            }
        }
    }
}

void CheckRowPublication(uint32_t rows, uint32_t stripes)
{
    std::array<uint32_t, 16> flags{};
    flags[0] = rows;
    const auto first = std::min(rows, 128U);
    const auto second = rows - first;
    const auto target = EarlyDxDzRequired(rows, stripes);
    for (uint32_t col = 0; col < stripes; ++col) {
        flags[kEarlyDxDzWord] += first;
        if (second || col + 1 < stripes) assert(flags[kEarlyDxDzWord] < target);
    }
    for (uint32_t col = 0; col < stripes && second; ++col) {
        flags[kEarlyDxDzWord] += second;
        if (col + 1 < stripes) assert(flags[kEarlyDxDzWord] < target);
    }
    assert(flags[kEarlyDxDzWord] == target && flags[0] == rows && flags[1] == 0 && flags[2] == 0);
    // The whole-row sender only sees the fourteen column completions after FIX.
    for (uint32_t col = 0; col < 14U; ++col) {
        assert(flags[1] < 14U);
        ++flags[1];
    }
    assert(flags[1] == 14U && flags[2] == 0);
    flags.fill(0);
    assert(flags[kEarlyDxDzWord] < target && flags[1] == 0);
}

}  // namespace

int main()
{
    static_assert(!HotDyReads::Marks(8191U, 3584U, 0U));
    static_assert(!HotDyReads::Marks(8192U, 3584U, 3584U));
    static_assert(HotDyReads::Marks(24433U, 3584U, 3712U) == 5U);
    for (uint32_t rows : {1U, 8191U, 8192U, 8193U, 12287U, 12288U, 12289U, 24433U, 262145U})
        for (uint32_t hidden : {256U, 3584U, 7168U})
            for (uint32_t pitch : {0U, hidden + hidden / 32U, (hidden + hidden / 32U + 127U) & ~127U})
                CheckHotDy(rows, hidden, pitch);
    CheckSplitBand();
    CheckPackedDy();
    CheckReplicaPrefix();
    CheckWindow();
    for (uint32_t rows : {0U, 1U, 255U, 256U, 257U, 769U, 22'867U, 25'749U, 40'000U}) {
        for (uint32_t hidden : {256U, 3584U, 7168U}) CheckAliasing(rows, hidden);
        for (uint32_t workers : {1U, 28U, 32U, 36U}) CheckCursor((rows + 255) / 256, workers);
    }
    for (uint32_t rows : {1U, 83U, 128U, 149U, 256U}) {
        for (uint32_t stripes : {1U, 6U, 7U, 10U}) CheckRowPublication(rows, stripes);
    }
    std::cout << "Early dX aliasing, ownership, restart and row readiness passed\n";
}
