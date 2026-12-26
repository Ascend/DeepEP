// Copyright (c) 2026, FlexBal contributors
// Host unit test & benchmark for PlaceV4Minimax vs PlaceMoonEp.
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#include "kernels/mega_moe/common/moonep_placement.hpp"
#include "kernels/mega_moe/common/moonep_placement_v4.hpp"

using namespace MegaMoeBalance;

static std::vector<int32_t> MakeSkewedCounts(int32_t ep, int32_t home, int32_t seq, int32_t topk,
                                             double targetSkew, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(0.75, 1.25);
    const int32_t experts = ep * home;
    const int32_t total = ep * seq * topk;
    std::vector<double> base(experts);
    for (int32_t i = 0; i < experts; ++i) base[i] = dist(rng);
    double lo = 0.0, hi = 8.0;
    for (int it = 0; it < 40; ++it) {
        const double mid = 0.5 * (lo + hi);
        std::vector<double> w(experts);
        double s = 0.0;
        for (int32_t r = 0; r < ep; ++r) {
            const double rw = std::exp(-mid * double(r) / double(ep > 1 ? ep - 1 : 1));
            for (int32_t j = 0; j < home; ++j) {
                w[r * home + j] = rw * base[r * home + j];
                s += w[r * home + j];
            }
        }
        double peakFrac = 0.0;
        for (int32_t r = 0; r < ep; ++r) {
            double rf = 0.0;
            for (int32_t j = 0; j < home; ++j) rf += w[r * home + j];
            peakFrac = std::max(peakFrac, rf / s);
        }
        if (peakFrac * ep < targetSkew) lo = mid;
        else hi = mid;
    }
    const double mid = 0.5 * (lo + hi);
    std::vector<double> w(experts);
    double s = 0.0;
    for (int32_t r = 0; r < ep; ++r) {
        const double rw = std::exp(-mid * double(r) / double(ep > 1 ? ep - 1 : 1));
        for (int32_t j = 0; j < home; ++j) {
            w[r * home + j] = rw * base[r * home + j];
            s += w[r * home + j];
        }
    }
    std::vector<int32_t> counts(experts);
    int32_t sum = 0;
    for (int32_t i = 0; i < experts; ++i) {
        counts[i] = static_cast<int32_t>(std::floor(w[i] / s * total));
        sum += counts[i];
    }
    for (int32_t i = 0; sum < total; ++i, ++sum) counts[i % experts] += 1;
    return counts;
}

static void CheckConserved(const std::vector<int32_t>& counts, const int32_t* dest, const int32_t* copies,
                           int32_t ep, int32_t home, int32_t maxSlots, int32_t capacity)
{
    const int32_t experts = ep * home;
    for (int32_t e = 0; e < experts; ++e) {
        int32_t s = 0;
        for (int32_t d = 0; d < ep; ++d) {
            assert(dest[e * ep + d] >= 0);
            s += dest[e * ep + d];
        }
        assert(s == counts[e]);
    }
    for (int32_t d = 0; d < ep; ++d) {
        int32_t load = 0, reps = 0;
        for (int32_t e = 0; e < experts; ++e) {
            load += dest[e * ep + d];
            if (e / home != d && dest[e * ep + d] > 0) ++reps;
        }
        assert(load <= capacity);
        assert(reps <= maxSlots);
        int32_t declared = 0;
        for (int32_t s = 0; s < maxSlots; ++s) {
            const int32_t ex = copies[d * maxSlots + s];
            if (ex >= 0) {
                assert(ex < experts && ex / home != d && dest[ex * ep + d] > 0);
                ++declared;
            }
        }
        assert(declared == reps);
    }
}

static float EvalDest(const int32_t* dest, int32_t ep, int32_t home, int32_t maxSlots,
                      int32_t cap, const V4StepTimeConfig& cfg, int32_t& outReps)
{
    V4EvalCtx ctx;
    V4Scratch sc;
    InitV4Ctx(ctx, ep, home, maxSlots, cap, cfg);
    LoadScratchFromDest(ctx, &sc, dest, outReps);
    return CurrentTotalTime(ctx, &sc);
}

int main()
{
    struct Case { int32_t ep, seq; bool fp32; double skew; };
    const Case cases[] = {
        {8, 4096, false, 1.12},
        {8, 4096, false, 1.25},
        {8, 4096, false, 1.50},
        {8, 4096, false, 2.17},
        {8, 4096, false, 3.00},
        {8, 4096, true,  1.25},
        {8, 4096, true,  2.17},
        {8, 2048, true,  1.20},
        {8, 1024, true,  1.25},
        {8, 1024, true,  1.50},
        {8, 512,  true,  1.25},
        {8, 512,  true,  1.50},
        {4, 4096, true,  1.50},
        {4, 4096, true,  2.17},
    };
    V4Scratch scratch;
    std::printf("%-24s | %9s | %9s %4s | %9s %4s %9s | %7s\n",
                "Case", "Identity", "MoonEP", "Reps", "V4C++", "Reps", "Gain", "SolveUs");
    std::printf("-------------------------------------------------------------------------------------------\n");
    for (const auto& tc : cases) {
        const int32_t ep = tc.ep, home = 8, maxSlots = 8, experts = ep * home;
        const int32_t cap = tc.seq * 8 * 2;
        auto counts = MakeSkewedCounts(ep, home, tc.seq, 8, tc.skew, 100 + int(tc.skew * 100) + ep + tc.seq);
        V4StepTimeConfig cfg;
        cfg.seq = tc.seq;
        cfg.fp32Dw = tc.fp32;

        std::vector<int32_t> destId(experts * ep, 0);
        for (int32_t e = 0; e < experts; ++e) destId[e * ep + (e / home)] = counts[e];
        int32_t repsId = 0;
        const float tId = EvalDest(destId.data(), ep, home, maxSlots, cap, cfg, repsId);

        std::vector<int32_t> destMn(experts * ep, 0), copMn(ep * home, -1);
        int32_t repsMn = 0;
        float tMn = tId;
        if (ep == 8) {
            assert(PlaceMoonEp(counts.data(), home, cap, destMn.data(), copMn.data()));
            tMn = EvalDest(destMn.data(), ep, home, maxSlots, cap, cfg, repsMn);
        }

        std::vector<int32_t> destV4(experts * ep, 0), copV4(ep * maxSlots, -1);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = PlaceV4Minimax(counts.data(), ep, home, maxSlots, cap, cfg, scratch,
                                       destV4.data(), copV4.data());
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        assert(ok);
        CheckConserved(counts, destV4.data(), copV4.data(), ep, home, maxSlots, cap);

        int32_t repsV4 = 0;
        const float tV4 = EvalDest(destV4.data(), ep, home, maxSlots, cap, cfg, repsV4);
        assert(tV4 <= tId + 1.0f);
        if (ep == 8) assert(tV4 <= tMn + 1.0f);
        const float gain = (ep == 8 ? tV4 - tMn : tV4 - tId);
        std::printf("EP%d m%-4d %s s=%4.2fx   | %7.3fms | %7.3fms %4d | %7.3fms %4d %+7.0fus | %6.1fus\n",
                    ep, tc.seq, tc.fp32 ? "FP32" : "BF16", tc.skew,
                    tId / 1e3f, tMn / 1e3f, repsMn, tV4 / 1e3f, repsV4, gain, us);
    }
    std::printf("ALL C++ V4 MINIMAX PLACEMENT CHECKS PASSED.\n");
    return 0;
}
