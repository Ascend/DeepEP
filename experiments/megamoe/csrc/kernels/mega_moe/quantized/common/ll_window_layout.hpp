// Byte offsets relative to the registered start of one W4 view.
#pragma once
#include <cstdint>

namespace NativeWave {
#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_WINDOW_FN __host__ __aicore__ static constexpr
#else
#define MEGAMOE_WINDOW_FN static constexpr
#endif

struct Window {
    static constexpr uint32_t Rows = 1024;
    static constexpr uint32_t Peers = 64;
    static constexpr uint32_t MaxLocal = 16;
    static constexpr uint32_t MaxWidth = 8192;
    static constexpr uint32_t MaxRoutes = 16;
    // Width and Routes describe the original fully specialized kernels.
    static constexpr uint32_t Routes = 6;
    static constexpr uint32_t Width = 5120;
    static constexpr uint32_t RoutePitch = Rows * sizeof(uint64_t);
    static constexpr uint32_t Directory = 128 * 1024;
    static constexpr uint32_t CountPage = Peers * MaxLocal * sizeof(uint32_t);
    static constexpr uint32_t Records = Directory + 2 * CountPage;
    static constexpr uint32_t RecordPage = RoutePitch * MaxLocal * Peers;
    static constexpr uint32_t Input = 24 << 20;
    static constexpr uint32_t Ready = 34 << 20;
    static constexpr uint32_t Statistics = 35 << 20;
    static constexpr uint32_t Results = 38 << 20;
    static constexpr uint32_t BankBytes = Rows * Routes * Width * 2;
    static constexpr uint32_t Bytes = Results + 2 * BankBytes;

    MEGAMOE_WINDOW_FN bool fits(int64_t h, int64_t k, int64_t shared = 0)
    {
        return h >= 1024 && h <= MaxWidth && h % 512 == 0 && k >= 1 && k <= MaxRoutes &&
               (shared == 0 || shared == 1) && (k + shared) * h * 2 <= (208 << 10);
    }
    MEGAMOE_WINDOW_FN bool specialized(uint32_t h, uint32_t intermediate, uint32_t k, uint32_t local,
                                       uint32_t shared)
    {
        return h == Width && intermediate == 2304 && k == Routes && (local == 6 || local == 7) && shared == 1;
    }
    MEGAMOE_WINDOW_FN uint32_t bankBytes(uint32_t h, uint32_t k) { return Rows * h * k * 2U; }
    MEGAMOE_WINDOW_FN uint32_t bytes(uint32_t h, uint32_t k) { return Results + 2U * bankBytes(h, k); }

    static_assert(Records + 2 * RecordPage <= Input);
    static_assert(Input + Rows * (MaxWidth + MaxWidth / 32) <= Ready);
    static_assert(Ready + 2 * Rows * 32 <= Statistics);
};
static_assert(Window::bytes(Window::Width, Window::Routes) == Window::Bytes);
#undef MEGAMOE_WINDOW_FN
}  // namespace NativeWave
