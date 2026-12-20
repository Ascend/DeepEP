// Byte offsets relative to the registered start of one W4 view.
#pragma once
#include <cstdint>

namespace NativeWave {
struct Window {
    static constexpr uint32_t Rows = 1024;
    static constexpr uint32_t Peers = 64;
    static constexpr uint32_t Routes = 6;
    static constexpr uint32_t Width = 5120;
    static constexpr uint32_t RoutePitch = Rows * sizeof(uint64_t);
    static constexpr uint32_t Directory = 128 * 1024;
    static constexpr uint32_t CountPage = Peers * 32;
    static constexpr uint32_t Records = Directory + 2 * CountPage;
    static constexpr uint32_t RecordPage = RoutePitch * 7 * Peers;
    static constexpr uint32_t Input = 8 << 20;
    static constexpr uint32_t Ready = 14 << 20;
    static constexpr uint32_t Statistics = 15 << 20;
    static constexpr uint32_t Results = 16 << 20;
    static constexpr uint32_t BankBytes = Rows * Routes * Width * 2;
    static constexpr uint32_t Bytes = Results + 2 * BankBytes;
    static_assert(Records + 2 * RecordPage <= Input);
    static_assert(Input + Rows * (Width + Width / 32) <= Ready);
    static_assert(Ready + 2 * Rows * 32 <= Results);
};
}  // namespace NativeWave
