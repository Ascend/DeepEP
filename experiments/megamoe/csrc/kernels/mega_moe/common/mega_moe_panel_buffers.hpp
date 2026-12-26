// Per-AIV panel buffers shared by the launch plan and the kernel.
#pragma once
#include "mega_moe_window_layout.hpp"

namespace MegaMoePanel {
constexpr uint32_t PanelUbBytes = 228U << 10;

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define MEGAMOE_PANEL_FN __host__ __aicore__ static constexpr
#else
#define MEGAMOE_PANEL_FN static constexpr
#endif

// The local directory total is published once per launch. Zero still means
// "not ready", including when there are no incoming panels. The high bit
// describes this rank's outgoing routes, independent of the peer protocol.
constexpr uint32_t MaskedRoutes = 1U << 31;
MEGAMOE_PANEL_FN uint32_t panelCount(uint32_t encoded)
{
    return (encoded & ~MaskedRoutes) - 1U;
}
MEGAMOE_PANEL_FN bool hasMaskedRoutes(uint32_t encoded)
{
    return (encoded & MaskedRoutes) != 0U;
}

// Every interior cut is M16 aligned. Use one low bit of the first-row
// field for the expert boundary so Cube and the weight feeder agree on B reuse.
using Panel = uint32_t;
constexpr uint32_t LastPanel = 1U << 16;
static_assert(Window::MaxLocal <= 128U && Window::Peers * Window::Rows <= 65536U);
MEGAMOE_PANEL_FN uint32_t panelExpert(Panel p)
{
    return p & 127U;
}
MEGAMOE_PANEL_FN uint32_t panelRows(Panel p)
{
    return (p >> 7) & 511U;
}
MEGAMOE_PANEL_FN uint32_t panelFirst(Panel p)
{
    return (p & ~LastPanel) >> 16;
}

// Each credit owns one strided DMA, including its optional second row.
// Both the plan and the vector kernel use these byte offsets.
struct PullLayout {
    static constexpr uint32_t Delta = (130U << 10) + 32;
    // The two resident directory pages leave room for both DMA rings.
    static constexpr uint32_t Page = 256;
    static constexpr uint32_t Bases = 132U << 10;
    static constexpr uint32_t Ends = Bases + Window::Peers * sizeof(uint64_t);
    static constexpr uint32_t Directory = Ends + Window::MaxExperts * sizeof(uint32_t);
    static constexpr uint32_t Scale = Directory + Page * sizeof(Panel);
    static constexpr uint32_t Data = Scale + 8U * (Window::MaxWidth / 32U);
    // A pair of input rows and one BF16 return row need the same space.
    static constexpr uint32_t Payload = 40U << 10;
    static_assert(Payload >= 4U * Window::MaxWidth);
    // validGroup admits whole eight-rank groups or one padded group.
    static_assert(8U * Window::MaxLocal <= Window::MaxExperts);

    MEGAMOE_PANEL_FN uint32_t endOffset(bool packed)
    {
        return Data + (packed ? 4U * Window::MaxWidth : Payload);
    }

    MEGAMOE_PANEL_FN uint32_t slots(uint32_t width, bool packed)
    {
        return packed || width <= Payload / 8U ? 4U : 2U;
    }
};
#undef MEGAMOE_PANEL_FN
}  // namespace MegaMoePanel
