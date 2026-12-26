// Copyright (c) 2026, Lu Lu
#pragma once

#include "tla/layout.hpp"

namespace MegaMoeImpl::GmmKernel {

// Keep both logical shapes compact. Only the row stride changes. The two
// elements of an E8M0 pair occupy two bytes even though the DMA uses half.
template <class Element>
CATLASS_HOST_DEVICE constexpr auto MxRowLayout(uint32_t rows, uint32_t columns, uint32_t pitch = 0)
{
    using Row = Catlass::layout::RowMajor;
    const auto layout = tla::MakeLayout<Element, Row>(rows, columns);
    const auto storage = tla::MakeLayout<Element, Row>(rows, pitch ? pitch : columns);
    return tla::MakeLayout(layout.shape(), storage.stride(), layout.originShape());
}

template <class Element>
CATLASS_HOST_DEVICE constexpr auto MxScaleRowLayout(uint32_t rows, uint32_t columns, uint32_t pitch = 0)
{
    using Row = Catlass::layout::RowMajor;
    const auto layout = tla::MakeMxScaleLayout<Element, Row, false>(rows, columns);
    const auto storage = tla::MakeMxScaleLayout<Element, Row, false>(rows, pitch ? pitch : columns);
    return tla::MakeLayout(layout.shape(), storage.stride(), layout.originShape());
}

}  // namespace MegaMoeImpl::GmmKernel
