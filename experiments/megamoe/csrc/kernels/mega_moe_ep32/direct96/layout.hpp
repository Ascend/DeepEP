// Copyright (c) 2026, Lu Lu
#pragma once

#include "kernels/mega_moe_common/mega_moe_tiling.hpp"
#include "geometry.hpp"

// Host and device share the canonical by-value plan, including the Direct arena.
using Direct96Tiling = Ep32TilingData;
static_assert(sizeof(Direct96Tiling) == 368 && alignof(Direct96Tiling) == 8);

namespace MegaMoeImpl::Direct96 {
constexpr uint32_t tokens = Active::tokens, lanes = Active::lanes, queues = Active::queues;
constexpr uint32_t experts = Active::experts, items = Active::items;
constexpr uint32_t line = Active::line, row = Active::row, data = Active::data, rail = Active::rail;
constexpr uint32_t partial = Active::partial, slots = Active::slots;
constexpr uint32_t tickets = Active::tickets, ticketBytes = Active::ticketBytes;
constexpr uint32_t bank = Active::bank;
constexpr uint32_t sendBytes = Active::sendBytes;
constexpr uint32_t ticketOffset = sendBytes - line;  // Relative to first persistent partial, after ACK.
constexpr uint32_t positionBits = Active::positionBits, positionMask = Active::positionMask;
// Dispatch metadata words 0..3 retain rank, token, choice and weight.
constexpr uint32_t returnWord = 4;
// G20 publishes one shared table. The next word fits in the unused per-core count slots.
constexpr uint32_t summaryWord = (experts + 7U) & ~7U;
static_assert(summaryWord + 1U <= experts * queues);
#ifdef __NPU_DEVICE__
__aicore__ inline uint32_t PackReturn(uint32_t source, uint32_t flat)
#else
inline constexpr uint32_t PackReturn(uint32_t source, uint32_t flat)
#endif
{
    return (source << 24U) | flat;
}
// For the final active slice each group owns one row and possibly a second, 28 positions away.
struct ReturnStripe {
    uint32_t start, count;
    int32_t step;
};
#ifdef __NPU_DEVICE__
__aicore__ inline
#else
inline constexpr
#endif
ReturnStripe LastStripe(uint32_t group, uint32_t wave, uint32_t prefix, uint32_t rows, bool reverse)
{
    const uint32_t index = (group + queues - (prefix + wave) % queues) % queues;
    return {reverse ? rows - 1U - index : index, 1U + (index + queues < rows),
            reverse ? -static_cast<int32_t>(queues) : static_cast<int32_t>(queues)};
}

// Leave the final sector of each physical tail row exclusively to the queue commit.
#ifdef __NPU_DEVICE__
__aicore__ inline uint32_t RowEnd(uint32_t token)
#else
inline constexpr uint32_t RowEnd(uint32_t token)
#endif
{
    return (token + 1U) * row - (token >= tokens - lanes ? 32U : 0U);
}

static_assert(items - 1U <= positionMask && slots >= tokens && ticketOffset >= slots * partial);
}  // namespace MegaMoeImpl::Direct96
