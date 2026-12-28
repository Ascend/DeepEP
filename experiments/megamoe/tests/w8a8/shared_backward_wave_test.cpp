#include <cassert>
#include "kernels/mega_moe/common/mega_moe_shared_bf16_args.hpp"

int main()
{
    using MegaMoeImpl::SharedBackwardWaveCounters;
    MegaMoeImpl::SharedBF16Args args{};
    args.m = 257;
    assert(SharedBackwardWaveCounters(args) == 0);
    args.f = 64;
    args.w1 = 1;
    assert(SharedBackwardWaveCounters(args) == 6);
    args.w1 = 0;
    args.mxDy.data = 1;
    assert(SharedBackwardWaveCounters(args) == 4);
    // Legacy external dY only consumes the dHp and dZ banks. With
    // internal quantization, dY is either local or aliases a replay plane.
    args.quantizeBackwardTokens = 1;
    for (unsigned routed = 0; routed < 2; ++routed) {
        args.mxDy.data = !routed;
        args.useRoutedQuantizedInput = routed;
        for (unsigned rows = 1; rows <= 8193; ++rows) {
            const unsigned groups = (rows + 255) / 256;
            args.m = rows;
            args.recompute = 0;
            assert(SharedBackwardWaveCounters(args) == 3 * groups);
            args.recompute = 1;
            assert(SharedBackwardWaveCounters(args) == 4 * groups);
        }
    }
}
