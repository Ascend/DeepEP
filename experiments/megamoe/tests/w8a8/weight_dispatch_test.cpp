// Verify per-launch dW result selection without a device compiler.
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include "kernels/mega_moe/common/mega_moe_flexbal_training.hpp"
#include "kernels/mega_moe/common/mega_moe_w8a8_backward_params.hpp"

#define __aicore__
using Output = uint16_t;
enum class MxKSegment { Complete };
namespace Gemm {
struct Params {
    struct Shape {
        uint32_t m() const { return 3584; }
        uint32_t n() const { return 1792; }
    } problemShape;
};
}

struct TestGemm {
    bool transpose, fp32;
    uint32_t calls = 0;
    template <class Result>
    void Check(bool transposed) {
        assert(transposed == transpose && (std::is_same_v<Result, float> == fp32));
        ++calls;
    }
    template <class Result>
    void RunImpl(const Gemm::Params&, bool transposed, bool packed, uint32_t job, uint32_t,
                 uint32_t, uint32_t last, bool order, bool, bool, MxKSegment, uint32_t split) {
        Check<Result>(transposed);
        assert(order && job == 3 && last == (packed ? 4 : 98) && split == UINT32_MAX);
    }
    template <class Result, class Publish>
    void RunWeightPublishRangeImpl(const Gemm::Params&, uint32_t first, bool transposed, bool packed,
                                   Publish&& publish, uint32_t retired) {
        Check<Result>(transposed);
        assert(first == 3 && !packed && retired == 2);
        publish();
    }
#include "weight_dispatch.hpp"
};

int main()
{
    for (bool transpose : {false, true}) {
        for (bool requested : {false, true}) {
            MegaMoeTrainW8A8::TrainParams args{};
            args.fp32WeightGrad = args.shared.fp32WeightGrad = requested;
            for (bool fp32Topk : {false, true}) {
                args.topkWeightType = fp32Topk;
                assert(MegaMoeFlexTrain::Fp32Topk(args) == fp32Topk);
                assert(MegaMoeFlexTrain::Fp32WeightGrad(args) == requested);
                assert(MegaMoeFlexTrain::Fp32WeightGrad(args.shared) == requested);
            }
            TestGemm gemm{transpose, requested};
            Gemm::Params p;
            bool published = false;
            gemm.RunWeightTile(p, 3, transpose, requested, true);
            gemm.RunWeightRange(p, 3, transpose, requested);
            gemm.RunWeightPublishRange(p, 3, transpose, requested, false, [&] { published = true; }, 2);
            assert(published && gemm.calls == 3);
        }
    }
}
