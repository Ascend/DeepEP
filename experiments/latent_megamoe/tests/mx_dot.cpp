// CPU reference for finite, normal-range Ascend 950 MXFP8 fixtures.
// Inputs have already been decoded and scaled. B is contiguous [K,N].
#include <algorithm>
#include <cstdint>
#include <cstring>

static inline uint32_t bits(float x)
{
    uint32_t v;
    std::memcpy(&v, &x, sizeof(v));
    return v;
}

static inline float truncate_to(float p, int shift)
{
    uint32_t mask = ~uint32_t(0) << std::min(shift, 23);
    uint32_t v = shift > 23 ? 0 : bits(p) & mask;
    std::memcpy(&p, &v, sizeof(v));
    return p;
}

static inline int exponent(float p)
{
    return (bits(p) >> 23) & 255;
}

extern "C" void mx_dot(const float* a, const float* b, float* out, int m, int n, int k)
{
    constexpr int tile = 64;
#pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < m; ++row) {
        for (int col = 0; col < n; col += tile) {
            float acc[tile] = {};
            for (int base = 0; base < k; base += 32) {
                float pair[tile] = {};
                for (int offset = base; offset < base + 32; offset += 16) {
                    int hi[tile] = {};
                    float products[16][tile];
                    for (int j = 0; j < 16; ++j) {
                        const float x = a[row * k + offset + j];
                        const float* w = b + int64_t(offset + j) * n + col;
#pragma omp simd
                        for (int lane = 0; lane < tile; ++lane) {
                            float p = x * w[lane];
                            products[j][lane] = p;
                            hi[lane] = std::max(hi[lane], exponent(p));
                        }
                    }
                    // Keep the leading bit and 18 fractional bits at the group's exponent.
                    float partial[tile] = {};
                    for (int j = 0; j < 16; ++j) {
#pragma omp simd
                        for (int lane = 0; lane < tile; ++lane) {
                            float p = products[j][lane];
                            partial[lane] += truncate_to(p, hi[lane] - exponent(p) + 5);
                        }
                    }
#pragma omp simd
                    for (int lane = 0; lane < tile; ++lane) pair[lane] += partial[lane];
                }
#pragma omp simd
                for (int lane = 0; lane < tile; ++lane) {
                    int delta = exponent(acc[lane]) - exponent(pair[lane]);
                    acc[lane] =
                        truncate_to(acc[lane], std::max(0, -delta)) + truncate_to(pair[lane], std::max(0, delta));
                }
            }
            std::memcpy(out + row * n + col, acc, sizeof(acc));
        }
    }
}
