#include "kernels.h"
#include <cmath>
namespace {
using namespace jina;

// Match the reference float mean: four independent eight-lane sums,
// blocked in groups of 16, then serial lane reduction. One AVX-512
// register holds two independent streams. See PyTorch 2.11 SumKernel.cpp.
template <int N> inline float scale(const bf16 *x, float eps) {
    __m512 sums[2] = {};
    for (int p = 0; p < N; p += 512) {
        __m512 chunk[2] = {};
        for (int j = p; j < std::min(N, p + 512); j += 32) {
            for (int i = 0; i < 2; i++) {
                auto a = to_float(x + j + i * 16);
                chunk[i] = _mm512_add_ps(chunk[i], _mm512_mul_ps(a, a));
            }
        }
        for (int i = 0; i < 2; i++)
            sums[i] = _mm512_add_ps(sums[i], chunk[i]);
    }
    auto s = _mm256_add_ps(_mm512_castps512_ps256(sums[0]), _mm512_extractf32x8_ps(sums[0], 1));
    s = _mm256_add_ps(s, _mm512_castps512_ps256(sums[1]));
    s = _mm256_add_ps(s, _mm512_extractf32x8_ps(sums[1], 1));
    alignas(32) float parts[8];
    _mm256_store_ps(parts, s);
    float total = 0;
    for (float v : parts)
        total += v;
    return 1.f / std::sqrt(total / float(N) + eps);
}

JINA_INLINE __m512 mul_bf16(__m512 x, __m512 y) {
    return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(_mm512_mul_ps(x, y)));
}

JINA_INLINE __m512 norm(const bf16 *x, const bf16 *weight, __m512 r) {
    return _mm512_mul_ps(mul_bf16(to_float(x), r), to_float(weight));
}

inline void rotate(bf16 *x, const bf16 *weight, const bf16 *c, const bf16 *s, float eps) {
    auto r = _mm512_set1_ps(scale<128>(x, eps));
    for (int d = 0; d < 64; d += 16) {
        auto first = _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(norm(x + d, weight + d, r)));
        auto second = _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(norm(x + d + 64, weight + d + 64, r)));
        auto negative = _mm512_xor_ps(second, _mm512_set1_ps(-0.f));
        auto u =
            _mm512_add_ps(mul_bf16(first, to_float(c + d)), mul_bf16(negative, to_float(s + d)));
        auto v = _mm512_add_ps(mul_bf16(second, to_float(c + d + 64)),
                               mul_bf16(first, to_float(s + d + 64)));
        to_bf16(x + d, u);
        to_bf16(x + d + 64, v);
    }
}
} // namespace

JINA_API int jina_norm(const bf16 *input, const bf16 *weight, bf16 *out, int rows, float eps,
                       int threads, Team *team) noexcept {
    if (!input || !weight || !out || rows < 1 || rows > (1 << 18) || threads < 1 || threads > 64)
        return 1;
    // Avoid shrinking and rebuilding the hot OpenMP team for short prompts.
    int workers = team ? (rows <= 12 ? 1 : threads) : std::min(threads, (rows + 7) / 8);
    parallel(team, workers, [&](int tid, int nt) {
        for (int i = (rows * tid) / nt; i < (rows * (tid + 1)) / nt; i++) {
            auto x = input + i * 1024;
            auto r = _mm512_set1_ps(scale<1024>(x, eps));
            for (int d = 0; d < 1024; d += 16)
                to_bf16(out + i * 1024 + d, norm(x + d, weight + d, r));
        }
    });
    return 0;
}
JINA_API int jina_rope(bf16 *qkv, const bf16 *qw, const bf16 *kw, const bf16 *cos,
                       const bf16 *sin, int rows, int positions, float eps,
                       int threads, Team *team) noexcept {
    if (!qkv || !qw || !kw || !cos || !sin || rows < 1 || rows > (1 << 18) || positions < 1 ||
        threads < 1 || threads > 64)
        return 1;
    int ng = groups(team);
    if (team && threads != 6 * ng)
        return 1;
    parallel(team, team ? threads : std::min(threads, rows), [&](int tid, int nt) {
        int cores = nt / ng;
        int local = tid % cores, group = tid / cores;
        for (int i = (rows * local) / cores; i < (rows * (local + 1)) / cores; i++) {
            int pos = (i % positions) * 128;
            for (int h = 0; h < 24 / ng; h++) {
                bool query = h < 16 / ng;
                int index = query ? group * (16 / ng) + h :
                            16 + group * (8 / ng) + h - 16 / ng;
                rotate(qkv + i * 4096 + index * 128, query ? qw : kw, cos + pos, sin + pos, eps);
            }
        }
    });
    return 0;
}
