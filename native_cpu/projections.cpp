// Packed oneDNN BA16a64b2a BF16 panels, shared with the PyTorch fallback.
#include "kernels.h"

namespace {
using namespace jina;

struct Projection {
    const pair32 *w;
    const pair32 *a;
    const pair32 *b[3];
    int k, n;
};

template <int M, int V, bool Add>
inline void tile(const bf16 *x, int xs, const pair32 *w, bf16 *out, int ys, int k, int block) {
    // The oneDNN inner product reduces independent K panels before adding them.
    // Keep panel partials in FP32 and perform exactly one BF16 rounding at the end.
    alignas(64) float prior[M][V][16];
    for (int start = 0; start < k; start += block) {
        __m512 sum[M][V] = {};
        for (int d = start; d < start + block; d += 2) {
            __m512bh b[V];
#pragma GCC unroll 4
            for (int j = 0; j < V; ++j)
                b[j] = (__m512bh)_mm512_loadu_si512(w + (d / 2) * 64 + j * 16);
#pragma GCC unroll 6
            for (int i = 0; i < M; ++i) {
                auto a = (__m512bh)_mm512_set1_epi32(pair(x + i * xs + d));
#pragma GCC unroll 4
                for (int j = 0; j < V; ++j)
                    sum[i][j] = _mm512_dpbf16_ps(sum[i][j], a, b[j]);
            }
        }
#pragma GCC unroll 6
        for (int i = 0; i < M; ++i) {
#pragma GCC unroll 4
            for (int j = 0; j < V; ++j) {
                auto z = sum[i][j];
                if (start)
                    z = _mm512_add_ps(z, _mm512_load_ps(prior[i][j]));
                if (start + block < k)
                    _mm512_store_ps(prior[i][j], z);
                else {
                    auto dst = out + i * ys + j * 16;
                    if constexpr (Add) {
                        // W(x), A(x) and B(A(x)) each round before the final add.
                        z = _mm512_add_ps(to_float(dst), _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(z)));
                    }
                    to_bf16(dst, z);
                }
            }
        }
    }
}

template <int V, bool Add>
void linear(const bf16 *x, int xs, const pair32 *w, bf16 *out, int ys, int rows, int k,
            int block) {
    int i = 0;
    for (; i + 6 <= rows; i += 6)
        tile<6, V, Add>(x + i * xs, xs, w, out + i * ys, ys, k, block);
    switch (rows - i) {
    case 1:
        tile<1, V, Add>(x + i * xs, xs, w, out + i * ys, ys, k, block);
        break;
    case 2:
        tile<2, V, Add>(x + i * xs, xs, w, out + i * ys, ys, k, block);
        break;
    case 3:
        tile<3, V, Add>(x + i * xs, xs, w, out + i * ys, ys, k, block);
        break;
    case 4:
        tile<4, V, Add>(x + i * xs, xs, w, out + i * ys, ys, k, block);
        break;
    case 5:
        tile<5, V, Add>(x + i * xs, xs, w, out + i * ys, ys, k, block);
        break;
    }
}
} // namespace

JINA_API int jina_project(const Projection *weights, const bf16 *x, bf16 *out, int rows,
                          int threads) noexcept {
    if (!weights || !x || !out || rows < 1 || rows > 128 || threads < 1 || threads > 64)
        return 1;
    const Projection &w = *weights;
    const int k = w.k, n = w.n;
    if (!((k == 1024 && (n == 4096 || n == 6144)) || (n == 1024 && (k == 2048 || k == 3072))))
        return 1;
    const int parts = n == 4096 ? 3 : n == 6144 ? 2 : 1;
    // Q/K/V occupy 2048, 1024 and 1024 columns. Gate/up each use
    // 3072 columns. O and down have a single 1024-column adapter.
    const int begin[3] = {0, parts == 3 ? 2048 : 3072, 3072};
    if (!w.w)
        return 1;
    for (int i = 0; i < parts; i++)
        if (w.a && !w.b[i])
            return 1;
    // One-row down and output projections also use the shorter K panel.
    const int block = rows == 1 || k == 1024 ? 512 : 1024;
    const int low_stride = parts * 32;
    alignas(64) bf16 low[128 * 96];
    if (w.a) {
        int tiles = (rows + 5) / 6;
        int work = tiles * parts;
        parallel(std::min(threads, work), [&](int tid, int nt) {
            for (int job = tid; job < work; job += nt) {
                int m = (job / parts) * 6, p = job % parts;
                auto a = w.a + (p / 2) * k * 32 + (p % 2) * 32;
                linear<2, false>(x + m * k, k, a, low + m * low_stride + p * 32, low_stride,
                                 std::min(6, rows - m), k, block);
            }
        });
    }
    parallel(std::min(threads, n / 64), [&](int tid, int nt) {
        for (int col = tid * 64; col < n; col += nt * 64) {
            linear<4, false>(x, k, w.w + col * k / 2, out + col, n, rows, k, block);
            if (w.a) {
                int p = 0;
                while (p + 1 < parts && col >= begin[p + 1])
                    ++p;
                linear<4, true>(low + p * 32, low_stride, w.b[p] + (col - begin[p]) * 16,
                                out + col, n, rows, 32, 32);
            }
        }
    });
    return 0;
}
