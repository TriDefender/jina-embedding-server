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

// Already queued single-text groups may share a scan of W. Their LoRA
// panels and their attention contexts remain independent.
struct Segments {
    const Projection *panels[4];
    int end[4];
    int count;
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
#pragma GCC unroll 7
            for (int i = 0; i < M; ++i) {
                auto a = (__m512bh)_mm512_set1_epi32(pair(x + i * xs + d));
#pragma GCC unroll 4
                for (int j = 0; j < V; ++j)
                    sum[i][j] = _mm512_dpbf16_ps(sum[i][j], a, b[j]);
            }
        }
#pragma GCC unroll 7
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
    // The largest 64-column tile fitting 28 accumulator registers. For
    // short prompts avoid rereading W for a single leftover row.
    if constexpr (V == 4) {
        if (rows == 7) {
            tile<7, V, Add>(x, xs, w, out, ys, k, block);
            return;
        }
    }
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
// W, LoRA A and LoRA B each retain the exact BF16 store boundary. A
// window bounds the low-rank buffer even for a large compact batch.
constexpr int WINDOW = 240;

// VCVTNEPS2BF16 flushes subnormals. The reference ATen pointwise add/mul
// keep them, including e.g. SiLU(-87.5) * (-0.01239013671875). Round the
// low half of each float to nearest-even explicitly, and canonicalize NaNs.
JINA_INLINE void pointwise(bf16 *dst, __m512 x) {
    auto bits = _mm512_castps_si512(x);
    auto upper = _mm512_srli_epi32(bits, 16);
    auto odd = _mm512_and_si512(upper, _mm512_set1_epi32(1));
    auto bias = _mm512_add_epi32(_mm512_set1_epi32(32767), odd);
    auto rounded = _mm512_srli_epi32(_mm512_add_epi32(bits, bias), 16);
    rounded = _mm512_mask_mov_epi32(rounded, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q),
                                    _mm512_set1_epi32(65535));
    _mm256_storeu_si256((__m256i *)dst, _mm512_cvtepi32_epi16(rounded));
}

struct Slice {
    const Projection &w;
    const bf16 *x;
    bf16 *low;
    int rows, block, parts;
    const Segments *mix;

    template <class F>
    void adapters(int start, int height, F fn) const {
        if (!mix) {
            fn(w, start, height);
            return;
        }
        int stop = start + height;
        for (int i = 0; i < mix->count && start < stop; ++i) {
            int end = std::min(mix->end[i], stop);
            if (start < end) {
                fn(*mix->panels[i], start, end - start);
                start = end;
            }
        }
    }

    void compute_low(Team *team, int threads) const {
        const int work = ((rows + 5) / 6) * parts;
        parallel(team, team && work > 1 ? threads : std::min(threads, work),
                 [&](int tid, int nt) {
            for (int job = tid; job < work; job += nt) {
                int m = (job / parts) * 6, p = job % parts;
                adapters(m, std::min(6, rows - m), [&](const Projection &weights, int row, int h) {
                    auto a = weights.a + (p / 2) * w.k * 32 + (p % 2) * 32;
                    linear<2, false>(x + row * w.k, w.k, a, low + (row * parts + p) * 32,
                                     parts * 32, h, w.k, block);
                });
            }
        });
    }

    void project(int col, int part, int begin, int m, int height, bf16 *dst, int stride) const {
        linear<4, false>(x + m * w.k, w.k, w.w + col * w.k / 2, dst, stride, height, w.k, block);
        if (w.a)
            adapters(m, height, [&](const Projection &weights, int row, int h) {
                linear<4, true>(low + (row * parts + part) * 32, parts * 32,
                                weights.b[part] + (col - begin) * 16, dst + (row - m) * stride,
                                stride, h, 32, 32);
            });
    }

    void gated(int col, bf16 *dst, const float *silu) const {
        // Pair equal columns of gate and up on one core. Only a 64-column
        // strip of up is live. The lookup holds PyTorch's rounded BF16 SiLU
        // for every possible BF16 input, expanded to float for the multiply.
        alignas(64) bf16 up[WINDOW * 64];
        project(col, 0, 0, 0, rows, dst + col, 3072);
        project(col + 3072, 1, 3072, 0, rows, up, 64);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < 64; j += 16) {
                bf16 *y = dst + i * 3072 + col + j;
                auto index = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)y));
                auto gate = _mm512_i32gather_ps(index, silu, 4);
                pointwise(y, _mm512_mul_ps(gate, to_float(up + i * 64 + j)));
            }
        }
    }

    void compute(bf16 *out, const bf16 *skip, const float *silu, Team *team, int threads) const {
        const int n = w.n;
        const int begin[3] = {0, parts == 3 ? 2048 : 3072, 3072};
        if (!team) {
            parallel(nullptr, std::min(threads, n / 64), [&](int tid, int nt) {
                for (int col = tid * 64; col < n; col += nt * 64) {
                    int p = 0;
                    while (p + 1 < parts && col >= begin[p + 1])
                        ++p;
                    project(col, p, begin[p], 0, rows, out + col, n);
                }
            });
            return;
        }
        const int ng = groups(team);
        if (silu) {
            // 48 pairs split evenly across either six or twelve workers.
            parallel(team, threads, [&](int tid, int nt) {
                for (int i = 48 * tid / nt; i < 48 * (tid + 1) / nt; ++i)
                    gated(i * 64, out, silu);
            });
            return;
        }
        // Split Q, K and V separately to keep corresponding heads on one
        // CCD. Subdivide a panel along the row dimension if its column
        // count cannot fill the local group. Never subdivide a reduction.
        const int columns = n / (64 * ng);
        const int tiles = columns % 6 && rows > 7 ? (rows + 5) / 6 : 1;
        const int stride = tiles == 1 ? rows : 6;
        parallel(team, threads, [&](int tid, int) {
            int group = tid / 6, local = tid % 6;
            int job = columns * tiles * local / 6;
            int end = columns * tiles * (local + 1) / 6;
            while (job < end) {
                int panel = job / tiles, m = (job % tiles) * stride;
                int last = std::min(end, (panel + 1) * tiles);
                int height = std::min(rows - m, (last - job) * stride);
                int p = 0;
                while (p + 1 < parts && panel * 64 * ng >= begin[p + 1])
                    ++p;
                int base = begin[p], stop = p + 1 < parts ? begin[p + 1] : n;
                int col = panel * 64 + base - base / ng + group * ((stop - base) / ng);
                project(col, p, base, m, height, out + m * n + col, n);
                if (skip)
                    for (int i = m; i < m + height; ++i) {
                        for (int j = 0; j < 64; j += 16) {
                            int offset = i * n + col + j;
                            pointwise(out + offset, _mm512_add_ps(to_float(skip + offset),
                                                                to_float(out + offset)));
                        }
                    }
                job = last;
            }
        });
    }
};
} // namespace

JINA_API int jina_project(const Projection *weights, const bf16 *input, bf16 *output, int total,
                          int threads, Team *team, const bf16 *skip, const float *silu,
                          const Segments *mix) noexcept {
    if (!weights || !input || !output || total < 1 || total > (team ? 8192 : 128) ||
        threads < 1 || threads > 64 || (team && threads != 6 * groups(team)))
        return 1;
    const Projection &w = *weights;
    const int k = w.k, n = w.n;
    if (!((k == 1024 && (n == 4096 || n == 6144)) || (n == 1024 && (k == 2048 || k == 3072))))
        return 1;
    if (!w.w || (silu && (!team || n != 6144)) || (skip && (!team || n != 1024)))
        return 1;
    const int parts = n == 4096 ? 3 : n == 6144 ? 2 : 1;
    for (int i = 0; i < parts; ++i)
        if (w.a && !w.b[i])
            return 1;
    if (mix) {
        if (!team || !w.a || total > WINDOW || mix->count < 2 || mix->count > 4)
            return 1;
        int prev = 0;
        for (int i = 0; i < mix->count; ++i) {
            auto p = mix->panels[i];
            if (!p || p->w != w.w || p->n != n || p->k != k || !p->a ||
                mix->end[i] > total || mix->end[i] < prev + (total == mix->count ? 1 : 2))
                return 1;
            for (int j = 0; j < parts; ++j)
                if (!p->b[j])
                    return 1;
            prev = mix->end[i];
        }
        if (prev != total)
            return 1;
    }
    // K blocking belongs to the original request, including the one pooled
    // row per request in the last layer, never the size of a window tail.
    const bool single = total == 1 || (mix && total == mix->count);
    const int block = single || k == 1024 ? 512 : 1024;
    alignas(64) bf16 low[WINDOW * 96];
    for (int start = 0; start < total; start += WINDOW) {
        Slice slice{w, input + start * k, low, std::min(WINDOW, total - start), block, parts, mix};
        if (w.a)
            slice.compute_low(team, threads);
        slice.compute(output + start * (silu ? 3072 : n), skip ? skip + start * n : nullptr,
                      silu, team, threads);
    }
    return 0;
}
