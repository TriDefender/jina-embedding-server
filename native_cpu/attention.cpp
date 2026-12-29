// Causal GQA for the Windows BF16 Qwen3 service. All positions are absolute
// within a prompt. "width" includes right padding, even if those keys are absent.
#include "kernels.h"
#include <cmath>
#include <limits>

namespace {
using namespace jina;
constexpr int D = 128, KV = 8, Q = 2 * KV, BLOCK = 512;
constexpr int TILE = 24; // independent query rows, multiple of the 6x64 microkernel

inline pair32 reverse_pair(const bf16 *x) {
    // The reference CPU attention GEMMs accumulate the low BF16 first.
    // VDPBF16PS takes the high element first, so swap BOTH operands.
    auto bits = pair(x);
    return (bits << 16) | (bits >> 16);
}

template <int M, int N>
inline void product(const bf16 *a, int stride, const pair32 *packed, float *out, int depth,
                    int cols, bool add) {
    for (int j = 0; j < cols; j += 64) {
        __m512 sums[M][4] = {};
        for (int d = 0; d < depth; d += 2) {
            __m512bh b[4];
#pragma GCC unroll 4
            for (int c = 0; c < 4; ++c)
                b[c] = (__m512bh)_mm512_loadu_si512(packed + (d / 2) * N + j + c * 16);
#pragma GCC unroll 6
            for (int i = 0; i < M; ++i) {
                auto x = (__m512bh)_mm512_set1_epi32(reverse_pair(a + i * stride + d));
#pragma GCC unroll 4
                for (int c = 0; c < 4; ++c)
                    sums[i][c] = _mm512_dpbf16_ps(sums[i][c], x, b[c]);
            }
        }
#pragma GCC unroll 6
        for (int i = 0; i < M; ++i) {
#pragma GCC unroll 4
            for (int c = 0; c < 4; ++c) {
                auto dst = out + i * N + j + c * 16;
                auto x = sums[i][c];
                if (add)
                    x = _mm512_add_ps(x, _mm512_loadu_ps(dst));
                _mm512_storeu_ps(dst, x);
            }
        }
    }
}

template <int N>
void dot(const bf16 *a, int stride, const pair32 *packed, float *out, int rows, int depth,
         int cols, bool add) {
    while (rows >= 6) {
        product<6, N>(a, stride, packed, out, depth, cols, add);
        if (rows == 6)
            return;
        rows -= 6;
        a += 6 * stride;
        out += 6 * N;
    }
    switch (rows) {
    case 1:
        product<1, N>(a, stride, packed, out, depth, cols, add);
        break;
    case 2:
        product<2, N>(a, stride, packed, out, depth, cols, add);
        break;
    case 3:
        product<3, N>(a, stride, packed, out, depth, cols, add);
        break;
    case 4:
        product<4, N>(a, stride, packed, out, depth, cols, add);
        break;
    case 5:
        product<5, N>(a, stride, packed, out, depth, cols, add);
        break;
    }
}

// Non-positive branch of PyTorch 2.11's AVX-512 fexp_u20. See
// ATen/cpu/vec/vec512/vec512_float.h and LICENSE-PyTorch.txt.
JINA_INLINE __m512 probability(__m512 x) {
    auto y = _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f));
    auto t = _mm512_sub_ps(y, _mm512_floor_ps(y));
    auto a = _mm512_fmadd_ps(t, _mm512_set1_ps(-0.079204240219773236f),
                             _mm512_set1_ps(-0.22433836478672356f));
    a = _mm512_fmadd_ps(a, t, _mm512_set1_ps(0.30354260500649682f));
    a = _mm512_fmadd_ps(a, t, _mm512_set1_ps(0.00010703434948458272f));
    auto z = _mm512_fmadd_ps(_mm512_sub_ps(y, a), _mm512_set1_ps(8388608.f),
                             _mm512_set1_ps(1065353216.f));
    auto ok = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.33654f), _CMP_GE_OQ);
    return _mm512_castsi512_ps(_mm512_maskz_cvttps_epi32(ok, z));
}

inline float sum_lanes(__m512 x) {
    // The Windows reference adds lanes in order, without a tree reduction.
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, x);
    float sum = tmp[0];
    for (int i = 1; i < 16; ++i)
        sum += tmp[i];
    return sum;
}

struct alignas(64) Scratch {
    float score[TILE * BLOCK], out[TILE * D], high[TILE], norm[TILE];
    bf16 p[TILE * BLOCK];

    void softmax(int row, int valid, int cols, bool prior) {
        auto lo = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        auto maximum = lo;
        for (int j = 0; j < cols; j += 16) {
            auto scale = _mm512_set1_ps(0.08838834764831845f);
            auto z = _mm512_mul_ps(_mm512_load_ps(score + row * BLOCK + j), scale);
            if (valid < j + 16)
                z = _mm512_mask_mov_ps(lo, valid <= j ? 0 : (1u << (valid - j)) - 1, z);
            maximum = _mm512_max_ps(z, maximum);
            _mm512_store_ps(score + row * BLOCK + j, z);
        }
        float current = _mm512_reduce_max_ps(maximum);
        if (prior)
            current = std::max(current, high[row]);
        auto sum = _mm512_setzero_ps();
        for (int j = 0; j < cols; j += 16) {
            auto z = probability(
                _mm512_sub_ps(_mm512_load_ps(score + row * BLOCK + j), _mm512_set1_ps(current)));
            sum = _mm512_add_ps(sum, z);
            to_bf16(p + row * BLOCK + j, z);
        }
        float partial = sum_lanes(sum);
        if (prior) {
            float ratio = std::exp(high[row] - current);
            norm[row] = partial + ratio * norm[row];
            for (int d = 0; d < D; d += 16) {
                auto dst = out + row * D + d;
                _mm512_store_ps(dst, _mm512_mul_ps(_mm512_load_ps(dst), _mm512_set1_ps(ratio)));
            }
        } else
            norm[row] = partial;
        high[row] = current;
    }
};

// Preserve the reduction panels of the reference P @ V GEMM, including
// the uneven split for an odd key width. Masked zeros may be omitted only
// AFTER determining these boundaries using the original logical width.
int panel(int start, int width) {
    if (start == 0 && width > 192 && width <= 384)
        return width / 2;
    return std::min(192, width - start);
}

struct alignas(64) Keys {
    pair32 key[D / 2 * BLOCK];
    pair32 value[BLOCK / 2 * D];

    template <class K, class V> void pack(K k, V v, int width, int count) {
        for (int d = 0; d < D / 2; d += 8) {
            for (int j = 0; j < count; ++j) {
                auto src = k(j);
#pragma GCC unroll 8
                for (int t = d; t < d + 8; ++t)
                    key[t * BLOCK + j] = reverse_pair(src + 2 * t);
            }
            if (count % 64) {
                for (int t = d; t < d + 8; ++t)
                    std::fill(key + t * BLOCK + count, key + t * BLOCK + ((count + 63) & ~63), 0);
            }
        }
        for (int start = 0; start < count;) {
            int size = std::min(panel(start, width), count - start);
            auto dst = value + ((start + 1) / 2) * D;
            for (int j = 0; j < size; j += 2) {
                auto x = v(start + j);
                auto y = j + 1 < size ? v(start + j + 1) : nullptr;
                for (int d = 0; d < D; ++d)
                    dst[(j / 2) * D + d] = (pair32(x[d]) << 16) | (y ? y[d] : 0);
            }
            start += size;
        }
    }
};

struct View {
    const bf16 *ptr;
    int batch, head, row;
    const bf16 *at(int b, int h, int m) const {
        return ptr + std::int64_t(b) * batch + std::int64_t(h) * head + std::int64_t(m) * row;
    }
};

// Reranker templates live in two immutable tensors per K/V head. Pack
// directly into the local attention workspace, even when a BF16 pair
// straddles the template boundary. Never move the reduction boundaries.
struct Prefix {
    View k, v, suffix_k, suffix_v;
    int common, limit;

    void pack(Keys &dst, int head, const View &live_k, const View &live_v,
              int prefix, int width, int count) const {
        auto rows = [&](View base, View extra, View live) {
            return [=](int i) {
                if (i < common)
                    return base.at(0, head, i);
                if (i < prefix)
                    return extra.at(0, head, i - common);
                return live.at(0, head, i - prefix);
            };
        };
        dst.pack(rows(k, suffix_k, live_k), rows(v, suffix_v, live_v), width, count);
    }
};

void attend(Scratch &s, const bf16 *q, int stride, const Keys *packed, bf16 *out, int position,
            int rows, int width) {
    for (int b = 0; b <= position; b += BLOCK) {
        const auto &keys = packed[b / BLOCK];
        int logical = std::min(BLOCK, width - b);
        int count = std::min(BLOCK, position + rows - b);
        // Stop at the final visible column for this group of queries.
        dot<BLOCK>(q, stride, keys.key, s.score, rows, D, count, false);
        for (int i = 0; i < rows; ++i) {
            s.softmax(i, std::min(BLOCK, position + i + 1 - b), (count + 15) & ~15, b > 0);
            // An odd panel can end on an even column. The extra BF16 in
            // the final dot-product pair must be zero even at a SIMD edge.
            if (count < BLOCK)
                s.p[i * BLOCK + count] = 0;
        }
        for (int d = 0; d < count;) {
            int size = std::min(panel(d, logical), count - d);
            dot<D>(s.p + d, BLOCK, keys.value + ((d + 1) / 2) * D, s.out, rows, (size + 1) & ~1,
                   D, d > 0 || b > 0);
            d += size;
        }
    }
    for (int i = 0; i < rows; ++i) {
        auto r = _mm512_set1_ps(1.f / s.norm[i]);
        for (int d = 0; d < D; d += 16)
            to_bf16(out + i * Q * D + d, _mm512_mul_ps(_mm512_load_ps(s.out + i * D + d), r));
    }
}

int chunk_size(int batch, int blocks, int threads) {
    return std::min(batch, std::max(1, std::min(8 / blocks, (threads + KV - 1) / KV)));
}

// A later causal tile has more keys to visit. Assign it first to the
// least-loaded local core. Both L3 groups can share the same immutable plan.
// Each query still visits all KV panels in the original order.
struct Plan {
    int head[6];
    short next[Q * ((8192 + TILE - 1) / TILE)];

    void build(int heads, int rows, int prefix, int tiles) {
        int load[6]{};
        std::fill_n(head, 6, -1);
        for (int t = tiles - 1; t >= 0; --t) {
            const int height = std::min(TILE, rows - t * TILE);
            const int cost = height * (prefix + t * TILE + height + 32);
            for (int h = 0; h < heads; ++h) {
                int core = int(std::min_element(load, load + 6) - load);
                load[core] += cost;
                int job = h * tiles + t;
                next[job] = short(head[core]);
                head[core] = job;
            }
        }
    }
};
} // namespace

// Caller-owned workspace is reused across the layers of ONE request.
JINA_API int jina_workspace(int batch, int length, int threads) noexcept {
    if (batch < 1 || batch > 1024 || length < 1 || length > 8192 || threads < 1 || threads > 64)
        return 0;
    int blocks = (length + BLOCK - 1) / BLOCK;
    int chunk = chunk_size(batch, blocks, threads);
    return int(sizeof(Keys) * chunk * KV * blocks + sizeof(Scratch) * threads);
}

// Each key/value head is packed once and reused by two query heads.
// The binding handles the last partial 16-column softmax with ATen.
JINA_API int jina_attention(View q, View k, View v, bf16 *out, int batch, int rows, int prefix,
                            int width, int out_rows, int threads, void *workspace,
                            int bytes, Team *team, const Prefix *cache) noexcept {
    if (!q.ptr || !k.ptr || !v.ptr || !out || batch < 1 || batch > 1024 || width < 16 ||
        width > 8192 || prefix < 0 || prefix >= width || rows < 1 ||
        rows > (width & ~15) - prefix || out_rows < rows || out_rows > width - prefix ||
        threads < 1 || threads > 64)
        return 1;
    if (cache && (!team || batch != 1 || !cache->k.ptr || !cache->v.ptr ||
                  cache->common < 1 || prefix < cache->common || prefix > cache->limit ||
                  prefix > BLOCK || (prefix > cache->common &&
                                     (!cache->suffix_k.ptr || !cache->suffix_v.ptr))))
        return 1;
    const int blocks = (prefix + rows + BLOCK - 1) / BLOCK;
    const int chunk = chunk_size(batch, blocks, threads);
    const int tiles = (rows + TILE - 1) / TILE;
    if (!workspace || reinterpret_cast<std::uintptr_t>(workspace) % 64 != 0 ||
        bytes < jina_workspace(batch, prefix + rows, threads))
        return 2;
    auto keys = static_cast<Keys *>(workspace);
    auto scratch = reinterpret_cast<Scratch *>(keys + chunk * KV * blocks);
    std::uninitialized_default_construct_n(keys, chunk * KV * blocks);
    std::uninitialized_default_construct_n(scratch, threads);
    Plan plan;
    int ng = groups(team);
    int local_heads = Q / ng;
    if (team && (threads != 6 * ng || chunk * local_heads > Q))
        return 1;
    int last_size = 0;
    for (int first = 0; first < batch; first += chunk) {
        const int size = std::min(chunk, batch - first);
        if (team && size != last_size) {
            plan.build(size * local_heads, rows, prefix, tiles);
            last_size = size;
        }
        auto pack = [&](int tid, int nt) {
            const int local = KV / ng;
            const int workers = nt / ng;
            for (int job = tid % workers; job < size * local * blocks; job += workers) {
                int b = job / (local * blocks);
                int h = (tid / workers) * local + (job / blocks) % local;
                int start = (job % blocks) * BLOCK;
                auto &dst = keys[(b * KV + h) * blocks + job % blocks];
                int logical = std::min(BLOCK, width - start);
                int count = std::min(BLOCK, prefix + rows - start);
                if (cache && start == 0) {
                    cache->pack(dst, h, k, v, prefix, logical, count);
                } else {
                    int offset = cache ? start - prefix : start;
                    auto kp = k.at(first + b, h, offset), vp = v.at(first + b, h, offset);
                    dst.pack([&](int i) { return kp + i * k.row; },
                             [&](int i) { return vp + i * v.row; }, logical, count);
                }
            }
        };
        auto consume = [&](int tid, int nt) {
            int first_job = team ? plan.head[tid % 6] : tid;
            for (int job = first_job; job >= 0 && job < size * local_heads * tiles;
                 job = team ? plan.next[job] : job + nt) {
                int h = (job / tiles) % local_heads + (tid / (nt / ng)) * local_heads;
                int b = job / (tiles * local_heads), start = (job % tiles) * TILE;
                auto packed = keys + (b * KV + h / 2) * blocks;
                int end = std::min(start + TILE, rows);
                while (start < end) {
                    int count = std::min(end - start, BLOCK - (prefix + start) % BLOCK);
                    auto dst = out + ((std::int64_t(first + b) * out_rows + start) * Q + h) * D;
                    attend(scratch[tid], q.at(first + b, h, start), q.row, packed, dst,
                           prefix + start, count, width);
                    start += count;
                }
            }
        };
        if (team && rows >= 128 && rows <= 512)
            local_phases(team, threads, pack, consume);
        else {
            parallel(team, threads, pack);
            parallel(team, threads, consume);
        }
    }
    return 0;
}
