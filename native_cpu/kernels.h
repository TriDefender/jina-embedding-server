// Windows x64. The Python binding owns every tensor through the synchronous call.
#pragma once

#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#define JINA_API extern "C" __declspec(dllexport)
// Never pass a vector return slot across the MinGW Windows x64 ABI.
#define JINA_INLINE __attribute__((always_inline)) inline

namespace jina {
using bf16 = std::uint16_t;
using pair32 = std::uint32_t;

inline pair32 pair(const bf16 *x) noexcept {
    pair32 words;
    std::memcpy(&words, x, sizeof words);
    return words;
}

JINA_INLINE void to_bf16(bf16 *dst, __m512 x) noexcept {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), (__m256i)_mm512_cvtneps_pbh(x));
}

JINA_INLINE __m512 to_float(const bf16 *src) noexcept {
    return _mm512_cvtpbh_ps((__m256bh)_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src)));
}

// Intel OpenMP's compiler ABI. Link against the copy in the pinned torch wheel.
// Do not start a second OpenMP runtime or change global thread/affinity settings.
struct Location {
    int reserved, flags, reserved2, reserved3;
    const char *source;
};
using Microtask = void (*)(int *, int *, ...);
extern "C" {
void __kmpc_fork_call(Location *, int, Microtask, ...);
int __kmpc_global_thread_num(Location *);
void __kmpc_push_num_threads(Location *, int, int);
int omp_get_num_threads();
int omp_get_dynamic();
}

template <class F> void dispatch(int *, int *tid, F *fn) noexcept {
    (*fn)(*tid, omp_get_num_threads());
}

// CCD scheduling borrows this same OpenMP team. It only changes work
// assignment, never process-wide affinity or global thread settings.
struct Team;
using Job = void (*)(void *, int, int);
bool submit(Team *, int, Job, void *, Job = nullptr, void * = nullptr) noexcept;
int groups(const Team *) noexcept;

template <class F> void execute(void *arg, int id, int n) noexcept {
    (*static_cast<F *>(arg))(id, n);
}

template <class F> inline void parallel(Team *team, int threads, F fn) noexcept {
    if (threads == 1) {
        fn(0, 1);
        return;
    }
    if (team && submit(team, threads, execute<F>, &fn))
        return;
    static Location loc{0, 2, 0, 0, ";jina;parallel;1;1;;"};
    __kmpc_push_num_threads(&loc, __kmpc_global_thread_num(&loc), threads);
    __kmpc_fork_call(&loc, 1, reinterpret_cast<Microtask>(&dispatch<F>), &fn);
}

template <class F, class G>
inline void local_phases(Team *team, int threads, F first, G second) noexcept {
    if (team && submit(team, threads, execute<F>, &first, execute<G>, &second))
        return;
    parallel(team, threads, first);
    parallel(team, threads, second);
}
} // namespace jina
