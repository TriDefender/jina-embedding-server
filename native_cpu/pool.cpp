#define NOMINMAX
#include <windows.h>
#include <atomic>
#include <new>
#include "kernels.h"

namespace jina {
namespace {
constexpr int CORES = 6, TOTAL = 2 * CORES;
using Mask = DWORD_PTR;

// Ryzen 9900X fits in one Windows processor group. Use the actual cache
// and core records, not LP numbering or an assumed order of SMT siblings.
bool topology(Mask (&caches)[2]) {
    Mask allowed, system;
    if (GetActiveProcessorGroupCount() != 1 ||
        !GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system))
        return false;
    DWORD bytes = 0;
    GetLogicalProcessorInformation(nullptr, &bytes);
    using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION;
    std::unique_ptr<Record[]> info(new (std::nothrow) Record[bytes / sizeof(Record)]);
    if (!bytes || !info || !GetLogicalProcessorInformation(info.get(), &bytes))
        return false;
    unsigned count = bytes / sizeof(Record);

    int found = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto &r = info[i];
        if (r.Relationship == RelationCache && r.Cache.Level == 3) {
            if (found == 2)
                return false;
            caches[found++] = r.ProcessorMask;
        }
    }
    if (found != 2 || (caches[0] & caches[1]))
        return false;
    if (caches[1] < caches[0])
        std::swap(caches[0], caches[1]);
    for (int g = 0; g < 2; ++g) {
        int n = 0;
        Mask seen = 0;
        for (unsigned i = 0; i < count; ++i) {
            auto &r = info[i];
            if (r.Relationship != RelationProcessorCore || !(r.ProcessorMask & caches[g]))
                continue;
            Mask usable = r.ProcessorMask & allowed;
            if (!usable || n == CORES || (r.ProcessorMask & ~caches[g]) ||
                (r.ProcessorMask & seen))
                return false;
            seen |= r.ProcessorMask;
            ++n;
        }
        if (n != CORES || seen != caches[g])
            return false;
    }
    return true;
}
} // namespace

struct alignas(64) Placement {
    std::atomic<int> observed{-1};
    std::atomic<unsigned long long> calls{0}, misses{0};
};
struct Team {
    Mask caches[2]{};
    Placement slots[TOTAL];
};

int groups(const Team *team) noexcept {
    return team ? 2 : 1;
}

struct alignas(64) Ticket {
    std::atomic<int> issued{0};
    std::atomic<int> ready{0};
};

bool submit(Team *team, int n, Job job, void *arg, Job second, void *after) noexcept {
    if (n != TOTAL)
        return false;
    // OpenMP may place the workers in a different order at each fork.
    // Local tickets grow from opposite ends of the same range. Even when
    // placement is uneven, the 12 logical jobs are executed exactly once.
    Ticket tickets[2];
    bool complete = true;
    parallel(nullptr, n, [&](int tid, int nt) {
        // A reduced team must not wait for workers that do not exist.
        // Retry the two phases separately, each with its own OpenMP join.
        if (second && nt != n) {
            if (!tid)
                complete = false;
            return;
        }
        for (int i = tid; i < n; i += nt) {
            int cpu = GetCurrentProcessorNumber();
            int side = !!(team->caches[1] & (Mask(1) << cpu));
            int index = tickets[side].issued.fetch_add(1, std::memory_order_relaxed);
            int slot = side ? n - index - 1 : index;
            job(arg, slot, n);
            if (second) {
                auto &ready = tickets[slot / CORES].ready;
                ready.fetch_add(1, std::memory_order_acq_rel);
                for (unsigned spins = 0; ready.load(std::memory_order_acquire) != CORES; ++spins) {
                    _mm_pause();
                    if ((spins & 1023) == 1023)
                        SwitchToThread();
                }
                second(after, slot, n);
            }
            auto &s = team->slots[slot];
            s.observed.store(cpu, std::memory_order_relaxed);
            s.calls.fetch_add(1, std::memory_order_relaxed);
            if (side != slot / CORES ||
                !(team->caches[side] & (Mask(1) << GetCurrentProcessorNumber())))
                s.misses.fetch_add(1, std::memory_order_relaxed);
        }
    });
    return complete;
}
} // namespace jina

using namespace jina;
JINA_API Team *jina_create() noexcept {
    std::unique_ptr<Team> team(new (std::nothrow) Team);
    if (!team || !topology(team->caches) || omp_get_dynamic())
        return nullptr;
    // Verify the actual team as well as the requested PyTorch count. The
    // local two-phase dispatch refuses a reduced team before waiting.
    auto noop = [](void *, int, int) {};
    if (!submit(team.get(), TOTAL, noop, nullptr, noop, nullptr))
        return nullptr;
    return team.release();
}

JINA_API int jina_location(Team *team, int index) noexcept {
    if (!team || index < 0 || index >= TOTAL)
        return -1;
    return team->slots[index].observed.load();
}

JINA_API unsigned long long jina_count(Team *team, int misses) noexcept {
    unsigned long long result = 0;
    for (auto &s : team->slots)
        result += (misses ? s.misses : s.calls).load(std::memory_order_relaxed);
    return result;
}

JINA_API void jina_destroy(Team *team) noexcept {
    delete team;
}
