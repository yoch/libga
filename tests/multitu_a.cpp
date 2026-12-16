#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/core.hpp"
#include "ga/linkage.hpp"
#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"
#include "problems/cvrp.hpp"
#include "problems/gcp.hpp"
#include "problems/maxsat.hpp"
#include "problems/pfsp.hpp"
#include "problems/qap.hpp"
#include "problems/ranking.hpp"
#include "problems/tsp.hpp"
#include "problems/vrptw.hpp"
#include <atomic>
#include <iostream>
#include <new>

std::uint64_t multitu_secondary_probe(std::size_t count);

namespace {
std::atomic<int> g_handler_calls{0};
void test_new_handler() {
    const int n = g_handler_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n >= 2) {
        std::set_new_handler(nullptr);
    }
}
} // namespace

int main() {
    // 1. Cross-TU shared allocation tracking (global operator hooks disabled under TSan where libclang_rt.tsan owns new/delete)
    const auto global_before = ga::alloc::current();
    const auto delta_b = multitu_secondary_probe(1024);
    const auto global_after = ga::alloc::current();
    if (!ga::alloc::operators_disabled_by_sanitizer && (delta_b == 0 || global_after <= global_before)) {
        std::cerr << "FAIL: cross-TU allocation tracking did not observe allocation in TU B\n";
        return 1;
    }

    // 2. C++17 [new.delete.single]: nothrow operator new MUST invoke std::get_new_handler()
    //    and return nullptr once the handler terminates retries (tested with invalid over-max
    //    alignment passed through a runtime variable so it is portable and ASan/UBSan-safe).
    volatile std::size_t invalid_align_v = (std::size_t(1) << (sizeof(std::size_t) * 8 - 1)) + 1;
    const auto bad_al = std::align_val_t(invalid_align_v);
    g_handler_calls.store(0, std::memory_order_relaxed);
    std::new_handler prev = std::set_new_handler(&test_new_handler);
    void* p = ga::alloc::operators_disabled_by_sanitizer
        ? ga::alloc::raw_alloc_nothrow(16, invalid_align_v)
        : ::operator new(16, bad_al, std::nothrow);
    std::set_new_handler(prev);
    if (p != nullptr) {
        if (ga::alloc::operators_disabled_by_sanitizer) ga::alloc::raw_free(p, true);
        else ::operator delete(p, bad_al, std::nothrow);
        std::cerr << "FAIL: over-max alignment allocation unexpectedly succeeded\n";
        return 1;
    }
    if (g_handler_calls.load(std::memory_order_relaxed) != 2) {
        std::cerr << "FAIL: nothrow operator new invoked new_handler "
                  << g_handler_calls.load(std::memory_order_relaxed) << " times (expected 2)\n";
        return 1;
    }

    // 3. Throwing operator new also invokes new_handler and throws std::bad_alloc
    g_handler_calls.store(0, std::memory_order_relaxed);
    prev = std::set_new_handler(&test_new_handler);
    bool threw_bad_alloc = false;
    try {
        void* q = ga::alloc::operators_disabled_by_sanitizer
            ? ga::alloc::raw_alloc(16, invalid_align_v)
            : ::operator new(16, bad_al);
        if (ga::alloc::operators_disabled_by_sanitizer) ga::alloc::raw_free(q, true);
        else ::operator delete(q, bad_al);
    } catch (std::bad_alloc const&) {
        threw_bad_alloc = true;
    }
    std::set_new_handler(prev);
    if (!threw_bad_alloc || g_handler_calls.load(std::memory_order_relaxed) != 2) {
        std::cerr << "FAIL: throwing operator new new_handler check failed\n";
        return 1;
    }

    std::cout << "All multi-TU & alloc_tracker tests passed.\n";
    return 0;
}
