#include "problems/tsp.hpp"
#include <cstdlib>
#include <iostream>
#include <new>
namespace { std::uint64_t allocations = 0; }
void* operator new(std::size_t n) { if (auto p = std::malloc(n ? n : 1)) { ++allocations; return p; } throw std::bad_alloc(); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
int main() {
    ga::Random rng(1);
    std::vector<problems::Point> points(300);
    for (auto& p : points) p = {rng.unit() * 1000, rng.unit() * 1000};
    problems::Tsp problem(points);
    // Construct identical fixed random tours independent of Tsp::initialize() ordinal rules.
    std::vector<int> a(300), b(300), c(300);
    std::iota(a.begin(), a.end(), 0); rng.shuffle(a.data() + 1, a.size() - 1);
    std::iota(b.begin(), b.end(), 0); rng.shuffle(b.data() + 1, b.size() - 1);
    ga::Genes av{a.data(), a.size()}, bv{b.data(), b.size()}, cv{c.data(), c.size()};
    ga::Budget budget(UINT64_MAX);
    auto measure = [&](const char* name, int repetitions, auto operation) {
        auto before = allocations;
        auto start = ga::Budget::Clock::now();
        for (int i = 0; i < repetitions; ++i) operation();
        double seconds = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
        std::cout << "{\"operation\":\"" << name << "\",\"repetitions\":" << repetitions
                  << ",\"seconds\":" << seconds << ",\"per_second\":" << repetitions / seconds
                  << ",\"allocations\":" << allocations - before << "}\n";
    };
    volatile double sink = 0;
    measure("evaluate-300", 1000000, [&] { sink = problem.evaluate(ga::readonly(av)); });
    measure("two-opt-delta", 3000000, [&] { sink = problem.two_opt_delta(ga::readonly(av), 1 + int(rng.index(100)), 150 + int(rng.index(149))); });
    measure("ox-300", 30000, [&] { problem.ox(ga::readonly(av), ga::readonly(bv), cv, rng); });
    measure("eax-300-with-repair", 1000, [&] { problem.eax(ga::readonly(av), ga::readonly(bv), cv, rng, budget); });
    measure("local-search-300", 100, [&] { ga::copy(ga::readonly(av), cv); double cost = problem.evaluate(ga::readonly(cv)); problem.improve(cv, cost, rng, budget); });
    (void)sink;
}
