#include "problems/tsp.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <iostream>

int main() {
    ga::Random rng(1);
    std::vector<problems::Point> points(300);
    for (auto& p : points) p = {rng.unit() * 1000, rng.unit() * 1000};
    problems::TspConfig cfg;
    cfg.eax_brood = 1; // Measure single EAX+repair apples-to-apples, plus GPX2 separately
    problems::Tsp problem(points, false, cfg);
    // Construct identical fixed random tours independent of Tsp::initialize() ordinal rules.
    std::vector<int> a(300), b(300), c(300);
    std::iota(a.begin(), a.end(), 0); rng.shuffle(a.data() + 1, a.size() - 1);
    std::iota(b.begin(), b.end(), 0); rng.shuffle(b.data() + 1, b.size() - 1);
    ga::Genes av{a.data(), a.size()}, bv{b.data(), b.size()}, cv{c.data(), c.size()};
    // Use an independent RNG to polish pa/pb so the main rng stream matches V3.1 bit-for-bit.
    std::vector<int> pa = a, pb = b;
    {
        ga::Random prep_rng(1001);
        ga::Budget init_b(UINT64_MAX);
        auto prep_ws = problem.make_workspace();
        double ca = problem.evaluate({pa.data(), pa.size()});
        problem.improve({pa.data(), pa.size()}, ca, prep_ws, prep_rng, init_b);
        double cb = problem.evaluate({pb.data(), pb.size()});
        problem.improve({pb.data(), pb.size()}, cb, prep_ws, prep_rng, init_b);
    }
    ga::ConstGenes pav{pa.data(), pa.size()}, pbv{pb.data(), pb.size()};
    auto ws = problem.make_workspace();
    ga::Budget budget(UINT64_MAX);
    auto measure = [&](const char* name, int repetitions, auto operation) {
        auto before = ga::alloc::current();
        auto start = ga::Budget::Clock::now();
        for (int i = 0; i < repetitions; ++i) operation();
        double seconds = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
        std::cout << "{\"operation\":\"" << name << "\",\"repetitions\":" << repetitions
                  << ",\"seconds\":" << seconds << ",\"per_second\":" << repetitions / seconds
                  << ",\"allocations\":" << ga::alloc::current() - before << "}\n";
    };
    volatile double sink = 0;
    measure("evaluate-300", 1000000, [&] { sink = problem.evaluate(ga::readonly(av)); });
    measure("two-opt-delta", 3000000, [&] { sink = problem.two_opt_delta(ga::readonly(av), 1 + int(rng.index(100)), 150 + int(rng.index(149))); });
    measure("ox-300", 30000, [&] { problem.ox(ga::readonly(av), ga::readonly(bv), cv, ws, rng); });
    measure("gpx2-300", 30000, [&] { problem.gpx2(pav, pbv, cv, ws); });
    measure("eax-300-with-repair", 1000, [&] { problem.eax(ga::readonly(av), ga::readonly(bv), cv, ws, rng, budget); });
    measure("local-search-300", 100, [&] { ga::copy(ga::readonly(av), cv); double cost = problem.evaluate(ga::readonly(cv)); problem.improve(cv, cost, ws, rng, budget); });
    (void)sink;
}
