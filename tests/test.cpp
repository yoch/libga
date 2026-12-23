#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/linkage.hpp"
#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"
#include "problems/assignment.hpp"
#include "problems/cvrp.hpp"
#include "problems/gcp.hpp"
#include "problems/maxsat.hpp"
#include "problems/pfsp.hpp"
#include "problems/qap.hpp"
#include "problems/ranking.hpp"
#include "problems/tsp.hpp"
#include "problems/vrptw.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <set>
#include <thread>

#define CHECK(condition) do { \
    if (!(condition)) \
        throw std::runtime_error(std::string("check failed: ") + #condition + " at line " + std::to_string(__LINE__)); \
} while (false)

static double exact_tsp(problems::Tsp const& p) {
    const int n = int(p.size()), m = 1 << n;
    std::vector<double> dp(std::size_t(m) * n, INFINITY);
    dp[n] = 0;
    for (int s = 1; s < m; s += 2) for (int i = 0; i < n; ++i) if ((s >> i) & 1) {
        const double base = dp[std::size_t(s) * n + i];
        for (int j = 1; j < n; ++j) if (!((s >> j) & 1)) {
            double& target = dp[std::size_t(s | (1 << j)) * n + j];
            target = std::min(target, base + p.distance_at(i, j));
        }
    }
    double best = INFINITY;
    for (int i = 0; i < n; ++i) best = std::min(best, dp[std::size_t(m - 1) * n + i] + p.distance_at(i, 0));
    return best;
}

static void tsp_properties() {
    ga::Random rng(936);
    std::uint64_t repairs = 0;
    for (int n = 1; n <= 90; ++n) {
        std::vector<problems::Point> points(n);
        for (auto& pt : points) pt = {rng.unit() * 100, rng.unit() * 100};
        problems::Tsp problem(points);
        std::vector<int> a(n), b(n), c(n), saved(n);
        ga::Genes av{a.data(), a.size()}, bv{b.data(), b.size()}, cv{c.data(), c.size()};
        for (int trial = 0; trial < 80; ++trial) {
            problem.initialize(av, rng, trial);
            problem.initialize(bv, rng, trial + 1);
            saved = a;
            CHECK(problem.valid(ga::readonly(av)));
            CHECK(problem.valid(ga::readonly(bv)));
            problem.ox(ga::readonly(av), ga::readonly(bv), cv, rng);
            CHECK(problem.valid(ga::readonly(cv)));
            ga::Budget cross_budget(trial % 7 == 0 ? std::uint64_t(trial) : UINT64_C(10000000));
            problem.eax(ga::readonly(av), ga::readonly(bv), cv, rng, cross_budget);
            CHECK(problem.valid(ga::readonly(cv)));
            CHECK(a == saved);
            problem.mutate(cv, rng);
            CHECK(problem.valid(ga::readonly(cv)));
            double cost = problem.evaluate(ga::readonly(cv));
            ga::Budget local_budget(trial % 5 == 0 ? 3 : 1000000);
            problem.improve(cv, cost, rng, local_budget);
            CHECK(problem.valid(ga::readonly(cv)));
            CHECK(std::abs(cost - problem.evaluate(ga::readonly(cv))) < 1e-7);
            CHECK(a == saved);
            if (n > 2) {
                int i = 1 + int(rng.index(n - 1)), j = 1 + int(rng.index(n - 1));
                if (i > j) std::swap(i, j);
                problem.reverse(cv, i, j, cost);
                CHECK(std::abs(cost - problem.evaluate(ga::readonly(cv))) < 1e-7);
            }
        }
        repairs += problem.stats().repairs;
        std::reverse(a.begin() + 1, a.end());
        CHECK(problem.distance(ga::readonly(av), ga::readonly(av)) == 0);
        b = a;
        std::reverse(b.begin() + 1, b.end());
        CHECK(problem.distance(ga::readonly(av), ga::readonly(bv)) == 0);
        CHECK(problem.hash(ga::readonly(av)) == problem.hash(ga::readonly(bv)));
    }
    CHECK(repairs > 0);
    // Explicit three disconnected triangles, joined independently from EAX generation.
    std::vector<problems::Point> points(9);
    for (int i = 0; i < 9; ++i) points[i] = {double(i), double(i % 3)};
    problems::Tsp p(points);
    std::vector<std::array<int, 2>> cover(9);
    for (int i = 0; i < 9; ++i) { int start = i / 3 * 3; cover[i] = {start + (i + 1) % 3, start + (i + 2) % 3}; }
    std::vector<int> out(9);
    ga::Genes tour{out.data(), out.size()};
    ga::Budget budget(100000);
    CHECK(p.repair_cover(cover, tour, budget));
    CHECK(p.valid(ga::readonly(tour)));
    CHECK(p.stats().repairs == 2);
    ga::Budget none(0);
    CHECK(!p.repair_cover(cover, tour, none));
    CHECK(p.stats().repair_aborts == 1);
}

static void gpx2_and_zobrist_tests() {
    // 1. Pure degree-4 figure-8 union graph (0 common edges around portals 0, 4, 8, 12) with 3 independent components!
    // Place cities on x-axis so natural increasing order inside each block is strictly shorter than scrambled order.
    const int n = 16;
    std::vector<problems::Point> line_pts(n);
    for (int i = 0; i < n; ++i) line_pts[i] = {std::cos(2.0 * 3.141592653589793 * i / n) * 100.0,
                                               std::sin(2.0 * 3.141592653589793 * i / n) * 100.0};
    problems::Tsp circle_tsp(line_pts);
    // Construct A and B where A is optimal on block [0..4] & [8..12], and B is optimal (even reversed!) on [4..8] & [12..0]:
    // Optimal tour is [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15].
    std::vector<int> a = {0, 1, 2, 3, 4,  7, 5, 6,  8, 9, 10, 11, 12,  15, 13, 14};
    // B traverses [4..8] optimally in REVERSE and visits blocks in figure-8 order so portals 4 and 12 have degree 4!
    std::vector<int> b = {0, 3, 1, 2, 4,  15, 14, 13, 12,  11, 9, 10, 8,  7, 6, 5};
    // Note: in B: 12->13->14->15->4? Wait: portals of block [12..0] must match {12, 0}!
    // Make B traverse [0<-15<-14<-13<-12] and [8<-7<-6<-5<-4] with figure-8 degree-4 portals at {0, 4, 8, 12}:
    // Cycle B: 0 -> (2, 1, 3) -> 4 -> (5, 6, 7) -> 8 -> (10, 9, 11) -> 12 -> (13, 14, 15) -> 0, or reversed orientation:
    b = {0, 15, 14, 13, 12, 10, 11, 9, 8, 7, 6, 5, 4, 2, 3, 1};
    const double opt_circle = circle_tsp.evaluate({std::vector<int>{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}.data(), 16});
    std::vector<int> child(n);
    CHECK(circle_tsp.gpx2({a.data(), n}, {b.data(), n}, {child.data(), n}));
    CHECK(circle_tsp.valid({child.data(), n}));
    CHECK(std::abs(circle_tsp.evaluate({child.data(), n}) - opt_circle) < 1e-8);

    // 2. Hostile internal-common-edge wrap test: A has 0-1-2-3-4-5, B has 0-3-4-1-2-5 (common edge 3-4 inside component!),
    //    tested across ALL cyclic shifts of vertex labels so the component wraps around index 0!
    for (int shift = 0; shift < 12; ++shift) {
        std::vector<problems::Point> pts(12);
        for (int k = 0; k < 12; ++k) {
            const int v = (k + shift) % 12;
            pts[v] = {std::cos(2.0 * 3.141592653589793 * k / 12) * 50.0,
                      std::sin(2.0 * 3.141592653589793 * k / 12) * 50.0};
        }
        problems::Tsp tp(pts);
        auto lab = [&](int k) { return (k + shift) % 12; };
        // Optimal cyclic order is lab(0), lab(1), ..., lab(11).
        // Put suboptimal order 0-3-4-1-2-5 in A (contains internal edge lab(3)-lab(4)) and optimal 0-1-2-3-4-5 in B!
        std::vector<int> pa = {lab(0), lab(3), lab(4), lab(1), lab(2), lab(5), lab(6), lab(7), lab(8), lab(9), lab(10), lab(11)};
        std::vector<int> pb = {lab(0), lab(1), lab(2), lab(3), lab(4), lab(5), lab(6), lab(9), lab(10), lab(7), lab(8), lab(11)};
        tp.normalize({pa.data(), 12});
        tp.normalize({pb.data(), 12});
        std::vector<int> out(12), opt_t(12);
        for (int k = 0; k < 12; ++k) opt_t[k] = lab(k);
        tp.normalize({opt_t.data(), 12});
        CHECK(tp.gpx2({pa.data(), 12}, {pb.data(), 12}, {out.data(), 12}));
        CHECK(tp.valid({out.data(), 12}));
        CHECK(std::abs(tp.evaluate({out.data(), 12}) - tp.evaluate({opt_t.data(), 12})) < 1e-8);
    }

    // 3. Property test on 150 random polished tour pairs: GPX2 preserves parent edge set E_A U E_B and never worsens fitness.
    ga::Random rng(2026);
    for (int sz : {12, 35, 80}) {
        std::vector<problems::Point> pts(sz);
        for (auto& pt : pts) pt = {rng.unit() * 400, rng.unit() * 400};
        problems::Tsp tp(pts);
        std::vector<int> x(sz), y(sz), z(sz);
        for (int t = 0; t < 40; ++t) {
            tp.initialize({x.data(), std::size_t(sz)}, rng, t);
            tp.initialize({y.data(), std::size_t(sz)}, rng, t + 100);
            ga::Budget b1(200000), b2(200000);
            double cx = tp.evaluate({x.data(), std::size_t(sz)}), cy = tp.evaluate({y.data(), std::size_t(sz)});
            tp.improve({x.data(), std::size_t(sz)}, cx, rng, b1);
            tp.improve({y.data(), std::size_t(sz)}, cy, rng, b2);
            const bool changed = tp.gpx2({x.data(), std::size_t(sz)}, {y.data(), std::size_t(sz)}, {z.data(), std::size_t(sz)});
            CHECK(tp.valid({z.data(), std::size_t(sz)}));
            const double cz = tp.evaluate({z.data(), std::size_t(sz)});
            CHECK(cz <= cx + 1e-8);
            if (changed) {
                // Every edge of z must belong to x or y (strict edge transmission property of Partition Crossover).
                std::set<std::pair<int, int>> allowed;
                for (int i = 0; i < sz; ++i) {
                    int u1 = x[i], v1 = x[(i + 1) % sz]; if (u1 > v1) std::swap(u1, v1); allowed.insert({u1, v1});
                    int u2 = y[i], v2 = y[(i + 1) % sz]; if (u2 > v2) std::swap(u2, v2); allowed.insert({u2, v2});
                }
                for (int i = 0; i < sz; ++i) {
                    int u = z[i], v = z[(i + 1) % sz]; if (u > v) std::swap(u, v);
                    CHECK(allowed.count({u, v}) == 1);
                }
            }
            // Zobrist hash invariance under rotation & reversal
            const auto hx = tp.hash({x.data(), std::size_t(sz)});
            std::vector<int> rot = x;
            std::rotate(rot.begin(), rot.begin() + (t % sz), rot.end());
            CHECK(tp.hash({rot.data(), std::size_t(sz)}) == hx);
            std::reverse(rot.begin(), rot.end());
            CHECK(tp.hash({rot.data(), std::size_t(sz)}) == hx);
        }
    }
}

static void three_opt_and_lk_tests() {
    ga::Random rng(673);
    std::uint64_t moves = 0, lk_moves = 0, ns_moves = 0;
    std::array<std::uint64_t, 4> types{};
    for (int n = 4; n <= 80; ++n) {
        std::vector<problems::Point> pts(n);
        for (auto& pt : pts) pt = {rng.unit() * 500, rng.unit() * 500};
        problems::TspConfig config;
        config.three_opt = 12;
        config.lk_depth = (n % 2 == 0) ? 6 : 4; // Exercise deeper LK (depth 6) as well as depth 4
        problems::Tsp p(pts, false, config);
        std::vector<int> x(n);
        ga::Genes v{x.data(), x.size()};
        for (int trial = 0; trial < 15; ++trial) {
            p.initialize(v, rng, trial);
            double score = p.evaluate(ga::readonly(v)), start = score;
            ga::Budget budget(trial < 5 ? std::uint64_t(trial * 200 + 1) : UINT64_C(2000000));
            p.improve(v, score, rng, budget);
            CHECK(p.valid(ga::readonly(v)));
            CHECK(score <= start + 1e-8);
            CHECK(std::abs(score - p.evaluate(ga::readonly(v))) < 1e-7);
        }
        moves += p.stats().three_moves;
        lk_moves += p.stats().lk_moves;
        ns_moves += p.stats().nonseq_moves;
        for (int i = 0; i < 4; ++i) types[i] += p.stats().three_types[i];
    }
    CHECK(moves > 0);
    CHECK(lk_moves > 0);
    CHECK(ns_moves > 0);
    for (auto count : types) CHECK(count > 0);

    std::vector<problems::Point> pts(40);
    for (auto& pt : pts) pt = {rng.unit() * 100, rng.unit() * 100};
    problems::Tsp p(pts, true);
    std::vector<int> a(40), b(40);
    ga::Genes av{a.data(), 40}, bv{b.data(), 40};
    for (int t = 0; t < 20; ++t) {
        p.initialize(av, rng, t);
        p.initialize(bv, rng, t + 1);
        CHECK(p.same(ga::readonly(av), ga::readonly(bv)) == (p.distance(ga::readonly(av), ga::readonly(bv)) == 0));
        b = a;
        std::reverse(b.begin() + 1, b.end());
        CHECK(p.same(ga::readonly(av), ga::readonly(bv)));
        std::rotate(b.begin(), b.begin() + 7, b.end());
        CHECK(p.same(ga::readonly(av), ga::readonly(bv)));
    }

    auto throws_invalid = [](auto fn) {
        try { fn(); return false; } catch (std::invalid_argument const&) { return true; }
    };
    problems::TspConfig bad_cfg; bad_cfg.neighbours = -1;
    CHECK(throws_invalid([&] { problems::Tsp bad(pts, false, bad_cfg); }));
    problems::TspConfig bad_lk; bad_lk.lk_depth = 8;
    CHECK(throws_invalid([&] { problems::Tsp bad(pts, false, bad_lk); }));
    std::vector<problems::Point> nan_pts = {{0, 0}, {std::numeric_limits<double>::quiet_NaN(), 1}};
    CHECK(throws_invalid([&] { problems::Tsp bad(nan_pts); }));
    std::vector<problems::Point> ovf_pts = {{-1e308, 0}, {1e308, 0}};
    CHECK(throws_invalid([&] { problems::Tsp bad(ovf_pts); }));
    std::vector<problems::Point> huge_pts(30);
    for (int i = 0; i < 30; ++i) huge_pts[i] = {(i % 2 ? 1e307 : -1e307), double(i % 3) * 1e306};
    problems::Tsp huge(huge_pts);
    CHECK(huge.size() == 30);
    CHECK(throws_invalid([&] { ga::Budget bad(ga::Budget::Clock::now(), -1.0); }));
    CHECK(throws_invalid([&] { ga::Budget bad(ga::Budget::Clock::now(), std::numeric_limits<double>::infinity()); }));
}

struct WideDistanceProblem {
    using Gene = double;
    std::size_t size() const { return 2; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) { x[0] = rng.unit() * 100; x[1] = rng.unit() * 100; }
    double evaluate(ga::View<const double> x) const { return x[0] * x[0] + x[1] * x[1]; }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out, ga::Random&, ga::Budget&) {
        out[0] = (a[0] + b[0]) * 0.5; out[1] = (a[1] + b[1]) * 0.5;
    }
    void mutate(ga::View<double> x, ga::Random& rng) { x[rng.index(2)] *= 0.95; }
    double distance(ga::View<const double> a, ga::View<const double> b) const { return std::hypot(a[0] - b[0], a[1] - b[1]); }
};

static void engine_and_island_tests() {
    ga::Random rng(77);
    for (int kind = 0; kind < 4; ++kind) for (int n : {1, 2, 3, 8, 9, 35}) {
        std::vector<problems::Point> points(n);
        for (int i = 0; i < n; ++i) {
            if (kind == 0) points[i] = {0, 0};
            if (kind == 1) points[i] = {double(i), 0};
            if (kind == 2) points[i] = {double(i % 3), double(i % 4)};
            if (kind == 3) points[i] = {rng.unit() * 50, rng.unit() * 50};
        }
        for (bool crowding : {false, true}) {
            problems::Tsp p(points);
            ga::Config config;
            config.stagnation = 30;
            config.crowding = crowding;
            config.diversity = !crowding;
            ga::Engine<problems::Tsp> e(p, 31, config);
            const auto alloc_before = ga::alloc::current();
            ga::Budget b(120000);
            e.run(b);
            CHECK(ga::alloc::current() == alloc_before);
            CHECK(p.valid(e.best()));
            CHECK(e.best_score() == p.evaluate(e.best()));
            CHECK(b.work == 120000);
            for (std::size_t i = 0; i < e.population_size(); ++i) {
                CHECK(p.valid(e.member(i)));
                CHECK(e.member_score(i) == p.evaluate(e.member(i)));
                CHECK(e.best_score() <= e.member_score(i));
            }
            // Reusing the SAME Tsp instance must remain deterministic.
            ga::Engine<problems::Tsp> e2(p, 31, config);
            ga::Budget b2(120000);
            e2.run(b2);
            CHECK(std::equal(e.best().begin(), e.best().end(), e2.best().begin()));
            CHECK(e.best_score() == e2.best_score());
            CHECK(e.stats.children == e2.stats.children);
            if (n <= 9) CHECK(std::abs(e.best_score() - exact_tsp(p)) < 1e-8);
        }
        for (bool crowding : {false, true}) {
            problems::Tsp p(points);
            ga::Config cfg; cfg.population = 8; cfg.crowding = crowding; cfg.diversity = !crowding;
            ga::Engine<problems::Tsp> resumed(p, 2, cfg);
            ga::Budget expired_b(ga::Budget::Clock::now(), 0);
            resumed.run(expired_b);
            CHECK(p.valid(resumed.best()));
            CHECK(expired_b.work == 0);
            CHECK(resumed.population_size() == 1);
            ga::Budget fresh(500000);
            resumed.run(fresh);
            CHECK(resumed.population_size() >= 1 && resumed.population_size() <= 8);
            for (std::size_t i = 0; i < resumed.population_size(); ++i)
                for (std::size_t j = i + 1; j < resumed.population_size(); ++j)
                    CHECK(!p.same(resumed.member(i), resumed.member(j)));
            CHECK(p.valid(resumed.best()));
        }
    }

    // Multi-island determinism, zero hot-loop allocations, and thread-safe concurrent sharing of const Problem!
    std::vector<problems::Point> isl_pts(60);
    for (auto& pt : isl_pts) pt = {rng.unit() * 500, rng.unit() * 500};
    problems::Tsp shared_tsp(isl_pts);
    ga::IslandConfig icfg;
    icfg.islands = 3;
    icfg.migration_work = 40000;
    icfg.base.population = 10;
    ga::IslandEngine<problems::Tsp> ie1(shared_tsp, 901, icfg);
    ga::IslandEngine<problems::Tsp> ie2(shared_tsp, 901, icfg);
    const auto alloc_before = ga::alloc::current();
    ga::Budget ib1(300000), ib2(300000);
    ie1.run(ib1);
    ie2.run(ib2);
    CHECK(ga::alloc::current() == alloc_before);
    CHECK(shared_tsp.valid(ie1.best()));
    CHECK(ie1.best_score() == ie2.best_score());
    CHECK(std::equal(ie1.best().begin(), ie1.best().end(), ie2.best().begin()));

    // Concurrent std::thread execution sharing the exact same const problems::Tsp instance!
    const problems::Tsp& const_tsp = shared_tsp;
    std::vector<int> t_tour1(60), t_tour2(60);
    double t_sc1 = 0.0, t_sc2 = 0.0;
    std::thread th1([&] {
        ga::Engine<const problems::Tsp> eng(const_tsp, 444);
        ga::Budget bg(200000);
        eng.run(bg);
        CHECK(const_tsp.valid(eng.best(), eng.workspace()));
        t_sc1 = eng.best_score();
        ga::copy(eng.best(), {t_tour1.data(), 60});
    });
    std::thread th2([&] {
        ga::Engine<const problems::Tsp> eng(const_tsp, 444);
        ga::Budget bg(200000);
        eng.run(bg);
        CHECK(const_tsp.valid(eng.best(), eng.workspace()));
        t_sc2 = eng.best_score();
        ga::copy(eng.best(), {t_tour2.data(), 60});
    });
    th1.join();
    th2.join();
    CHECK(t_sc1 == t_sc2);
    CHECK(t_tour1 == t_tour2);

    // Static trait & API regression checks: View<int> must NOT be convertible to View<const double>.
    static_assert(!std::is_convertible<ga::View<int>, ga::View<const double>>::value, "View cross-type conversion bug");
    static_assert(!std::is_convertible<ga::View<const int>, ga::View<const double>>::value, "Const View cross-type conversion bug");
    static_assert(std::is_convertible<ga::View<int>, ga::View<const int>>::value, "View<T> -> View<const T> must work");

    // Verify GPX2 handles: (a) L > n/2 component straddling both 0 and n/2, (b) >= 8 internal common vertices,
    // and (c) enclosing component when an inner component does not improve.
    {
        // (a) L > n/2 straddling 0 and n/2
        std::vector<problems::Point> cpts(10);
        const int ord10[10] = {9, 3, 0, 4, 1, 5, 2, 6, 7, 8};
        for (int k = 0; k < 10; ++k) {
            const double ang = 2.0 * 3.141592653589793 * k / 10.0;
            cpts[ord10[k]] = {100.0 + 100.0 * std::cos(ang), 100.0 + 100.0 * std::sin(ang)};
        }
        problems::Tsp gp10(cpts);
        std::vector<int> a10 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<int> b10 = {0, 4, 1, 5, 2, 6, 8, 7, 9, 3};
        std::vector<int> o10(10);
        CHECK(gp10.gpx2({a10.data(), 10}, {b10.data(), 10}, {o10.data(), 10}));
        CHECK(gp10.valid({o10.data(), 10}));
        CHECK(gp10.evaluate({o10.data(), 10}) < std::min(gp10.evaluate({a10.data(), 10}), gp10.evaluate({b10.data(), 10})) - 1e-6);

        // (b) Long internal common subpath (>= 8 vertices) must not pollute GPX2 bucket probes.
        std::vector<problems::Point> cpts22(22);
        const int ord22[22] = {0, 12, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 14, 15, 17, 16, 18, 19, 20, 21};
        for (int k = 0; k < 22; ++k) {
            const double ang = 2.0 * 3.141592653589793 * k / 22.0;
            cpts22[ord22[k]] = {100.0 + 100.0 * std::cos(ang), 100.0 + 100.0 * std::sin(ang)};
        }
        problems::Tsp gp22(cpts22);
        std::vector<int> a22(22); std::iota(a22.begin(), a22.end(), 0);
        std::vector<int> b22 = {0, 12, 13, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 14, 15, 17, 16, 18, 19, 20, 21};
        std::vector<int> o22(22);
        CHECK(gp22.gpx2({a22.data(), 22}, {b22.data(), 22}, {o22.data(), 22}));
        CHECK(gp22.valid({o22.data(), 22}));
        CHECK(gp22.evaluate({o22.data(), 22}) < gp22.evaluate({a22.data(), 22}) - 100.0);

        // (c) Enclosing component must not be masked by an unswitched inner component.
        std::vector<problems::Point> pts12 = {
            {3, 1}, {0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 1},
            {0, 2}, {1, 2}, {2, 2}, {3, 2}, {3, 3}, {0, 3}
        };
        problems::Tsp gp12(pts12);
        std::vector<int> a12 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        std::vector<int> b12 = {0, 4, 2, 3, 1, 5, 6, 8, 7, 9, 10, 11};
        std::vector<int> o12(12);
        CHECK(gp12.gpx2({a12.data(), 12}, {b12.data(), 12}, {o12.data(), 12}));
        CHECK(gp12.valid({o12.data(), 12}));
        CHECK(gp12.evaluate({o12.data(), 12}) < gp12.evaluate({a12.data(), 12}) - 1.0);
    }

    WideDistanceProblem wp;
    ga::Config bad_stag; bad_stag.renewal = true; bad_stag.stagnation = 0;
    bool caught = false;
    try { ga::Engine<WideDistanceProblem> bad(wp, 1, bad_stag); } catch (std::invalid_argument const&) { caught = true; }
    CHECK(caught);
    ga::Config wcfg; wcfg.population = 12; wcfg.diversity = true; wcfg.crowding = false;
    ga::Engine<WideDistanceProblem> we(wp, 7, wcfg);
    ga::Budget wb(5000);
    we.run(wb);
    CHECK(we.best_score() < 10.0);

    std::vector<problems::Point> points(300);
    for (auto& pt : points) pt = {rng.unit() * 1000, rng.unit() * 1000};
    problems::Tsp p(points);
    std::vector<int> x(300);
    ga::Genes v{x.data(), x.size()};
    p.initialize(v, rng, 3);
    double score = p.evaluate(ga::readonly(v));
    const auto start = ga::Budget::Clock::now();
    ga::Budget b(start, 0.0003);
    p.improve(v, score, rng, b);
    CHECK(p.valid(ga::readonly(v)));
    CHECK(std::abs(score - p.evaluate(ga::readonly(v))) < 1e-7);
    CHECK(std::chrono::duration<double>(ga::Budget::Clock::now() - start).count() < 0.2);
}

struct RealProblem {
    using Gene = double;
    std::size_t size() const { return 4; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) { for (auto& v : x) v = rng.unit() * 2 - 1; }
    double evaluate(ga::View<const double> x) const { double cost = 0; for (auto v : x) cost += v * v; return cost; }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out, ga::Random&, ga::Budget&) {
        for (std::size_t i = 0; i < out.size; ++i) out[i] = (a[i] + b[i]) * 0.5;
    }
    void mutate(ga::View<double> x, ga::Random& rng) { x[rng.index(x.size)] *= 0.9; }
};

struct RastriginProblem {
    std::size_t dim;
    std::size_t size() const noexcept { return dim; }
    double lower(std::size_t) const noexcept { return -5.12; }
    double upper(std::size_t) const noexcept { return 5.12; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 10.0 * double(dim);
        for (std::size_t i = 0; i < dim; ++i)
            s += x[i] * x[i] - 10.0 * std::cos(6.283185307179586 * x[i]);
        return s;
    }
};

struct WeightedKnapsackDecoder {
    std::vector<double> values, weights;
    double cap;
    std::size_t size() const noexcept { return values.size(); }
    double decode(ga::View<const double> keys) const noexcept {
        // Greedy priority order induced by keys > 0.5 / sorted key values without allocation (fixed small N = 16).
        int idx[16];
        const int n = int(values.size());
        for (int i = 0; i < n; ++i) idx[i] = i;
        for (int i = 1; i < n; ++i) {
            int cur = idx[i], j = i - 1;
            while (j >= 0 && keys[idx[j]] < keys[cur]) { idx[j + 1] = idx[j]; --j; }
            idx[j + 1] = cur;
        }
        double w = 0.0, v = 0.0;
        for (int k = 0; k < n; ++k) {
            const int item = idx[k];
            if (keys[item] > 0.25 && w + weights[item] <= cap) {
                w += weights[item];
                v += values[item];
            }
        }
        return v;
    }
};

static void real_brkga_and_linkage_tests() {
    // 1. Continuous operators box bounds + L-SHADE zero-allocation multimodal optimization
    ga::Random rng(42);
    double a[6] = {-4.0, -1.0, 0.0, 1.5, 3.2, 5.0};
    double b[6] = {3.5, -2.5, 0.2, -1.5, 4.9, -5.0};
    double c[6] = {0.0, 2.0, -3.0, 0.5, -1.0, 1.0};
    double out[6], scratch[12];
    for (int t = 0; t < 100; ++t) {
        ga::real::sbx_crossover({a, 6}, {b, 6}, {out, 6}, -5.0, 5.0, 15.0, rng);
        ga::real::polynomial_mutation({out, 6}, -5.0, 5.0, 0.4, 20.0, rng);
        for (double v : out) CHECK(v >= -5.0 && v <= 5.0 && std::isfinite(v));
        ga::real::laplace_crossover({a, 6}, {b, 6}, {out, 6}, -5.0, 5.0, 0.2, rng);
        for (double v : out) CHECK(v >= -5.0 && v <= 5.0 && std::isfinite(v));
        ga::real::pcx_crossover({a, 6}, {b, 6}, {c, 6}, {out, 6}, {scratch, 12}, -5.0, 5.0, 0.1, 0.1, rng);
        for (double v : out) CHECK(v >= -5.0 && v <= 5.0 && std::isfinite(v));
    }
    // Verify PCX orthogonal component is truly orthogonal to primary direction d = p0 - mean,
    // and SBX remains finite even if inputs lie slightly outside [lo, hi].
    {
        double p0[4] = {2.0, 2.0, 0.0, 0.0}, p1[4] = {0.0, 1.0, 2.0, 0.0}, p2[4] = {1.0, 0.0, -2.0, 0.0};
        double pcx_out[4], pcx_scr[8];
        double mean[4] = {1.0, 1.0, 0.0, 0.0};
        double d[4] = {p0[0] - mean[0], p0[1] - mean[1], p0[2] - mean[2], p0[3] - mean[3]};
        for (int t = 0; t < 20; ++t) {
            ga::real::pcx_crossover({p0, 4}, {p1, 4}, {p2, 4}, {pcx_out, 4}, {pcx_scr, 8}, -100.0, 100.0, 0.5, 0.0, rng);
            double dot = 0.0;
            for (int i = 0; i < 4; ++i) dot += (pcx_out[i] - p0[i]) * d[i];
            CHECK(std::abs(dot) < 1e-12);
        }
        double out_sbx[2], bad_a[2] = {-5.5, 5.5}, bad_b[2] = {-4.0, 4.0};
        ga::real::sbx_crossover({bad_a, 2}, {bad_b, 2}, {out_sbx, 2}, -5.0, 5.0, 15.0, rng);
        CHECK(std::isfinite(out_sbx[0]) && std::isfinite(out_sbx[1]) && out_sbx[0] >= -5.0 && out_sbx[1] <= 5.0);
    }

    RastriginProblem rast{8};
    ga::real::LShade<RastriginProblem> shade1(rast, 12345);
    ga::real::LShade<RastriginProblem> shade2(rast, 12345);
    const auto alloc_before = ga::alloc::current();
    ga::Budget sb1(45000), sb2(45000);
    shade1.run(sb1);
    shade2.run(sb2);
    CHECK(ga::alloc::current() == alloc_before);
    CHECK(shade1.best_score() == shade2.best_score());
    CHECK(shade1.best_score() < 1e-8); // Exact global minimum of multimodal 8D Rastrigin is 0.0!

    // 2. BRKGA-IPR zero-allocation exact knapsack check
    WeightedKnapsackDecoder dec{
        {18, 25, 11, 32, 14, 29, 21, 17, 23, 19, 27, 15},
        { 5,  7,  4,  9,  4,  8,  6,  5,  7,  6,  8,  5},
        26.0
    };
    double exact_kp = 0.0;
    for (int mask = 0; mask < (1 << 12); ++mask) {
        double w = 0, v = 0;
        for (int i = 0; i < 12; ++i) if ((mask >> i) & 1) { w += dec.weights[i]; v += dec.values[i]; }
        if (w <= dec.cap) exact_kp = std::max(exact_kp, v);
    }
    ga::real::BrkgaProblem<WeightedKnapsackDecoder, ga::Objective::maximize> brkga(dec);
    ga::Config bcfg; bcfg.population = 24;
    ga::Engine<decltype(brkga), ga::Objective::maximize> beng(brkga, 77, bcfg);
    const auto alloc_b2 = ga::alloc::current();
    ga::Budget bb(15000);
    beng.run(bb);
    CHECK(ga::alloc::current() == alloc_b2);
    CHECK(std::abs(beng.best_score() - exact_kp) < 1e-9);

    // 3. LinkageTree / GOMEA on Deceptive Concatenated 4-bit Trap (6 blocks = 24 bits, global max = 24.0)
    // Shuffle bit positions across the chromosome so tight linkage is NOT contiguous (requires genuine MI linkage learning!).
    const int n_bits = 24, P = 80;
    std::vector<int> perm(n_bits);
    std::iota(perm.begin(), perm.end(), 0);
    rng.shuffle(perm.data(), n_bits);

    auto eval_trap = [&](ga::ConstGenes x) noexcept -> double {
        double total = 0.0;
        for (int blk = 0; blk < 6; ++blk) {
            int ones = 0;
            for (int k = 0; k < 4; ++k) ones += x[perm[blk * 4 + k]];
            total += (ones == 4) ? 4.0 : double(3 - ones); // deceptive attractor at 0000 (score 3) vs 1111 (score 4)
        }
        return total;
    };

    std::vector<int> pop(P * n_bits), backup(n_bits), elite(n_bits, 0);
    std::vector<double> scores(P);
    double elite_sc = -1.0;
    for (int i = 0; i < P; ++i) {
        for (int j = 0; j < n_bits; ++j) pop[i * n_bits + j] = int(rng.next() & 1);
        scores[i] = eval_trap({pop.data() + i * n_bits, n_bits});
        if (scores[i] > elite_sc) {
            elite_sc = scores[i];
            std::copy(pop.begin() + i * n_bits, pop.begin() + (i + 1) * n_bits, elite.begin());
        }
    }
    ga::LinkageTree lt(n_bits, 2);
    ga::Budget gomea_budget(200000);
    const auto alloc_lt = ga::alloc::current();
    for (int gen = 0; gen < 25 && elite_sc < 24.0; ++gen) {
        lt.rebuild(pop.data(), P, rng);
        CHECK(lt.subset_count() == 2 * n_bits - 2);
        for (int i = 0; i < P; ++i) {
            ga::Genes xi{pop.data() + i * n_bits, n_bits};
            lt.optimal_mixing<ga::Objective::maximize>(
                xi, scores[i], pop.data(), P, {elite.data(), n_bits}, elite_sc,
                backup.data(), eval_trap, rng, gomea_budget);
            if (scores[i] > elite_sc) {
                elite_sc = scores[i];
                std::copy(xi.begin(), xi.end(), elite.begin());
            }
        }
    }
    CHECK(ga::alloc::current() == alloc_lt);
    CHECK(elite_sc == 24.0);
}

static void cvrp_maxsat_qap_tests() {
    ga::Random rng(555);

    // 1. CVRP: Verify O(n) monotonic-queue Split matches O(n^2) Bellman DP across 120 random instances + exact N=6 optimum
    for (int n = 1; n <= 45; ++n) {
        const int Q = 15 + int(rng.index(30));
        std::vector<problems::CvrpCustomer> cust(n);
        for (auto& c : cust) c = {rng.unit() * 200.0, rng.unit() * 200.0, 1 + int(rng.index(std::min(Q, 12)))};
        problems::Cvrp vrp(100.0, 100.0, cust, Q, (n % 2 == 0));
        auto ws = vrp.make_workspace();
        std::vector<int> tour(n);
        std::iota(tour.begin(), tour.end(), 1);
        for (int t = 0; t < 3; ++t) {
            rng.shuffle(tour.data(), std::size_t(n));
            const double fast = vrp.decode_routes({tour.data(), std::size_t(n)}, ws);
            // Reference O(n^2) Bellman DP
            std::vector<double> dp(n + 1, INFINITY);
            dp[0] = 0.0;
            for (int i = 0; i < n; ++i) {
                int load = 0;
                double dist = 0.0;
                for (int j = i + 1; j <= n; ++j) {
                    const int u = tour[j - 1];
                    load += vrp.demand(u);
                    if (load > Q) break;
                    if (j == i + 1) dist = vrp.distance_at(0, u);
                    else dist += vrp.distance_at(tour[j - 2], u);
                    dp[j] = std::min(dp[j], dp[i] + dist + vrp.distance_at(u, 0));
                }
            }
            CHECK(std::abs(fast - dp[n]) < 1e-8);
            // Verify explicit decoded routes sum to fast and satisfy capacity Q
            double explicit_sum = 0.0;
            int visited = 0;
            for (int r = 0; r < ws.num_routes; ++r) {
                const int s = ws.r_start[r], l = ws.r_len[r];
                CHECK(l >= 1 && ws.r_load[r] <= Q);
                int prev = 0, load_chk = 0;
                for (int p = 0; p < l; ++p) {
                    const int u = ws.route_nodes[s + p];
                    explicit_sum += vrp.distance_at(prev, u);
                    load_chk += vrp.demand(u);
                    prev = u;
                    ++visited;
                }
                explicit_sum += vrp.distance_at(prev, 0);
                CHECK(load_chk == ws.r_load[r]);
            }
            CHECK(visited == n && std::abs(explicit_sum - fast) < 1e-8);
        }
    }
    // Small exact CVRP (n = 6) vs 6! permutation enumeration + zero hot-loop allocations
    {
        std::vector<problems::CvrpCustomer> cust(6);
        for (auto& c : cust) c = {rng.unit() * 100, rng.unit() * 100, 3 + int(rng.index(5))};
        problems::Cvrp vrp(50, 50, cust, 10, true);
        std::vector<int> perm = {1, 2, 3, 4, 5, 6};
        double exact_best = INFINITY;
        do { exact_best = std::min(exact_best, vrp.evaluate({perm.data(), 6})); } while (std::next_permutation(perm.begin(), perm.end()));
        ga::Engine<problems::Cvrp> eng(vrp, 91);
        const auto a0 = ga::alloc::current();
        ga::Budget b(50000);
        eng.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(vrp.valid(eng.best()));
        CHECK(std::abs(eng.best_score() - exact_best) < 1e-8);
        // Verify CVRP distance(a, a) == 0, singleton hash non-cancellation, and population deduplication.
        auto ws_c = vrp.make_workspace();
        CHECK(vrp.distance(eng.best(), eng.best(), ws_c) == 0.0);
        CHECK(eng.stats.duplicates > 0);
        // Verify 64-bit load arithmetic (no int32 overflow on large capacity/demands).
        std::vector<problems::CvrpCustomer> big_c = {{10, 0, 1500000000}, {20, 0, 1500000000}, {-10, 0, 1500000000}};
        problems::Cvrp big_vrp(0, 0, big_c, 1800000000, true);
        auto bws = big_vrp.make_workspace();
        std::vector<int> bp = {1, 2, 3};
        double bcost = big_vrp.evaluate({bp.data(), 3}, bws);
        big_vrp.improve({bp.data(), 3}, bcost, bws, rng, b);
        big_vrp.decode_routes({bp.data(), 3}, bws);
        CHECK(bws.num_routes == 3); // No two 1.5e9 demands may ever merge under capacity 1.8e9!
        CHECK(big_vrp.hash({bp.data(), 3}, bws) != 1); // Singletons must not XOR-cancel to 1!
    }

    // 2. MAX-SAT: Partition Crossover vs 2^q exact component enumeration, tautology/empty/INT_MIN/Max-Cut, and N=12 exact
    {
        // Reject INT_MIN literal cleanly instead of signed-overflow UB.
        bool int_min_caught = false;
        try {
            problems::MaxSat bad_ms(4, {problems::WeightedClause::make_soft(1.0, {std::numeric_limits<int>::min()})});
        } catch (std::invalid_argument const&) { int_min_caught = true; }
        CHECK(int_min_caught);
        // Empty clause weight must be included in total_weight_ and unsatisfied cost.
        problems::MaxSat emp_ms(2, {problems::WeightedClause::make_soft(10.0, {}), problems::WeightedClause::make_soft(5.0, {1})});
        CHECK(emp_ms.total_weight() == 15.0);
        int b1[2] = {1, 0};
        CHECK(emp_ms.satisfied_weight({b1, 2}) == 5.0);
        CHECK(emp_ms.evaluate({b1, 2}).soft_unsat_int == 10);
        // Max-Cut exact reduction check: triangle K3 with weights 2, 4, 6 has max cut = 10 -> sat = 0.5*10 + 0.5*12 = 11 (unsat = 1).
        problems::MaxSat mc = problems::MaxSat::from_maxcut(3, {{0, 1, 2.0}, {1, 2, 4.0}, {0, 2, 6.0}});
        ga::Engine<problems::MaxSat, ga::Objective::minimize> mc_eng(mc, 11);
        ga::Budget mc_b(10000);
        mc_eng.run(mc_b);
        CHECK(mc_eng.best_score().feasible());
        CHECK(std::abs(mc.satisfied_weight(mc_eng.best()) - 11.0) < 1e-9);
        // Build 3 variable-disjoint clause clusters (vars 1..4, 5..8, 9..12) + a tautology [1, -1]
        std::vector<problems::WeightedClause> cls = {
            problems::WeightedClause::make_soft(10.0, {1, -1}), // Tautology: always adds +10.0
            problems::WeightedClause::make_soft(5.0, {1, 2}), problems::WeightedClause::make_soft(7.0, {-1, 3}),
            problems::WeightedClause::make_soft(6.0, {-2, -3, 4}), problems::WeightedClause::make_soft(4.0, {-4, 1}),
            problems::WeightedClause::make_soft(8.0, {5, -6}), problems::WeightedClause::make_soft(5.0, {6, 7}),
            problems::WeightedClause::make_soft(9.0, {-5, -7, 8}), problems::WeightedClause::make_soft(3.0, {-8, -6}),
            problems::WeightedClause::make_soft(6.0, {9, 10}), problems::WeightedClause::make_soft(7.0, {-9, 11}),
            problems::WeightedClause::make_soft(8.0, {-10, -11, 12}), problems::WeightedClause::make_soft(5.0, {-12, 9})
        };
        problems::MaxSat ms(12, cls);
        for (int trial = 0; trial < 30; ++trial) {
            std::vector<int> pa(12), pb(12), child(12);
            for (int i = 0; i < 12; ++i) { pa[i] = int(rng.next() & 1); pb[i] = int(rng.next() & 1); }
            // Ensure each cluster differs so q == 3
            pa[0] = 0; pb[0] = 1; pa[4] = 1; pb[4] = 0; pa[8] = 0; pb[8] = 1;
            ms.partition_crossover({pa.data(), 12}, {pb.data(), 12}, {child.data(), 12});
            const auto px_cost = ms.evaluate({child.data(), 12});
            // Enumerate all 2^3 = 8 combinations of the 3 blocks
            auto best_enum = problems::MaxSatCost::worst_min();
            for (int mask = 0; mask < 8; ++mask) {
                std::vector<int> cand(12);
                for (int blk = 0; blk < 3; ++blk)
                    for (int k = 0; k < 4; ++k)
                        cand[blk * 4 + k] = ((mask >> blk) & 1) ? pb[blk * 4 + k] : pa[blk * 4 + k];
                const auto cc = ms.evaluate({cand.data(), 12});
                if (cc < best_enum) best_enum = cc;
            }
            CHECK(px_cost == best_enum);
        }
        // Exhaustive 2^12 global optimum check + zero hot-loop allocations
        auto exact_ms = problems::MaxSatCost::worst_min();
        for (int mask = 0; mask < (1 << 12); ++mask) {
            int bits[12];
            for (int i = 0; i < 12; ++i) bits[i] = (mask >> i) & 1;
            const auto cc = ms.evaluate({bits, 12});
            if (cc < exact_ms) exact_ms = cc;
        }
        ga::Engine<problems::MaxSat, ga::Objective::minimize> meng(ms, 33);
        const auto a0 = ga::alloc::current();
        ga::Budget mb(40000);
        meng.run(mb);
        CHECK(ga::alloc::current() == a0);
        CHECK(meng.best_score() == exact_ms);
    }

    // 3. QAP: Verify swap_delta & Taillard O(1) incremental delta matrix on both symmetric and asymmetric matrices + exact N=7 optimum
    for (bool sym : {true, false}) {
        const int n = 7;
        std::vector<double> F(n * n, 0.0), D(n * n, 0.0);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
            if (sym) {
                if (i < j) {
                    F[i * n + j] = F[j * n + i] = std::floor(rng.unit() * 20.0);
                    D[i * n + j] = D[j * n + i] = std::floor(rng.unit() * 20.0);
                }
            } else {
                F[i * n + j] = std::floor(rng.unit() * 15.0);
                D[i * n + j] = std::floor(rng.unit() * 15.0);
            }
        }
        problems::Qap qap(n, F, D);
        CHECK(qap.is_symmetric_zero_diag() == sym);
        std::vector<int> p = {0, 1, 2, 3, 4, 5, 6};
        for (int r = 0; r < n; ++r) for (int s = r + 1; s < n; ++s) {
            const double c0 = qap.evaluate({p.data(), n});
            const double d = qap.swap_delta({p.data(), n}, r, s);
            std::swap(p[r], p[s]);
            const double c1 = qap.evaluate({p.data(), n});
            CHECK(std::abs((c0 + d) - c1) < 1e-8);
        }
        std::sort(p.begin(), p.end());
        double exact_qap = INFINITY;
        do { exact_qap = std::min(exact_qap, qap.evaluate({p.data(), n})); } while (std::next_permutation(p.begin(), p.end()));
        ga::Engine<problems::Qap> qeng(qap, 19);
        const auto a0 = ga::alloc::current();
        ga::Budget qb(60000);
        qeng.run(qb);
        CHECK(ga::alloc::current() == a0);
        CHECK(qap.valid(qeng.best()));
        CHECK(std::abs(qeng.best_score() - exact_qap) < 1e-8);
    }
    // Verify QAP exact symmetry detection on tiny asymmetric entries (no 1e-12 misclassification) & non-zero diagonal.
    {
        std::vector<double> F = {0, 5e-13, 0, 0, 0, 0, 0, 0, 0};
        std::vector<double> D = {0, 1e13, 0, 1e13, 0, 0, 0, 0, 0};
        problems::Qap scaled(3, F, D);
        CHECK(!scaled.is_symmetric_zero_diag());
        std::vector<int> p = {0, 1, 2};
        const double c0 = scaled.evaluate({p.data(), 3});
        const double d = scaled.swap_delta({p.data(), 3}, 0, 2);
        std::swap(p[0], p[2]);
        CHECK(std::abs((c0 + d) - scaled.evaluate({p.data(), 3})) < 1e-6);
    }
}

static void assignment_tests() {
    RealProblem real;
    ga::Engine<RealProblem> real_engine(real, 1);
    ga::Budget real_budget(20000);
    real_engine.run(real_budget);
    CHECK(real_engine.best_score() < 1e-10);

    problems::Assignment p(3, 3, {7, 6, 4, 3, 2, 5, 1, 8, 3});
    std::vector<int> genes = {0, 0, 1};
    CHECK(p.evaluate({genes.data(), 3}) == 15); // max(7,3)+8, not 7+3+8.
    double optimum = 0;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) for (int c = 0; c < 3; ++c) {
        genes = {a, b, c};
        optimum = std::max(optimum, p.evaluate({genes.data(), 3}));
    }
    ga::Engine<problems::Assignment, ga::Objective::maximize> e(p, 81);
    const auto a0 = ga::alloc::current();
    ga::Budget budget(20000);
    e.run(budget);
    CHECK(ga::alloc::current() == a0);
    CHECK(e.best_score() == optimum);
    CHECK(e.best_score() == p.evaluate(e.best()));
    for (std::size_t i = 0; i < e.population_size(); ++i) CHECK(e.member_score(i) == p.evaluate(e.member(i)));
    problems::Assignment negative(2, 2, {-5, -2, -3, -4});
    genes = {0, 1};
    CHECK(negative.evaluate({genes.data(), 2}) == 0);
    problems::Assignment extreme(2, 2, {std::numeric_limits<int>::lowest(), 1, 1, 3});
    genes = {0, 1};
    CHECK(extreme.evaluate({genes.data(), 2}) == 0);
}

static void pfsp_tests() {
    ga::Random rng(5001);
    for (int m : {1, 3, 7, 12}) {
        const int n = 22;
        std::vector<int> proc(std::size_t(n) * m);
        for (int& p : proc) p = int(rng.index(100));
        problems::Pfsp pfsp(n, m, proc);
        auto ws = pfsp.make_workspace();
        std::vector<int> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        rng.shuffle(perm.data(), perm.size());

        std::vector<int> seq(n + 1, 0);
        for (int L = 0; L < n; ++L) {
            const int u = perm[L];
            std::vector<int> saved(seq.begin(), seq.begin() + L);
            const int fast_best = pfsp.insert_best_position({seq.data(), std::size_t(L + 1)}, L, u, ws);

            int naive_best = std::numeric_limits<int>::max();
            int naive_pos = 0;
            for (int pos = 0; pos <= L; ++pos) {
                // Manual copy instead of vector::insert: GCC 15 emits a false-positive
                // -Warray-bounds on the inlined value-insert path under -Werror.
                std::vector<int> cand(static_cast<std::size_t>(L) + 1);
                for (int i = 0; i < pos; ++i) cand[static_cast<std::size_t>(i)] = saved[static_cast<std::size_t>(i)];
                cand[static_cast<std::size_t>(pos)] = u;
                for (int i = pos; i < L; ++i) cand[static_cast<std::size_t>(i) + 1] = saved[static_cast<std::size_t>(i)];
                const int c = pfsp.makespan(cand.data(), L + 1, ws);
                if (c < naive_best) { naive_best = c; naive_pos = pos; }
            }
            CHECK(fast_best == naive_best);
            CHECK(seq[naive_pos] == u);
            CHECK(pfsp.makespan(seq.data(), L + 1, ws) == naive_best);
        }
    }
    {
        const int n = 7, m = 5;
        std::vector<int> proc(n * m);
        for (int& p : proc) p = 5 + int(rng.index(90));
        problems::Pfsp pfsp(n, m, proc);
        std::vector<int> p = {0, 1, 2, 3, 4, 5, 6};
        double exact_cmax = INFINITY;
        do { exact_cmax = std::min(exact_cmax, pfsp.evaluate({p.data(), std::size_t(n)})); } while (std::next_permutation(p.begin(), p.end()));
        ga::Engine<const problems::Pfsp> eng(pfsp, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b(15000);
        eng.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(pfsp.valid(eng.best()));
        CHECK(std::abs(eng.best_score() - exact_cmax) < 1e-9);
    }
}

static void vrptw_tests() {
    ga::Random rng(5002);
    {
        problems::VrptwNode depot{50.0, 50.0, 0, 10.0, 260.0, 0.0};
        const int n = 18;
        std::vector<problems::VrptwNode> cust(n);
        for (int i = 0; i < n; ++i) {
            const double r = 10.0 + rng.unit() * 180.0;
            const double w = 8.0 + rng.unit() * 55.0;
            cust[i] = {rng.unit() * 100.0, rng.unit() * 100.0, 2 + int(rng.index(9)), r, r + w, 5.0 + rng.unit() * 10.0};
        }
        problems::Vrptw vrptw(depot, cust, 35, false);
        const auto dep_s = vrptw.singleton(0), dep_e = vrptw.depot_end();
        std::vector<int> all_ids(n);
        std::iota(all_ids.begin(), all_ids.end(), 1);
        for (int trial = 0; trial < 250; ++trial) {
            rng.shuffle(all_ids.data(), all_ids.size());
            const int len = 1 + int(rng.index(10));
            const auto exact = vrptw.simulate_route_exact(all_ids.data(), len);

            auto left_s = dep_s;
            for (int i = 0; i < len; ++i) left_s = vrptw.concat(left_s, vrptw.singleton(all_ids[i]));
            left_s = vrptw.concat(left_s, dep_e);

            auto right_s = dep_e;
            for (int i = len - 1; i >= 0; --i) right_s = vrptw.concat(vrptw.singleton(all_ids[i]), right_s);
            right_s = vrptw.concat(dep_s, right_s);

            CHECK(left_s.load == exact.load && right_s.load == exact.load);
            CHECK(std::abs(left_s.dist - exact.dist) < 1e-9 && std::abs(right_s.dist - exact.dist) < 1e-9);
            CHECK(std::abs(left_s.tw - exact.tw) < 1e-9 && std::abs(right_s.tw - exact.tw) < 1e-9);

            if (len >= 3) {
                const int c1 = 1 + int(rng.index(len - 2));
                const int c2 = c1 + 1 + int(rng.index(len - c1));
                auto p_seg = dep_s;
                for (int i = 0; i < c1; ++i) p_seg = vrptw.concat(p_seg, vrptw.singleton(all_ids[i]));
                auto m_seg = vrptw.singleton(all_ids[c1]);
                for (int i = c1 + 1; i < c2; ++i) m_seg = vrptw.concat(m_seg, vrptw.singleton(all_ids[i]));
                auto s_seg = dep_e;
                for (int i = len - 1; i >= c2; --i) s_seg = vrptw.concat(vrptw.singleton(all_ids[i]), s_seg);
                const auto comb = vrptw.concat(vrptw.concat(p_seg, m_seg), s_seg);
                CHECK(std::abs(comb.dist - exact.dist) < 1e-9 && std::abs(comb.tw - exact.tw) < 1e-9);
            }
        }
    }
    {
        problems::VrptwNode depot{50.0, 50.0, 0, 0.0, 400.0, 0.0};
        std::vector<problems::VrptwNode> cust = {
            {20.0, 80.0, 6, 15.0, 70.0, 10.0},
            {25.0, 82.0, 5, 45.0, 110.0, 10.0},
            {80.0, 20.0, 7, 20.0, 85.0, 10.0},
            {82.0, 24.0, 4, 60.0, 130.0, 10.0},
            {15.0, 20.0, 6, 30.0, 95.0, 10.0},
            {18.0, 25.0, 5, 75.0, 150.0, 10.0}
        };
        problems::Vrptw vrptw(depot, cust, 12, true);
        auto ws = vrptw.make_workspace();
        const int g1[6] = {1, 2, 3, 4, 5, 6};
        const int g2[6] = {5, 6, 1, 2, 3, 4};
        CHECK(vrptw.hash({g1, 6}, ws) == vrptw.hash({g2, 6}, ws));
        CHECK(vrptw.distance({g1, 6}, {g2, 6}, ws) == 0.0);

        std::vector<int> p = {1, 2, 3, 4, 5, 6};
        double exact_best = INFINITY;
        do { exact_best = std::min(exact_best, vrptw.evaluate({p.data(), 6}, ws)); } while (std::next_permutation(p.begin(), p.end()));
        ga::Engine<const problems::Vrptw> eng(vrptw, 77);
        const auto a0 = ga::alloc::current();
        ga::Budget b(30000);
        eng.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(vrptw.valid(eng.best()));
        CHECK(std::abs(eng.best_score() - exact_best) < 1e-8);
        vrptw.decode_routes(eng.best(), ws);
        for (int r = 0; r < ws.num_routes; ++r) CHECK(ws.r_seg[r].tw == 0.0 && ws.r_seg[r].load <= 12);
    }
}

static void gcp_tests() {
    ga::Random rng(5003);
    const int V = 45, K = 5;
    std::vector<std::pair<int, int>> edges;
    for (int u = 0; u < K; ++u) for (int v = u + 1; v < K; ++v) edges.emplace_back(u, v);
    for (int u = 0; u < V; ++u) {
        for (int v = u + 1; v < V; ++v) {
            if ((u % K) != (v % K) && rng.unit() < 0.45) edges.emplace_back(u, v);
        }
    }
    problems::Gcp gcp(V, K, edges);
    auto ws = gcp.make_workspace();
    std::vector<int> c1(V), c2(V);
    const int perm_c[5] = {3, 0, 4, 1, 2};
    for (int v = 0; v < V; ++v) {
        c1[v] = int(rng.index(K));
        c2[v] = perm_c[c1[v]];
    }
    // Canonical-invariant hash & same must hold even BEFORE calling canonicalize!
    CHECK(gcp.hash({c1.data(), V}, ws) == gcp.hash({c2.data(), V}, ws));
    CHECK(gcp.same({c1.data(), V}, {c2.data(), V}, ws));
    gcp.canonicalize({c1.data(), V}, ws);
    gcp.canonicalize({c2.data(), V}, ws);
    CHECK(c1 == c2);

    ga::Engine<const problems::Gcp> eng(gcp, 123);
    const auto a0 = ga::alloc::current();
    ga::Budget b(40000);
    eng.run(b);
    CHECK(ga::alloc::current() == a0);
    CHECK(gcp.valid(eng.best()));
    CHECK(eng.best_score() == 0.0);
    for (auto const& [u, v] : edges) CHECK(eng.best()[u] != eng.best()[v]);
}

static void ranking_and_sepcma_tests() {
    struct ScaledEllipsoid {
        std::size_t size() const noexcept { return 12; }
        double lower(std::size_t) const noexcept { return -5.0; }
        double upper(std::size_t) const noexcept { return 5.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            double s = 0.0;
            for (std::size_t i = 0; i < x.size; ++i) {
                const double w = std::pow(10.0, 6.0 * double(i) / double(x.size - 1));
                const double d = x[i] - 0.7;
                s += w * d * d;
            }
            return s;
        }
    } ellip;

    {
        ga::real::SepCmaEs<ScaledEllipsoid> cma0(ellip, 11);
        ga::Budget b0(0);
        cma0.run(b0);
        CHECK(cma0.evaluations == 1 && std::isfinite(cma0.best_score()));

        ga::real::SepCmaEs<ScaledEllipsoid> cma(ellip, 29);
        const auto a0 = ga::alloc::current();
        ga::Budget b(25000);
        cma.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(cma.best_score() < 1e-8);
    }

    ga::Random rng(5004);
    {
        const std::size_t F72 = 72;
        std::vector<problems::RankingQuery> q72(8);
        for (int qi = 0; qi < 8; ++qi) {
            q72[qi].num_docs = 10;
            q72[qi].relevance = {3, 2, 2, 1, 1, 0, 0, 0, 0, 0};
            q72[qi].features.resize(10 * F72);
            for (int d = 0; d < 10; ++d)
                for (std::size_t j = 0; j < F72; ++j)
                    q72[qi].features[std::size_t(d) * F72 + j] = (j < 6 ? (10 - d) * 0.3 : 0.0) + rng.unit() * 0.2;
        }
        problems::RankingCalibration p72(F72, q72, 5, -2.0, 2.0);
        using Brkga72 = ga::real::BrkgaProblem<problems::RankingCalibration, ga::Objective::maximize>;
        Brkga72 bp72(p72);
        ga::Engine<Brkga72, ga::Objective::maximize> eng72(bp72, 103);
        const auto a0 = ga::alloc::current();
        ga::Budget b72(600);
        eng72.run(b72);
        CHECK(ga::alloc::current() == a0);
        CHECK(eng72.best_score() > 0.85);
    }

    const std::size_t F = 10;
    const double true_w[10] = {4.2, 2.8, -1.4, 3.1, 0.0, -0.9, 2.2, 1.5, 0.0, 3.6};
    std::vector<problems::RankingQuery> queries(25);
    for (int qi = 0; qi < 25; ++qi) {
        const int D = 18;
        queries[qi].num_docs = D;
        queries[qi].relevance.resize(D);
        queries[qi].features.resize(std::size_t(D) * F);
        std::vector<std::pair<double, int>> latent(D);
        for (int d = 0; d < D; ++d) {
            double lat = 0.0;
            for (std::size_t j = 0; j < F; ++j) {
                const double fv = rng.unit() * 2.0;
                queries[qi].features[std::size_t(d) * F + j] = fv;
                lat += true_w[j] * fv;
            }
            latent[d] = {lat, d};
        }
        std::sort(latent.begin(), latent.end(), std::greater<std::pair<double, int>>());
        for (int r = 0; r < D; ++r) {
            queries[qi].relevance[latent[r].second] = (r == 0) ? 3 : (r < 3 ? 2 : (r < 6 ? 1 : 0));
        }
    }
    problems::RankingCalibration rank_prob(F, queries, 5, -2.0, 5.0);
    CHECK(std::abs(rank_prob.evaluate({true_w, F}) - 1.0) < 1e-9);

    {
        ga::real::LShadeConfig lcfg; lcfg.init_pop = 32;
        ga::real::LShade<problems::RankingCalibration, ga::Objective::maximize> ls(rank_prob, 101, lcfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b(3000);
        ls.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(ls.best_score() > 0.94);
    }
    {
        ga::real::SepCmaEs<problems::RankingCalibration, ga::Objective::maximize> sc(rank_prob, 102);
        const auto a0 = ga::alloc::current();
        ga::Budget b(3000);
        sc.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(sc.best_score() > 0.94);
    }
    {
        using Brkga = ga::real::BrkgaProblem<problems::RankingCalibration, ga::Objective::maximize>;
        Brkga bp(rank_prob);
        ga::Engine<Brkga, ga::Objective::maximize> eng(bp, 103);
        const auto a0 = ga::alloc::current();
        ga::Budget b(3000);
        eng.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(eng.best_score() > 0.92);
    }
}

static void moqd_tests() {
    struct RastriginQD {
        using Gene = double;
        std::size_t size() const noexcept { return 6; }
        std::size_t descriptor_dim() const noexcept { return 2; }
        void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const {
            for (std::size_t i = 0; i < x.size; ++i) x[i] = -5.12 + rng.unit() * 10.24;
        }
        double evaluate(ga::View<const double> x, ga::View<double> desc) const noexcept {
            desc[0] = (x[0] + 5.12) / 10.24;
            desc[1] = (x[1] + 5.12) / 10.24;
            double s = 10.0 * double(x.size);
            for (std::size_t i = 0; i < x.size; ++i)
                s += x[i] * x[i] - 10.0 * std::cos(6.283185307179586 * x[i]);
            return s;
        }
        void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                       ga::Random& rng, ga::Budget&) const {
            ga::real::sbx_crossover(a, b, out, -5.12, 5.12, 12.0, rng);
        }
        void mutate(ga::View<double> x, ga::Random& rng) const {
            ga::real::polynomial_mutation(x, -5.12, 5.12, 0.30, 15.0, rng);
        }
    } qd_prob;

    ga::MapElites<RastriginQD, ga::Objective::minimize> me(qd_prob, 707, 10, 64);
    const auto a0 = ga::alloc::current();
    ga::Budget qd_b(12000);
    me.run(qd_b);
    CHECK(ga::alloc::current() == a0);
    CHECK(me.capacity() == 100 && me.coverage() >= 0.85);
    CHECK(me.best_score() < 8.0 && me.qd_score(200.0) > 0.0);

    struct Zdt1 {
        using Gene = double;
        std::size_t size() const noexcept { return 12; }
        std::size_t num_objectives() const noexcept { return 2; }
        void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const {
            for (std::size_t i = 0; i < x.size; ++i) x[i] = rng.unit();
        }
        void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
            const double f1 = x[0];
            double sum = 0.0;
            for (std::size_t i = 1; i < x.size; ++i) sum += x[i];
            const double g = 1.0 + 9.0 * sum / double(x.size - 1);
            f[0] = f1;
            f[1] = g * (1.0 - std::sqrt(std::max(0.0, f1 / g)));
        }
        void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                       ga::Random& rng, ga::Budget&) const {
            ga::real::sbx_crossover(a, b, out, 0.0, 1.0, 15.0, rng);
        }
        void mutate(ga::View<double> x, ga::Random& rng) const {
            ga::real::polynomial_mutation(x, 0.0, 1.0, 1.0 / 12.0, 20.0, rng);
        }
    } zdt1;

    ga::MoeadConfig mcfg;
    mcfg.subproblems = 40;
    mcfg.neighborhood = 8;
    ga::MoeaD<Zdt1> moead(zdt1, 808, mcfg);
    const auto a1 = ga::alloc::current();
    ga::Budget mo_b(16000);
    moead.run(mo_b);
    CHECK(ga::alloc::current() == a1);
    double front_err = 0.0, min_f1 = 1.0, max_f1 = 0.0;
    for (std::size_t i = 0; i < moead.population_size(); ++i) {
        const auto f = moead.member_objectives(i);
        min_f1 = std::min(min_f1, f[0]);
        max_f1 = std::max(max_f1, f[0]);
        front_err += std::abs(f[1] - (1.0 - std::sqrt(std::max(0.0, f[0]))));
    }
    front_err /= double(moead.population_size());
    CHECK(front_err < 0.02 && min_f1 < 0.08 && max_f1 > 0.90);
}

static void sparse_tsp_tests() {
    ga::Random rng(5005);
    const int n = 2100;
    std::vector<problems::Point> pts(n);
    for (int i = 0; i < n; ++i) {
        if (i < 1400) {
            const double cx = (i % 7) * 300.0, cy = ((i / 7) % 5) * 300.0;
            pts[i] = {cx + rng.normal() * 25.0, cy + rng.normal() * 25.0};
        } else if (i < 2095) {
            pts[i] = {rng.unit() * 2000.0, rng.unit() * 1500.0};
        } else {
            pts[i] = pts[i - 10];
        }
    }

    for (bool integer_d : {false, true}) {
        problems::TspConfig cfg;
        cfg.neighbours = 16;
        problems::Tsp tsp(pts, integer_d, cfg);
        CHECK(tsp.is_sparse());
        const int k = tsp.num_neighbours();
        std::vector<int> cand(n);
        for (int idx = 0; idx < 40; ++idx) {
            const int u = (idx < 35) ? (idx * 59) % n : (2095 + (idx - 35));
            std::iota(cand.begin(), cand.end(), 0);
            std::partial_sort(cand.begin(), cand.begin() + k + 1, cand.end(), [&](int a, int b) {
                if (a == u || b == u) return a == u && b != u;
                const double da = tsp.distance_at(u, a), db = tsp.distance_at(u, b);
                return da == db ? a < b : da < db;
            });
            for (int q = 0; q < k; ++q) {
                CHECK(tsp.neighbour_city(u, q) == cand[q + 1]);
                CHECK(std::abs(tsp.neighbour_dist(u, q) - tsp.distance_at(u, cand[q + 1])) < 1e-12);
            }
        }
    }

    problems::Tsp tsp(pts, true);
    ga::Config gcfg; gcfg.population = 10; gcfg.crowding = true; gcfg.diversity = false;
    ga::Engine<const problems::Tsp> eng(tsp, 99, gcfg);
    const auto a0 = ga::alloc::current();
    ga::Budget b(250000);
    eng.run(b);
    CHECK(ga::alloc::current() == a0);
    CHECK(tsp.valid(eng.best()));
    CHECK(std::abs(eng.best_score() - tsp.evaluate(eng.best())) < 1e-8);
}

static void surrogate_tests() {
    for (int i = 1; i < 1000; ++i) {
        const double p = double(i) / 1000.0;
        const double z = ga::surrogate::detail::norm_inv_cdf(p);
        CHECK(std::abs(ga::surrogate::detail::norm_cdf(z) - p) < 1e-8);
    }

    struct Box4D {
        std::size_t size() const noexcept { return 4; }
        double lower(std::size_t) const noexcept { return -2.0; }
        double upper(std::size_t) const noexcept { return 2.0; }
    } box4;

    {
        ga::surrogate::SurrogateConfig scfg;
        scfg.max_archive = 16;
        scfg.transform = ga::surrogate::TargetTransform::rank_normal;
        ga::surrogate::RankGpModel gp1(4, scfg), gp2(4, scfg);
        gp1.reset(box4); gp2.reset(box4);

        ga::Random rng(6001);
        const auto a0 = ga::alloc::current();
        for (int i = 0; i < 28; ++i) {
            double x[4]; double raw_y = 1.0;
            for (int d = 0; d < 4; ++d) { x[d] = -2.0 + rng.unit() * 4.0; raw_y += (d + 1) * x[d] * x[d]; }
            const double mono_y = std::exp(0.25 * raw_y) + 500.0 * raw_y * raw_y * raw_y;
            gp1.add_sample({x, 4}, raw_y);
            gp2.add_sample({x, 4}, mono_y);
        }
        CHECK(gp1.fit() && gp2.fit());
        CHECK(gp1.size() == 16 && gp2.size() == 16);

        for (int q = 0; q < 40; ++q) {
            double xq[4];
            for (int d = 0; d < 4; ++d) xq[d] = -2.0 + rng.unit() * 4.0;
            double m1 = 0.0, s1 = 0.0, m2 = 0.0, s2 = 0.0;
            gp1.predict({xq, 4}, m1, s1);
            gp2.predict({xq, 4}, m2, s2);
            CHECK(std::isfinite(m1) && std::isfinite(s1) && s1 >= 0.0 && s1 <= 1.0 + 1e-12);
            CHECK(std::abs(m1 - m2) < 1e-12 && std::abs(s1 - s2) < 1e-12);
            CHECK(std::abs(gp1.expected_improvement({xq, 4}) - gp2.expected_improvement({xq, 4})) < 1e-12);
            CHECK(std::abs(gp1.lcb({xq, 4}) - gp2.lcb({xq, 4})) < 1e-12);
        }
        CHECK(ga::alloc::current() == a0);
    }

    {
        ga::surrogate::SurrogateConfig scfg;
        scfg.max_archive = 24;
        scfg.transform = ga::surrogate::TargetTransform::standardized;
        scfg.nugget = 1e-8;
        scfg.ard_lengthscales = false;
        ga::surrogate::RankGpModel gp(4, scfg);
        gp.reset(box4);
        double obs_x[4] = {0.2, -0.3, 0.4, -0.1};
        gp.add_sample({obs_x, 4}, 1.25);
        ga::Random rng(6002);
        for (int i = 0; i < 12; ++i) {
            double x[4] = {-1.5 + rng.unit(), -1.5 + rng.unit(), -1.5 + rng.unit(), -1.5 + rng.unit()};
            gp.add_sample({x, 4}, 5.0 + double(i));
        }
        CHECK(gp.fit());
        double mu_obs = 0.0, sd_obs = 1.0, mu_far = 0.0, sd_far = 1.0;
        gp.predict({obs_x, 4}, mu_obs, sd_obs);
        const double far_x[4] = {1.95, 1.95, 1.95, 1.95};
        gp.predict({far_x, 4}, mu_far, sd_far);
        CHECK(sd_obs < 0.01 && sd_far > 0.35 && mu_obs < mu_far);
    }

    struct Hartmann6 {
        std::size_t size() const noexcept { return 6; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
            static constexpr double A[4][6] = {
                {10.0, 3.0, 17.0, 3.5, 1.7, 8.0},
                {0.05, 10.0, 17.0, 0.1, 8.0, 14.0},
                {3.0, 3.5, 1.7, 10.0, 17.0, 8.0},
                {17.0, 8.0, 0.05, 10.0, 0.1, 14.0}
            };
            static constexpr double P[4][6] = {
                {0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886},
                {0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991},
                {0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650},
                {0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381}
            };
            double outer = 0.0;
            for (int i = 0; i < 4; ++i) {
                double inner = 0.0;
                for (int j = 0; j < 6; ++j) { const double d = x[j] - P[i][j]; inner -= A[i][j] * d * d; }
                outer -= alpha[i] * std::exp(inner);
            }
            return outer;
        }
    } h6;

    {
        ga::surrogate::BayesOpt<Hartmann6> bo0(h6, 7);
        ga::Budget b0(0); bo0.run(b0);
        CHECK(bo0.evaluations == 1 && std::isfinite(bo0.best_score()));

        ga::surrogate::BayesOpt<Hartmann6> bo1(h6, 42), bo2(h6, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b1(140), b2(140);
        bo1.run(b1); bo2.run(b2);
        CHECK(ga::alloc::current() == a0);
        CHECK(bo1.evaluations == 140 && bo1.best_score() == bo2.best_score() && bo1.surrogate_queries == bo2.surrogate_queries);
        CHECK(bo1.best_score() < -3.20);
    }
    {
        ga::surrogate::SurrogateLShade<Hartmann6> sl0(h6, 7);
        ga::Budget b0(0); sl0.run(b0);
        CHECK(sl0.evaluations == 1 && std::isfinite(sl0.best_score()));

        ga::surrogate::SurrogateLShade<Hartmann6> sl(h6, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b(150); sl.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(sl.evaluations == 150 && sl.surrogate_queries > 200 && sl.best_score() < -3.05);
    }
    {
        ga::surrogate::SurrogateSepCmaEs<Hartmann6> sc0(h6, 7);
        ga::Budget b0(0); sc0.run(b0);
        CHECK(sc0.evaluations == 1 && std::isfinite(sc0.best_score()));

        ga::surrogate::SurrogateSepCmaEs<Hartmann6> sc(h6, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b(140); sc.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(sc.evaluations == 140 && sc.surrogate_queries > 200 && sc.best_score() < -3.20);
    }
}

static void v7_tests() {
    // 1. Constrained optimization on CEC G08 (tiny ~0.86% feasible island, known opt ~ -0.095825)
    struct CecG08Prob {
        std::size_t size() const noexcept { return 2; }
        std::size_t num_constraints() const noexcept { return 2; }
        double lower(std::size_t) const noexcept { return 0.001; }
        double upper(std::size_t) const noexcept { return 10.0; }
        double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
            static constexpr double two_pi = 6.2831853071795864769;
            g[0] = x[0] * x[0] - x[1] + 1.0;
            g[1] = 1.0 - x[0] + (x[1] - 4.0) * (x[1] - 4.0);
            const double s0 = std::sin(two_pi * x[0]);
            return -(s0 * s0 * s0 * std::sin(two_pi * x[1])) / (x[0] * x[0] * x[0] * (x[0] + x[1]));
        }
    } g08;

    {
        ga::constrained::ConstrainedBayesOpt<CecG08Prob> cbo0(g08, 7);
        ga::Budget b0(0); cbo0.run(b0);
        CHECK(cbo0.evaluations == 1 && cbo0.has_best() && std::isfinite(cbo0.best_score()));

        ga::constrained::ConstrainedBayesOpt<CecG08Prob> cbo1(g08, 42), cbo2(g08, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b1(120), b2(120);
        cbo1.run(b1); cbo2.run(b2);
        CHECK(ga::alloc::current() == a0);
        CHECK(cbo1.evaluations == 120 && cbo1.has_feasible() && cbo1.best_violation() == 0.0);
        CHECK(cbo1.best_score() == cbo2.best_score() && cbo1.surrogate_queries == cbo2.surrogate_queries);
        CHECK(cbo1.best_score() < -0.01);
    }
    // Constrained engineering benchmark (Tension/Compression Spring, 3D/4c, opt ~ 0.012665)
    struct SpringProb {
        std::size_t size() const noexcept { return 3; }
        std::size_t num_constraints() const noexcept { return 4; }
        double lower(std::size_t i) const noexcept { static constexpr double l[3] = {0.05, 0.25, 2.0}; return l[i]; }
        double upper(std::size_t i) const noexcept { static constexpr double u[3] = {2.0, 1.3, 15.0}; return u[i]; }
        double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
            const double d = x[0], D = x[1], N = x[2];
            const double d2 = d * d, d3 = d2 * d, d4 = d2 * d2, D2 = D * D, D3 = D2 * D;
            g[0] = 1.0 - (D3 * N) / (71785.0 * d4);
            g[1] = (D <= d + 1e-9) ? (1e6 + (d - D))
                                   : ((4.0 * D2 - d * D) / (12566.0 * (D * d3 - d4)) + 1.0 / (5108.0 * d2) - 1.0);
            g[2] = 1.0 - (140.45 * d) / (D2 * N);
            g[3] = (d + D) / 1.5 - 1.0;
            return (N + 2.0) * D * d2;
        }
    } sp;
    {
        ga::constrained::ConstrainedBayesOpt<SpringProb> cbos(sp, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b(120); cbos.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(cbos.evaluations == 120 && cbos.has_feasible() && cbos.best_violation() == 0.0 && cbos.best_score() < 0.016);
    }
    {
        ga::constrained::ConstrainedLShadeConfig cfg;
        cfg.base.init_pop = 20;
        ga::constrained::ConstrainedLShade<CecG08Prob> cls(g08, 42, cfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b(400); cls.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(cls.evaluations == 400 && cls.has_feasible() && cls.best_violation() == 0.0);
        CHECK(cls.best_score() < -0.090);
    }

    // 2. Parallel BatchBayesOpt: zero hot-loop allocs in run(), bit-exact parity with run_parallel(4), Hartmann6 convergence
    struct Hartmann6Const {
        std::size_t size() const noexcept { return 6; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
            static constexpr double A[4][6] = {
                {10.0, 3.0, 17.0, 3.5, 1.7, 8.0},
                {0.05, 10.0, 17.0, 0.1, 8.0, 14.0},
                {3.0, 3.5, 1.7, 10.0, 17.0, 8.0},
                {17.0, 8.0, 0.05, 10.0, 0.1, 14.0}
            };
            static constexpr double P[4][6] = {
                {0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886},
                {0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991},
                {0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650},
                {0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381}
            };
            double outer = 0.0;
            for (int i = 0; i < 4; ++i) {
                double inner = 0.0;
                for (int j = 0; j < 6; ++j) { const double d = x[j] - P[i][j]; inner -= A[i][j] * d * d; }
                outer -= alpha[i] * std::exp(inner);
            }
            return outer;
        }
    } h6;
    {
        ga::surrogate::BatchBayesOptConfig bcfg;
        bcfg.batch_size = 4;
        ga::surrogate::BatchBayesOpt<const Hartmann6Const> b_seq(h6, 42, bcfg), b_par(h6, 42, bcfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b1(120), b2(120);
        b_seq.run(b1);
        CHECK(ga::alloc::current() == a0);
        CHECK(!b_seq.has_active_pool() && b_seq.pool_spawns == 0);
        b_par.run_parallel(b2, 4);
        CHECK(b_par.has_active_pool() && b_par.pool_spawns == 1 && b_par.pool_reuses == 0);
        CHECK(b_seq.evaluations == 120 && b_par.evaluations == 120);
        CHECK(b_seq.best_score() == b_par.best_score() && b_seq.surrogate_queries == b_par.surrogate_queries);
        for (std::size_t d = 0; d < 6; ++d) CHECK(b_seq.best()[d] == b_par.best()[d]);
        CHECK(b_seq.best_score() < -3.10);
        // V8.0b: persistent pool reuse across sliced run_parallel() calls => zero thread spawns & zero heap allocations
        const auto a_par = ga::alloc::current();
        for (int s = 0; s < 5; ++s) {
            ga::Budget bs(4);
            b_par.run_parallel(bs, 4);
        }
        CHECK(ga::alloc::current() == a_par);
        CHECK(b_par.pool_spawns == 1 && b_par.pool_reuses == 5 && b_par.evaluations == 140);
        b_par.shutdown_pool();
        CHECK(!b_par.has_active_pool() && b_par.pool_worker_count() == 0);

        // V8.0b: Async token Ask/Tell with posterior_schur busy-point hallucination (zero allocs + convergence)
        ga::surrogate::BatchBayesOptConfig acfg;
        acfg.batch_size = 4;
        acfg.max_in_flight = 4;
        acfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
        ga::surrogate::BatchBayesOpt<const Hartmann6Const> b_async(h6, 42, acfg);
        std::vector<double> ax(4 * 6, 0.0);
        std::vector<ga::surrogate::ProposalToken> toks(4);
        std::vector<double> x1(6, 0.0);
        const auto a_async = ga::alloc::current();
        const std::size_t g0 = b_async.ask_async_batch({ax.data(), ax.size()}, {toks.data(), toks.size()}, 4);
        CHECK(g0 == 4 && b_async.async_in_flight() == 4);
        std::size_t done = 0;
        while (done < 120) {
            // Complete out-of-order: reverse index pattern
            const std::size_t pick = (done * 3 + 1) % 4;
            if (!toks[pick].valid()) {
                for (std::size_t j = 0; j < 4; ++j) {
                    if (toks[j].valid()) {
                        auto coords = b_async.active_token_coords(toks[j]);
                        b_async.tell(toks[j], h6.evaluate(coords));
                        toks[j] = {};
                        ++done;
                        break;
                    }
                }
            } else {
                auto coords = b_async.active_token_coords(toks[pick]);
                CHECK(coords.size == 6);
                b_async.tell(toks[pick], h6.evaluate(coords));
                toks[pick] = {};
                ++done;
                if (done + b_async.async_in_flight() < 120) {
                    toks[pick] = b_async.ask_async({x1.data(), 6});
                    CHECK(toks[pick].valid());
                }
            }
        }
        CHECK(ga::alloc::current() == a_async);
        CHECK(b_async.async_in_flight() == 0 && b_async.evaluations == 120 && b_async.async_completions == 120);
        CHECK(b_async.async_busy_conditionings > 50 && b_async.busy_schur_updates_completed > 50);
        CHECK(b_async.best_score() < -3.05);
    }

    // 3. SurrogateMoeaD (SA-MOEA/D) on ZDT1 10D at 150 real evaluations
    struct Zdt1Box10 {
        std::size_t size() const noexcept { return 10; }
        std::size_t num_objectives() const noexcept { return 2; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
            double s = 0.0;
            for (std::size_t i = 1; i < x.size; ++i) s += x[i];
            const double g = 1.0 + 9.0 * s / double(x.size - 1);
            f[0] = x[0];
            f[1] = g * (1.0 - std::sqrt(std::max(0.0, x[0] / g)));
        }
    } z1;
    {
        ga::surrogate::SurrogateMoeaD<Zdt1Box10> sm0(z1, 7);
        ga::Budget b0(0); sm0.run(b0);
        CHECK(sm0.evaluations == 1 && sm0.population_size() == 1);

        ga::surrogate::SurrogateMoeaD<Zdt1Box10> sm1(z1, 42), sm2(z1, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget b1(150), b2(150);
        sm1.run(b1); sm2.run(b2);
        CHECK(ga::alloc::current() == a0);
        CHECK(sm1.evaluations == 150 && sm1.surrogate_queries > 500);
        CHECK(sm1.ideal()[0] == sm2.ideal()[0] && sm1.ideal()[1] == sm2.ideal()[1]);
        const auto pf = sm1.pareto_indices();
        CHECK(pf.size() >= 5);
        CHECK(sm1.ideal()[0] < 0.10 && sm1.ideal()[1] < 1.15);
        // Verify SA-MOEA/D strictly outperforms unassisted random LHS in 2D hypervolume at 150 evals
        auto hv2d = [](std::vector<std::pair<double, double>> pts) {
            std::vector<std::pair<double, double>> f;
            for (auto const& pt : pts) if (pt.first < 1.1 && pt.second < 6.0) f.push_back(pt);
            std::sort(f.begin(), f.end());
            double hv = 0.0, cur_y = 6.0;
            for (auto const& pt : f) {
                if (pt.second < cur_y) { hv += (1.1 - pt.first) * (cur_y - pt.second); cur_y = pt.second; }
            }
            return hv;
        };
        std::vector<std::pair<double, double>> pf_pts;
        for (std::size_t idx : pf) pf_pts.push_back({sm1.objectives(idx)[0], sm1.objectives(idx)[1]});
        CHECK(hv2d(pf_pts) > 5.0);
    }
}


void v8_2_maxsat_tests() {
    // 1. sat_xor O(1) critical-literal flip oracle on wide clauses (both exact_int and float)
    ga::Random rng(202601);
    for (int mode = 0; mode < 2; ++mode) {
        const int n = 24;
        std::vector<problems::WeightedClause> cls;
        for (int c = 0; c < 48; ++c) {
            const int len = 3 + int(rng.index(7)); // wide 3..9-literal clauses stress sat_xor transitions
            std::vector<int> lits;
            for (int k = 0; k < len; ++k) {
                const int v = 1 + int(rng.index(n));
                lits.push_back((rng.next() & 1) ? v : -v);
            }
            if (c < 10) cls.push_back(problems::WeightedClause::make_hard(std::move(lits)));
            else if (mode == 0) cls.push_back(problems::WeightedClause::make_soft_int(1 + int(rng.index(100)), std::move(lits)));
            else cls.push_back(problems::WeightedClause::make_soft(0.25 + 3.5 * rng.unit(), std::move(lits)));
        }
        const problems::MaxSat ms(n, cls);
        auto ws = ms.make_workspace();
        auto fresh = ms.make_workspace();
        std::vector<int> x(n);
        for (int i = 0; i < n; ++i) x[i] = int(rng.next() & 1);
        const auto a0 = ga::alloc::current();
        CHECK(ms.init_local_state({x.data(), std::size_t(n)}, ws));
        for (int step = 0; step < 200; ++step) {
            const int v = int(rng.index(n));
            ms.apply_flip({x.data(), std::size_t(n)}, v, ws);
            const auto exact = ms.evaluate({x.data(), std::size_t(n)});
            CHECK(ws.cur_cost.hard_unsat == exact.hard_unsat);
            if (mode == 0) CHECK(ws.cur_cost.soft_unsat_int == exact.soft_unsat_int);
            else CHECK(std::abs(ws.cur_cost.soft_unsat - exact.soft_unsat) <= 1e-11 * std::max(1.0, exact.soft_unsat));
            // Incremental sat_count / sat_xor / flip gains must match a from-scratch local state (the O(1)
            // sat_xor critical-literal recovery is what feeds these gains).
            CHECK(ms.init_local_state({x.data(), std::size_t(n)}, fresh));
            CHECK(ws.sat_count == fresh.sat_count && ws.sat_xor == fresh.sat_xor);
            CHECK(ws.hard_gain == fresh.hard_gain);
            if (mode == 0) CHECK(ws.soft_gain_int == fresh.soft_gain_int);
            else for (int i = 0; i < n; ++i)
                CHECK(std::abs(ws.soft_gain[std::size_t(i)] - fresh.soft_gain[std::size_t(i)]) <= 1e-10 * (1.0 + std::abs(fresh.soft_gain[std::size_t(i)])));
        }
        CHECK(ga::alloc::current() == a0);
    }

    // 1b. V8.1 positional aggregate initialization of MaxSatConfig stays source-compatible (new fields appended last).
    {
        const problems::MaxSatConfig legacy{false, 0.25, 7, 128, 0.05};
        CHECK(!legacy.partition_crossover && legacy.walk_noise == 0.25 && legacy.tabu_tenure == 7 &&
              legacy.max_flips == 128 && legacy.mutation == 0.05 && legacy.px_exact_block_limit == 0);
    }

    // 2. Opt-in px_exact_block_limit finds strictly better non-parent sub-block truth assignment with zero allocations
    {
        // Single coupled 3-var block where A = (0,0,0) has cost 10, B = (1,1,1) has cost 10,
        // while exact optimum (1,0,1) satisfies all clauses (cost 0)!
        std::vector<problems::WeightedClause> cls = {
            problems::WeightedClause::make_soft_int(5, {1, 2}),      // unsat by A=(0,0,0)
            problems::WeightedClause::make_soft_int(5, {2, 3}),      // unsat by A=(0,0,0)
            problems::WeightedClause::make_soft_int(5, {-1, -2}),    // unsat by B=(1,1,1)
            problems::WeightedClause::make_soft_int(5, {-2, -3}),    // unsat by B=(1,1,1)
            problems::WeightedClause::make_soft_int(4, {1}),         // rewards x0=1
            problems::WeightedClause::make_soft_int(4, {3}),         // rewards x2=1
        };
        problems::MaxSatConfig cfg_dp;
        cfg_dp.px_exact_block_limit = 6;
        const problems::MaxSat ms_dp(3, cls, cfg_dp);
        auto ws = ms_dp.make_workspace();
        const int a[3] = {0, 0, 0}, b[3] = {1, 1, 1};
        int out[3] = {0, 0, 0};
        const auto a0 = ga::alloc::current();
        const auto r = ms_dp.partition_crossover_exact({a, 3}, {b, 3}, {out, 3}, ws);
        CHECK(ga::alloc::current() == a0);
        CHECK(r.completed && r.distinct_from_parents && r.components == 1 && ws.px_block_solves == 1);
        CHECK(out[0] == 1 && out[1] == 0 && out[2] == 1);
        CHECK(ms_dp.evaluate({out, 3}).soft_unsat_int == 0);

        auto plain = problems::MaxSat(3, cls).make_workspace();
        CHECK(plain.px_lidx.empty() && plain.px_packed.empty());
        bool rejected = false;
        try {
            ms_dp.partition_crossover_exact({a, 3}, {b, 3}, {out, 3}, plain);
        } catch (std::invalid_argument const&) {
            rejected = true;
        }
        CHECK(rejected);
    }

    // 3. Bit-parallel SoA evaluate_batch64 & AVX2 evaluate_batch256 exact parity (hard + soft int + float + empty clauses, 0 allocs)
    for (int mode = 0; mode < 2; ++mode) {
        const int n = 37;
        std::vector<problems::WeightedClause> cls;
        cls.push_back(problems::WeightedClause::make_hard({})); // empty hard clause
        if (mode == 0) cls.push_back(problems::WeightedClause::make_soft_int(7, {}));
        else cls.push_back(problems::WeightedClause::make_soft(1.75, {}));
        for (int c = 0; c < 65; ++c) {
            const int len = 1 + int(rng.index(5));
            std::vector<int> lits;
            for (int k = 0; k < len; ++k) {
                const int v = 1 + int(rng.index(n));
                lits.push_back((rng.next() & 1) ? v : -v);
            }
            if (c % 5 == 0) cls.push_back(problems::WeightedClause::make_hard(std::move(lits)));
            else if (mode == 0) cls.push_back(problems::WeightedClause::make_soft_int(1 + int(rng.index(500)), std::move(lits)));
            else cls.push_back(problems::WeightedClause::make_soft(0.1 + 10.0 * rng.unit(), std::move(lits)));
        }
        const problems::MaxSat ms(n, cls);
        std::vector<int> pop(256 * n);
        for (int& g : pop) g = int(rng.next() & 1);
        std::vector<ga::View<const int>> views64(64);
        for (int i = 0; i < 64; ++i) views64[i] = {pop.data() + i * n, std::size_t(n)};

        std::vector<std::uint64_t> soa64(n), soa256(std::size_t(n) * 4, 0);
        std::vector<problems::MaxSatCost> out64(64), out256(256);
        for (int w = 0; w < 4; ++w) {
            std::vector<ga::View<const int>> vw(64);
            for (int i = 0; i < 64; ++i) vw[i] = {pop.data() + (w * 64 + i) * n, std::size_t(n)};
            ms.pack_soa64(vw.data(), 64, {soa64.data(), std::size_t(n)});
            for (int v = 0; v < n; ++v) soa256[std::size_t(v) * 4 + w] = soa64[v];
        }
        ms.pack_soa64(views64.data(), 64, {soa64.data(), std::size_t(n)});

        const auto a0 = ga::alloc::current();
        ms.evaluate_batch64({soa64.data(), std::size_t(n)}, {out64.data(), 64});
        ms.evaluate_batch256({soa256.data(), std::size_t(n) * 4}, {out256.data(), 256});
        CHECK(ga::alloc::current() == a0);

        for (int i = 0; i < 256; ++i) {
            const auto ref = ms.evaluate({pop.data() + i * n, std::size_t(n)});
            CHECK(out256[i] == ref);
            if (i < 64) CHECK(out64[i] == ref);
        }
    }
}


void v8_2_qap_tests() {
    ga::Random rng(202602);
    // 1. Branchless AVX2 update_delta_after_swap exact parity on n=37 (non-multiple of 4): symmetric integer,
    //    asymmetric quarter-integer, and asymmetric real-valued matrices with non-zero diagonals (sym == 2).
    for (int sym = 0; sym < 3; ++sym) {
        const int n = 37;
        std::vector<double> F(std::size_t(n) * n, 0.0), D(std::size_t(n) * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (sym == 2) {
                    F[i * n + j] = 40.0 * rng.unit() - 10.0;
                    D[i * n + j] = 25.0 * rng.unit() + (i == j ? 3.0 : 0.0);
                } else if (sym) {
                    if (i < j) {
                        F[i * n + j] = F[j * n + i] = double(rng.index(40));
                        D[i * n + j] = D[j * n + i] = double(1 + rng.index(50));
                    }
                } else {
                    F[i * n + j] = double(int(rng.index(41)) - 15) * 0.5;
                    D[i * n + j] = double(int(rng.index(41)) - 10) * 0.25;
                }
            }
        }
        const problems::Qap qap(n, F, D);
        CHECK(qap.is_symmetric_zero_diag() == (sym == 1));
        auto ws = qap.make_workspace();
        std::vector<int> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        rng.shuffle(perm.data(), std::size_t(n));

        ga::Budget bg(5000000);
        const auto a0 = ga::alloc::current();
        CHECK(qap.init_delta_matrix({perm.data(), std::size_t(n)}, ws, bg));
        for (int step = 0; step < 30; ++step) {
            const int u = int(rng.index(n));
            const int v = (u + 1 + int(rng.index(n - 1))) % n;
            const int a = std::min(u, v), b = std::max(u, v);
            std::swap(perm[a], perm[b]);
            CHECK(qap.update_delta_after_swap({perm.data(), std::size_t(n)}, a, b, ws, bg));
            for (int i = 0; i < n; ++i) {
                for (int j = i + 1; j < n; ++j) {
                    const double exact = qap.swap_delta({perm.data(), std::size_t(n)}, i, j);
                    CHECK(std::abs(ws.delta[std::size_t(i) * n + j] - exact) < 1e-8 * (1.0 + std::abs(exact)));
                }
            }
        }
        CHECK(ga::alloc::current() == a0);
    }

    // 2. Zero-allocation Breakout Local Search (BLS) improves strictly beyond first 2-opt local minimum & Engine integration
    {
        const int n = 36;
        std::vector<double> F(std::size_t(n) * n, 0.0), D(std::size_t(n) * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                const int gx_i = i % 6, gy_i = i / 6, gx_j = j % 6, gy_j = j / 6;
                D[i * n + j] = D[j * n + i] = double(std::abs(gx_i - gx_j) + std::abs(gy_i - gy_j));
                F[i * n + j] = F[j * n + i] = ((i + j) % 3 == 0) ? double(5 + ((i * 7 + j * 13) % 29)) : 0.0;
            }
        }
        problems::QapConfig cfg_bls;
        cfg_bls.bls_escapes = 20;
        const problems::Qap qap_bls(n, F, D, cfg_bls);
        auto ws = qap_bls.make_workspace();
        std::vector<int> x0(n), x1(n);
        std::iota(x0.begin(), x0.end(), 0);
        rng.shuffle(x0.data(), std::size_t(n));
        x1 = x0;

        double c0 = qap_bls.evaluate({x0.data(), std::size_t(n)});
        double c1 = c0;
        const auto a0 = ga::alloc::current();
        ga::Budget b0(2000000), b1(2000000);
        qap_bls.breakout_local_search({x0.data(), std::size_t(n)}, c0, ws, rng, b0, 0);  // pure 1st descent
        qap_bls.breakout_local_search({x1.data(), std::size_t(n)}, c1, ws, rng, b1, 25); // 25 BLS escapes
        CHECK(ga::alloc::current() == a0);
        CHECK(qap_bls.valid({x1.data(), std::size_t(n)}, ws));
        CHECK(std::abs(c1 - qap_bls.evaluate({x1.data(), std::size_t(n)})) < 1e-8);
        CHECK(c1 <= c0 && ws.bls_escapes > 0);

        ga::Config ec; ec.population = 6;
        ga::Engine<problems::Qap> eng(const_cast<problems::Qap&>(qap_bls), 77, ec);
        const auto a1 = ga::alloc::current();
        ga::Budget be(400000);
        eng.run(be);
        CHECK(ga::alloc::current() == a1);
        CHECK(qap_bls.valid(eng.best(), ws));
    }
}


void v8_2_continuous_tests() {
    // 1. CovCmaEs crushes SepCmaEs on rotated ill-conditioned Cigar (condition 10^6) with 0 heap allocations in run()
    struct RotatedCigar12 {
        std::size_t size() const noexcept { return 12; }
        double lower(std::size_t) const noexcept { return -5.0; }
        double upper(std::size_t) const noexcept { return 5.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            // Non-separable 45-degree pairwise rotation + 10^6 conditioning around shifted optimum 0.5
            double f = 0.0;
            constexpr double inv_sqrt2 = 0.7071067811865475244;
            for (std::size_t i = 0; i < x.size; i += 2) {
                const double a = x[i] - 0.5, b = x[i + 1] - 0.5;
                const double u = inv_sqrt2 * (a + b);
                const double v = inv_sqrt2 * (a - b);
                f += (i == 0 ? u * u : 1e6 * u * u) + 1e6 * v * v;
            }
            return f;
        }
    } rcig;
    {
        ga::real::CovCmaEs<RotatedCigar12> c0(rcig, 7);
        ga::Budget b0(0);
        c0.run(b0);
        CHECK(c0.evaluations == 1 && c0.has_best());

        ga::real::CovCmaEs<RotatedCigar12> cov1(rcig, 42), cov2(rcig, 42);
        ga::real::SepCmaEs<RotatedCigar12> sep(rcig, 42);
        const auto a0 = ga::alloc::current();
        ga::Budget bc(4800), bs(4800);
        cov1.run(bc);
        sep.run(bs);
        for (int chunk = 0; chunk < 6; ++chunk) {
            ga::Budget sub(800);
            cov2.run(sub);
        }
        CHECK(ga::alloc::current() == a0);
        CHECK(cov1.evaluations == 4800 && cov1.eigen_updates() > 0);
        CHECK(cov1.best_score() == cov2.best_score()); // exact chunk-resume determinism!
        CHECK(cov1.best_score() < 1e-4 && cov1.best_score() * 10000.0 < sep.best_score());
    }

    // 2. PowellPolisher scale invariance across [1e-4, 1e4] anisotropic bounds + degenerate lo == hi + LShade polish
    struct AnisoRosen6 {
        std::size_t size() const noexcept { return 6; }
        double lower(std::size_t i) const noexcept {
            if (i == 5) return 2.5; // degenerate fixed coordinate lo == hi
            const double s = std::pow(10.0, double(int(i) - 2));
            return -2.0 * s;
        }
        double upper(std::size_t i) const noexcept {
            if (i == 5) return 2.5;
            const double s = std::pow(10.0, double(int(i) - 2));
            return 3.0 * s;
        }
        double evaluate(ga::View<const double> x) const noexcept {
            double u[5];
            for (std::size_t i = 0; i < 5; ++i) u[i] = x[i] / std::pow(10.0, double(int(i) - 2));
            double s = 0.0;
            for (int i = 0; i < 4; ++i) {
                const double d1 = u[i + 1] - u[i] * u[i];
                const double d2 = 1.0 - u[i];
                s += 100.0 * d1 * d1 + d2 * d2;
            }
            return s + std::abs(x[5] - 2.5);
        }
    } aros;
    {
        ga::real::LShade<AnisoRosen6> lsh(aros, 42), lsh_only(aros, 42);
        ga::real::PowellPolisher<AnisoRosen6> pol(aros);
        const auto a0 = ga::alloc::current();
        ga::Budget b_global(2400), b_local(1200), b_equal(3600);
        lsh.run(b_global);
        lsh_only.run(b_equal);
        const double before_polish = lsh.best_score();
        pol.seed_from(lsh.best(), before_polish);
        pol.run(b_local);
        CHECK(ga::alloc::current() == a0);
        CHECK(pol.has_best() && pol.best()[5] == 2.5);
        CHECK(pol.best_score() < before_polish && pol.best_score() < 1e-12);
        CHECK(pol.best_score() * 1e4 < lsh_only.best_score());
    }

    // 3. PowellPolisher is resumable: a work budget split across many run() calls (including slices of 1, which
    //    interrupt every line search) yields a bit-identical trajectory, evaluation count and best point.
    {
        ga::real::PowellPolisher<AnisoRosen6> single(aros);
        ga::Budget b_single(900);
        single.run(b_single);
        for (std::uint64_t chunk : {1ULL, 3ULL, 7ULL, 50ULL, 333ULL}) {
            ga::real::PowellPolisher<AnisoRosen6> split(aros);
            const auto a0 = ga::alloc::current();
            ga::Budget total(900);
            while (!total.stopped()) {
                ga::Budget part = total.slice(chunk);
                split.run(part);
                total.absorb(part);
                if (split.converged()) break;
            }
            CHECK(ga::alloc::current() == a0);
            CHECK(split.evaluations == single.evaluations);
            CHECK(split.best_score() == single.best_score());
            for (std::size_t i = 0; i < 6; ++i) CHECK(split.best()[i] == single.best()[i]);
        }
        // A finished round consumes no further budget until seed_from() starts a new one.
        ga::real::PowellPolisher<AnisoRosen6> conv(aros);
        ga::Budget big(1000000);
        conv.run(big);
        CHECK(conv.converged() && big.work < 1000000);
        const std::uint64_t used = conv.evaluations;
        ga::Budget again(1000);
        conv.run(again);
        CHECK(conv.evaluations == used && again.work == 0);
        conv.seed_from(conv.best(), conv.best_score());
        CHECK(!conv.converged());
    }
}


void v8_2_sparse_alpha_tsp_tests() {
    ga::Random rng(202604);
    // 1. Dense N=400 with sparse_alpha_candidates=true: tight 1-tree bound, high overlap with exact dense alpha_near_,
    //    strictly sorted (dist, city) monotonicity on near_, and zero-alloc Engine run
    {
        const int n = 400;
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) pts[i] = {rng.unit() * 1000.0, rng.unit() * 1000.0};
        problems::TspConfig cfg_ref, cfg_fast;
        cfg_ref.neighbours = 16;
        cfg_fast.neighbours = 16;
        cfg_fast.sparse_alpha_candidates = true;

        const problems::Tsp tsp_ref(pts, false, cfg_ref);
        const problems::Tsp tsp_fast(pts, false, cfg_fast);
        CHECK(tsp_fast.one_tree_bound() > 0.0);
        CHECK(tsp_ref.one_tree_bound_valid());   // dense Held-Karp 1-tree on the complete graph: proven lower bound
        CHECK(!tsp_fast.one_tree_bound_valid()); // sparse candidate-graph 1-tree: estimate only
        CHECK(std::abs(tsp_fast.one_tree_bound() - tsp_ref.one_tree_bound()) <= 0.025 * tsp_ref.one_tree_bound());

        int top1_matches = 0;
        for (int u = 0; u < n; ++u) {
            if (tsp_fast.alpha_neighbour_city(u, 0) == tsp_ref.alpha_neighbour_city(u, 0)) ++top1_matches;
            for (int q = 0; q + 1 < 16; ++q) {
                const double d0 = tsp_fast.neighbour_dist(u, q), d1 = tsp_fast.neighbour_dist(u, q + 1);
                const int c0 = tsp_fast.neighbour_city(u, q), c1 = tsp_fast.neighbour_city(u, q + 1);
                CHECK(c0 != u && c1 != u && c0 != c1);
                CHECK(d0 < d1 || (d0 == d1 && c0 < c1));
            }
        }
        CHECK(top1_matches > n / 2);

        ga::Engine<const problems::Tsp> e_chk(tsp_fast, 1);
        const auto a0 = ga::alloc::current();
        ga::Budget b_chk(50000);
        e_chk.run(b_chk);
        CHECK(ga::alloc::current() == a0);
        CHECK(tsp_ref.one_tree_bound() <= e_chk.best_score());
    }

    // 2. Truly sparse N=2100 (> DENSE_LIMIT=2000) multi-cluster cloud with sparse_alpha_candidates=true:
    //    computes quadrant-bridged Held-Karp 1-tree candidates without N^2 dist_ allocation and runs zero-alloc Engine
    {
        const int n = 2100;
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) {
            const double cx = 2500.0 * double(i % 6), cy = 2500.0 * double((i / 6) % 4);
            pts[i] = {cx + rng.normal() * 80.0, cy + rng.normal() * 80.0};
        }
        problems::TspConfig scfg;
        scfg.neighbours = 14;
        scfg.sparse_alpha_candidates = true;
        problems::Tsp stsp(pts, true, scfg);
        CHECK(stsp.is_sparse());
        CHECK(stsp.sparse_build_stats().hk_edges >= n && stsp.one_tree_bound() > 0.0);

        for (int u : {0, 333, 1050, 2099}) {
            for (int q = 0; q + 1 < 14; ++q) {
                const double d0 = stsp.neighbour_dist(u, q), d1 = stsp.neighbour_dist(u, q + 1);
                const int c0 = stsp.neighbour_city(u, q), c1 = stsp.neighbour_city(u, q + 1);
                CHECK(d0 < d1 || (d0 == d1 && c0 < c1));
            }
        }

        ga::Config ec; ec.population = 4;
        ga::Engine<problems::Tsp> eng(stsp, 19, ec);
        const auto a0 = ga::alloc::current();
        ga::Budget bg(15000);
        eng.run(bg);
        CHECK(ga::alloc::current() == a0);
        CHECK(stsp.valid(eng.best()) && !stsp.one_tree_bound_valid());
    }
}


void v8_2_parallel_island_tests() {
    ga::Random rng(202605);
    // 1. ParallelIslandEngine on MaxSat: zero-budget safety, work-bounded exact cap, real ring migrations, and timed run
    const int n = 48;
    std::vector<problems::WeightedClause> cls;
    for (int c = 0; c < 140; ++c) {
        std::vector<int> lits;
        for (int k = 0; k < 3; ++k) {
            const int v = 1 + int(rng.index(n));
            lits.push_back((rng.next() & 1) ? v : -v);
        }
        if (c < 15) cls.push_back(problems::WeightedClause::make_hard(std::move(lits)));
        else cls.push_back(problems::WeightedClause::make_soft_int(1 + int(rng.index(25)), std::move(lits)));
    }
    const problems::MaxSat ms(n, cls);

    {
        ga::ParallelIslandConfig pcfg0;
        pcfg0.islands = 3;
        ga::ParallelIslandEngine<problems::MaxSat> pe0(ms, 7, pcfg0);
        ga::Budget b0(0);
        pe0.run(b0);
        CHECK(pe0.has_best() && ms.valid(pe0.best()));
        CHECK(pe0.best_score() == ms.evaluate(pe0.best()));
    }

    {
        ga::ParallelIslandConfig pcfg;
        pcfg.islands = 4;
        pcfg.migration_work = 4000;
        pcfg.base.population = 12;
        ga::ParallelIslandEngine<problems::MaxSat> pe(ms, 42, pcfg);
        ga::Budget bw(120000);
        pe.run(bw);
        CHECK(pe.has_best() && ms.valid(pe.best()));
        CHECK(pe.best_score() == ms.evaluate(pe.best()));
        CHECK(bw.work == 120000 && bw.stopped());
        CHECK(pe.stats.children > 0);

        // Timed parallel run across 4 concurrent Tsp islands
        std::vector<problems::Point> pts(60);
        for (int i = 0; i < 60; ++i) pts[i] = {rng.unit() * 500.0, rng.unit() * 500.0};
        const problems::Tsp tsp(pts);
        ga::ParallelIslandConfig tcfg;
        tcfg.islands = 4;
        tcfg.migration_work = 8192;
        tcfg.migration_seconds = 0.005;
        tcfg.base.population = 10;
        ga::ParallelIslandEngine<problems::Tsp> ptsp(tsp, 123, tcfg);
        ga::Budget bt(ga::Budget::Clock::now(), 0.030);
        ptsp.run(bt);
        auto tws = tsp.make_workspace();
        CHECK(ptsp.has_best() && tsp.valid(ptsp.best(), tws));
        CHECK(std::abs(ptsp.best_score() - tsp.evaluate(ptsp.best())) < 1e-8);
        CHECK(bt.work > 0);
    }

    // 2. islands == 1 is deterministic under a fixed work Budget (documented contract; islands > 1 is not).
    {
        ga::ParallelIslandConfig c1;
        c1.islands = 1;
        c1.migration_work = 3000;
        c1.base.population = 12;
        ga::ParallelIslandEngine<problems::MaxSat> a(ms, 5, c1), b(ms, 5, c1);
        ga::Budget ba(40000), bb(40000);
        a.run(ba);
        b.run(bb);
        CHECK(ba.work == bb.work && a.stats.children == b.stats.children);
        CHECK(a.best_score() == b.best_score());
        for (std::size_t i = 0; i < a.best().size; ++i) CHECK(a.best()[i] == b.best()[i]);
    }

    // 2b. Mixed timed + work-capped budget smaller than M * migration_work still distributes work across islands.
    {
        ga::ParallelIslandConfig cmix;
        cmix.islands = 4;
        cmix.migration_work = 400000;
        cmix.migration_seconds = 0.050;
        cmix.base.population = 10;
        ga::ParallelIslandEngine<problems::MaxSat> pmix(ms, 777, cmix);
        ga::Budget base_t(ga::Budget::Clock::now(), 5.0);
        ga::Budget capped = base_t.slice(120000);
        pmix.run(capped);
        CHECK(pmix.has_best());
        int active_islands = 0;
        for (std::size_t m = 0; m < pmix.island_count(); ++m) {
            if (pmix.island(m).has_best()) ++active_islands;
        }
        CHECK(active_islands >= 2);
        for (unsigned cap : {2u, 4u}) {
            ga::ParallelIslandEngine<problems::MaxSat> tiny(ms, 777, cmix);
            ga::Budget b(cap);
            tiny.run(b);
            CHECK(b.work == cap);
            for (std::size_t m = 0; m < tiny.island_count(); ++m)
                CHECK(tiny.island(m).has_best() == (m < cap));
        }
    }

    // 2c. Invalid configurations are rejected before any allocation (0 islands, > max_islands, zero slice).
    {
        auto rejects = [&](ga::ParallelIslandConfig c) {
            try {
                ga::ParallelIslandEngine<problems::MaxSat> bad(ms, 1, c);
            } catch (std::invalid_argument const&) {
                return true;
            }
            return false;
        };
        ga::ParallelIslandConfig c0, cbig, cw;
        c0.islands = 0;
        cbig.islands = ga::ParallelIslandEngine<problems::MaxSat>::max_islands + 1;
        cw.migration_work = 0;
        CHECK(rejects(c0) && rejects(cbig) && rejects(cw));
    }

    // 3. An exception thrown inside a worker island propagates to the caller after every thread has joined.
    {
        struct ThrowingProblem {
            long fail_at = 5000;
            mutable std::atomic<long> calls{0};
            std::size_t size() const noexcept { return 16; }
            void initialize(ga::View<int> x, ga::Random& r, std::size_t) const { for (auto& g : x) g = int(r.next() & 1); }
            double evaluate(ga::View<const int> x) const {
                if (++calls == fail_at) throw std::runtime_error("v8.2 island failure");
                double s = 0.0;
                for (int g : x) s += g;
                return s;
            }
            void crossover(ga::View<const int> p, ga::View<const int> q, ga::View<int> out, ga::Random& r, ga::Budget&) const {
                for (std::size_t i = 0; i < out.size; ++i) out[i] = (r.next() & 1) ? p[i] : q[i];
            }
            void mutate(ga::View<int> out, ga::Random& r) const { out[r.index(out.size)] ^= 1; }
        } thrower;
        ga::ParallelIslandConfig ce;
        ce.islands = 4;
        ce.migration_work = 500;
        ce.base.population = 8;
        ga::ParallelIslandEngine<ThrowingProblem> pe(thrower, 3, ce);
        ga::Budget be(1000000);
        bool caught = false;
        try {
            pe.run(be);
        } catch (std::runtime_error const& e) {
            caught = std::string(e.what()) == "v8.2 island failure";
        }
        CHECK(caught);

        // Each worker can start exactly one evaluation, including the one that throws.
        thrower.calls = 0;
        thrower.fail_at = 1;
        ga::ParallelIslandEngine<ThrowingProblem> first(thrower, 3, ce);
        ga::Budget tiny(4);
        caught = false;
        try {
            first.run(tiny);
        } catch (std::runtime_error const&) {
            caught = true;
        }
        CHECK(caught && tiny.work == static_cast<std::uint64_t>(thrower.calls.load()));
    }
}

static void v8_3_quality_tests() {
    // 1. RankGpModel::best_posterior_mean() / best_posterior_point() algebraic identity & cancellation invariance
    {
        struct Box3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
        } box;
        ga::surrogate::SurrogateConfig scfg{};
        scfg.max_archive = 32;
        scfg.nugget = 0.15;
        ga::surrogate::RankGpModel gp(3, scfg);
        gp.reset(box);
        std::vector<double> dummy(3, 0.0);
        CHECK(!gp.best_posterior_point({dummy.data(), 3}));
        CHECK(gp.best_posterior_mean() == 0.0);

        ga::Random rng(202601);
        std::vector<std::vector<double>> xs;
        for (int i = 0; i < 18; ++i) {
            std::vector<double> x = {(-2.0 + 4.0 * rng.unit()), (-2.0 + 4.0 * rng.unit()), (-2.0 + 4.0 * rng.unit())};
            double y = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
            xs.push_back(x);
            gp.add_sample({x.data(), 3}, y);
        }
        CHECK(gp.fit());
        CHECK(gp.best_posterior_point({dummy.data(), 3}));
        double mu_pred = 0.0, sd_pred = 0.0;
        gp.predict({dummy.data(), 3}, mu_pred, sd_pred);
        CHECK(std::abs(mu_pred - gp.best_posterior_mean()) < 1e-9);
        // Verify best_posterior_mean() is <= predict(x_i) for every fitted point
        for (auto const& x : xs) {
            double mi = 0.0, si = 0.0;
            gp.predict({x.data(), 3}, mi, si);
            CHECK(gp.best_posterior_mean() <= mi + 1e-9);
        }
        // Incremental append commit also preserves exact algebraic identity
        std::vector<double> x_new = {0.01, -0.02, 0.01};
        gp.add_sample({x_new.data(), 3}, 0.0006);
        const auto previous = dummy;
        const double mean = gp.best_posterior_mean();
        CHECK(gp.fit_with_cancel([]() noexcept { return true; }) == ga::surrogate::FitStatus::cancelled);
        CHECK(gp.best_posterior_point({dummy.data(), 3}));
        CHECK(dummy == previous && gp.best_posterior_mean() == mean);
        CHECK(gp.fit());
        CHECK(gp.best_posterior_point({dummy.data(), 3}));
        gp.predict({dummy.data(), 3}, mu_pred, sd_pred);
        CHECK(std::abs(mu_pred - gp.best_posterior_mean()) < 1e-9);
    }

    // 2. BayesOptConfig::noisy_observations: chunk-split determinism, maximize support, and noise robustness
    {
        struct NoisySphere4 {
            double sigma;
            ga::Random nrng;
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double true_eval(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (std::size_t i = 0; i < 4; ++i) { const double d = x[i] - 0.5; s += d * d; }
                return s;
            }
            double evaluate(ga::View<const double> x) noexcept {
                return true_eval(x) + sigma * nrng.normal();
            }
        };
        ga::surrogate::BayesOptConfig cfg{};
        cfg.noisy_observations = true;
        cfg.refit_interval = 2;
        NoisySphere4 p1{0.35, ga::Random(777)}, p2{0.35, ga::Random(777)};
        ga::surrogate::BayesOpt<NoisySphere4> o1(p1, 42, cfg), o2(p2, 42, cfg);
        const auto a0 = ga::alloc::current();
        ga::Budget bfull(48);
        o1.run(bfull);
        CHECK(ga::alloc::current() == a0);
        ga::Budget b1(24), b2(24);
        o2.run(b1);
        o2.run(b2);
        CHECK(o1.evaluations == 48 && o2.evaluations == 48);
        CHECK(o1.best_score() == o2.best_score());
        for (std::size_t d = 0; d < 4; ++d) CHECK(o1.best()[d] == o2.best()[d]);
        CHECK(p1.true_eval(o1.best()) < 1.5);

        // The last scheduled fit must be visible even without another evaluation.
        auto every = cfg;
        every.init_samples = 8;
        every.refit_interval = 1;
        NoisySphere4 p3{0.35, ga::Random(777)};
        ga::surrogate::BayesOpt<NoisySphere4> split(p3, 42, every);
        ga::Budget init(8), last(1), empty(0);
        split.run(init);
        CHECK(split.gp_fitted_size() == 8);
        split.run(last);
        split.run(empty);
        CHECK(split.evaluations == 9 && split.gp_fits == 2);
        CHECK(split.gp_fitted_size() == 9 && split.samples_since_fit() == 0);

        // A deadline that cancels a refit leaves no usable model: a lucky draw must still not become the incumbent.
        // The hook runs inside evaluate(), then waits for the deadline so that run() cannot refit before returning.
        struct Interrupted {
            ga::surrogate::BayesOpt<Interrupted>* engine = nullptr;
            ga::Budget::Clock::time_point deadline{};
            bool fired = false;
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double evaluate(ga::View<const double> x) {
                double s = 0.0;
                for (std::size_t i = 0; i < 4; ++i) s += x[i] * x[i];
                if (!engine) return s;
                ga::surrogate::detail::GpTestAccessor::cancel_engine_fit(*engine);
                std::this_thread::sleep_until(deadline + std::chrono::milliseconds(1));
                fired = true;
                return -1000.0;
            }
        } inter;
        ga::surrogate::BayesOpt<Interrupted> cut(inter, 5, every);
        ga::Budget before(30);
        cut.run(before);
        inter.engine = &cut;
        while (!inter.fired) {
            const auto now = ga::Budget::Clock::now();
            inter.deadline = now + std::chrono::milliseconds(20);
            ga::Budget slice(now, 0.02);
            cut.run(slice);
        }
        CHECK(!cut.gp_ready() && cut.best_score() >= 0.0);

        // Maximize objective direction
        struct NoisyNegSphere {
            ga::Random nrng{888};
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) noexcept {
                double s = 0.0;
                for (std::size_t i = 0; i < 3; ++i) s += x[i] * x[i];
                return -s + 0.1 * nrng.normal();
            }
        } pmax;
        ga::surrogate::BayesOpt<NoisyNegSphere, ga::Objective::maximize> omax(pmax, 11, cfg);
        ga::Budget bmax(40);
        omax.run(bmax);
        CHECK(omax.has_best() && std::isfinite(omax.best_score()));
    }

    // 2b. BatchBayesOptConfig::noisy_observations across run / run_parallel / ask-tell / async
    {
        // The noise is a pure function of the point: evaluate() stays const and thread-safe, and every mode sees the same values.
        struct NoisyBowl {
            double sigma;
            std::size_t size() const noexcept { return 5; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double true_eval(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (std::size_t i = 0; i < 5; ++i) { const double d = x[i] - 0.5; s += d * d; }
                return s;
            }
            double evaluate(ga::View<const double> x) const noexcept {
                std::uint64_t h = 14695981039346656037ULL;
                for (std::size_t i = 0; i < 5; ++i) {
                    std::uint64_t u = 0;
                    std::memcpy(&u, &x[i], sizeof(u));
                    h = (h ^ u) * 1099511628211ULL;
                }
                return true_eval(x) + sigma * ga::Random(h).normal();
            }
        };
        using Batch = ga::surrogate::BatchBayesOpt<const NoisyBowl>;
        const NoisyBowl prob{1.5};
        const auto same_state = [](const Batch& a, const Batch& b) {
            bool ok = a.evaluations == b.evaluations && a.best_score() == b.best_score() && a.trust_radius() == b.trust_radius();
            for (std::size_t d = 0; d < 5; ++d) ok = ok && a.best()[d] == b.best()[d];
            return ok;
        };
        // Independent oracle: a model fitted from scratch on every observation. Needs ard_refit_interval == 1, so that
        // the engine's lengthscales do not depend on its fit history either.
        const auto oracle = [&](std::vector<double> const& xs, std::vector<double> const& ys) {
            ga::surrogate::RankGpModel gp(5, {112, ga::surrogate::TargetTransform::rank_normal, 1.0, 0.15, true, 1});
            gp.reset(prob);
            for (std::size_t i = 0; i < ys.size(); ++i) gp.add_sample({xs.data() + 5 * i, 5}, ys[i]);
            CHECK(gp.fit());
            return gp.best_posterior_oriented_y();
        };

        CHECK(!ga::surrogate::BatchBayesOptConfig{}.noisy_observations);
        for (const auto mode : {ga::surrogate::BatchDiversityMode::prior_kernel, ga::surrogate::BatchDiversityMode::posterior_schur}) {
            ga::surrogate::BatchBayesOptConfig cfg{};
            cfg.batch_size = 4;
            cfg.max_in_flight = 5;
            cfg.diversity_mode = mode;
            cfg.noisy_observations = true;
            cfg.ard_refit_interval = 1;

            // One run, a run split inside batches, and a parallel run: same incumbent, no allocation in run().
            Batch full(prob, 42, cfg), split(prob, 42, cfg), par(prob, 42, cfg);
            const auto a0 = ga::alloc::current();
            ga::Budget bfull(51);
            full.run(bfull);
            CHECK(ga::alloc::current() == a0);
            for (std::uint64_t w : {3, 6, 0, 14, 1, 1, 26}) { ga::Budget b(w); split.run(b); }
            ga::Budget bpar(51);
            par.run_parallel(bpar, 3);
            CHECK(same_state(full, split) && same_state(full, par));
            CHECK(full.has_pending_internal()); // 51 ends inside a batch: the oracle below covers that case

            // The same campaign through Ask/Tell. `eager` refreshes after every tell(), `plain` only once in even rounds:
            // that never changes the proposals. A separate trust-region model checks which batches count as progress.
            Batch plain(prob, 42, cfg), eager(prob, 42, cfg);
            std::vector<double> xs, ys, xa(20), xb(20);
            double radius = cfg.init_trust_radius;
            int succ = 0, fail = 0, lower_draws = 0;
            for (int r = 0; r < 13; ++r) {
                CHECK(plain.ask({xa.data(), 20}, 4) == 4 && eager.ask({xb.data(), 20}, 4) == 4 && xa == xb);
                const bool from_lhs = r < 3; // 12 initial samples
                CHECK(plain.gp_ready() == !from_lhs);
                // ask() has just refitted the model: best() follows it, even after an older refresh.
                if (!from_lhs) CHECK(plain.best_score() == oracle(xs, ys) && eager.best_score() == plain.best_score());
                const double target = plain.best_score();
                bool beaten = false;
                for (std::size_t i = 0; i < 4; ++i) {
                    ga::View<const double> xi{xa.data() + 5 * i, 5};
                    const double y = prob.evaluate(xi);
                    xs.insert(xs.end(), xi.data, xi.data + 5);
                    ys.push_back(y);
                    const double before = plain.best_score();
                    plain.tell(xi, y);
                    eager.tell(xi, y);
                    if (!from_lhs) {
                        CHECK(plain.best_score() == before); // a lucky draw alone does not move the incumbent
                        beaten = beaten || y < target;
                        lower_draws += y < target;
                    }
                    if (r % 2 == 0 && i == 0) CHECK(plain.refresh_incumbent());
                    CHECK(eager.refresh_incumbent());
                    if (ys.size() >= 4) CHECK(eager.best_score() == oracle(xs, ys));
                    if (ys.size() == 51) CHECK(same_state(full, eager)); // run() refreshed by itself, inside a batch
                }
                if (from_lhs) continue;
                if (beaten) {
                    fail = 0;
                    if (++succ == 2) { radius = std::min(cfg.max_trust_radius, radius * 1.5); succ = 0; }
                } else {
                    succ = 0;
                    if (++fail == 2) { radius *= 0.5; fail = 0; }
                }
                CHECK(plain.trust_radius() == radius && eager.trust_radius() == radius);
            }
            CHECK(lower_draws > 0);
            const auto a1 = ga::alloc::current();
            CHECK(plain.refresh_incumbent());
            CHECK(ga::alloc::current() == a1);
            CHECK(same_state(plain, eager));

            // A deadline that cancels a refit leaves no usable model: a lucky draw must still not become the incumbent.
            CHECK(plain.ask({xa.data(), 20}, 4) == 4);
            const double kept = plain.best_score();
            ga::surrogate::detail::BatchTestAccessor::cancel_full_fit(plain);
            CHECK(!plain.gp_ready());
            plain.tell({xa.data(), 5}, -1000.0);
            CHECK(plain.best_score() == kept);
            plain.cancel_ask();

            // Async, out of order, with proposals still in flight during the refresh.
            Batch async(prob, 9, cfg);
            std::vector<std::pair<ga::surrogate::ProposalToken, std::vector<double>>> flying;
            xs.clear();
            ys.clear();
            for (int i = 0; i < 40; ++i) {
                while (async.async_available_slots() > 0) {
                    std::vector<double> x(5);
                    const auto tok = async.ask_async({x.data(), 5});
                    CHECK(tok.valid());
                    flying.push_back({tok, x});
                }
                const auto it = flying.begin() + (i * 7) % static_cast<int>(flying.size());
                xs.insert(xs.end(), it->second.begin(), it->second.end());
                ys.push_back(prob.evaluate({it->second.data(), 5}));
                async.tell(it->first, ys.back());
                flying.erase(it);
            }
            CHECK(async.async_in_flight() == 4 && async.refresh_incumbent());
            CHECK(async.best_score() == oracle(xs, ys));

            // A new lowest observation does not become the incumbent by itself, only through a model fit; in the default mode it does.
            const std::vector<double> bad(5, -2.9);
            const double lucky = *std::min_element(ys.begin(), ys.end()) - 0.5;
            async.cancel_all_async();
            async.tell({bad.data(), 5}, lucky);
            CHECK(async.best_score() != lucky);
            xs.insert(xs.end(), bad.begin(), bad.end());
            ys.push_back(lucky);
            CHECK(async.refresh_incumbent() && async.best_score() == oracle(xs, ys));
            auto dcfg = cfg;
            dcfg.noisy_observations = false;
            Batch det(prob, 42, dcfg);
            ga::Budget bdet(52); // ends on a batch boundary: tell() is refused inside an internal batch
            det.run(bdet);
            det.tell({bad.data(), 5}, -100.0);
            CHECK(det.refresh_incumbent() && det.best_score() == -100.0);
        }

        // Too few observations for a model: the best one. Then replicates of two points: the better mean wins, not the best draw.
        {
            ga::surrogate::BatchBayesOptConfig cfg{};
            cfg.noisy_observations = true;
            Batch opt(prob, 3, cfg);
            CHECK(!opt.refresh_incumbent());
            const std::vector<double> good(5, 0.5), poor(5, -2.0);
            opt.tell({poor.data(), 5}, 0.0);
            CHECK(opt.refresh_incumbent() && opt.best_score() == 0.0);
            for (double y : {5.0, 6.0, 7.0, 8.0}) opt.tell({poor.data(), 5}, y);
            for (double y : {1.0, 1.5, 2.0, 2.5, 3.0}) opt.tell({good.data(), 5}, y);
            CHECK(opt.best_score() == 0.0);
            CHECK(opt.refresh_incumbent());
            for (std::size_t d = 0; d < 5; ++d) CHECK(std::abs(opt.best()[d] - 0.5) < 1e-12);
        }

        // Timed runs do not fit past the deadline, but can be refreshed afterwards.
        {
            ga::surrogate::BatchBayesOptConfig cfg{};
            cfg.noisy_observations = true;
            Batch opt(prob, 4, cfg);
            ga::Budget timed(std::chrono::steady_clock::now(), 0.02);
            opt.run(timed);
            CHECK(opt.refresh_incumbent() && std::isfinite(opt.best_score()));
        }

        // The point of the option: closer to the true optimum than the default under strong noise, in both directions.
        {
            struct NegBowl {
                NoisyBowl b;
                std::size_t size() const noexcept { return 5; }
                double lower(std::size_t d) const noexcept { return b.lower(d); }
                double upper(std::size_t d) const noexcept { return b.upper(d); }
                double evaluate(ga::View<const double> x) const noexcept { return -b.evaluate(x); }
            } neg{prob};
            double noisy = 0.0, plain = 0.0;
            for (std::uint64_t seed = 1; seed <= 12; ++seed) {
                ga::surrogate::BatchBayesOptConfig cfg{};
                Batch d(prob, seed, cfg);
                cfg.noisy_observations = true;
                Batch n(prob, seed, cfg);
                ga::surrogate::BatchBayesOpt<const NegBowl, ga::Objective::maximize> m(neg, seed, cfg);
                ga::Budget b1(80), b2(80), b3(80);
                d.run(b1);
                n.run(b2);
                m.run(b3);
                plain += prob.true_eval(d.best());
                noisy += prob.true_eval(n.best());
                CHECK(m.best_score() == -n.best_score()); // mirrored objective, same search
            }
            CHECK(noisy < 0.8 * plain);
        }

        // Expected improvement must be measured from the best posterior mean. Against the lowest warped observation, which
        // the smoothed model never reaches, the search stalls: 40 blocks of 12 seeds averaged 3.3-4.4 here, against 4.3-5.5.
        {
            struct Ackley10 {
                std::size_t size() const noexcept { return 10; }
                double lower(std::size_t) const noexcept { return -7.0; }
                double upper(std::size_t) const noexcept { return 13.0; }
                double evaluate(ga::View<const double> x) const noexcept {
                    double a = 0.0, b = 0.0;
                    for (std::size_t i = 0; i < 10; ++i) { a += x[i] * x[i]; b += std::cos(2.0 * std::acos(-1.0) * x[i]); }
                    return 20.0 + std::exp(1.0) - 20.0 * std::exp(-0.2 * std::sqrt(a / 10.0)) - std::exp(b / 10.0);
                }
            };
            const Ackley10 ackley;
            double mean = 0.0;
            for (std::uint64_t seed = 1; seed <= 24; ++seed) {
                ga::surrogate::BatchBayesOptConfig cfg{};
                cfg.noisy_observations = true;
                ga::surrogate::BatchBayesOpt<const Ackley10> opt(ackley, seed, cfg);
                ga::Budget b(150);
                opt.run(b);
                mean += ackley.evaluate(opt.best()) / 24.0;
            }
            CHECK(mean < 4.3);
        }
    }

    // 3. Tsp::build_sparse_alpha_candidates inter-cluster portal bridging & extreme coordinate safety
    {
        ga::Random rng(99123);
        std::vector<problems::Point> pts;
        const int n_clusters = 8, per_cluster = 25;
        for (int c = 0; c < n_clusters; ++c) {
            const double cx = (c % 4) * 5000.0;
            const double cy = (c / 4) * 5000.0;
            for (int k = 0; k < per_cluster; ++k) {
                pts.push_back({cx + rng.normal() * 40.0, cy + rng.normal() * 40.0});
            }
        }
        problems::TspConfig tcfg{};
        tcfg.alpha_candidates = true;
        tcfg.sparse_alpha_candidates = true;
        tcfg.neighbours = 16;
        problems::Tsp tsp(pts, false, tcfg);
        CHECK(tsp.sparse_build_stats().hk_edges >= int(pts.size()));
        // Verify inter-cluster edges exist in candidate lists and all candidates are valid/unique
        int inter_edges = 0;
        const int n = static_cast<int>(pts.size());
        for (int i = 0; i < n; ++i) {
            for (int a = 0; a < tcfg.neighbours; ++a) {
                const int ca = tsp.neighbour_city(i, a);
                CHECK(ca >= 0 && ca < n && ca != i);
                if (ca / per_cluster != i / per_cluster) ++inter_edges;
                for (int b = a + 1; b < tcfg.neighbours; ++b) CHECK(ca != tsp.neighbour_city(i, b));
            }
        }
        CHECK(inter_edges >= n_clusters * 4);

        // Extreme coordinates (collinear + large scale) must not produce NaN/UB
        std::vector<problems::Point> extreme;
        for (int i = 0; i < 40; ++i) extreme.push_back({double(i) * 1e140, 0.0});
        problems::Tsp tsp_ext(extreme, false, tcfg);
        CHECK(tsp_ext.size() == 40);
    }
}


static void v9_0_algorithmic_tests() {
    // 1. Underflow-free LogEI accuracy & deep-tail monotonicity
    {
        for (double z : {-5.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0}) {
            const double sd = 0.7;
            const double target = 0.0;
            const double mu = target - z * sd;
            const double ei = ga::surrogate::RankGpModel::ei_from_moments(mu, sd, target, 0.0);
            const double lei = ga::surrogate::RankGpModel::log_ei_from_moments(mu, sd, target, 0.0);
            CHECK(std::isfinite(lei));
            CHECK(std::abs(lei - std::log(ei)) < 1e-6);
        }
        const double l1 = ga::surrogate::RankGpModel::log_ei_from_moments(10.0, 0.5, 0.0, 0.0);  // z = -20
        const double l2 = ga::surrogate::RankGpModel::log_ei_from_moments(20.0, 0.5, 0.0, 0.0);  // z = -40
        const double l3 = ga::surrogate::RankGpModel::log_ei_from_moments(50.0, 0.5, 0.0, 0.0);  // z = -100
        CHECK(std::isfinite(l1) && std::isfinite(l2) && std::isfinite(l3));
        CHECK(l1 > l2 && l2 > l3);
    }

    // A positive standard deviation is never a deterministic prediction.
    {
        using GP = ga::surrogate::RankGpModel;
        for (double sd : {1e-10, 1e-12, 1e-16, 1e-300}) {
            CHECK(std::abs(GP::log_ei_from_moments(0, sd, 0) - (std::log(sd) - 0.9189385332046727)) < 1e-12);
        }
        CHECK(GP::log_ei_from_moments(0, 0, 0) == -std::numeric_limits<double>::infinity());
        CHECK(GP::log_ei_from_moments(0, 0, 2) == std::log(2.0));
        CHECK(GP::log_ei_from_moments(0, 1e-310, 2) == std::log(2.0));
    }

    // 2. Deterministic BayesOpt returns the best observed value.
    {
        struct Rastrigin5 {
            mutable double min_seen = std::numeric_limits<double>::infinity();
            std::size_t size() const noexcept { return 5; }
            double lower(std::size_t) const noexcept { return -5.12; }
            double upper(std::size_t) const noexcept { return 5.12; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 50.0;
                for (std::size_t i = 0; i < 5; ++i) s += x[i] * x[i] - 10.0 * std::cos(6.283185307179586 * x[i]);
                min_seen = std::min(min_seen, s);
                return s;
            }
        };
        for (std::uint64_t seed : {1u, 2u, 3u}) {
            Rastrigin5 prob;
            ga::surrogate::BayesOpt<Rastrigin5> bo(prob, seed);
            ga::Budget b(120);
            const auto alloc0 = ga::alloc::current();
            bo.run(b);
            CHECK(ga::alloc::current() == alloc0);
            CHECK(bo.best_score() == prob.min_seen);
            CHECK(bo.best_score() == prob.evaluate(bo.best()));
        }
    }

    // 3. CVRP V9.0 local search (timestamp pruning, O(1) cum_load, SWAP* LB, Relocate(2,0), Swap(2,1), Or-opt(2))
    {
        ga::Random rng(9001);
        std::vector<problems::CvrpCustomer> custs;
        for (int i = 0; i < 40; ++i) {
            custs.push_back({rng.unit() * 100.0, rng.unit() * 100.0, 5 + int(rng.index(15))});
        }
        problems::Cvrp vrp(50.0, 50.0, custs, 55, true);
        ga::Engine<problems::Cvrp> eng(vrp, 9002);
        ga::Budget b(60000);
        const auto alloc0 = ga::alloc::current();
        eng.run(b);
        CHECK(ga::alloc::current() == alloc0);
        CHECK(vrp.valid(eng.best()));
        CHECK(std::abs(eng.best_score() - vrp.evaluate(eng.best())) < 1e-7);
    }

    // 4. TSP V9.0: sparse alpha-nearness for dense N > 1500, Held-Karp schedule for N >= 600
    {
        ga::Random rng(9003);
        std::vector<problems::Point> pts1600;
        pts1600.reserve(1600);
        for (int i = 0; i < 1600; ++i) pts1600.push_back({rng.unit() * 1000.0, rng.unit() * 1000.0});
        problems::Tsp tsp_large(pts1600, true);
        CHECK(!tsp_large.is_sparse());
        CHECK(tsp_large.num_alpha_neighbours() > 0);
        CHECK(tsp_large.one_tree_bound() > 0.0);
        CHECK(!tsp_large.one_tree_bound_valid()); // sparse 1-tree: estimate, not a proven bound
        int alpha_differs = 0;
        for (int u = 0; u < 1600; ++u) {
            for (int q = 0; q < tsp_large.num_alpha_neighbours(); ++q) {
                if (tsp_large.alpha_neighbour_city(u, q) != tsp_large.neighbour_city(u, q)) { ++alpha_differs; break; }
            }
        }
        CHECK(alpha_differs > 0); // alpha-nearness, not a copy of the Euclidean list

        std::vector<problems::Point> pts650(pts1600.begin(), pts1600.begin() + 650);
        problems::Tsp tsp_med(pts650, true);
        CHECK(tsp_med.one_tree_bound_valid());
        CHECK(tsp_med.one_tree_bound() > 0.0);
    }
}

static_assert(ga::surrogate::SurrogateMoeadConfig{}.variation == ga::surrogate::MoeadVariation::mixed);
static_assert(problems::CvrpConfig{}.swap_star);
static_assert(!problems::CvrpConfig{}.route_pair_swap_star);

static void cvrp_pair_pruning_tests() {
    // The third exchange revisits a pair affected late in the previous pass.
    // An end-of-pass timestamp misses it and returns 362 instead of 361.
    for (bool rollover : {false, true}) {
        ga::Random rng(1813);
        std::vector<problems::CvrpCustomer> customers(10);
        for (auto& c : customers) c = {double(rng.index(100)), double(rng.index(100)), 1};
        problems::CvrpConfig cfg;
        cfg.neighbours = 1;
        cfg.penalty_search = false;
        cfg.route_pair_swap_star = true;
        problems::Cvrp vrp(50, 50, customers, 3, true, cfg);
        auto ws = vrp.make_workspace();
        std::vector<int> tour(10);
        std::iota(tour.begin(), tour.end(), 1);
        double cost = vrp.evaluate({tour.data(), tour.size()}, ws);
        ga::Budget budget(1000);
        bool wrapped = false;
        auto observe = [&](problems::Cvrp::MoveKind kind, bool after, double, int, int, int, int,
                           const problems::Cvrp::Workspace&) {
            if (rollover && !wrapped && !after && kind == problems::Cvrp::MoveKind::inter_swap_star) {
                ws.ls_tick = std::numeric_limits<std::uint32_t>::max();
                wrapped = true;
            }
        };
        vrp.improve_observed({tour.data(), tour.size()}, cost, ws, rng, budget, observe);
        CHECK(wrapped == rollover);
        CHECK(cost == 361 && vrp.evaluate({tour.data(), tour.size()}, ws) == cost);
        if (!rollover) CHECK(budget.work < 232); // unpruned scan used 232 ticks
    }
}

static void surrogate_sbx_tests(ga::surrogate::SurrogateMoeadConfig cfg) {
    struct Dtlz1Scaled {
        double scale = 1.0;
        std::size_t size() const noexcept { return 8; }
        std::size_t num_objectives() const noexcept { return 3; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        void evaluate_multi(ga::View<const double> x, ga::View<double> out) const noexcept {
            double g = 0.0;
            for (std::size_t i = 2; i < 8; ++i) {
                const double d = x[i] - 0.5;
                g += d * d - std::cos(20.0 * 3.14159265358979323846 * d);
            }
            g = 100.0 * (6.0 + g);
            out[0] = scale * 0.5 * (1.0 + g) * x[0] * x[1];
            out[1] = scale * 0.5 * (1.0 + g) * x[0] * (1.0 - x[1]);
            out[2] = scale * 0.5 * (1.0 + g) * (1.0 - x[0]);
        }
    };
    Dtlz1Scaled p_full{1.0}, p_chunk{1.0}, p_tiny{1e-60}, p_huge{1e60};

    ga::surrogate::SurrogateMoeaD<Dtlz1Scaled> s_full(p_full, 9102, cfg), s_chunk(p_chunk, 9102, cfg);
    ga::Budget b_full(120);
    const auto a0 = ga::alloc::current();
    s_full.run(b_full);
    CHECK(ga::alloc::current() == a0);
    ga::Budget b1(17), b2(42), b3(61);
    s_chunk.run(b1); s_chunk.run(b2); s_chunk.run(b3);
    CHECK(s_full.evaluations == 120 && s_chunk.evaluations == 120);
    for (std::size_t j = 0; j < 3; ++j)
        CHECK(s_full.ideal()[j] == s_chunk.ideal()[j]);

    CHECK(s_full.population_size() == s_chunk.population_size());
    for (std::size_t i = 0; i < s_full.population_size(); ++i) {
        for (std::size_t d = 0; d < 8; ++d)
            CHECK(s_full.individual(i)[d] == s_chunk.individual(i)[d]);
        for (std::size_t j = 0; j < 3; ++j)
            CHECK(s_full.objectives(i)[j] == s_chunk.objectives(i)[j]);
    }

    ga::surrogate::SurrogateMoeaD<Dtlz1Scaled> s_tiny(p_tiny, 9103, cfg), s_huge(p_huge, 9103, cfg);
    ga::Budget bt(80), bh(80);
    s_tiny.run(bt); s_huge.run(bh);
    for (std::size_t j = 0; j < 3; ++j) {
        const double r_tiny = s_tiny.ideal()[j] / 1e-60;
        const double r_huge = s_huge.ideal()[j] / 1e60;
        CHECK(std::isfinite(r_tiny) && std::isfinite(r_huge));
        CHECK(std::abs(r_tiny - r_huge) <= 1e-9 * std::max(1.0, std::abs(r_tiny)));
    }
}

int main() {
    try {
        tsp_properties();
        gpx2_and_zobrist_tests();
        three_opt_and_lk_tests();
        engine_and_island_tests();
        real_brkga_and_linkage_tests();
        cvrp_maxsat_qap_tests();
        assignment_tests();
        pfsp_tests();
        vrptw_tests();
        gcp_tests();
        ranking_and_sepcma_tests();
        moqd_tests();
        sparse_tsp_tests();
        surrogate_tests();
        v7_tests();
        v8_2_maxsat_tests();
        v8_2_qap_tests();
        v8_2_continuous_tests();
        v8_2_sparse_alpha_tsp_tests();
        v8_2_parallel_island_tests();
        v8_3_quality_tests();
        v9_0_algorithmic_tests();
        cvrp_pair_pruning_tests();
        ga::surrogate::SurrogateMoeadConfig sbx;
        sbx.variation = ga::surrogate::MoeadVariation::sbx;
        surrogate_sbx_tests(sbx);
        surrogate_sbx_tests(ga::surrogate::SurrogateMoeadConfig::compact_sbx());
        std::cout << "All V7 property, exact, GPX2, Sparse-Grid, Zobrist, Island, L-SHADE, sep-CMA-ES, BRKGA, GOMEA, MAP-Elites, MOEA/D, Rank-GP/TuRBO/SAEA, Constrained, Batch-BO, SA-MOEA/D, CVRP, VRPTW, PFSP, GCP, MAX-SAT, QAP, Ranking and Surrogate checks passed.\n";
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
