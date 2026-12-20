// V8.2 adversarial edge-case suite (PowellPolisher, CovCmaEs, MaxSat, Qap, sparse-alpha Tsp, ParallelIslandEngine).
// Uses assert(): force it on in every build type so Release CTest runs still check.
#undef NDEBUG
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#ifdef COUNT_ALLOCS
static std::atomic<std::uint64_t> g_allocs{0};
void* operator new(std::size_t sz) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    void* p = std::malloc(sz ? sz : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
static std::uint64_t cur_allocs() { return g_allocs.load(std::memory_order_relaxed); }
#else
static std::uint64_t cur_allocs() { return 0; }
#endif

#include "ga/core.hpp"
#include "ga/real.hpp"
#include "problems/maxsat.hpp"
#include "problems/qap.hpp"
#include "problems/tsp.hpp"

struct RotatedQuad {
    std::size_t n;
    double lo_v, hi_v;
    int throw_at = -1;
    int eval_cnt = 0;
    std::size_t size() const { return n; }
    double lower(std::size_t) const { return lo_v; }
    double upper(std::size_t) const { return hi_v; }
    double evaluate(ga::View<const double> x) {
        ++eval_cnt;
        if (throw_at > 0 && eval_cnt == throw_at) throw std::runtime_error("injected eval error");
        double s = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double v = x[i] - 0.3 * double(i + 1) / double(n);
            if (i + 1 < n) v += 0.5 * x[i + 1];
            s += (1.0 + 10.0 * double(i)) * v * v;
        }
        return s;
    }
};

struct FixedCoordProb {
    std::size_t size() const { return 3; }
    double lower(std::size_t i) const { return i == 1 ? 2.5 : -5.0; }
    double upper(std::size_t i) const { return i == 1 ? 2.5 : 5.0; }
    double evaluate(ga::View<const double> x) const {
        if (x[1] != 2.5) throw std::runtime_error("fixed coord violated!");
        return (x[0] - 1.2) * (x[0] - 1.2) + (x[2] + 0.7) * (x[2] + 0.7);
    }
};

struct HugeBoxProb {
    std::size_t size() const { return 3; }
    double lower(std::size_t) const { return -1e308; }
    double upper(std::size_t) const { return 1e308; }
    double evaluate(ga::View<const double> x) const {
        double s = 0.0;
        for (std::size_t i = 0; i < 3; ++i) {
            double v = x[i] * 1e-308 - 0.1 * double(i + 1);
            s += v * v;
        }
        return s;
    }
};

void test_powell_adversarial() {
    std::cout << "[A] PowellPolisher adversarial tests...\n";
    for (int dir = 0; dir < 2; ++dir) {
        for (std::size_t slice : {1, 2, 3, 7, 13}) {
            RotatedQuad p_ref{6, -5.0, 5.0}, p_spl{6, -5.0, 5.0};
            ga::real::PowellConfig cfg;
            cfg.max_cycles = 20;
            if (dir == 0) {
                ga::real::PowellPolisher<RotatedQuad, ga::Objective::minimize> ref(p_ref, cfg), spl(p_spl, cfg);
                ga::Budget b_ref(300);
                ref.run(b_ref);
                std::size_t left = 300;
                while (left > 0) {
                    std::size_t take = std::min(slice, left);
                    ga::Budget bs(take);
                    spl.run(bs);
                    left -= take;
                }
                assert(ref.evaluations == spl.evaluations);
                assert(ref.best_score() == spl.best_score());
                assert(ref.converged() == spl.converged());
                for (std::size_t i = 0; i < 6; ++i) assert(ref.best()[i] == spl.best()[i]);
            } else {
                ga::real::PowellPolisher<RotatedQuad, ga::Objective::maximize> ref(p_ref, cfg), spl(p_spl, cfg);
                ga::Budget b_ref(300);
                ref.run(b_ref);
                std::size_t left = 300;
                while (left > 0) {
                    std::size_t take = std::min(slice, left);
                    ga::Budget bs(take);
                    spl.run(bs);
                    left -= take;
                }
                assert(ref.evaluations == spl.evaluations);
                assert(ref.best_score() == spl.best_score());
                for (std::size_t i = 0; i < 6; ++i) assert(ref.best()[i] == spl.best()[i]);
            }
        }
    }

    // A3: Zero-alloc inside run() + seed_from with NaN, Inf, out-of-box, fixed coord
    {
        FixedCoordProb fp;
        ga::real::PowellPolisher<FixedCoordProb> pol(fp);
        std::vector<double> nan_pt = {std::numeric_limits<double>::quiet_NaN(), 999.0, -std::numeric_limits<double>::infinity()};
        pol.seed_from(ga::View<const double>{nan_pt.data(), 3}, 12345.0);
        assert(!pol.has_best());
        ga::Budget b0(0);
        pol.run(b0);
        assert(pol.has_best());
        assert(pol.evaluations == 1);
        assert(pol.best_score() != 12345.0);

        std::uint64_t a0 = cur_allocs();
        ga::Budget b1(150);
        pol.run(b1);
        std::uint64_t a1 = cur_allocs();
        assert(a1 == a0);
        assert(pol.best_score() < 1e-10);
    }

    // A4: seed_from(x, known_score) inside box with Budget(0) -> 0 evals, then split Budget(1) vs Budget(50)
    {
        RotatedQuad p1{4, -5.0, 5.0}, p2{4, -5.0, 5.0};
        std::vector<double> x0 = {0.5, -0.5, 0.25, -0.25};
        double s0 = p1.evaluate(ga::View<const double>{x0.data(), 4});
        ga::real::PowellPolisher<RotatedQuad> ref(p1), spl(p2);
        ref.seed_from(ga::View<const double>{x0.data(), 4}, s0);
        spl.seed_from(ga::View<const double>{x0.data(), 4}, s0);
        ga::Budget b0(0);
        spl.run(b0);
        assert(spl.evaluations == 0);
        ga::Budget b50(50);
        ref.run(b50);
        for (int i = 0; i < 50; ++i) { ga::Budget b1(1); spl.run(b1); }
        assert(ref.evaluations == spl.evaluations);
        assert(ref.best_score() == spl.best_score());
    }

    // A5: Exception thrown mid-line-search, caught, then resumed
    {
        RotatedQuad p{4, -5.0, 5.0};
        p.throw_at = 4;
        ga::real::PowellPolisher<RotatedQuad> pol(p);
        bool caught = false;
        try {
            ga::Budget b(50);
            pol.run(b);
        } catch (std::runtime_error const&) {
            caught = true;
        }
        assert(caught);
        p.throw_at = -1;
        ga::Budget b2(50);
        pol.run(b2);
        assert(pol.has_best());
    }

    // A6: Huge box [-1e308, 1e308]
    {
        HugeBoxProb hp;
        ga::real::PowellPolisher<HugeBoxProb> pol(hp);
        ga::Budget b(100);
        pol.run(b);
        assert(pol.has_best() && std::isfinite(pol.best_score()));
    }

    // A7: seed_from(x) after previous round + Budget(0) -> must not evaluate!
    {
        RotatedQuad p{3, -5.0, 5.0};
        ga::real::PowellPolisher<RotatedQuad> pol(p);
        ga::Budget b1(20);
        pol.run(b1);
        std::uint64_t ev1 = pol.evaluations;
        std::vector<double> x2 = {1.0, 1.0, 1.0};
        pol.seed_from(ga::View<const double>{x2.data(), 3});
        ga::Budget b0(0);
        pol.run(b0);
        assert(pol.evaluations == ev1);
    }
    std::cout << "  PASS\n";
}

void test_covcma_adversarial() {
    std::cout << "[B] CovCmaEs adversarial tests...\n";
    for (std::size_t n : {1, 2, 10, 60}) {
        RotatedQuad p{n, -5.0, 5.0};
        ga::real::CovCmaEs<RotatedQuad> cma(p, 42);
        std::uint64_t a0 = cur_allocs();
        ga::Budget b(n == 60 ? 600 : 300);
        cma.run(b);
        std::uint64_t a1 = cur_allocs();
        assert(a1 == a0);
        assert(cma.has_best() && std::isfinite(cma.best_score()));
        assert(cma.eigen_updates() >= 1);
    }

    for (int dir = 0; dir < 2; ++dir) {
        RotatedQuad p1{8, -5.0, 5.0}, p2{8, -5.0, 5.0};
        if (dir == 0) {
            ga::real::CovCmaEs<RotatedQuad, ga::Objective::minimize> ref(p1, 99), spl(p2, 99);
            ga::Budget br(250);
            ref.run(br);
            std::size_t left = 250;
            while (left > 0) {
                ga::Budget b0(0);
                if (left < 250) spl.run(b0);
                std::size_t take = std::min<std::size_t>(7, left);
                ga::Budget bs(take);
                spl.run(bs);
                left -= take;
            }
            assert(ref.evaluations == spl.evaluations);
            assert(ref.best_score() == spl.best_score());
            assert(ref.eigen_updates() == spl.eigen_updates());
        } else {
            ga::real::CovCmaEs<RotatedQuad, ga::Objective::maximize> ref(p1, 99), spl(p2, 99);
            ga::Budget br(250);
            ref.run(br);
            for (int i = 0; i < 250; ++i) { ga::Budget bs(1); spl.run(bs); }
            assert(ref.evaluations == spl.evaluations);
            assert(ref.best_score() == spl.best_score());
        }
    }

    {
        HugeBoxProb hp;
        ga::real::CovCmaEs<HugeBoxProb> cma(hp, 7);
        ga::Budget b(120);
        cma.run(b);
        assert(cma.has_best() && std::isfinite(cma.best_score()));
    }
    std::cout << "  PASS\n";
}

void test_maxsat_adversarial() {
    std::cout << "[C] MaxSat adversarial tests...\n";
    for (int mode = 0; mode < 3; ++mode) {
        int n = (mode == 0) ? 1 : 37;
        std::vector<problems::WeightedClause> clauses;
        if (mode == 0) {
            clauses.push_back(problems::WeightedClause::make_hard({}));
            clauses.push_back(problems::WeightedClause{0.0, {}, false, (1LL << 55) + 7, true});
        } else if (mode == 1) {
            std::mt19937_64 rng(12345);
            for (int c = 0; c < 140; ++c) {
                std::vector<int> lits;
                int k = 1 + int(rng() % 4);
                for (int j = 0; j < k; ++j) {
                    int v = 1 + int(rng() % n);
                    lits.push_back((rng() & 1) ? v : -v);
                }
                bool hard = (c < 15);
                std::int64_t wi = hard ? 0 : ((1LL << 54) + int(rng() % 100000));
                clauses.push_back(problems::WeightedClause{0.0, lits, hard, wi, !hard});
            }
            clauses.push_back(problems::WeightedClause{0.0, {}, false, 123456789012345LL, true});
        } else {
            std::mt19937_64 rng(54321);
            for (int c = 0; c < 140; ++c) {
                std::vector<int> lits;
                int k = 1 + int(rng() % 4);
                for (int j = 0; j < k; ++j) {
                    int v = 1 + int(rng() % n);
                    lits.push_back((rng() & 1) ? v : -v);
                }
                bool hard = (c < 10);
                double wd = hard ? 0.0 : (0.1 + double(rng() % 1000) * 0.37);
                clauses.push_back(problems::WeightedClause{wd, lits, hard, 0, false});
            }
        }
        problems::MaxSatConfig cfg;
        cfg.px_exact_block_limit = 8;
        problems::MaxSat ms(n, clauses, cfg);

        std::mt19937_64 rng(777 + mode);
        std::vector<std::vector<int>> inds(256, std::vector<int>(n));
        std::vector<std::uint64_t> soa256(std::size_t(n) * 4, 0);
        for (int i = 0; i < 256; ++i) {
            for (int v = 0; v < n; ++v) {
                inds[i][v] = int(rng() & 1);
                if (inds[i][v]) soa256[std::size_t(v) * 4 + (i / 64)] |= (std::uint64_t(1) << (i % 64));
            }
        }
        std::vector<problems::MaxSatCost> out256(256);
        std::uint64_t a0 = cur_allocs();
        ms.evaluate_batch256({soa256.data(), soa256.size()}, {out256.data(), out256.size()});
        std::uint64_t a1 = cur_allocs();
        assert(a1 == a0);
        for (int i = 0; i < 256; ++i) {
            auto ref = ms.evaluate({inds[i].data(), std::size_t(n)});
            assert(out256[i].hard_unsat == ref.hard_unsat);
            assert(out256[i].soft_unsat_int == ref.soft_unsat_int);
            assert(out256[i].soft_unsat == ref.soft_unsat);
            assert(out256[i].exact_int == ref.exact_int);
        }

        auto ws = ms.make_workspace();
        std::vector<int> out(n);
        for (int t = 0; t < 20; ++t) {
            auto& pa = inds[t];
            auto& pb = inds[t + 1];
            auto ca = ms.evaluate({pa.data(), std::size_t(n)});
            auto cb = ms.evaluate({pb.data(), std::size_t(n)});
            std::uint64_t pa0 = cur_allocs();
            auto res = ms.partition_crossover_exact({pa.data(), std::size_t(n)}, {pb.data(), std::size_t(n)},
                                                    {out.data(), std::size_t(n)}, ws);
            std::uint64_t pa1 = cur_allocs();
            assert(pa1 == pa0);
            assert(res.completed);
            auto co = ms.evaluate({out.data(), std::size_t(n)});
            auto best_p = (ca < cb) ? ca : cb;
            assert(!(best_p < co));
        }
    }
    std::cout << "  PASS\n";
}

void test_qap_adversarial() {
    std::cout << "[D] Qap adversarial tests...\n";
    std::mt19937_64 rng(2026);
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33}) {
        for (int sym = 0; sym < 2; ++sym) {
            std::vector<double> F(std::size_t(n) * n), D(std::size_t(n) * n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (sym && i == j) { F[i * n + j] = 0.0; D[i * n + j] = 0.0; }
                    else if (sym && j < i) { F[i * n + j] = F[j * n + i]; D[i * n + j] = D[j * n + i]; }
                    else {
                        F[i * n + j] = double(int(rng() % 21) - 5) * (sym ? 1.0 : 0.37);
                        D[i * n + j] = double(int(rng() % 21) - 5) * (sym ? 1.0 : 0.53);
                    }
                }
            }
            problems::QapConfig cfg;
            cfg.bls_escapes = 3;
            problems::Qap qap(n, F, D, cfg);
            auto ws = qap.make_workspace();
            std::vector<int> x(n);
            std::iota(x.begin(), x.end(), 0);
            ga::Random grng(123 + n);
            double cost = qap.evaluate({x.data(), std::size_t(n)});
            ga::Budget b(50000);
            std::uint64_t a0 = cur_allocs();
            qap.improve({x.data(), std::size_t(n)}, cost, ws, grng, b);
            std::uint64_t a1 = cur_allocs();
            assert(a1 == a0);
            double exact = qap.evaluate({x.data(), std::size_t(n)});
            assert(std::abs(cost - exact) <= 1e-8 * (1.0 + std::abs(exact)));
            std::vector<int> chk = x;
            std::sort(chk.begin(), chk.end());
            for (int i = 0; i < n; ++i) assert(chk[i] == i);
        }
    }
    std::cout << "  PASS\n";
}

void test_tsp_sparse_alpha_adversarial() {
    std::cout << "[E] Tsp sparse_alpha_candidates adversarial tests...\n";
    auto check_tsp = [](std::vector<problems::Point> const& pts, bool sparse_alpha, bool expect_valid_bound) {
        problems::TspConfig cfg;
        cfg.alpha_candidates = true;
        cfg.sparse_alpha_candidates = sparse_alpha;
        problems::Tsp tsp(pts, false, cfg);
        assert(tsp.one_tree_bound_valid() == expect_valid_bound);
        int n = int(tsp.size());
        int k = tsp.num_neighbours();
        int ka = tsp.num_alpha_neighbours();
        for (int i = 0; i < n; ++i) {
            std::set<int> seen_n, seen_a;
            for (int q = 0; q < k; ++q) {
                int c = tsp.neighbour_city(i, q);
                assert(c >= 0 && c < n && c != i);
                assert(seen_n.insert(c).second);
            }
            for (int q = 0; q < ka; ++q) {
                int c = tsp.alpha_neighbour_city(i, q);
                assert(c >= 0 && c < n && c != i);
                assert(seen_a.insert(c).second);
            }
        }
    };

    for (int n : {6, 10, 50, 100}) {
        std::mt19937_64 rng(42 + n);
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) pts[i] = {double(rng() % 10000), double(rng() % 10000)};
        check_tsp(pts, true, false);
        check_tsp(pts, false, (n > 21));
    }

    {
        std::vector<problems::Point> pts(40, {5.0, 5.0});
        check_tsp(pts, true, false);
    }
    {
        std::vector<problems::Point> pts(60);
        for (int i = 0; i < 60; ++i) pts[i] = {double(i) * 3.5, 0.0};
        check_tsp(pts, true, false);
    }
    {
        std::vector<problems::Point> pts(80);
        for (int i = 0; i < 40; ++i) pts[i] = {double(i), 0.0};
        for (int i = 40; i < 80; ++i) pts[i] = {1e7 + double(i), 1e-4};
        check_tsp(pts, true, false);
    }
    {
        std::mt19937_64 rng(999);
        std::vector<problems::Point> pts(2100);
        for (int i = 0; i < 2100; ++i) pts[i] = {double(rng() % 100000), double(rng() % 100000)};
        check_tsp(pts, true, false);
    }
    std::cout << "  PASS\n";
}

void test_parallel_island_adversarial() {
    std::cout << "[F] ParallelIslandEngine adversarial tests...\n";
    std::vector<problems::Point> pts(30);
    std::mt19937_64 rng(123);
    for (int i = 0; i < 30; ++i) pts[i] = {double(rng() % 1000), double(rng() % 1000)};
    problems::Tsp tsp(pts);

    for (std::uint64_t w : {0ULL, 1ULL, 3ULL, 50ULL}) {
        ga::ParallelIslandConfig cfg;
        cfg.islands = 4;
        ga::ParallelIslandEngine<problems::Tsp> pie(tsp, 42, cfg);
        ga::Budget b(w);
        pie.run(b);
        assert(pie.has_best());
        assert(std::isfinite(pie.best_score()) && pie.best_score() > 0.0);
    }

    {
        ga::ParallelIslandConfig cfg;
        cfg.islands = 4;
        ga::ParallelIslandEngine<problems::Tsp> pie(tsp, 42, cfg);
        ga::Budget b(ga::Budget::Clock::now() - std::chrono::seconds(1), 0.001);
        pie.run(b);
        assert(pie.has_best());
    }

    {
        bool ok = false;
        try {
            ga::ParallelIslandConfig cfg;
            cfg.migration_seconds = std::numeric_limits<double>::quiet_NaN();
            ga::ParallelIslandEngine<problems::Tsp> pie(tsp, 42, cfg);
        } catch (std::invalid_argument const&) { ok = true; }
        assert(ok);
    }
    std::cout << "  PASS\n";
}

int main() {
    test_powell_adversarial();
    test_covcma_adversarial();
    test_maxsat_adversarial();
    test_qap_adversarial();
    test_tsp_sparse_alpha_adversarial();
    test_parallel_island_adversarial();
    std::cout << "All V8.2 adversarial checks passed.\n";
    return 0;
}
