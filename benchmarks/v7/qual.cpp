#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/moqd.hpp"
#include "ga/surrogate_mo.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// Dedicated V7 qualification harness (Round 1 hardened) covering:
//   1. Constrained optimization: cbo, cbo-nobilog (ablation), clshade, lshade-pen-{1e2,1e4,1e6}, random-feas
//      with independent evaluator call counters, first_feasible_eval, infeasible_min_violation & 0 loop allocs.
//   2. Parallel q-Batch BO: constant-q speedup across (q, threads) pairs, independent atomic call counter,
//      exact evaluated-multiset FNV-1a fingerprint (eval_set_fp), plus sample efficiency & A05 no-diversity ablation.
//   3. Surrogate-Assisted Multi-Objective (SA-MOEA/D): full E01 ablation (sa-moead, sa-moead-rand, sa-moead-p1,
//      moead, random), comparable all-evaluated AND population-final fronts (E02), decomposed timings (F06),
//      direct equal-wall-clock break-even (F05), and 3-objective DTLZ2 (E04).
namespace {

static constexpr double kPi = 3.14159265358979323846;
static constexpr double kTwoPi = 6.2831853071795864769;

static std::uint64_t fnv_mix_u64(std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}
static std::uint64_t fnv_mix_double(std::uint64_t h, double d) noexcept {
    std::uint64_t bits = 0;
    const double clean = (d == 0.0) ? 0.0 : d;
    std::memcpy(&bits, &clean, sizeof(bits));
    return fnv_mix_u64(h, bits);
}

// ============================================================================
// 1. Constrained Engineering & Nonlinear Benchmarks (g_k(x) <= 0 feasible)
// ============================================================================
struct SpringDesign {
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
};

struct PressureVesselDesign { // Continuous relaxation (all 4 variables continuous; opt ~ 5885.3327)
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 4; }
    double lower(std::size_t i) const noexcept { static constexpr double l[4] = {0.0625, 0.0625, 10.0, 10.0}; return l[i]; }
    double upper(std::size_t i) const noexcept { static constexpr double u[4] = {6.1875, 6.1875, 200.0, 200.0}; return u[i]; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const double ts = x[0], th = x[1], R = x[2], L = x[3];
        g[0] = -ts + 0.0193 * R;
        g[1] = -th + 0.00954 * R;
        g[2] = -kPi * R * R * L - (4.0 / 3.0) * kPi * R * R * R + 1296000.0;
        g[3] = L - 240.0;
        return 0.6224 * ts * R * L + 1.7781 * th * R * R + 3.1661 * ts * ts * L + 19.84 * ts * ts * R;
    }
};

struct WeldedBeamDesign {
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 7; }
    double lower(std::size_t i) const noexcept { static constexpr double l[4] = {0.1, 0.1, 0.1, 0.1}; return l[i]; }
    double upper(std::size_t i) const noexcept { static constexpr double u[4] = {2.0, 10.0, 10.0, 2.0}; return u[i]; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        static constexpr double P = 6000.0, L = 14.0, E = 30e6, G = 12e6;
        static constexpr double tau_max = 13600.0, sigma_max = 30000.0, delta_max = 0.25;
        const double h = x[0], l = x[1], t = x[2], b = x[3];
        const double sq2 = 1.4142135623730950488;
        const double tau1 = P / (sq2 * h * l);
        const double M = P * (L + 0.5 * l);
        const double ht = 0.5 * (h + t);
        const double R = std::sqrt(0.25 * l * l + ht * ht);
        const double J = 2.0 * (sq2 * h * l * ((l * l) / 12.0 + ht * ht));
        const double tau2 = (M * R) / J;
        const double tau = std::sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2);
        const double sigma = (6.0 * P * L) / (b * t * t);
        const double delta = (4.0 * P * L * L * L) / (E * t * t * t * b);
        const double Pc = (4.013 * E * std::sqrt((t * t * b * b * b * b * b * b) / 36.0) / (L * L)) *
                          (1.0 - (t / (2.0 * L)) * std::sqrt(E / (4.0 * G)));
        g[0] = tau - tau_max;
        g[1] = sigma - sigma_max;
        g[2] = h - b;
        g[3] = 0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0;
        g[4] = 0.125 - h;
        g[5] = delta - delta_max;
        g[6] = P - Pc;
        return 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l);
    }
};

struct CecG08 {
    std::size_t size() const noexcept { return 2; }
    std::size_t num_constraints() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.001; }
    double upper(std::size_t) const noexcept { return 10.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const double x0 = x[0], x1 = x[1];
        g[0] = x0 * x0 - x1 + 1.0;
        g[1] = 1.0 - x0 + (x1 - 4.0) * (x1 - 4.0);
        const double s0 = std::sin(kTwoPi * x0);
        return -(s0 * s0 * s0 * std::sin(kTwoPi * x1)) / (x0 * x0 * x0 * (x0 + x1));
    }
};

// Independent instrumented evaluator wrapper (G03 + F03): counts real calls & tracks first_feasible_eval & min violation!
template<class ConsProb>
struct CountedConstrained {
    ConsProb const& inner;
    mutable std::uint64_t real_calls = 0;
    mutable std::uint64_t real_feas_calls = 0;
    mutable std::uint64_t first_feas_eval = 0; // 1-based index of first feasible eval, or 0 if none
    mutable double min_viol_seen = std::numeric_limits<double>::infinity();

    explicit CountedConstrained(ConsProb const& p) : inner(p) {}
    std::size_t size() const noexcept { return inner.size(); }
    std::size_t num_constraints() const noexcept { return inner.num_constraints(); }
    double lower(std::size_t i) const noexcept { return inner.lower(i); }
    double upper(std::size_t i) const noexcept { return inner.upper(i); }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        ++real_calls;
        const double f = inner.evaluate_constrained(x, g);
        double sv = 0.0;
        for (std::size_t k = 0; k < g.size; ++k) if (g[k] > 0.0) sv += g[k];
        if (sv < min_viol_seen) min_viol_seen = sv;
        if (sv <= 0.0) {
            ++real_feas_calls;
            if (first_feas_eval == 0) first_feas_eval = real_calls;
        }
        return f;
    }
};

template<class ConsProb>
struct PenalizedAdapter {
    CountedConstrained<ConsProb>& counted;
    double penalty;
    mutable std::vector<double> g_tmp;

    PenalizedAdapter(CountedConstrained<ConsProb>& c, double pen)
        : counted(c), penalty(pen), g_tmp(c.num_constraints(), 0.0) {}
    std::size_t size() const noexcept { return counted.size(); }
    double lower(std::size_t i) const noexcept { return counted.lower(i); }
    double upper(std::size_t i) const noexcept { return counted.upper(i); }
    double evaluate(ga::View<const double> x) const noexcept {
        const double f = counted.evaluate_constrained(x, {g_tmp.data(), g_tmp.size()});
        double sv = 0.0;
        for (double gk : g_tmp) if (gk > 0.0) sv += gk;
        return f + penalty * sv;
    }
};

template<class Prob>
void run_constrained_mode(Prob& prob, std::string const& bm, std::string const& solver,
                          std::uint64_t work, std::uint64_t seed) {
    CountedConstrained<Prob> counted(prob);
    std::vector<double> best_x(prob.size(), 0.0), best_g(prob.num_constraints(), 0.0);
    double best_score = 0.0, sum_viol = 0.0, max_viol = 0.0;
    bool feasible = false;
    std::uint64_t evals = 0, feas_evals = 0, surr_q = 0, loop_allocs = 0;

    ga::Budget budget(work);
    const auto t0 = std::chrono::steady_clock::now();
    if (solver == "cbo" || solver == "cbo-nobilog") {
        ga::constrained::ConstrainedBayesOptConfig cfg;
        cfg.use_bilog_constraints = (solver == "cbo");
        ga::constrained::ConstrainedBayesOpt<CountedConstrained<Prob>> opt(counted, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        ga::copy(opt.best_constraints(), {best_g.data(), best_g.size()});
        best_score = opt.best_score();
        sum_viol = opt.best_violation();
        max_viol = opt.best_max_violation();
        feasible = opt.has_feasible();
        evals = opt.evaluations;
        feas_evals = opt.feasible_evaluations;
        surr_q = opt.surrogate_queries;
    } else if (solver == "clshade") {
        ga::constrained::ConstrainedLShadeConfig cfg;
        cfg.base.init_pop = std::max<std::size_t>(16, 4 * prob.size());
        ga::constrained::ConstrainedLShade<CountedConstrained<Prob>> opt(counted, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        ga::copy(opt.best_constraints(), {best_g.data(), best_g.size()});
        best_score = opt.best_score();
        sum_viol = opt.best_violation();
        max_viol = opt.best_max_violation();
        feasible = opt.has_feasible();
        evals = opt.evaluations;
        feas_evals = opt.feasible_evaluations;
    } else if (solver == "lshade-pen-1e2" || solver == "lshade-pen-1e4" || solver == "lshade-pen-1e6") {
        const double pen = (solver == "lshade-pen-1e2") ? 1e2 : ((solver == "lshade-pen-1e4") ? 1e4 : 1e6);
        PenalizedAdapter<Prob> pa(counted, pen);
        ga::real::LShadeConfig cfg;
        cfg.init_pop = std::max<std::size_t>(16, 4 * prob.size());
        ga::real::LShade<PenalizedAdapter<Prob>> opt(pa, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        best_score = prob.evaluate_constrained({best_x.data(), best_x.size()}, {best_g.data(), best_g.size()});
        const auto m = ga::constrained::compute_metrics(best_score, {best_g.data(), best_g.size()});
        sum_viol = m.sum_viol;
        max_viol = m.max_viol;
        feasible = m.feasible;
        evals = opt.evaluations;
        feas_evals = counted.real_feas_calls;
    } else if (solver == "random-feas") {
        ga::Random rng(seed);
        std::vector<double> xc(prob.size(), 0.0), gc(prob.num_constraints(), 0.0);
        ga::constrained::FeasibleMetrics best_m{};
        bool has_b = false;
        const auto a0 = ga::alloc::current();
        for (std::uint64_t k = 0; k < work; ++k) {
            for (std::size_t d = 0; d < prob.size(); ++d)
                xc[d] = ga::real::safe_lerp(prob.lower(d), prob.upper(d), rng.unit());
            const double f = counted.evaluate_constrained({xc.data(), xc.size()}, {gc.data(), gc.size()});
            const auto m = ga::constrained::compute_metrics(f, {gc.data(), gc.size()});
            if (!has_b || ga::constrained::deb_better<ga::Objective::minimize>(m, best_m)) {
                best_m = m;
                best_x = xc;
                best_g = gc;
                has_b = true;
            }
        }
        loop_allocs = ga::alloc::current() - a0;
        best_score = best_m.obj;
        sum_viol = best_m.sum_viol;
        max_viol = best_m.max_viol;
        feasible = best_m.feasible;
        evals = work;
        feas_evals = counted.real_feas_calls;
    } else {
        throw std::invalid_argument("unknown constrained solver: " + solver);
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::cout << std::setprecision(17)
              << "{\"mode\":\"constrained\",\"benchmark\":\"" << bm << "\",\"solver\":\"" << solver
              << "\",\"work\":" << work << ",\"seed\":" << seed
              << ",\"evaluations\":" << evals << ",\"real_eval_calls\":" << counted.real_calls
              << ",\"feasible_evaluations\":" << feas_evals
              << ",\"first_feasible_eval\":";
    if (counted.first_feas_eval > 0) std::cout << counted.first_feas_eval;
    else std::cout << "null";
    std::cout << ",\"feasible\":" << (feasible ? "true" : "false")
              << ",\"best_score\":" << best_score << ",\"sum_violation\":" << sum_viol
              << ",\"max_violation\":" << max_viol
              << ",\"min_violation_seen\":" << counted.min_viol_seen
              << ",\"surrogate_queries\":" << surr_q
              << ",\"wall_ms\":" << wall_ms << ",\"loop_allocations\":" << loop_allocs << ",\"best_x\":[";
    for (std::size_t i = 0; i < best_x.size(); ++i) { if (i) std::cout << ','; std::cout << best_x[i]; }
    std::cout << "],\"best_g\":[";
    for (std::size_t i = 0; i < best_g.size(); ++i) { if (i) std::cout << ','; std::cout << best_g[i]; }
    std::cout << "]}\n";
}

// ============================================================================
// 2. Continuous Benchmarks for Parallel q-Batch BO
// ============================================================================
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
};

struct CoupledOscillator8Const {
    std::vector<double> obs1, obs2;
    double dt = 0.02;
    int substeps = 20;

    static void sim(const double* p, double dt_s, int sub, int T, double* o1, double* o2) noexcept {
        const double im1 = 1.0 / p[0], im2 = 1.0 / p[1];
        const double k1 = p[2], k2 = p[3], k12 = p[4], c1 = p[5], c2 = p[6], f0 = p[7];
        const double h = dt_s / double(sub);
        double x1 = 1.0, v1 = 0.0, x2 = -0.5, v2 = 0.0, t = 0.0;
        auto acc = [&](double tt, double q1, double dq1, double q2, double dq2, double& a1, double& a2) noexcept {
            const double drv = f0 * std::cos(2.3 * tt);
            a1 = im1 * (drv - (k1 + k12) * q1 + k12 * q2 - c1 * dq1);
            a2 = im2 * (k12 * q1 - (k2 + k12) * q2 - c2 * dq2);
        };
        for (int s = 0; s < T; ++s) {
            o1[s] = x1; o2[s] = x2;
            for (int k = 0; k < sub; ++k) {
                double a11, a21, a12, a22, a13, a23, a14, a24;
                acc(t, x1, v1, x2, v2, a11, a21);
                acc(t + 0.5 * h, x1 + 0.5 * h * v1, v1 + 0.5 * h * a11, x2 + 0.5 * h * v2, v2 + 0.5 * h * a21, a12, a22);
                acc(t + 0.5 * h, x1 + 0.5 * h * (v1 + 0.5 * h * a11), v1 + 0.5 * h * a12, x2 + 0.5 * h * (v2 + 0.5 * h * a21), v2 + 0.5 * h * a22, a13, a23);
                acc(t + h, x1 + h * (v1 + 0.5 * h * a12), v1 + h * a13, x2 + h * (v2 + 0.5 * h * a22), v2 + h * a23, a14, a24);
                x1 += (h / 6.0) * (v1 + 2.0 * (v1 + 0.5 * h * a11) + 2.0 * (v1 + 0.5 * h * a12) + (v1 + h * a13));
                v1 += (h / 6.0) * (a11 + 2.0 * a12 + 2.0 * a13 + a14);
                x2 += (h / 6.0) * (v2 + 2.0 * (v2 + 0.5 * h * a21) + 2.0 * (v2 + 0.5 * h * a22) + (v2 + h * a23));
                v2 += (h / 6.0) * (a21 + 2.0 * a22 + 2.0 * a23 + a24);
                t += h;
            }
        }
    }
    CoupledOscillator8Const() : obs1(80, 0.0), obs2(80, 0.0) {
        const double truth[8] = {1.35, 0.85, 14.5, 9.2, 4.8, 0.42, 0.28, 2.10};
        sim(truth, dt, substeps, 80, obs1.data(), obs2.data());
    }
    std::size_t size() const noexcept { return 8; }
    double lower(std::size_t i) const noexcept { static constexpr double l[8] = {0.5, 0.5, 2.0, 2.0, 0.5, 0.05, 0.05, 0.2}; return l[i]; }
    double upper(std::size_t i) const noexcept { static constexpr double u[8] = {3.0, 3.0, 25.0, 25.0, 12.0, 2.0, 2.0, 5.0}; return u[i]; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s1[80], s2[80];
        sim(x.data, dt, substeps, 80, s1, s2);
        double mse = 0.0;
        for (int s = 0; s < 80; ++s) {
            const double e1 = s1[s] - obs1[s], e2 = s2[s] - obs2[s];
            mse += e1 * e1 + e2 * e2;
        }
        return mse / 160.0;
    }
};

struct Ackley10 {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s2 = 0.0, sc = 0.0;
        for (std::size_t i = 0; i < x.size; ++i) { s2 += x[i] * x[i]; sc += std::cos(kTwoPi * x[i]); }
        const double inv = 1.0 / double(x.size);
        return -20.0 * std::exp(-0.2 * std::sqrt(s2 * inv)) - std::exp(sc * inv) + 20.0 + std::exp(1.0);
    }
};

struct Rosenbrock10 {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -3.0; }
    double upper(std::size_t) const noexcept { return 3.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < x.size; ++i) {
            const double t1 = x[i + 1] - x[i] * x[i], t2 = 1.0 - x[i];
            s += 100.0 * t1 * t1 + t2 * t2;
        }
        return s;
    }
};

// Instrumented thread-safe Hartmann6 recording exact real_eval_calls & preallocated evaluated-point multiset (G02 + G03)
struct TimedHartmann6 {
    Hartmann6 base;
    double cost_ms;
    std::size_t capacity;
    mutable std::atomic<std::uint64_t> real_calls{0};
    mutable std::vector<std::array<double, 7>> records;

    TimedHartmann6(double cms, std::size_t cap) : cost_ms(cms), capacity(cap), records(cap) {}
    std::size_t size() const noexcept { return base.size(); }
    double lower(std::size_t i) const noexcept { return base.lower(i); }
    double upper(std::size_t i) const noexcept { return base.upper(i); }
    double evaluate(ga::View<const double> x) const noexcept {
        const auto t0 = std::chrono::steady_clock::now();
        const double sc = base.evaluate(x);
        const std::uint64_t idx = real_calls.fetch_add(1, std::memory_order_relaxed);
        if (idx < capacity) {
            std::array<double, 7> rec{};
            for (std::size_t d = 0; d < 6; ++d) rec[d] = x[d];
            rec[6] = sc;
            records[idx] = rec;
        }
        const auto target = t0 + std::chrono::microseconds(static_cast<long long>(cost_ms * 1000.0));
        while (std::chrono::steady_clock::now() < target) {}
        return sc;
    }
    std::uint64_t eval_set_fingerprint() const {
        const std::size_t cnt = std::min<std::size_t>(capacity, static_cast<std::size_t>(real_calls.load()));
        std::vector<std::array<double, 7>> sorted(records.begin(), records.begin() + cnt);
        std::sort(sorted.begin(), sorted.end());
        std::uint64_t h = 14695981039346656037ULL;
        for (auto const& r : sorted) for (double v : r) h = fnv_mix_double(h, v);
        return h;
    }
};

template<class Prob>
struct CountedContinuous {
    Prob const& inner;
    mutable std::uint64_t real_calls = 0;
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t i) const noexcept { return inner.lower(i); }
    double upper(std::size_t i) const noexcept { return inner.upper(i); }
    double evaluate(ga::View<const double> x) const noexcept {
        ++real_calls;
        return inner.evaluate(x);
    }
};

template<class Prob>
void run_batch_eff_mode(Prob const& prob, std::string const& bm, std::size_t q, bool div_pen,
                        std::uint64_t evals, std::uint64_t seed) {
    CountedContinuous<Prob> counted{prob, 0};
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.diversity_penalization = div_pen;
    ga::surrogate::BatchBayesOpt<const CountedContinuous<Prob>> opt(counted, seed, cfg);
    ga::Budget budget(evals);
    const auto a0 = ga::alloc::current();
    const auto t0 = std::chrono::steady_clock::now();
    opt.run(budget);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::uint64_t loop_allocs = ga::alloc::current() - a0;

    std::cout << std::setprecision(17)
              << "{\"mode\":\"batch-eff\",\"benchmark\":\"" << bm << "\",\"q\":" << q
              << ",\"diversity_penalization\":" << (div_pen ? "true" : "false")
              << ",\"evals\":" << evals << ",\"seed\":" << seed
              << ",\"evaluations\":" << opt.evaluations << ",\"real_eval_calls\":" << counted.real_calls
              << ",\"eval_attempts\":" << opt.eval_attempts
              << ",\"batches_completed\":" << opt.batches_completed
              << ",\"surrogate_queries\":" << opt.surrogate_queries << ",\"wall_ms\":" << wall_ms
              << ",\"loop_allocations\":" << loop_allocs << ",\"best_score\":" << opt.best_score()
              << ",\"best_x\":[";
    for (std::size_t i = 0; i < prob.size(); ++i) { if (i) std::cout << ','; std::cout << opt.best()[i]; }
    std::cout << "]}\n";
}

// ============================================================================
// 3. Multi-Objective Benchmarks (2-obj ZDT1-3/DTLZ2 + 3-obj DTLZ2) for SA-MOEA/D
// ============================================================================
struct MoProblem {
    std::string name;
    std::size_t m_obj = 2;
    double cost_us = 0.0;
    std::size_t record_cap = 0;
    bool timed_mode = false;
    std::chrono::steady_clock::time_point deadline_tp{};
    mutable std::uint64_t real_calls = 0;
    mutable std::uint64_t started_before_deadline = 0, started_after_deadline = 0;
    mutable std::uint64_t completed_before_deadline = 0, completed_after_deadline = 0;
    mutable bool recording_truncated = false;
    mutable double eval_ms_accum = 0.0;
    mutable std::vector<double> rec_x, rec_f;
    mutable std::vector<std::uint8_t> rec_admissible;
    mutable std::size_t rec_cnt = 0;

    using Gene = double;
    std::size_t size() const noexcept { return 10; }
    std::size_t num_objectives() const noexcept { return m_obj; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const {
        for (std::size_t i = 0; i < x.size; ++i) x[i] = rng.unit();
    }
    void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
        const auto t0 = std::chrono::steady_clock::now();
        ++real_calls;
        if (timed_mode) {
            if (t0 < deadline_tp) ++started_before_deadline;
            else ++started_after_deadline;
        }
        if (name == "zdt1") {
            double s = 0.0; for (std::size_t i = 1; i < x.size; ++i) s += x[i];
            const double g = 1.0 + 9.0 * s / double(x.size - 1);
            f[0] = x[0];
            f[1] = g * (1.0 - std::sqrt(std::max(0.0, x[0] / g)));
        } else if (name == "zdt2") {
            double s = 0.0; for (std::size_t i = 1; i < x.size; ++i) s += x[i];
            const double g = 1.0 + 9.0 * s / double(x.size - 1);
            const double r = x[0] / g;
            f[0] = x[0];
            f[1] = g * (1.0 - r * r);
        } else if (name == "zdt3") {
            double s = 0.0; for (std::size_t i = 1; i < x.size; ++i) s += x[i];
            const double g = 1.0 + 9.0 * s / double(x.size - 1);
            const double r = x[0] / g;
            f[0] = x[0];
            f[1] = g * (1.0 - std::sqrt(std::max(0.0, r)) - r * std::sin(10.0 * kPi * x[0]));
        } else if (name == "dtlz2") {
            double g = 0.0;
            for (std::size_t i = 1; i < x.size; ++i) { const double d = x[i] - 0.5; g += d * d; }
            const double th = 0.5 * kPi * x[0];
            f[0] = (1.0 + g) * std::cos(th);
            f[1] = (1.0 + g) * std::sin(th);
        } else { // dtlz2_3obj (10D, 3 objectives)
            double g = 0.0;
            for (std::size_t i = 2; i < x.size; ++i) { const double d = x[i] - 0.5; g += d * d; }
            const double th0 = 0.5 * kPi * x[0], th1 = 0.5 * kPi * x[1];
            f[0] = (1.0 + g) * std::cos(th0) * std::cos(th1);
            f[1] = (1.0 + g) * std::cos(th0) * std::sin(th1);
            f[2] = (1.0 + g) * std::sin(th0);
        }
        if (cost_us > 0.0) {
            const auto target = t0 + std::chrono::nanoseconds(static_cast<long long>(cost_us * 1000.0));
            while (std::chrono::steady_clock::now() < target) {}
        }
        const auto t1 = std::chrono::steady_clock::now();
        bool adm = true;
        if (timed_mode) {
            adm = (t0 < deadline_tp && t1 < deadline_tp);
            if (adm) ++completed_before_deadline;
            else ++completed_after_deadline;
        }
        if (rec_cnt < record_cap) {
            for (std::size_t d = 0; d < x.size; ++d) rec_x[rec_cnt * x.size + d] = x[d];
            for (std::size_t j = 0; j < m_obj; ++j) rec_f[rec_cnt * m_obj + j] = f[j];
            rec_admissible[rec_cnt] = adm ? 1 : 0;
            ++rec_cnt;
        } else {
            recording_truncated = true;
        }
        eval_ms_accum += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const {
        ga::real::sbx_crossover(a, b, out, 0.0, 1.0, 15.0, rng);
    }
    void mutate(ga::View<double> x, ga::Random& rng) const {
        ga::real::polynomial_mutation(x, 0.0, 1.0, 1.0 / double(x.size), 20.0, rng);
    }
};

static std::vector<std::size_t> nondominated_indices(const double* f_flat, std::size_t cnt, std::size_t m) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < cnt; ++i) {
        bool dom = false;
        const double* fi = f_flat + i * m;
        for (std::size_t j = 0; j < cnt; ++j) {
            if (i == j) continue;
            const double* fj = f_flat + j * m;
            bool all_le = true, any_lt = false;
            for (std::size_t k = 0; k < m; ++k) {
                if (fj[k] > fi[k]) { all_le = false; break; }
                if (fj[k] < fi[k]) any_lt = true;
            }
            if (all_le && any_lt) { dom = true; break; }
        }
        if (!dom) out.push_back(i);
    }
    return out;
}

static void emit_front_json(std::ostream& os, const std::vector<std::vector<double>>& xs,
                            const std::vector<std::vector<double>>& fs) {
    os << "[";
    for (std::size_t i = 0; i < xs.size(); ++i) {
        if (i) os << ',';
        os << '[';
        for (std::size_t d = 0; d < xs[i].size(); ++d) { if (d) os << ','; os << xs[i][d]; }
        os << ']';
    }
    os << "],\"f\":[";
    for (std::size_t i = 0; i < fs.size(); ++i) {
        if (i) os << ',';
        os << '[';
        for (std::size_t j = 0; j < fs[i].size(); ++j) { if (j) os << ','; os << fs[i][j]; }
        os << ']';
    }
    os << "]";
}

void run_samo_mode(std::string const& bm, std::string const& solver, std::uint64_t evals,
                   double cost_us, double seconds, bool timed, std::uint64_t seed) {
    if (bm != "zdt1" && bm != "zdt2" && bm != "zdt3" && bm != "dtlz2" && bm != "dtlz2_3obj")
        throw std::invalid_argument("unknown MO benchmark: " + bm);
    const std::size_t m_obj = (bm == "dtlz2_3obj") ? 3 : 2;
    const std::size_t rec_cap = timed ? std::size_t(50000) : static_cast<std::size_t>(evals);
    MoProblem prob{bm, m_obj, cost_us, rec_cap, timed, std::chrono::steady_clock::time_point{},
                   0, 0, 0, 0, 0, false, 0.0,
                   std::vector<double>(ga::surrogate::detail::checked_mul(rec_cap, std::size_t(10)), 0.0),
                   std::vector<double>(ga::surrogate::detail::checked_mul(rec_cap, m_obj), 0.0),
                   std::vector<std::uint8_t>(rec_cap, 0), 0};
    auto set_deadline = [&](std::chrono::steady_clock::time_point t_b) {
        if (timed) {
            prob.deadline_tp = t_b + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(seconds));
        }
    };

    std::vector<std::vector<double>> pop_x, pop_f;
    std::uint64_t done_evals = 0, surr_q = 0, loop_allocs = 0;
    double build_ms = 0.0, search_ms = 0.0, front_ms = 0.0;
    const auto t_start = std::chrono::steady_clock::now();

    if (solver == "sa-moead" || solver == "sa-moead-rand" || solver == "sa-moead-p1") {
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 24; cfg.neighborhood = 6;
        cfg.pre_candidates = (solver == "sa-moead-p1") ? 1 : 24;
        cfg.use_surrogate_screening = (solver == "sa-moead");
        ga::surrogate::SurrogateMoeaD<MoProblem> opt(prob, seed, cfg);
        const auto t_b = std::chrono::steady_clock::now();
        build_ms = std::chrono::duration<double, std::milli>(t_b - t_start).count();
        set_deadline(t_b);
        ga::Budget b = timed ? ga::Budget(t_b, seconds) : ga::Budget(evals);
        const auto a0 = ga::alloc::current();
        opt.run(b);
        loop_allocs = ga::alloc::current() - a0;
        const auto t_s = std::chrono::steady_clock::now();
        search_ms = std::chrono::duration<double, std::milli>(t_s - t_b).count();
        done_evals = opt.evaluations;
        surr_q = opt.surrogate_queries;
        const auto pf = opt.pareto_indices();
        for (std::size_t idx : pf) {
            const auto xv = opt.individual(idx);
            const auto fv = opt.objectives(idx);
            pop_x.emplace_back(xv.data, xv.data + xv.size);
            pop_f.emplace_back(fv.data, fv.data + fv.size);
        }
        front_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s).count();
    } else if (solver == "moead") {
        ga::MoeadConfig cfg;
        cfg.subproblems = 24; cfg.neighborhood = 6;
        ga::MoeaD<MoProblem> opt(prob, seed, cfg);
        const auto t_b = std::chrono::steady_clock::now();
        build_ms = std::chrono::duration<double, std::milli>(t_b - t_start).count();
        set_deadline(t_b);
        ga::Budget b = timed ? ga::Budget(t_b, seconds) : ga::Budget(evals);
        const auto a0 = ga::alloc::current();
        opt.run(b);
        loop_allocs = ga::alloc::current() - a0;
        const auto t_s = std::chrono::steady_clock::now();
        search_ms = std::chrono::duration<double, std::milli>(t_s - t_b).count();
        done_evals = opt.evaluations;
        const std::size_t pop = opt.population_size();
        std::vector<double> tmp_f(pop * m_obj, 0.0);
        for (std::size_t i = 0; i < pop; ++i) {
            const auto fi = opt.member_objectives(i);
            for (std::size_t j = 0; j < m_obj; ++j) tmp_f[i * m_obj + j] = fi[j];
        }
        for (std::size_t idx : nondominated_indices(tmp_f.data(), pop, m_obj)) {
            const auto xv = opt.member(idx);
            const auto fv = opt.member_objectives(idx);
            pop_x.emplace_back(xv.data, xv.data + xv.size);
            pop_f.emplace_back(fv.data, fv.data + fv.size);
        }
        front_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s).count();
    } else if (solver == "random") {
        if (timed)
            throw std::invalid_argument("samo-timed does not support solver=random");
        if (evals == 0 || evals > 1000000ULL)
            throw std::invalid_argument("random MO evals out of supported range [1, 1000000]");
        ga::Random rng(seed);
        std::vector<double> xtmp(10, 0.0), ftmp(m_obj, 0.0);
        const auto t_b = std::chrono::steady_clock::now();
        build_ms = std::chrono::duration<double, std::milli>(t_b - t_start).count();
        const auto a0 = ga::alloc::current();
        for (std::uint64_t k = 0; k < evals; ++k) {
            for (std::size_t d = 0; d < 10; ++d) xtmp[d] = rng.unit();
            prob.evaluate_multi({xtmp.data(), 10}, {ftmp.data(), m_obj});
        }
        loop_allocs = ga::alloc::current() - a0;
        const auto t_s = std::chrono::steady_clock::now();
        search_ms = std::chrono::duration<double, std::milli>(t_s - t_b).count();
        done_evals = evals;
        for (std::size_t idx : nondominated_indices(prob.rec_f.data(), prob.rec_cnt, m_obj)) {
            pop_x.emplace_back(prob.rec_x.data() + idx * 10, prob.rec_x.data() + (idx + 1) * 10);
            pop_f.emplace_back(prob.rec_f.data() + idx * m_obj, prob.rec_f.data() + (idx + 1) * m_obj);
        }
        front_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s).count();
    } else {
        throw std::invalid_argument("unknown MO solver: " + solver);
    }

    // Extract comparable all-evaluated nondominated front (post-return, E02) AND strictly deadline-admissible front (R2-A03)
    const auto t_all = std::chrono::steady_clock::now();
    std::vector<std::vector<double>> all_x, all_f, adm_x, adm_f;
    for (std::size_t idx : nondominated_indices(prob.rec_f.data(), prob.rec_cnt, m_obj)) {
        all_x.emplace_back(prob.rec_x.data() + idx * 10, prob.rec_x.data() + (idx + 1) * 10);
        all_f.emplace_back(prob.rec_f.data() + idx * m_obj, prob.rec_f.data() + (idx + 1) * m_obj);
    }
    if (timed) {
        std::vector<std::size_t> adm_map;
        std::vector<double> adm_f_flat;
        adm_map.reserve(prob.rec_cnt);
        adm_f_flat.reserve(prob.rec_cnt * m_obj);
        for (std::size_t idx = 0; idx < prob.rec_cnt; ++idx) {
            if (!prob.rec_admissible[idx]) continue;
            adm_map.push_back(idx);
            for (std::size_t j = 0; j < m_obj; ++j) adm_f_flat.push_back(prob.rec_f[idx * m_obj + j]);
        }
        for (std::size_t local_i : nondominated_indices(adm_f_flat.data(), adm_map.size(), m_obj)) {
            const std::size_t orig = adm_map[local_i];
            adm_x.emplace_back(prob.rec_x.data() + orig * 10, prob.rec_x.data() + (orig + 1) * 10);
            adm_f.emplace_back(prob.rec_f.data() + orig * m_obj, prob.rec_f.data() + (orig + 1) * m_obj);
        }
    }
    front_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count();
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    const double overshoot_ms = timed ? std::max(0.0, search_ms - seconds * 1000.0) : 0.0;

    std::cout << std::setprecision(17)
              << "{\"mode\":\"" << (timed ? "samo-timed" : "samo") << "\",\"benchmark\":\"" << bm
              << "\",\"m_obj\":" << m_obj << ",\"solver\":\"" << solver
              << "\",\"evals\":" << evals << ",\"cost_us\":" << cost_us << ",\"seconds\":" << seconds
              << ",\"seed\":" << seed << ",\"evaluations\":" << done_evals
              << ",\"real_eval_calls\":" << prob.real_calls
              << ",\"recorded_evaluations\":" << prob.rec_cnt
              << ",\"recording_capacity\":" << prob.record_cap
              << ",\"recording_truncated\":" << (prob.recording_truncated ? "true" : "false")
              << ",\"surrogate_queries\":" << surr_q
              << ",\"build_ms\":" << build_ms << ",\"search_ms\":" << search_ms
              << ",\"eval_ms\":" << prob.eval_ms_accum << ",\"front_extract_ms\":" << front_ms
              << ",\"wall_ms\":" << wall_ms << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"loop_allocations\":" << loop_allocs;
    if (timed) {
        std::cout << ",\"started_before_deadline\":" << prob.started_before_deadline
                  << ",\"started_after_deadline\":" << prob.started_after_deadline
                  << ",\"completed_before_deadline\":" << prob.completed_before_deadline
                  << ",\"completed_after_deadline\":" << prob.completed_after_deadline
                  << ",\"admissible_pareto\":{\"x\":";
        emit_front_json(std::cout, adm_x, adm_f);
        std::cout << "}";
    }
    std::cout << ",\"pareto_x\":[";
    for (std::size_t i = 0; i < pop_x.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        for (std::size_t d = 0; d < pop_x[i].size(); ++d) { if (d) std::cout << ','; std::cout << pop_x[i][d]; }
        std::cout << ']';
    }
    std::cout << "],\"pareto_f\":[";
    for (std::size_t i = 0; i < pop_f.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        for (std::size_t j = 0; j < pop_f[i].size(); ++j) { if (j) std::cout << ','; std::cout << pop_f[i][j]; }
        std::cout << ']';
    }
    std::cout << "],\"all_pareto\":{\"x\":";
    emit_front_json(std::cout, all_x, all_f);
    std::cout << "}}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mode, benchmark = "spring", solver = "cbo";
        std::uint64_t work = 120, seed = 1, evals = 120;
        std::size_t q = 4, threads = 4;
        double cost_ms = 6.0, cost_us = 0.0, seconds = 0.1;
        bool div_pen = true;

        for (int i = 1; i < argc; ++i) {
            std::string k = argv[i];
            auto val = [&]() { if (++i == argc) throw std::invalid_argument("missing value for " + k); return std::string(argv[i]); };
            if (k == "--mode") mode = val();
            else if (k == "--benchmark") benchmark = val();
            else if (k == "--solver") solver = val();
            else if (k == "--work") work = std::stoull(val());
            else if (k == "--evals") evals = std::stoull(val());
            else if (k == "--seed") seed = std::stoull(val());
            else if (k == "--q") q = std::stoull(val());
            else if (k == "--threads") threads = std::stoull(val());
            else if (k == "--cost-ms") cost_ms = std::stod(val());
            else if (k == "--cost-us") cost_us = std::stod(val());
            else if (k == "--seconds") seconds = std::stod(val());
            else if (k == "--no-div") div_pen = false;
            else throw std::invalid_argument("unknown arg: " + k);
        }

        if (work > 10000000ULL || evals == 0 || evals > 1000000ULL || q == 0 || q > 256 ||
            !std::isfinite(cost_ms) || cost_ms < 0.0 || cost_ms > 60000.0 ||
            !std::isfinite(cost_us) || cost_us < 0.0 || cost_us > 1e7 ||
            !std::isfinite(seconds) || seconds < 0.0 || seconds > 60.0)
            throw std::invalid_argument("parameter out of supported qualification range");

        if (mode == "constrained") {
            if (benchmark == "spring") { SpringDesign p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else if (benchmark == "vessel") { PressureVesselDesign p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else if (benchmark == "beam") { WeldedBeamDesign p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else if (benchmark == "g08") { CecG08 p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else throw std::invalid_argument("unknown constrained benchmark: " + benchmark);
        } else if (mode == "batch-speedup") {
            TimedHartmann6 prob(cost_ms, static_cast<std::size_t>(evals));
            ga::surrogate::BatchBayesOptConfig cfg;
            cfg.batch_size = q;
            ga::surrogate::BatchBayesOpt<const TimedHartmann6> opt(prob, seed, cfg);
            ga::Budget budget(evals);
            const auto a0 = ga::alloc::current();
            const auto t0 = std::chrono::steady_clock::now();
            opt.run_parallel(budget, threads);
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::uint64_t loop_allocs = ga::alloc::current() - a0;
            const std::uint64_t set_fp = prob.eval_set_fingerprint();
            std::cout << std::setprecision(17)
                      << "{\"mode\":\"batch-speedup\",\"q\":" << q << ",\"threads\":" << threads
                      << ",\"evals\":" << evals << ",\"cost_ms\":" << cost_ms << ",\"seed\":" << seed
                      << ",\"evaluations\":" << opt.evaluations
                      << ",\"real_eval_calls\":" << prob.real_calls.load()
                      << ",\"eval_attempts\":" << opt.eval_attempts
                      << ",\"batches_completed\":" << opt.batches_completed
                      << ",\"surrogate_queries\":" << opt.surrogate_queries
                      << ",\"eval_set_fp\":" << set_fp
                      << ",\"wall_ms\":" << wall_ms
                      << ",\"loop_allocations\":" << loop_allocs << ",\"best_score\":" << opt.best_score()
                      << ",\"best_x\":[";
            for (std::size_t i = 0; i < prob.size(); ++i) { if (i) std::cout << ','; std::cout << opt.best()[i]; }
            std::cout << "]}\n";
        } else if (mode == "batch-eff") {
            if (benchmark == "hartmann6") { Hartmann6 p; run_batch_eff_mode(p, benchmark, q, div_pen, evals, seed); }
            else if (benchmark == "oscillator8") { CoupledOscillator8Const p; run_batch_eff_mode(p, benchmark, q, div_pen, evals, seed); }
            else if (benchmark == "ackley10") { Ackley10 p; run_batch_eff_mode(p, benchmark, q, div_pen, evals, seed); }
            else if (benchmark == "rosenbrock10") { Rosenbrock10 p; run_batch_eff_mode(p, benchmark, q, div_pen, evals, seed); }
            else throw std::invalid_argument("unknown batch-eff benchmark: " + benchmark);
        } else if (mode == "samo") {
            run_samo_mode(benchmark, solver, evals, 0.0, 0.0, false, seed);
        } else if (mode == "samo-timed") {
            run_samo_mode(benchmark, solver, evals, cost_us, seconds, true, seed);
        } else {
            throw std::invalid_argument("unknown mode: " + mode);
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
