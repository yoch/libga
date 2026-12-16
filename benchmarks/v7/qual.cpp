#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/moqd.hpp"
#include "ga/surrogate_mo.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// Dedicated V7 qualification harness covering:
//   1. Constrained optimization (ConstrainedBayesOpt vs ConstrainedLShade vs static-penalty LShade)
//   2. Parallel q-Batch Bayesian Optimization (wall-clock speedup + bit-exact threads=1 vs threads=q parity + sample efficiency)
//   3. Surrogate-Assisted Multi-Objective Optimization (SurrogateMoeaD vs MoeaD vs Random on ZDT1/ZDT2/ZDT3/DTLZ2)
namespace {

static constexpr double kPi = 3.14159265358979323846;
static constexpr double kTwoPi = 6.2831853071795864769;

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

struct PressureVesselDesign {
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

template<class ConsProb>
struct PenalizedAdapter {
    ConsProb const& inner;
    double penalty;
    mutable std::vector<double> g_tmp;
    mutable std::uint64_t feasible_calls = 0;

    PenalizedAdapter(ConsProb const& p, double pen = 1e4) : inner(p), penalty(pen), g_tmp(p.num_constraints(), 0.0) {}
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t i) const noexcept { return inner.lower(i); }
    double upper(std::size_t i) const noexcept { return inner.upper(i); }
    double evaluate(ga::View<const double> x) const noexcept {
        const double f = inner.evaluate_constrained(x, {g_tmp.data(), g_tmp.size()});
        double sv = 0.0;
        for (double gk : g_tmp) if (gk > 0.0) sv += gk;
        if (sv <= 0.0) ++feasible_calls;
        return f + penalty * sv;
    }
};

template<class Prob>
void run_constrained_mode(Prob& prob, std::string const& bm, std::string const& solver,
                          std::uint64_t work, std::uint64_t seed) {
    std::vector<double> best_x(prob.size(), 0.0), best_g(prob.num_constraints(), 0.0);
    double best_score = 0.0, sum_viol = 0.0, max_viol = 0.0;
    bool feasible = false;
    std::uint64_t evals = 0, feas_evals = 0, surr_q = 0, loop_allocs = 0;

    ga::Budget budget(work);
    const auto t0 = std::chrono::steady_clock::now();
    if (solver == "cbo") {
        ga::constrained::ConstrainedBayesOpt<Prob> opt(prob, seed);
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
        ga::constrained::ConstrainedLShade<Prob> opt(prob, seed, cfg);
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
    } else if (solver == "lshade-pen") {
        PenalizedAdapter<Prob> pa(prob, 1e4);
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
        feas_evals = pa.feasible_calls;
    } else {
        throw std::invalid_argument("unknown constrained solver: " + solver);
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::cout << std::setprecision(17)
              << "{\"mode\":\"constrained\",\"benchmark\":\"" << bm << "\",\"solver\":\"" << solver
              << "\",\"work\":" << work << ",\"seed\":" << seed
              << ",\"evaluations\":" << evals << ",\"feasible_evaluations\":" << feas_evals
              << ",\"feasible\":" << (feasible ? "true" : "false")
              << ",\"best_score\":" << best_score << ",\"sum_violation\":" << sum_viol
              << ",\"max_violation\":" << max_viol << ",\"surrogate_queries\":" << surr_q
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

struct TimedHartmann6 {
    Hartmann6 base;
    double cost_ms;
    std::size_t size() const noexcept { return base.size(); }
    double lower(std::size_t i) const noexcept { return base.lower(i); }
    double upper(std::size_t i) const noexcept { return base.upper(i); }
    double evaluate(ga::View<const double> x) const noexcept {
        const auto t0 = std::chrono::steady_clock::now();
        const double sc = base.evaluate(x);
        const auto target = t0 + std::chrono::microseconds(static_cast<long long>(cost_ms * 1000.0));
        while (std::chrono::steady_clock::now() < target) {}
        return sc;
    }
};

template<class Prob>
void run_batch_eff_mode(Prob const& prob, std::string const& bm, std::size_t q, std::uint64_t evals, std::uint64_t seed) {
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    ga::surrogate::BatchBayesOpt<const Prob> opt(prob, seed, cfg);
    ga::Budget budget(evals);
    const auto a0 = ga::alloc::current();
    const auto t0 = std::chrono::steady_clock::now();
    opt.run(budget);
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::uint64_t loop_allocs = ga::alloc::current() - a0;

    std::cout << std::setprecision(17)
              << "{\"mode\":\"batch-eff\",\"benchmark\":\"" << bm << "\",\"q\":" << q
              << ",\"evals\":" << evals << ",\"seed\":" << seed
              << ",\"evaluations\":" << opt.evaluations << ",\"batches_completed\":" << opt.batches_completed
              << ",\"surrogate_queries\":" << opt.surrogate_queries << ",\"wall_ms\":" << wall_ms
              << ",\"loop_allocations\":" << loop_allocs << ",\"best_score\":" << opt.best_score()
              << ",\"best_x\":[";
    for (std::size_t i = 0; i < prob.size(); ++i) { if (i) std::cout << ','; std::cout << opt.best()[i]; }
    std::cout << "]}\n";
}

// ============================================================================
// 3. Multi-Objective Benchmarks (10D, 2 Objectives) for SA-MOEA/D
// ============================================================================
struct MoProblem {
    std::string name;
    using Gene = double;
    std::size_t size() const noexcept { return 10; }
    std::size_t num_objectives() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const {
        for (std::size_t i = 0; i < x.size; ++i) x[i] = rng.unit();
    }
    void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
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
        } else { // dtlz2 (2-objective 10D)
            double g = 0.0;
            for (std::size_t i = 1; i < x.size; ++i) { const double d = x[i] - 0.5; g += d * d; }
            const double th = 0.5 * kPi * x[0];
            f[0] = (1.0 + g) * std::cos(th);
            f[1] = (1.0 + g) * std::sin(th);
        }
    }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const {
        ga::real::sbx_crossover(a, b, out, 0.0, 1.0, 15.0, rng);
    }
    void mutate(ga::View<double> x, ga::Random& rng) const {
        ga::real::polynomial_mutation(x, 0.0, 1.0, 1.0 / double(x.size), 20.0, rng);
    }
};

void run_samo_mode(std::string const& bm, std::string const& solver, std::uint64_t evals, std::uint64_t seed) {
    if (bm != "zdt1" && bm != "zdt2" && bm != "zdt3" && bm != "dtlz2")
        throw std::invalid_argument("unknown MO benchmark: " + bm);
    MoProblem prob{bm};
    std::vector<std::vector<double>> all_x;
    std::vector<std::array<double, 2>> all_f;
    std::uint64_t done_evals = 0, surr_q = 0, loop_allocs = 0;
    const auto t0 = std::chrono::steady_clock::now();

    if (solver == "sa-moead") {
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 24; cfg.neighborhood = 6; cfg.pre_candidates = 24;
        ga::surrogate::SurrogateMoeaD<MoProblem> opt(prob, seed, cfg);
        ga::Budget b(evals);
        const auto a0 = ga::alloc::current();
        opt.run(b);
        loop_allocs = ga::alloc::current() - a0;
        done_evals = opt.evaluations;
        surr_q = opt.surrogate_queries;
        const auto pf = opt.pareto_indices();
        for (std::size_t idx : pf) {
            const auto xv = opt.individual(idx);
            const auto fv = opt.objectives(idx);
            all_x.emplace_back(xv.data, xv.data + xv.size);
            all_f.push_back({fv[0], fv[1]});
        }
    } else if (solver == "moead") {
        ga::MoeadConfig cfg;
        cfg.subproblems = 24; cfg.neighborhood = 6;
        ga::MoeaD<MoProblem> opt(prob, seed, cfg);
        ga::Budget b(evals);
        const auto a0 = ga::alloc::current();
        opt.run(b);
        loop_allocs = ga::alloc::current() - a0;
        done_evals = opt.evaluations;
        const std::size_t pop = opt.population_size();
        for (std::size_t i = 0; i < pop; ++i) {
            bool dom = false;
            const auto fi = opt.member_objectives(i);
            for (std::size_t j = 0; j < pop; ++j) {
                if (i == j) continue;
                const auto fj = opt.member_objectives(j);
                if (fj[0] <= fi[0] && fj[1] <= fi[1] && (fj[0] < fi[0] || fj[1] < fi[1])) { dom = true; break; }
            }
            if (!dom) {
                const auto xv = opt.member(i);
                all_x.emplace_back(xv.data, xv.data + xv.size);
                all_f.push_back({fi[0], fi[1]});
            }
        }
    } else if (solver == "random") {
        if (evals == 0 || evals > 1000000ULL)
            throw std::invalid_argument("random MO evals out of supported range [1, 1000000]");
        const std::size_t n_ev = static_cast<std::size_t>(evals);
        const std::size_t rx_len = ga::surrogate::detail::checked_mul(n_ev, prob.size());
        const std::size_t rf_len = ga::surrogate::detail::checked_mul(n_ev, std::size_t(2));
        ga::Random rng(seed);
        std::vector<double> rx(rx_len, 0.0), rf(rf_len, 0.0);
        const auto a0 = ga::alloc::current();
        for (std::uint64_t k = 0; k < evals; ++k) {
            double* xk = rx.data() + k * prob.size();
            for (std::size_t d = 0; d < prob.size(); ++d) xk[d] = rng.unit();
            prob.evaluate_multi({xk, prob.size()}, {rf.data() + k * 2, 2});
        }
        loop_allocs = ga::alloc::current() - a0;
        done_evals = evals;
        for (std::uint64_t i = 0; i < evals; ++i) {
            bool dom = false;
            const double f0 = rf[i * 2], f1 = rf[i * 2 + 1];
            for (std::uint64_t j = 0; j < evals; ++j) {
                if (i == j) continue;
                const double g0 = rf[j * 2], g1 = rf[j * 2 + 1];
                if (g0 <= f0 && g1 <= f1 && (g0 < f0 || g1 < f1)) { dom = true; break; }
            }
            if (!dom) {
                all_x.emplace_back(rx.data() + i * prob.size(), rx.data() + (i + 1) * prob.size());
                all_f.push_back({f0, f1});
            }
        }
    } else {
        throw std::invalid_argument("unknown MO solver: " + solver);
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::cout << std::setprecision(17)
              << "{\"mode\":\"samo\",\"benchmark\":\"" << bm << "\",\"solver\":\"" << solver
              << "\",\"evals\":" << evals << ",\"seed\":" << seed
              << ",\"evaluations\":" << done_evals << ",\"surrogate_queries\":" << surr_q
              << ",\"wall_ms\":" << wall_ms << ",\"loop_allocations\":" << loop_allocs << ",\"pareto_x\":[";
    for (std::size_t i = 0; i < all_x.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        for (std::size_t d = 0; d < all_x[i].size(); ++d) { if (d) std::cout << ','; std::cout << all_x[i][d]; }
        std::cout << ']';
    }
    std::cout << "],\"pareto_f\":[";
    for (std::size_t i = 0; i < all_f.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[' << all_f[i][0] << ',' << all_f[i][1] << ']';
    }
    std::cout << "]}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mode, benchmark = "spring", solver = "cbo";
        std::uint64_t work = 120, seed = 1, evals = 120;
        std::size_t q = 4, threads = 4;
        double cost_ms = 8.0;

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
            else throw std::invalid_argument("unknown arg: " + k);
        }

        if (work > 10000000ULL || evals == 0 || evals > 1000000ULL || q == 0 || q > 256 ||
            !std::isfinite(cost_ms) || cost_ms < 0.0 || cost_ms > 60000.0)
            throw std::invalid_argument("parameter out of supported qualification range");

        if (mode == "constrained") {
            if (benchmark == "spring") { SpringDesign p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else if (benchmark == "vessel") { PressureVesselDesign p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else if (benchmark == "beam") { WeldedBeamDesign p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else if (benchmark == "g08") { CecG08 p; run_constrained_mode(p, benchmark, solver, work, seed); }
            else throw std::invalid_argument("unknown constrained benchmark: " + benchmark);
        } else if (mode == "batch-speedup") {
            TimedHartmann6 prob{{}, cost_ms};
            ga::surrogate::BatchBayesOptConfig cfg;
            cfg.batch_size = q;
            ga::surrogate::BatchBayesOpt<const TimedHartmann6> opt(prob, seed, cfg);
            ga::Budget budget(evals);
            const auto a0 = ga::alloc::current();
            const auto t0 = std::chrono::steady_clock::now();
            opt.run_parallel(budget, threads);
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const std::uint64_t loop_allocs = ga::alloc::current() - a0;
            std::cout << std::setprecision(17)
                      << "{\"mode\":\"batch-speedup\",\"q\":" << q << ",\"threads\":" << threads
                      << ",\"evals\":" << evals << ",\"cost_ms\":" << cost_ms << ",\"seed\":" << seed
                      << ",\"evaluations\":" << opt.evaluations << ",\"batches_completed\":" << opt.batches_completed
                      << ",\"surrogate_queries\":" << opt.surrogate_queries << ",\"wall_ms\":" << wall_ms
                      << ",\"loop_allocations\":" << loop_allocs << ",\"best_score\":" << opt.best_score()
                      << ",\"best_x\":[";
            for (std::size_t i = 0; i < prob.size(); ++i) { if (i) std::cout << ','; std::cout << opt.best()[i]; }
            std::cout << "]}\n";
        } else if (mode == "batch-eff") {
            if (benchmark == "hartmann6") { Hartmann6 p; run_batch_eff_mode(p, benchmark, q, evals, seed); }
            else if (benchmark == "oscillator8") { CoupledOscillator8Const p; run_batch_eff_mode(p, benchmark, q, evals, seed); }
            else if (benchmark == "ackley10") { Ackley10 p; run_batch_eff_mode(p, benchmark, q, evals, seed); }
            else if (benchmark == "rosenbrock10") { Rosenbrock10 p; run_batch_eff_mode(p, benchmark, q, evals, seed); }
            else throw std::invalid_argument("unknown batch-eff benchmark: " + benchmark);
        } else if (mode == "samo") {
            run_samo_mode(benchmark, solver, evals, seed);
        } else {
            throw std::invalid_argument("unknown mode: " + mode);
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
