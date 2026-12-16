// Dedicated V8.0a paired A/B qualification harness (pinned V7.0.0 e8c2788 vs V8.0a HEAD).
// Compiled identically against V7.0.0 headers (base) and V8.0a headers (-DV80A_OPT) with -O3 -Werror.
#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct UnitBox {
    std::size_t n;
    std::size_t size() const noexcept { return n; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
};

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
            for (int j = 0; j < 6; ++j) {
                const double d = x[j] - P[i][j];
                inner -= A[i][j] * d * d;
            }
            outer -= alpha[i] * std::exp(inner);
        }
        return outer;
    }
};

struct Oscillator8 {
    std::size_t size() const noexcept { return 8; }
    double lower(std::size_t) const noexcept { return -3.0; }
    double upper(std::size_t) const noexcept { return 3.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        static constexpr double tgt[8] = {0.7, -1.1, 0.4, 1.5, -0.8, 0.2, -1.3, 0.9};
        double s = 0.0;
        for (std::size_t i = 0; i < 8; ++i) {
            const double d = x[i] - tgt[i];
            s += d * d + 0.35 * (1.0 - std::cos(3.0 * d));
        }
        for (std::size_t i = 0; i + 1 < 8; ++i) {
            const double c = (x[i] - tgt[i]) * (x[i + 1] - tgt[i + 1]);
            s += 0.2 * c * c;
        }
        return s;
    }
};

struct Ackley10 {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        static constexpr double two_pi = 6.28318530717958647692;
        double s1 = 0.0, s2 = 0.0;
        for (std::size_t i = 0; i < 10; ++i) {
            const double v = x[i] - 0.37;
            s1 += v * v;
            s2 += std::cos(two_pi * v);
        }
        return -20.0 * std::exp(-0.2 * std::sqrt(s1 / 10.0)) - std::exp(s2 / 10.0) + 20.0 + std::exp(1.0);
    }
};

struct Rosenbrock10 {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -2.5; }
    double upper(std::size_t) const noexcept { return 2.5; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < 10; ++i) {
            const double a = x[i + 1] - x[i] * x[i];
            const double b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
        }
        return s;
    }
};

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

struct WeldedBeamDesign {
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 5; }
    double lower(std::size_t i) const noexcept { static constexpr double l[4] = {0.1, 0.1, 0.1, 0.1}; return l[i]; }
    double upper(std::size_t i) const noexcept { static constexpr double u[4] = {2.0, 10.0, 10.0, 2.0}; return u[i]; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const double h = x[0], l = x[1], t = x[2], b = x[3];
        const double P = 6000.0, L = 14.0, E = 30e6, G = 12e6;
        const double tau_max = 13600.0, sigma_max = 30000.0, delta_max = 0.25;
        const double tau1 = P / (std::sqrt(2.0) * h * l);
        const double M = P * (L + 0.5 * l);
        const double R = std::sqrt(0.25 * l * l + 0.25 * (h + t) * (h + t));
        const double J = 2.0 * (std::sqrt(2.0) * h * l * (l * l / 12.0 + 0.25 * (h + t) * (h + t)));
        const double tau2 = M * R / J;
        const double tau = std::sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2);
        const double sigma = 6.0 * P * L / (b * t * t);
        const double delta = 4.0 * P * L * L * L / (E * t * t * t * b);
        const double Pc = (4.013 * E * std::sqrt((t * t * b * b * b * b * b * b) / 36.0) / (L * L)) *
                          (1.0 - (t / (2.0 * L)) * std::sqrt(E / (4.0 * G)));
        g[0] = tau - tau_max;
        g[1] = sigma - sigma_max;
        g[2] = h - b;
        g[3] = delta - delta_max;
        g[4] = P - Pc;
        return 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l);
    }
};

struct Zdt1_6D {
    std::size_t size() const noexcept { return 6; }
    std::size_t num_objectives() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
        double s = 0.0;
        for (std::size_t i = 1; i < 6; ++i) s += x[i];
        const double g = 1.0 + 9.0 * s / 5.0;
        f[0] = x[0];
        f[1] = g * (1.0 - std::sqrt(x[0] / g));
    }
};

struct MixedPlateau2D {
    mutable std::uint64_t calls = 0;
    mutable std::uint64_t first_feas_eval = 0;
    std::size_t size() const noexcept { return 2; }
    std::size_t num_constraints() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        ++calls;
        const bool in_pocket = (x[0] >= 0.04 && x[0] <= 0.22 && x[1] >= 0.04 && x[1] <= 0.22);
        g[0] = in_pocket ? -1.0 : 1.0;
        g[1] = x[0] - 0.28;
        if (g[0] <= 0.0 && g[1] <= 0.0 && first_feas_eval == 0) first_feas_eval = calls;
        return (x[0] - 0.13) * (x[0] - 0.13) + (x[1] - 0.13) * (x[1] - 0.13);
    }
};

struct MixedPlateau4D {
    mutable std::uint64_t calls = 0;
    mutable std::uint64_t first_feas_eval = 0;
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 3; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        ++calls;
        const bool in_pocket =
            (x[0] >= 0.02 && x[0] <= 0.34 && x[1] >= 0.02 && x[1] <= 0.34 &&
             x[2] >= 0.10 && x[2] <= 0.65 && x[3] >= 0.10 && x[3] <= 0.65);
        g[0] = in_pocket ? -1.0 : 1.0;
        g[1] = x[0] - 0.36;
        g[2] = x[1] - 0.36;
        if (g[0] <= 0.0 && g[1] <= 0.0 && g[2] <= 0.0 && first_feas_eval == 0) first_feas_eval = calls;
        double s = 0.0;
        for (std::size_t i = 0; i < 4; ++i) s += (x[i] - 0.2) * (x[i] - 0.2);
        return s;
    }
};

// Exact 2D hypervolume for minimization against reference point (ref0, ref1)
double hypervolume_2d(std::vector<std::pair<double, double>> pts, double ref0, double ref1) {
    std::vector<std::pair<double, double>> filt;
    for (auto const& p : pts) {
        if (p.first < ref0 && p.second < ref1) filt.push_back(p);
    }
    if (filt.empty()) return 0.0;
    std::sort(filt.begin(), filt.end());
    double hv = 0.0;
    double best_y = ref1;
    for (std::size_t i = 0; i < filt.size(); ++i) {
        if (filt[i].second < best_y) {
            const double width = ref0 - filt[i].first;
            hv += width * (best_y - filt[i].second);
            best_y = filt[i].second;
        }
    }
    return hv;
}

void cmd_gp_micro(std::size_t M, std::size_t d, std::uint64_t seed) {
    UnitBox box{d};
    ga::Random rng(seed);
    std::vector<double> xs(M * d), ys(M);
    for (auto& v : xs) v = rng.unit();
    for (std::size_t i = 0; i < M; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < d; ++j) s += (xs[i * d + j] - 0.5) * (xs[i * d + j] - 0.5);
        ys[i] = s;
    }
    std::vector<double> qx(256 * d);
    for (auto& v : qx) v = rng.unit();

    ga::surrogate::SurrogateConfig cfg;
    cfg.max_archive = M;
    cfg.ard_lengthscales = true;
#ifdef V80A_OPT
    cfg.ard_refit_interval = 8;
#endif
    ga::surrogate::RankGpModel gp(d, cfg);
    gp.reset(box);
    for (std::size_t i = 0; i < M - 16; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
    if (!gp.fit()) throw std::runtime_error("warmup fit failed");

    const auto t0 = Clock::now();
    for (std::size_t i = M - 16; i < M; ++i) {
        gp.add_sample({xs.data() + i * d, d}, ys[i]);
        if (!gp.fit()) throw std::runtime_error("step fit failed");
    }
    const double fit_ms = ms_since(t0);

    double pred_ms = 0.0;
    volatile double sink = 0.0;
#ifdef V80A_OPT
    auto bs = gp.make_block_scratch();
    std::vector<double> bmu(16), bvar(16);
    const auto tp0 = Clock::now();
    for (int rep = 0; rep < 16; ++rep) {
        for (std::size_t c0 = 0; c0 < 256; c0 += 16) {
            gp.predict_block({qx.data() + c0 * d, 16 * d}, 16, {bmu.data(), 16}, {bvar.data(), 16}, bs);
            for (int b = 0; b < 16; ++b) sink += bmu[b] + std::sqrt(bvar[b]);
        }
    }
    pred_ms = ms_since(tp0);
#else
    auto qs = gp.make_query_scratch();
    const auto tp0 = Clock::now();
    for (int rep = 0; rep < 16; ++rep) {
        for (std::size_t c = 0; c < 256; ++c) {
            double mu = 0.0, sd = 0.0;
            gp.predict({qx.data() + c * d, d}, mu, sd, qs);
            sink += mu + sd;
        }
    }
    pred_ms = ms_since(tp0);
#endif

    // Dedicated clean zero-alloc check for one fit+predict step
    std::uint64_t clean_allocs = 0;
    {
        ga::surrogate::RankGpModel gp2(d, cfg);
        gp2.reset(box);
        for (std::size_t i = 0; i < M - 1; ++i) gp2.add_sample({xs.data() + i * d, d}, ys[i]);
        gp2.fit();
#ifdef V80A_OPT
        auto bs2 = gp2.make_block_scratch();
        std::vector<double> m2(16), v2(16);
#else
        auto qs2 = gp2.make_query_scratch();
#endif
        const auto az = ga::alloc::current();
        gp2.add_sample({xs.data() + (M - 1) * d, d}, ys[M - 1]);
        gp2.fit();
#ifdef V80A_OPT
        gp2.predict_block({qx.data(), 16 * d}, 16, {m2.data(), 16}, {v2.data(), 16}, bs2);
#else
        double mu = 0.0, sd = 0.0;
        gp2.predict({qx.data(), d}, mu, sd, qs2);
#endif
        clean_allocs = ga::alloc::current() - az;
    }

#ifdef V80A_OPT
    const std::uint64_t full_f = gp.full_fits();
    const std::uint64_t inc_f = gp.incremental_fits();
    const char* variant = "v8_0a";
#else
    const std::uint64_t full_f = 17;
    const std::uint64_t inc_f = 0;
    const char* variant = "v7_0_0";
#endif
    std::cout << std::setprecision(17)
              << "{\"variant\":\"" << variant << "\""
              << ",\"m\":" << M
              << ",\"d\":" << d
              << ",\"fit_16_ms\":" << fit_ms
              << ",\"pred_16x256_ms\":" << pred_ms
              << ",\"total_ms\":" << (fit_ms + pred_ms)
              << ",\"full_fits\":" << full_f
              << ",\"incremental_fits\":" << inc_f
              << ",\"loop_allocations\":" << clean_allocs
              << ",\"checksum\":" << double(sink)
              << "}\n";
}

void cmd_engine_run(std::string const& engine, std::string const& bench, std::uint64_t evals, std::uint64_t seed) {
    double score = 0.0;
    bool feasible = true;
    std::uint64_t real_evals = 0, gp_fits = 0, full_f = 0, inc_f = 0, loop_allocs = 0;
    double elapsed_ms = 0.0;

    if (engine == "bo" && bench == "hartmann6") {
        Hartmann6 prob;
        ga::surrogate::BayesOptConfig cfg;
        cfg.max_archive = 160;
        ga::surrogate::BayesOpt<Hartmann6> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        ga::Budget b(evals);
        opt.run(b);
        elapsed_ms = ms_since(t0);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        real_evals = opt.evaluations;
        gp_fits = opt.gp_fits;
#ifdef V80A_OPT
        full_f = opt.gp_full_fits();
        inc_f = opt.gp_incremental_fits();
#else
        full_f = gp_fits;
#endif
    } else if (engine == "batch_bo" && bench == "hartmann6") {
        Hartmann6 prob;
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4;
        cfg.max_archive = 160;
        ga::surrogate::BatchBayesOpt<Hartmann6> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        ga::Budget b(evals);
        opt.run(b);
        elapsed_ms = ms_since(t0);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        real_evals = opt.evaluations;
        gp_fits = opt.gp_fits;
#ifdef V80A_OPT
        full_f = opt.gp_full_fits();
        inc_f = opt.gp_incremental_fits();
#else
        full_f = gp_fits;
#endif
    } else if (engine == "sa_lshade" && bench == "ackley10") {
        Ackley10 prob;
        ga::surrogate::SurrogateLShadeConfig cfg;
        cfg.base.init_pop = 20;
        cfg.base.lpsr_evaluations = evals;
        cfg.max_archive = 160;
        cfg.refit_interval = 4;
        ga::surrogate::SurrogateLShade<Ackley10> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        ga::Budget b(evals);
        opt.run(b);
        elapsed_ms = ms_since(t0);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        real_evals = opt.evaluations;
        gp_fits = opt.gp_fits;
#ifdef V80A_OPT
        full_f = opt.gp_full_fits();
        inc_f = opt.gp_incremental_fits();
#else
        full_f = gp_fits;
#endif
    } else if (engine == "sa_sepcma" && bench == "rosenbrock10") {
        Rosenbrock10 prob;
        ga::surrogate::SurrogateSepCmaConfig cfg;
        cfg.max_archive = 160;
        ga::surrogate::SurrogateSepCmaEs<Rosenbrock10> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        ga::Budget b(evals);
        opt.run(b);
        elapsed_ms = ms_since(t0);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        real_evals = opt.evaluations;
        gp_fits = opt.gp_fits;
#ifdef V80A_OPT
        full_f = opt.gp_full_fits();
        inc_f = opt.gp_incremental_fits();
#else
        full_f = gp_fits;
#endif
    } else if (engine == "cbo" && (bench == "spring" || bench == "beam")) {
        auto run_cbo = [&](auto& prob) {
            ga::constrained::ConstrainedBayesOptConfig cfg;
            cfg.max_archive = 140;
            ga::constrained::ConstrainedBayesOpt<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
            const auto a0 = ga::alloc::current();
            const auto t0 = Clock::now();
            ga::Budget b(evals);
            opt.run(b);
            elapsed_ms = ms_since(t0);
            loop_allocs = ga::alloc::current() - a0;
            score = opt.best_score();
            feasible = opt.has_feasible() && (opt.best_violation() == 0.0);
            real_evals = opt.evaluations;
            gp_fits = opt.gp_fits;
#ifdef V80A_OPT
            full_f = opt.gp_full_fits();
            inc_f = opt.gp_incremental_fits();
#else
            full_f = gp_fits;
#endif
        };
        if (bench == "spring") { SpringDesign p; run_cbo(p); }
        else { WeldedBeamDesign p; run_cbo(p); }
    } else if (engine == "sa_moead" && bench == "zdt1_6d") {
        Zdt1_6D prob;
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 24;
        cfg.max_archive = 160;
        cfg.refit_interval = 4;
        ga::surrogate::SurrogateMoeaD<Zdt1_6D> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        ga::Budget b(evals);
        opt.run(b);
        elapsed_ms = ms_since(t0);
        loop_allocs = ga::alloc::current() - a0;
        std::vector<std::pair<double, double>> pts;
        const auto nd = opt.pareto_indices();
        for (std::size_t idx : nd) {
            const auto obj = opt.objectives(idx);
            pts.push_back({obj[0], obj[1]});
        }
        score = hypervolume_2d(pts, 1.1, 1.1);
        real_evals = opt.evaluations;
        gp_fits = opt.gp_fits;
#ifdef V80A_OPT
        full_f = opt.gp_full_fits();
        inc_f = opt.gp_incremental_fits();
#else
        full_f = gp_fits;
#endif
    } else {
        throw std::invalid_argument("unknown engine/bench pair: " + engine + "/" + bench);
    }

#ifdef V80A_OPT
    const char* variant = "v8_0a";
#else
    const char* variant = "v7_0_0";
#endif
    std::cout << std::setprecision(17)
              << "{\"variant\":\"" << variant << "\""
              << ",\"engine\":\"" << engine << "\""
              << ",\"benchmark\":\"" << bench << "\""
              << ",\"seed\":" << seed
              << ",\"evaluations\":" << real_evals
              << ",\"elapsed_ms\":" << elapsed_ms
              << ",\"score\":" << score
              << ",\"feasible\":" << (feasible ? "true" : "false")
              << ",\"gp_fits\":" << gp_fits
              << ",\"gp_full_fits\":" << full_f
              << ",\"gp_incremental_fits\":" << inc_f
              << ",\"loop_allocations\":" << loop_allocs
              << "}\n";
}

#ifdef V80A_OPT
void cmd_batch_div(std::string const& bench, std::string const& mode_s, std::size_t q, std::uint64_t evals, std::uint64_t seed) {
    ga::surrogate::BatchDiversityMode mode = ga::surrogate::BatchDiversityMode::posterior_schur;
    if (mode_s == "posterior_schur") mode = ga::surrogate::BatchDiversityMode::posterior_schur;
    else if (mode_s == "prior_kernel") mode = ga::surrogate::BatchDiversityMode::prior_kernel;
    else if (mode_s == "none") mode = ga::surrogate::BatchDiversityMode::none;
    else throw std::invalid_argument("unknown diversity mode: " + mode_s);

    auto run_prob = [&](auto& prob) {
        const std::size_t d = prob.size();
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = q;
        cfg.max_archive = 140;
        cfg.diversity_mode = mode;
        ga::surrogate::BatchBayesOpt<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
        std::vector<double> bx(q * d), bs(q);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        std::uint64_t used = 0;
        double min_dist_sum = 0.0;
        std::uint64_t post_lhs_batches = 0;
        const std::size_t init_n = std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(d, 20) + 2));
        while (used < evals) {
            const std::size_t k_req = std::min<std::size_t>(q, evals - used);
            const std::size_t got = opt.ask({bx.data(), q * d}, k_req);
            if (got == 0) break;
            if (used >= init_n && got >= 2) {
                double md = std::numeric_limits<double>::infinity();
                for (std::size_t i = 0; i < got; ++i) {
                    for (std::size_t j = i + 1; j < got; ++j) {
                        double d2 = 0.0;
                        for (std::size_t c = 0; c < d; ++c) {
                            const double sp = prob.upper(c) - prob.lower(c);
                            const double df = (bx[i * d + c] - bx[j * d + c]) / sp;
                            d2 += df * df;
                        }
                        md = std::min(md, std::sqrt(d2));
                    }
                }
                min_dist_sum += md;
                ++post_lhs_batches;
            }
            for (std::size_t i = 0; i < got; ++i) bs[i] = prob.evaluate({bx.data() + i * d, d});
            opt.tell_batch({bx.data(), got * d}, {bs.data(), got}, got);
            used += got;
        }
        const double elapsed_ms = ms_since(t0);
        const std::uint64_t loop_allocs = ga::alloc::current() - a0;
        const double mean_min_dist = post_lhs_batches ? (min_dist_sum / double(post_lhs_batches)) : 0.0;
        std::cout << std::setprecision(17)
                  << "{\"benchmark\":\"" << bench << "\""
                  << ",\"mode\":\"" << mode_s << "\""
                  << ",\"q\":" << q
                  << ",\"seed\":" << seed
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"elapsed_ms\":" << elapsed_ms
                  << ",\"score\":" << opt.best_score()
                  << ",\"mean_min_norm_dist\":" << mean_min_dist
                  << ",\"post_lhs_batches\":" << post_lhs_batches
                  << ",\"loop_allocations\":" << loop_allocs
                  << "}\n";
    };

    if (bench == "hartmann6") { Hartmann6 p; run_prob(p); }
    else if (bench == "oscillator8") { Oscillator8 p; run_prob(p); }
    else if (bench == "ackley10") { Ackley10 p; run_prob(p); }
    else if (bench == "rosenbrock10") { Rosenbrock10 p; run_prob(p); }
    else throw std::invalid_argument("unknown batch_div benchmark: " + bench);
}
#endif

void cmd_plateau(std::string const& bench, std::uint64_t evals, std::uint64_t seed) {
    auto run_p = [&](auto& prob) {
        ga::constrained::ConstrainedBayesOptConfig cfg;
        cfg.init_samples = 8;
        cfg.candidates_per_step = 192;
        ga::constrained::ConstrainedBayesOpt<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        ga::Budget b(evals);
        opt.run(b);
        const double elapsed_ms = ms_since(t0);
        const std::uint64_t loop_allocs = ga::alloc::current() - a0;
#ifdef V80A_OPT
        const char* variant = "v8_0a";
#else
        const char* variant = "v7_0_0";
#endif
        std::cout << std::setprecision(17)
                  << "{\"variant\":\"" << variant << "\""
                  << ",\"benchmark\":\"" << bench << "\""
                  << ",\"seed\":" << seed
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"feasible\":" << (opt.has_feasible() && opt.best_violation() == 0.0 ? "true" : "false")
                  << ",\"first_feasible_eval\":" << (prob.first_feas_eval > 0 ? std::to_string(prob.first_feas_eval) : "null")
                  << ",\"best_score\":" << opt.best_score()
                  << ",\"best_violation\":" << opt.best_violation()
                  << ",\"elapsed_ms\":" << elapsed_ms
                  << ",\"loop_allocations\":" << loop_allocs
                  << "}\n";
    };
    if (bench == "mixed_plateau_2d") { MixedPlateau2D p; run_p(p); }
    else if (bench == "mixed_plateau_4d") { MixedPlateau4D p; run_p(p); }
    else throw std::invalid_argument("unknown plateau benchmark: " + bench);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: qual <gp_micro|engine|batch_div|plateau> ...");
        const std::string cmd = argv[1];
        if (cmd == "gp_micro" && argc == 5) {
            cmd_gp_micro(std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]));
        } else if (cmd == "engine" && argc == 6) {
            cmd_engine_run(argv[2], argv[3], std::stoull(argv[4]), std::stoull(argv[5]));
        } else if (cmd == "plateau" && argc == 5) {
            cmd_plateau(argv[2], std::stoull(argv[3]), std::stoull(argv[4]));
#ifdef V80A_OPT
        } else if (cmd == "batch_div" && argc == 7) {
            cmd_batch_div(argv[2], argv[3], std::stoull(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]));
#endif
        } else {
            throw std::invalid_argument("invalid arguments for command: " + cmd);
        }
        return 0;
    } catch (std::exception const& e) {
        std::cerr << "qual error: " << e.what() << "\n";
        return 1;
    }
}
