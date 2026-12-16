#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "problems/gcp.hpp"
#include "problems/pfsp.hpp"
#include "problems/ranking.hpp"
#include "problems/tsp.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr double PI = 3.14159265358979323846;

double peak_rss_mib() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return double(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return double(ru.ru_maxrss) / 1024.0;
#endif
}

// =========================================================================
// 1. TSP Sparse Scaling & Adversarial Qualification (H02, H03)
// =========================================================================
std::vector<problems::Point> make_tsp_dist(const std::string& dist, int n, std::uint64_t seed) {
    ga::Random rng(seed);
    std::vector<problems::Point> pts(static_cast<std::size_t>(n));
    if (dist == "uniform") {
        for (int i = 0; i < n; ++i) pts[i] = {rng.unit() * 10000.0, rng.unit() * 10000.0};
    } else if (dist == "clustered") {
        double cx[10], cy[10];
        for (int c = 0; c < 10; ++c) { cx[c] = rng.unit() * 10000.0; cy[c] = rng.unit() * 10000.0; }
        for (int i = 0; i < n; ++i) {
            int c = int(rng.index(10));
            pts[i] = {cx[c] + rng.normal() * 80.0, cy[c] + rng.normal() * 80.0};
        }
    } else if (dist == "collinear") {
        for (int i = 0; i < n; ++i) pts[i] = {rng.unit() * 10000.0, 0.0};
    } else if (dist == "anisotropic") {
        for (int i = 0; i < n; ++i) pts[i] = {rng.unit() * 1000000.0, rng.unit() * 1000.0};
    } else if (dist == "coincident") {
        for (int i = 0; i < n; ++i) pts[i] = {500.0, 500.0};
    } else if (dist == "single_outlier") {
        for (int i = 0; i < n - 1; ++i) pts[i] = {rng.unit() * 100.0, rng.unit() * 100.0};
        pts[n - 1] = {1e7, 1e7};
    } else {
        throw std::invalid_argument("unknown TSP distribution: " + dist);
    }
    return pts;
}

int cmd_tsp(int argc, char** argv) {
    if (argc < 5) throw std::invalid_argument("usage: qual tsp <dist> <n> <seconds>");
    const std::string dist = argv[2];
    const int n = std::stoi(argv[3]);
    const double secs = std::stod(argv[4]);
    auto pts = make_tsp_dist(dist, n, 950000 + std::uint64_t(n));

    auto t0 = Clock::now();
    problems::TspConfig tcfg;
    tcfg.neighbours = 24;
    const problems::Tsp tsp(pts, false, tcfg);
    auto t1 = Clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    auto ws = tsp.make_workspace();
    std::vector<int> first_tour(static_cast<std::size_t>(n), 0);
    ga::Random init_rng(42);
    auto t2 = Clock::now();
    tsp.initialize({first_tour.data(), first_tour.size()}, ws, init_rng, 0);
    const double init_len = tsp.evaluate({first_tour.data(), first_tour.size()});
    auto t3 = Clock::now();
    const double first_tour_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    ga::Config gcfg;
    gcfg.population = 24;
    gcfg.crowding = true;
    gcfg.renewal = true;
    gcfg.stagnation = 450;
    auto te0 = Clock::now();
    ga::Engine<const problems::Tsp> eng(tsp, 701, gcfg);
    auto te1 = Clock::now();
    const double engine_init_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();

    const auto a0 = ga::alloc::current();
    auto t4 = Clock::now();
    ga::Budget b(t4, secs);
    eng.run(b);
    auto t5 = Clock::now();
    const auto loop_allocs = ga::alloc::current() - a0;
    const double search_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    const double overshoot_ms = std::max(0.0, search_ms - secs * 1000.0);
    const double total_e2e_ms = build_ms + engine_init_ms + search_ms;

    std::cout << std::setprecision(12)
              << "{\"distribution\":\"" << dist << "\""
              << ",\"n\":" << n
              << ",\"sparse\":" << (tsp.is_sparse() ? "true" : "false")
              << ",\"seconds\":" << secs
              << ",\"build_ms\":" << build_ms
              << ",\"first_tour_ms\":" << first_tour_ms
              << ",\"engine_init_ms\":" << engine_init_ms
              << ",\"search_ms\":" << search_ms
              << ",\"total_e2e_ms\":" << total_e2e_ms
              << ",\"init_length\":" << init_len
              << ",\"best_length\":" << eng.best_score()
              << ",\"children\":" << eng.stats.children
              << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"rss_mib\":" << peak_rss_mib()
              << ",\"loop_allocations\":" << loop_allocs << "}\n";
    return 0;
}

// =========================================================================
// 2. Surrogate Refit Ablation, Trace-Estimated & Direct-Timed Rentability (A04, B04)
// =========================================================================
struct Hartmann6D {
    std::size_t size() const noexcept { return 6; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
        static constexpr double A[4][6] = {
            {10.0, 3.0, 17.0, 3.5, 1.7, 8.0}, {0.05, 10.0, 17.0, 0.1, 8.0, 14.0},
            {3.0, 3.5, 1.7, 10.0, 17.0, 8.0}, {17.0, 8.0, 0.05, 10.0, 0.1, 14.0}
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

struct Rosenbrock10D {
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

struct Ackley10D {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s2 = 0.0, sc = 0.0;
        for (std::size_t i = 0; i < x.size; ++i) { s2 += x[i] * x[i]; sc += std::cos(6.2831853071795864769 * x[i]); }
        const double inv = 1.0 / double(x.size);
        return -20.0 * std::exp(-0.2 * std::sqrt(s2 * inv)) - std::exp(sc * inv) + 20.0 + std::exp(1.0);
    }
};

struct Oscillator8D {
    std::vector<double> obs1, obs2, sim1, sim2;
    double dt = 0.02;
    int sub = 20;
    static void sim(const double* p, double dt_s, int sub_n, int T, double* o1, double* o2) noexcept {
        const double im1 = 1.0 / p[0], im2 = 1.0 / p[1];
        const double k1 = p[2], k2 = p[3], k12 = p[4], c1 = p[5], c2 = p[6], f0 = p[7];
        const double h = dt_s / double(sub_n);
        double x1 = 1.0, v1 = 0.0, x2 = -0.5, v2 = 0.0, t = 0.0;
        auto acc = [&](double tt, double q1, double dq1, double q2, double dq2, double& a1, double& a2) noexcept {
            const double dr = f0 * std::cos(2.3 * tt);
            a1 = im1 * (dr - (k1 + k12) * q1 + k12 * q2 - c1 * dq1);
            a2 = im2 * (k12 * q1 - (k2 + k12) * q2 - c2 * dq2);
        };
        for (int s = 0; s < T; ++s) {
            o1[s] = x1; o2[s] = x2;
            for (int k = 0; k < sub_n; ++k) {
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
    Oscillator8D() : obs1(80), obs2(80), sim1(80), sim2(80) {
        const double truth[8] = {1.35, 0.85, 14.5, 9.2, 4.8, 0.42, 0.28, 2.10};
        sim(truth, dt, sub, 80, obs1.data(), obs2.data());
    }
    std::size_t size() const noexcept { return 8; }
    double lower(std::size_t i) const noexcept { static constexpr double lo[8] = {0.5, 0.5, 2.0, 2.0, 0.5, 0.05, 0.05, 0.2}; return lo[i]; }
    double upper(std::size_t i) const noexcept { static constexpr double hi[8] = {3.0, 3.0, 25.0, 25.0, 12.0, 2.0, 2.0, 5.0}; return hi[i]; }
    double evaluate(ga::View<const double> x) noexcept {
        sim(x.data, dt, sub, 80, sim1.data(), sim2.data());
        double mse = 0.0;
        for (int s = 0; s < 80; ++s) { double e1 = sim1[s] - obs1[s], e2 = sim2[s] - obs2[s]; mse += e1 * e1 + e2 * e2; }
        return mse / 160.0;
    }
};

template<class Prob>
struct TraceProb {
    Prob& inner;
    Clock::time_point t0;
    double real_eval_sec = 0.0;
    double best_so_far = std::numeric_limits<double>::infinity();
    std::vector<double> best_hist, overhead_hist;
    std::size_t count = 0;

    explicit TraceProb(Prob& p, std::size_t reserve_n) : inner(p), t0(Clock::now()),
        best_hist(reserve_n, 0.0), overhead_hist(reserve_n, 0.0) {}
    void reset_clock() noexcept { t0 = Clock::now(); }
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t d) const noexcept { return inner.lower(d); }
    double upper(std::size_t d) const noexcept { return inner.upper(d); }
    double evaluate(ga::View<const double> x) noexcept {
        const auto a = Clock::now();
        const double sc = inner.evaluate(x);
        const auto b = Clock::now();
        real_eval_sec += std::chrono::duration<double>(b - a).count();
        const double ovh = std::max(0.0, std::chrono::duration<double>(b - t0).count() - real_eval_sec);
        if (sc < best_so_far) best_so_far = sc;
        if (count < best_hist.size()) {
            best_hist[count] = best_so_far;
            overhead_hist[count] = ovh;
        }
        ++count;
        return sc;
    }
};

// Direct calibrated wall-clock delay wrapper: pads each real evaluation to at least target_ns nanoseconds.
template<class Prob>
struct TimedDelayProb {
    Prob& inner;
    std::chrono::nanoseconds target_dur;
    Clock::time_point run_start{};
    double deadline_s = 0.0;
    double obj_sec = 0.0;
    std::uint64_t evals_total = 0;
    std::uint64_t evals_before_deadline = 0;
    double best_before_deadline = std::numeric_limits<double>::infinity();
    bool has_incumbent_before_deadline = false;

    TimedDelayProb(Prob& p, double target_s)
        : inner(p), target_dur(static_cast<std::int64_t>(std::llround(target_s * 1e9))) {}
    void start_run(Clock::time_point t0, double T) noexcept {
        run_start = t0;
        deadline_s = T;
    }
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t d) const noexcept { return inner.lower(d); }
    double upper(std::size_t d) const noexcept { return inner.upper(d); }
    double evaluate(ga::View<const double> x) noexcept {
        const auto a = Clock::now();
        const double sc = inner.evaluate(x);
        while (Clock::now() - a < target_dur) { /* calibrated busy-wait */ }
        const auto b = Clock::now();
        obj_sec += std::chrono::duration<double>(b - a).count();
        ++evals_total;
        const double elapsed = std::chrono::duration<double>(b - run_start).count();
        if (elapsed <= deadline_s) {
            ++evals_before_deadline;
            if (!has_incumbent_before_deadline || sc < best_before_deadline) {
                best_before_deadline = sc;
                has_incumbent_before_deadline = true;
            }
        }
        return sc;
    }
};

template<class Prob>
void emit_surrogate_bench_json(const char* name, Prob& prob, bool first_bench, bool include_10us_direct) {
    if (!first_bench) std::cout << ",";
    std::cout << "\"" << name << "\":{\"refit_ablation\":[";
    struct Policy { const char* engine; const char* tag; std::size_t k; bool on_imp; };
    const Policy policies[] = {
        {"sa-lshade", "K=1", 1, false},
        {"sa-lshade", "K=2", 2, false},
        {"sa-lshade", "K=2+imp", 2, true},
        {"sa-lshade", "K=4", 4, false},
        {"sa-lshade", "K=4+imp", 4, true},
        {"sa-lshade", "K=8", 8, false},
        {"sa-lshade", "K=8+imp", 8, true},
        {"sa-lshade", "per-gen", 0, false},
        {"sa-lshade", "per-gen+imp", 0, true},
        {"bo", "K=1", 1, false},
        {"bo", "K=4", 4, false},
        {"bo", "K=4+imp", 4, true},
    };
    bool first_p = true;
    double native_eval_us_sum = 0.0;
    int native_eval_samples = 0;
    for (auto const& pol : policies) {
        double sc_sum = 0.0, ovh_sum = 0.0, fits_sum = 0.0, att_sum = 0.0, fail_sum = 0.0, age_sum = 0.0;
        std::uint64_t alloc_sum = 0;
        struct AbRun {
            std::uint64_t seed;
            double score, ovh_ms, mean_age;
            std::uint64_t fits, attempts, failures, queries, allocs;
        };
        std::vector<AbRun> runs;
        for (std::uint64_t sd = 601; sd <= 605; ++sd) {
            TraceProb<Prob> tp(prob, 150);
            ga::Budget b(150);
            AbRun r{sd, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0};
            if (std::string(pol.engine) == "sa-lshade") {
                ga::surrogate::SurrogateLShadeConfig cfg;
                cfg.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
                cfg.base.lpsr_evaluations = 150;
                cfg.pre_candidates = 5;
                cfg.refit_interval = pol.k;
                cfg.refit_on_improvement = pol.on_imp;
                ga::surrogate::SurrogateLShade<TraceProb<Prob>> opt(tp, sd, cfg);
                tp.reset_clock();
                const auto a0 = ga::alloc::current();
                opt.run(b);
                r.allocs = ga::alloc::current() - a0;
                r.score = opt.best_score();
                r.fits = opt.gp_fits;
                r.attempts = opt.gp_fit_attempts;
                r.failures = opt.gp_fit_failures();
                r.queries = opt.surrogate_queries;
                r.mean_age = opt.gp_screen_steps ? double(opt.gp_snapshot_age_sum) / double(opt.gp_screen_steps) : 0.0;
            } else {
                ga::surrogate::BayesOptConfig cfg;
                cfg.refit_interval = pol.k;
                cfg.refit_on_improvement = pol.on_imp;
                ga::surrogate::BayesOpt<TraceProb<Prob>> opt(tp, sd, cfg);
                tp.reset_clock();
                const auto a0 = ga::alloc::current();
                opt.run(b);
                r.allocs = ga::alloc::current() - a0;
                r.score = opt.best_score();
                r.fits = opt.gp_fits;
                r.attempts = opt.gp_fit_attempts;
                r.failures = opt.gp_fit_failures();
                r.queries = opt.surrogate_queries;
                r.mean_age = opt.gp_screen_steps ? double(opt.gp_snapshot_age_sum) / double(opt.gp_screen_steps) : 0.0;
            }
            r.ovh_ms = tp.overhead_hist[149] * 1000.0;
            native_eval_us_sum += (tp.real_eval_sec / 150.0) * 1e6;
            ++native_eval_samples;
            sc_sum += r.score; ovh_sum += r.ovh_ms; fits_sum += double(r.fits);
            att_sum += double(r.attempts); fail_sum += double(r.failures); age_sum += r.mean_age;
            alloc_sum += r.allocs;
            runs.push_back(r);
        }
        if (!first_p) std::cout << ",";
        first_p = false;
        std::cout << "{\"engine\":\"" << pol.engine << "\",\"policy\":\"" << pol.tag << "\""
                  << ",\"mean_score\":" << (sc_sum / 5.0)
                  << ",\"mean_overhead_ms\":" << (ovh_sum / 5.0)
                  << ",\"mean_gp_fits\":" << (fits_sum / 5.0)
                  << ",\"mean_gp_fit_attempts\":" << (att_sum / 5.0)
                  << ",\"mean_gp_fit_failures\":" << (fail_sum / 5.0)
                  << ",\"mean_snapshot_age\":" << (age_sum / 5.0)
                  << ",\"loop_allocations\":" << alloc_sum << ",\"runs\":[";
        for (std::size_t ri = 0; ri < runs.size(); ++ri) {
            if (ri) std::cout << ",";
            auto const& r = runs[ri];
            std::cout << "{\"seed\":" << r.seed << ",\"score\":" << r.score
                      << ",\"overhead_ms\":" << r.ovh_ms << ",\"gp_fits\":" << r.fits
                      << ",\"gp_fit_attempts\":" << r.attempts << ",\"gp_fit_failures\":" << r.failures
                      << ",\"surrogate_queries\":" << r.queries << ",\"mean_snapshot_age\":" << r.mean_age
                      << ",\"loop_allocations\":" << r.allocs << "}";
        }
        std::cout << "]}";
    }
    const double native_eval_us = native_eval_samples ? (native_eval_us_sum / double(native_eval_samples)) : 0.0;
    std::cout << "],\"native_eval_us\":" << native_eval_us << ",\"rentability_trace_estimated\":[";

    const double costs_s[5] = {1e-5, 1e-4, 1e-3, 1e-2, 1e-1};
    const char* cost_lbl[5] = {"10us", "100us", "1ms", "10ms", "100ms"};
    const char* solvers[5] = {"lshade", "sepcma", "bo", "sa-lshade", "sa-sepcma"};
    struct Trace { std::vector<double> best, ovh; };
    Trace traces[5][5];
    for (int s = 0; s < 5; ++s) {
        const std::size_t max_e = 150;
        for (int si = 0; si < 5; ++si) {
            const std::uint64_t sd = 601 + si;
            TraceProb<Prob> tp(prob, max_e);
            ga::Budget b(max_e);
            if (s == 0) {
                ga::real::LShadeConfig c; c.init_pop = std::max<std::size_t>(14, 3 * prob.size()); c.lpsr_evaluations = 150;
                ga::real::LShade<TraceProb<Prob>> opt(tp, sd, c); tp.reset_clock(); opt.run(b);
            } else if (s == 1) {
                ga::real::SepCmaEs<TraceProb<Prob>> opt(tp, sd); tp.reset_clock(); opt.run(b);
            } else if (s == 2) {
                ga::surrogate::BayesOpt<TraceProb<Prob>> opt(tp, sd); tp.reset_clock(); opt.run(b);
            } else if (s == 3) {
                ga::surrogate::SurrogateLShadeConfig c;
                c.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
                c.base.lpsr_evaluations = 150;
                c.pre_candidates = 5;
                ga::surrogate::SurrogateLShade<TraceProb<Prob>> opt(tp, sd, c); tp.reset_clock(); opt.run(b);
            } else {
                ga::surrogate::SurrogateSepCmaConfig c; c.oversample_factor = 4;
                ga::surrogate::SurrogateSepCmaEs<TraceProb<Prob>> opt(tp, sd, c); tp.reset_clock(); opt.run(b);
            }
            traces[s][si] = {std::move(tp.best_hist), std::move(tp.overhead_hist)};
        }
    }

    for (int ci = 0; ci < 5; ++ci) {
        const double c = costs_s[ci];
        const double T = 150.0 * c;
        double mean_sc[5] = {}, mean_ev[5] = {};
        int no_inc[5] = {};
        std::vector<double> seed_sc[5];
        std::vector<std::size_t> seed_ev[5];
        for (int s = 0; s < 5; ++s) {
            for (int si = 0; si < 5; ++si) {
                const auto& tr = traces[s][si];
                // A04 fix: explicitly check admissibility of evaluation 0 (ovh[0] + c <= T) instead of assuming k=0 always fits!
                std::size_t completed = 0;
                for (std::size_t idx = 0; idx < tr.best.size(); ++idx) {
                    if (tr.ovh[idx] + double(idx + 1) * c <= T) completed = idx + 1;
                    else break;
                }
                seed_ev[s].push_back(completed);
                if (completed == 0) {
                    ++no_inc[s];
                    seed_sc[s].push_back(std::numeric_limits<double>::quiet_NaN());
                } else {
                    const double scv = tr.best[completed - 1];
                    seed_sc[s].push_back(scv);
                    mean_sc[s] += scv;
                }
                mean_ev[s] += double(completed);
            }
            mean_ev[s] /= 5.0;
            mean_sc[s] = (no_inc[s] == 0) ? (mean_sc[s] / 5.0) : std::numeric_limits<double>::infinity();
        }
        int win = -1;
        for (int s = 0; s < 5; ++s) {
            if (no_inc[s] == 0 && (win < 0 || mean_sc[s] < mean_sc[win])) win = s;
        }
        if (ci) std::cout << ",";
        std::cout << "{\"eval_cost\":\"" << cost_lbl[ci] << "\",\"eval_cost_us\":" << (c * 1e6)
                  << ",\"budget_ms\":" << (T * 1000.0)
                  << ",\"physically_below_native_cost\":" << ((c * 1e6 < native_eval_us) ? "true" : "false")
                  << ",\"winner\":\"" << (win >= 0 ? solvers[win] : "none") << "\",\"scores\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":";
            if (no_inc[s] > 0) std::cout << "null";
            else std::cout << mean_sc[s];
        }
        std::cout << "},\"evals\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_ev[s];
        }
        std::cout << "},\"no_incumbent_seeds\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << no_inc[s];
        }
        std::cout << "},\"seed_scores\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":[";
            for (int si = 0; si < 5; ++si) {
                if (si) std::cout << ",";
                if (!std::isfinite(seed_sc[s][std::size_t(si)])) std::cout << "null";
                else std::cout << seed_sc[s][std::size_t(si)];
            }
            std::cout << "]";
        }
        std::cout << "}}";
    }

    // Direct wall-clock validation with calibrated busy-wait objective cost & real timed ga::Budget (A04)!
    std::cout << "],\"rentability_direct_timed\":[";
    const double d_costs_s[4] = {1e-5, 1e-4, 1e-3, 5e-3};
    const char* d_cost_lbl[4] = {"10us", "100us", "1ms", "5ms"};
    bool first_dc = true;
    for (int ci = 0; ci < 4; ++ci) {
        if (ci == 0 && !include_10us_direct) continue;
        const double c = d_costs_s[ci];
        const double T = 150.0 * c;
        struct DirRun {
            int s;
            std::uint64_t seed;
            bool has_inc;
            double score, score_final, wall_ms, obj_ms, ovh_ms, overshoot_ms;
            std::uint64_t evals_deadline, evals_total, gp_fits, queries, allocs;
        };
        std::vector<DirRun> druns;
        double mean_sc[5] = {}, mean_ev[5] = {}, mean_ovsh[5] = {}, mean_obj[5] = {}, mean_ovh[5] = {};
        int no_inc[5] = {};
        for (int s = 0; s < 5; ++s) {
            for (std::uint64_t sd = 601; sd <= 603; ++sd) {
                TimedDelayProb<Prob> dp(prob, c);
                DirRun dr{s, sd, false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0};
                if (s == 0) {
                    ga::real::LShadeConfig cfg; cfg.init_pop = std::max<std::size_t>(14, 3 * prob.size()); cfg.lpsr_evaluations = 150;
                    ga::real::LShade<TimedDelayProb<Prob>> opt(dp, sd, cfg);
                    const auto a0 = ga::alloc::current();
                    const auto t0 = Clock::now();
                    dp.start_run(t0, T);
                    ga::Budget b(t0, T);
                    opt.run(b);
                    const auto t1 = Clock::now();
                    dr.allocs = ga::alloc::current() - a0;
                    dr.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    dr.score_final = opt.best_score();
                } else if (s == 1) {
                    ga::real::SepCmaEs<TimedDelayProb<Prob>> opt(dp, sd);
                    const auto a0 = ga::alloc::current();
                    const auto t0 = Clock::now();
                    dp.start_run(t0, T);
                    ga::Budget b(t0, T);
                    opt.run(b);
                    const auto t1 = Clock::now();
                    dr.allocs = ga::alloc::current() - a0;
                    dr.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    dr.score_final = opt.best_score();
                } else if (s == 2) {
                    ga::surrogate::BayesOpt<TimedDelayProb<Prob>> opt(dp, sd);
                    const auto a0 = ga::alloc::current();
                    const auto t0 = Clock::now();
                    dp.start_run(t0, T);
                    ga::Budget b(t0, T);
                    opt.run(b);
                    const auto t1 = Clock::now();
                    dr.allocs = ga::alloc::current() - a0;
                    dr.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    dr.score_final = opt.best_score();
                    dr.gp_fits = opt.gp_fits;
                    dr.queries = opt.surrogate_queries;
                } else if (s == 3) {
                    ga::surrogate::SurrogateLShadeConfig cfg;
                    cfg.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
                    cfg.base.lpsr_evaluations = 150;
                    cfg.pre_candidates = 5;
                    ga::surrogate::SurrogateLShade<TimedDelayProb<Prob>> opt(dp, sd, cfg);
                    const auto a0 = ga::alloc::current();
                    const auto t0 = Clock::now();
                    dp.start_run(t0, T);
                    ga::Budget b(t0, T);
                    opt.run(b);
                    const auto t1 = Clock::now();
                    dr.allocs = ga::alloc::current() - a0;
                    dr.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    dr.score_final = opt.best_score();
                    dr.gp_fits = opt.gp_fits;
                    dr.queries = opt.surrogate_queries;
                } else {
                    ga::surrogate::SurrogateSepCmaConfig cfg; cfg.oversample_factor = 4;
                    ga::surrogate::SurrogateSepCmaEs<TimedDelayProb<Prob>> opt(dp, sd, cfg);
                    const auto a0 = ga::alloc::current();
                    const auto t0 = Clock::now();
                    dp.start_run(t0, T);
                    ga::Budget b(t0, T);
                    opt.run(b);
                    const auto t1 = Clock::now();
                    dr.allocs = ga::alloc::current() - a0;
                    dr.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    dr.score_final = opt.best_score();
                    dr.gp_fits = opt.gp_fits;
                    dr.queries = opt.surrogate_queries;
                }
                dr.has_inc = dp.has_incumbent_before_deadline;
                dr.score = dr.has_inc ? dp.best_before_deadline : std::numeric_limits<double>::quiet_NaN();
                dr.evals_deadline = dp.evals_before_deadline;
                dr.evals_total = dp.evals_total;
                dr.obj_ms = dp.obj_sec * 1000.0;
                dr.ovh_ms = std::max(0.0, dr.wall_ms - dr.obj_ms);
                dr.overshoot_ms = std::max(0.0, dr.wall_ms - T * 1000.0);
                if (!dr.has_inc) ++no_inc[s];
                else mean_sc[s] += dr.score;
                mean_ev[s] += double(dr.evals_deadline);
                mean_ovsh[s] += dr.overshoot_ms;
                mean_obj[s] += dr.obj_ms;
                mean_ovh[s] += dr.ovh_ms;
                druns.push_back(dr);
            }
            mean_ev[s] /= 3.0; mean_ovsh[s] /= 3.0; mean_obj[s] /= 3.0; mean_ovh[s] /= 3.0;
            mean_sc[s] = (no_inc[s] == 0) ? (mean_sc[s] / 3.0) : std::numeric_limits<double>::infinity();
        }
        int win = -1;
        for (int s = 0; s < 5; ++s) {
            if (no_inc[s] == 0 && (win < 0 || mean_sc[s] < mean_sc[win])) win = s;
        }
        if (!first_dc) std::cout << ",";
        first_dc = false;
        std::cout << "{\"eval_cost\":\"" << d_cost_lbl[ci] << "\",\"eval_cost_us\":" << (c * 1e6)
                  << ",\"budget_ms\":" << (T * 1000.0)
                  << ",\"seeds\":3,\"engine_construction_excluded\":true"
                  << ",\"winner\":\"" << (win >= 0 ? solvers[win] : "none") << "\",\"scores\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":";
            if (no_inc[s] > 0) std::cout << "null";
            else std::cout << mean_sc[s];
        }
        std::cout << "},\"evals_before_deadline\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_ev[s];
        }
        std::cout << "},\"mean_overshoot_ms\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_ovsh[s];
        }
        std::cout << "},\"mean_obj_ms\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_obj[s];
        }
        std::cout << "},\"mean_overhead_ms\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_ovh[s];
        }
        std::cout << "},\"runs\":[";
        for (std::size_t ri = 0; ri < druns.size(); ++ri) {
            if (ri) std::cout << ",";
            auto const& r = druns[ri];
            std::cout << "{\"solver\":\"" << solvers[r.s] << "\",\"seed\":" << r.seed
                      << ",\"has_incumbent\":" << (r.has_inc ? "true" : "false")
                      << ",\"score\":";
            if (!r.has_inc) std::cout << "null"; else std::cout << r.score;
            std::cout << ",\"score_final\":" << r.score_final
                      << ",\"evals_before_deadline\":" << r.evals_deadline
                      << ",\"evals_total\":" << r.evals_total
                      << ",\"wall_ms\":" << r.wall_ms
                      << ",\"obj_ms\":" << r.obj_ms
                      << ",\"overhead_ms\":" << r.ovh_ms
                      << ",\"overshoot_ms\":" << r.overshoot_ms
                      << ",\"gp_fits\":" << r.gp_fits
                      << ",\"surrogate_queries\":" << r.queries
                      << ",\"loop_allocations\":" << r.allocs << "}";
        }
        std::cout << "]}";
    }
    std::cout << "]}";
}

int cmd_surrogate() {
    Hartmann6D h6; Oscillator8D o8; Ackley10D a10; Rosenbrock10D r10;
    std::cout << std::setprecision(12) << "{";
    emit_surrogate_bench_json("hartmann6", h6, true, true);
    emit_surrogate_bench_json("oscillator8", o8, false, false);
    emit_surrogate_bench_json("ackley10", a10, false, true);
    emit_surrogate_bench_json("rosenbrock10", r10, false, true);
    std::cout << "}\n";
    return 0;
}

// =========================================================================
// 3. MOEA/D & MAP-Elites Algorithmic Quality Qualification (F01, F02, F04)
// =========================================================================
double hypervolume_2d(std::vector<std::array<double, 2>> pts, double ref0, double ref1) {
    std::vector<std::array<double, 2>> filt;
    for (auto const& p : pts) if (p[0] < ref0 && p[1] < ref1) filt.push_back(p);
    if (filt.empty()) return 0.0;
    std::sort(filt.begin(), filt.end(), [](auto const& a, auto const& b) {
        return a[0] == b[0] ? a[1] < b[1] : a[0] < b[0];
    });
    double hv = 0.0, cur_y = ref1;
    for (auto const& p : filt) {
        if (p[1] < cur_y) { hv += (ref0 - p[0]) * (cur_y - p[1]); cur_y = p[1]; }
    }
    return hv;
}

double igd_plus_2d(std::vector<std::array<double, 2>> const& ref_front,
                   std::vector<std::array<double, 2>> const& approx) {
    if (approx.empty()) return std::numeric_limits<double>::infinity();
    double sum = 0.0;
    for (auto const& z : ref_front) {
        double best = std::numeric_limits<double>::infinity();
        for (auto const& a : approx) {
            const double d0 = std::max(0.0, a[0] - z[0]);
            const double d1 = std::max(0.0, a[1] - z[1]);
            const double dist = std::sqrt(d0 * d0 + d1 * d1);
            if (dist < best) best = dist;
        }
        sum += best;
    }
    return sum / double(ref_front.size());
}

enum class MoBench { zdt1, zdt2, zdt3, dtlz2 };

struct ContinuousMoProblem {
    using Gene = double;
    MoBench kind;
    std::size_t n;
    ContinuousMoProblem(MoBench k, std::size_t dim) : kind(k), n(dim) {}
    std::size_t size() const noexcept { return n; }
    std::size_t num_objectives() const noexcept { return 2; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const noexcept {
        for (std::size_t i = 0; i < n; ++i) x[i] = rng.unit();
    }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            double c = a[i];
            if (rng.unit() < 0.9) {
                double y1 = std::min(a[i], b[i]), y2 = std::max(a[i], b[i]);
                if (y2 - y1 > 1e-12) {
                    const double u = rng.unit(), eta = 15.0;
                    const double beta = (u <= 0.5) ? std::pow(2.0 * u, 1.0 / (eta + 1.0))
                                                   : std::pow(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta + 1.0));
                    c = (rng.next() & 1) ? 0.5 * ((y1 + y2) - beta * (y2 - y1))
                                         : 0.5 * ((y1 + y2) + beta * (y2 - y1));
                }
            }
            out[i] = ga::real::clamp_box(c, 0.0, 1.0);
        }
    }
    void mutate(ga::View<double> x, ga::Random& rng) const noexcept {
        for (std::size_t i = 0; i < n; ++i) {
            if (rng.unit() < 1.0 / double(n)) {
                const double u = rng.unit(), eta_m = 20.0;
                const double dq = (u < 0.5) ? (std::pow(2.0 * u, 1.0 / (eta_m + 1.0)) - 1.0)
                                            : (1.0 - std::pow(2.0 * (1.0 - u), 1.0 / (eta_m + 1.0)));
                x[i] = ga::real::clamp_box(x[i] + dq, 0.0, 1.0);
            }
        }
    }
    void evaluate_multi(ga::View<const double> x, ga::View<double> objs) const noexcept {
        if (kind == MoBench::dtlz2) {
            double g = 0.0;
            for (std::size_t i = 1; i < n; ++i) { const double d = x[i] - 0.5; g += d * d; }
            objs[0] = (1.0 + g) * std::cos(0.5 * PI * x[0]);
            objs[1] = (1.0 + g) * std::sin(0.5 * PI * x[0]);
            return;
        }
        double sum = 0.0;
        for (std::size_t i = 1; i < n; ++i) sum += x[i];
        const double g = 1.0 + 9.0 * sum / double(n - 1);
        const double f1 = x[0];
        if (kind == MoBench::zdt1) objs[1] = g * (1.0 - std::sqrt(f1 / g));
        else if (kind == MoBench::zdt2) objs[1] = g * (1.0 - (f1 / g) * (f1 / g));
        else objs[1] = g * (1.0 - std::sqrt(f1 / g) - (f1 / g) * std::sin(10.0 * PI * f1));
        objs[0] = f1;
    }
};

std::vector<std::array<double, 2>> true_pareto_front(MoBench kind, int M = 1000) {
    std::vector<std::array<double, 2>> pts;
    if (kind == MoBench::zdt1) {
        for (int i = 0; i < M; ++i) { double t = double(i) / (M - 1); pts.push_back({t, 1.0 - std::sqrt(t)}); }
    } else if (kind == MoBench::zdt2) {
        for (int i = 0; i < M; ++i) { double t = double(i) / (M - 1); pts.push_back({t, 1.0 - t * t}); }
    } else if (kind == MoBench::zdt3) {
        std::vector<std::array<double, 2>> raw;
        for (int i = 0; i < M; ++i) {
            double t = double(i) / double(M - 1);
            raw.push_back({t, 1.0 - std::sqrt(t) - t * std::sin(10.0 * PI * t)});
        }
        double min_y = 1e9;
        for (auto const& p : raw) if (p[1] < min_y) { pts.push_back(p); min_y = p[1]; }
    } else {
        for (int i = 0; i < M; ++i) {
            double th = 0.5 * PI * double(i) / (M - 1);
            pts.push_back({std::cos(th), std::sin(th)});
        }
    }
    return pts;
}

// Exact analytical continuous Pareto HV at ref=(1.1, 1.1) for ZDT1/ZDT2/DTLZ2; high-res discretization with error bound for ZDT3 (F01).
void reference_hv_info(MoBench kind, double& ref_hv, const char*& hv_kind, double& disc_err) {
    if (kind == MoBench::zdt1) {
        ref_hv = 1.1 * 1.1 - (1.0 / 3.0);
        hv_kind = "analytical";
        disc_err = 0.0;
    } else if (kind == MoBench::zdt2) {
        ref_hv = 1.1 * 1.1 - (2.0 / 3.0);
        hv_kind = "analytical";
        disc_err = 0.0;
    } else if (kind == MoBench::dtlz2) {
        ref_hv = 1.1 * 1.1 - (PI / 4.0);
        hv_kind = "analytical";
        disc_err = 0.0;
    } else {
        const double hv_4k = hypervolume_2d(true_pareto_front(MoBench::zdt3, 4000), 1.1, 1.1);
        const double hv_40k = hypervolume_2d(true_pareto_front(MoBench::zdt3, 40000), 1.1, 1.1);
        ref_hv = hv_40k;
        hv_kind = "discretized_40000";
        disc_err = std::abs(hv_40k - hv_4k);
    }
}

struct PlanarArmQd {
    using Gene = double;
    static constexpr std::size_t D = 6;
    std::size_t size() const noexcept { return D; }
    std::size_t descriptor_dim() const noexcept { return 2; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const noexcept {
        for (std::size_t i = 0; i < D; ++i) x[i] = rng.unit() * 2.0 * PI - PI;
    }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const noexcept {
        const double alpha = rng.unit();
        for (std::size_t i = 0; i < D; ++i) out[i] = ga::real::clamp_box(a[i] + alpha * (b[i] - a[i]), -PI, PI);
    }
    void mutate(ga::View<double> x, ga::Random& rng) const noexcept {
        for (std::size_t i = 0; i < D; ++i)
            if (rng.unit() < 0.5) x[i] = ga::real::clamp_box(x[i] + rng.normal() * 0.35, -PI, PI);
    }
    double evaluate(ga::View<const double> x, ga::View<double> desc) const noexcept {
        double px = 0.0, py = 0.0, ang = 0.0, mean = 0.0;
        const double seg = 1.0 / double(D);
        for (std::size_t i = 0; i < D; ++i) { ang += x[i]; px += seg * std::cos(ang); py += seg * std::sin(ang); mean += x[i]; }
        mean /= double(D);
        double var = 0.0;
        for (std::size_t i = 0; i < D; ++i) { double d = x[i] - mean; var += d * d; }
        var /= double(D);
        desc[0] = ga::real::clamp_box(0.5 * (px + 1.0), 0.0, 1.0);
        desc[1] = ga::real::clamp_box(0.5 * (py + 1.0), 0.0, 1.0);
        return std::exp(-var);
    }
};

struct DiscreteExhaustiveQd {
    using Gene = int;
    std::size_t size() const noexcept { return 3; }
    std::size_t descriptor_dim() const noexcept { return 2; }
    void initialize(ga::View<int> x, ga::Random& rng, std::size_t) const noexcept {
        x[0] = int(rng.index(8)); x[1] = int(rng.index(8)); x[2] = int(rng.index(16));
    }
    void crossover(ga::View<const int> a, ga::View<const int> b, ga::View<int> out,
                   ga::Random& rng, ga::Budget&) const noexcept {
        for (std::size_t i = 0; i < 3; ++i) out[i] = (rng.next() & 1) ? a[i] : b[i];
    }
    void mutate(ga::View<int> x, ga::Random& rng) const noexcept {
        int dim = int(rng.index(3));
        if (dim < 2) x[dim] = (x[dim] + (rng.next() & 1 ? 1 : 7)) % 8;
        else x[2] = (x[2] + (rng.next() & 1 ? 1 : 15)) % 16;
    }
    double evaluate(ga::View<const int> x, ga::View<double> desc) const noexcept {
        desc[0] = (double(x[0]) + 0.5) / 8.0;
        desc[1] = (double(x[1]) + 0.5) / 8.0;
        const int target = (3 * x[0] + 5 * x[1]) % 16;
        int dist = std::abs(x[2] - target);
        dist = std::min(dist, 16 - dist);
        return 1.0 - double(dist) / 10.0;
    }
};

template<class Prob, class Archive>
void verify_map_elites_archive(Prob const& prob, Archive const& me, std::size_t bins_per_dim) {
    const std::size_t total = me.capacity();
    std::size_t recomputed_filled = 0;
    double recomputed_qd = 0.0;
    double d_chk[2] = {0.0, 0.0};
    for (std::size_t c = 0; c < total; ++c) {
        if (!me.cell_occupied(c)) continue;
        ++recomputed_filled;
        const double f_chk = prob.evaluate(me.cell_genome(c), {d_chk, 2});
        const std::size_t b0 = std::min(bins_per_dim - 1, static_cast<std::size_t>(std::floor(ga::real::clamp_box(d_chk[0], 0.0, 1.0) * double(bins_per_dim))));
        const std::size_t b1 = std::min(bins_per_dim - 1, static_cast<std::size_t>(std::floor(ga::real::clamp_box(d_chk[1], 0.0, 1.0) * double(bins_per_dim))));
        const std::size_t idx = b0 * bins_per_dim + b1;
        if (idx != c) throw std::runtime_error("MAP-Elites archive verification failed: cell index mismatch");
        if (std::abs(f_chk - me.cell_fitness(c)) > 1e-12) throw std::runtime_error("MAP-Elites archive verification failed: fitness mismatch");
        recomputed_qd += std::max(0.0, f_chk);
    }
    if (recomputed_filled != me.filled_cells())
        throw std::runtime_error("MAP-Elites archive verification failed: filled cell count mismatch");
    if (std::abs(recomputed_qd - me.qd_score(0.0)) > 1e-10)
        throw std::runtime_error("MAP-Elites archive verification failed: QD-score mismatch");
}

int cmd_moqd() {
    std::cout << std::setprecision(12)
              << "{\"moead_dim\":10,\"moead_eval_note\":\"MOEA/D HV is evaluated on the final population (60); Random retains all evaluated points.\",\"moead\":[";
    const MoBench benches[4] = {MoBench::zdt1, MoBench::zdt2, MoBench::zdt3, MoBench::dtlz2};
    const char* bnames[4] = {"ZDT1", "ZDT2", "ZDT3", "DTLZ2"};
    bool first = true;
    for (int bi = 0; bi < 4; ++bi) {
        const auto ref_f = true_pareto_front(benches[bi], benches[bi] == MoBench::zdt3 ? 4000 : 1000);
        double true_hv = 0.0, disc_err = 0.0;
        const char* hv_kind = "";
        reference_hv_info(benches[bi], true_hv, hv_kind, disc_err);
        ContinuousMoProblem prob(benches[bi], 10);
        for (std::uint64_t evals : {2000ULL, 6000ULL}) {
            double m_hv = 0, r_hv = 0, m_igd = 0, r_igd = 0, m_f1 = 0, m_f2 = 0;
            std::uint64_t allocs = 0;
            struct MoRun {
                std::uint64_t seed, actual_evals, allocs;
                double m_hv, r_hv, m_igd, r_igd, f1, f2;
            };
            std::vector<MoRun> runs;
            for (std::uint64_t sd = 101; sd <= 105; ++sd) {
                ga::MoeadConfig cfg; cfg.subproblems = 60; cfg.neighborhood = 12; cfg.neighbor_mating_prob = 0.9; cfg.max_replacements = 2;
                ga::MoeaD<ContinuousMoProblem> eng(prob, sd, cfg);
                ga::Budget b(evals);
                const auto a0 = ga::alloc::current();
                eng.run(b);
                const auto al = ga::alloc::current() - a0;
                allocs += al;
                if (eng.evaluations != evals) throw std::runtime_error("MOEA/D evaluation count mismatch");
                std::vector<std::array<double, 2>> front;
                double min0 = 1e9, min1 = 1e9;
                for (std::size_t i = 0; i < eng.population_size(); ++i) {
                    auto ov = eng.member_objectives(i);
                    front.push_back({ov[0], ov[1]});
                    min0 = std::min(min0, ov[0]); min1 = std::min(min1, ov[1]);
                }
                const double hv = hypervolume_2d(front, 1.1, 1.1);
                const double igd = igd_plus_2d(ref_f, front);

                ga::Random rrng(sd + 10000);
                std::vector<double> rx(10), ro(2);
                std::vector<std::array<double, 2>> rpts;
                for (std::uint64_t e = 0; e < evals; ++e) {
                    for (double& v : rx) v = rrng.unit();
                    prob.evaluate_multi({rx.data(), 10}, {ro.data(), 2});
                    rpts.push_back({ro[0], ro[1]});
                }
                const double rhv = hypervolume_2d(rpts, 1.1, 1.1);
                const double rigd = igd_plus_2d(ref_f, rpts);
                m_hv += hv; r_hv += rhv; m_igd += igd; r_igd += rigd; m_f1 += min0; m_f2 += min1;
                runs.push_back({sd, eng.evaluations, al, hv, rhv, igd, rigd, min0, min1});
            }
            if (!first) std::cout << ",";
            first = false;
            std::cout << "{\"benchmark\":\"" << bnames[bi] << "\",\"dim\":10,\"evals\":" << evals
                      << ",\"moead_hv\":" << (m_hv / 5.0) << ",\"rand_hv\":" << (r_hv / 5.0)
                      << ",\"true_hv\":" << true_hv << ",\"true_hv_kind\":\"" << hv_kind << "\""
                      << ",\"true_hv_disc_err\":" << disc_err
                      << ",\"moead_igd_plus\":" << (m_igd / 5.0) << ",\"rand_igd_plus\":" << (r_igd / 5.0)
                      << ",\"ext_f1\":" << (m_f1 / 5.0) << ",\"ext_f2\":" << (m_f2 / 5.0)
                      << ",\"loop_allocations\":" << allocs << ",\"runs\":[";
            for (std::size_t ri = 0; ri < runs.size(); ++ri) {
                if (ri) std::cout << ",";
                auto const& r = runs[ri];
                std::cout << "{\"seed\":" << r.seed << ",\"actual_evals\":" << r.actual_evals
                          << ",\"moead_hv\":" << r.m_hv << ",\"rand_hv\":" << r.r_hv
                          << ",\"moead_igd_plus\":" << r.m_igd << ",\"rand_igd_plus\":" << r.r_igd
                          << ",\"ext_f1\":" << r.f1 << ",\"ext_f2\":" << r.f2
                          << ",\"loop_allocations\":" << r.allocs << "}";
            }
            std::cout << "]}";
        }
    }
    std::cout << "],\"map_elites\":[";
    bool first_m = true;
    {
        DiscreteExhaustiveQd prob;
        // Exhaustive enumeration of all 8*8*16 = 1,024 genotypes to prove exact opt_qd empirically (F04)!
        std::vector<double> exh_best(64, -1e9);
        std::vector<bool> exh_occ(64, false);
        int g0[3]; double d0[2];
        for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) for (int c = 0; c < 16; ++c) {
            g0[0] = a; g0[1] = b; g0[2] = c;
            const double f = prob.evaluate({g0, 3}, {d0, 2});
            const std::size_t ci = std::size_t(a) * 8 + std::size_t(b);
            if (!exh_occ[ci] || f > exh_best[ci]) { exh_occ[ci] = true; exh_best[ci] = f; }
        }
        double exh_opt_qd = 0.0;
        std::size_t exh_opt_filled = 0;
        for (std::size_t c = 0; c < 64; ++c) if (exh_occ[c]) { ++exh_opt_filled; exh_opt_qd += std::max(0.0, exh_best[c]); }

        for (std::uint64_t evals : {500ULL, 2000ULL}) {
            double me_cov = 0, me_qd = 0, me_mq = 0, rs_cov = 0, rs_qd = 0;
            std::uint64_t allocs = 0;
            struct MeRun { std::uint64_t seed, actual_evals, allocs; double mc, mq, mmq, rc, rq; };
            std::vector<MeRun> runs;
            for (std::uint64_t sd = 201; sd <= 205; ++sd) {
                ga::MapElites<DiscreteExhaustiveQd, ga::Objective::maximize> me(prob, sd, 8, 64);
                ga::Budget b(evals);
                const auto a0 = ga::alloc::current();
                me.run(b);
                const auto al = ga::alloc::current() - a0;
                allocs += al;
                if (me.evaluations != evals) throw std::runtime_error("MAP-Elites evaluation count mismatch");
                verify_map_elites_archive(prob, me, 8);
                const double mc = me.coverage() * 100.0;
                const double mq = me.qd_score(0.0);
                const double mmq = mq / double(std::max<std::size_t>(1, me.filled_cells()));

                ga::Random rng(sd + 10000);
                std::vector<double> rf(64, -1e9); std::vector<bool> ro(64, false);
                int g[3]; double d[2];
                for (std::uint64_t e = 0; e < evals; ++e) {
                    prob.initialize({g, 3}, rng, e);
                    double f = prob.evaluate({g, 3}, {d, 2});
                    std::size_t ci = std::size_t(g[0]) * 8 + std::size_t(g[1]);
                    if (!ro[ci] || f > rf[ci]) { ro[ci] = true; rf[ci] = f; }
                }
                std::size_t cnt = 0; double rqd = 0;
                for (std::size_t c = 0; c < 64; ++c) if (ro[c]) { ++cnt; rqd += rf[c]; }
                const double rc = double(cnt) / 64.0 * 100.0;
                me_cov += mc; me_qd += mq; me_mq += mmq; rs_cov += rc; rs_qd += rqd;
                runs.push_back({sd, me.evaluations, al, mc, mq, mmq, rc, rqd});
            }
            if (!first_m) std::cout << ",";
            first_m = false;
            std::cout << "{\"benchmark\":\"discrete-8x8\",\"evals\":" << evals
                      << ",\"opt_qd\":" << exh_opt_qd << ",\"opt_filled_enumerated\":" << exh_opt_filled
                      << ",\"archive_independently_verified\":true"
                      << ",\"me_coverage_pct\":" << (me_cov / 5.0) << ",\"me_qd_score\":" << (me_qd / 5.0)
                      << ",\"me_mean_cell_q\":" << (me_mq / 5.0)
                      << ",\"rand_coverage_pct\":" << (rs_cov / 5.0) << ",\"rand_qd_score\":" << (rs_qd / 5.0)
                      << ",\"loop_allocations\":" << allocs << ",\"runs\":[";
            for (std::size_t ri = 0; ri < runs.size(); ++ri) {
                if (ri) std::cout << ",";
                auto const& r = runs[ri];
                std::cout << "{\"seed\":" << r.seed << ",\"actual_evals\":" << r.actual_evals
                          << ",\"me_coverage_pct\":" << r.mc << ",\"me_qd_score\":" << r.mq
                          << ",\"me_mean_cell_q\":" << r.mmq << ",\"rand_coverage_pct\":" << r.rc
                          << ",\"rand_qd_score\":" << r.rq << ",\"loop_allocations\":" << r.allocs << "}";
            }
            std::cout << "]}";
        }
    }
    {
        PlanarArmQd prob;
        for (std::uint64_t evals : {2000ULL, 10000ULL}) {
            double me_cov = 0, me_qd = 0, me_mq = 0, rs_cov = 0, rs_qd = 0, rs_mq = 0;
            std::uint64_t allocs = 0;
            struct MeRun { std::uint64_t seed, actual_evals, allocs; double mc, mq, mmq, rc, rq, rmq; };
            std::vector<MeRun> runs;
            for (std::uint64_t sd = 201; sd <= 205; ++sd) {
                ga::MapElites<PlanarArmQd, ga::Objective::maximize> me(prob, sd, 20, 200);
                ga::Budget b(evals);
                const auto a0 = ga::alloc::current();
                me.run(b);
                const auto al = ga::alloc::current() - a0;
                allocs += al;
                if (me.evaluations != evals) throw std::runtime_error("MAP-Elites arm evaluation count mismatch");
                verify_map_elites_archive(prob, me, 20);
                const double mc = me.coverage() * 100.0;
                const double mq = me.qd_score(0.0);
                const double mmq = mq / double(std::max<std::size_t>(1, me.filled_cells()));

                ga::Random rng(sd + 10000);
                std::vector<double> rf(400, -1e9); std::vector<bool> ro(400, false);
                double g[6], d[2];
                for (std::uint64_t e = 0; e < evals; ++e) {
                    prob.initialize({g, 6}, rng, e);
                    double f = prob.evaluate({g, 6}, {d, 2});
                    std::size_t b0 = std::min<std::size_t>(19, std::size_t(d[0] * 20.0));
                    std::size_t b1 = std::min<std::size_t>(19, std::size_t(d[1] * 20.0));
                    std::size_t ci = b0 * 20 + b1;
                    if (!ro[ci] || f > rf[ci]) { ro[ci] = true; rf[ci] = f; }
                }
                std::size_t cnt = 0; double rqd = 0;
                for (std::size_t c = 0; c < 400; ++c) if (ro[c]) { ++cnt; rqd += rf[c]; }
                const double rc = double(cnt) / 400.0 * 100.0;
                const double rmq = rqd / double(std::max<std::size_t>(1, cnt));
                me_cov += mc; me_qd += mq; me_mq += mmq; rs_cov += rc; rs_qd += rqd; rs_mq += rmq;
                runs.push_back({sd, me.evaluations, al, mc, mq, mmq, rc, rqd, rmq});
            }
            std::cout << ",{\"benchmark\":\"planar-arm-6dof-20x20\",\"evals\":" << evals
                      << ",\"archive_independently_verified\":true"
                      << ",\"me_coverage_pct\":" << (me_cov / 5.0) << ",\"me_qd_score\":" << (me_qd / 5.0)
                      << ",\"me_mean_cell_q\":" << (me_mq / 5.0)
                      << ",\"rand_coverage_pct\":" << (rs_cov / 5.0) << ",\"rand_qd_score\":" << (rs_qd / 5.0)
                      << ",\"rand_mean_cell_q\":" << (rs_mq / 5.0)
                      << ",\"loop_allocations\":" << allocs << ",\"runs\":[";
            for (std::size_t ri = 0; ri < runs.size(); ++ri) {
                if (ri) std::cout << ",";
                auto const& r = runs[ri];
                std::cout << "{\"seed\":" << r.seed << ",\"actual_evals\":" << r.actual_evals
                          << ",\"me_coverage_pct\":" << r.mc << ",\"me_qd_score\":" << r.mq
                          << ",\"me_mean_cell_q\":" << r.mmq << ",\"rand_coverage_pct\":" << r.rc
                          << ",\"rand_qd_score\":" << r.rq << ",\"rand_mean_cell_q\":" << r.rmq
                          << ",\"loop_allocations\":" << r.allocs << "}";
            }
            std::cout << "]}";
        }
    }
    std::cout << "]}\n";
    return 0;
}

// =========================================================================
// 4. Ranking White-Box Heuristic Coordinate Ascent & 5-Fold CV (G01, G02, G03)
// =========================================================================
struct CountingRanking {
    const problems::RankingCalibration& inner;
    mutable std::uint64_t real_evals = 0;
    mutable problems::RankingCalibration::Scratch scratch;
    struct Workspace {
        problems::RankingCalibration::Scratch scratch;
        std::vector<double> weights;
        std::uint64_t real_evals = 0;
        Workspace(problems::RankingCalibration::Scratch sc, std::size_t f) : scratch(std::move(sc)), weights(f, 0.0) {}
    };
    explicit CountingRanking(const problems::RankingCalibration& r) : inner(r), scratch(r.make_scratch()) {}
    Workspace make_workspace() const { return Workspace(inner.make_scratch(), inner.size()); }
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t d) const noexcept { return inner.lower(d); }
    double upper(std::size_t d) const noexcept { return inner.upper(d); }
    double evaluate(ga::View<const double> w) const { ++real_evals; return inner.evaluate_ndcg(w, scratch); }
    double decode(ga::View<const double> keys, Workspace& ws) const {
        inner.decode_weights(keys, {ws.weights.data(), ws.weights.size()});
        ++ws.real_evals;
        return inner.evaluate_ndcg({ws.weights.data(), ws.weights.size()}, ws.scratch);
    }
};

struct RkRunRes {
    std::vector<double> w;
    double score = 0.0;
    std::uint64_t real_evals = 0;
    std::uint64_t work_ticks = 0;
    std::uint64_t surrogate_queries = 0;
    double ms = 0.0;
    std::uint64_t loop_allocs = 0;
};

// Heuristic coordinate ascent on pairwise hyperplane midpoint intervals:
// - coord-ascent-200: subsampled interval search capped at 200 evaluations (explicitly heuristic).
// - coord-ascent-full: extended midpoint-interval search up to 50,000 evaluations (not exhaustive over exact tie breakpoints).
RkRunRes run_coord_ascent(const problems::RankingCalibration& prob, std::vector<problems::RankingQuery> const& qs,
                          std::size_t F, double lo, double hi, std::uint64_t max_evals, std::uint64_t seed) {
    auto t0 = Clock::now();
    auto sc = prob.make_scratch();
    std::vector<double> w(F, 1.0);
    double best = prob.evaluate_ndcg({w.data(), F}, sc);
    std::uint64_t evals = 1;
    ga::Random rng(seed);
    std::vector<std::size_t> order(F); std::iota(order.begin(), order.end(), 0);
    std::vector<double> bps, mids;
    const auto alloc0 = ga::alloc::current();
    bool improved = true;
    int passes = 0;
    while (improved && evals < max_evals && passes < 10) {
        improved = false; ++passes;
        rng.shuffle(order.data(), F);
        for (std::size_t oi = 0; oi < F && evals < max_evals; ++oi) {
            const std::size_t j = order[oi];
            const double orig_wj = w[j];
            bps.clear(); bps.push_back(lo); bps.push_back(hi); bps.push_back(orig_wj);
            for (auto const& q : qs) {
                std::vector<double> base_s(std::size_t(q.num_docs), 0.0);
                for (int d = 0; d < q.num_docs; ++d) {
                    const double* f = q.features.data() + std::size_t(d) * F;
                    double s = 0.0;
                    for (std::size_t k = 0; k < F; ++k) if (k != j) s += w[k] * f[k];
                    base_s[std::size_t(d)] = s;
                }
                for (int u = 0; u < q.num_docs; ++u) {
                    const double fu = q.features[std::size_t(u) * F + j];
                    for (int v = u + 1; v < q.num_docs; ++v) {
                        if (q.relevance[std::size_t(u)] == q.relevance[std::size_t(v)]) continue;
                        const double df = fu - q.features[std::size_t(v) * F + j];
                        if (std::abs(df) < 1e-12) continue;
                        const double bp = -(base_s[std::size_t(u)] - base_s[std::size_t(v)]) / df;
                        if (bp > lo && bp < hi) bps.push_back(bp);
                    }
                }
            }
            std::sort(bps.begin(), bps.end());
            mids.clear(); mids.push_back(lo);
            for (std::size_t k = 0; k + 1 < bps.size(); ++k)
                if (bps[k + 1] - bps[k] > 1e-7) mids.push_back(0.5 * (bps[k] + bps[k + 1]));
            mids.push_back(hi);
            const std::size_t step = (max_evals <= 500) ? std::max<std::size_t>(1, mids.size() / 16) : 1;
            double best_wj = orig_wj;
            for (std::size_t idx = 0; idx < mids.size() && evals < max_evals; idx += step) {
                w[j] = mids[idx];
                const double val = prob.evaluate_ndcg({w.data(), F}, sc);
                ++evals;
                if (val > best + 1e-12) { best = val; best_wj = w[j]; improved = true; }
            }
            w[j] = best_wj;
        }
    }
    const auto allocs = ga::alloc::current() - alloc0;
    return {w, best, evals, evals, 0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), allocs};
}

RkRunRes run_rk_engine(const problems::RankingCalibration& prob, const std::string& solver,
                       std::uint64_t work, std::uint64_t seed) {
    CountingRanking counted(prob);
    ga::Budget budget(work);
    const std::size_t F = prob.size();
    RkRunRes res;
    res.w.assign(F, 1.0);
    auto t0 = Clock::now();
    if (solver == "lshade") {
        ga::real::LShadeConfig c; c.init_pop = std::min<std::size_t>(64, std::max<std::size_t>(18, 4 * F));
        ga::real::LShade<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        const auto a0 = ga::alloc::current();
        t0 = Clock::now(); opt.run(budget); res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {res.w.data(), F}); res.score = opt.best_score(); res.real_evals = counted.real_evals;
    } else if (solver == "sepcma") {
        ga::real::SepCmaConfig c; c.lambda = std::max<std::size_t>(12, 2 * F);
        ga::real::SepCmaEs<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        const auto a0 = ga::alloc::current();
        t0 = Clock::now(); opt.run(budget); res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {res.w.data(), F}); res.score = opt.best_score(); res.real_evals = counted.real_evals;
    } else if (solver == "bo") {
        ga::surrogate::BayesOpt<CountingRanking, ga::Objective::maximize> opt(counted, seed);
        const auto a0 = ga::alloc::current();
        t0 = Clock::now(); opt.run(budget); res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {res.w.data(), F}); res.score = opt.best_score();
        res.real_evals = counted.real_evals; res.surrogate_queries = opt.surrogate_queries;
    } else if (solver == "sa-lshade") {
        ga::surrogate::SurrogateLShadeConfig c; c.base.init_pop = std::min<std::size_t>(36, std::max<std::size_t>(14, 2 * F)); c.pre_candidates = 5;
        ga::surrogate::SurrogateLShade<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        const auto a0 = ga::alloc::current();
        t0 = Clock::now(); opt.run(budget); res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {res.w.data(), F}); res.score = opt.best_score();
        res.real_evals = counted.real_evals; res.surrogate_queries = opt.surrogate_queries;
    } else if (solver == "sa-sepcma") {
        ga::surrogate::SurrogateSepCmaConfig c; c.base.lambda = std::max<std::size_t>(10, F); c.oversample_factor = 4;
        ga::surrogate::SurrogateSepCmaEs<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        const auto a0 = ga::alloc::current();
        t0 = Clock::now(); opt.run(budget); res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {res.w.data(), F}); res.score = opt.best_score();
        res.real_evals = counted.real_evals; res.surrogate_queries = opt.surrogate_queries;
    } else if (solver == "brkga") {
        using Brkga = ga::real::BrkgaProblem<CountingRanking, ga::Objective::maximize>;
        Brkga brkga(counted);
        ga::Config gcfg; gcfg.population = std::max<std::size_t>(24, 3 * F); gcfg.diversity = true; gcfg.stagnation = 200;
        ga::Engine<Brkga, ga::Objective::maximize> eng(brkga, seed, gcfg);
        const auto a0 = ga::alloc::current();
        t0 = Clock::now(); eng.run(budget); res.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        res.loop_allocs = ga::alloc::current() - a0;
        prob.decode_weights(eng.best(), {res.w.data(), F}); res.score = eng.best_score();
        res.real_evals = eng.workspace().decoder_ws.real_evals;
    } else {
        throw std::invalid_argument("unknown ranking solver: " + solver);
    }
    res.work_ticks = budget.work;
    if (res.real_evals != work) {
        throw std::runtime_error("Ranking exact real_evals check failed for " + solver + ": got " + std::to_string(res.real_evals));
    }
    // Independently verify witness score without touching search counters
    auto vsc = prob.make_scratch();
    const double verified = prob.evaluate_ndcg({res.w.data(), F}, vsc);
    if (std::abs(verified - res.score) > 1e-12)
        throw std::runtime_error("Ranking witness verification mismatch for " + solver);
    return res;
}

int cmd_ranking(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("usage: qual ranking <corpus_path>");
    std::ifstream in(argv[2]);
    int Q, F, top_k;
    if (!(in >> Q >> F >> top_k)) throw std::invalid_argument("failed to read ranking corpus");
    std::vector<problems::RankingQuery> all_q(static_cast<std::size_t>(Q));
    for (int qi = 0; qi < Q; ++qi) {
        int D; in >> D; all_q[qi].num_docs = D;
        all_q[qi].relevance.resize(std::size_t(D)); all_q[qi].features.resize(std::size_t(D) * F);
        for (int d = 0; d < D; ++d) {
            in >> all_q[qi].relevance[d];
            for (int j = 0; j < F; ++j) in >> all_q[qi].features[std::size_t(d) * F + j];
        }
    }
    const std::vector<std::string> all_solvers = {
        "lshade", "sepcma", "brkga", "bo", "sa-lshade", "sa-sepcma", "coord-ascent-200", "coord-ascent-full"
    };
    std::vector<double> unif_q(std::size_t(Q), 0.0);
    {
        std::vector<double> ones(std::size_t(F), 1.0);
        for (int qi = 0; qi < Q; ++qi) {
            problems::RankingCalibration sq(std::size_t(F), {all_q[qi]}, top_k, -1.0, 10.0);
            auto sc = sq.make_scratch();
            unif_q[qi] = sq.evaluate_ndcg({ones.data(), std::size_t(F)}, sc);
        }
    }
    const double unif_mean = std::accumulate(unif_q.begin(), unif_q.end(), 0.0) / double(Q);
    const problems::RankingCalibration full_prob(std::size_t(F), all_q, top_k, -1.0, 10.0);

    std::cout << std::setprecision(15) << "{\"uniform_ndcg\":" << unif_mean
              << ",\"num_queries\":" << Q << ",\"num_features\":" << F << ",\"top_k\":" << top_k
              << ",\"coord_ascent_note\":\"coord-ascent-200 uses subsampled pairwise hyperplane midpoint intervals (explicitly heuristic); coord-ascent-full scans all midpoint intervals >1e-7 up to 50k evals.\""
              << ",\"full_50q\":[";
    for (std::size_t si = 0; si < all_solvers.size(); ++si) {
        auto const& s = all_solvers[si];
        double sc_sum = 0, ms_sum = 0, ev_sum = 0;
        std::uint64_t alloc_sum = 0;
        std::vector<std::pair<std::uint64_t, RkRunRes>> runs;
        for (std::uint64_t sd = 501; sd <= 505; ++sd) {
            RkRunRes r = (s == "coord-ascent-200" || s == "coord-ascent-full")
                ? run_coord_ascent(full_prob, all_q, std::size_t(F), -1.0, 10.0, s == "coord-ascent-200" ? 200ULL : 50000ULL, sd)
                : run_rk_engine(full_prob, s, 200, sd);
            sc_sum += r.score; ms_sum += r.ms; ev_sum += double(r.real_evals); alloc_sum += r.loop_allocs;
            runs.push_back({sd, std::move(r)});
        }
        if (si) std::cout << ",";
        std::cout << "{\"solver\":\"" << s << "\",\"mean_ndcg\":" << (sc_sum / 5.0)
                  << ",\"mean_evals\":" << (ev_sum / 5.0) << ",\"mean_ms\":" << (ms_sum / 5.0)
                  << ",\"loop_allocations\":" << alloc_sum << ",\"runs\":[";
        for (std::size_t ri = 0; ri < runs.size(); ++ri) {
            if (ri) std::cout << ",";
            auto const& [sd, r] = runs[ri];
            std::cout << "{\"seed\":" << sd << ",\"ndcg\":" << r.score
                      << ",\"real_evals\":" << r.real_evals << ",\"work_ticks\":" << r.work_ticks
                      << ",\"surrogate_queries\":" << r.surrogate_queries << ",\"ms\":" << r.ms
                      << ",\"loop_allocations\":" << r.loop_allocs << "}";
        }
        std::cout << "]}";
    }

    // 5-Fold Cross-Validation with per-query grouped paired comparison vs BOTH uniform AND coord-ascent-200 (G02, G03)!
    struct CvSummary {
        std::string solver;
        double tr_mean = 0.0, te_mean = 0.0, fold_std = 0.0, mean_evals = 0.0;
        std::uint64_t min_evals = 0, max_evals = 0, loop_allocs = 0;
        int w_unif = 0, t_unif = 0, l_unif = 0;
        std::vector<double> fold_te;
        std::array<double, 3> seed_te{};
        std::vector<double> per_query_te; // length Q, averaged over 3 seeds per held-out query
        struct FoldSeedRun { int fold; std::uint64_t seed, real_evals, work_ticks, allocs; double train_ndcg, test_ndcg; };
        std::vector<FoldSeedRun> runs;
    };
    std::vector<CvSummary> cv_all(all_solvers.size());
    std::size_t coord200_idx = 0;
    for (std::size_t si = 0; si < all_solvers.size(); ++si) {
        auto const& s = all_solvers[si];
        if (s == "coord-ascent-200") coord200_idx = si;
        auto& cv = cv_all[si];
        cv.solver = s;
        cv.per_query_te.assign(std::size_t(Q), 0.0);
        cv.min_evals = std::numeric_limits<std::uint64_t>::max();
        double tr_sum = 0, te_sum = 0, ev_sum = 0;
        for (int fold = 0; fold < 5; ++fold) {
            std::vector<problems::RankingQuery> tr_q, te_q;
            std::vector<int> te_idx;
            for (int qi = 0; qi < Q; ++qi) {
                if (qi % 5 == fold) { te_q.push_back(all_q[qi]); te_idx.push_back(qi); }
                else tr_q.push_back(all_q[qi]);
            }
            const problems::RankingCalibration tr_prob(std::size_t(F), tr_q, top_k, -1.0, 10.0);
            const problems::RankingCalibration te_prob(std::size_t(F), te_q, top_k, -1.0, 10.0);
            auto te_sc = te_prob.make_scratch();
            double f_te = 0.0;
            std::vector<double> q_seed_sum(te_q.size(), 0.0);
            for (int sidx = 0; sidx < 3; ++sidx) {
                const std::uint64_t sd = 501 + std::uint64_t(sidx);
                RkRunRes r = (s == "coord-ascent-200" || s == "coord-ascent-full")
                    ? run_coord_ascent(tr_prob, tr_q, std::size_t(F), -1.0, 10.0, s == "coord-ascent-200" ? 200ULL : 50000ULL, sd)
                    : run_rk_engine(tr_prob, s, 200, sd);
                const double te_val = te_prob.evaluate_ndcg({r.w.data(), std::size_t(F)}, te_sc);
                tr_sum += r.score; te_sum += te_val; f_te += te_val; ev_sum += double(r.real_evals);
                cv.seed_te[std::size_t(sidx)] += te_val / 5.0;
                cv.min_evals = std::min(cv.min_evals, r.real_evals);
                cv.max_evals = std::max(cv.max_evals, r.real_evals);
                cv.loop_allocs += r.loop_allocs;
                cv.runs.push_back({fold, sd, r.real_evals, r.work_ticks, r.loop_allocs, r.score, te_val});
                for (std::size_t k = 0; k < te_q.size(); ++k) {
                    problems::RankingCalibration sq(std::size_t(F), {te_q[k]}, top_k, -1.0, 10.0);
                    auto ssc = sq.make_scratch();
                    q_seed_sum[k] += sq.evaluate_ndcg({r.w.data(), std::size_t(F)}, ssc);
                }
            }
            for (std::size_t k = 0; k < te_q.size(); ++k) {
                const double qv = q_seed_sum[k] / 3.0;
                cv.per_query_te[std::size_t(te_idx[k])] = qv;
                if (qv > unif_q[std::size_t(te_idx[k])] + 1e-9) ++cv.w_unif;
                else if (qv < unif_q[std::size_t(te_idx[k])] - 1e-9) ++cv.l_unif;
                else ++cv.t_unif;
            }
            cv.fold_te.push_back(f_te / 3.0);
        }
        cv.tr_mean = tr_sum / 15.0;
        cv.te_mean = te_sum / 15.0;
        cv.mean_evals = ev_sum / 15.0;
        double var = 0.0;
        for (double v : cv.fold_te) var += (v - cv.te_mean) * (v - cv.te_mean);
        cv.fold_std = std::sqrt(var / 5.0);
    }

    std::cout << "],\"cv_5fold\":[";
    const auto& ref_q = cv_all[coord200_idx].per_query_te;
    for (std::size_t si = 0; si < cv_all.size(); ++si) {
        auto const& cv = cv_all[si];
        int w_c = 0, t_c = 0, l_c = 0;
        std::vector<double> diffs(std::size_t(Q), 0.0);
        double d_sum = 0.0;
        for (int qi = 0; qi < Q; ++qi) {
            const double d = cv.per_query_te[std::size_t(qi)] - ref_q[std::size_t(qi)];
            diffs[std::size_t(qi)] = d;
            d_sum += d;
            if (d > 1e-9) ++w_c;
            else if (d < -1e-9) ++l_c;
            else ++t_c;
        }
        const double d_mean = d_sum / double(Q);
        double d_var = 0.0;
        for (double d : diffs) d_var += (d - d_mean) * (d - d_mean);
        const double paired_se = std::sqrt((d_var / double(std::max(1, Q - 1))) / double(Q));
        // Deterministic 2,000-resample query-grouped paired bootstrap 95% CI
        ga::Random brng(20260601 + si);
        std::vector<double> boot(2000, 0.0);
        for (int b = 0; b < 2000; ++b) {
            double bs = 0.0;
            for (int qi = 0; qi < Q; ++qi) bs += diffs[brng.index(std::size_t(Q))];
            boot[std::size_t(b)] = bs / double(Q);
        }
        std::sort(boot.begin(), boot.end());
        const double ci_lo = boot[50], ci_hi = boot[1949];

        if (si) std::cout << ",";
        std::cout << "{\"solver\":\"" << cv.solver << "\",\"train_ndcg\":" << cv.tr_mean
                  << ",\"test_ndcg\":" << cv.te_mean << ",\"test_fold_std\":" << cv.fold_std
                  << ",\"mean_real_evals\":" << cv.mean_evals
                  << ",\"min_real_evals\":" << cv.min_evals << ",\"max_real_evals\":" << cv.max_evals
                  << ",\"loop_allocations\":" << cv.loop_allocs
                  << ",\"wins_vs_uniform\":" << cv.w_unif << ",\"ties_vs_uniform\":" << cv.t_unif << ",\"losses_vs_uniform\":" << cv.l_unif
                  << ",\"wins_vs_coord200\":" << w_c << ",\"ties_vs_coord200\":" << t_c << ",\"losses_vs_coord200\":" << l_c
                  << ",\"mean_diff_vs_coord200\":" << d_mean << ",\"paired_se_vs_coord200\":" << paired_se
                  << ",\"boot_ci95_low_vs_coord200\":" << ci_lo << ",\"boot_ci95_high_vs_coord200\":" << ci_hi
                  << ",\"fold_test_ndcg\":[";
        for (std::size_t f = 0; f < cv.fold_te.size(); ++f) { if (f) std::cout << ","; std::cout << cv.fold_te[f]; }
        std::cout << "],\"seed_test_ndcg\":[" << cv.seed_te[0] << "," << cv.seed_te[1] << "," << cv.seed_te[2]
                  << "],\"per_query_test_ndcg\":[";
        for (int qi = 0; qi < Q; ++qi) { if (qi) std::cout << ","; std::cout << cv.per_query_te[std::size_t(qi)]; }
        std::cout << "],\"runs\":[";
        for (std::size_t ri = 0; ri < cv.runs.size(); ++ri) {
            if (ri) std::cout << ",";
            auto const& r = cv.runs[ri];
            std::cout << "{\"fold\":" << r.fold << ",\"seed\":" << r.seed
                      << ",\"real_evals\":" << r.real_evals << ",\"work_ticks\":" << r.work_ticks
                      << ",\"train_ndcg\":" << r.train_ndcg << ",\"test_ndcg\":" << r.test_ndcg
                      << ",\"loop_allocations\":" << r.allocs << "}";
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
    return 0;
}

// =========================================================================
// 5. GCP Fixed-State Pure Kernel Microbenchmark (D02)
// =========================================================================
int cmd_gcp_micro() {
    struct Case { const char* name; int V; int K; double conf_frac; int reps; };
    const Case cases[] = {
        {"V500-K48-conf50pct", 500, 48, 0.50, 2000},
        {"V500-K48-conf10pct", 500, 48, 0.10, 4000},
        {"V500-K48-conf2pct",  500, 48, 0.02, 8000},
        {"V1000-K10-conf10pct", 1000, 10, 0.10, 6000},
        {"V1000-K10-conf1pct",  1000, 10, 0.01, 12000},
    };
    std::cout << std::setprecision(10) << "[";
    for (std::size_t ci = 0; ci < 5; ++ci) {
        auto const& cs = cases[ci];
        ga::Random rng(7700 + ci);
        std::vector<int> x(std::size_t(cs.V), 0);
        std::vector<int> adj_col(std::size_t(cs.V) * std::size_t(cs.K), 0);
        std::vector<int> tabu(std::size_t(cs.V) * std::size_t(cs.K), 0);
        std::vector<int> conf_verts;
        const int target_conf = std::max(1, int(std::llround(double(cs.V) * cs.conf_frac)));
        for (int v = 0; v < cs.V; ++v) {
            x[std::size_t(v)] = int(rng.index(std::size_t(cs.K)));
            for (int c = 0; c < cs.K; ++c) {
                adj_col[std::size_t(v) * cs.K + c] = int(rng.index(6));
                tabu[std::size_t(v) * cs.K + c] = (rng.unit() < 0.2) ? 100 : 0;
            }
            if (v < target_conf) {
                adj_col[std::size_t(v) * cs.K + x[std::size_t(v)]] = 1 + int(rng.index(4));
                conf_verts.push_back(v);
            } else {
                adj_col[std::size_t(v) * cs.K + x[std::size_t(v)]] = 0;
            }
        }
        const int iter = 50, cur_conf = target_conf * 2, best_conf = cur_conf - 2;
        volatile std::int64_t sink = 0;

        auto t0 = Clock::now();
        int base_best_delta = 0;
        for (int rep = 0; rep < cs.reps; ++rep) {
            int bd = std::numeric_limits<int>::max(), fbd = std::numeric_limits<int>::max();
            for (int v = 0; v < cs.V; ++v) {
                const int oc = x[std::size_t(v)];
                const int* row = adj_col.data() + std::size_t(v) * cs.K;
                const int vc = row[oc];
                if (vc == 0) continue;
                const int* trow = tabu.data() + std::size_t(v) * cs.K;
                for (int c = 0; c < cs.K; ++c) if (c != oc) {
                    const int d = row[c] - vc;
                    const bool is_t = (trow[c] > iter);
                    if (!is_t || (cur_conf + d < best_conf)) { if (d < bd) bd = d; }
                    else { if (d < fbd) fbd = d; }
                }
            }
            base_best_delta = (bd < std::numeric_limits<int>::max()) ? bd : fbd;
            sink += base_best_delta;
        }
        const double base_ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / double(cs.reps);

        auto t1 = Clock::now();
        int opt_best_delta = 0;
        for (int rep = 0; rep < cs.reps; ++rep) {
            int bd = std::numeric_limits<int>::max(), fbd = std::numeric_limits<int>::max();
            for (int v : conf_verts) {
                const int oc = x[std::size_t(v)];
                const int* row = adj_col.data() + std::size_t(v) * cs.K;
                const int vc = row[oc];
                const int* trow = tabu.data() + std::size_t(v) * cs.K;
                for (int c = 0; c < cs.K; ++c) if (c != oc) {
                    const int d = row[c] - vc;
                    if (d > bd && d > fbd) continue;
                    const bool is_t = (trow[c] > iter);
                    if (!is_t || (cur_conf + d < best_conf)) { if (d < bd) bd = d; }
                    else { if (d < fbd) fbd = d; }
                }
            }
            opt_best_delta = (bd < std::numeric_limits<int>::max()) ? bd : fbd;
            sink += opt_best_delta;
        }
        const double opt_ns = std::chrono::duration<double, std::nano>(Clock::now() - t1).count() / double(cs.reps);
        if (base_best_delta != opt_best_delta || sink == std::numeric_limits<std::int64_t>::min())
            throw std::runtime_error("GCP microbenchmark delta mismatch");
        if (ci) std::cout << ",";
        std::cout << "{\"case\":\"" << cs.name << "\",\"V\":" << cs.V << ",\"K\":" << cs.K
                  << ",\"conf_verts\":" << target_conf
                  << ",\"base_scan_ns\":" << base_ns << ",\"opt_scan_ns\":" << opt_ns
                  << ",\"kernel_speedup\":" << (base_ns / std::max(1e-9, opt_ns)) << "}";
    }
    std::cout << "]\n";
    return 0;
}

// =========================================================================
// 6. PFSP Probe & Early-Pruning Decomposition (E03)
// =========================================================================
int cmd_pfsp_decomp() {
    int n = 0, m = 0;
    if (!(std::cin >> n >> m)) throw std::invalid_argument("failed to read PFSP header from stdin");
    std::vector<int> p(std::size_t(n) * std::size_t(m));
    for (int i = 0; i < n * m; ++i) if (!(std::cin >> p[std::size_t(i)])) throw std::invalid_argument("truncated PFSP");
    problems::Pfsp pf(n, m, p);
    std::uint64_t probes = 0, examined = 0, pruned = 0, moves = 0, dp_rows_opt = 0, dp_rows_naive = 0;
    for (std::uint64_t sd = 201; sd <= 205; ++sd) {
        ga::Random rng(sd);
        auto ws = pf.make_workspace();
        std::vector<int> seq(static_cast<std::size_t>(n));
        pf.initialize({seq.data(), std::size_t(n)}, ws, rng, 1);
        double cost = pf.evaluate({seq.data(), std::size_t(n)}, ws);
        ga::Budget b(50000);
        // Account for initial full forward+backward DP build (2 * n rows) performed on improve_observed entry
        dp_rows_opt += static_cast<std::uint64_t>(2 * n);
        pf.improve_observed({seq.data(), std::size_t(n)}, cost, ws, rng, b,
            [&](int, int old_pos, int best_pos, int, int, int ex, int pr, problems::Pfsp::Workspace const&) {
                ++probes;
                examined += static_cast<std::uint64_t>(ex);
                pruned += static_cast<std::uint64_t>(pr);
                dp_rows_opt += static_cast<std::uint64_t>(n - 1);
                dp_rows_naive += static_cast<std::uint64_t>(2 * (n - 1));
                if (best_pos >= 0) {
                    ++moves;
                    const int lo = std::min(old_pos, best_pos), hi = std::max(old_pos, best_pos);
                    dp_rows_opt += static_cast<std::uint64_t>((n - lo) + (hi + 1));
                }
            });
    }
    const double prune_pct = 100.0 * double(pruned) / double(std::max<std::uint64_t>(1, examined));
    const double dp_saved_pct = 100.0 * (1.0 - double(dp_rows_opt) / double(std::max<std::uint64_t>(1, dp_rows_naive)));
    std::cout << std::setprecision(10)
              << "{\"n\":" << n << ",\"m\":" << m << ",\"probes\":" << probes
              << ",\"positions_examined\":" << examined << ",\"positions_early_pruned\":" << pruned
              << ",\"early_prune_pct\":" << prune_pct << ",\"moves_accepted\":" << moves
              << ",\"dp_rows_opt\":" << dp_rows_opt << ",\"dp_rows_naive\":" << dp_rows_naive
              << ",\"dp_rows_saved_pct\":" << dp_saved_pct << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: qual <tsp|surrogate|moqd|ranking|gcp_micro|pfsp_decomp> ...");
        const std::string cmd = argv[1];
        if (cmd == "tsp") return cmd_tsp(argc, argv);
        if (cmd == "surrogate") return cmd_surrogate();
        if (cmd == "moqd") return cmd_moqd();
        if (cmd == "ranking") return cmd_ranking(argc, argv);
        if (cmd == "gcp_micro") return cmd_gcp_micro();
        if (cmd == "pfsp_decomp") return cmd_pfsp_decomp();
        throw std::invalid_argument("unknown subcommand: " + cmd);
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
