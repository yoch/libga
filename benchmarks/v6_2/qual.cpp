#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "problems/gcp.hpp"
#include "problems/maxsat.hpp"
#include "problems/pfsp.hpp"
#include "problems/qap.hpp"
#include "problems/tsp.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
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

std::vector<problems::Point> make_tsp_dist(const std::string& dist, int n, std::uint64_t seed) {
    ga::Random rng(seed);
    std::vector<problems::Point> pts(static_cast<std::size_t>(n));
    if (dist == "uniform") {
        for (int i = 0; i < n; ++i) pts[static_cast<std::size_t>(i)] = {rng.unit() * 10000.0, rng.unit() * 10000.0};
    } else if (dist == "clustered") {
        double cx[10], cy[10];
        for (int c = 0; c < 10; ++c) { cx[c] = rng.unit() * 10000.0; cy[c] = rng.unit() * 10000.0; }
        for (int i = 0; i < n; ++i) {
            const int c = int(rng.index(10));
            pts[static_cast<std::size_t>(i)] = {cx[c] + rng.normal() * 80.0, cy[c] + rng.normal() * 80.0};
        }
    } else if (dist == "collinear") {
        for (int i = 0; i < n; ++i) pts[static_cast<std::size_t>(i)] = {rng.unit() * 10000.0, 0.0};
    } else if (dist == "anisotropic") {
        for (int i = 0; i < n; ++i) pts[static_cast<std::size_t>(i)] = {rng.unit() * 1000000.0, rng.unit() * 1000.0};
    } else if (dist == "coincident") {
        for (int i = 0; i < n; ++i) pts[static_cast<std::size_t>(i)] = {500.0, 500.0};
    } else if (dist == "single_outlier") {
        for (int i = 0; i < n - 1; ++i) pts[static_cast<std::size_t>(i)] = {rng.unit() * 100.0, rng.unit() * 100.0};
        pts[static_cast<std::size_t>(n - 1)] = {1e7, 1e7};
    } else {
        throw std::invalid_argument("unknown TSP distribution: " + dist);
    }
    return pts;
}

std::uint64_t tour_fingerprint(ga::ConstGenes x) noexcept {
    std::uint64_t h = UINT64_C(0xcbf29ce484222325);
    for (std::size_t i = 0; i < x.size; ++i) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(x[i])) + (static_cast<std::uint64_t>(i) << 32);
        h *= UINT64_C(0x100000001b3);
    }
    return h;
}

// 1. TSP Build Multi-Rep & Adaptive Builder Diagnostics (C03, C04)
int cmd_tsp_build(int argc, char** argv) {
    if (argc < 5) throw std::invalid_argument("usage: qual tsp_build <dist> <n> <reps>");
    const std::string dist = argv[2];
    const int n = std::stoi(argv[3]);
    const int reps = std::stoi(argv[4]);
    const auto pts = make_tsp_dist(dist, n, 950000 + std::uint64_t(n));
    problems::TspConfig cfg;
    cfg.neighbours = 24;

    // 1 untimed warmup build to stabilize page cache / frequency before measured reps
    {
        const problems::Tsp warm(pts, false, cfg);
        (void)warm.is_sparse();
    }

    std::vector<double> ms_list;
    ms_list.reserve(static_cast<std::size_t>(reps));
    std::unique_ptr<problems::Tsp> last_tsp;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        last_tsp = std::make_unique<problems::Tsp>(pts, false, cfg);
        const auto t1 = Clock::now();
        ms_list.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    std::cout << std::setprecision(12) << "{\"distribution\":\"" << dist << "\",\"n\":" << n
              << ",\"reps_ms\":[";
    for (std::size_t i = 0; i < ms_list.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << ms_list[i];
    }
    std::cout << "]";
#ifdef V62_OPT
    const auto& st = last_tsp->sparse_build_stats();
    const char* bname = (st.builder == problems::Tsp::SparseBuilder::coincident_fast) ? "coincident_fast"
                      : (st.builder == problems::Tsp::SparseBuilder::uniform_grid) ? "uniform_grid"
                      : (st.builder == problems::Tsp::SparseBuilder::kdtree) ? "kdtree" : "dense";
    std::cout << ",\"builder\":\"" << bname << "\""
              << ",\"aspect_ratio\":" << (std::isfinite(st.aspect_ratio) ? st.aspect_ratio : -1.0)
              << ",\"grid_dim\":" << st.grid_dim
              << ",\"max_cell_occupancy\":" << st.max_cell_occupancy
              << ",\"nonempty_cells\":" << st.nonempty_cells
              << ",\"kd_depth\":" << st.kd_depth
              << ",\"kd_nodes\":" << st.kd_nodes
              << ",\"kd_leaves\":" << st.kd_leaves
              << ",\"kd_nodes_visited\":" << st.kd_nodes_visited
              << ",\"kd_leaves_visited\":" << st.kd_leaves_visited
              << ",\"dist_evals\":" << st.dist_evals
              << ",\"sq_rejected\":" << st.sq_rejected
              << ",\"top_insertions\":" << st.top_insertions;
#else
    std::cout << ",\"builder\":\"v61_uniform_grid\"";
#endif
    std::cout << "}\n";
    return 0;
}

// 2. TSP Fixed-Work Cross-Version Equivalence (A04, G01)
int cmd_tsp_fixed(int argc, char** argv) {
    if (argc < 6) throw std::invalid_argument("usage: qual tsp_fixed <dist> <n> <work> <seed>");
    const std::string dist = argv[2];
    const int n = std::stoi(argv[3]);
    const std::uint64_t work = std::stoull(argv[4]);
    const std::uint64_t seed = std::stoull(argv[5]);
    const auto pts = make_tsp_dist(dist, n, 950000 + std::uint64_t(n));
    problems::TspConfig tcfg;
    tcfg.neighbours = 24;
    const problems::Tsp tsp(pts, false, tcfg);

    ga::Config gcfg;
    gcfg.population = 10;
    gcfg.crowding = true;
    gcfg.renewal = true;
    ga::Engine<const problems::Tsp> eng(tsp, seed, gcfg);
    const auto a0 = ga::alloc::current();
    // Run 5 deterministic fixed-work slices to record an ordered evolutionary checkpoint fingerprint (R2-C04).
    std::uint64_t step_fp = UINT64_C(0x517cc1b727220a95);
    std::uint64_t work_done = 0;
    const std::uint64_t slice_w = work / 5;
    for (int s = 0; s < 5; ++s) {
        const std::uint64_t w = (s == 4) ? (work - work_done) : slice_w;
        ga::Budget bs(w);
        eng.run(bs);
        work_done += bs.work;
        const double sc = eng.best_score();
        std::uint64_t sbits = 0;
        std::memcpy(&sbits, &sc, sizeof(sbits));
        step_fp = ga::mix64(step_fp ^ sbits);
        step_fp = ga::mix64(step_fp ^ tour_fingerprint(eng.best()));
        step_fp = ga::mix64(step_fp ^ (eng.stats.children * UINT64_C(0x9e3779b97f4a7c15))
                            ^ (eng.stats.accepted << 17) ^ (eng.stats.improvements << 33));
    }
    const auto allocs = ga::alloc::current() - a0;

    // Fingerprint ALL N vertices' exact neighbor city IDs AND bit-exact neighbor distances
    std::uint64_t nb_fp = UINT64_C(0x9e3779b97f4a7c15);
    const int k_nb = tsp.num_neighbours();
    for (int u = 0; u < n; ++u) {
        for (int q = 0; q < k_nb; ++q) {
            const int v = tsp.neighbour_city(u, q);
            const double d = tsp.neighbour_dist(u, q);
            std::uint64_t dbits = 0;
            std::memcpy(&dbits, &d, sizeof(dbits));
            nb_fp ^= ga::mix64((static_cast<std::uint64_t>(u) << 32) ^ (static_cast<std::uint64_t>(q) << 16)
                               ^ static_cast<std::uint64_t>(v));
            nb_fp = ga::mix64(nb_fp ^ dbits);
        }
    }

    std::cout << std::setprecision(17)
              << "{\"distribution\":\"" << dist << "\",\"n\":" << n << ",\"work\":" << work
              << ",\"seed\":" << seed
              << ",\"best_length\":" << eng.best_score()
              << ",\"tour_fp\":" << tour_fingerprint(eng.best())
              << ",\"step_fp\":" << step_fp
              << ",\"nb_fp\":" << nb_fp
              << ",\"children\":" << eng.stats.children
              << ",\"accepted\":" << eng.stats.accepted
              << ",\"improvements\":" << eng.stats.improvements
              << ",\"work_done\":" << work_done
              << ",\"loop_allocations\":" << allocs << "}\n";
    return 0;
}

// 3. TSP Timed Search vs E2E Budget & Overshoot Phase Decomposition (G01, G02)
int cmd_tsp_timed(int argc, char** argv) {
    if (argc < 7) throw std::invalid_argument("usage: qual tsp_timed <dist> <n> <seconds> <seed> <e2e_mode>");
    const std::string dist = argv[2];
    const int n = std::stoi(argv[3]);
    const double secs = std::stod(argv[4]);
    const std::uint64_t seed = std::stoull(argv[5]);
    const bool e2e_mode = (std::stoi(argv[6]) != 0);
    const auto pts = make_tsp_dist(dist, n, 950000 + std::uint64_t(n));

    const auto t_start = Clock::now();
    problems::TspConfig tcfg;
    tcfg.neighbours = 24;
    const problems::Tsp tsp(pts, false, tcfg);
    const auto t_built = Clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t_built - t_start).count();

    ga::Config gcfg;
    gcfg.population = 24;
    gcfg.crowding = true;
    gcfg.renewal = true;
    gcfg.stagnation = 450;
    ga::Engine<const problems::Tsp> eng(tsp, seed, gcfg);
    const auto t_run0 = Clock::now();
    const auto a0 = ga::alloc::current();
    ga::Budget b(e2e_mode ? t_start : t_run0, secs);
    eng.run(b);
    const auto t_run1 = Clock::now();
    const auto allocs = ga::alloc::current() - a0;

    const double search_ms = std::chrono::duration<double, std::milli>(t_run1 - t_run0).count();
    const double total_ms = std::chrono::duration<double, std::milli>(t_run1 - t_start).count();
    const double ref_ms = e2e_mode ? total_ms : search_ms;
    const double overshoot_ms = std::max(0.0, ref_ms - secs * 1000.0);
    const char* stop_phase = (eng.stats.children == 0) ? "engine_initialize" : "evolution_loop";

    std::cout << std::setprecision(12)
              << "{\"distribution\":\"" << dist << "\",\"n\":" << n << ",\"seconds\":" << secs
              << ",\"seed\":" << seed << ",\"e2e_mode\":" << (e2e_mode ? "true" : "false")
              << ",\"build_ms\":" << build_ms
              << ",\"search_ms\":" << search_ms
              << ",\"total_e2e_ms\":" << total_ms
              << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"stop_phase\":\"" << stop_phase << "\""
              << ",\"best_length\":" << eng.best_score()
              << ",\"children\":" << eng.stats.children
              << ",\"rss_mib\":" << peak_rss_mib()
              << ",\"loop_allocations\":" << allocs << "}\n";
    return 0;
}

// 4. Continuous Surrogate Benchmarks (matching v6_1/qual.cpp exactly)
struct Hartmann6 {
    static constexpr std::size_t D = 6;
    std::size_t size() const noexcept { return D; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
        static constexpr double A[4][6] = {
            {10, 3, 17, 3.5, 1.7, 8},
            {0.05, 10, 17, 0.1, 8, 14},
            {3, 3.5, 1.7, 10, 17, 8},
            {17, 8, 0.05, 10, 0.1, 14}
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
                inner += A[i][j] * d * d;
            }
            outer += alpha[i] * std::exp(-inner);
        }
        return -outer;
    }
};

struct Ackley10 {
    static constexpr std::size_t D = 10;
    std::size_t size() const noexcept { return D; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s1 = 0.0, s2 = 0.0;
        for (std::size_t i = 0; i < D; ++i) {
            const double z = x[i] - 0.7;
            s1 += z * z;
            s2 += std::cos(2.0 * PI * z);
        }
        return -20.0 * std::exp(-0.2 * std::sqrt(s1 / double(D))) - std::exp(s2 / double(D)) + 20.0 + std::exp(1.0);
    }
};

struct Rosenbrock10 {
    static constexpr std::size_t D = 10;
    std::size_t size() const noexcept { return D; }
    double lower(std::size_t) const noexcept { return -2.0; }
    double upper(std::size_t) const noexcept { return 2.5; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < D; ++i) {
            const double a = x[i + 1] - x[i] * x[i];
            const double b = 1.0 - x[i];
            s += 100.0 * a * a + b * b;
        }
        return s;
    }
};

struct Oscillator8 {
    static constexpr std::size_t D = 8;
    std::array<double, 40> target{};
    Oscillator8() {
        const double p[8] = {1.8, 1.3, 0.9, 0.25, 0.35, 0.15, 0.8, 1.1};
        simulate(p, target);
    }
    static void simulate(const double* p, std::array<double, 40>& out) noexcept {
        const double k1 = p[0], k2 = p[1], kc = p[2], c1 = p[3], c2 = p[4], b = p[5], A = p[6], w = p[7];
        double y0 = 1.0, y1 = 0.0, y2 = -0.5, y3 = 0.0;
        const double dt = 0.05;
        auto deriv = [&](double t, double a0, double a1, double a2, double a3,
                         double& d0, double& d1, double& d2, double& d3) noexcept {
            d0 = a1;
            d1 = -k1 * a0 - c1 * a1 - b * a0 * a0 * a0 + kc * (a2 - a0) + A * std::sin(w * t);
            d2 = a3;
            d3 = -k2 * a2 - c2 * a3 - b * a2 * a2 * a2 + kc * (a0 - a2);
        };
        for (int step = 0; step < 200; ++step) {
            const double t = step * dt;
            double k10, k11, k12, k13, k20, k21, k22, k23, k30, k31, k32, k33, k40, k41, k42, k43;
            deriv(t, y0, y1, y2, y3, k10, k11, k12, k13);
            deriv(t + 0.5 * dt, y0 + 0.5 * dt * k10, y1 + 0.5 * dt * k11, y2 + 0.5 * dt * k12, y3 + 0.5 * dt * k13, k20, k21, k22, k23);
            deriv(t + 0.5 * dt, y0 + 0.5 * dt * k20, y1 + 0.5 * dt * k21, y2 + 0.5 * dt * k22, y3 + 0.5 * dt * k23, k30, k31, k32, k33);
            deriv(t + dt, y0 + dt * k30, y1 + dt * k31, y2 + dt * k32, y3 + dt * k33, k40, k41, k42, k43);
            y0 += (dt / 6.0) * (k10 + 2.0 * k20 + 2.0 * k30 + k40);
            y1 += (dt / 6.0) * (k11 + 2.0 * k21 + 2.0 * k31 + k41);
            y2 += (dt / 6.0) * (k12 + 2.0 * k22 + 2.0 * k32 + k42);
            y3 += (dt / 6.0) * (k13 + 2.0 * k23 + 2.0 * k33 + k43);
            if (!std::isfinite(y0) || !std::isfinite(y2) || std::abs(y0) > 1e6 || std::abs(y2) > 1e6) {
                for (std::size_t q = 0; q < 40; ++q) out[q] = 1e6;
                return;
            }
            if ((step + 1) % 5 == 0) out[std::size_t((step + 1) / 5 - 1)] = y0;
        }
    }
    std::size_t size() const noexcept { return D; }
    double lower(std::size_t j) const noexcept { static constexpr double lo[8] = {0.2,0.2,0.0,0.01,0.01,0.0,0.0,0.2}; return lo[j]; }
    double upper(std::size_t j) const noexcept { static constexpr double hi[8] = {4.0,4.0,3.0,1.5,1.5,1.0,2.5,3.0}; return hi[j]; }
    double evaluate(ga::View<const double> x) const noexcept {
        std::array<double, 40> sim{};
        simulate(x.data, sim);
        double mse = 0.0;
        for (std::size_t i = 0; i < 40; ++i) {
            const double d = sim[i] - target[i];
            mse += d * d;
        }
        return mse / 40.0;
    }
};

template<class Prob>
struct TimedDelayProb {
    Prob const& inner;
    double target_s;
    Clock::time_point deadline{};
    double obj_s = 0.0;
    std::uint64_t evals_total = 0;
    std::uint64_t evals_before_deadline = 0;
    std::uint64_t started_after_deadline = 0;
    double best_before_deadline = std::numeric_limits<double>::infinity();
    bool has_inc_before = false;

    TimedDelayProb(Prob const& p, double c_s) : inner(p), target_s(c_s) {}
    void start_run(Clock::time_point t0, double budget_s) {
        deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(budget_s));
        obj_s = 0.0; evals_total = 0; evals_before_deadline = 0; started_after_deadline = 0;
        best_before_deadline = std::numeric_limits<double>::infinity(); has_inc_before = false;
    }
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t j) const noexcept { return inner.lower(j); }
    double upper(std::size_t j) const noexcept { return inner.upper(j); }
    double evaluate(ga::View<const double> x) {
        const auto t0 = Clock::now();
        if (t0 >= deadline) ++started_after_deadline;
        const double sc = inner.evaluate(x);
        const auto wait_until = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(target_s));
        while (Clock::now() < wait_until) {}
        const auto t1 = Clock::now();
        obj_s += std::chrono::duration<double>(t1 - t0).count();
        ++evals_total;
        if (t1 <= deadline) {
            ++evals_before_deadline;
            if (!has_inc_before || sc < best_before_deadline) {
                best_before_deadline = sc;
                has_inc_before = true;
            }
        }
        return sc;
    }
};

template<class Prob>
int run_surrogate_timed_one(const std::string& bench, const std::string& solver, double cost_us, std::uint64_t seed) {
    Prob prob;
    const double c = cost_us * 1e-6;
    const double T = 150.0 * c;
    TimedDelayProb<Prob> dp(prob, c);
    std::uint64_t allocs = 0;
    double wall_ms = 0.0;
    auto run_opt = [&](auto& opt) {
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        dp.start_run(t0, T);
        ga::Budget b(t0, T);
        opt.run(b);
        const auto t1 = Clock::now();
        allocs = ga::alloc::current() - a0;
        wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    if (solver == "lshade") {
        ga::real::LShadeConfig cfg; cfg.init_pop = std::max<std::size_t>(14, 3 * prob.size()); cfg.lpsr_evaluations = 150;
        ga::real::LShade<TimedDelayProb<Prob>> opt(dp, seed, cfg); run_opt(opt);
    } else if (solver == "sepcma") {
        ga::real::SepCmaEs<TimedDelayProb<Prob>> opt(dp, seed); run_opt(opt);
    } else if (solver == "bo") {
        ga::surrogate::BayesOpt<TimedDelayProb<Prob>> opt(dp, seed); run_opt(opt);
    } else if (solver == "sa-lshade") {
        ga::surrogate::SurrogateLShadeConfig cfg;
        cfg.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
        cfg.base.lpsr_evaluations = 150; cfg.pre_candidates = 5;
        ga::surrogate::SurrogateLShade<TimedDelayProb<Prob>> opt(dp, seed, cfg); run_opt(opt);
    } else if (solver == "sa-sepcma") {
        ga::surrogate::SurrogateSepCmaConfig cfg; cfg.oversample_factor = 4;
        ga::surrogate::SurrogateSepCmaEs<TimedDelayProb<Prob>> opt(dp, seed, cfg); run_opt(opt);
    } else {
        throw std::invalid_argument("unknown solver: " + solver);
    }
    const double overshoot_ms = std::max(0.0, wall_ms - T * 1000.0);
    std::cout << std::setprecision(12)
              << "{\"benchmark\":\"" << bench << "\",\"solver\":\"" << solver << "\""
              << ",\"cost_us\":" << cost_us << ",\"budget_ms\":" << (T * 1000.0)
              << ",\"seed\":" << seed
              << ",\"has_incumbent\":" << (dp.has_inc_before ? "true" : "false")
              << ",\"score\":";
    if (dp.has_inc_before) std::cout << dp.best_before_deadline;
    else std::cout << "null";
    std::cout << ",\"evals_before_deadline\":" << dp.evals_before_deadline
              << ",\"evals_total\":" << dp.evals_total
              << ",\"started_after_deadline\":" << dp.started_after_deadline
              << ",\"wall_ms\":" << wall_ms
              << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"obj_ms\":" << (dp.obj_s * 1000.0)
              << ",\"loop_allocations\":" << allocs << "}\n";
    return 0;
}

int cmd_surrogate_timed(int argc, char** argv) {
    if (argc < 6) throw std::invalid_argument("usage: qual surrogate_timed <bench> <solver> <cost_us> <seed>");
    const std::string bench = argv[2], solver = argv[3];
    const double cost_us = std::stod(argv[4]);
    const std::uint64_t seed = std::stoull(argv[5]);
    if (bench == "hartmann6") return run_surrogate_timed_one<Hartmann6>(bench, solver, cost_us, seed);
    if (bench == "oscillator8") return run_surrogate_timed_one<Oscillator8>(bench, solver, cost_us, seed);
    if (bench == "ackley10") return run_surrogate_timed_one<Ackley10>(bench, solver, cost_us, seed);
    if (bench == "rosenbrock10") return run_surrogate_timed_one<Rosenbrock10>(bench, solver, cost_us, seed);
    throw std::invalid_argument("unknown bench: " + bench);
}

// 5. A01 Direct Intra-Loop Fast-to-Slow Bimodal Benchmark
// First 260 calls are fast (~100 ns cache hits); calls 261+ cost 3 ms each; wall budget = 35 ms.
// Notice: with a 1024-tick mask (V6.1), ticks 261..1024 never poll steady_clock inside a long run!
int cmd_bimodal(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("usage: qual bimodal <solver> <seed>");
    const std::string solver = argv[2];
    const std::uint64_t seed = std::stoull(argv[3]);
    struct BimodalProb {
        std::uint64_t fast_n = 260;
        double slow_s = 0.003;
        Clock::time_point deadline{};
        mutable std::uint64_t calls = 0, slow_calls = 0, started_after = 0;
        std::size_t size() const noexcept { return 6; }
        double lower(std::size_t) const noexcept { return -5.0; }
        double upper(std::size_t) const noexcept { return 5.0; }
        double evaluate(ga::View<const double> x) const {
            const auto t0 = Clock::now();
            if (t0 >= deadline) ++started_after;
            const auto idx = ++calls;
            double s = 0.0;
            for (double v : x) s += v * v;
            if (idx > fast_n) {
                ++slow_calls;
                const auto tgt = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(slow_s));
                while (Clock::now() < tgt) {}
            }
            return s;
        }
    } prob;
    // Cap budget at 0.035 s (35 ms). For V6.1 safety against >2s hang, cap slow_calls only in V6.1? No:
    // LShade generation size is 18, SepCmaEs lambda is 9, so outer stopped() still terminates after 1 generation
    // (~27-54 ms extra in V6.1 vs <3 ms in V6.2), and init_pop=300 tests mid-init fast-to-slow directly!
    // Use init_pop=300 for lshade so calls 1..260 (fast) ramp check_mask to 1023, then calls 261..300 (40 slow calls = 120 ms!)
    // happen INSIDE the same loop with ZERO outer stopped() checks!
    const double T = 0.035;
    double wall_ms = 0.0, best_sc = 0.0;
    auto run_b = [&](auto& opt) {
        const auto t0 = Clock::now();
        prob.deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(T));
        ga::Budget b(t0, T);
        opt.run(b);
        wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        best_sc = opt.best_score();
    };
    if (solver == "lshade") {
        ga::real::LShadeConfig cfg; cfg.init_pop = 300; cfg.lpsr_evaluations = 400;
        ga::real::LShade<BimodalProb> opt(prob, seed, cfg); run_b(opt);
    } else if (solver == "sepcma") {
        ga::real::SepCmaConfig cfg; cfg.lambda = 300;
        ga::real::SepCmaEs<BimodalProb> opt(prob, seed, cfg); run_b(opt);
    } else if (solver == "sa-lshade") {
        ga::surrogate::SurrogateLShadeConfig cfg; cfg.base.init_pop = 300; cfg.base.lpsr_evaluations = 400;
        ga::surrogate::SurrogateLShade<BimodalProb> opt(prob, seed, cfg); run_b(opt);
    } else if (solver == "sa-sepcma") {
        ga::surrogate::SurrogateSepCmaConfig cfg; cfg.base.lambda = 300;
        ga::surrogate::SurrogateSepCmaEs<BimodalProb> opt(prob, seed, cfg); run_b(opt);
    } else if (solver == "bo") {
        ga::surrogate::BayesOptConfig cfg; cfg.init_samples = 300; cfg.candidates_per_step = 32;
        ga::surrogate::BayesOpt<BimodalProb> opt(prob, seed, cfg); run_b(opt);
    } else {
        throw std::invalid_argument("unknown bimodal solver: " + solver);
    }
    const double overshoot_ms = std::max(0.0, wall_ms - T * 1000.0);
    std::cout << std::setprecision(12)
              << "{\"solver\":\"" << solver << "\",\"seed\":" << seed
              << ",\"budget_ms\":" << (T * 1000.0)
              << ",\"evals_total\":" << prob.calls
              << ",\"slow_evals\":" << prob.slow_calls
              << ",\"started_after_deadline\":" << prob.started_after
              << ",\"wall_ms\":" << wall_ms
              << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"best_score\":" << best_sc << "}\n";
    return 0;
}

// 6. A02a Interruptible GP fit(&budget) across M in {96, 256, 512, 1024, 2048}
int cmd_gp_abort() {
    struct Sphere6 {
        std::size_t size() const noexcept { return 6; }
        double lower(std::size_t) const noexcept { return -3.0; }
        double upper(std::size_t) const noexcept { return 3.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            double s = 0.0; for (double v : x) s += v * v; return s;
        }
    } sp;
    std::cout << std::setprecision(12) << "[";
    bool first = true;
    for (std::size_t M : {std::size_t(96), std::size_t(256), std::size_t(512), std::size_t(1024), std::size_t(2048)}) {
        ga::surrogate::SurrogateConfig scfg; scfg.max_archive = M;
        ga::surrogate::RankGpModel gp(6, scfg);
        gp.reset(sp);
        ga::Random r(1000 + M);
        double x[6];
        for (std::size_t i = 0; i < M; ++i) {
            for (int d = 0; d < 6; ++d) x[d] = -3.0 + 6.0 * r.unit();
            gp.add_sample({x, 6}, sp.evaluate({x, 6}));
        }
        const auto t0 = Clock::now();
        const bool full_ok = gp.fit();
        const double full_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const double probe[6] = {0.1, -0.2, 0.3, -0.4, 0.5, -0.6};
        double mu_ref = 0.0, sd_ref = 0.0;
        if (full_ok) gp.predict({probe, 6}, mu_ref, sd_ref);

        double abort_ms = full_ms;
        bool aborted = false, ready_after = gp.ready(), recovered = full_ok;
        bool snapshot_integrity_ok = full_ok && ready_after && (gp.fitted_size() == M);
        double recovery_max_abs_err = 0.0;
        const char* abort_stage = "none";
#ifdef V62_OPT
        const auto ta0 = Clock::now();
        ga::Budget b_tiny(ta0, 0.001); // 1 ms deadline
        const bool ok_timed = gp.fit(&b_tiny);
        abort_ms = std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
        aborted = !ok_timed;
        ready_after = gp.ready();
        if (aborted) {
            if (!ready_after) {
                abort_stage = "mid_cholesky_invalidated";
                snapshot_integrity_ok = (gp.fitted_size() == 0) && (gp.active_nugget() == 0.0);
            } else {
                // Deadline expired before mutating in-place buffers: prior snapshot must remain bit-exact intact
                abort_stage = "entry_preserved";
                double mu_now = 0.0, sd_now = 0.0;
                gp.predict({probe, 6}, mu_now, sd_now);
                snapshot_integrity_ok = (gp.fitted_size() == M) && std::isfinite(mu_now) && std::isfinite(sd_now)
                                        && (mu_now == mu_ref) && (sd_now == sd_ref);
            }
            recovered = gp.fit() && gp.ready() && (gp.fitted_size() == M);
            if (recovered) {
                // Numerical recovery oracle (R2-E05): compare recovered posterior vs a fresh independent RankGpModel
                ga::surrogate::RankGpModel gp_ref(6, scfg);
                gp_ref.reset(sp);
                ga::Random r2(1000 + M);
                for (std::size_t i = 0; i < M; ++i) {
                    for (int d = 0; d < 6; ++d) x[d] = -3.0 + 6.0 * r2.unit();
                    gp_ref.add_sample({x, 6}, sp.evaluate({x, 6}));
                }
                recovered = gp_ref.fit() && gp_ref.ready();
                double mu_rec = 0.0, sd_rec = 0.0, mu_ind = 0.0, sd_ind = 0.0;
                gp.predict({probe, 6}, mu_rec, sd_rec);
                gp_ref.predict({probe, 6}, mu_ind, sd_ind);
                recovery_max_abs_err = std::max(std::abs(mu_rec - mu_ind), std::abs(sd_rec - sd_ind));
                recovered = recovered && std::isfinite(recovery_max_abs_err) && (recovery_max_abs_err <= 1e-12);
            }
        }
#endif
        if (!first) std::cout << ",";
        first = false;
        std::cout << "{\"archive_size\":" << M << ",\"full_ok\":" << (full_ok ? "true" : "false")
                  << ",\"full_fit_ms\":" << full_ms
                  << ",\"timed_1ms_fit_ms\":" << abort_ms
                  << ",\"aborted\":" << (aborted ? "true" : "false")
                  << ",\"abort_stage\":\"" << abort_stage << "\""
                  << ",\"ready_after_abort\":" << (ready_after ? "true" : "false")
                  << ",\"snapshot_integrity_ok\":" << (snapshot_integrity_ok ? "true" : "false")
                  << ",\"recovery_max_abs_err\":" << recovery_max_abs_err
                  << ",\"recovered_ok\":" << (recovered ? "true" : "false") << "}";
    }
    std::cout << "]\n";
    return 0;
}

// 7. F04 Workspace Validator Overhead Microbenchmark on small high-frequency kernels
int cmd_validator_overhead(int argc, char** argv) {
    const int reps = (argc >= 3) ? std::stoi(argv[2]) : 5;
    std::cout << std::setprecision(12) << "{";

    auto measure = [&](const char* name, auto&& fn, std::uint64_t ops_per_rep, bool first) {
        fn(); // warmup
        if (!first) std::cout << ",";
        std::cout << "\"" << name << "\":[";
        for (int r = 0; r < reps; ++r) {
            const auto t0 = Clock::now();
            fn();
            const double ns = std::chrono::duration<double, std::nano>(Clock::now() - t0).count() / double(ops_per_rep);
            if (r) std::cout << ",";
            std::cout << ns;
        }
        std::cout << "]";
    };

    // Small TSP N=20 evaluate + distance + valid
    {
        ga::Random r(11);
        std::vector<problems::Point> pts(20);
        for (auto& pt : pts) pt = {r.unit() * 100.0, r.unit() * 100.0};
        const problems::Tsp tsp(pts);
        auto ws = tsp.make_workspace();
        int a[20], b[20];
        std::iota(a, a + 20, 0); std::iota(b, b + 20, 0); std::reverse(b + 1, b + 20);
        volatile double sink = 0.0;
        measure("tsp_n20_eval_dist", [&]() {
            double acc = 0.0;
            for (int k = 0; k < 200000; ++k) {
                acc += tsp.evaluate({a, 20}, ws) + tsp.distance({a, 20}, {b, 20}, ws);
            }
            sink = acc;
        }, 200000, true);
        (void)sink;
    }
    // Small GCP V=15 K=4 evaluate + hash
    {
        std::vector<std::pair<int, int>> edges;
        for (int i = 0; i < 15; ++i) for (int j = i + 1; j < 15; ++j) if ((i + j) % 3 == 0) edges.push_back({i, j});
        const problems::Gcp gcp(15, 4, edges);
        auto ws = gcp.make_workspace();
        int x[15]; for (int i = 0; i < 15; ++i) x[i] = i % 4;
        volatile std::uint64_t sink = 0;
        measure("gcp_v15_eval_hash", [&]() {
            std::uint64_t acc = 0;
            for (int k = 0; k < 200000; ++k) {
                acc += static_cast<std::uint64_t>(gcp.evaluate({x, 15}, ws)) + gcp.hash({x, 15}, ws);
            }
            sink = acc;
        }, 200000, false);
        (void)sink;
    }
    // Small PFSP 10x4 evaluate + hash
    {
        ga::Random r(12);
        std::vector<int> P(40); for (int& v : P) v = 1 + int(r.index(50));
        const problems::Pfsp pfsp(10, 4, P);
        auto ws = pfsp.make_workspace();
        int x[10]; std::iota(x, x + 10, 0);
        volatile std::uint64_t sink = 0;
        measure("pfsp_10x4_eval_hash", [&]() {
            std::uint64_t acc = 0;
            for (int k = 0; k < 200000; ++k) {
                acc += static_cast<std::uint64_t>(pfsp.evaluate({x, 10}, ws)) + pfsp.hash({x, 10});
            }
            sink = acc;
        }, 200000, false);
        (void)sink;
    }
    // Small QAP N=12 evaluate + swap_delta
    {
        ga::Random r(13);
        std::vector<double> F(144, 0.0), D(144, 0.0);
        for (int i = 0; i < 12; ++i) for (int j = i + 1; j < 12; ++j) {
            F[i * 12 + j] = F[j * 12 + i] = double(1 + r.index(20));
            D[i * 12 + j] = D[j * 12 + i] = double(1 + r.index(20));
        }
        const problems::Qap qap(12, F, D);
        auto ws = qap.make_workspace();
        int x[12]; std::iota(x, x + 12, 0);
        volatile double sink = 0.0;
        measure("qap_n12_eval_delta", [&]() {
            double acc = 0.0;
            for (int k = 0; k < 200000; ++k) {
                acc += qap.evaluate({x, 12}, ws) + qap.swap_delta({x, 12}, 2, 7);
            }
            sink = acc;
        }, 200000, false);
        (void)sink;
    }
    // Small MaxSat 30 vars evaluate + hash
    {
        ga::Random r(14);
        std::vector<problems::WeightedClause> cls;
        for (int c = 0; c < 80; ++c) {
            int l1 = (1 + int(r.index(30))) * ((r.next() & 1) ? 1 : -1);
            int l2 = (1 + int(r.index(30))) * ((r.next() & 1) ? 1 : -1);
            cls.push_back(problems::WeightedClause::make_soft_int(1 + int(r.index(10)), {l1, l2}));
        }
        const problems::MaxSat ms(30, cls);
        auto ws = ms.make_workspace();
        int x[30]; for (int i = 0; i < 30; ++i) x[i] = i & 1;
        volatile std::uint64_t sink = 0;
        measure("maxsat_v30_eval_hash", [&]() {
            std::uint64_t acc = 0;
            for (int k = 0; k < 200000; ++k) {
                acc += static_cast<std::uint64_t>(ms.evaluate({x, 30}, ws).soft_unsat_int) + ms.hash({x, 30});
            }
            sink = acc;
        }, 200000, false);
        (void)sink;
    }
    std::cout << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: qual <tsp_build|tsp_fixed|tsp_timed|surrogate_timed|bimodal|gp_abort|validator_overhead> ...\n";
        return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "tsp_build") return cmd_tsp_build(argc, argv);
    if (cmd == "tsp_fixed") return cmd_tsp_fixed(argc, argv);
    if (cmd == "tsp_timed") return cmd_tsp_timed(argc, argv);
    if (cmd == "surrogate_timed") return cmd_surrogate_timed(argc, argv);
    if (cmd == "bimodal") return cmd_bimodal(argc, argv);
    if (cmd == "gp_abort") return cmd_gp_abort();
    if (cmd == "validator_overhead") return cmd_validator_overhead(argc, argv);
    std::cerr << "unknown command: " << cmd << "\n";
    return 2;
}
