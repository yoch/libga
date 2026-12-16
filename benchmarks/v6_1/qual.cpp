#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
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

double peak_rss_mb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return double(ru.ru_maxrss) / (1024.0 * 1024.0);
#else
    return double(ru.ru_maxrss) / 1024.0;
#endif
}

// =========================================================================
// 1. TSP Sparse Scaling & Adversarial Qualification (R2-PERF-04)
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
    ga::Engine<const problems::Tsp> eng(tsp, 701, gcfg);
    const auto a0 = ga::alloc::current();
    auto t4 = Clock::now();
    ga::Budget b(t4, secs);
    eng.run(b);
    auto t5 = Clock::now();
    const auto loop_allocs = ga::alloc::current() - a0;
    const double run_s = std::chrono::duration<double>(t5 - t4).count();
    const double overshoot_ms = std::max(0.0, (run_s - secs) * 1000.0);

    std::cout << std::setprecision(10)
              << "{\"distribution\":\"" << dist << "\""
              << ",\"n\":" << n
              << ",\"sparse\":" << (tsp.is_sparse() ? "true" : "false")
              << ",\"seconds\":" << secs
              << ",\"build_ms\":" << build_ms
              << ",\"first_tour_ms\":" << first_tour_ms
              << ",\"init_length\":" << init_len
              << ",\"best_length\":" << eng.best_score()
              << ",\"children\":" << eng.stats.children
              << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"rss_mb\":" << peak_rss_mb()
              << ",\"loop_allocations\":" << loop_allocs << "}\n";
    return 0;
}

// =========================================================================
// 2. Surrogate Refit Ablation & 10us-100ms Rentability Curves (R2-PERF-01/02)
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

template<class Prob>
void emit_surrogate_bench_json(const char* name, Prob& prob, bool first_bench) {
    if (!first_bench) std::cout << ",";
    std::cout << "\"" << name << "\":{\"refit_ablation\":[";
    struct Policy { const char* engine; const char* tag; std::size_t k; bool on_imp; };
    const Policy policies[] = {
        {"sa-lshade", "K=1", 1, false},
        {"sa-lshade", "K=2+imp", 2, true},
        {"sa-lshade", "K=4+imp", 4, true},
        {"sa-lshade", "K=8+imp", 8, true},
        {"sa-lshade", "per-gen+imp", 0, true},
        {"bo", "K=1", 1, false},
        {"bo", "K=4+imp", 4, true},
    };
    bool first_p = true;
    for (auto const& pol : policies) {
        double sc_sum = 0.0, ovh_sum = 0.0, fits_sum = 0.0;
        std::uint64_t alloc_sum = 0;
        for (std::uint64_t sd = 601; sd <= 605; ++sd) {
            TraceProb<Prob> tp(prob, 150);
            ga::Budget b(150);
            if (std::string(pol.engine) == "sa-lshade") {
                ga::surrogate::SurrogateLShadeConfig cfg;
                cfg.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
                cfg.pre_candidates = 5;
                cfg.refit_interval = pol.k;
                cfg.refit_on_improvement = pol.on_imp;
                ga::surrogate::SurrogateLShade<TraceProb<Prob>> opt(tp, sd, cfg);
                const auto a0 = ga::alloc::current();
                opt.run(b);
                alloc_sum += ga::alloc::current() - a0;
                sc_sum += opt.best_score();
                fits_sum += double(opt.gp_fits);
            } else {
                ga::surrogate::BayesOptConfig cfg;
                cfg.refit_interval = pol.k;
                cfg.refit_on_improvement = pol.on_imp;
                ga::surrogate::BayesOpt<TraceProb<Prob>> opt(tp, sd, cfg);
                const auto a0 = ga::alloc::current();
                opt.run(b);
                alloc_sum += ga::alloc::current() - a0;
                sc_sum += opt.best_score();
                fits_sum += double(opt.gp_fits);
            }
            ovh_sum += tp.overhead_hist[149] * 1000.0;
        }
        if (!first_p) std::cout << ",";
        first_p = false;
        std::cout << "{\"engine\":\"" << pol.engine << "\",\"policy\":\"" << pol.tag << "\""
                  << ",\"mean_score\":" << (sc_sum / 5.0)
                  << ",\"mean_overhead_ms\":" << (ovh_sum / 5.0)
                  << ",\"mean_gp_fits\":" << (fits_sum / 5.0)
                  << ",\"loop_allocations\":" << alloc_sum << "}";
    }
    std::cout << "],\"rentability\":[";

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
                ga::real::LShadeConfig c; c.init_pop = std::max<std::size_t>(14, 3 * prob.size());
                ga::real::LShade<TraceProb<Prob>> opt(tp, sd, c); opt.run(b);
            } else if (s == 1) {
                ga::real::SepCmaEs<TraceProb<Prob>> opt(tp, sd); opt.run(b);
            } else if (s == 2) {
                ga::surrogate::BayesOpt<TraceProb<Prob>> opt(tp, sd); opt.run(b);
            } else if (s == 3) {
                ga::surrogate::SurrogateLShadeConfig c;
                c.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
                c.pre_candidates = 5; // default refit_interval = 4, refit_on_improvement = true
                ga::surrogate::SurrogateLShade<TraceProb<Prob>> opt(tp, sd, c); opt.run(b);
            } else {
                ga::surrogate::SurrogateSepCmaConfig c; c.oversample_factor = 4;
                ga::surrogate::SurrogateSepCmaEs<TraceProb<Prob>> opt(tp, sd, c); opt.run(b);
            }
            traces[s][si] = {std::move(tp.best_hist), std::move(tp.overhead_hist)};
        }
    }

    for (int ci = 0; ci < 5; ++ci) {
        const double c = costs_s[ci];
        const double T = 150.0 * c;
        double mean_sc[5] = {}, mean_ev[5] = {};
        for (int s = 0; s < 5; ++s) {
            for (int si = 0; si < 5; ++si) {
                const auto& tr = traces[s][si];
                std::size_t k = 0;
                while (k + 1 < tr.best.size() && tr.ovh[k + 1] + double(k + 2) * c <= T) ++k;
                mean_sc[s] += tr.best[k];
                mean_ev[s] += double(k + 1);
            }
            mean_sc[s] /= 5.0;
            mean_ev[s] /= 5.0;
        }
        int win = 0;
        for (int s = 1; s < 5; ++s) if (mean_sc[s] < mean_sc[win]) win = s;
        if (ci) std::cout << ",";
        std::cout << "{\"eval_cost\":\"" << cost_lbl[ci] << "\",\"budget_ms\":" << (T * 1000.0)
                  << ",\"winner\":\"" << solvers[win] << "\",\"scores\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_sc[s];
        }
        std::cout << "},\"evals\":{";
        for (int s = 0; s < 5; ++s) {
            if (s) std::cout << ",";
            std::cout << "\"" << solvers[s] << "\":" << mean_ev[s];
        }
        std::cout << "}}";
    }
    std::cout << "]}";
}

int cmd_surrogate() {
    Hartmann6D h6; Oscillator8D o8; Ackley10D a10; Rosenbrock10D r10;
    std::cout << std::setprecision(10) << "{";
    emit_surrogate_bench_json("hartmann6", h6, true);
    emit_surrogate_bench_json("oscillator8", o8, false);
    emit_surrogate_bench_json("ackley10", a10, false);
    emit_surrogate_bench_json("rosenbrock10", r10, false);
    std::cout << "}\n";
    return 0;
}

// =========================================================================
// 3. MOEA/D & MAP-Elites Algorithmic Quality Qualification (R2-EXP-01)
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

std::vector<std::array<double, 2>> true_pareto_front(MoBench kind) {
    std::vector<std::array<double, 2>> pts;
    const int M = 1000;
    if (kind == MoBench::zdt1) {
        for (int i = 0; i < M; ++i) { double t = double(i) / (M - 1); pts.push_back({t, 1.0 - std::sqrt(t)}); }
    } else if (kind == MoBench::zdt2) {
        for (int i = 0; i < M; ++i) { double t = double(i) / (M - 1); pts.push_back({t, 1.0 - t * t}); }
    } else if (kind == MoBench::zdt3) {
        std::vector<std::array<double, 2>> raw;
        for (int i = 0; i < 4000; ++i) {
            double t = double(i) / 3999.0;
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

int cmd_moqd() {
    std::cout << std::setprecision(10) << "{\"moead\":[";
    const MoBench benches[4] = {MoBench::zdt1, MoBench::zdt2, MoBench::zdt3, MoBench::dtlz2};
    const char* bnames[4] = {"ZDT1", "ZDT2", "ZDT3", "DTLZ2"};
    bool first = true;
    for (int bi = 0; bi < 4; ++bi) {
        const auto ref_f = true_pareto_front(benches[bi]);
        const double true_hv = hypervolume_2d(ref_f, 1.1, 1.1);
        ContinuousMoProblem prob(benches[bi], 10);
        for (std::uint64_t evals : {2000ULL, 6000ULL}) {
            double m_hv = 0, r_hv = 0, m_igd = 0, r_igd = 0, m_f1 = 0, m_f2 = 0;
            std::uint64_t allocs = 0;
            for (std::uint64_t sd = 101; sd <= 105; ++sd) {
                ga::MoeadConfig cfg; cfg.subproblems = 60; cfg.neighborhood = 12; cfg.neighbor_mating_prob = 0.9; cfg.max_replacements = 2;
                ga::MoeaD<ContinuousMoProblem> eng(prob, sd, cfg);
                ga::Budget b(evals);
                const auto a0 = ga::alloc::current();
                eng.run(b);
                allocs += ga::alloc::current() - a0;
                std::vector<std::array<double, 2>> front;
                double min0 = 1e9, min1 = 1e9;
                for (std::size_t i = 0; i < eng.population_size(); ++i) {
                    auto ov = eng.member_objectives(i);
                    front.push_back({ov[0], ov[1]});
                    min0 = std::min(min0, ov[0]); min1 = std::min(min1, ov[1]);
                }
                m_hv += hypervolume_2d(front, 1.1, 1.1);
                m_igd += igd_plus_2d(ref_f, front);
                m_f1 += min0; m_f2 += min1;

                ga::Random rrng(sd + 10000);
                std::vector<double> rx(10), ro(2);
                std::vector<std::array<double, 2>> rpts;
                for (std::uint64_t e = 0; e < evals; ++e) {
                    for (double& v : rx) v = rrng.unit();
                    prob.evaluate_multi({rx.data(), 10}, {ro.data(), 2});
                    rpts.push_back({ro[0], ro[1]});
                }
                r_hv += hypervolume_2d(rpts, 1.1, 1.1);
                r_igd += igd_plus_2d(ref_f, rpts);
            }
            if (!first) std::cout << ",";
            first = false;
            std::cout << "{\"benchmark\":\"" << bnames[bi] << "\",\"evals\":" << evals
                      << ",\"moead_hv\":" << (m_hv / 5.0) << ",\"rand_hv\":" << (r_hv / 5.0)
                      << ",\"true_hv\":" << true_hv
                      << ",\"moead_igd_plus\":" << (m_igd / 5.0) << ",\"rand_igd_plus\":" << (r_igd / 5.0)
                      << ",\"ext_f1\":" << (m_f1 / 5.0) << ",\"ext_f2\":" << (m_f2 / 5.0)
                      << ",\"loop_allocations\":" << allocs << "}";
        }
    }
    std::cout << "],\"map_elites\":[";
    bool first_m = true;
    {
        DiscreteExhaustiveQd prob;
        for (std::uint64_t evals : {500ULL, 2000ULL}) {
            double me_cov = 0, me_qd = 0, rs_cov = 0, rs_qd = 0;
            std::uint64_t allocs = 0;
            for (std::uint64_t sd = 201; sd <= 205; ++sd) {
                ga::MapElites<DiscreteExhaustiveQd, ga::Objective::maximize> me(prob, sd, 8, 64);
                ga::Budget b(evals);
                const auto a0 = ga::alloc::current();
                me.run(b);
                allocs += ga::alloc::current() - a0;
                me_cov += me.coverage() * 100.0;
                me_qd += me.qd_score(0.0);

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
                rs_cov += double(cnt) / 64.0 * 100.0; rs_qd += rqd;
            }
            if (!first_m) std::cout << ",";
            first_m = false;
            std::cout << "{\"benchmark\":\"discrete-8x8\",\"evals\":" << evals
                      << ",\"opt_qd\":64.0"
                      << ",\"me_coverage_pct\":" << (me_cov / 5.0) << ",\"me_qd_score\":" << (me_qd / 5.0)
                      << ",\"me_mean_cell_q\":" << (me_qd / (5.0 * 64.0 * (me_cov / 500.0)))
                      << ",\"rand_coverage_pct\":" << (rs_cov / 5.0) << ",\"rand_qd_score\":" << (rs_qd / 5.0)
                      << ",\"loop_allocations\":" << allocs << "}";
        }
    }
    {
        PlanarArmQd prob;
        for (std::uint64_t evals : {2000ULL, 10000ULL}) {
            double me_cov = 0, me_qd = 0, me_mq = 0, rs_cov = 0, rs_qd = 0, rs_mq = 0;
            std::uint64_t allocs = 0;
            for (std::uint64_t sd = 201; sd <= 205; ++sd) {
                ga::MapElites<PlanarArmQd, ga::Objective::maximize> me(prob, sd, 20, 200);
                ga::Budget b(evals);
                const auto a0 = ga::alloc::current();
                me.run(b);
                allocs += ga::alloc::current() - a0;
                me_cov += me.coverage() * 100.0;
                double qd = me.qd_score(0.0);
                me_qd += qd; me_mq += qd / double(std::max<std::size_t>(1, me.filled_cells()));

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
                rs_cov += double(cnt) / 400.0 * 100.0; rs_qd += rqd; rs_mq += rqd / double(std::max<std::size_t>(1, cnt));
            }
            std::cout << ",{\"benchmark\":\"planar-arm-6dof-20x20\",\"evals\":" << evals
                      << ",\"me_coverage_pct\":" << (me_cov / 5.0) << ",\"me_qd_score\":" << (me_qd / 5.0)
                      << ",\"me_mean_cell_q\":" << (me_mq / 5.0)
                      << ",\"rand_coverage_pct\":" << (rs_cov / 5.0) << ",\"rand_qd_score\":" << (rs_qd / 5.0)
                      << ",\"rand_mean_cell_q\":" << (rs_mq / 5.0)
                      << ",\"loop_allocations\":" << allocs << "}";
        }
    }
    std::cout << "]}\n";
    return 0;
}

// =========================================================================
// 4. Ranking White-Box Hyperplane Baseline & 5-Fold CV (R2-EXP-02)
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

struct CoordRes { std::vector<double> w; double best = 0.0; std::uint64_t evals = 0; double ms = 0.0; };

CoordRes run_coord_ascent(const problems::RankingCalibration& prob, std::vector<problems::RankingQuery> const& qs,
                          std::size_t F, double lo, double hi, std::uint64_t max_evals, std::uint64_t seed) {
    auto t0 = Clock::now();
    auto sc = prob.make_scratch();
    std::vector<double> w(F, 1.0);
    double best = prob.evaluate_ndcg({w.data(), F}, sc);
    std::uint64_t evals = 1;
    ga::Random rng(seed);
    std::vector<std::size_t> order(F); std::iota(order.begin(), order.end(), 0);
    std::vector<double> bps, mids;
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
    return {w, best, evals, std::chrono::duration<double, std::milli>(Clock::now() - t0).count()};
}

std::pair<std::vector<double>, double> run_rk_engine(const problems::RankingCalibration& prob, const std::string& solver,
                                                     std::uint64_t work, std::uint64_t seed) {
    CountingRanking counted(prob);
    ga::Budget budget(work);
    const std::size_t F = prob.size();
    std::vector<double> bw(F, 1.0);
    double bsc = 0.0;
    if (solver == "lshade") {
        ga::real::LShadeConfig c; c.init_pop = std::min<std::size_t>(64, std::max<std::size_t>(18, 4 * F));
        ga::real::LShade<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        opt.run(budget); ga::copy(opt.best(), {bw.data(), F}); bsc = opt.best_score();
    } else if (solver == "sepcma") {
        ga::real::SepCmaConfig c; c.lambda = std::max<std::size_t>(12, 2 * F);
        ga::real::SepCmaEs<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        opt.run(budget); ga::copy(opt.best(), {bw.data(), F}); bsc = opt.best_score();
    } else if (solver == "bo") {
        ga::surrogate::BayesOpt<CountingRanking, ga::Objective::maximize> opt(counted, seed);
        opt.run(budget); ga::copy(opt.best(), {bw.data(), F}); bsc = opt.best_score();
    } else if (solver == "sa-lshade") {
        ga::surrogate::SurrogateLShadeConfig c; c.base.init_pop = std::min<std::size_t>(36, std::max<std::size_t>(14, 2 * F)); c.pre_candidates = 5;
        ga::surrogate::SurrogateLShade<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        opt.run(budget); ga::copy(opt.best(), {bw.data(), F}); bsc = opt.best_score();
    } else if (solver == "sa-sepcma") {
        ga::surrogate::SurrogateSepCmaConfig c; c.base.lambda = std::max<std::size_t>(10, F); c.oversample_factor = 4;
        ga::surrogate::SurrogateSepCmaEs<CountingRanking, ga::Objective::maximize> opt(counted, seed, c);
        opt.run(budget); ga::copy(opt.best(), {bw.data(), F}); bsc = opt.best_score();
    } else if (solver == "brkga") {
        using Brkga = ga::real::BrkgaProblem<CountingRanking, ga::Objective::maximize>;
        Brkga brkga(counted);
        ga::Config gcfg; gcfg.population = std::max<std::size_t>(24, 3 * F); gcfg.diversity = true; gcfg.stagnation = 200;
        ga::Engine<Brkga, ga::Objective::maximize> eng(brkga, seed, gcfg);
        eng.run(budget); prob.decode_weights(eng.best(), {bw.data(), F}); bsc = eng.best_score();
    }
    return {bw, bsc};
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

    std::cout << std::setprecision(10) << "{\"uniform_ndcg\":" << unif_mean << ",\"full_50q\":[";
    for (std::size_t si = 0; si < all_solvers.size(); ++si) {
        auto const& s = all_solvers[si];
        double sc_sum = 0, ms_sum = 0, ev_sum = 0;
        for (std::uint64_t sd = 501; sd <= 505; ++sd) {
            if (s == "coord-ascent-200" || s == "coord-ascent-full") {
                auto r = run_coord_ascent(full_prob, all_q, std::size_t(F), -1.0, 10.0,
                                          s == "coord-ascent-200" ? 200ULL : 50000ULL, sd);
                sc_sum += r.best; ms_sum += r.ms; ev_sum += double(r.evals);
            } else {
                auto t0 = Clock::now();
                auto [w, v] = run_rk_engine(full_prob, s, 200, sd);
                ms_sum += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                sc_sum += v; ev_sum += 200.0;
            }
        }
        if (si) std::cout << ",";
        std::cout << "{\"solver\":\"" << s << "\",\"mean_ndcg\":" << (sc_sum / 5.0)
                  << ",\"mean_evals\":" << (ev_sum / 5.0) << ",\"mean_ms\":" << (ms_sum / 5.0) << "}";
    }
    std::cout << "],\"cv_5fold\":[";
    for (std::size_t si = 0; si < all_solvers.size(); ++si) {
        auto const& s = all_solvers[si];
        std::vector<double> fold_te;
        double tr_sum = 0, te_sum = 0;
        int wins = 0, ties = 0, losses = 0;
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
            for (std::uint64_t sd = 501; sd <= 503; ++sd) {
                std::vector<double> bw;
                double tr_val = 0.0;
                if (s == "coord-ascent-200" || s == "coord-ascent-full") {
                    auto r = run_coord_ascent(tr_prob, tr_q, std::size_t(F), -1.0, 10.0,
                                              s == "coord-ascent-200" ? 200ULL : 50000ULL, sd);
                    bw = r.w; tr_val = r.best;
                } else {
                    auto pr = run_rk_engine(tr_prob, s, 200, sd);
                    bw = pr.first; tr_val = pr.second;
                }
                const double te_val = te_prob.evaluate_ndcg({bw.data(), std::size_t(F)}, te_sc);
                tr_sum += tr_val; te_sum += te_val; f_te += te_val;
                for (std::size_t k = 0; k < te_q.size(); ++k) {
                    problems::RankingCalibration sq(std::size_t(F), {te_q[k]}, top_k, -1.0, 10.0);
                    auto ssc = sq.make_scratch();
                    q_seed_sum[k] += sq.evaluate_ndcg({bw.data(), std::size_t(F)}, ssc);
                }
            }
            for (std::size_t k = 0; k < te_q.size(); ++k) {
                const double qv = q_seed_sum[k] / 3.0;
                if (qv > unif_q[te_idx[k]] + 1e-9) ++wins;
                else if (qv < unif_q[te_idx[k]] - 1e-9) ++losses;
                else ++ties;
            }
            fold_te.push_back(f_te / 3.0);
        }
        const double mean_te = te_sum / 15.0;
        double var = 0.0;
        for (double v : fold_te) var += (v - mean_te) * (v - mean_te);
        if (si) std::cout << ",";
        std::cout << "{\"solver\":\"" << s << "\",\"train_ndcg\":" << (tr_sum / 15.0)
                  << ",\"test_ndcg\":" << mean_te << ",\"test_fold_std\":" << std::sqrt(var / 5.0)
                  << ",\"wins_vs_uniform\":" << wins << ",\"ties_vs_uniform\":" << ties
                  << ",\"losses_vs_uniform\":" << losses << "}";
    }
    std::cout << "]}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: qual <tsp|surrogate|moqd|ranking> ...");
        const std::string cmd = argv[1];
        if (cmd == "tsp") return cmd_tsp(argc, argv);
        if (cmd == "surrogate") return cmd_surrogate();
        if (cmd == "moqd") return cmd_moqd();
        if (cmd == "ranking") return cmd_ranking(argc, argv);
        throw std::invalid_argument("unknown subcommand: " + cmd);
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
