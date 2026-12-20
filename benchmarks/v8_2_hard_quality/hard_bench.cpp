// Libga V8.2 — Hard, Quality-First Benchmark Suite
// Evaluates solution quality, sample efficiency, feasibility rate, hypervolume,
// anytime convergence, and realistic expensive-evaluation regimes across:
//   Track 1A: Expensive Continuous Black-Box (100-250 evals, real RK4 ODE + rotated/hybrid/noisy)
//   Track 1B: Non-Separable 30D Medium-Budget Continuous (5,000 evals: LShade vs SepCmaEs vs CovCmaEs vs +Powell)
//   Track 2:  Expensive Constrained & Multi-Objective Black-Box (120-160 evals)
//   Track 3:  Hard Structured Combinatorial (Frustrated PW-MaxSAT-500, Grid-60/AsymReal-50 QAP, Clustered-1000/2200 TSP)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ga/constrained.hpp"
#include "ga/core.hpp"
#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"
#include "problems/maxsat.hpp"
#include "problems/qap.hpp"
#include "problems/tsp.hpp"

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Deterministic orthogonal matrix via Gram-Schmidt on seeded Gaussian matrix
static std::vector<double> make_orthogonal(std::size_t n, std::uint64_t seed) {
    ga::Random rng(seed);
    std::vector<double> Q(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) Q[i * n + j] = rng.normal();
        for (std::size_t k = 0; k < i; ++k) {
            double dot = 0.0;
            for (std::size_t j = 0; j < n; ++j) dot += Q[i * n + j] * Q[k * n + j];
            for (std::size_t j = 0; j < n; ++j) Q[i * n + j] -= dot * Q[k * n + j];
        }
        double norm = 0.0;
        for (std::size_t j = 0; j < n; ++j) norm += Q[i * n + j] * Q[i * n + j];
        norm = std::sqrt(std::max(1e-30, norm));
        for (std::size_t j = 0; j < n; ++j) Q[i * n + j] /= norm;
    }
    return Q;
}

// ============================================================================
// TRACK 1A: HARD EXPENSIVE CONTINUOUS BENCHMARKS
// ============================================================================

// 1. Real Physical Simulation: 8D Inverse Parameter ID of Coupled Duffing-Van der Pol Oscillators (RK4)
struct OdeDuffingVdP8D {
    static constexpr std::size_t N = 8;
    static constexpr int STEPS = 200;
    static constexpr double DT = 0.04;
    double lo_v[N] = {0.1, 0.1, 0.0, 0.0, 0.05, 0.05, 0.0, 0.0};
    double hi_v[N] = {3.0, 3.0, 2.5, 2.5, 2.0,  2.0,  2.0, 2.0};
    double true_p[N] = {1.35, 0.85, 0.72, 1.15, 0.42, 0.68, 0.55, 0.38};
    std::vector<double> ref_y1, ref_y2;

    static void simulate(const double* p, std::vector<double>& out1, std::vector<double>& out2) {
        // State: (x1, v1, x2, v2)
        // x1'' = -p[0]*x1 - p[2]*x1^3 + p[4]*(1 - x1^2)*v1 + p[6]*(x2 - x1) + 0.5*cos(1.1*t)
        // x2'' = -p[1]*x2 - p[3]*x2^3 - p[5]*v2            + p[7]*(x1 - x2)
        auto rhs = [&](double t, const double s[4], double d[4]) {
            const double x1 = s[0], v1 = s[1], x2 = s[2], v2 = s[3];
            d[0] = v1;
            d[1] = -p[0] * x1 - p[2] * x1 * x1 * x1 + p[4] * (1.0 - x1 * x1) * v1 + p[6] * (x2 - x1) + 0.5 * std::cos(1.1 * t);
            d[2] = v2;
            d[3] = -p[1] * x2 - p[3] * x2 * x2 * x2 - p[5] * v2 + p[7] * (x1 - x2);
        };
        double s[4] = {1.2, 0.0, -0.7, 0.4};
        out1.resize(STEPS);
        out2.resize(STEPS);
        double k1[4], k2[4], k3[4], k4[4], tmp[4];
        for (int step = 0; step < STEPS; ++step) {
            const double t = step * DT;
            rhs(t, s, k1);
            for (int i = 0; i < 4; ++i) tmp[i] = s[i] + 0.5 * DT * k1[i];
            rhs(t + 0.5 * DT, tmp, k2);
            for (int i = 0; i < 4; ++i) tmp[i] = s[i] + 0.5 * DT * k2[i];
            rhs(t + 0.5 * DT, tmp, k3);
            for (int i = 0; i < 4; ++i) tmp[i] = s[i] + DT * k3[i];
            rhs(t + DT, tmp, k4);
            for (int i = 0; i < 4; ++i) {
                s[i] += (DT / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                if (!std::isfinite(s[i]) || std::abs(s[i]) > 1e4) {
                    for (int j = step; j < STEPS; ++j) { out1[j] = 1e4; out2[j] = 1e4; }
                    return;
                }
            }
            out1[step] = s[0];
            out2[step] = s[2];
        }
    }

    OdeDuffingVdP8D() { simulate(true_p, ref_y1, ref_y2); }
    std::size_t size() const noexcept { return N; }
    double lower(std::size_t d) const noexcept { return lo_v[d]; }
    double upper(std::size_t d) const noexcept { return hi_v[d]; }
    double evaluate(ga::View<const double> x) const {
        std::vector<double> y1, y2;
        simulate(x.data, y1, y2);
        double mse = 0.0;
        for (int i = 0; i < STEPS; ++i) {
            const double e1 = y1[i] - ref_y1[i];
            const double e2 = y2[i] - ref_y2[i];
            mse += e1 * e1 + e2 * e2;
        }
        return mse / double(STEPS);
    }
};

// 2. Shifted & Orthogonally Rotated CEC-style Hybrid Composition 12D (Bent Cigar + Rosenbrock + Rastrigin)
struct CecRotHybrid12D {
    static constexpr std::size_t N = 12;
    std::vector<double> Q, shift;
    CecRotHybrid12D() : Q(make_orthogonal(N, 0xC3C12ULL)), shift(N) {
        ga::Random rng(0x51F712ULL);
        for (std::size_t i = 0; i < N; ++i) shift[i] = -2.2 + 4.4 * rng.unit();
    }
    std::size_t size() const noexcept { return N; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double z[N];
        for (std::size_t i = 0; i < N; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < N; ++j) s += Q[i * N + j] * (x[j] - shift[j]);
            z[i] = s;
        }
        // Group 1 (0..3): Bent Cigar (kappa = 1e6, scaled down by 1e-4 for balanced hybrid scale)
        double f1 = z[0] * z[0];
        for (std::size_t i = 1; i < 4; ++i) f1 += 1e4 * z[i] * z[i];
        // Group 2 (4..7): Shifted Rosenbrock
        double f2 = 0.0;
        for (std::size_t i = 4; i < 7; ++i) {
            const double a = z[i] + 1.0, b = z[i + 1] + 1.0;
            f2 += 100.0 * (b - a * a) * (b - a * a) + (1.0 - a) * (1.0 - a);
        }
        // Group 3 (8..11): Rastrigin multimodal
        double f3 = 0.0;
        for (std::size_t i = 8; i < 12; ++i) {
            f3 += z[i] * z[i] + 10.0 * (1.0 - std::cos(2.0 * 3.14159265358979323846 * z[i]));
        }
        return f1 + f2 + f3;
    }
};

// 3. Shifted & Rotated Rosenbrock (configurable dimension: 20D and 30D)
struct RotRosenbrock {
    std::size_t n;
    std::vector<double> Q, shift;
    RotRosenbrock(std::size_t dim, std::uint64_t seed) : n(dim), Q(make_orthogonal(dim, seed)), shift(dim) {
        ga::Random rng(seed ^ 0xABCDEFULL);
        for (std::size_t i = 0; i < n; ++i) shift[i] = -1.5 + 3.0 * rng.unit();
    }
    std::size_t size() const noexcept { return n; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const {
        std::vector<double> z(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < n; ++j) s += Q[i * n + j] * (x[j] - shift[j]);
            z[i] = s + 1.0;
        }
        double sum = 0.0;
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const double t1 = z[i + 1] - z[i] * z[i];
            const double t2 = 1.0 - z[i];
            sum += 100.0 * t1 * t1 + t2 * t2;
        }
        return sum;
    }
};

// 4. Shifted & Rotated Ellipsoid (kappa = 1e6, 30D)
struct RotEllipsoid {
    std::size_t n;
    std::vector<double> Q, shift;
    RotEllipsoid(std::size_t dim, std::uint64_t seed) : n(dim), Q(make_orthogonal(dim, seed)), shift(dim) {
        ga::Random rng(seed ^ 0x123456ULL);
        for (std::size_t i = 0; i < n; ++i) shift[i] = -2.0 + 4.0 * rng.unit();
    }
    std::size_t size() const noexcept { return n; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < n; ++j) s += Q[i * n + j] * (x[j] - shift[j]);
            const double w = std::pow(1e6, double(i) / double(std::max<std::size_t>(1, n - 1)));
            sum += w * s * s;
        }
        return sum;
    }
};

// 5. Noisy Hartmann-6 (sigma = 0.05; true minimum = -3.32236801141551)
struct NoisyHartmann6 {
    static constexpr double OPT = -3.32236801141551;
    double noise_std;
    mutable ga::Random noise_rng;
    explicit NoisyHartmann6(std::uint64_t seed, double sigma = 0.05) : noise_std(sigma), noise_rng(seed) {}
    std::size_t size() const noexcept { return 6; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    static double evaluate_true(ga::View<const double> x) noexcept {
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
    double evaluate(ga::View<const double> x) const noexcept {
        return evaluate_true(x) + noise_std * noise_rng.normal();
    }
};

// ============================================================================
// TRACK 2: EXPENSIVE CONSTRAINED & MULTI-OBJECTIVE BENCHMARKS
// ============================================================================

// 6. Welded Beam Engineering Design (4D, 7 nonlinear inequality constraints; best known ~ 1.724852)
struct WeldedBeam4D {
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 7; }
    double lower(std::size_t d) const noexcept {
        static constexpr double lo[4] = {0.1, 0.1, 0.1, 0.1};
        return lo[d];
    }
    double upper(std::size_t d) const noexcept {
        static constexpr double hi[4] = {2.0, 10.0, 10.0, 2.0};
        return hi[d];
    }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const double h = x[0], l = x[1], t = x[2], b = x[3];
        const double P = 6000.0, L = 14.0, E = 30e6, G = 12e6;
        const double tau_max = 13600.0, sig_max = 30000.0, delta_max = 0.25;
        const double f = 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l);
        const double tau1 = P / (std::sqrt(2.0) * h * l);
        const double M = P * (L + l * 0.5);
        const double R = std::sqrt(0.25 * l * l + 0.25 * (h + t) * (h + t));
        const double J = 2.0 * (std::sqrt(2.0) * h * l * (l * l / 12.0 + 0.25 * (h + t) * (h + t)));
        const double tau2 = M * R / J;
        const double tau = std::sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * R)) + tau2 * tau2);
        const double sigma = 6.0 * P * L / (b * t * t);
        const double delta = 4.0 * P * L * L * L / (E * b * t * t * t);
        const double Pc = (4.013 * E * std::sqrt(t * t * b * b * b * b * b * b / 36.0) / (L * L))
                        * (1.0 - (t / (2.0 * L)) * std::sqrt(E / (4.0 * G)));
        g[0] = (tau - tau_max) / tau_max;
        g[1] = (sigma - sig_max) / sig_max;
        g[2] = h - b;
        g[3] = 0.10471 * h * h + 0.04811 * t * b * (14.0 + l) - 5.0;
        g[4] = 0.125 - h;
        g[5] = (delta - delta_max) / delta_max;
        g[6] = (P - Pc) / P;
        return f;
    }
};

// 7. Narrow Feasible Corridor 8D (3 coupled nonlinear inequalities, feasible vol < 1.5%)
struct NarrowCorridor8D {
    static constexpr std::size_t N = 8;
    std::vector<double> Q;
    NarrowCorridor8D() : Q(make_orthogonal(N, 0xC0881DULL)) {}
    std::size_t size() const noexcept { return N; }
    std::size_t num_constraints() const noexcept { return 3; }
    double lower(std::size_t) const noexcept { return -3.0; }
    double upper(std::size_t) const noexcept { return 3.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        double z[N];
        for (std::size_t i = 0; i < N; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < N; ++j) s += Q[i * N + j] * x[j];
            z[i] = s;
        }
        double f = 0.0;
        for (std::size_t i = 0; i < N; ++i) f += (1.0 + 3.0 * double(i)) * (z[i] - 0.8) * (z[i] - 0.8);
        double r2 = 0.0;
        for (std::size_t i = 0; i < N; ++i) r2 += z[i] * z[i];
        // Shell + linear halfspace + nonlinear coupling
        g[0] = r2 - 2.6;
        g[1] = 1.4 - r2;
        g[2] = (z[0] + z[1] + z[2]) - 1.2;
        return f;
    }
};

// 8. Disconnected Non-Convex Rotated ZDT3-10D (Multi-Objective, 2 objectives)
struct RotZdt3Box10 {
    static constexpr std::size_t N = 10;
    using Gene = double;
    std::size_t size() const noexcept { return N; }
    std::size_t num_objectives() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const {
        for (std::size_t i = 0; i < N; ++i) x[i] = rng.unit();
    }
    void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
        const double f1 = x[0];
        double s = 0.0;
        for (std::size_t i = 1; i < N; ++i) {
            // Nonlinear linkage: optimal x_i depends on x_0!
            const double target = 0.25 + 0.5 * std::sin(3.14159265358979323846 * f1 + 0.4 * double(i));
            const double d = x[i] - std::max(0.0, std::min(1.0, target));
            s += d * d;
        }
        const double g = 1.0 + 9.0 * s / double(N - 1);
        const double r = f1 / g;
        f[0] = f1;
        f[1] = g * (1.0 - std::sqrt(std::max(0.0, r)) - r * std::sin(10.0 * 3.14159265358979323846 * f1)) + 1.0;
    }
    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const {
        ga::real::sbx_crossover(a, b, out, 0.0, 1.0, 15.0, rng);
    }
    void mutate(ga::View<double> x, ga::Random& rng) const {
        ga::real::polynomial_mutation(x, 0.0, 1.0, 1.0 / double(N), 20.0, rng);
    }
};

// Exact 2D Dominated Hypervolume (minimization) wrt reference point (ref0, ref1)
static double compute_hv_2d(std::vector<std::pair<double, double>> pts, double ref0, double ref1) {
    std::vector<std::pair<double, double>> filt;
    for (auto p : pts) if (p.first < ref0 && p.second < ref1) filt.push_back(p);
    if (filt.empty()) return 0.0;
    std::sort(filt.begin(), filt.end());
    double hv = 0.0, cur_y = ref1;
    for (auto const& p : filt) {
        if (p.second < cur_y) {
            hv += (ref0 - p.first) * (cur_y - p.second);
            cur_y = p.second;
        }
    }
    return hv;
}

// ============================================================================
// TRACK 3: HARD STRUCTURED COMBINATORIAL GENERATORS
// ============================================================================

// Frustrated Modular Partial Weighted MaxSAT (500 vars, 50 blocks of 10, inter-block hard clauses, Zipf soft weights)
static problems::MaxSat make_hard_pwmaxsat_500(problems::MaxSatConfig cfg) {
    const int N = 500, BLOCK = 10, NBLOCKS = N / BLOCK;
    std::mt19937_64 rng(0x5A7500ULL);
    std::vector<int> planted(N);
    for (int i = 0; i < N; ++i) planted[i] = int(rng() & 1);

    std::vector<problems::WeightedClause> clauses;
    auto lit_for = [&](int v, bool sat_planted) {
        const int sign = (planted[v] ? 1 : -1) * (sat_planted ? 1 : -1);
        return sign * (v + 1);
    };

    // 1. Intra-block hard 3-clauses (satisfied by planted) + frustrated soft 2/3-clauses
    for (int b = 0; b < NBLOCKS; ++b) {
        const int base = b * BLOCK;
        // 4 hard 3-clauses per block (200 hard clauses)
        for (int c = 0; c < 4; ++c) {
            int v0 = base + int(rng() % BLOCK);
            int v1 = base + int(rng() % BLOCK);
            int v2 = base + int(rng() % BLOCK);
            while (v1 == v0) v1 = base + int(rng() % BLOCK);
            while (v2 == v0 || v2 == v1) v2 = base + int(rng() % BLOCK);
            clauses.push_back(problems::WeightedClause::make_hard({
                lit_for(v0, true), lit_for(v1, (rng() & 1) != 0), lit_for(v2, (rng() & 1) != 0)
            }));
        }
        // 24 frustrated soft 2-clauses per block with heavy Zipf weights (1,200 soft clauses)
        for (int c = 0; c < 24; ++c) {
            int v0 = base + int(rng() % BLOCK);
            int v1 = base + int(rng() % BLOCK);
            while (v1 == v0) v1 = base + int(rng() % BLOCK);
            bool flip_both = (rng() % 5 == 0); // 20% frustrated against planted!
            std::int64_t w = 1 + static_cast<std::int64_t>(500.0 / std::pow(1.0 + double(rng() % 20), 1.4));
            clauses.push_back(problems::WeightedClause{
                0.0, {lit_for(v0, !flip_both), lit_for(v1, (rng() % 3 == 0) && !flip_both)}, false, w, true
            });
        }
    }
    // 2. Inter-block coupling: 150 hard 3-clauses + 400 soft 3-clauses
    for (int c = 0; c < 150; ++c) {
        int b0 = int(rng() % NBLOCKS), b1 = (b0 + 1 + int(rng() % 5)) % NBLOCKS;
        int v0 = b0 * BLOCK + int(rng() % BLOCK);
        int v1 = b1 * BLOCK + int(rng() % BLOCK);
        int v2 = b1 * BLOCK + int(rng() % BLOCK);
        while (v2 == v1) v2 = b1 * BLOCK + int(rng() % BLOCK);
        clauses.push_back(problems::WeightedClause::make_hard({
            lit_for(v0, true), lit_for(v1, (rng() & 1) != 0), lit_for(v2, (rng() & 1) != 0)
        }));
    }
    for (int c = 0; c < 400; ++c) {
        int v0 = int(rng() % N), v1 = int(rng() % N), v2 = int(rng() % N);
        while (v1 == v0) v1 = int(rng() % N);
        while (v2 == v0 || v2 == v1) v2 = int(rng() % N);
        std::int64_t w = 5 + int(rng() % 100);
        clauses.push_back(problems::WeightedClause{
            0.0, {lit_for(v0, (rng() & 1) != 0), lit_for(v1, (rng() & 1) != 0), lit_for(v2, (rng() & 1) != 0)},
            false, w, true
        });
    }
    return problems::MaxSat(N, clauses, cfg);
}

// Structured QAPLIB-style Grid-60 (6x10 Manhattan grid + sparse clustered flows)
static problems::Qap make_hard_qap_grid60(problems::QapConfig cfg) {
    const int N = 60;
    std::vector<double> F(N * N, 0.0), D(N * N, 0.0);
    for (int i = 0; i < N; ++i) {
        int r1 = i / 10, c1 = i % 10;
        for (int j = 0; j < N; ++j) {
            int r2 = j / 10, c2 = j % 10;
            D[i * N + j] = double(std::abs(r1 - r2) + std::abs(c1 - c2));
        }
    }
    std::mt19937_64 rng(0x9A960ULL);
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            bool same_cluster = (i / 10 == j / 10);
            double p = same_cluster ? 0.55 : 0.08;
            if (double(rng() % 1000) / 1000.0 < p) {
                double val = same_cluster ? double(10 + rng() % 90) : double(1 + rng() % 15);
                F[i * N + j] = F[j * N + i] = val;
            }
        }
    }
    return problems::Qap(N, F, D, cfg);
}

// Hard Asymmetric Real-Valued QAP-50 (non-zero diagonal, strong asymmetry)
static problems::Qap make_hard_qap_asym50(problems::QapConfig cfg) {
    const int N = 50;
    std::vector<double> F(N * N, 0.0), D(N * N, 0.0);
    std::mt19937_64 rng(0xA5150ULL);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                F[i * N + j] = double(rng() % 20) * 0.5;
                D[i * N + j] = double(rng() % 10) * 0.25;
            } else {
                bool sparse_hit = (i / 8 == j / 8) ? (rng() % 10 < 5) : (rng() % 10 < 1);
                F[i * N + j] = sparse_hit ? (1.0 + double(rng() % 100) * 0.73) : 0.0;
                D[i * N + j] = 0.5 + double(rng() % 100) * 0.41;
            }
        }
    }
    return problems::Qap(N, F, D, cfg);
}

// Hard Clustered TSP (20 tight clusters on 10,000 x 10,000 with long bridges)
static std::vector<problems::Point> make_clustered_tsp(int n, int n_clusters, std::uint64_t seed) {
    ga::Random rng(seed);
    std::vector<problems::Point> centers(n_clusters);
    for (int c = 0; c < n_clusters; ++c) {
        centers[c] = {rng.unit() * 10000.0, rng.unit() * 10000.0};
    }
    std::vector<problems::Point> pts;
    pts.reserve(n);
    for (int i = 0; i < n; ++i) {
        int c = i % n_clusters;
        double rad = (c % 4 == 0) ? 45.0 : 120.0;
        pts.push_back({centers[c].x + rad * rng.normal(), centers[c].y + rad * rng.normal()});
    }
    return pts;
}

// ============================================================================
// RUNNERS & JSON EMITTER
// ============================================================================

template<class SolverFactory, class TrueEvalFn>
void run_continuous_record(std::ostream& out, const std::string& track, const std::string& prob_name,
                           const std::string& solver_name, int seed, std::size_t budget_evals,
                           SolverFactory&& factory, TrueEvalFn&& true_eval) {
    // Evaluate at 25%, 50%, 75%, 100% checkpoints for anytime convergence curves
    const std::size_t cks[4] = {
        std::max<std::size_t>(1, budget_evals / 4),
        std::max<std::size_t>(1, budget_evals / 2),
        std::max<std::size_t>(1, (3 * budget_evals) / 4),
        budget_evals
    };
    double ck_scores[4] = {0, 0, 0, 0};
    auto t0 = Clock::now();
    auto solver = factory(seed);
    std::size_t done = 0;
    for (int k = 0; k < 4; ++k) {
        std::size_t step = cks[k] - done;
        if (step > 0) {
            ga::Budget b(step);
            solver.run(b);
            done += step;
        }
        ck_scores[k] = true_eval(solver.best());
    }
    const double elapsed_ms = ms_since(t0);
    out << "{\"track\":\"" << track << "\",\"problem\":\"" << prob_name
        << "\",\"solver\":\"" << solver_name << "\",\"seed\":" << seed
        << ",\"budget_evals\":" << budget_evals
        << ",\"evals\":" << solver.evaluations
        << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << elapsed_ms
        << ",\"score\":" << std::scientific << std::setprecision(10) << ck_scores[3]
        << ",\"anytime\":[" << ck_scores[0] << "," << ck_scores[1] << "," << ck_scores[2] << "," << ck_scores[3] << "]}\n";
}

template<class Prob, class TrueEvalFn>
void run_track1a_problem(std::ostream& out, const std::string& name, Prob& prob_template,
                         std::size_t budget_evals, int n_seeds, TrueEvalFn&& true_eval, bool reseed_prob = false) {
    for (int s = 0; s < n_seeds; ++s) {
        const std::uint64_t seed = 1001ULL + std::uint64_t(s) * 97ULL;
        auto make_prob = [&](std::uint64_t sd) -> Prob {
            if constexpr (std::is_same_v<Prob, NoisyHartmann6>) {
                (void)reseed_prob;
                return NoisyHartmann6(sd ^ 0x999ULL, prob_template.noise_std);
            } else {
                (void)sd; (void)reseed_prob;
                return prob_template;
            }
        };

        // 1. LShade
        {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "LShade", s, budget_evals,
                [&](int) {
                    ga::real::LShadeConfig cfg;
                    cfg.lpsr_evaluations = budget_evals;
                    return ga::real::LShade<Prob>(p, seed, cfg);
                }, true_eval);
        }
        // 2. SepCmaEs
        {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "SepCmaEs", s, budget_evals,
                [&](int) { return ga::real::SepCmaEs<Prob>(p, seed); }, true_eval);
        }
        // 3. CovCmaEs (V8.2)
        {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "CovCmaEs", s, budget_evals,
                [&](int) { return ga::real::CovCmaEs<Prob>(p, seed); }, true_eval);
        }
        // 4. BayesOpt (TuRBO + Rank-GP)
        {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "BayesOpt", s, budget_evals,
                [&](int) { return ga::surrogate::BayesOpt<Prob>(p, seed); }, true_eval);
        }
        // 4b. BayesOpt(noisy) (V8.3 GP-denoised incumbent + plug-in noisy EI)
        if constexpr (std::is_same_v<Prob, NoisyHartmann6>) {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "BayesOpt(noisy)", s, budget_evals,
                [&](int) {
                    ga::surrogate::BayesOptConfig bcfg;
                    bcfg.noisy_observations = true;
                    return ga::surrogate::BayesOpt<Prob>(p, seed, bcfg);
                }, true_eval);
        }
        // 5. SurrogateLShade
        {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "SurrogateLShade", s, budget_evals,
                [&](int) {
                    ga::surrogate::SurrogateLShadeConfig cfg;
                    cfg.base.lpsr_evaluations = budget_evals;
                    return ga::surrogate::SurrogateLShade<Prob>(p, seed, cfg);
                }, true_eval);
        }
        // 6. SurrogateSepCmaEs
        {
            Prob p = make_prob(seed);
            run_continuous_record(out, "track1a_expensive", name, "SurrogateSepCmaEs", s, budget_evals,
                [&](int) { return ga::surrogate::SurrogateSepCmaEs<Prob>(p, seed); }, true_eval);
        }
        // 7. Hybrid BayesOpt (80%) + PowellPolisher (20%)
        {
            Prob p = make_prob(seed);
            const std::size_t bo_evals = (budget_evals * 4) / 5;
            const std::size_t pw_evals = budget_evals - bo_evals;
            const std::size_t cks[4] = {
                std::max<std::size_t>(1, budget_evals / 4),
                std::max<std::size_t>(1, budget_evals / 2),
                std::max<std::size_t>(1, (3 * budget_evals) / 4),
                budget_evals
            };
            double ck_scores[4] = {0, 0, 0, 0};
            auto t0 = Clock::now();
            ga::surrogate::BayesOpt<Prob> bo(p, seed);
            std::size_t done = 0;
            for (int k = 0; k < 3; ++k) {
                std::size_t target = std::min(cks[k], bo_evals);
                if (target > done) { ga::Budget b(target - done); bo.run(b); done = target; }
                ck_scores[k] = true_eval(bo.best());
            }
            if (bo_evals > done) { ga::Budget b(bo_evals - done); bo.run(b); done = bo_evals; }
            ga::real::PowellPolisher<Prob> pw(p);
            pw.seed_from(bo.best(), bo.best_score());
            if (pw_evals > 0) { ga::Budget bp(pw_evals); pw.run(bp); }
            // Keep overall best between BO and Powell (especially important on noisy problems)
            const double s_bo = true_eval(bo.best());
            const double s_pw = pw.has_best() ? true_eval(pw.best()) : s_bo;
            ck_scores[3] = (pw.has_best() && pw.best_score() < bo.best_score()) ? s_pw : s_bo;
            const double elapsed_ms = ms_since(t0);
            out << "{\"track\":\"track1a_expensive\",\"problem\":\"" << name
                << "\",\"solver\":\"BayesOpt+Powell\",\"seed\":" << s
                << ",\"budget_evals\":" << budget_evals
                << ",\"evals\":" << (bo.evaluations + pw.evaluations)
                << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << elapsed_ms
                << ",\"score\":" << std::scientific << std::setprecision(10) << ck_scores[3]
                << ",\"anytime\":[" << ck_scores[0] << "," << ck_scores[1] << "," << ck_scores[2] << "," << ck_scores[3] << "]}\n";
        }
    }
}

int main(int argc, char** argv) {
    std::string out_path = "hard_results.jsonl";
    if (argc >= 2) out_path = argv[1];
    std::ofstream out(out_path);
    if (!out) { std::cerr << "Cannot open " << out_path << "\n"; return 1; }

    // ------------------------------------------------------------------------
    // TRACK 1A: Expensive Continuous Black-Box (9 seeds each, tight budgets)
    // ------------------------------------------------------------------------
    std::cerr << "=== Running Track 1A: Expensive Continuous Black-Box ===\n";
    {
        OdeDuffingVdP8D ode;
        run_track1a_problem(out, "ODE-DuffingVdP-8D", ode, 120, 9, [&](ga::View<const double> x) { return ode.evaluate(x); });
    }
    {
        CecRotHybrid12D cec;
        run_track1a_problem(out, "CEC-RotHybrid-12D", cec, 180, 9, [&](ga::View<const double> x) { return cec.evaluate(x); });
    }
    {
        RotRosenbrock r20(20, 0x2020ULL);
        run_track1a_problem(out, "RotRosenbrock-20D", r20, 250, 9, [&](ga::View<const double> x) { return r20.evaluate(x); });
    }
    {
        NoisyHartmann6 nh(1, 0.05);
        run_track1a_problem(out, "NoisyHartmann6", nh, 100, 9,
            [&](ga::View<const double> x) { return NoisyHartmann6::evaluate_true(x); }, true);
    }
    {
        NoisyHartmann6 nh_hi(1, 0.10);
        run_track1a_problem(out, "NoisyHartmann6-HighNoise", nh_hi, 100, 9,
            [&](ga::View<const double> x) { return NoisyHartmann6::evaluate_true(x); }, true);
    }

    // ------------------------------------------------------------------------
    // TRACK 1B: Medium-Budget Non-Separable 30D (7 seeds, 5,000 evals)
    // ------------------------------------------------------------------------
    std::cerr << "=== Running Track 1B: 30D Non-Separable Medium-Budget (5,000 evals) ===\n";
    {
        RotEllipsoid e30(30, 0xE30ULL);
        RotRosenbrock r30(30, 0xB30ULL ^ 0x3030ULL);
        auto run_1b = [&](const std::string& name, auto& prob) {
            using P = std::decay_t<decltype(prob)>;
            const std::size_t B = 5000;
            for (int s = 0; s < 7; ++s) {
                const std::uint64_t seed = 2001ULL + std::uint64_t(s) * 131ULL;
                run_continuous_record(out, "track1b_nonsep30d", name, "LShade", s, B,
                    [&](int) { ga::real::LShadeConfig c; c.lpsr_evaluations = B; return ga::real::LShade<P>(prob, seed, c); },
                    [&](ga::View<const double> x) { return prob.evaluate(x); });
                run_continuous_record(out, "track1b_nonsep30d", name, "SepCmaEs", s, B,
                    [&](int) { return ga::real::SepCmaEs<P>(prob, seed); },
                    [&](ga::View<const double> x) { return prob.evaluate(x); });
                run_continuous_record(out, "track1b_nonsep30d", name, "CovCmaEs", s, B,
                    [&](int) { return ga::real::CovCmaEs<P>(prob, seed); },
                    [&](ga::View<const double> x) { return prob.evaluate(x); });
                // CovCmaEs (4000) + PowellPolisher (1000)
                auto t0 = Clock::now();
                ga::real::CovCmaEs<P> cma(prob, seed);
                double ck[4] = {};
                { ga::Budget b(1250); cma.run(b); ck[0] = cma.best_score(); }
                { ga::Budget b(1250); cma.run(b); ck[1] = cma.best_score(); }
                { ga::Budget b(1250); cma.run(b); ck[2] = cma.best_score(); }
                { ga::Budget b(250);  cma.run(b); }
                ga::real::PowellPolisher<P> pw(prob);
                pw.seed_from(cma.best(), cma.best_score());
                { ga::Budget b(1000); pw.run(b); }
                ck[3] = pw.best_score();
                out << "{\"track\":\"track1b_nonsep30d\",\"problem\":\"" << name
                    << "\",\"solver\":\"CovCmaEs+Powell\",\"seed\":" << s
                    << ",\"budget_evals\":" << B << ",\"evals\":" << (cma.evaluations + pw.evaluations)
                    << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << ms_since(t0)
                    << ",\"score\":" << std::scientific << std::setprecision(10) << ck[3]
                    << ",\"anytime\":[" << ck[0] << "," << ck[1] << "," << ck[2] << "," << ck[3] << "]}\n";
            }
        };
        run_1b("RotEllipsoid-30D", e30);
        run_1b("RotRosenbrock-30D", r30);
    }

    // ------------------------------------------------------------------------
    // TRACK 2: Expensive Constrained & Multi-Objective Black-Box (9 seeds)
    // ------------------------------------------------------------------------
    std::cerr << "=== Running Track 2: Expensive Constrained & Multi-Objective ===\n";
    {
        auto run_cons = [&](const std::string& name, auto& prob, std::size_t B) {
            using P = std::decay_t<decltype(prob)>;
            for (int s = 0; s < 9; ++s) {
                const std::uint64_t seed = 3001ULL + std::uint64_t(s) * 89ULL;
                // ConstrainedLShade
                {
                    auto t0 = Clock::now();
                    ga::constrained::ConstrainedLShadeConfig cfg;
                    cfg.base.lpsr_evaluations = B;
                    ga::constrained::ConstrainedLShade<P> sl(prob, seed, cfg);
                    ga::Budget b(B);
                    sl.run(b);
                    out << "{\"track\":\"track2_constrained\",\"problem\":\"" << name
                        << "\",\"solver\":\"ConstrainedLShade\",\"seed\":" << s
                        << ",\"budget_evals\":" << B << ",\"evals\":" << sl.evaluations
                        << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << ms_since(t0)
                        << ",\"feasible\":" << (sl.has_feasible() ? "true" : "false")
                        << ",\"score\":" << std::scientific << std::setprecision(10) << sl.best_score()
                        << ",\"violation\":" << sl.best_violation() << "}\n";
                }
                // ConstrainedBayesOpt
                {
                    auto t0 = Clock::now();
                    ga::constrained::ConstrainedBayesOpt<P> cbo(prob, seed);
                    ga::Budget b(B);
                    cbo.run(b);
                    out << "{\"track\":\"track2_constrained\",\"problem\":\"" << name
                        << "\",\"solver\":\"ConstrainedBayesOpt\",\"seed\":" << s
                        << ",\"budget_evals\":" << B << ",\"evals\":" << cbo.evaluations
                        << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << ms_since(t0)
                        << ",\"feasible\":" << (cbo.has_feasible() ? "true" : "false")
                        << ",\"score\":" << std::scientific << std::setprecision(10) << cbo.best_score()
                        << ",\"violation\":" << cbo.best_violation() << "}\n";
                }
            }
        };
        WeldedBeam4D wb;
        run_cons("WeldedBeam-4D", wb, 120);
        NarrowCorridor8D nc;
        run_cons("NarrowCorridor-8D", nc, 150);

        // Multi-Objective: RotZDT3-10D at 160 evals
        RotZdt3Box10 zdt3;
        const std::size_t B_mo = 160;
        for (int s = 0; s < 9; ++s) {
            const std::uint64_t seed = 4001ULL + std::uint64_t(s) * 73ULL;
            // MoeaD
            {
                auto t0 = Clock::now();
                ga::MoeadConfig mcfg;
                mcfg.subproblems = 25;
                ga::MoeaD<RotZdt3Box10> mo(zdt3, seed, mcfg);
                ga::Budget b(B_mo);
                mo.run(b);
                std::vector<std::pair<double, double>> pts;
                for (std::size_t i = 0; i < mo.population_size(); ++i) {
                    auto f = mo.member_objectives(i);
                    pts.push_back({f[0], f[1]});
                }
                const double hv = compute_hv_2d(pts, 1.2, 5.0);
                out << "{\"track\":\"track2_mo\",\"problem\":\"RotZDT3-10D\",\"solver\":\"MoeaD\",\"seed\":" << s
                    << ",\"budget_evals\":" << B_mo << ",\"evals\":" << mo.evaluations
                    << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << ms_since(t0)
                    << ",\"hypervolume\":" << std::setprecision(8) << hv << "}\n";
            }
            // SurrogateMoeaD
            {
                auto t0 = Clock::now();
                ga::surrogate::SurrogateMoeadConfig scfg;
                scfg.subproblems = 25;
                ga::surrogate::SurrogateMoeaD<RotZdt3Box10> smo(zdt3, seed, scfg);
                ga::Budget b(B_mo);
                smo.run(b);
                std::vector<std::pair<double, double>> pts;
                for (std::size_t i = 0; i < smo.population_size(); ++i) {
                    auto f = smo.objectives(i);
                    pts.push_back({f[0], f[1]});
                }
                const double hv = compute_hv_2d(pts, 1.2, 5.0);
                out << "{\"track\":\"track2_mo\",\"problem\":\"RotZDT3-10D\",\"solver\":\"SurrogateMoeaD\",\"seed\":" << s
                    << ",\"budget_evals\":" << B_mo << ",\"evals\":" << smo.evaluations
                    << ",\"elapsed_ms\":" << std::fixed << std::setprecision(4) << ms_since(t0)
                    << ",\"hypervolume\":" << std::setprecision(8) << hv << "}\n";
            }
        }
    }

    // ------------------------------------------------------------------------
    // TRACK 3: Hard Structured Combinatorial (Quality-First, 7 seeds, 0.4s each)
    // ------------------------------------------------------------------------
    std::cerr << "=== Running Track 3: Hard Structured Combinatorial ===\n";
    const double COMB_SEC = 0.40;
    const int COMB_SEEDS = 7;

    // 3A: Hard Frustrated Partial Weighted MaxSAT-500
    {
        problems::MaxSatConfig c0, c8;
        c0.px_exact_block_limit = 0;
        c8.px_exact_block_limit = 8;
        problems::MaxSat ms0 = make_hard_pwmaxsat_500(c0);
        problems::MaxSat ms8 = make_hard_pwmaxsat_500(c8);
        for (int s = 0; s < COMB_SEEDS; ++s) {
            const std::uint64_t seed = 5001ULL + std::uint64_t(s) * 101ULL;
            auto emit_ms = [&](const std::string& solver, problems::MaxSatCost best, double ms_t, std::uint64_t work) {
                out << "{\"track\":\"track3_combinatorial\",\"problem\":\"Hard-PWMaxSAT-500\",\"solver\":\"" << solver
                    << "\",\"seed\":" << s << ",\"elapsed_ms\":" << std::fixed << std::setprecision(2) << ms_t
                    << ",\"work\":" << work << ",\"feasible\":" << (best.feasible() ? "true" : "false")
                    << ",\"hard_unsat\":" << best.hard_unsat << ",\"score\":" << best.soft_unsat_int << "}\n";
            };
            {
                auto t0 = Clock::now();
                ga::Engine<problems::MaxSat> eng(ms0, seed);
                ga::Budget b(Clock::now(), COMB_SEC);
                eng.run(b);
                emit_ms("Engine(px=0)", eng.best_score(), ms_since(t0), b.work);
            }
            {
                auto t0 = Clock::now();
                ga::Engine<problems::MaxSat> eng(ms8, seed);
                ga::Budget b(Clock::now(), COMB_SEC);
                eng.run(b);
                emit_ms("Engine(px=8)", eng.best_score(), ms_since(t0), b.work);
            }
            {
                auto t0 = Clock::now();
                ga::IslandEngine<problems::MaxSat> eng(ms8, seed);
                ga::Budget b(Clock::now(), COMB_SEC);
                eng.run(b);
                emit_ms("IslandEngine(px=8)", eng.best_score(), ms_since(t0), b.work);
            }
            {
                auto t0 = Clock::now();
                ga::ParallelIslandConfig pcfg;
                pcfg.islands = 4;
                ga::ParallelIslandEngine<problems::MaxSat> eng(ms8, seed, pcfg);
                ga::Budget b(Clock::now(), COMB_SEC);
                eng.run(b);
                emit_ms("ParallelIsland4T(px=8)", eng.best_score(), ms_since(t0), b.work);
            }
        }
    }

    // 3B: Hard Structured QAP (Grid-60 & Asymmetric Real-50)
    {
        auto run_qap_suite = [&](const std::string& pname, auto make_fn) {
            problems::QapConfig c0, c8;
            c0.bls_escapes = 0;
            c8.bls_escapes = 8;
            problems::Qap q0 = make_fn(c0);
            problems::Qap q8 = make_fn(c8);
            for (int s = 0; s < COMB_SEEDS; ++s) {
                const std::uint64_t seed = 6001ULL + std::uint64_t(s) * 103ULL;
                auto emit_q = [&](const std::string& solver, double score, double ms_t, std::uint64_t work) {
                    out << "{\"track\":\"track3_combinatorial\",\"problem\":\"" << pname << "\",\"solver\":\"" << solver
                        << "\",\"seed\":" << s << ",\"elapsed_ms\":" << std::fixed << std::setprecision(2) << ms_t
                        << ",\"work\":" << work << ",\"score\":" << std::setprecision(4) << score << "}\n";
                };
                {
                    auto t0 = Clock::now();
                    ga::Engine<problems::Qap> eng(q0, seed);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_q("Engine(Tabu)", eng.best_score(), ms_since(t0), b.work);
                }
                {
                    auto t0 = Clock::now();
                    ga::Engine<problems::Qap> eng(q8, seed);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_q("Engine(BLS=8)", eng.best_score(), ms_since(t0), b.work);
                }
                {
                    auto t0 = Clock::now();
                    ga::ParallelIslandConfig pcfg;
                    pcfg.islands = 4;
                    ga::ParallelIslandEngine<problems::Qap> eng(q8, seed, pcfg);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_q("ParallelIsland4T(BLS=8)", eng.best_score(), ms_since(t0), b.work);
                }
            }
        };
        run_qap_suite("Hard-QAP-Grid60", make_hard_qap_grid60);
        run_qap_suite("Hard-QAP-AsymReal50", make_hard_qap_asym50);
    }

    // 3C: Hard Clustered TSP (N=1000 with proven dense HK lower bound, and N=2200 sparse regime)
    {
        auto run_tsp_suite = [&](const std::string& pname, int N, int clusters, std::uint64_t gseed) {
            auto pts = make_clustered_tsp(N, clusters, gseed);
            problems::TspConfig c_def, c_sa;
            c_def.alpha_candidates = true;
            c_def.sparse_alpha_candidates = false;
            c_sa.alpha_candidates = true;
            c_sa.sparse_alpha_candidates = true;

            auto tb0 = Clock::now();
            problems::Tsp tsp_def(pts, false, c_def);
            const double build_def_ms = ms_since(tb0);
            const double hk_lb = tsp_def.one_tree_bound_valid() ? tsp_def.one_tree_bound() : 0.0;

            auto tb1 = Clock::now();
            problems::Tsp tsp_sa(pts, false, c_sa);
            const double build_sa_ms = ms_since(tb1);

            for (int s = 0; s < COMB_SEEDS; ++s) {
                const std::uint64_t seed = 7001ULL + std::uint64_t(s) * 107ULL;
                auto emit_t = [&](const std::string& solver, double score, double ms_t, double b_ms, std::uint64_t work) {
                    out << "{\"track\":\"track3_combinatorial\",\"problem\":\"" << pname << "\",\"solver\":\"" << solver
                        << "\",\"seed\":" << s << ",\"elapsed_ms\":" << std::fixed << std::setprecision(2) << ms_t
                        << ",\"build_ms\":" << b_ms << ",\"hk_lb\":" << std::setprecision(4) << hk_lb
                        << ",\"work\":" << work << ",\"score\":" << score << "}\n";
                };
                {
                    auto t0 = Clock::now();
                    ga::Engine<problems::Tsp> eng(tsp_def, seed);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_t("Engine(Default)", eng.best_score(), ms_since(t0), build_def_ms, b.work);
                }
                {
                    auto t0 = Clock::now();
                    ga::Engine<problems::Tsp> eng(tsp_sa, seed);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_t("Engine(SparseAlpha)", eng.best_score(), ms_since(t0), build_sa_ms, b.work);
                }
                {
                    auto t0 = Clock::now();
                    ga::IslandEngine<problems::Tsp> eng(tsp_sa, seed);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_t("IslandEngine(SparseAlpha)", eng.best_score(), ms_since(t0), build_sa_ms, b.work);
                }
                {
                    auto t0 = Clock::now();
                    ga::ParallelIslandConfig pcfg;
                    pcfg.islands = 4;
                    ga::ParallelIslandEngine<problems::Tsp> eng(tsp_sa, seed, pcfg);
                    ga::Budget b(Clock::now(), COMB_SEC);
                    eng.run(b);
                    emit_t("ParallelIsland4T(SparseAlpha)", eng.best_score(), ms_since(t0), build_sa_ms, b.work);
                }
            }
        };
        run_tsp_suite("Hard-TSP-Clustered1000", 1000, 20, 0x7591000ULL);
        run_tsp_suite("Hard-TSP-MultiScale2200", 2200, 28, 0x7592200ULL);
    }

    std::cerr << "=== DONE: wrote " << out_path << " ===\n";
    return 0;
}
