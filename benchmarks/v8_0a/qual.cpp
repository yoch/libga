// Dedicated V8.0a causal & paired A/B qualification harness (pinned V7.0.0 e8c2788 vs V8.0a HEAD).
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
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = ga::Budget::Clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void spin_wait_us(std::uint64_t delay_us) noexcept {
    if (delay_us == 0) return;
    const auto target = Clock::now() + std::chrono::microseconds(delay_us);
    while (Clock::now() < target) {}
}

// Exact 64-bit FNV-1a digest over raw IEEE-754 binary64 bit patterns of probe outputs (R2-B02)
std::string fnv1a_double_bits(std::vector<std::vector<double> const*> const& vecs) {
    std::uint64_t h = 14695981039346656037ULL;
    for (const auto* vp : vecs) {
        for (double x : *vp) {
            if (x == 0.0) x = 0.0; // canonicalize -0.0 to +0.0 for exact JSON round-trip parity (R2-B02)
            std::uint64_t bits = 0;
            std::memcpy(&bits, &x, sizeof(bits));
            for (int k = 0; k < 8; ++k) {
                h ^= ((bits >> (k * 8)) & 0xFFu);
                h *= 1099511628211ULL;
            }
        }
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h;
    return oss.str();
}

void print_vec(std::vector<double> const& v) {
    std::cout << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << v[i];
    }
    std::cout << "]";
}

void print_mat(std::vector<std::vector<double>> const& m) {
    std::cout << "[";
    for (std::size_t i = 0; i < m.size(); ++i) {
        if (i) std::cout << ",";
        print_vec(m[i]);
    }
    std::cout << "]";
}

struct UnitBox {
    std::size_t n;
    std::size_t size() const noexcept { return n; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
};

// =========================================================================
// Benchmark Problems (re-verified independently in benchmarks/v8_0a/report.py)
// =========================================================================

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

struct AnisoEllipsoid {
    std::size_t dim;
    std::size_t size() const noexcept { return dim; }
    double lower(std::size_t) const noexcept { return -2.0; }
    double upper(std::size_t) const noexcept { return 2.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        const double denom = double(dim > 1 ? dim - 1 : 1);
        for (std::size_t i = 0; i < dim; ++i) {
            const double w = std::pow(10.0, 4.0 * double(i) / denom);
            const double d = x[i] - 0.37;
            s += w * d * d;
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
    std::size_t size() const noexcept { return 2; }
    std::size_t num_constraints() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const bool in_pocket = (x[0] >= 0.04 && x[0] <= 0.22 && x[1] >= 0.04 && x[1] <= 0.22);
        g[0] = in_pocket ? -1.0 : 1.0;
        g[1] = x[0] - 0.28;
        return (x[0] - 0.13) * (x[0] - 0.13) + (x[1] - 0.13) * (x[1] - 0.13);
    }
};

struct MixedPlateau4D {
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 3; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const bool in_pocket =
            (x[0] >= 0.02 && x[0] <= 0.34 && x[1] >= 0.02 && x[1] <= 0.34 &&
             x[2] >= 0.10 && x[2] <= 0.65 && x[3] >= 0.10 && x[3] <= 0.65);
        g[0] = in_pocket ? -1.0 : 1.0;
        g[1] = x[0] - 0.36;
        g[2] = x[1] - 0.36;
        double s = 0.0;
        for (std::size_t i = 0; i < 4; ++i) s += (x[i] - 0.2) * (x[i] - 0.2);
        return s;
    }
};

// E02 Adversarial / Unfavorable Plateau Cases
struct DisjointTwoPockets {
    std::size_t size() const noexcept { return 2; }
    std::size_t num_constraints() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const bool p1 = (x[0] >= 0.04 && x[0] <= 0.20 && x[1] >= 0.04 && x[1] <= 0.20);
        const bool p2 = (x[0] >= 0.80 && x[0] <= 0.96 && x[1] >= 0.80 && x[1] <= 0.96);
        g[0] = (p1 || p2) ? -1.0 : 1.0;
        // Non-monotone two-lobed informative constraint feasible near x[0] ~ 0 and x[0] ~ 1
        g[1] = -std::cos(6.28318530717958647692 * x[0]) + 0.15;
        return (x[0] - 0.88) * (x[0] - 0.88) + (x[1] - 0.88) * (x[1] - 0.88);
    }
};

struct MisleadingConsPlateau {
    std::size_t size() const noexcept { return 2; }
    std::size_t num_constraints() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        // True pocket lives ONLY in narrow left strip [0.02, 0.14] x [0.35, 0.65],
        // whereas non-monotone g[1] has a HUGE decoy feasible region x[0] >= 0.55 AND a tiny feasible sliver x[0] <= 0.15!
        const bool in_pocket = (x[0] >= 0.02 && x[0] <= 0.14 && x[1] >= 0.35 && x[1] <= 0.65);
        g[0] = in_pocket ? -1.0 : 1.0;
        g[1] = (x[0] - 0.15) * (0.55 - x[0]); // <= 0 when x[0] <= 0.15 OR x[0] >= 0.55
        return (x[0] - 0.08) * (x[0] - 0.08) + (x[1] - 0.50) * (x[1] - 0.50);
    }
};

struct CorrelatedConsPlateau {
    std::size_t size() const noexcept { return 3; }
    std::size_t num_constraints() const noexcept { return 3; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const bool in_pocket = (x[0] >= 0.05 && x[0] <= 0.30 && x[1] >= 0.05 && x[1] <= 0.30 && x[2] >= 0.20 && x[2] <= 0.60);
        g[0] = in_pocket ? -1.0 : 1.0;
        // Two strongly correlated constraints
        g[1] = x[0] + 0.9 * x[1] - 0.60;
        g[2] = 0.9 * x[0] + x[1] - 0.60;
        return (x[0] - 0.15) * (x[0] - 0.15) + (x[1] - 0.15) * (x[1] - 0.15) + (x[2] - 0.4) * (x[2] - 0.4);
    }
};

struct ImpossibleConsPlateau {
    std::size_t size() const noexcept { return 2; }
    std::size_t num_constraints() const noexcept { return 2; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        g[0] = 1.0; // truly impossible
        g[1] = x[0] - 0.5;
        return x[0] * x[0] + x[1] * x[1];
    }
};

// Independent counting & deadline-tracking wrappers (F01, F06)
template<class Base>
struct CountingSingle {
    Base base;
    std::uint64_t delay_us = 0;
    bool track_deadline = false;
    Clock::time_point deadline{};
    mutable std::uint64_t real_eval_calls = 0;
    mutable std::uint64_t finite_evals = 0;
    mutable std::uint64_t failed_evals = 0;
    mutable std::uint64_t started_before = 0;
    mutable std::uint64_t started_after = 0;
    mutable std::uint64_t completed_before = 0;
    mutable std::uint64_t completed_after = 0;
    mutable double eval_ms = 0.0;
    mutable bool has_admissible = false;
    mutable double admissible_score = std::numeric_limits<double>::infinity();
    mutable std::vector<double> admissible_x;

    explicit CountingSingle(Base b, std::uint64_t d_us = 0) : base(b), delay_us(d_us), admissible_x(b.size(), 0.0) {}
    void arm_deadline(Clock::time_point dl) noexcept {
        track_deadline = true;
        deadline = dl;
        started_before = started_after = completed_before = completed_after = 0;
        has_admissible = false;
        admissible_score = std::numeric_limits<double>::infinity();
    }
    std::size_t size() const noexcept { return base.size(); }
    double lower(std::size_t i) const noexcept { return base.lower(i); }
    double upper(std::size_t i) const noexcept { return base.upper(i); }
    double evaluate(ga::View<const double> x) const noexcept {
        const auto ts = Clock::now();
        if (track_deadline) {
            if (ts <= deadline) ++started_before;
            else ++started_after;
        }
        ++real_eval_calls;
        spin_wait_us(delay_us);
        const double sc = base.evaluate(x);
        const auto te = Clock::now();
        eval_ms += std::chrono::duration<double, std::milli>(te - ts).count();
        if (std::isfinite(sc)) ++finite_evals;
        else ++failed_evals;
        if (track_deadline) {
            if (te <= deadline) {
                ++completed_before;
                if (std::isfinite(sc) && (!has_admissible || sc < admissible_score)) {
                    has_admissible = true;
                    admissible_score = sc;
                    for (std::size_t i = 0; i < x.size; ++i) admissible_x[i] = x[i];
                }
            } else {
                ++completed_after;
            }
        }
        return sc;
    }
};

template<class Base>
struct CountingConstrained {
    Base base;
    std::uint64_t delay_us = 0;
    bool track_deadline = false;
    Clock::time_point deadline{};
    mutable std::uint64_t real_eval_calls = 0;
    mutable std::uint64_t finite_evals = 0;
    mutable std::uint64_t failed_evals = 0;
    mutable std::uint64_t first_feas_eval = 0;
    mutable std::uint64_t started_before = 0;
    mutable std::uint64_t started_after = 0;
    mutable std::uint64_t completed_before = 0;
    mutable std::uint64_t completed_after = 0;
    mutable double eval_ms = 0.0;
    mutable bool has_admissible = false;
    mutable ga::constrained::FeasibleMetrics adm_m{};
    mutable std::vector<double> adm_x, adm_g;

    explicit CountingConstrained(Base b, std::uint64_t d_us = 0)
        : base(b), delay_us(d_us), adm_x(b.size(), 0.0), adm_g(b.num_constraints(), 0.0) {}
    void arm_deadline(Clock::time_point dl) noexcept {
        track_deadline = true;
        deadline = dl;
        started_before = started_after = completed_before = completed_after = 0;
        has_admissible = false;
    }
    std::size_t size() const noexcept { return base.size(); }
    std::size_t num_constraints() const noexcept { return base.num_constraints(); }
    double lower(std::size_t i) const noexcept { return base.lower(i); }
    double upper(std::size_t i) const noexcept { return base.upper(i); }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const auto ts = Clock::now();
        if (track_deadline) {
            if (ts <= deadline) ++started_before;
            else ++started_after;
        }
        ++real_eval_calls;
        spin_wait_us(delay_us);
        const double sc = base.evaluate_constrained(x, g);
        const auto te = Clock::now();
        eval_ms += std::chrono::duration<double, std::milli>(te - ts).count();
        bool ok = std::isfinite(sc);
        for (std::size_t k = 0; k < g.size; ++k) if (!std::isfinite(g[k])) ok = false;
        if (ok) ++finite_evals;
        else ++failed_evals;
        if (ok) {
            const auto m = ga::constrained::compute_metrics(sc, ga::View<const double>{g.data, g.size});
            if (m.feasible && first_feas_eval == 0) first_feas_eval = real_eval_calls;
            if (track_deadline) {
                if (te <= deadline) {
                    ++completed_before;
                    if (!has_admissible || ga::constrained::deb_better<ga::Objective::minimize>(m, adm_m)) {
                        has_admissible = true;
                        adm_m = m;
                        for (std::size_t i = 0; i < x.size; ++i) adm_x[i] = x[i];
                        for (std::size_t k = 0; k < g.size; ++k) adm_g[k] = g[k];
                    }
                } else {
                    ++completed_after;
                }
            }
        }
        return sc;
    }
};

template<class Base>
struct CountingMultiObj {
    Base base;
    std::uint64_t delay_us = 0;
    bool track_deadline = false;
    Clock::time_point deadline{};
    std::size_t max_rec = 4096;
    mutable std::uint64_t real_eval_calls = 0;
    mutable std::uint64_t finite_evals = 0;
    mutable std::uint64_t failed_evals = 0;
    mutable std::uint64_t started_before = 0;
    mutable std::uint64_t started_after = 0;
    mutable std::uint64_t completed_before = 0;
    mutable std::uint64_t completed_after = 0;
    mutable double eval_ms = 0.0;
    mutable bool truncated = false;
    mutable std::vector<double> rec_x, rec_f;
    mutable std::vector<std::uint8_t> rec_adm;
    mutable std::size_t rec_cnt = 0;
    mutable std::size_t rec_adm_cnt = 0;

    explicit CountingMultiObj(Base b, std::uint64_t d_us = 0, std::size_t cap = 4096)
        : base(b), delay_us(d_us), max_rec(cap) {
        if (cap > 0) {
            rec_x.assign(cap * b.size(), 0.0);
            rec_f.assign(cap * b.num_objectives(), 0.0);
            rec_adm.assign(cap, 0);
        }
    }
    void arm_deadline(Clock::time_point dl) noexcept {
        track_deadline = true;
        deadline = dl;
        started_before = started_after = completed_before = completed_after = 0;
        rec_cnt = 0;
        rec_adm_cnt = 0;
        truncated = false;
    }
    std::size_t size() const noexcept { return base.size(); }
    std::size_t num_objectives() const noexcept { return base.num_objectives(); }
    double lower(std::size_t i) const noexcept { return base.lower(i); }
    double upper(std::size_t i) const noexcept { return base.upper(i); }
    void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
        const auto ts = Clock::now();
        if (track_deadline) {
            if (ts <= deadline) ++started_before;
            else ++started_after;
        }
        ++real_eval_calls;
        spin_wait_us(delay_us);
        base.evaluate_multi(x, f);
        const auto te = Clock::now();
        eval_ms += std::chrono::duration<double, std::milli>(te - ts).count();
        bool ok = true;
        for (std::size_t j = 0; j < f.size; ++j) if (!std::isfinite(f[j])) ok = false;
        if (ok) ++finite_evals;
        else ++failed_evals;
        bool adm = true;
        if (track_deadline) {
            adm = (te <= deadline);
            if (adm) ++completed_before;
            else ++completed_after;
        }
        if (ok && max_rec > 0) {
            if (rec_cnt < max_rec) {
                const std::size_t d = base.size(), m = base.num_objectives();
                for (std::size_t i = 0; i < d; ++i) rec_x[rec_cnt * d + i] = x[i];
                for (std::size_t j = 0; j < m; ++j) rec_f[rec_cnt * m + j] = f[j];
                rec_adm[rec_cnt] = adm ? 1 : 0;
                ++rec_cnt;
                if (adm) ++rec_adm_cnt;
            } else {
                truncated = true;
            }
        }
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

void extract_nd_front(std::vector<double> const& rx, std::vector<double> const& rf,
                      std::vector<std::uint8_t> const& radm, std::size_t cnt, std::size_t d, std::size_t m,
                      bool adm_only, std::vector<std::vector<double>>& px, std::vector<std::vector<double>>& pf) {
    px.clear(); pf.clear();
    std::vector<std::size_t> idxs;
    for (std::size_t i = 0; i < cnt; ++i) {
        if (adm_only && !radm[i]) continue;
        idxs.push_back(i);
    }
    for (std::size_t a = 0; a < idxs.size(); ++a) {
        const std::size_t i = idxs[a];
        bool dom = false;
        for (std::size_t b = 0; b < idxs.size(); ++b) {
            if (a == b) continue;
            const std::size_t j = idxs[b];
            bool all_le = true, any_lt = false;
            for (std::size_t k = 0; k < m; ++k) {
                const double fj = rf[j * m + k], fi = rf[i * m + k];
                if (fj > fi) { all_le = false; break; }
                if (fj < fi) any_lt = true;
            }
            if (all_le && any_lt) { dom = true; break; }
        }
        if (!dom) {
            // Skip exact duplicate objective vectors
            bool dup = false;
            for (auto const& ef : pf) {
                bool same = true;
                for (std::size_t k = 0; k < m; ++k) if (ef[k] != rf[i * m + k]) { same = false; break; }
                if (same) { dup = true; break; }
            }
            if (!dup) {
                px.emplace_back(rx.data() + i * d, rx.data() + (i + 1) * d);
                pf.emplace_back(rf.data() + i * m, rf.data() + (i + 1) * m);
            }
        }
    }
}

void cmd_sysinfo() {
    std::vector<std::string> simd;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    simd.push_back("ARM_NEON");
#endif
#if defined(__AVX512F__)
    simd.push_back("AVX512F");
#endif
#if defined(__AVX2__)
    simd.push_back("AVX2");
#endif
#if defined(__AVX__)
    simd.push_back("AVX");
#endif
#if defined(__FMA__)
    simd.push_back("FMA");
#endif
#if defined(__SSE4_2__)
    simd.push_back("SSE4_2");
#endif
#if defined(__SSE2__)
    simd.push_back("SSE2");
#endif
    std::cout << "{\"compiler_version\":\"" << __VERSION__ << "\""
              << ",\"pointer_bits\":" << (sizeof(void*) * 8)
              << ",\"simd_macros\":[";
    for (std::size_t i = 0; i < simd.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << "\"" << simd[i] << "\"";
    }
    std::cout << "]}\n";
}

// A04: 6-way causal GP ablation + fixed-isotropic control
void cmd_gp_ablation(std::string const& variant, std::size_t M, std::size_t d, std::uint64_t seed) {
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
    bool use_block = false;
    bool force_full = false;
#ifdef V80A_OPT
    if (variant == "v8_compat") {
        cfg.ard_lengthscales = true; cfg.ard_refit_interval = 1; use_block = false;
    } else if (variant == "v8_simd_only") {
        cfg.ard_lengthscales = true; cfg.ard_refit_interval = 1; use_block = true;
    } else if (variant == "v8_ard_full_ctrl") {
        cfg.ard_lengthscales = true; cfg.ard_refit_interval = 8; use_block = false; force_full = true;
    } else if (variant == "v8_inc_scalar") {
        cfg.ard_lengthscales = true; cfg.ard_refit_interval = 8; use_block = false;
    } else if (variant == "v8_full") {
        cfg.ard_lengthscales = true; cfg.ard_refit_interval = 8; use_block = true;
    } else if (variant == "v8_iso_inc") {
        cfg.ard_lengthscales = false; cfg.ard_refit_interval = 1; use_block = true;
    } else {
        throw std::invalid_argument("unknown opt gp_ablation variant: " + variant);
    }
#else
    (void)use_block;
    (void)force_full;
    if (variant == "v7_hist") {
        cfg.ard_lengthscales = true;
    } else if (variant == "v7_iso") {
        cfg.ard_lengthscales = false;
    } else {
        throw std::invalid_argument("unknown base gp_ablation variant: " + variant);
    }
#endif

    ga::surrogate::RankGpModel gp(d, cfg);
    gp.reset(box);
    for (std::size_t i = 0; i < M - 16; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
    if (!gp.fit()) throw std::runtime_error("warmup fit failed");

    // R2-B02: capture 16 common probes at BOTH mid-append (M-8) and final (M) stages outside fit_ms timer
    static constexpr std::size_t kProbes = 16;
    std::vector<double> mid_mu(kProbes, 0.0), mid_var(kProbes, 0.0);
    std::vector<double> fin_mu(kProbes, 0.0), fin_var(kProbes, 0.0);
    auto capture_probes = [&](std::vector<double>& pmu, std::vector<double>& pvar) {
#ifdef V80A_OPT
        if (use_block) {
            auto bs_p = gp.make_block_scratch();
            gp.predict_block({qx.data(), kProbes * d}, kProbes, {pmu.data(), kProbes}, {pvar.data(), kProbes}, bs_p);
            return;
        }
#endif
        auto qs_p = gp.make_query_scratch();
        for (std::size_t c = 0; c < kProbes; ++c) {
            double mu = 0.0, sd = 0.0;
            gp.predict({qx.data() + c * d, d}, mu, sd, qs_p);
            pmu[c] = mu;
            pvar[c] = sd * sd;
        }
    };

    // Split as 7 + 8 + 1 so BOTH mid (after 7 incremental appends, samples_since_ard_fit == 7 < 8)
    // and fin (after 15 appends: step 8 ARD full refit + 7 incremental appends) directly observe active
    // incremental Cholesky snapshots rather than landing right on an ard_refit_interval == 8 full refit!
    double fit_ms = 0.0;
    {
        const auto t0 = Clock::now();
        for (std::size_t i = M - 16; i < M - 9; ++i) {
            gp.add_sample({xs.data() + i * d, d}, ys[i]);
#ifdef V80A_OPT
            const bool ok = force_full
                ? (ga::surrogate::detail::GpTestAccessor::fit_force_full(gp, false) == ga::surrogate::FitStatus::success)
                : gp.fit();
#else
            const bool ok = gp.fit();
#endif
            if (!ok) throw std::runtime_error("step fit failed");
        }
        fit_ms += ms_since(t0);
    }
    capture_probes(mid_mu, mid_var);
    {
        const auto t1 = Clock::now();
        for (std::size_t i = M - 9; i < M - 1; ++i) {
            gp.add_sample({xs.data() + i * d, d}, ys[i]);
#ifdef V80A_OPT
            const bool ok = force_full
                ? (ga::surrogate::detail::GpTestAccessor::fit_force_full(gp, false) == ga::surrogate::FitStatus::success)
                : gp.fit();
#else
            const bool ok = gp.fit();
#endif
            if (!ok) throw std::runtime_error("step fit failed");
        }
        fit_ms += ms_since(t1);
    }
    capture_probes(fin_mu, fin_var);
    {
        const auto t2 = Clock::now();
        gp.add_sample({xs.data() + (M - 1) * d, d}, ys[M - 1]);
#ifdef V80A_OPT
        const bool ok = force_full
            ? (ga::surrogate::detail::GpTestAccessor::fit_force_full(gp, false) == ga::surrogate::FitStatus::success)
            : gp.fit();
#else
        const bool ok = gp.fit();
#endif
        if (!ok) throw std::runtime_error("step fit failed");
        fit_ms += ms_since(t2);
    }
    const std::string probe_dig = fnv1a_double_bits({&mid_mu, &mid_var, &fin_mu, &fin_var});

    double pred_ms = 0.0;
    volatile double sink = 0.0;
#ifdef V80A_OPT
    if (use_block) {
        auto bs = gp.make_block_scratch();
        std::vector<double> bmu(16), bvar(16);
        const auto tp0 = Clock::now();
        for (int rep = 0; rep < 16; ++rep) {
            for (std::size_t c0 = 0; c0 < 256; c0 += 16) {
                gp.predict_block({qx.data() + c0 * d, 16 * d}, 16, {bmu.data(), 16}, {bvar.data(), 16}, bs);
                for (int b = 0; b < 16; ++b) sink = sink + (bmu[b] + std::sqrt(bvar[b]));
            }
        }
        pred_ms = ms_since(tp0);
    } else {
        auto qs = gp.make_query_scratch();
        const auto tp0 = Clock::now();
        for (int rep = 0; rep < 16; ++rep) {
            for (std::size_t c = 0; c < 256; ++c) {
                double mu = 0.0, sd = 0.0;
                gp.predict({qx.data() + c * d, d}, mu, sd, qs);
                sink = sink + (mu + sd);
            }
        }
        pred_ms = ms_since(tp0);
    }
#else
    auto qs = gp.make_query_scratch();
    const auto tp0 = Clock::now();
    for (int rep = 0; rep < 16; ++rep) {
        for (std::size_t c = 0; c < 256; ++c) {
            double mu = 0.0, sd = 0.0;
            gp.predict({qx.data() + c * d, d}, mu, sd, qs);
            sink = sink + (mu + sd);
        }
    }
    pred_ms = ms_since(tp0);
#endif

    // Clean zero-alloc check for one fit + predict step
    std::uint64_t clean_allocs = 0;
    {
        ga::surrogate::RankGpModel gp2(d, cfg);
        gp2.reset(box);
        for (std::size_t i = 0; i < M - 1; ++i) gp2.add_sample({xs.data() + i * d, d}, ys[i]);
        gp2.fit();
#ifdef V80A_OPT
        auto bs2 = gp2.make_block_scratch();
        auto qs2 = gp2.make_query_scratch();
        std::vector<double> m2(16), v2(16);
        const auto az = ga::alloc::current();
        gp2.add_sample({xs.data() + (M - 1) * d, d}, ys[M - 1]);
        if (force_full) (void)ga::surrogate::detail::GpTestAccessor::fit_force_full(gp2, false);
        else gp2.fit();
        if (use_block) gp2.predict_block({qx.data(), 16 * d}, 16, {m2.data(), 16}, {v2.data(), 16}, bs2);
        else { double mu = 0, sd = 0; gp2.predict({qx.data(), d}, mu, sd, qs2); }
        clean_allocs = ga::alloc::current() - az;
#else
        auto qs2 = gp2.make_query_scratch();
        const auto az = ga::alloc::current();
        gp2.add_sample({xs.data() + (M - 1) * d, d}, ys[M - 1]);
        gp2.fit();
        double mu = 0.0, sd = 0.0;
        gp2.predict({qx.data(), d}, mu, sd, qs2);
        clean_allocs = ga::alloc::current() - az;
#endif
    }

#ifdef V80A_OPT
    const std::uint64_t full_f = gp.full_fits();
    const std::uint64_t inc_f = gp.incremental_fits();
    const std::uint64_t noop_f = gp.noop_fits();
    const std::uint64_t ard_f = gp.ard_refits();
#else
    const std::uint64_t full_f = 17;
    const std::uint64_t inc_f = 0;
    const std::uint64_t noop_f = 0;
    const std::uint64_t ard_f = (variant == "v7_hist") ? 17 : 0;
#endif
    std::cout << std::setprecision(17)
              << "{\"variant\":\"" << variant << "\""
              << ",\"seed\":" << seed
              << ",\"m\":" << M
              << ",\"d\":" << d
              << ",\"fit_16_ms\":" << fit_ms
              << ",\"pred_16x256_ms\":" << pred_ms
              << ",\"total_ms\":" << (fit_ms + pred_ms)
              << ",\"full_fits\":" << full_f
              << ",\"incremental_fits\":" << inc_f
              << ",\"noop_fits\":" << noop_f
              << ",\"ard_refits\":" << ard_f
              << ",\"loop_allocations\":" << clean_allocs
              << ",\"checksum\":" << double(sink)
              << ",\"probe_bit_digest\":\"" << probe_dig << "\""
              << ",\"probe_mid_mu\":";
    print_vec(mid_mu);
    std::cout << ",\"probe_mid_var\":";
    print_vec(mid_var);
    std::cout << ",\"probe_fin_mu\":";
    print_vec(fin_mu);
    std::cout << ",\"probe_fin_var\":";
    print_vec(fin_var);
    std::cout << "}\n";
}

#ifdef V80A_OPT
void cmd_tile_sweep(std::size_t M, std::size_t d, std::size_t tile_w, std::uint64_t seed) {
    UnitBox box{d};
    ga::Random rng(seed);
    std::vector<double> xs(M * d), ys(M), qx(256 * d);
    for (auto& v : xs) v = rng.unit();
    for (auto& v : qx) v = rng.unit();
    for (std::size_t i = 0; i < M; ++i) {
        double s = 0.0; for (std::size_t j = 0; j < d; ++j) s += (xs[i * d + j] - 0.5) * (xs[i * d + j] - 0.5);
        ys[i] = s;
    }
    ga::surrogate::SurrogateConfig cfg; cfg.max_archive = M; cfg.ard_lengthscales = true;
    ga::surrogate::RankGpModel gp(d, cfg);
    gp.reset(box);
    for (std::size_t i = 0; i < M; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
    if (!gp.fit()) throw std::runtime_error("tile_sweep fit failed");

    auto bs = gp.make_block_scratch();
    auto qs = gp.make_query_scratch();
    std::vector<double> bmu(16), bvar(16);
    volatile double sink = 0.0;
    const auto a0 = ga::alloc::current();
    const auto t0 = Clock::now();
    for (int rep = 0; rep < 16; ++rep) {
        if (tile_w == 1) {
            for (std::size_t c = 0; c < 256; ++c) {
                double mu = 0.0, sd = 0.0;
                gp.predict({qx.data() + c * d, d}, mu, sd, qs);
                sink = sink + (mu + sd);
            }
        } else {
            for (std::size_t c0 = 0; c0 < 256; c0 += tile_w) {
                const std::size_t b = std::min(tile_w, std::size_t(256) - c0);
                gp.predict_block({qx.data() + c0 * d, b * d}, b, {bmu.data(), b}, {bvar.data(), b}, bs);
                for (std::size_t j = 0; j < b; ++j) sink = sink + (bmu[j] + std::sqrt(bvar[j]));
            }
        }
    }
    const double pred_ms = ms_since(t0);
    const std::uint64_t allocs = ga::alloc::current() - a0;
    // R2-B02: per-probe outputs at exact tile width tile_w
    static constexpr std::size_t kProbes = 16;
    std::vector<double> pmu(kProbes, 0.0), pvar(kProbes, 0.0);
    if (tile_w == 1) {
        for (std::size_t c = 0; c < kProbes; ++c) {
            double mu = 0.0, sd = 0.0;
            gp.predict({qx.data() + c * d, d}, mu, sd, qs);
            pmu[c] = mu; pvar[c] = sd * sd;
        }
    } else {
        for (std::size_t c0 = 0; c0 < kProbes; c0 += tile_w) {
            const std::size_t b = std::min(tile_w, kProbes - c0);
            gp.predict_block({qx.data() + c0 * d, b * d}, b, {pmu.data() + c0, b}, {pvar.data() + c0, b}, bs);
        }
    }
    const std::string probe_dig = fnv1a_double_bits({&pmu, &pvar});
    std::cout << std::setprecision(17)
              << "{\"m\":" << M << ",\"d\":" << d << ",\"tile_w\":" << tile_w << ",\"seed\":" << seed
              << ",\"pred_16x256_ms\":" << pred_ms << ",\"loop_allocations\":" << allocs
              << ",\"checksum\":" << double(sink)
              << ",\"probe_bit_digest\":\"" << probe_dig << "\""
              << ",\"probe_mu\":";
    print_vec(pmu);
    std::cout << ",\"probe_var\":";
    print_vec(pvar);
    std::cout << "}\n";
}

void cmd_mem_footprint() {
    struct Case { std::size_t C, M, q, d; };
    const Case cases[] = {{256, 112, 8, 8}, {256, 512, 32, 10}, {4096, 2048, 256, 10}};
    std::cout << "[";
    for (std::size_t i = 0; i < 3; ++i) {
        if (i) std::cout << ",";
        const auto& c = cases[i];
        // GP core buffers (u_arch + u_fit_scaled + L + vectors + default_q_ + q_scratch_ + BlockScratch)
        const std::size_t gp_bytes = sizeof(double) * (2 * c.M * c.d + c.M * c.M + 13 * c.M + 8 * c.d + 16 * c.d + 2 * 16 * c.M);
        // BatchBayesOpt common buffers (cand_pool + cand_acq + cand_pen + batch_x + ext_batch_x + etc.)
        const std::size_t base_batch_bytes = sizeof(double) * (c.C * c.d + 2 * c.C + 2 * c.q * c.d + c.q + 32) + c.C;
        // Schur-only extra buffers (cand_mu + cand_var + cand_v + cand_wb + batch_L)
        const std::size_t schur_extra_bytes = sizeof(double) * (2 * c.C + c.C * c.M + c.C * c.q + c.q * c.q);
        std::cout << "{\"C\":" << c.C << ",\"M\":" << c.M << ",\"q\":" << c.q << ",\"d\":" << c.d
                  << ",\"gp_bytes\":" << gp_bytes
                  << ",\"prior_kernel_batch_bytes\":" << base_batch_bytes
                  << ",\"schur_extra_bytes\":" << schur_extra_bytes
                  << ",\"prior_kernel_total_bytes\":" << (gp_bytes + base_batch_bytes)
                  << ",\"schur_total_bytes\":" << (gp_bytes + base_batch_bytes + schur_extra_bytes)
                  << "}";
    }
    std::cout << "]\n";
}
#endif

// F01 + F02 + F03 + F05: Paired engine run with independent counting, decomposed timings & full witness
void cmd_engine_run(std::string const& engine, std::string const& bench, std::uint64_t evals, std::uint64_t seed) {
    double score = 0.0, best_viol = 0.0;
    bool feasible = true;
    std::uint64_t eng_evals = 0, real_evals = 0, finite_ev = 0, failed_ev = 0;
    std::uint64_t gp_fits = 0, full_f = 0, inc_f = 0, noop_f = 0, ard_f = 0, loop_allocs = 0;
    std::size_t rec_evals = 0, rec_cap = 0;
    bool rec_trunc = false;
    double build_ms = 0.0, search_ms = 0.0, eval_ms = 0.0, extract_ms = 0.0;
    std::vector<double> best_x, best_g;
    std::vector<std::vector<double>> pareto_x, pareto_f;

    auto run_single = [&](auto base_prob, auto run_opt) {
        CountingSingle<decltype(base_prob)> prob(base_prob);
        run_opt(prob);
        real_evals = prob.real_eval_calls;
        finite_ev = prob.finite_evals;
        failed_ev = prob.failed_evals;
        eval_ms = prob.eval_ms;
    };

    if (engine == "bo" && bench == "hartmann6") {
        run_single(Hartmann6{}, [&](auto& prob) {
            const auto tb = Clock::now();
            ga::surrogate::BayesOptConfig cfg; cfg.max_archive = 160;
            ga::surrogate::BayesOpt<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
            build_ms = ms_since(tb);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            const auto te = Clock::now();
            score = opt.best_score();
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            extract_ms = ms_since(te);
            eng_evals = opt.evaluations; gp_fits = opt.gp_fits;
#ifdef V80A_OPT
            full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits(); noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
#else
            full_f = gp_fits; ard_f = gp_fits;
#endif
        });
    } else if (engine == "batch_bo" && bench == "hartmann6") {
        run_single(Hartmann6{}, [&](auto& prob) {
            const auto tb = Clock::now();
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.max_archive = 160;
            ga::surrogate::BatchBayesOpt<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
            build_ms = ms_since(tb);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            const auto te = Clock::now();
            score = opt.best_score();
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            extract_ms = ms_since(te);
            eng_evals = opt.evaluations; gp_fits = opt.gp_fits;
#ifdef V80A_OPT
            full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits(); noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
#else
            full_f = gp_fits; ard_f = gp_fits;
#endif
        });
    } else if (engine == "sa_lshade" && bench == "ackley10") {
        run_single(Ackley10{}, [&](auto& prob) {
            const auto tb = Clock::now();
            ga::surrogate::SurrogateLShadeConfig cfg;
            cfg.base.init_pop = 20; cfg.base.lpsr_evaluations = evals; cfg.max_archive = 160; cfg.refit_interval = 4;
            ga::surrogate::SurrogateLShade<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
            build_ms = ms_since(tb);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            const auto te = Clock::now();
            score = opt.best_score();
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            extract_ms = ms_since(te);
            eng_evals = opt.evaluations; gp_fits = opt.gp_fits;
#ifdef V80A_OPT
            full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits(); noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
#else
            full_f = gp_fits; ard_f = gp_fits;
#endif
        });
    } else if (engine == "sa_sepcma" && bench == "rosenbrock10") {
        run_single(Rosenbrock10{}, [&](auto& prob) {
            const auto tb = Clock::now();
            ga::surrogate::SurrogateSepCmaConfig cfg; cfg.max_archive = 160;
            ga::surrogate::SurrogateSepCmaEs<std::decay_t<decltype(prob)>> opt(prob, seed, cfg);
            build_ms = ms_since(tb);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            const auto te = Clock::now();
            score = opt.best_score();
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            extract_ms = ms_since(te);
            eng_evals = opt.evaluations; gp_fits = opt.gp_fits;
#ifdef V80A_OPT
            full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits(); noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
#else
            full_f = gp_fits; ard_f = gp_fits;
#endif
        });
    } else if (engine == "cbo" && (bench == "spring" || bench == "beam")) {
        auto run_cbo = [&](auto base_prob) {
            CountingConstrained<decltype(base_prob)> prob(base_prob);
            const auto tb = Clock::now();
            ga::constrained::ConstrainedBayesOptConfig cfg; cfg.max_archive = 140;
            ga::constrained::ConstrainedBayesOpt<decltype(prob)> opt(prob, seed, cfg);
            build_ms = ms_since(tb);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            const auto te = Clock::now();
            score = opt.best_score();
            best_viol = opt.best_violation();
            feasible = opt.has_feasible() && (best_viol == 0.0);
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            best_g.assign(opt.best_constraints().data, opt.best_constraints().data + prob.num_constraints());
            extract_ms = ms_since(te);
            eng_evals = opt.evaluations; gp_fits = opt.gp_fits;
            real_evals = prob.real_eval_calls; finite_ev = prob.finite_evals; failed_ev = prob.failed_evals; eval_ms = prob.eval_ms;
#ifdef V80A_OPT
            full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits(); noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
#else
            full_f = gp_fits; ard_f = gp_fits;
#endif
        };
        if (bench == "spring") run_cbo(SpringDesign{});
        else run_cbo(WeldedBeamDesign{});
    } else if (engine == "sa_moead" && bench == "zdt1_6d") {
        CountingMultiObj<Zdt1_6D> prob(Zdt1_6D{}, 0, 4096);
        const auto tb = Clock::now();
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 24; cfg.max_archive = 160; cfg.refit_interval = 4;
        ga::surrogate::SurrogateMoeaD<decltype(prob)> opt(prob, seed, cfg);
        build_ms = ms_since(tb);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        ga::Budget b(evals); opt.run(b);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        const auto te = Clock::now();
        std::vector<std::pair<double, double>> pts;
        const auto nd = opt.pareto_indices();
        for (std::size_t idx : nd) {
            const auto xv = opt.individual(idx);
            const auto ov = opt.objectives(idx);
            pareto_x.emplace_back(xv.data, xv.data + prob.size());
            pareto_f.emplace_back(ov.data, ov.data + prob.num_objectives());
            pts.push_back({ov[0], ov[1]});
        }
        score = hypervolume_2d(pts, 1.1, 1.1);
        extract_ms = ms_since(te);
        eng_evals = opt.evaluations; gp_fits = opt.gp_fits;
        real_evals = prob.real_eval_calls; finite_ev = prob.finite_evals; failed_ev = prob.failed_evals; eval_ms = prob.eval_ms;
        rec_evals = prob.rec_cnt; rec_cap = prob.max_rec; rec_trunc = prob.truncated;
#ifdef V80A_OPT
        full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits(); noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
#else
        full_f = gp_fits; ard_f = gp_fits;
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
              << ",\"evaluations\":" << eng_evals
              << ",\"real_eval_calls\":" << real_evals
              << ",\"finite_evals\":" << finite_ev
              << ",\"failed_evals\":" << failed_ev
              << ",\"build_ms\":" << build_ms
              << ",\"search_ms\":" << search_ms
              << ",\"eval_ms\":" << eval_ms
              << ",\"extract_ms\":" << extract_ms
              << ",\"total_ms\":" << (build_ms + search_ms + extract_ms)
              << ",\"score\":" << score
              << ",\"feasible\":" << (feasible ? "true" : "false")
              << ",\"best_violation\":" << best_viol
              << ",\"gp_fits\":" << gp_fits
              << ",\"gp_full_fits\":" << full_f
              << ",\"gp_incremental_fits\":" << inc_f
              << ",\"gp_noop_fits\":" << noop_f
              << ",\"gp_ard_refits\":" << ard_f
              << ",\"loop_allocations\":" << loop_allocs;
    if (!best_x.empty()) { std::cout << ",\"best_x\":"; print_vec(best_x); }
    if (!best_g.empty()) { std::cout << ",\"best_g\":"; print_vec(best_g); }
    if (!pareto_x.empty()) {
        std::cout << ",\"pareto_x\":"; print_mat(pareto_x);
        std::cout << ",\"pareto_f\":"; print_mat(pareto_f);
        std::cout << ",\"recorded_evaluations\":" << rec_evals
                  << ",\"recording_capacity\":" << rec_cap
                  << ",\"recording_truncated\":" << (rec_trunc ? "true" : "false");
    }
    std::cout << "}\n";
}

#ifdef V80A_OPT
// A05: ARD cadence sensitivity sweep
void cmd_ard_sweep(std::string const& engine, std::string const& bench, std::size_t ard_k,
                   std::uint64_t evals, std::uint64_t seed) {
    double score = 0.0, best_viol = 0.0, search_ms = 0.0;
    bool feasible = true;
    std::uint64_t eng_evals = 0, real_evals = 0, gp_fits = 0, full_f = 0, inc_f = 0, noop_f = 0, ard_f = 0, loop_allocs = 0;
    std::vector<double> best_x, best_g;
    std::vector<std::vector<double>> pareto_x, pareto_f;

    if (engine == "bo" && (bench == "aniso10" || bench == "evict_hartmann6")) {
        auto run_bo = [&](auto base_prob, std::size_t max_arch) {
            CountingSingle<decltype(base_prob)> prob(base_prob);
            ga::surrogate::BayesOptConfig cfg;
            cfg.max_archive = max_arch; cfg.ard_refit_interval = ard_k;
            ga::surrogate::BayesOpt<decltype(prob)> opt(prob, seed, cfg);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            score = opt.best_score();
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            eng_evals = opt.evaluations; real_evals = prob.real_eval_calls;
            gp_fits = opt.gp_fits; full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits();
            noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
        };
        if (bench == "aniso10") run_bo(AnisoEllipsoid{10}, 160);
        else run_bo(Hartmann6{}, 48); // saturated archive forcing frequent eviction
    } else if (engine == "sa_sepcma" && (bench == "aniso32" || bench == "rosenbrock10")) {
        auto run_cma = [&](auto base_prob) {
            CountingSingle<decltype(base_prob)> prob(base_prob);
            ga::surrogate::SurrogateSepCmaConfig cfg;
            cfg.max_archive = 160; cfg.ard_refit_interval = ard_k;
            ga::surrogate::SurrogateSepCmaEs<decltype(prob)> opt(prob, seed, cfg);
            const auto a0 = ga::alloc::current();
            const auto ts = Clock::now();
            ga::Budget b(evals); opt.run(b);
            search_ms = ms_since(ts);
            loop_allocs = ga::alloc::current() - a0;
            score = opt.best_score();
            best_x.assign(opt.best().data, opt.best().data + prob.size());
            eng_evals = opt.evaluations; real_evals = prob.real_eval_calls;
            gp_fits = opt.gp_fits; full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits();
            noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
        };
        if (bench == "aniso32") run_cma(AnisoEllipsoid{32});
        else run_cma(Rosenbrock10{});
    } else if (engine == "sa_lshade" && bench == "ackley10") {
        CountingSingle<Ackley10> prob(Ackley10{});
        ga::surrogate::SurrogateLShadeConfig cfg;
        cfg.base.init_pop = 20; cfg.base.lpsr_evaluations = evals; cfg.max_archive = 160;
        cfg.refit_interval = 4; cfg.ard_refit_interval = ard_k;
        ga::surrogate::SurrogateLShade<decltype(prob)> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        ga::Budget b(evals); opt.run(b);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        best_x.assign(opt.best().data, opt.best().data + prob.size());
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls;
        gp_fits = opt.gp_fits; full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits();
        noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
    } else if (engine == "cbo" && bench == "spring") {
        CountingConstrained<SpringDesign> prob(SpringDesign{});
        ga::constrained::ConstrainedBayesOptConfig cfg;
        cfg.max_archive = 140; cfg.ard_refit_interval = ard_k;
        ga::constrained::ConstrainedBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        ga::Budget b(evals); opt.run(b);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        best_viol = opt.best_violation();
        feasible = opt.has_feasible() && (best_viol == 0.0);
        best_x.assign(opt.best().data, opt.best().data + prob.size());
        best_g.assign(opt.best_constraints().data, opt.best_constraints().data + prob.num_constraints());
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls;
        gp_fits = opt.gp_fits; full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits();
        noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
    } else if (engine == "batch_bo" && bench == "hartmann6") {
        CountingSingle<Hartmann6> prob(Hartmann6{});
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_archive = 160; cfg.ard_refit_interval = ard_k;
        ga::surrogate::BatchBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        ga::Budget b(evals); opt.run(b);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        score = opt.best_score();
        best_x.assign(opt.best().data, opt.best().data + prob.size());
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls;
        gp_fits = opt.gp_fits; full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits();
        noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
    } else if (engine == "sa_moead" && bench == "zdt1_6d") {
        CountingMultiObj<Zdt1_6D> prob(Zdt1_6D{}, 0, 4096);
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 24; cfg.max_archive = 160; cfg.refit_interval = 4; cfg.ard_refit_interval = ard_k;
        ga::surrogate::SurrogateMoeaD<decltype(prob)> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        ga::Budget b(evals); opt.run(b);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        std::vector<std::pair<double, double>> pts;
        const auto nd = opt.pareto_indices();
        for (std::size_t idx : nd) {
            const auto xv = opt.individual(idx);
            const auto ov = opt.objectives(idx);
            pareto_x.emplace_back(xv.data, xv.data + prob.size());
            pareto_f.emplace_back(ov.data, ov.data + prob.num_objectives());
            pts.push_back({ov[0], ov[1]});
        }
        score = hypervolume_2d(pts, 1.1, 1.1);
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls;
        gp_fits = opt.gp_fits; full_f = opt.gp_full_fits(); inc_f = opt.gp_incremental_fits();
        noop_f = opt.gp_noop_fits(); ard_f = opt.gp_ard_refits();
    } else {
        throw std::invalid_argument("unknown ard_sweep case: " + engine + "/" + bench);
    }

    std::cout << std::setprecision(17)
              << "{\"engine\":\"" << engine << "\",\"benchmark\":\"" << bench << "\""
              << ",\"ard_refit_interval\":" << ard_k << ",\"seed\":" << seed
              << ",\"evaluations\":" << eng_evals << ",\"real_eval_calls\":" << real_evals
              << ",\"search_ms\":" << search_ms << ",\"score\":" << score
              << ",\"feasible\":" << (feasible ? "true" : "false")
              << ",\"best_violation\":" << best_viol
              << ",\"gp_fits\":" << gp_fits << ",\"gp_full_fits\":" << full_f
              << ",\"gp_incremental_fits\":" << inc_f << ",\"gp_noop_fits\":" << noop_f
              << ",\"gp_ard_refits\":" << ard_f << ",\"loop_allocations\":" << loop_allocs;
    if (!best_x.empty()) { std::cout << ",\"best_x\":"; print_vec(best_x); }
    if (!best_g.empty()) { std::cout << ",\"best_g\":"; print_vec(best_g); }
    if (!pareto_x.empty()) {
        std::cout << ",\"pareto_x\":"; print_mat(pareto_x);
        std::cout << ",\"pareto_f\":"; print_mat(pareto_f);
    }
    std::cout << "}\n";
}

// A01 + D02: BatchBayesOpt acquisition diversity & 2x3 tie-break ablation with selection overhead & witness
void cmd_batch_div(std::string const& bench, std::string const& mode_s, std::size_t q,
                   std::uint64_t evals, std::uint64_t seed, int tie_override) {
    ga::surrogate::BatchDiversityMode mode = ga::surrogate::BatchDiversityMode::prior_kernel;
    if (mode_s == "posterior_schur") mode = ga::surrogate::BatchDiversityMode::posterior_schur;
    else if (mode_s == "prior_kernel") mode = ga::surrogate::BatchDiversityMode::prior_kernel;
    else if (mode_s == "none") mode = ga::surrogate::BatchDiversityMode::none;
    else throw std::invalid_argument("unknown diversity mode: " + mode_s);

    auto run_prob = [&](auto base_prob) {
        CountingSingle<decltype(base_prob)> prob(base_prob);
        const std::size_t d = prob.size();
        const auto tb = Clock::now();
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = q;
        cfg.max_archive = 140;
        cfg.diversity_mode = mode;
        ga::surrogate::BatchBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        if (tie_override == 0 || tie_override == 1) {
            ga::surrogate::detail::BatchTestAccessor::set_lcb_tiebreak(opt, tie_override == 1);
        }
        const double build_ms = ms_since(tb);
        std::vector<double> bx(q * d), bs(q);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        std::uint64_t used = 0;
        double min_dist_sum = 0.0, selection_ms = 0.0;
        std::uint64_t post_lhs_batches = 0;
        const std::size_t init_n = std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(d, 20) + 2));
        while (used < evals) {
            const std::size_t k_req = std::min<std::size_t>(q, evals - used);
            const auto ta = Clock::now();
            const std::size_t got = opt.ask({bx.data(), q * d}, k_req);
            selection_ms += ms_since(ta);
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
        const double search_ms = ms_since(ts);
        const std::uint64_t loop_allocs = ga::alloc::current() - a0;
        const double mean_min_dist = post_lhs_batches ? (min_dist_sum / double(post_lhs_batches)) : 0.0;
        std::vector<double> best_x(opt.best().data, opt.best().data + d);
        std::cout << std::setprecision(17)
                  << "{\"benchmark\":\"" << bench << "\""
                  << ",\"mode\":\"" << mode_s << "\""
                  << ",\"tiebreak_override\":" << tie_override
                  << ",\"q\":" << q
                  << ",\"seed\":" << seed
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"real_eval_calls\":" << prob.real_eval_calls
                  << ",\"build_ms\":" << build_ms
                  << ",\"selection_ms\":" << selection_ms
                  << ",\"eval_ms\":" << prob.eval_ms
                  << ",\"search_ms\":" << search_ms
                  << ",\"total_ms\":" << (build_ms + search_ms)
                  << ",\"score\":" << opt.best_score()
                  << ",\"mean_min_norm_dist\":" << mean_min_dist
                  << ",\"post_lhs_batches\":" << post_lhs_batches
                  << ",\"schur_numerical_fallbacks\":" << opt.schur_numerical_fallbacks
                  << ",\"loop_allocations\":" << loop_allocs
                  << ",\"best_x\":";
        print_vec(best_x);
        std::cout << "}\n";
    };

    if (bench == "hartmann6") run_prob(Hartmann6{});
    else if (bench == "oscillator8") run_prob(Oscillator8{});
    else if (bench == "ackley10") run_prob(Ackley10{});
    else if (bench == "rosenbrock10") run_prob(Rosenbrock10{});
    else throw std::invalid_argument("unknown batch_div benchmark: " + bench);
}
#endif

// E01 + E02: Plateau causal ablation (V7 base, V8 pure plateau, V8 mixed-plateau) + adversarial cases
void cmd_plateau(std::string const& bench, std::uint64_t evals, std::uint64_t seed, int mixed_flag) {
    auto run_p = [&](auto base_prob) {
        CountingConstrained<decltype(base_prob)> prob(base_prob);
        const auto tb = Clock::now();
        ga::constrained::ConstrainedBayesOptConfig cfg;
        cfg.init_samples = 8;
        cfg.candidates_per_step = 192;
#ifdef V80A_OPT
        cfg.mixed_plateau_weighting = (mixed_flag != 0);
        const char* variant = (mixed_flag != 0) ? "v8_0a_mixed" : "v8_0a_pure";
#else
        (void)mixed_flag;
        const char* variant = "v7_0_0";
#endif
        ga::constrained::ConstrainedBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        const double build_ms = ms_since(tb);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        ga::Budget b(evals); opt.run(b);
        const double search_ms = ms_since(ts);
        const std::uint64_t loop_allocs = ga::alloc::current() - a0;
        std::vector<double> best_x(opt.best().data, opt.best().data + prob.size());
        std::vector<double> best_g(opt.best_constraints().data, opt.best_constraints().data + prob.num_constraints());
        const bool feas = opt.has_feasible() && (opt.best_violation() == 0.0);
        std::cout << std::setprecision(17)
                  << "{\"variant\":\"" << variant << "\""
                  << ",\"benchmark\":\"" << bench << "\""
                  << ",\"seed\":" << seed
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"real_eval_calls\":" << prob.real_eval_calls
                  << ",\"feasible\":" << (feas ? "true" : "false")
                  << ",\"first_feasible_eval\":" << (prob.first_feas_eval > 0 ? std::to_string(prob.first_feas_eval) : "null")
                  << ",\"best_score\":" << opt.best_score()
                  << ",\"best_violation\":" << opt.best_violation()
                  << ",\"build_ms\":" << build_ms
                  << ",\"search_ms\":" << search_ms
                  << ",\"total_ms\":" << (build_ms + search_ms)
                  << ",\"loop_allocations\":" << loop_allocs
                  << ",\"best_x\":";
        print_vec(best_x);
        std::cout << ",\"best_g\":";
        print_vec(best_g);
        std::cout << "}\n";
    };
    if (bench == "mixed_plateau_2d") run_p(MixedPlateau2D{});
    else if (bench == "mixed_plateau_4d") run_p(MixedPlateau4D{});
    else if (bench == "disjoint_2pockets") run_p(DisjointTwoPockets{});
    else if (bench == "misleading_cons") run_p(MisleadingConsPlateau{});
    else if (bench == "correlated_cons") run_p(CorrelatedConsPlateau{});
    else if (bench == "impossible_cons") run_p(ImpossibleConsPlateau{});
    else throw std::invalid_argument("unknown plateau benchmark: " + bench);
}

// A03: Direct timed deadline reactivity across M, K, M_obj, q
struct SynthReactivityProb {
    std::size_t d, k_c, m_o;
    std::size_t size() const noexcept { return d; }
    std::size_t num_constraints() const noexcept { return k_c; }
    std::size_t num_objectives() const noexcept { return m_o; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0; for (std::size_t i = 0; i < d; ++i) s += (x[i] - 0.4) * (x[i] - 0.4); return s;
    }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        double s = 0.0; for (std::size_t i = 0; i < d; ++i) s += (x[i] - 0.4) * (x[i] - 0.4);
        for (std::size_t k = 0; k < k_c; ++k) g[k] = s - 0.5 - 0.01 * double(k);
        return s;
    }
    void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
        for (std::size_t j = 0; j < m_o; ++j) {
            const double v = x[j % d];
            f[j] = v * v + 0.05 * double(j);
        }
    }
};

void cmd_timed_react(std::string const& kind, std::size_t param, double budget_ms, std::uint64_t seed,
                     std::string const& mode = "cold_refit") {
#ifdef V80A_OPT
    const char* variant = "v8_0a";
#else
    const char* variant = "v7_0_0";
#endif
    const bool warm = (mode == "warm_screen");
    if (!warm && mode != "cold_refit") throw std::invalid_argument("unknown timed_react mode: " + mode);

    double search_ms = 0.0, eval_ms = 0.0, overshoot_ms = 0.0;
    std::uint64_t sb = 0, sa = 0, cb = 0, ca = 0;
    std::uint64_t d_real_ev = 0, d_eng_ev = 0;
    std::uint64_t d_fit_att = 0, d_fits = 0, d_fit_ab = 0, d_full_f = 0, d_inc_f = 0, d_noop_f = 0;
    std::uint64_t d_surr_q = 0, d_ab_steps = 0, d_fb_ev = 0;
    std::uint64_t snap_before = 0, snap_after = 0;
    bool gp_ready_before = false;
    std::uint64_t d_tiles_st = 0, d_tiles_co = 0, d_tiles_ca = 0;
    std::uint64_t d_sch_scr_st = 0, d_sch_scr_co = 0, d_sch_sel_en = 0, d_sch_slots = 0;
    std::uint64_t d_sch_upd_st = 0, d_sch_upd_co = 0, d_sch_cond_ca = 0;
    std::uint64_t loop_allocs = 0;

    auto run_timed_window = [&](auto& prob, auto& opt, std::size_t expected_warm_snap) {
        const std::uint64_t re0 = prob.real_eval_calls;
        const double em0 = prob.eval_ms;
        const std::uint64_t ee0 = opt.evaluations;
        const std::uint64_t fa0 = opt.gp_fit_attempts;
        const std::uint64_t gf0 = opt.gp_fits;
        const std::uint64_t ab0 = opt.gp_fit_aborts;
        const std::uint64_t sq0 = opt.surrogate_queries;
        const std::uint64_t as0 = opt.abandoned_steps;
        const std::uint64_t fb0 = opt.fallback_evals;
#ifdef V80A_OPT
        const std::uint64_t ff0 = opt.gp_full_fits();
        const std::uint64_t if0 = opt.gp_incremental_fits();
        const std::uint64_t nf0 = opt.gp_noop_fits();
        const std::uint64_t ts0 = opt.tiles_started;
        const std::uint64_t tc0 = opt.tiles_completed;
        const std::uint64_t tx0 = opt.tiles_cancelled;
        snap_before = opt.gp_fitted_size();
        gp_ready_before = opt.gp_ready();
        (void)expected_warm_snap;
#else
        snap_before = warm ? expected_warm_snap : 0;
        gp_ready_before = warm && (opt.gp_fits >= 1);
#endif
        const auto a0 = ga::alloc::current();
        const auto t0 = Clock::now();
        const auto dl = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(budget_ms));
        prob.arm_deadline(dl);
        ga::Budget bt(t0, budget_ms / 1000.0);
        opt.run(bt);
        search_ms = ms_since(t0);
        loop_allocs = ga::alloc::current() - a0;
        overshoot_ms = std::max(0.0, search_ms - budget_ms);
        eval_ms = prob.eval_ms - em0;
        d_real_ev = prob.real_eval_calls - re0;
        d_eng_ev = opt.evaluations - ee0;
        sb = prob.started_before; sa = prob.started_after; cb = prob.completed_before; ca = prob.completed_after;
        d_fit_att = opt.gp_fit_attempts - fa0;
        d_fits = opt.gp_fits - gf0;
        d_fit_ab = opt.gp_fit_aborts - ab0;
        d_surr_q = opt.surrogate_queries - sq0;
        d_ab_steps = opt.abandoned_steps - as0;
        d_fb_ev = opt.fallback_evals - fb0;
#ifdef V80A_OPT
        d_full_f = opt.gp_full_fits() - ff0;
        d_inc_f = opt.gp_incremental_fits() - if0;
        d_noop_f = opt.gp_noop_fits() - nf0;
        d_tiles_st = opt.tiles_started - ts0;
        d_tiles_co = opt.tiles_completed - tc0;
        d_tiles_ca = opt.tiles_cancelled - tx0;
        snap_after = opt.gp_fitted_size();
#else
        d_full_f = d_fits;
        d_inc_f = 0;
        d_noop_f = 0;
        snap_after = snap_before;
#endif
    };

    if (kind == "bo_m") {
        CountingSingle<SynthReactivityProb> prob(SynthReactivityProb{6, 1, 2});
        ga::surrogate::BayesOptConfig cfg;
        cfg.init_samples = param;
        cfg.max_archive = std::min<std::size_t>(2048, std::max<std::size_t>(param + (warm ? 0 : 16), 64));
        cfg.candidates_per_step = 256;
        if (warm) { cfg.refit_interval = 1000000; cfg.refit_on_improvement = false; }
        ga::surrogate::BayesOpt<decltype(prob)> opt(prob, seed, cfg);
        ga::Budget b_warm(warm ? (param + 1) : param);
        opt.run(b_warm);
        run_timed_window(prob, opt, param);
    } else if (kind == "cbo_k") {
        CountingConstrained<SynthReactivityProb> prob(SynthReactivityProb{6, param, 2});
        ga::constrained::ConstrainedBayesOptConfig cfg;
        cfg.init_samples = 64; cfg.max_archive = 128; cfg.candidates_per_step = 256;
        if (warm) { cfg.refit_interval = 1000000; cfg.refit_on_improvement = false; }
        ga::constrained::ConstrainedBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        ga::Budget b_warm(warm ? 65 : 64);
        opt.run(b_warm);
        run_timed_window(prob, opt, 64);
    } else if (kind == "samo_m") {
        CountingMultiObj<SynthReactivityProb> prob(SynthReactivityProb{6, 1, param}, 0, 0);
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 64; cfg.max_archive = 128; cfg.pre_candidates = 64;
        cfg.refit_interval = warm ? 1000000 : 1;
        if (warm) cfg.refit_on_improvement = false;
        ga::surrogate::SurrogateMoeaD<decltype(prob)> opt(prob, seed, cfg);
        ga::Budget b_warm(warm ? 65 : 64);
        opt.run(b_warm);
        run_timed_window(prob, opt, 64);
    } else if (kind == "batch_q" || kind == "batch_schur_q") {
        CountingSingle<SynthReactivityProb> prob(SynthReactivityProb{6, 1, 2});
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = param; cfg.init_samples = 64;
        cfg.max_archive = std::min<std::size_t>(2048, std::max<std::size_t>(128, 64 + param));
        cfg.candidates_per_step = std::max<std::size_t>(256, param);
        if (warm) { cfg.refit_interval = 1000000; cfg.refit_on_improvement = false; }
#ifdef V80A_OPT
        cfg.diversity_mode = (kind == "batch_schur_q")
            ? ga::surrogate::BatchDiversityMode::posterior_schur
            : ga::surrogate::BatchDiversityMode::prior_kernel;
#else
        if (kind == "batch_schur_q") throw std::invalid_argument("batch_schur_q requires V80A_OPT");
#endif
        ga::surrogate::BatchBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        ga::Budget b_warm(warm ? (64 + param) : 64);
        opt.run(b_warm);
#ifdef V80A_OPT
        const std::uint64_t ss0 = opt.schur_screenings_started;
        const std::uint64_t sc0 = opt.schur_screenings_completed;
        const std::uint64_t se0 = opt.schur_selection_entries;
        const std::uint64_t sl0 = opt.schur_slots_selected;
        const std::uint64_t us0 = opt.schur_updates_started;
        const std::uint64_t uc0 = opt.schur_updates_completed;
        const std::uint64_t cc0 = opt.schur_conditioning_cancellations;
#endif
        run_timed_window(prob, opt, 64);
#ifdef V80A_OPT
        d_sch_scr_st = opt.schur_screenings_started - ss0;
        d_sch_scr_co = opt.schur_screenings_completed - sc0;
        d_sch_sel_en = opt.schur_selection_entries - se0;
        d_sch_slots = opt.schur_slots_selected - sl0;
        d_sch_upd_st = opt.schur_updates_started - us0;
        d_sch_upd_co = opt.schur_updates_completed - uc0;
        d_sch_cond_ca = opt.schur_conditioning_cancellations - cc0;
#endif
    } else {
        throw std::invalid_argument("unknown timed_react kind: " + kind);
    }

    std::cout << std::setprecision(17)
              << "{\"variant\":\"" << variant << "\",\"mode\":\"" << mode << "\",\"kind\":\"" << kind << "\",\"param\":" << param
              << ",\"budget_ms\":" << budget_ms << ",\"seed\":" << seed
              << ",\"search_ms\":" << search_ms << ",\"eval_ms\":" << eval_ms << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"loop_allocations\":" << loop_allocs
              << ",\"delta_real_eval_calls\":" << d_real_ev << ",\"delta_engine_evaluations\":" << d_eng_ev
              << ",\"started_before_deadline\":" << sb << ",\"started_after_deadline\":" << sa
              << ",\"completed_before_deadline\":" << cb << ",\"completed_after_deadline\":" << ca
              << ",\"delta_gp_fit_attempts\":" << d_fit_att << ",\"delta_gp_fits\":" << d_fits
              << ",\"delta_gp_fit_aborts\":" << d_fit_ab << ",\"delta_gp_full_fits\":" << d_full_f
              << ",\"delta_gp_incremental_fits\":" << d_inc_f << ",\"delta_gp_noop_fits\":" << d_noop_f
              << ",\"delta_surrogate_queries\":" << d_surr_q
              << ",\"delta_abandoned_steps\":" << d_ab_steps << ",\"delta_fallback_evals\":" << d_fb_ev
              << ",\"gp_ready_before\":" << (gp_ready_before ? "true" : "false")
              << ",\"snapshot_size_before\":" << snap_before << ",\"snapshot_size_after\":" << snap_after
              << ",\"delta_tiles_started\":" << d_tiles_st << ",\"delta_tiles_completed\":" << d_tiles_co
              << ",\"delta_tiles_cancelled\":" << d_tiles_ca;
    if (kind == "batch_schur_q" || kind == "batch_q") {
        std::cout << ",\"delta_schur_screenings_started\":" << d_sch_scr_st
                  << ",\"delta_schur_screenings_completed\":" << d_sch_scr_co
                  << ",\"delta_schur_selection_entries\":" << d_sch_sel_en
                  << ",\"delta_schur_slots_selected\":" << d_sch_slots
                  << ",\"delta_schur_updates_started\":" << d_sch_upd_st
                  << ",\"delta_schur_updates_completed\":" << d_sch_upd_co
                  << ",\"delta_schur_conditioning_cancellations\":" << d_sch_cond_ca;
    }
    std::cout << "}\n";
}

// F06 + R2-D02 + R2-D05: Equal-wall-clock V7.0.0 vs V8.0a with strictly deadline-admissible & post-return witnesses
void cmd_wallclock(std::string const& engine, std::string const& bench, double budget_ms,
                   std::uint64_t delay_us, std::uint64_t seed) {
#ifdef V80A_OPT
    const char* variant = "v8_0a";
#else
    const char* variant = "v7_0_0";
#endif
    double build_ms = 0.0, search_ms = 0.0, eval_ms = 0.0, extract_ms = 0.0, overshoot_ms = 0.0;
    std::uint64_t eng_evals = 0, real_evals = 0, sb = 0, sa = 0, cb = 0, ca = 0, loop_allocs = 0;
    std::size_t rec_evals = 0, rec_cap = 0, rec_adm_evals = 0;
    bool has_adm = false, adm_feas = false, has_fin = false, fin_feas = false, truncated = false;
    double adm_score = 0.0, adm_viol = 0.0, fin_score = 0.0, fin_viol = 0.0;
    std::vector<double> adm_x, adm_g, fin_x, fin_g;
    std::vector<std::vector<double>> adm_px, adm_pf, all_px, all_pf;

    if (engine == "bo" && bench == "hartmann6") {
        CountingSingle<Hartmann6> prob(Hartmann6{}, delay_us);
        const auto tb = Clock::now();
        ga::surrogate::BayesOptConfig cfg; cfg.max_archive = 160;
        ga::surrogate::BayesOpt<decltype(prob)> opt(prob, seed, cfg);
        build_ms = ms_since(tb);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        const auto dl = ts + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(budget_ms));
        prob.arm_deadline(dl);
        ga::Budget bt(ts, budget_ms / 1000.0);
        opt.run(bt);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        const auto te = Clock::now();
        has_adm = prob.has_admissible;
        adm_feas = has_adm;
        if (has_adm) { adm_score = prob.admissible_score; adm_x = prob.admissible_x; }
        has_fin = opt.has_best();
        fin_feas = has_fin;
        if (has_fin) {
            fin_score = opt.best_score();
            fin_x.assign(opt.best().data, opt.best().data + prob.size());
        }
        extract_ms = ms_since(te);
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls; eval_ms = prob.eval_ms;
        sb = prob.started_before; sa = prob.started_after; cb = prob.completed_before; ca = prob.completed_after;
    } else if (engine == "cbo" && bench == "spring") {
        CountingConstrained<SpringDesign> prob(SpringDesign{}, delay_us);
        const auto tb = Clock::now();
        ga::constrained::ConstrainedBayesOptConfig cfg; cfg.max_archive = 140;
        ga::constrained::ConstrainedBayesOpt<decltype(prob)> opt(prob, seed, cfg);
        build_ms = ms_since(tb);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        const auto dl = ts + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(budget_ms));
        prob.arm_deadline(dl);
        ga::Budget bt(ts, budget_ms / 1000.0);
        opt.run(bt);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        const auto te = Clock::now();
        has_adm = prob.has_admissible;
        if (has_adm) {
            adm_feas = prob.adm_m.feasible;
            adm_score = prob.adm_m.obj;
            adm_viol = prob.adm_m.sum_viol;
            adm_x = prob.adm_x;
            adm_g = prob.adm_g;
        }
        has_fin = opt.has_best();
        fin_feas = opt.has_feasible() && (opt.best_violation() == 0.0);
        if (has_fin) {
            fin_score = opt.best_score();
            fin_viol = opt.best_violation();
            fin_x.assign(opt.best().data, opt.best().data + prob.size());
            fin_g.assign(opt.best_constraints().data, opt.best_constraints().data + prob.num_constraints());
        }
        extract_ms = ms_since(te);
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls; eval_ms = prob.eval_ms;
        sb = prob.started_before; sa = prob.started_after; cb = prob.completed_before; ca = prob.completed_after;
    } else if (engine == "sa_moead" && bench == "zdt1_6d") {
        CountingMultiObj<Zdt1_6D> prob(Zdt1_6D{}, delay_us, 4096);
        const auto tb = Clock::now();
        ga::surrogate::SurrogateMoeadConfig cfg;
        cfg.subproblems = 24; cfg.max_archive = 160; cfg.refit_interval = 4;
        ga::surrogate::SurrogateMoeaD<decltype(prob)> opt(prob, seed, cfg);
        build_ms = ms_since(tb);
        const auto a0 = ga::alloc::current();
        const auto ts = Clock::now();
        const auto dl = ts + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(budget_ms));
        prob.arm_deadline(dl);
        ga::Budget bt(ts, budget_ms / 1000.0);
        opt.run(bt);
        search_ms = ms_since(ts);
        loop_allocs = ga::alloc::current() - a0;
        const auto te = Clock::now();
        extract_nd_front(prob.rec_x, prob.rec_f, prob.rec_adm, prob.rec_cnt, 6, 2, true, adm_px, adm_pf);
        extract_nd_front(prob.rec_x, prob.rec_f, prob.rec_adm, prob.rec_cnt, 6, 2, false, all_px, all_pf);
        has_adm = !adm_pf.empty();
        adm_feas = has_adm;
        if (has_adm) {
            std::vector<std::pair<double, double>> pts;
            for (auto const& f : adm_pf) pts.push_back({f[0], f[1]});
            adm_score = hypervolume_2d(pts, 1.1, 1.1);
        }
        has_fin = !all_pf.empty();
        fin_feas = has_fin;
        if (fin_feas) {
            std::vector<std::pair<double, double>> pts;
            for (auto const& f : all_pf) pts.push_back({f[0], f[1]});
            fin_score = hypervolume_2d(pts, 1.1, 1.1);
        }
        truncated = prob.truncated;
        rec_evals = prob.rec_cnt;
        rec_cap = prob.max_rec;
        rec_adm_evals = prob.rec_adm_cnt;
        extract_ms = ms_since(te);
        eng_evals = opt.evaluations; real_evals = prob.real_eval_calls; eval_ms = prob.eval_ms;
        sb = prob.started_before; sa = prob.started_after; cb = prob.completed_before; ca = prob.completed_after;
    } else {
        throw std::invalid_argument("unknown wallclock case: " + engine + "/" + bench);
    }
    overshoot_ms = std::max(0.0, search_ms - budget_ms);

    auto print_opt_double = [](bool ok, double v) {
        if (ok) std::cout << v;
        else std::cout << "null";
    };
    std::cout << std::setprecision(17)
              << "{\"variant\":\"" << variant << "\",\"engine\":\"" << engine << "\",\"benchmark\":\"" << bench << "\""
              << ",\"budget_ms\":" << budget_ms << ",\"delay_us\":" << delay_us << ",\"seed\":" << seed
              << ",\"evaluations\":" << eng_evals << ",\"real_eval_calls\":" << real_evals
              << ",\"started_before_deadline\":" << sb << ",\"started_after_deadline\":" << sa
              << ",\"completed_before_deadline\":" << cb << ",\"completed_after_deadline\":" << ca
              << ",\"build_ms\":" << build_ms << ",\"search_ms\":" << search_ms
              << ",\"eval_ms\":" << eval_ms << ",\"extract_ms\":" << extract_ms
              << ",\"total_ms\":" << (build_ms + search_ms + extract_ms)
              << ",\"overshoot_ms\":" << overshoot_ms
              << ",\"loop_allocations\":" << loop_allocs
              << ",\"has_admissible\":" << (has_adm ? "true" : "false")
              << ",\"admissible_feasible\":" << (adm_feas ? "true" : "false")
              << ",\"admissible_score\":";
    print_opt_double(has_adm, adm_score);
    std::cout << ",\"admissible_violation\":";
    print_opt_double(has_adm, adm_viol);
    std::cout << ",\"final_feasible\":" << (fin_feas ? "true" : "false")
              << ",\"final_score\":";
    print_opt_double(has_fin, fin_score);
    std::cout << ",\"final_violation\":" << fin_viol
              << ",\"recording_truncated\":" << (truncated ? "true" : "false");
    if (!adm_x.empty()) { std::cout << ",\"admissible_x\":"; print_vec(adm_x); }
    if (!adm_g.empty()) { std::cout << ",\"admissible_g\":"; print_vec(adm_g); }
    if (!fin_x.empty()) { std::cout << ",\"final_x\":"; print_vec(fin_x); }
    if (!fin_g.empty()) { std::cout << ",\"final_g\":"; print_vec(fin_g); }
    if (engine == "sa_moead") {
        std::cout << ",\"recorded_evaluations\":" << rec_evals
                  << ",\"recording_capacity\":" << rec_cap
                  << ",\"recorded_admissible_evaluations\":" << rec_adm_evals
                  << ",\"admissible_pareto_x\":"; print_mat(adm_px);
        std::cout << ",\"admissible_pareto_f\":"; print_mat(adm_pf);
        std::cout << ",\"all_pareto_x\":"; print_mat(all_px);
        std::cout << ",\"all_pareto_f\":"; print_mat(all_pf);
    }
    std::cout << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("usage: qual <sysinfo|gp_ablation|tile_sweep|mem_footprint|engine|ard_sweep|batch_div|plateau|timed_react|wallclock> ...");
        const std::string cmd = argv[1];
        if (cmd == "sysinfo" && argc == 2) {
            cmd_sysinfo();
        } else if (cmd == "gp_ablation" && argc == 6) {
            cmd_gp_ablation(argv[2], std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]));
        } else if (cmd == "engine" && argc == 6) {
            cmd_engine_run(argv[2], argv[3], std::stoull(argv[4]), std::stoull(argv[5]));
        } else if (cmd == "plateau" && (argc == 5 || argc == 6)) {
            cmd_plateau(argv[2], std::stoull(argv[3]), std::stoull(argv[4]), argc == 6 ? std::stoi(argv[5]) : 1);
        } else if (cmd == "timed_react" && (argc == 6 || argc == 7)) {
            cmd_timed_react(argv[2], std::stoull(argv[3]), std::stod(argv[4]), std::stoull(argv[5]),
                            argc == 7 ? std::string(argv[6]) : std::string("cold_refit"));
        } else if (cmd == "wallclock" && argc == 7) {
            cmd_wallclock(argv[2], argv[3], std::stod(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]));
#ifdef V80A_OPT
        } else if (cmd == "tile_sweep" && argc == 6) {
            cmd_tile_sweep(std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]));
        } else if (cmd == "mem_footprint" && argc == 2) {
            cmd_mem_footprint();
        } else if (cmd == "ard_sweep" && argc == 7) {
            cmd_ard_sweep(argv[2], argv[3], std::stoull(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]));
        } else if (cmd == "batch_div" && (argc == 7 || argc == 8)) {
            cmd_batch_div(argv[2], argv[3], std::stoull(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]),
                          argc == 8 ? std::stoi(argv[7]) : -1);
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
