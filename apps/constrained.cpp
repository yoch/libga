#include "ga/constrained.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Constrained Engineering Black-Box Optimization CLI (g_k(x) <= 0 feasible):
// Built-in standard engineering & nonlinear benchmarks (--benchmark spring|vessel|beam|g08)
// solved via ConstrainedBayesOpt (--solver cbo) or ConstrainedLShade (--solver clshade).
namespace {

struct SpringDesign {
    std::size_t size() const noexcept { return 3; }
    std::size_t num_constraints() const noexcept { return 4; }
    double lower(std::size_t i) const noexcept {
        static constexpr double lo[3] = {0.05, 0.25, 2.0};
        return lo[i];
    }
    double upper(std::size_t i) const noexcept {
        static constexpr double hi[3] = {2.0, 1.3, 15.0};
        return hi[i];
    }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        const double d = x[0], D = x[1], N = x[2];
        const double d2 = d * d, d3 = d2 * d, d4 = d2 * d2;
        const double D2 = D * D, D3 = D2 * D;
        g[0] = 1.0 - (D3 * N) / (71785.0 * d4);
        // Physical spring requires coil diameter D > wire diameter d; guard the pole at D == d.
        if (D <= d + 1e-9) {
            g[1] = 1e6 + (d - D);
        } else {
            g[1] = (4.0 * D2 - d * D) / (12566.0 * (D * d3 - d4)) + 1.0 / (5108.0 * d2) - 1.0;
        }
        g[2] = 1.0 - (140.45 * d) / (D2 * N);
        g[3] = (d + D) / 1.5 - 1.0;
        return (N + 2.0) * D * d2;
    }
};

struct PressureVesselDesign {
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 4; }
    double lower(std::size_t i) const noexcept {
        static constexpr double lo[4] = {0.0625, 0.0625, 10.0, 10.0};
        return lo[i];
    }
    double upper(std::size_t i) const noexcept {
        static constexpr double hi[4] = {6.1875, 6.1875, 200.0, 200.0};
        return hi[i];
    }
    double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
        static constexpr double pi = 3.14159265358979323846;
        const double ts = x[0], th = x[1], R = x[2], L = x[3];
        g[0] = -ts + 0.0193 * R;
        g[1] = -th + 0.00954 * R;
        g[2] = -pi * R * R * L - (4.0 / 3.0) * pi * R * R * R + 1296000.0;
        g[3] = L - 240.0;
        return 0.6224 * ts * R * L + 1.7781 * th * R * R + 3.1661 * ts * ts * L + 19.84 * ts * ts * R;
    }
};

struct WeldedBeamDesign {
    std::size_t size() const noexcept { return 4; }
    std::size_t num_constraints() const noexcept { return 7; }
    double lower(std::size_t i) const noexcept {
        static constexpr double lo[4] = {0.1, 0.1, 0.1, 0.1};
        return lo[i];
    }
    double upper(std::size_t i) const noexcept {
        static constexpr double hi[4] = {2.0, 10.0, 10.0, 2.0};
        return hi[i];
    }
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
        static constexpr double two_pi = 6.2831853071795864769;
        const double x0 = x[0], x1 = x[1];
        g[0] = x0 * x0 - x1 + 1.0;
        g[1] = 1.0 - x0 + (x1 - 4.0) * (x1 - 4.0);
        const double s0 = std::sin(two_pi * x0);
        return -(s0 * s0 * s0 * std::sin(two_pi * x1)) / (x0 * x0 * x0 * (x0 + x1));
    }
};

struct RunOut {
    std::vector<double> best_x, best_g;
    double best_score = 0.0, sum_viol = 0.0, max_viol = 0.0;
    bool feasible = false;
    std::uint64_t evals = 0, feasible_evals = 0, surr_q = 0, loop_allocs = 0;
};

template<class Prob>
RunOut run_constrained(Prob& prob, std::string const& solver, std::uint64_t seed, ga::Budget& budget) {
    RunOut out;
    out.best_x.assign(prob.size(), 0.0);
    out.best_g.assign(prob.num_constraints(), 0.0);
    if (solver == "cbo") {
        ga::constrained::ConstrainedBayesOpt<Prob> opt(prob, seed);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        out.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {out.best_x.data(), out.best_x.size()});
        ga::copy(opt.best_constraints(), {out.best_g.data(), out.best_g.size()});
        out.best_score = opt.best_score();
        out.sum_viol = opt.best_violation();
        out.max_viol = opt.best_max_violation();
        out.feasible = opt.has_feasible();
        out.evals = opt.evaluations;
        out.feasible_evals = opt.feasible_evaluations;
        out.surr_q = opt.surrogate_queries;
    } else if (solver == "clshade") {
        ga::constrained::ConstrainedLShadeConfig cfg;
        cfg.base.init_pop = std::max<std::size_t>(16, 4 * prob.size());
        ga::constrained::ConstrainedLShade<Prob> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        out.loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {out.best_x.data(), out.best_x.size()});
        ga::copy(opt.best_constraints(), {out.best_g.data(), out.best_g.size()});
        out.best_score = opt.best_score();
        out.sum_viol = opt.best_violation();
        out.max_viol = opt.best_max_violation();
        out.feasible = opt.has_feasible();
        out.evals = opt.evaluations;
        out.feasible_evals = opt.feasible_evaluations;
        out.surr_q = 0;
    } else {
        throw std::invalid_argument("unknown constrained solver: " + solver);
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        std::string benchmark = "spring";
        std::string solver = "cbo";
        std::uint64_t work = 120, seed = 1;
        double seconds = 1.0;
        bool fixed = true, json = false;

        auto parse_u64 = [](std::string const& s) {
            if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        auto parse_double = [](std::string const& s) {
            if (s.empty()) throw std::invalid_argument("expected number");
            std::size_t pos = 0;
            const double v = std::stod(s, &pos);
            if (pos != s.size() || !std::isfinite(v)) throw std::invalid_argument("expected finite number: " + s);
            return v;
        };

        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            auto val = [&]() {
                if (++i == argc) throw std::invalid_argument("missing option value");
                return std::string(argv[i]);
            };
            if (key == "--benchmark") benchmark = val();
            else if (key == "--solver") solver = val();
            else if (key == "--work") { work = parse_u64(val()); fixed = true; }
            else if (key == "--seconds") { seconds = parse_double(val()); fixed = false; }
            else if (key == "--seed") seed = parse_u64(val());
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        RunOut out;
        if (benchmark == "spring") {
            SpringDesign prob;
            out = run_constrained(prob, solver, seed, budget);
        } else if (benchmark == "vessel") {
            PressureVesselDesign prob;
            out = run_constrained(prob, solver, seed, budget);
        } else if (benchmark == "beam") {
            WeldedBeamDesign prob;
            out = run_constrained(prob, solver, seed, budget);
        } else if (benchmark == "g08") {
            CecG08 prob;
            out = run_constrained(prob, solver, seed, budget);
        } else {
            throw std::invalid_argument("unknown constrained benchmark: " + benchmark);
        }

        std::cout << std::setprecision(17) << out.best_score << ' ' << (out.feasible ? 1 : 0) << ' ' << out.sum_viol << '\n';
        for (std::size_t j = 0; j < out.best_x.size(); ++j) {
            if (j) std::cout << ' ';
            std::cout << out.best_x[j];
        }
        std::cout << '\n';
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            std::cerr << std::setprecision(17) << "{\"best_score\":" << out.best_score
                      << ",\"feasible\":" << (out.feasible ? "true" : "false")
                      << ",\"sum_violation\":" << out.sum_viol
                      << ",\"max_violation\":" << out.max_viol
                      << ",\"benchmark\":\"" << benchmark << "\""
                      << ",\"solver\":\"" << solver << "\""
                      << ",\"elapsed\":" << elapsed
                      << ",\"evaluations\":" << out.evals
                      << ",\"feasible_evaluations\":" << out.feasible_evals
                      << ",\"surrogate_queries\":" << out.surr_q
                      << ",\"loop_allocations\":" << out.loop_allocs
                      << ",\"constraints\":[";
            for (std::size_t k = 0; k < out.best_g.size(); ++k) {
                if (k) std::cerr << ',';
                std::cerr << out.best_g[k];
            }
            std::cerr << "]}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
