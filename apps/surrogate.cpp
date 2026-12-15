#include "ga/surrogate.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

// Expensive Black-Box & Physical Simulator Inverse Calibration CLI:
//  1) Standard stdin format for inverse physical damped coupled-oscillator ODE identification (--stdin):
//       num_steps dt
//       x1_0 x2_0
//       ...
//     (calibrates 8 physical parameters: m1, m2, k1, k2, k12, c1, c2, f_drive by RK4 numerical integration)
//  2) Built-in analytical expensive black-box benchmarks (--benchmark oscillator8|hartmann6|rosenbrock10|ackley10)
//     comparing lshade, sepcma, bo, sa-lshade, sa-sepcma at tight real-evaluation budgets.
namespace {

struct CoupledOscillatorInverse {
    std::vector<double> obs_x1, obs_x2;
    std::vector<double> sim1, sim2;
    double dt = 0.02;
    int substeps = 20;

    static void simulate_rk4(const double* p, double dt_step, int sub, int n_steps,
                             double* out1, double* out2) noexcept {
        const double inv_m1 = 1.0 / p[0], inv_m2 = 1.0 / p[1];
        const double k1 = p[2], k2 = p[3], k12 = p[4], c1 = p[5], c2 = p[6], f0 = p[7];
        const double h = dt_step / double(sub);
        double x1 = 1.0, v1 = 0.0, x2 = -0.5, v2 = 0.0, t = 0.0;

        auto accel = [&](double tt, double q1, double dq1, double q2, double dq2, double& a1, double& a2) noexcept {
            const double drive = f0 * std::cos(2.3 * tt);
            a1 = inv_m1 * (drive - (k1 + k12) * q1 + k12 * q2 - c1 * dq1);
            a2 = inv_m2 * (k12 * q1 - (k2 + k12) * q2 - c2 * dq2);
        };

        for (int s = 0; s < n_steps; ++s) {
            out1[s] = x1;
            out2[s] = x2;
            for (int k = 0; k < sub; ++k) {
                double a1_1, a2_1, a1_2, a2_2, a1_3, a2_3, a1_4, a2_4;
                accel(t, x1, v1, x2, v2, a1_1, a2_1);
                accel(t + 0.5 * h, x1 + 0.5 * h * v1, v1 + 0.5 * h * a1_1,
                                   x2 + 0.5 * h * v2, v2 + 0.5 * h * a2_1, a1_2, a2_2);
                accel(t + 0.5 * h, x1 + 0.5 * h * (v1 + 0.5 * h * a1_1), v1 + 0.5 * h * a1_2,
                                   x2 + 0.5 * h * (v2 + 0.5 * h * a2_1), v2 + 0.5 * h * a2_2, a1_3, a2_3);
                accel(t + h, x1 + h * (v1 + 0.5 * h * a1_2), v1 + h * a1_3,
                             x2 + h * (v2 + 0.5 * h * a2_2), v2 + h * a2_3, a1_4, a2_4);

                const double nx1 = x1 + (h / 6.0) * (v1 + 2.0 * (v1 + 0.5 * h * a1_1) + 2.0 * (v1 + 0.5 * h * a1_2) + (v1 + h * a1_3));
                const double nv1 = v1 + (h / 6.0) * (a1_1 + 2.0 * a1_2 + 2.0 * a1_3 + a1_4);
                const double nx2 = x2 + (h / 6.0) * (v2 + 2.0 * (v2 + 0.5 * h * a2_1) + 2.0 * (v2 + 0.5 * h * a2_2) + (v2 + h * a2_3));
                const double nv2 = v2 + (h / 6.0) * (a2_1 + 2.0 * a2_2 + 2.0 * a2_3 + a2_4);
                x1 = nx1; v1 = nv1; x2 = nx2; v2 = nv2;
                t += h;
            }
        }
    }

    CoupledOscillatorInverse() {
        const int T = 80;
        obs_x1.resize(T); obs_x2.resize(T);
        sim1.resize(T); sim2.resize(T);
        const double truth[8] = {1.35, 0.85, 14.5, 9.2, 4.8, 0.42, 0.28, 2.10};
        simulate_rk4(truth, dt, substeps, T, obs_x1.data(), obs_x2.data());
    }

    std::size_t size() const noexcept { return 8; }
    double lower(std::size_t i) const noexcept {
        static constexpr double lo[8] = {0.5, 0.5, 2.0, 2.0, 0.5, 0.05, 0.05, 0.2};
        return lo[i];
    }
    double upper(std::size_t i) const noexcept {
        static constexpr double hi[8] = {3.0, 3.0, 25.0, 25.0, 12.0, 2.0, 2.0, 5.0};
        return hi[i];
    }
    double evaluate(ga::View<const double> x) noexcept {
        const int T = int(obs_x1.size());
        simulate_rk4(x.data, dt, substeps, T, sim1.data(), sim2.data());
        double mse = 0.0;
        for (int s = 0; s < T; ++s) {
            const double e1 = sim1[s] - obs_x1[s];
            const double e2 = sim2[s] - obs_x2[s];
            mse += e1 * e1 + e2 * e2;
        }
        return mse / double(2 * T);
    }
};

struct Hartmann6D {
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

struct Rosenbrock10D {
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -3.0; }
    double upper(std::size_t) const noexcept { return 3.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < x.size; ++i) {
            const double t1 = x[i + 1] - x[i] * x[i];
            const double t2 = 1.0 - x[i];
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
        for (std::size_t i = 0; i < x.size; ++i) {
            s2 += x[i] * x[i];
            sc += std::cos(6.2831853071795864769 * x[i]);
        }
        const double inv = 1.0 / double(x.size);
        return -20.0 * std::exp(-0.2 * std::sqrt(s2 * inv)) - std::exp(sc * inv) + 20.0 + std::exp(1.0);
    }
};

template<class Prob>
void run_on_problem(Prob& prob, std::string const& solver, std::uint64_t seed, ga::Budget& budget,
                    std::vector<double>& best_x, double& best_sc, std::uint64_t& evals,
                    std::uint64_t& surr_q, std::uint64_t& loop_allocs) {
    best_x.assign(prob.size(), 0.0);
    if (solver == "bo") {
        ga::surrogate::BayesOpt<Prob> opt(prob, seed);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        best_sc = opt.best_score(); evals = opt.evaluations; surr_q = opt.surrogate_queries;
    } else if (solver == "sa-lshade") {
        ga::surrogate::SurrogateLShadeConfig cfg;
        cfg.base.init_pop = std::max<std::size_t>(12, 2 * prob.size());
        cfg.pre_candidates = 5;
        ga::surrogate::SurrogateLShade<Prob> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        best_sc = opt.best_score(); evals = opt.evaluations; surr_q = opt.surrogate_queries;
    } else if (solver == "sa-sepcma") {
        ga::surrogate::SurrogateSepCmaConfig cfg;
        cfg.oversample_factor = 4;
        ga::surrogate::SurrogateSepCmaEs<Prob> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        best_sc = opt.best_score(); evals = opt.evaluations; surr_q = opt.surrogate_queries;
    } else if (solver == "lshade") {
        ga::real::LShadeConfig cfg;
        cfg.init_pop = std::max<std::size_t>(14, 3 * prob.size());
        ga::real::LShade<Prob> opt(prob, seed, cfg);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        best_sc = opt.best_score(); evals = opt.evaluations; surr_q = 0;
    } else if (solver == "sepcma") {
        ga::real::SepCmaEs<Prob> opt(prob, seed);
        const auto a0 = ga::alloc::current();
        opt.run(budget);
        loop_allocs = ga::alloc::current() - a0;
        ga::copy(opt.best(), {best_x.data(), best_x.size()});
        best_sc = opt.best_score(); evals = opt.evaluations; surr_q = 0;
    } else {
        throw std::invalid_argument("unknown surrogate solver: " + solver);
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        std::string benchmark = "oscillator8";
        std::string solver = "bo";
        std::uint64_t work = 200, seed = 1;
        double seconds = 1.0;
        bool fixed = true, json = false, from_stdin = false;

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
            else if (key == "--stdin") from_stdin = true;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        std::vector<double> best_x;
        double best_sc = 0.0;
        std::uint64_t evals = 0, surr_q = 0, loop_allocs = 0;

        if (from_stdin || benchmark == "oscillator8") {
            CoupledOscillatorInverse prob;
            if (from_stdin) {
                int T;
                if (!(std::cin >> T >> prob.dt) || T < 2 || T > 10000 || !std::isfinite(prob.dt) || prob.dt <= 0.0)
                    throw std::invalid_argument("expected: num_steps dt followed by (x1, x2) sensor pairs");
                prob.obs_x1.resize(T); prob.obs_x2.resize(T);
                prob.sim1.resize(T); prob.sim2.resize(T);
                for (int s = 0; s < T; ++s) {
                    if (!(std::cin >> prob.obs_x1[s] >> prob.obs_x2[s]) ||
                        !std::isfinite(prob.obs_x1[s]) || !std::isfinite(prob.obs_x2[s]))
                        throw std::invalid_argument("invalid sensor observation row");
                }
            }
            run_on_problem(prob, solver, seed, budget, best_x, best_sc, evals, surr_q, loop_allocs);
        } else if (benchmark == "hartmann6") {
            Hartmann6D prob;
            run_on_problem(prob, solver, seed, budget, best_x, best_sc, evals, surr_q, loop_allocs);
        } else if (benchmark == "rosenbrock10") {
            Rosenbrock10D prob;
            run_on_problem(prob, solver, seed, budget, best_x, best_sc, evals, surr_q, loop_allocs);
        } else if (benchmark == "ackley10") {
            Ackley10D prob;
            run_on_problem(prob, solver, seed, budget, best_x, best_sc, evals, surr_q, loop_allocs);
        } else {
            throw std::invalid_argument("unknown benchmark: " + benchmark);
        }

        std::cout << std::setprecision(12) << best_sc << '\n';
        for (std::size_t j = 0; j < best_x.size(); ++j) {
            if (j) std::cout << ' ';
            std::cout << best_x[j];
        }
        std::cout << '\n';
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            std::cerr << std::setprecision(17) << "{\"best_score\":" << best_sc
                      << ",\"benchmark\":\"" << benchmark << "\""
                      << ",\"solver\":\"" << solver << "\""
                      << ",\"elapsed\":" << elapsed
                      << ",\"evaluations\":" << evals
                      << ",\"surrogate_queries\":" << surr_q
                      << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
