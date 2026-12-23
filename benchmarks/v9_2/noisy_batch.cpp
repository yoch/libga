// BatchBayesOptConfig::noisy_observations against the default BatchBayesOpt and the sequential noisy BayesOpt.
// Fixed evaluations, paired seeds; every incumbent is scored on the noise-free function. Deterministic for a given build.
//   c++ -std=c++17 -O3 -Iinclude -pthread benchmarks/v9_2/noisy_batch.cpp -o noisy_batch && ./noisy_batch [seeds] [threads]
#include "ga/batch.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using ga::View;
using namespace ga::surrogate;

double hartmann6(View<const double> x) { // minimum 0
    static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
    static constexpr double A[4][6] = {{10, 3, 17, 3.5, 1.7, 8}, {0.05, 10, 17, 0.1, 8, 14}, {3, 3.5, 1.7, 10, 17, 8}, {17, 8, 0.05, 10, 0.1, 14}};
    static constexpr double P[4][6] = {{0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886}, {0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991},
                                       {0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650}, {0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381}};
    double sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        double e = 0.0;
        for (int j = 0; j < 6; ++j) {
            const double d = x[std::size_t(j)] - P[i][j];
            e += A[i][j] * d * d;
        }
        sum += alpha[i] * std::exp(-e);
    }
    return 3.32236801141551 - sum;
}

double ackley(View<const double> x) { // on [-7.4, 12.6]^n, minimum 0
    const double n = double(x.size), pi = std::acos(-1.0);
    double a = 0.0, b = 0.0;
    for (std::size_t i = 0; i < x.size; ++i) {
        const double v = (x[i] - 0.37) * 20.0;
        a += v * v;
        b += std::cos(2.0 * pi * v);
    }
    return 20.0 + std::exp(1.0) - 20.0 * std::exp(-0.2 * std::sqrt(a / n)) - std::exp(b / n);
}

double quadratic(View<const double> x) { // non-separable, minimum 0
    double s = 0.0, t = 0.0;
    for (std::size_t i = 0; i < x.size; ++i) {
        const double v = x[i] - 0.4;
        s += v * v;
        t += v;
    }
    return 10.0 * s + 20.0 * t * t;
}

struct Problem {
    std::size_t n;
    double (*f)(View<const double>);
    double sigma;
    ga::Random rng;
    std::size_t size() const noexcept { return n; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(View<const double> x) { return f(x) + sigma * rng.normal(); }
};

struct Case {
    const char* name;
    std::size_t n;
    double (*f)(View<const double>);
    std::uint64_t budget;
    double sigma;
    std::size_t q;
    BatchDiversityMode mode;
};

enum Variant { batch_default, batch_noisy, batch_noisy_async, sequential_noisy, variants };

double run(const Case& c, int variant, std::uint64_t seed) {
    Problem p{c.n, c.f, c.sigma, ga::Random(seed * 7919 + 13)};
    ga::Budget budget(c.budget);
    if (variant == sequential_noisy) {
        BayesOptConfig cfg;
        cfg.noisy_observations = true;
        BayesOpt<Problem> opt(p, seed, cfg);
        opt.run(budget);
        return c.f(opt.best());
    }
    BatchBayesOptConfig cfg;
    cfg.batch_size = c.q;
    cfg.diversity_mode = c.mode;
    cfg.noisy_observations = variant != batch_default;
    BatchBayesOpt<Problem> opt(p, seed, cfg);
    if (variant != batch_noisy_async) {
        opt.run(budget);
        return c.f(opt.best());
    }
    // q proposals always in flight, completed in random order.
    std::vector<std::pair<ProposalToken, std::vector<double>>> flying;
    ga::Random order(seed);
    while (opt.evaluations < c.budget) {
        while (opt.async_available_slots() > 0) {
            std::vector<double> x(c.n);
            const ProposalToken tok = opt.ask_async({x.data(), c.n});
            flying.emplace_back(tok, std::move(x));
        }
        const std::size_t i = order.index(flying.size());
        opt.tell(flying[i].first, p.evaluate({flying[i].second.data(), c.n}));
        flying.erase(flying.begin() + std::ptrdiff_t(i));
    }
    opt.refresh_incumbent();
    return c.f(opt.best());
}

} // namespace

int main(int argc, char** argv) {
    const std::size_t seeds = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 200;
    const std::size_t threads = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : std::max(1u, std::thread::hardware_concurrency() / 2);
    if (!seeds || !threads) return 2;
    const auto prior = BatchDiversityMode::prior_kernel, schur = BatchDiversityMode::posterior_schur;
    const std::vector<Case> cases = {
        {"Hartmann-6", 6, hartmann6, 100, 0.0, 4, prior}, {"Hartmann-6", 6, hartmann6, 100, 0.1, 4, prior},
        {"Hartmann-6", 6, hartmann6, 100, 0.3, 4, prior}, {"Hartmann-6", 6, hartmann6, 100, 0.3, 4, schur},
        {"Hartmann-6", 6, hartmann6, 100, 0.3, 8, prior}, {"Hartmann-6", 6, hartmann6, 100, 0.6, 4, prior},
        {"Quadratic-8", 8, quadratic, 120, 0.0, 4, prior}, {"Quadratic-8", 8, quadratic, 120, 0.5, 4, prior},
        {"Quadratic-8", 8, quadratic, 120, 2.0, 4, prior}, {"Quadratic-8", 8, quadratic, 120, 2.0, 8, schur},
        {"Ackley-10", 10, ackley, 150, 0.0, 4, prior}, {"Ackley-10", 10, ackley, 150, 1.0, 4, prior},
        {"Ackley-10", 10, ackley, 150, 1.0, 8, prior}};

    std::vector<double> regret(cases.size() * variants * seeds);
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> pool;
    for (std::size_t t = 0; t < threads; ++t) {
        pool.emplace_back([&] {
            for (std::size_t i; (i = next++) < regret.size();)
                regret[i] = run(cases[i / (variants * seeds)], int(i / seeds % variants), i % seeds + 1);
        });
    }
    for (auto& t : pool) t.join();

    std::printf("Median regret on the noise-free function, %zu seeds. W/L: seeds won/lost against the default batch mode.\n\n", seeds);
    std::printf("| Problem | Evals | Noise | q | Diversity | Batch default | Batch noisy (W/L) | Batch noisy async (W/L) | Sequential noisy (W/L) |\n");
    std::printf("|---|---:|---:|---:|---|---:|---:|---:|---:|\n");
    for (std::size_t c = 0; c < cases.size(); ++c) {
        const Case& k = cases[c];
        const double* base = &regret[c * variants * seeds];
        std::printf("| %s | %llu | %g | %zu | %s |", k.name, static_cast<unsigned long long>(k.budget), k.sigma, k.q,
                    k.mode == schur ? "schur" : "prior");
        for (int v = 0; v < variants; ++v) {
            const double* r = base + std::size_t(v) * seeds;
            std::size_t won = 0, lost = 0;
            for (std::size_t s = 0; s < seeds; ++s) { won += r[s] < base[s]; lost += r[s] > base[s]; }
            std::vector<double> z(r, r + seeds);
            std::sort(z.begin(), z.end());
            const double median = 0.5 * (z[(seeds - 1) / 2] + z[seeds / 2]);
            if (v == batch_default) std::printf(" %.3f |", median);
            else std::printf(" %.3f (%zu/%zu) |", median, won, lost);
        }
        std::printf("\n");
    }
}
