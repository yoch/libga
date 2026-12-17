// V8.0b Round-2 Consolidated Paired A/B Qualification Harness (schema v8_0b_v3):
// Compiles against BOTH pinned V8.0a baseline (-DV80B_BASELINE) and V8.0b (-DV80B_OPT).
// Commands:
//   1) pool_slice: persistent vs ephemeral vs sequential BatchBayesOpt across sliced run_parallel() calls
//      with per-commit ordered trajectory fingerprints (R2-B01), physical attempt/success/failure counts (R2-B02),
//      and decomposed lifecycle timings (D03).
//   2) bimodal_wallclock: real multi-threaded W-worker latency profiles (bimodal, constant, longtail, spatial, cheap)
//      with non-tautological mutex-guarded enqueue timestamp (E01), untimed & timed ask (E02),
//      physical/committed/final admissibility (E03), and per-job coordinate+score event trace (R2-C01/G01/G02/G03).
//   3) discrete_async: zero-overhead scheduling model (E05) for equal-eval quality, makespan, diversity ablation (F01),
//      and q=1 sync vs async control (F02).
//   4) timed_busy_cancel: warm-screening timed ask_async cancellation across combined large limits (M up to 2048,
//      B up to 255, C up to 4096) with granular phase deltas and full raw-archive+active-token preservation (R2-C02/B03/B04).
//   5) high_concurrency_cost: single-proposal ask_async latency, throughput, memory footprint, and prior_kernel
//      saturation diagnostics across B = 1..255 (F03/C04).
//   6) late_reply_stress: multi-threaded cancelled + duplicate + post-1024-FIFO-wrap stale reply isolation with
//      per-reply strict raw-archive+active-state fingerprint invariance checks (R2-C02/G04).
//   7) v8_0b_nonregression: live targeted non-regression on affected V7/V8.0a BatchBayesOpt paths vs pinned V8.0a (H03/R2-B02).

#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "ga/batch.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void busy_delay_us(int us) noexcept {
    if (us <= 0) return;
    const auto end = Clock::now() + std::chrono::microseconds(us);
    while (Clock::now() < end) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        asm volatile("pause" ::: "memory");
#endif
    }
}

[[maybe_unused]] void sleep_precise_ms(double ms) {
    if (ms <= 0.0) return;
    const auto target = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(ms));
    const auto coarse = target - std::chrono::microseconds(250);
    if (Clock::now() < coarse) std::this_thread::sleep_until(coarse);
    while (Clock::now() < target) {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        asm volatile("pause" ::: "memory");
#endif
    }
}

inline std::uint64_t splitmix64(std::uint64_t z) noexcept {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline std::uint64_t dbl_bits(double x) noexcept {
    std::uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline std::uint64_t fnv_step(std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

std::string fmt_hex64(std::uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

std::string fmt_vec(ga::View<const double> v) {
    std::ostringstream os;
    os << std::setprecision(17) << "[";
    for (std::size_t i = 0; i < v.size; ++i) {
        if (i) os << ",";
        os << v[i];
    }
    os << "]";
    return os.str();
}

[[maybe_unused]] std::string fmt_vec_std(std::vector<double> const& v) {
    return fmt_vec({v.data(), v.size()});
}

// ============================================================================
// Deterministic Continuous Benchmarks + Thread-Safe Trajectory Fingerprint Wrapper
// ============================================================================

struct Hartmann6Prob {
    int delay_us = 0;
    std::size_t size() const noexcept { return 6; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        busy_delay_us(delay_us);
        static constexpr double alpha[4] = {1.0, 1.2, 3.0, 3.2};
        static constexpr double A[4][6] = {
            {10.0, 3.0, 17.0, 3.5, 1.7, 8.0},
            {0.05, 10.0, 17.0, 0.1, 8.0, 14.0},
            {3.0, 3.5, 17.0, 10.0, 17.0, 8.0},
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

struct Ackley10Prob {
    int delay_us = 0;
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -5.0; }
    double upper(std::size_t) const noexcept { return 5.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        busy_delay_us(delay_us);
        constexpr double two_pi = 6.283185307179586476925286766559;
        double s1 = 0.0, s2 = 0.0;
        for (std::size_t i = 0; i < 10; ++i) {
            const double z = x[i] - 0.7;
            s1 += z * z;
            s2 += std::cos(two_pi * z);
        }
        return -20.0 * std::exp(-0.2 * std::sqrt(s1 / 10.0)) - std::exp(s2 / 10.0) + 20.0 + std::exp(1.0);
    }
};

struct Rosenbrock10Prob {
    int delay_us = 0;
    std::size_t size() const noexcept { return 10; }
    double lower(std::size_t) const noexcept { return -2.0; }
    double upper(std::size_t) const noexcept { return 2.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        busy_delay_us(delay_us);
        double s = 0.0;
        for (std::size_t i = 0; i + 1 < 10; ++i) {
            const double t1 = x[i + 1] - x[i] * x[i];
            const double t2 = 1.0 - x[i];
            s += 100.0 * t1 * t1 + t2 * t2;
        }
        return s;
    }
};

struct Sphere6Prob {
    std::size_t size() const noexcept { return 6; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i < 6; ++i) s += (x[i] - 0.37) * (x[i] - 0.37);
        return s;
    }
};

// Thread-safe order-independent multiset trajectory fingerprinter (works on BOTH V80B_BASELINE and V80B_OPT).
// R2-B02: explicitly distinguishes real_eval_attempts, real_eval_successes (== real_eval_calls), and real_eval_failures.
template<class Prob>
struct FingerprintedProb {
    Prob inner;
    mutable std::atomic<std::uint64_t> real_eval_attempts{0};
    mutable std::atomic<std::uint64_t> real_eval_successes{0};
    mutable std::atomic<std::uint64_t> real_eval_failures{0};
    mutable std::atomic<std::uint64_t> real_eval_calls{0};
    mutable std::atomic<std::uint64_t> x_xor{0};
    mutable std::atomic<std::uint64_t> x_sum{0};
    mutable std::atomic<std::uint64_t> y_xor{0};
    mutable std::atomic<std::uint64_t> y_sum{0};
    mutable std::atomic<int> fault_mode{0};

    explicit FingerprintedProb(Prob p) : inner(p) {}
    std::size_t size() const noexcept { return inner.size(); }
    double lower(std::size_t i) const noexcept { return inner.lower(i); }
    double upper(std::size_t i) const noexcept { return inner.upper(i); }
    double evaluate(ga::View<const double> x) const {
        real_eval_attempts.fetch_add(1, std::memory_order_relaxed);
        const int fm = fault_mode.load(std::memory_order_relaxed);
        if (fm == 1 && x[0] > 0.5) {
            real_eval_failures.fetch_add(1, std::memory_order_relaxed);
            throw std::runtime_error("injected transient worker error");
        }
        if (fm == 2 && x[0] <= 0.5) {
            real_eval_failures.fetch_add(1, std::memory_order_relaxed);
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double sc = inner.evaluate(x);
        if (!std::isfinite(sc)) {
            real_eval_failures.fetch_add(1, std::memory_order_relaxed);
            return sc;
        }
        std::uint64_t hx = 0x517cc1b727220a95ULL;
        for (std::size_t i = 0; i < x.size; ++i) {
            hx = splitmix64(hx ^ dbl_bits(x[i]) ^ (std::uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL));
        }
        const std::uint64_t hy = splitmix64(dbl_bits(sc) ^ hx);
        real_eval_successes.fetch_add(1, std::memory_order_relaxed);
        real_eval_calls.fetch_add(1, std::memory_order_relaxed);
        x_xor.fetch_xor(hx, std::memory_order_relaxed);
        x_sum.fetch_add(hx, std::memory_order_relaxed);
        y_xor.fetch_xor(hy, std::memory_order_relaxed);
        y_sum.fetch_add(hy, std::memory_order_relaxed);
        return sc;
    }
};

// ============================================================================
// Command 1: pool_slice (compiles on BOTH V80B_BASELINE and V80B_OPT; D02 + D03)
// ============================================================================

template<class Prob>
void run_pool_slice_impl(const std::string& bench, Prob const& base_prob, std::size_t q,
                         std::size_t threads, std::size_t threads_b,
                         std::size_t slice_work, std::size_t total_evals, int delay_us,
                         std::uint64_t seed, int persist) {
    FingerprintedProb<Prob> prob(base_prob);
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.init_samples = std::max<std::size_t>(8, 2 * q);
    cfg.candidates_per_step = 128;
    cfg.max_archive = 128;
    cfg.diversity_mode = ga::surrogate::BatchDiversityMode::prior_kernel;
    cfg.ard_refit_interval = 16;
#ifdef V80B_OPT
    cfg.persistent_worker_pool = (persist == 1);
#endif

    std::size_t slices = 0;
    std::uint64_t post_warmup_allocs = 0;
    std::uint64_t slice_commit_count_fp = 14695981039346656037ULL;
    std::uint64_t inc_trace_fp = 14695981039346656037ULL;
    double build_ms = 0.0, first_call_ms = 0.0, post_warmup_ms = 0.0, search_ms = 0.0, shutdown_ms = 0.0, lifecycle_ms = 0.0;
    std::uint64_t spawns = 0, reuses = 0, evaluations = 0, eval_attempts = 0, eval_succeeded = 0, eval_failed = 0, surrogate_queries = 0;
    bool has_commit_order = false;
    std::uint64_t commit_order_fp = 0, commit_order_count = 0;
    double best_score = 0.0;
    std::vector<double> best_x(prob.size(), 0.0);

    const auto t_life0 = Clock::now();
    {
        const auto t_build0 = t_life0;
        ga::surrogate::BatchBayesOpt<const FingerprintedProb<Prob>> opt(prob, seed, cfg);
#ifdef V80B_OPT
        ga::surrogate::detail::BatchTestAccessor::enable_commit_order_tracking(opt);
#endif
        const auto t_build1 = Clock::now();
        build_ms = std::chrono::duration<double, std::milli>(t_build1 - t_build0).count();

        const auto t_search0 = Clock::now();
        std::size_t done = 0;
        while (done < total_evals) {
            const std::size_t step = std::min(slice_work, total_evals - done);
            const std::size_t cur_threads = (threads_b > 0 && ((slices / 4) & 1) == 1) ? threads_b : threads;
            const std::uint64_t ev_before = opt.evaluations;
            const std::uint64_t a_before = ga::alloc::current();
            const auto ts0 = Clock::now();
            ga::Budget b(step);
            if (persist < 0) {
                opt.run(b);
            } else {
                opt.run_parallel(b, cur_threads);
            }
            const auto ts1 = Clock::now();
            const std::uint64_t a_after = ga::alloc::current();
            const double slice_dt = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            if (slices == 0) first_call_ms = slice_dt;
            else {
                post_warmup_ms += slice_dt;
                post_warmup_allocs += (a_after - a_before);
            }
            slice_commit_count_fp = fnv_step(slice_commit_count_fp, opt.evaluations - ev_before);
            slice_commit_count_fp = fnv_step(slice_commit_count_fp, opt.evaluations);
            inc_trace_fp = fnv_step(inc_trace_fp, dbl_bits(opt.best_score()));
            for (std::size_t j = 0; j < prob.size(); ++j) {
                inc_trace_fp = fnv_step(inc_trace_fp, dbl_bits(opt.best()[j]));
            }
            done += step;
            ++slices;
        }
        const auto t_search1 = Clock::now();
        search_ms = std::chrono::duration<double, std::milli>(t_search1 - t_search0).count();

        evaluations = opt.evaluations;
        eval_attempts = opt.eval_attempts;
        eval_succeeded = opt.eval_succeeded;
        eval_failed = opt.eval_failed;
        surrogate_queries = opt.surrogate_queries;
        best_score = opt.best_score();
        for (std::size_t j = 0; j < prob.size(); ++j) best_x[j] = opt.best()[j];

#ifdef V80B_OPT
        has_commit_order = true;
        commit_order_fp = ga::surrogate::detail::BatchTestAccessor::commit_order_fp(opt);
        commit_order_count = ga::surrogate::detail::BatchTestAccessor::commit_order_count(opt);
        spawns = opt.pool_spawns;
        reuses = opt.pool_reuses;
        const auto t_sd0 = Clock::now();
        opt.shutdown_pool();
#else
        if (persist >= 0 && q > 1) {
            for (std::size_t sl = 0; sl < slices; ++sl) {
                const std::size_t ct = (threads_b > 0 && ((sl / 4) & 1) == 1) ? threads_b : threads;
                if (ct > 1) ++spawns;
            }
        }
        reuses = 0;
        const auto t_sd0 = Clock::now();
#endif
        (void)t_sd0;
    }
    const auto t_life1 = Clock::now();
    lifecycle_ms = std::chrono::duration<double, std::milli>(t_life1 - t_life0).count();
    shutdown_ms = std::max(0.0, lifecycle_ms - build_ms - search_ms);

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"pool_slice\""
              << ",\"bench\":\"" << bench << "\""
              << ",\"q\":" << q
              << ",\"threads\":" << threads
              << ",\"threads_b\":" << threads_b
              << ",\"slice_work\":" << slice_work
              << ",\"total_evals\":" << total_evals
              << ",\"delay_us\":" << delay_us
              << ",\"seed\":" << seed
              << ",\"persist\":" << persist
              << ",\"slices\":" << slices
              << ",\"build_ms\":" << build_ms
              << ",\"first_call_ms\":" << first_call_ms
              << ",\"post_warmup_slices_ms\":" << post_warmup_ms
              << ",\"search_ms\":" << search_ms
              << ",\"shutdown_ms\":" << shutdown_ms
              << ",\"lifecycle_total_ms\":" << lifecycle_ms
              << ",\"pool_spawns\":" << spawns
              << ",\"pool_reuses\":" << reuses
              << ",\"post_warmup_allocs\":" << post_warmup_allocs
              << ",\"evaluations\":" << evaluations
              << ",\"eval_attempts\":" << eval_attempts
              << ",\"eval_succeeded\":" << eval_succeeded
              << ",\"eval_failed\":" << eval_failed
              << ",\"real_eval_attempts\":" << prob.real_eval_attempts.load()
              << ",\"real_eval_successes\":" << prob.real_eval_successes.load()
              << ",\"real_eval_failures\":" << prob.real_eval_failures.load()
              << ",\"real_eval_calls\":" << prob.real_eval_calls.load()
              << ",\"surrogate_queries\":" << surrogate_queries
              << ",\"x_multiset_xor\":\"" << fmt_hex64(prob.x_xor.load()) << "\""
              << ",\"x_multiset_sum\":\"" << fmt_hex64(prob.x_sum.load()) << "\""
              << ",\"y_multiset_xor\":\"" << fmt_hex64(prob.y_xor.load()) << "\""
              << ",\"y_multiset_sum\":\"" << fmt_hex64(prob.y_sum.load()) << "\""
              << ",\"slice_commit_count_fp\":\"" << fmt_hex64(slice_commit_count_fp) << "\""
              << ",\"incumbent_trace_fp\":\"" << fmt_hex64(inc_trace_fp) << "\"";
    if (has_commit_order) {
        std::cout << ",\"commit_order_fp\":\"" << fmt_hex64(commit_order_fp) << "\""
                  << ",\"commit_order_count\":" << commit_order_count;
    } else {
        std::cout << ",\"commit_order_fp\":null,\"commit_order_count\":null";
    }
    std::cout << ",\"best_score\":" << best_score
              << ",\"best_x\":" << fmt_vec_std(best_x)
              << "}\n";
}

// ============================================================================
// Command 7: v8_0b_nonregression (BOTH V80B_BASELINE and V80B_OPT; H03)
// ============================================================================

void run_nonregression(const std::string& subtest, std::uint64_t seed) {
    if (subtest == "fixed_prior" || subtest == "fixed_schur") {
        FingerprintedProb<Hartmann6Prob> prob(Hartmann6Prob{0});
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 12; cfg.candidates_per_step = 128; cfg.max_archive = 128;
        cfg.diversity_mode = (subtest == "fixed_schur") ? ga::surrogate::BatchDiversityMode::posterior_schur
                                                        : ga::surrogate::BatchDiversityMode::prior_kernel;
        ga::surrogate::BatchBayesOpt<const FingerprintedProb<Hartmann6Prob>> opt(prob, seed, cfg);
        const auto t0 = Clock::now();
        ga::Budget b(64);
        opt.run(b);
        const auto t1 = Clock::now();
        std::cout << std::setprecision(17)
                  << "{\"cmd\":\"v8_0b_nonregression\",\"subtest\":\"" << subtest << "\",\"seed\":" << seed
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"real_eval_calls\":" << prob.real_eval_calls.load()
                  << ",\"surrogate_queries\":" << opt.surrogate_queries
                  << ",\"search_ms\":" << std::chrono::duration<double, std::milli>(t1 - t0).count()
                  << ",\"x_multiset_xor\":\"" << fmt_hex64(prob.x_xor.load()) << "\""
                  << ",\"y_multiset_xor\":\"" << fmt_hex64(prob.y_xor.load()) << "\""
                  << ",\"best_score\":" << opt.best_score()
                  << ",\"best_x\":" << fmt_vec(opt.best()) << "}\n";
        return;
    }
    if (subtest == "sync_ask_tell") {
        FingerprintedProb<Hartmann6Prob> prob(Hartmann6Prob{0});
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 12; cfg.candidates_per_step = 128; cfg.max_archive = 128;
        ga::surrogate::BatchBayesOpt<const FingerprintedProb<Hartmann6Prob>> opt(prob, seed, cfg);
        std::vector<double> bx(4 * 6, 0.0), bs(4, 0.0);
        const auto t0 = Clock::now();
        while (opt.evaluations < 64) {
            const std::size_t rem = std::min<std::size_t>(4, std::size_t(64 - opt.evaluations));
            const std::size_t got = opt.ask({bx.data(), bx.size()}, rem);
            for (std::size_t i = 0; i < got; ++i) bs[i] = prob.evaluate({bx.data() + i * 6, 6});
            opt.tell_batch({bx.data(), got * 6}, {bs.data(), got}, got);
        }
        const auto t1 = Clock::now();
        std::cout << std::setprecision(17)
                  << "{\"cmd\":\"v8_0b_nonregression\",\"subtest\":\"" << subtest << "\",\"seed\":" << seed
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"real_eval_calls\":" << prob.real_eval_calls.load()
                  << ",\"surrogate_queries\":" << opt.surrogate_queries
                  << ",\"search_ms\":" << std::chrono::duration<double, std::milli>(t1 - t0).count()
                  << ",\"x_multiset_xor\":\"" << fmt_hex64(prob.x_xor.load()) << "\""
                  << ",\"y_multiset_xor\":\"" << fmt_hex64(prob.y_xor.load()) << "\""
                  << ",\"best_score\":" << opt.best_score()
                  << ",\"best_x\":" << fmt_vec(opt.best()) << "}\n";
        return;
    }
    if (subtest == "exc_recovery") {
        FingerprintedProb<Hartmann6Prob> prob(Hartmann6Prob{0});
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 64; cfg.max_archive = 64;
        ga::surrogate::BatchBayesOpt<const FingerprintedProb<Hartmann6Prob>> opt(prob, seed, cfg);
        { ga::Budget b(8); opt.run_parallel(b, 4); }
        prob.fault_mode.store(1, std::memory_order_relaxed);
        bool c1 = false;
        try { ga::Budget b(8); opt.run_parallel(b, 4); } catch (std::runtime_error const&) { c1 = true; }
        prob.fault_mode.store(2, std::memory_order_relaxed);
        bool c2 = false;
        try { ga::Budget b(8); opt.run_parallel(b, 4); } catch (std::domain_error const&) { c2 = true; }
        prob.fault_mode.store(0, std::memory_order_relaxed);
        while (opt.has_pending_internal()) {
            ga::Budget b1(1);
            opt.run_parallel(b1, 4);
        }
        if (opt.evaluations < 32) {
            ga::Budget b(32 - opt.evaluations);
            opt.run_parallel(b, 4);
        }
        std::cout << std::setprecision(17)
                  << "{\"cmd\":\"v8_0b_nonregression\",\"subtest\":\"" << subtest << "\",\"seed\":" << seed
                  << ",\"caught_exc\":" << (c1 ? "true" : "false")
                  << ",\"caught_nan\":" << (c2 ? "true" : "false")
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"eval_attempts\":" << opt.eval_attempts
                  << ",\"eval_succeeded\":" << opt.eval_succeeded
                  << ",\"eval_failed\":" << opt.eval_failed
                  << ",\"real_eval_attempts\":" << prob.real_eval_attempts.load()
                  << ",\"real_eval_successes\":" << prob.real_eval_successes.load()
                  << ",\"real_eval_failures\":" << prob.real_eval_failures.load()
                  << ",\"real_eval_calls\":" << prob.real_eval_calls.load()
                  << ",\"surrogate_queries\":" << opt.surrogate_queries
                  << ",\"x_multiset_xor\":\"" << fmt_hex64(prob.x_xor.load()) << "\""
                  << ",\"y_multiset_xor\":\"" << fmt_hex64(prob.y_xor.load()) << "\""
                  << ",\"best_score\":" << opt.best_score()
                  << ",\"best_x\":" << fmt_vec(opt.best()) << "}\n";
        return;
    }
    if (subtest == "timed_15ms") {
        struct TimedH6 {
            Hartmann6Prob inner{100};
            Clock::time_point deadline{};
            mutable std::uint64_t sb = 0, sa = 0, cb = 0, ca = 0;
            mutable bool has_adm = false;
            mutable double adm_sc = std::numeric_limits<double>::infinity();
            mutable std::vector<double> adm_x;
            std::size_t size() const noexcept { return 6; }
            double lower(std::size_t i) const noexcept { return inner.lower(i); }
            double upper(std::size_t i) const noexcept { return inner.upper(i); }
            double evaluate(ga::View<const double> x) const {
                const auto s = Clock::now();
                if (s <= deadline) ++sb; else ++sa;
                const double sc = inner.evaluate(x);
                const auto f = Clock::now();
                if (f <= deadline) {
                    ++cb;
                    if (!has_adm || sc < adm_sc) {
                        has_adm = true;
                        adm_sc = sc;
                        adm_x.assign(x.data, x.data + 6);
                    }
                } else {
                    ++ca;
                }
                return sc;
            }
        } tp;
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 12; cfg.candidates_per_step = 128; cfg.max_archive = 128;
        ga::surrogate::BatchBayesOpt<const TimedH6> opt(tp, seed, cfg);
        const auto t0 = Clock::now();
        tp.deadline = t0 + std::chrono::milliseconds(15);
        ga::Budget b(t0, 0.015);
        opt.run(b);
        const auto t1 = Clock::now();
        const double search_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << std::setprecision(17)
                  << "{\"cmd\":\"v8_0b_nonregression\",\"subtest\":\"" << subtest << "\",\"seed\":" << seed
                  << ",\"budget_ms\":15.0"
                  << ",\"search_ms\":" << search_ms
                  << ",\"overshoot_ms\":" << std::max(0.0, search_ms - 15.0)
                  << ",\"evaluations\":" << opt.evaluations
                  << ",\"started_before_deadline\":" << tp.sb
                  << ",\"started_after_deadline\":" << tp.sa
                  << ",\"completed_before_deadline\":" << tp.cb
                  << ",\"completed_after_deadline\":" << tp.ca
                  << ",\"has_admissible\":" << (tp.has_adm ? "true" : "false");
        if (tp.has_adm) {
            std::cout << ",\"admissible_score\":" << tp.adm_sc << ",\"admissible_x\":" << fmt_vec_std(tp.adm_x);
        } else {
            std::cout << ",\"admissible_score\":null";
        }
        std::cout << ",\"final_score\":" << opt.best_score()
                  << ",\"final_x\":" << fmt_vec(opt.best()) << "}\n";
        return;
    }
    throw std::invalid_argument("unknown nonregression subtest: " + subtest);
}

#ifdef V80B_OPT

ga::surrogate::BatchDiversityMode parse_mode_div(const std::string& mode, bool& is_async) {
    if (mode == "sync_prior") { is_async = false; return ga::surrogate::BatchDiversityMode::prior_kernel; }
    if (mode == "sync_schur") { is_async = false; return ga::surrogate::BatchDiversityMode::posterior_schur; }
    if (mode == "async_prior") { is_async = true; return ga::surrogate::BatchDiversityMode::prior_kernel; }
    if (mode == "async_schur") { is_async = true; return ga::surrogate::BatchDiversityMode::posterior_schur; }
    if (mode == "async_none") { is_async = true; return ga::surrogate::BatchDiversityMode::none; }
    throw std::invalid_argument("unknown mode: " + mode);
}

template<class Prob>
double min_norm_dist_to_set(Prob const& prob, const double* x, const std::vector<std::vector<double>>& pts) noexcept {
    if (pts.empty()) return 0.0;
    const std::size_t d = prob.size();
    double best = std::numeric_limits<double>::infinity();
    for (auto const& u : pts) {
        double s = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double span = prob.upper(j) - prob.lower(j);
            const double df = (x[j] - u[j]) / (span > 0.0 ? span : 1.0);
            s += df * df;
        }
        best = std::min(best, std::sqrt(s));
    }
    return best;
}

// Deterministic latency profile model (E04)
std::pair<double, int> assigned_latency_ms(const std::string& profile, std::uint64_t seq,
                                           std::uint64_t seed, const double* x, double lo0, double hi0) {
    if (profile == "bimodal_det_25_1_20") {
        const bool slow = ((seq & 3) == 0);
        return {slow ? 20.0 : 1.0, slow ? 1 : 0};
    }
    if (profile == "constant_5ms") {
        return {5.0, 0};
    }
    if (profile == "cheap_50us") {
        return {0.05, 0};
    }
    if (profile == "spatial_x0_1_20") {
        const double u0 = (hi0 > lo0) ? ((x[0] - lo0) / (hi0 - lo0)) : 0.0;
        const bool slow = (u0 >= 0.75);
        return {slow ? 20.0 : 1.0, slow ? 1 : 0};
    }
    const std::uint64_t h = splitmix64(seq ^ (seed * 0x9e3779b97f4a7c15ULL));
    const double u = double(h >> 11) * (1.0 / double(1ULL << 53));
    if (profile == "bimodal_prng_5_1_20") {
        const bool slow = (u < 0.05);
        return {slow ? 20.0 : 1.0, slow ? 1 : 0};
    }
    if (profile == "bimodal_prng_25_1_5") {
        const bool slow = (u < 0.25);
        return {slow ? 5.0 : 1.0, slow ? 1 : 0};
    }
    if (profile == "bimodal_prng_50_1_20") {
        const bool slow = (u < 0.50);
        return {slow ? 20.0 : 1.0, slow ? 1 : 0};
    }
    if (profile == "longtail_1_40") {
        if (u < 0.70) return {1.0, 0};
        if (u < 0.90) return {4.0, 0};
        if (u < 0.98) return {12.0, 1};
        return {40.0, 1};
    }
    throw std::invalid_argument("unknown latency profile: " + profile);
}

// ============================================================================
// Command 2: bimodal_wallclock (E01/E02/E03/E04 + G01/G02/G03)
// ============================================================================

template<class Prob>
void run_bimodal_wallclock_impl(const std::string& bench, Prob const& prob, std::size_t q,
                                const std::string& mode, double budget_ms,
                                const std::string& profile, int timed_ask,
                                double inject_delay_ms, std::uint64_t seed) {
    bool is_async = false;
    const auto div_mode = parse_mode_div(mode, is_async);
    const std::size_t d = prob.size();
    const std::size_t W = q;

    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.max_in_flight = q;
    cfg.init_samples = std::max<std::size_t>(8, 2 * q);
    cfg.candidates_per_step = 128;
    cfg.max_archive = 160;
    cfg.diversity_mode = div_mode;
    cfg.ard_refit_interval = 16;
    ga::surrogate::BatchBayesOpt<const Prob> opt(prob, seed, cfg);

    struct Job {
        std::uint64_t seq = 0;
        ga::surrogate::ProposalToken tok{};
        std::size_t sync_slot = 0;
        double delay_ms = 0.0;
        int is_slow = 0;
        Clock::time_point enqueue_tp{};
        std::vector<double> x;
    };
    struct Done {
        std::uint64_t seq = 0;
        ga::surrogate::ProposalToken tok{};
        std::size_t sync_slot = 0;
        double delay_ms = 0.0;
        int is_slow = 0;
        double score = 0.0;
        Clock::time_point enqueue_tp{};
        Clock::time_point start_tp{};
        Clock::time_point finish_tp{};
        Clock::time_point recv_tp{};
        std::vector<double> x;
    };
    struct EventRec {
        std::uint64_t seq = 0;
        int is_slow = 0;
        double assigned_ms = 0.0;
        double enqueue_ms = 0.0;
        double start_ms = 0.0;
        double finish_ms = 0.0;
        double recv_ms = 0.0;
        double commit_ms = 0.0;
        double score = 0.0;
        int cancelled = 0;
        std::vector<double> x; // R2-C01: exact evaluated coordinates for per-event score & spatial latency auth
    };

    std::mutex mtx;
    std::condition_variable cv_work, cv_done;
    std::vector<Job> work_q;
    std::vector<Done> done_q;
    bool stop_workers = false;

    std::vector<std::thread> workers;
    workers.reserve(W);
    for (std::size_t w = 0; w < W; ++w) {
        workers.emplace_back([&]() {
            for (;;) {
                Job jb;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&]() { return stop_workers || !work_q.empty(); });
                    if (stop_workers && work_q.empty()) return;
                    jb = std::move(work_q.back());
                    work_q.pop_back();
                }
                const auto wt0 = Clock::now();
                sleep_precise_ms(jb.delay_ms);
                const double sc = prob.evaluate({jb.x.data(), d});
                const auto wt1 = Clock::now();
                Done dn;
                dn.seq = jb.seq;
                dn.tok = jb.tok;
                dn.sync_slot = jb.sync_slot;
                dn.delay_ms = jb.delay_ms;
                dn.is_slow = jb.is_slow;
                dn.score = sc;
                dn.enqueue_tp = jb.enqueue_tp;
                dn.start_tp = wt0;
                dn.finish_tp = wt1;
                dn.x = std::move(jb.x);
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    done_q.push_back(std::move(dn));
                }
                cv_done.notify_one();
            }
        });
    }

    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(budget_ms));
    auto to_ms = [&](Clock::time_point tp) noexcept -> double {
        return std::chrono::duration<double, std::milli>(tp - t0).count();
    };

    std::uint64_t seq_counter = 0;
    std::uint64_t dispatched_after = 0;
    std::uint64_t proposals_abandoned_pre = 0;
    std::uint64_t started_before = 0, started_after = 0;
    std::uint64_t completed_before = 0, completed_after = 0;
    std::uint64_t committed_before = 0;
    std::uint64_t fast_jobs = 0, slow_jobs = 0;
    double worker_busy_ms_sum = 0.0;
    double window_busy_ms_sum = 0.0;
    double acq_ms_sum = 0.0, abandoned_acq_ms_sum = 0.0;
    double coord_overshoot_ms = 0.0;
    bool has_phys_adm = false;
    double phys_adm_score = std::numeric_limits<double>::infinity();
    std::vector<double> phys_adm_x(d, 0.0);
    bool has_comm_adm = false;
    double comm_adm_score = std::numeric_limits<double>::infinity();
    std::vector<double> comm_adm_x(d, 0.0);

    double div_dist_sum = 0.0;
    std::uint64_t div_dist_cnt = 0;
    std::vector<EventRec> events;

    auto record_event = [&](Done const& dn, Clock::time_point commit_tp) {
        const double enq_ms = to_ms(dn.enqueue_tp);
        const double st_ms = to_ms(dn.start_tp);
        const double fin_ms = to_ms(dn.finish_tp);
        const double rcv_ms = to_ms(dn.recv_tp);
        const double cmt_ms = to_ms(commit_tp);
        const double dur_ms = fin_ms - st_ms;
        worker_busy_ms_sum += dur_ms;
        const double w_start = std::min(st_ms, budget_ms);
        const double w_end = std::min(fin_ms, budget_ms);
        if (w_end > w_start) window_busy_ms_sum += (w_end - w_start);
        if (dn.is_slow) ++slow_jobs; else ++fast_jobs;
        if (dn.start_tp <= deadline) ++started_before; else ++started_after;
        if (dn.finish_tp <= deadline) {
            ++completed_before;
            if (!has_phys_adm || dn.score < phys_adm_score) {
                has_phys_adm = true;
                phys_adm_score = dn.score;
                phys_adm_x = dn.x;
            }
        } else {
            ++completed_after;
        }
        if (commit_tp <= deadline) {
            ++committed_before;
            if (!has_comm_adm || dn.score < comm_adm_score) {
                has_comm_adm = true;
                comm_adm_score = dn.score;
                comm_adm_x = dn.x;
            }
        }
        events.push_back(EventRec{dn.seq, dn.is_slow, dn.delay_ms, enq_ms, st_ms, fin_ms, rcv_ms, cmt_ms, dn.score, 0, dn.x});
    };

    if (!is_async) {
        std::vector<double> bx(q * d, 0.0);
        std::vector<double> bsc(q, 0.0);
        std::vector<Done> batch_done;
        batch_done.reserve(q);
        while (Clock::now() < deadline) {
            const auto acq0 = Clock::now();
            ga::Budget b_acq(t0, budget_ms * 1e-3);
            const std::size_t got = opt.ask({bx.data(), bx.size()}, q, timed_ask ? &b_acq : nullptr);
            const auto acq1 = Clock::now();
            const double acq_dt = std::chrono::duration<double, std::milli>(acq1 - acq0).count();
            acq_ms_sum += acq_dt;
            if (acq1 > deadline) coord_overshoot_ms = std::max(coord_overshoot_ms, to_ms(acq1) - budget_ms);
            if (got == 0) {
                abandoned_acq_ms_sum += acq_dt;
                break;
            }
            if (acq1 >= deadline) {
                abandoned_acq_ms_sum += acq_dt;
                proposals_abandoned_pre += got;
                opt.cancel_ask();
                break;
            }
            // Prepare jobs BEFORE acquiring mutex (copy coords into job-owned memory).
            std::vector<Job> staged;
            staged.reserve(got);
            for (std::size_t i = 0; i < got; ++i) {
                Job jb;
                jb.seq = seq_counter++;
                jb.sync_slot = i;
                auto lp = assigned_latency_ms(profile, jb.seq, seed, bx.data() + i * d, prob.lower(0), prob.upper(0));
                jb.delay_ms = lp.first;
                jb.is_slow = lp.second;
                jb.x.resize(d);
                for (std::size_t j = 0; j < d; ++j) jb.x[j] = bx[i * d + j];
                staged.push_back(std::move(jb));
            }
            if (inject_delay_ms > 0.0) sleep_precise_ms(inject_delay_ms);
            // E01: Atomic batch enqueue timestamp captured strictly UNDER work_q mutex.
            // Normal coordinator (inject_delay_ms == 0) aborts cleanly if staging/lock crossed deadline;
            // E01 probe (inject_delay_ms > 0) simulates a stale pre-lock check so late enqueues are observed!
            bool aborted_at_lock = false;
            {
                std::lock_guard<std::mutex> lk(mtx);
                const auto enq_tp = Clock::now();
                if (inject_delay_ms == 0.0 && enq_tp >= deadline) {
                    aborted_at_lock = true;
                } else {
                    for (auto& jb : staged) {
                        jb.enqueue_tp = enq_tp;
                        if (enq_tp > deadline) ++dispatched_after;
                        work_q.push_back(std::move(jb));
                    }
                }
            }
            if (aborted_at_lock) {
                seq_counter -= got;
                abandoned_acq_ms_sum += acq_dt;
                proposals_abandoned_pre += got;
                opt.cancel_ask();
                break;
            }
            cv_work.notify_all();
            // Compute post-LHS diversity metric AFTER workers are notified (zero dispatch delay)
            const bool post_lhs = opt.gp_ready();
            if (post_lhs && got >= 2) {
                std::vector<std::vector<double>> prev;
                for (std::size_t i = 0; i < got; ++i) {
                    if (!prev.empty()) {
                        div_dist_sum += min_norm_dist_to_set(prob, bx.data() + i * d, prev);
                        ++div_dist_cnt;
                    }
                    prev.emplace_back(bx.data() + i * d, bx.data() + (i + 1) * d);
                }
            }

            batch_done.clear();
            while (batch_done.size() < got) {
                Done dn;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&]() { return !done_q.empty(); });
                    dn = std::move(done_q.back());
                    done_q.pop_back();
                }
                dn.recv_tp = Clock::now();
                bsc[dn.sync_slot] = dn.score;
                batch_done.push_back(std::move(dn));
            }
            opt.tell_batch({bx.data(), got * d}, {bsc.data(), got}, got);
            const auto commit_tp = Clock::now();
            for (auto const& dn : batch_done) {
                record_event(dn, commit_tp);
            }
        }
    } else {
        std::vector<double> x1(d, 0.0);
        std::vector<ga::surrogate::ProposalToken> active_toks;
        auto dispatch_available = [&]() {
            while (opt.async_available_slots() > 0 && Clock::now() < deadline) {
                const bool post_lhs = opt.gp_ready();
                std::vector<std::vector<double>> busy_pts;
                if (post_lhs && opt.async_in_flight() > 0) {
                    for (auto const& tk : active_toks) {
                        auto v = opt.active_token_coords(tk);
                        if (v.size == d) busy_pts.emplace_back(v.data, v.data + d);
                    }
                }
                const auto acq0 = Clock::now();
                ga::Budget b_acq(t0, budget_ms * 1e-3);
                const auto tok = opt.ask_async({x1.data(), d}, timed_ask ? &b_acq : nullptr);
                const auto acq1 = Clock::now();
                const double acq_dt = std::chrono::duration<double, std::milli>(acq1 - acq0).count();
                acq_ms_sum += acq_dt;
                if (acq1 > deadline) coord_overshoot_ms = std::max(coord_overshoot_ms, to_ms(acq1) - budget_ms);
                if (!tok.valid()) {
                    abandoned_acq_ms_sum += acq_dt;
                    break;
                }
                if (acq1 >= deadline) {
                    abandoned_acq_ms_sum += acq_dt;
                    ++proposals_abandoned_pre;
                    opt.cancel(tok);
                    break;
                }
                Job jb;
                jb.seq = seq_counter++;
                jb.tok = tok;
                auto lp = assigned_latency_ms(profile, jb.seq, seed, x1.data(), prob.lower(0), prob.upper(0));
                jb.delay_ms = lp.first;
                jb.is_slow = lp.second;
                jb.x = x1;
                if (inject_delay_ms > 0.0) sleep_precise_ms(inject_delay_ms);
                // E01: Real enqueue timestamp captured strictly UNDER work_q mutex.
                bool aborted_at_lock = false;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    const auto enq_tp = Clock::now();
                    if (inject_delay_ms == 0.0 && enq_tp >= deadline) {
                        aborted_at_lock = true;
                    } else {
                        jb.enqueue_tp = enq_tp;
                        if (enq_tp > deadline) ++dispatched_after;
                        work_q.push_back(std::move(jb));
                    }
                }
                if (aborted_at_lock) {
                    --seq_counter;
                    abandoned_acq_ms_sum += acq_dt;
                    ++proposals_abandoned_pre;
                    opt.cancel(tok);
                    break;
                }
                cv_work.notify_one();
                if (post_lhs && !busy_pts.empty()) {
                    div_dist_sum += min_norm_dist_to_set(prob, x1.data(), busy_pts);
                    ++div_dist_cnt;
                }
                active_toks.push_back(tok);
            }
        };

        dispatch_available();
        while (opt.async_in_flight() > 0) {
            Done dn;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_done.wait(lk, [&]() { return !done_q.empty(); });
                dn = std::move(done_q.back());
                done_q.pop_back();
            }
            dn.recv_tp = Clock::now();
            opt.tell(dn.tok, dn.score);
            const auto commit_tp = Clock::now();
            record_event(dn, commit_tp);
            active_toks.erase(std::remove(active_toks.begin(), active_toks.end(), dn.tok), active_toks.end());
            if (Clock::now() < deadline) dispatch_available();
        }
    }

    const auto t1 = Clock::now();
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop_workers = true;
    }
    cv_work.notify_all();
    for (auto& t : workers) t.join();

    // Sort events by seq for canonical output and compute sweep-line max observed concurrency
    std::sort(events.begin(), events.end(), [](EventRec const& a, EventRec const& b) { return a.seq < b.seq; });
    std::vector<std::pair<double, int>> sweep;
    sweep.reserve(events.size() * 2);
    for (auto const& ev : events) {
        sweep.push_back({ev.start_ms, +1});
        sweep.push_back({ev.finish_ms, -1});
    }
    std::sort(sweep.begin(), sweep.end(), [](auto const& a, auto const& b) {
        return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second); // -1 before +1 on exact ties
    });
    int cur_conc = 0, max_conc = 0;
    for (auto const& sw : sweep) {
        cur_conc += sw.second;
        if (cur_conc > max_conc) max_conc = cur_conc;
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double full_util = (wall_ms > 0.0) ? (worker_busy_ms_sum / (double(W) * wall_ms)) : 0.0;
    const double win_util = (budget_ms > 0.0) ? (window_busy_ms_sum / (double(W) * budget_ms)) : 0.0;
    const double mean_div = (div_dist_cnt > 0) ? (div_dist_sum / double(div_dist_cnt)) : 0.0;

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"bimodal_wallclock\""
              << ",\"bench\":\"" << bench << "\""
              << ",\"q\":" << q
              << ",\"mode\":\"" << mode << "\""
              << ",\"profile\":\"" << profile << "\""
              << ",\"timed_ask\":" << timed_ask
              << ",\"inject_delay_ms\":" << inject_delay_ms
              << ",\"budget_ms\":" << budget_ms
              << ",\"seed\":" << seed
              << ",\"wall_ms\":" << wall_ms
              << ",\"acq_ms_sum\":" << acq_ms_sum
              << ",\"abandoned_acq_ms_sum\":" << abandoned_acq_ms_sum
              << ",\"coord_overshoot_ms\":" << coord_overshoot_ms
              << ",\"proposals_abandoned_pre_dispatch\":" << proposals_abandoned_pre
              << ",\"worker_busy_ms_sum\":" << worker_busy_ms_sum
              << ",\"window_busy_ms_sum\":" << window_busy_ms_sum
              << ",\"window_utilization\":" << win_util
              << ",\"full_drain_utilization\":" << full_util
              << ",\"max_observed_concurrency\":" << max_conc
              << ",\"fast_jobs\":" << fast_jobs
              << ",\"slow_jobs\":" << slow_jobs
              << ",\"dispatched_after_deadline\":" << dispatched_after
              << ",\"started_before_deadline\":" << started_before
              << ",\"started_after_deadline\":" << started_after
              << ",\"completed_before_deadline\":" << completed_before
              << ",\"completed_after_deadline\":" << completed_after
              << ",\"committed_before_deadline\":" << committed_before
              << ",\"total_completed\":" << (completed_before + completed_after)
              << ",\"evaluations\":" << opt.evaluations
              << ",\"async_proposals_issued\":" << opt.async_proposals_issued
              << ",\"async_completions\":" << opt.async_completions
              << ",\"async_cancellations\":" << opt.async_cancellations
              << ",\"async_in_flight_end\":" << opt.async_in_flight()
              << ",\"async_busy_conditionings\":" << opt.async_busy_conditionings
              << ",\"busy_schur_updates_completed\":" << opt.busy_schur_updates_completed
              << ",\"abandoned_steps\":" << opt.abandoned_steps
              << ",\"mean_min_busy_norm_dist\":" << mean_div
              << ",\"has_phys_admissible\":" << (has_phys_adm ? "true" : "false");
    if (has_phys_adm) {
        std::cout << ",\"phys_admissible_score\":" << phys_adm_score
                  << ",\"phys_admissible_x\":" << fmt_vec_std(phys_adm_x);
    } else {
        std::cout << ",\"phys_admissible_score\":null";
    }
    std::cout << ",\"has_committed_admissible\":" << (has_comm_adm ? "true" : "false");
    if (has_comm_adm) {
        std::cout << ",\"committed_admissible_score\":" << comm_adm_score
                  << ",\"committed_admissible_x\":" << fmt_vec_std(comm_adm_x);
    } else {
        std::cout << ",\"committed_admissible_score\":null";
    }
    std::cout << ",\"final_score\":" << opt.best_score()
              << ",\"final_x\":" << fmt_vec(opt.best())
              << ",\"events\":[";
    for (std::size_t i = 0; i < events.size(); ++i) {
        auto const& ev = events[i];
        if (i) std::cout << ",";
        std::cout << "[" << ev.seq << "," << ev.is_slow << ","
                  << std::fixed << std::setprecision(4)
                  << ev.assigned_ms << "," << ev.enqueue_ms << "," << ev.start_ms << ","
                  << ev.finish_ms << "," << ev.recv_ms << "," << ev.commit_ms << ","
                  << std::defaultfloat << std::setprecision(17) << ev.score << "," << ev.cancelled << ","
                  << fmt_vec_std(ev.x) << "]";
    }
    std::cout << "]}\n";
}

// ============================================================================
// Command 3: discrete_async (Zero-Overhead Scheduling Model; E05 + F01 + F02 + G03)
// ============================================================================

template<class Prob>
void run_discrete_async_impl(const std::string& bench, Prob const& base_prob, std::size_t q,
                             const std::string& mode, std::size_t total_evals, std::size_t init_samples,
                             double fast_ms, double slow_ms, std::uint64_t seed) {
    bool is_async = false;
    const auto div_mode = parse_mode_div(mode, is_async);
    FingerprintedProb<Prob> prob(base_prob);
    const std::size_t d = prob.size();

    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.max_in_flight = q;
    cfg.init_samples = init_samples ? init_samples : std::max<std::size_t>(8, 2 * q);
    cfg.candidates_per_step = 128;
    cfg.max_archive = 160;
    cfg.diversity_mode = div_mode;
    cfg.ard_refit_interval = 16;
    ga::surrogate::BatchBayesOpt<const FingerprintedProb<Prob>> opt(prob, seed, cfg);

    double sim_clock_ms = 0.0;
    double worker_busy_sum_ms = 0.0;
    std::uint64_t seq = 0;
    double div_dist_sum = 0.0;
    std::uint64_t div_dist_cnt = 0;

    if (!is_async) {
        std::vector<double> bx(q * d, 0.0), bsc(q, 0.0);
        while (opt.evaluations < total_evals) {
            const std::size_t rem = std::min<std::size_t>(q, std::size_t(total_evals - opt.evaluations));
            const std::size_t got = opt.ask({bx.data(), bx.size()}, rem);
            if (got == 0) break;
            const bool post_lhs = opt.gp_ready();
            if (post_lhs && got >= 2) {
                std::vector<std::vector<double>> prev;
                for (std::size_t i = 0; i < got; ++i) {
                    if (!prev.empty()) {
                        div_dist_sum += min_norm_dist_to_set(prob, bx.data() + i * d, prev);
                        ++div_dist_cnt;
                    }
                    prev.emplace_back(bx.data() + i * d, bx.data() + (i + 1) * d);
                }
            }
            double batch_max = 0.0;
            for (std::size_t i = 0; i < got; ++i) {
                const double lat = ((seq++ & 3) == 0) ? slow_ms : fast_ms;
                worker_busy_sum_ms += lat;
                batch_max = std::max(batch_max, lat);
                bsc[i] = prob.evaluate({bx.data() + i * d, d});
            }
            sim_clock_ms += batch_max;
            opt.tell_batch({bx.data(), got * d}, {bsc.data(), got}, got);
        }
    } else {
        struct Event {
            double finish_ms;
            std::uint64_t gen;
            ga::surrogate::ProposalToken tok;
            double score;
            bool operator>(Event const& o) const noexcept {
                return (finish_ms != o.finish_ms) ? (finish_ms > o.finish_ms) : (gen > o.gen);
            }
        };
        std::priority_queue<Event, std::vector<Event>, std::greater<Event>> pq;
        std::vector<double> x1(d, 0.0);
        std::vector<ga::surrogate::ProposalToken> active_toks;

        auto fill = [&]() {
            while (opt.async_available_slots() > 0 && opt.evaluations + opt.async_in_flight() < total_evals) {
                const bool post_lhs = opt.gp_ready();
                std::vector<std::vector<double>> busy_pts;
                if (post_lhs && opt.async_in_flight() > 0) {
                    for (auto const& tk : active_toks) {
                        auto v = opt.active_token_coords(tk);
                        if (v.size == d) busy_pts.emplace_back(v.data, v.data + d);
                    }
                }
                const auto tok = opt.ask_async({x1.data(), d});
                if (!tok.valid()) break;
                if (post_lhs && !busy_pts.empty()) {
                    div_dist_sum += min_norm_dist_to_set(prob, x1.data(), busy_pts);
                    ++div_dist_cnt;
                }
                active_toks.push_back(tok);
                const double lat = ((seq++ & 3) == 0) ? slow_ms : fast_ms;
                worker_busy_sum_ms += lat;
                const double sc = prob.evaluate({x1.data(), d});
                pq.push(Event{sim_clock_ms + lat, tok.generation, tok, sc});
            }
        };

        fill();
        while (!pq.empty()) {
            const Event ev = pq.top();
            pq.pop();
            sim_clock_ms = ev.finish_ms;
            opt.tell(ev.tok, ev.score);
            active_toks.erase(std::remove(active_toks.begin(), active_toks.end(), ev.tok), active_toks.end());
            fill();
        }
    }

    const double util = (sim_clock_ms > 0.0) ? (worker_busy_sum_ms / (double(q) * sim_clock_ms)) : 0.0;
    const double mean_div = (div_dist_cnt > 0) ? (div_dist_sum / double(div_dist_cnt)) : 0.0;

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"discrete_async\""
              << ",\"bench\":\"" << bench << "\""
              << ",\"q\":" << q
              << ",\"mode\":\"" << mode << "\""
              << ",\"total_evals\":" << total_evals
              << ",\"init_samples\":" << cfg.init_samples
              << ",\"fast_ms\":" << fast_ms
              << ",\"slow_ms\":" << slow_ms
              << ",\"seed\":" << seed
              << ",\"evaluations\":" << opt.evaluations
              << ",\"real_eval_calls\":" << prob.real_eval_calls.load()
              << ",\"batches_completed\":" << opt.batches_completed
              << ",\"surrogate_queries\":" << opt.surrogate_queries
              << ",\"async_proposals_issued\":" << opt.async_proposals_issued
              << ",\"async_completions\":" << opt.async_completions
              << ",\"async_cancellations\":" << opt.async_cancellations
              << ",\"async_in_flight_end\":" << opt.async_in_flight()
              << ",\"sim_makespan_ms\":" << sim_clock_ms
              << ",\"sim_worker_busy_ms_sum\":" << worker_busy_sum_ms
              << ",\"sim_worker_utilization\":" << util
              << ",\"async_busy_conditionings\":" << opt.async_busy_conditionings
              << ",\"busy_schur_updates_completed\":" << opt.busy_schur_updates_completed
              << ",\"mean_min_busy_norm_dist\":" << mean_div
              << ",\"x_multiset_xor\":\"" << fmt_hex64(prob.x_xor.load()) << "\""
              << ",\"y_multiset_xor\":\"" << fmt_hex64(prob.y_xor.load()) << "\""
              << ",\"best_score\":" << opt.best_score()
              << ",\"best_x\":" << fmt_vec(opt.best())
              << "}\n";
}

// ============================================================================
// Command 4: timed_busy_cancel (B03 + B04 combined large limits & phase counters)
// ============================================================================

void run_timed_busy_cancel(std::size_t M, std::size_t B, std::size_t C,
                           const std::string& mode, double budget_ms, std::uint64_t seed) {
    Sphere6Prob prob;
    const auto div_mode = (mode == "posterior_schur") ? ga::surrogate::BatchDiversityMode::posterior_schur
                                                      : ga::surrogate::BatchDiversityMode::prior_kernel;
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = 4;
    cfg.max_in_flight = std::min<std::size_t>(256, std::max<std::size_t>(B + 1, 8));
    cfg.init_samples = M;
    cfg.max_archive = std::min<std::size_t>(2048, std::max<std::size_t>(M, 64));
    cfg.candidates_per_step = std::max<std::size_t>(C, cfg.max_in_flight);
    cfg.diversity_mode = div_mode;
    cfg.refit_interval = 1000000;
    cfg.refit_on_improvement = false;
    ga::surrogate::BatchBayesOpt<const Sphere6Prob> opt(prob, seed, cfg);
    {
        ga::Budget bw(M + 1); // Exact 1 GP fit of size M -> gp_fitted_size() == M
        opt.run(bw);
        while (opt.has_pending_internal()) {
            ga::Budget b1(1);
            opt.run(b1);
        }
    }
    std::vector<double> bx(B * 6, 0.0);
    std::vector<ga::surrogate::ProposalToken> bt(B);
    const std::size_t got_b = opt.ask_async_batch({bx.data(), bx.size()}, {bt.data(), bt.size()}, B);
    if (got_b != B) throw std::runtime_error("failed to populate B busy points");

    const bool ready0 = opt.gp_ready();
    const std::size_t fit_sz0 = opt.gp_fitted_size();
    const std::size_t active0 = opt.async_in_flight();
    const std::uint64_t fp0 = ga::surrogate::detail::BatchTestAccessor::preserved_data_fingerprint(opt);
    const auto pm0 = ga::surrogate::detail::BatchTestAccessor::phase_metrics(opt);
    const std::uint64_t fits0 = opt.gp_fit_attempts;
    const std::uint64_t ts0 = opt.tiles_started, tc0 = opt.tiles_completed, tcan0 = opt.tiles_cancelled;
    const std::uint64_t scc0 = opt.schur_conditioning_cancellations;
    const std::uint64_t bsu_s0 = opt.busy_schur_updates_started, bsu_c0 = opt.busy_schur_updates_completed;
    const std::uint64_t ab0 = opt.abandoned_steps;
    const std::uint64_t issued0 = opt.async_proposals_issued;

    double out6[6] = {};
    const std::uint64_t alloc0 = ga::alloc::current();
    const auto t0 = Clock::now();
    ga::Budget b_timed(t0, budget_ms * 1e-3);
    const auto tok = opt.ask_async({out6, 6}, &b_timed);
    const auto t1 = Clock::now();
    const std::uint64_t alloc1 = ga::alloc::current();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double overshoot_ms = std::max(0.0, elapsed_ms - budget_ms);
    const bool produced = tok.valid();
    const std::size_t active_after_call = opt.async_in_flight();
    const bool ready1 = opt.gp_ready();
    const std::size_t fit_sz1 = opt.gp_fitted_size();
    // R2-C02: preserved_data_fingerprint hashes the FULL raw GP archive, incumbent, TR, LHS cursor/retry,
    // pending batches, and ALL preexisting active tokens & exact coordinates (ignoring only newly issued tok if produced).
    const std::uint64_t fp1 = ga::surrogate::detail::BatchTestAccessor::preserved_data_fingerprint(
        opt, produced ? tok : ga::surrogate::ProposalToken{});
    const auto pm1 = ga::surrogate::detail::BatchTestAccessor::phase_metrics(opt);
    bool all_busy_preserved = true;
    for (std::size_t i = 0; i < B; ++i) {
        if (!opt.is_token_active(bt[i])) { all_busy_preserved = false; break; }
        auto cv = opt.active_token_coords(bt[i]);
        if (cv.size != 6) { all_busy_preserved = false; break; }
        for (std::size_t j = 0; j < 6; ++j) {
            if (cv[j] != bx[i * 6 + j]) { all_busy_preserved = false; break; }
        }
        if (!all_busy_preserved) break;
    }
    if (produced) (void)opt.cancel(tok);
    (void)opt.cancel_all_async();

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"timed_busy_cancel\""
              << ",\"M\":" << M
              << ",\"B\":" << B
              << ",\"C\":" << C
              << ",\"mode\":\"" << mode << "\""
              << ",\"budget_ms\":" << budget_ms
              << ",\"seed\":" << seed
              << ",\"gp_ready_before\":" << (ready0 ? "true" : "false")
              << ",\"gp_ready_after\":" << (ready1 ? "true" : "false")
              << ",\"fitted_size_before\":" << fit_sz0
              << ",\"fitted_size_after\":" << fit_sz1
              << ",\"active_before\":" << active0
              << ",\"active_after\":" << active_after_call
              << ",\"all_busy_preserved\":" << (all_busy_preserved ? "true" : "false")
              << ",\"state_fp_unchanged\":" << ((fp0 == fp1) ? "true" : "false")
              << ",\"delta_gp_fit_attempts\":" << (opt.gp_fit_attempts - fits0)
              << ",\"delta_tiles_started\":" << (opt.tiles_started - ts0)
              << ",\"delta_tiles_completed\":" << (opt.tiles_completed - tc0)
              << ",\"delta_tiles_cancelled\":" << (opt.tiles_cancelled - tcan0)
              << ",\"delta_busy_screening_started\":" << (pm1.busy_screening_started - pm0.busy_screening_started)
              << ",\"delta_busy_screening_completed\":" << (pm1.busy_screening_completed - pm0.busy_screening_completed)
              << ",\"delta_busy_screening_cancelled\":" << (pm1.busy_screening_cancelled - pm0.busy_screening_cancelled)
              << ",\"delta_busy_schur_started\":" << (opt.busy_schur_updates_started - bsu_s0)
              << ",\"delta_busy_schur_completed\":" << (opt.busy_schur_updates_completed - bsu_c0)
              << ",\"delta_busy_factor_started\":" << (pm1.busy_factor_started - pm0.busy_factor_started)
              << ",\"delta_busy_factor_completed\":" << (pm1.busy_factor_completed - pm0.busy_factor_completed)
              << ",\"delta_busy_factor_cancelled\":" << (pm1.busy_factor_cancelled - pm0.busy_factor_cancelled)
              << ",\"delta_busy_proj_started\":" << (pm1.busy_proj_started - pm0.busy_proj_started)
              << ",\"delta_busy_proj_completed\":" << (pm1.busy_proj_completed - pm0.busy_proj_completed)
              << ",\"delta_busy_proj_cancelled\":" << (pm1.busy_proj_cancelled - pm0.busy_proj_cancelled)
              << ",\"delta_busy_commit_completed\":" << (pm1.busy_commit_completed - pm0.busy_commit_completed)
              << ",\"delta_slot_select_started\":" << (pm1.slot_select_started - pm0.slot_select_started)
              << ",\"delta_slot_select_cancelled\":" << (pm1.slot_select_cancelled - pm0.slot_select_cancelled)
              << ",\"delta_schur_cancellations\":" << (opt.schur_conditioning_cancellations - scc0)
              << ",\"delta_abandoned_steps\":" << (opt.abandoned_steps - ab0)
              << ",\"delta_issued\":" << (opt.async_proposals_issued - issued0)
              << ",\"produced_token\":" << (produced ? "true" : "false")
              << ",\"timed_allocs\":" << (alloc1 - alloc0)
              << ",\"elapsed_ms\":" << elapsed_ms
              << ",\"overshoot_ms\":" << overshoot_ms
              << "}\n";
}

// ============================================================================
// Command 5: high_concurrency_cost (F03 + C04)
// ============================================================================

void run_high_concurrency_cost(std::size_t M, std::size_t B, std::size_t C,
                               const std::string& mode, std::size_t reps, std::uint64_t seed) {
    Sphere6Prob prob;
    ga::surrogate::BatchDiversityMode div_mode = ga::surrogate::BatchDiversityMode::prior_kernel;
    if (mode == "posterior_schur") div_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
    else if (mode == "none") div_mode = ga::surrogate::BatchDiversityMode::none;
    else if (mode != "prior_kernel") throw std::invalid_argument("unknown diversity mode: " + mode);

    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = 4;
    cfg.max_in_flight = std::min<std::size_t>(256, std::max<std::size_t>(B + 1, 8));
    cfg.init_samples = M;
    cfg.max_archive = std::min<std::size_t>(2048, std::max<std::size_t>(M, 64));
    cfg.candidates_per_step = std::max<std::size_t>(C, cfg.max_in_flight);
    cfg.diversity_mode = div_mode;
    cfg.refit_interval = 1000000;
    cfg.refit_on_improvement = false;

    const std::uint64_t opt_alloc_before = ga::alloc::current();
    ga::surrogate::BatchBayesOpt<const Sphere6Prob> opt(prob, seed, cfg);
    const std::uint64_t opt_alloc_count = ga::alloc::current() - opt_alloc_before;
    const std::size_t d_dim = 6;
    const std::size_t gp_cap = cfg.max_archive;
    const std::size_t schur_q = std::max(cfg.batch_size, cfg.max_in_flight);
    std::uint64_t est_buf_bytes =
        sizeof(double) * (cfg.candidates_per_step * d_dim + 2 * cfg.candidates_per_step +
                          cfg.max_in_flight * d_dim * 2 + cfg.init_samples * d_dim +
                          gp_cap * gp_cap + 2 * gp_cap * d_dim + 8 * gp_cap);
    if (div_mode == ga::surrogate::BatchDiversityMode::posterior_schur) {
        est_buf_bytes += sizeof(double) * (3 * cfg.candidates_per_step +
                                           cfg.candidates_per_step * gp_cap +
                                           cfg.candidates_per_step * schur_q +
                                           schur_q * schur_q +
                                           cfg.max_in_flight * (2 + gp_cap));
    }
    {
        ga::Budget bw(M + 1);
        opt.run(bw);
        while (opt.has_pending_internal()) {
            ga::Budget b1(1);
            opt.run(b1);
        }
    }
    std::vector<double> bx(B * 6, 0.0);
    std::vector<ga::surrogate::ProposalToken> bt(B);
    const std::size_t got_b = opt.ask_async_batch({bx.data(), bx.size()}, {bt.data(), bt.size()}, B);
    if (got_b != B) throw std::runtime_error("failed to populate B busy points");

    std::vector<std::vector<double>> busy_pts;
    busy_pts.reserve(B);
    for (std::size_t i = 0; i < B; ++i) busy_pts.emplace_back(bx.data() + i * 6, bx.data() + (i + 1) * 6);

    const auto pm0 = ga::surrogate::detail::BatchTestAccessor::phase_metrics(opt);
    const std::uint64_t bsu0 = opt.busy_schur_updates_completed;
    std::vector<double> lat_ms;
    lat_ms.reserve(reps);
    double div_sum = 0.0;
    double out6[6] = {};
    const std::uint64_t alloc0 = ga::alloc::current();
    for (std::size_t r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        const auto tok = opt.ask_async({out6, 6});
        const auto t1 = Clock::now();
        if (!tok.valid()) throw std::runtime_error("high_concurrency_cost unexpected invalid token");
        lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        div_sum += min_norm_dist_to_set(prob, out6, busy_pts);
        (void)opt.cancel(tok);
    }
    const std::uint64_t alloc1 = ga::alloc::current();
    const auto pm1 = ga::surrogate::detail::BatchTestAccessor::phase_metrics(opt);
    (void)opt.cancel_all_async();

    std::sort(lat_ms.begin(), lat_ms.end());
    const double med_ms = lat_ms[lat_ms.size() / 2];
    const double props_per_s = (med_ms > 0.0) ? (1000.0 / med_ms) : 0.0;

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"high_concurrency_cost\""
              << ",\"M\":" << M
              << ",\"B\":" << B
              << ",\"C\":" << C
              << ",\"mode\":\"" << mode << "\""
              << ",\"reps\":" << reps
              << ",\"seed\":" << seed
              << ",\"fitted_size\":" << opt.gp_fitted_size()
              << ",\"median_ask_ms\":" << med_ms
              << ",\"proposals_per_sec\":" << props_per_s
              << ",\"delta_busy_schur_completed\":" << (opt.busy_schur_updates_completed - bsu0)
              << ",\"delta_prior_pen_saturations\":" << (pm1.prior_pen_saturations - pm0.prior_pen_saturations)
              << ",\"mean_min_busy_norm_dist\":" << (div_sum / double(reps))
              << ",\"est_buffer_bytes\":" << est_buf_bytes
              << ",\"opt_alloc_count\":" << opt_alloc_count
              << ",\"loop_allocs\":" << (alloc1 - alloc0)
              << "}\n";
}

// ============================================================================
// Command 6: late_reply_stress (G04: cancelled + duplicate + post-1024-wrap + fp invariance)
// ============================================================================

void run_late_reply_stress(std::size_t q, std::size_t total_evals, std::size_t n_cancels, std::uint64_t seed) {
    Hartmann6Prob prob;
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.max_in_flight = q;
    cfg.init_samples = std::max<std::size_t>(8, 2 * q);
    cfg.candidates_per_step = 128;
    cfg.max_archive = 160;
    cfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
    ga::surrogate::BatchBayesOpt<const Hartmann6Prob> opt(prob, seed, cfg);

    // Pre-wrap phase: issue & immediately cancel 1,030 proposals to create genuinely evicted retired tokens (>1024 FIFO)
    std::vector<ga::surrogate::ProposalToken> wrapped_retired;
    {
        double tmp6[6] = {};
        for (int i = 0; i < 1030; ++i) {
            const auto tk = opt.ask_async({tmp6, 6});
            if (!tk.valid() || !opt.cancel(tk)) throw std::runtime_error("pre-wrap cancel failed");
            if (i < 4) wrapped_retired.push_back(tk);
        }
        for (auto const& tk : wrapped_retired) {
            if (opt.token_state(tk) != ga::surrogate::AsyncTokenState::retired) {
                throw std::runtime_error("expected post-1024-FIFO retired token");
            }
        }
    }
    const std::uint64_t prewrap_cancels = opt.async_cancellations;

    struct Work { ga::surrogate::ProposalToken tok; double x[6]; bool slow; };
    struct Done { ga::surrogate::ProposalToken tok; double score; };
    std::mutex mtx;
    std::condition_variable cv_w, cv_d;
    std::vector<Work> wq;
    std::vector<Done> dq;
    bool stop = false;
    std::vector<std::thread> workers;
    for (std::size_t w = 0; w < q; ++w) {
        workers.emplace_back([&]() {
            for (;;) {
                Work wi{};
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_w.wait(lk, [&]() { return stop || !wq.empty(); });
                    if (stop && wq.empty()) return;
                    wi = wq.back();
                    wq.pop_back();
                }
                sleep_precise_ms(wi.slow ? 4.0 : 0.3);
                const double sc = prob.evaluate({wi.x, 6});
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    dq.push_back(Done{wi.tok, sc});
                }
                cv_d.notify_one();
            }
        });
    }

    std::vector<ga::surrogate::ProposalToken> live_slow;
    std::vector<Done> completed_history;
    std::uint64_t issued_seq = 0;
    std::uint64_t strict_rejects = 0;
    std::uint64_t cancels_done = 0;
    std::uint64_t cancelled_stale = 0, duplicate_stale = 0, retired_wrap_stale = 0;
    std::uint64_t fp_checks = 0, fp_mismatches = 0;

    auto inject_stale_checked = [&](ga::surrogate::ProposalToken tok, double sc, ga::surrogate::AsyncTellStatus expected_st) {
        const std::uint64_t fp_before = ga::surrogate::detail::BatchTestAccessor::strict_state_fingerprint(opt);
        bool threw = false;
        try { opt.tell(tok, sc); } catch (std::invalid_argument const&) { threw = true; }
        if (threw) ++strict_rejects;
        const auto got_st = opt.try_tell(tok, sc);
        if (got_st != expected_st) throw std::runtime_error("unexpected stale try_tell status");
        const std::uint64_t fp_after = ga::surrogate::detail::BatchTestAccessor::strict_state_fingerprint(opt);
        ++fp_checks;
        if (fp_before != fp_after) ++fp_mismatches;
    };

    auto submit = [&]() {
        Work wi{};
        wi.slow = ((issued_seq++ % 3) == 0);
        wi.tok = opt.ask_async({wi.x, 6});
        if (!wi.tok.valid()) throw std::runtime_error("unexpected invalid token");
        if (wi.slow) live_slow.push_back(wi.tok);
        {
            std::lock_guard<std::mutex> lk(mtx);
            wq.push_back(wi);
        }
        cv_w.notify_one();
    };

    for (std::size_t i = 0; i < q; ++i) submit();
    while (opt.evaluations < total_evals) {
        Done dn{};
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_d.wait(lk, [&]() { return !dq.empty(); });
            dn = dq.back();
            dq.pop_back();
        }
        const auto st = opt.token_state(dn.tok);
        if (st == ga::surrogate::AsyncTokenState::cancelled) {
            inject_stale_checked(dn.tok, dn.score, ga::surrogate::AsyncTellStatus::cancelled);
            ++cancelled_stale;
        } else if (st == ga::surrogate::AsyncTokenState::completed) {
            inject_stale_checked(dn.tok, dn.score, ga::surrogate::AsyncTellStatus::already_completed);
            ++duplicate_stale;
        } else {
            const auto ts = opt.try_tell(dn.tok, dn.score);
            if (ts != ga::surrogate::AsyncTellStatus::accepted) throw std::runtime_error("expected accepted");
            completed_history.push_back(dn);
            // Periodically replay a duplicate completed reply AND a post-1024-wrap retired reply with fingerprint checks!
            if (duplicate_stale < 6 && completed_history.size() >= 2) {
                const auto& dup = completed_history[completed_history.size() - 2];
                inject_stale_checked(dup.tok, dup.score - 50.0, ga::surrogate::AsyncTellStatus::already_completed);
                ++duplicate_stale;
            }
            if (retired_wrap_stale < wrapped_retired.size()) {
                inject_stale_checked(wrapped_retired[retired_wrap_stale], -999.0, ga::surrogate::AsyncTellStatus::retired);
                ++retired_wrap_stale;
            }
        }
        while (cancels_done < n_cancels && !live_slow.empty()) {
            const auto cand = live_slow.back();
            live_slow.pop_back();
            if (opt.is_token_active(cand) && opt.cancel(cand)) {
                ++cancels_done;
                break;
            }
        }
        while (opt.async_available_slots() > 0 && opt.evaluations + opt.async_in_flight() < total_evals) {
            submit();
        }
    }
    const std::size_t tail_cancelled = opt.cancel_all_async();
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
    }
    cv_w.notify_all();
    for (auto& t : workers) t.join();
    for (auto const& dn : dq) {
        inject_stale_checked(dn.tok, dn.score, ga::surrogate::AsyncTellStatus::cancelled);
        ++cancelled_stale;
    }

    const std::uint64_t stale_total = cancelled_stale + duplicate_stale + retired_wrap_stale;
    std::cout << std::setprecision(17)
              << "{\"cmd\":\"late_reply_stress\""
              << ",\"q\":" << q
              << ",\"total_evals\":" << total_evals
              << ",\"target_cancels\":" << n_cancels
              << ",\"seed\":" << seed
              << ",\"evaluations\":" << opt.evaluations
              << ",\"prewrap_cancels\":" << prewrap_cancels
              << ",\"async_proposals_issued\":" << opt.async_proposals_issued
              << ",\"async_completions\":" << opt.async_completions
              << ",\"async_cancellations\":" << opt.async_cancellations
              << ",\"midrun_cancels\":" << cancels_done
              << ",\"tail_cancels\":" << tail_cancelled
              << ",\"cancelled_stale\":" << cancelled_stale
              << ",\"duplicate_stale\":" << duplicate_stale
              << ",\"retired_wrap_stale\":" << retired_wrap_stale
              << ",\"stale_replies_injected\":" << stale_total
              << ",\"strict_tell_rejects\":" << strict_rejects
              << ",\"async_stale_ignored\":" << opt.async_stale_ignored
              << ",\"fp_checks\":" << fp_checks
              << ",\"fp_mismatches\":" << fp_mismatches
              << ",\"async_in_flight_end\":" << opt.async_in_flight()
              << ",\"best_score\":" << opt.best_score()
              << ",\"best_x\":" << fmt_vec(opt.best())
              << "}\n";
}

#endif // V80B_OPT

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "usage: qual <pool_slice|bimodal_wallclock|discrete_async|timed_busy_cancel|high_concurrency_cost|late_reply_stress|v8_0b_nonregression> ...\n";
            return 2;
        }
        const std::string cmd = argv[1];
        if (cmd == "pool_slice") {
            if (argc != 11) return 2;
            const std::string bench = argv[2];
            const std::size_t q = std::stoull(argv[3]);
            const std::size_t threads = std::stoull(argv[4]);
            const std::size_t threads_b = std::stoull(argv[5]);
            const std::size_t slice_work = std::stoull(argv[6]);
            const std::size_t total_evals = std::stoull(argv[7]);
            const int delay_us = std::stoi(argv[8]);
            const std::uint64_t seed = std::stoull(argv[9]);
            const int persist = std::stoi(argv[10]);
            if (bench == "hartmann6") {
                Hartmann6Prob p{delay_us};
                run_pool_slice_impl(bench, p, q, threads, threads_b, slice_work, total_evals, delay_us, seed, persist);
            } else if (bench == "ackley10") {
                Ackley10Prob p{delay_us};
                run_pool_slice_impl(bench, p, q, threads, threads_b, slice_work, total_evals, delay_us, seed, persist);
            } else {
                return 2;
            }
            return 0;
        }
        if (cmd == "v8_0b_nonregression") {
            if (argc != 4) return 2;
            run_nonregression(argv[2], std::stoull(argv[3]));
            return 0;
        }
#ifdef V80B_OPT
        if (cmd == "bimodal_wallclock") {
            if (argc != 10) return 2;
            const std::string bench = argv[2];
            const std::size_t q = std::stoull(argv[3]);
            const std::string mode = argv[4];
            const double budget_ms = std::stod(argv[5]);
            const std::string profile = argv[6];
            const int timed_ask = std::stoi(argv[7]);
            const double inject_delay_ms = std::stod(argv[8]);
            const std::uint64_t seed = std::stoull(argv[9]);
            if (bench == "hartmann6") {
                Hartmann6Prob p{0};
                run_bimodal_wallclock_impl(bench, p, q, mode, budget_ms, profile, timed_ask, inject_delay_ms, seed);
            } else if (bench == "ackley10") {
                Ackley10Prob p{0};
                run_bimodal_wallclock_impl(bench, p, q, mode, budget_ms, profile, timed_ask, inject_delay_ms, seed);
            } else {
                return 2;
            }
            return 0;
        }
        if (cmd == "discrete_async") {
            if (argc != 10) return 2;
            const std::string bench = argv[2];
            const std::size_t q = std::stoull(argv[3]);
            const std::string mode = argv[4];
            const std::size_t total_evals = std::stoull(argv[5]);
            const std::size_t init_samples = std::stoull(argv[6]);
            const double fast_ms = std::stod(argv[7]);
            const double slow_ms = std::stod(argv[8]);
            const std::uint64_t seed = std::stoull(argv[9]);
            if (bench == "hartmann6") {
                Hartmann6Prob p{0};
                run_discrete_async_impl(bench, p, q, mode, total_evals, init_samples, fast_ms, slow_ms, seed);
            } else if (bench == "ackley10") {
                Ackley10Prob p{0};
                run_discrete_async_impl(bench, p, q, mode, total_evals, init_samples, fast_ms, slow_ms, seed);
            } else if (bench == "rosenbrock10") {
                Rosenbrock10Prob p{0};
                run_discrete_async_impl(bench, p, q, mode, total_evals, init_samples, fast_ms, slow_ms, seed);
            } else {
                return 2;
            }
            return 0;
        }
        if (cmd == "timed_busy_cancel") {
            if (argc != 8) return 2;
            run_timed_busy_cancel(std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]),
                                  argv[5], std::stod(argv[6]), std::stoull(argv[7]));
            return 0;
        }
        if (cmd == "high_concurrency_cost") {
            if (argc != 8) return 2;
            run_high_concurrency_cost(std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]),
                                      argv[5], std::stoull(argv[6]), std::stoull(argv[7]));
            return 0;
        }
        if (cmd == "late_reply_stress") {
            if (argc != 6) return 2;
            run_late_reply_stress(std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]));
            return 0;
        }
#endif
        std::cerr << "unsupported cmd: " << cmd << "\n";
        return 2;
    } catch (std::exception const& e) {
        std::cerr << "qual error: " << e.what() << "\n";
        return 1;
    }
}
