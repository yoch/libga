// V8.0b Paired A/B Qualification Harness:
// Compiles against BOTH pinned V8.0a baseline (-DV80B_BASELINE) and V8.0b (-DV80B_OPT).
// Measures:
//   1) pool_slice: persistent vs ephemeral BatchWorkerPool across sliced run_parallel() calls (zero-alloc + bit-exact parity).
//   2) bimodal_wallclock: real multi-threaded W-worker bimodal latency (1 ms vs 20 ms) sync barrier vs async token Ask/Tell.
//   3) discrete_async: zero-jitter discrete-event bimodal simulation (20 seeds) for equal-eval quality, makespan & diversity ablation.
//   4) timed_busy_cancel: warm-screening timed ask_async cancellation reactivity across M and busy count B.
//   5) late_reply_stress: real multi-threaded cancellation + late-reply injection verifying zero archive corruption.

#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "ga/batch.hpp"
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

// ============================================================================
// Deterministic Continuous Benchmarks (matching V8.0a pure-Python evaluators)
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
// Command 1: pool_slice (compiles on BOTH V80B_BASELINE and V80B_OPT)
// ============================================================================

template<class Prob>
void run_pool_slice_impl(const std::string& bench, Prob const& prob, std::size_t q, std::size_t threads,
                         std::size_t slice_work, std::size_t total_evals, int delay_us,
                         std::uint64_t seed, int persist) {
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.init_samples = std::max<std::size_t>(8, 2 * q);
    cfg.candidates_per_step = 128;
    cfg.max_archive = 128;
    cfg.diversity_mode = ga::surrogate::BatchDiversityMode::prior_kernel;
    cfg.ard_refit_interval = 16;
#ifdef V80B_OPT
    cfg.persistent_worker_pool = (persist != 0);
#else
    (void)persist;
#endif

    const auto t_build0 = Clock::now();
    ga::surrogate::BatchBayesOpt<const Prob> opt(prob, seed, cfg);
    const auto t_build1 = Clock::now();

    std::size_t slices = 0;
    std::uint64_t post_warmup_allocs = 0;
    const auto t_search0 = Clock::now();
    std::size_t done = 0;
    while (done < total_evals) {
        const std::size_t step = std::min(slice_work, total_evals - done);
        const std::uint64_t a_before = ga::alloc::current();
        ga::Budget b(step);
        opt.run_parallel(b, threads);
        const std::uint64_t a_after = ga::alloc::current();
        if (slices >= 1) post_warmup_allocs += (a_after - a_before);
        done += step;
        ++slices;
    }
    const auto t_search1 = Clock::now();

    const double build_ms = std::chrono::duration<double, std::milli>(t_build1 - t_build0).count();
    const double search_ms = std::chrono::duration<double, std::milli>(t_search1 - t_search0).count();

#ifdef V80B_OPT
    const std::uint64_t spawns = opt.pool_spawns;
    const std::uint64_t reuses = opt.pool_reuses;
    opt.shutdown_pool();
#else
    const std::uint64_t spawns = (threads > 1 && q > 1) ? std::uint64_t(slices) : 0;
    const std::uint64_t reuses = 0;
#endif

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"pool_slice\""
              << ",\"bench\":\"" << bench << "\""
              << ",\"q\":" << q
              << ",\"threads\":" << threads
              << ",\"slice_work\":" << slice_work
              << ",\"total_evals\":" << total_evals
              << ",\"delay_us\":" << delay_us
              << ",\"seed\":" << seed
              << ",\"persist\":" << persist
              << ",\"slices\":" << slices
              << ",\"build_ms\":" << build_ms
              << ",\"search_ms\":" << search_ms
              << ",\"pool_spawns\":" << spawns
              << ",\"pool_reuses\":" << reuses
              << ",\"post_warmup_allocs\":" << post_warmup_allocs
              << ",\"evaluations\":" << opt.evaluations
              << ",\"eval_attempts\":" << opt.eval_attempts
              << ",\"surrogate_queries\":" << opt.surrogate_queries
              << ",\"best_score\":" << opt.best_score()
              << ",\"best_x\":" << fmt_vec(opt.best())
              << "}\n";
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

// ============================================================================
// Command 2: bimodal_wallclock (real multi-threaded W-worker bimodal latency)
// ============================================================================

template<class Prob>
void run_bimodal_wallclock_impl(const std::string& bench, Prob const& prob, std::size_t q,
                                const std::string& mode, double budget_ms,
                                double fast_ms, double slow_ms, std::uint64_t seed) {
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
        std::vector<double> x;
    };
    struct Done {
        std::uint64_t seq = 0;
        ga::surrogate::ProposalToken tok{};
        std::size_t sync_slot = 0;
        double score = 0.0;
        double busy_ms = 0.0;
        Clock::time_point start_tp{};
        Clock::time_point finish_tp{};
        std::vector<double> x;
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
                dn.score = sc;
                dn.busy_ms = std::chrono::duration<double, std::milli>(wt1 - wt0).count();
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

    std::uint64_t seq_counter = 0;
    std::uint64_t dispatched_after = 0;
    std::uint64_t started_before = 0, started_after = 0;
    std::uint64_t completed_before = 0, completed_after = 0;
    double worker_busy_ms_sum = 0.0;
    bool has_adm = false;
    double adm_best_score = std::numeric_limits<double>::infinity();
    std::vector<double> adm_best_x(d, 0.0);

    double div_dist_sum = 0.0;
    std::uint64_t div_dist_cnt = 0;

    auto record_completion = [&](Done const& dn) {
        worker_busy_ms_sum += dn.busy_ms;
        if (dn.start_tp <= deadline) ++started_before;
        else ++started_after;
        if (dn.finish_tp <= deadline) {
            ++completed_before;
            if (!has_adm || dn.score < adm_best_score) {
                has_adm = true;
                adm_best_score = dn.score;
                adm_best_x = dn.x;
            }
        } else {
            ++completed_after;
        }
    };

    if (!is_async) {
        // Synchronous barrier protocol: ask(q) -> dispatch q workers -> wait for ALL q -> tell_batch(q)
        std::vector<double> bx(q * d, 0.0);
        std::vector<double> bsc(q, 0.0);
        while (Clock::now() < deadline) {
            const std::size_t got = opt.ask({bx.data(), bx.size()}, q);
            if (got == 0) break;
            const auto dispatch_tp = Clock::now();
            if (dispatch_tp >= deadline) {
                opt.cancel_ask();
                break;
            }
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
            {
                std::lock_guard<std::mutex> lk(mtx);
                for (std::size_t i = 0; i < got; ++i) {
                    Job jb;
                    jb.seq = seq_counter++;
                    jb.sync_slot = i;
                    jb.delay_ms = ((jb.seq & 3) == 0) ? slow_ms : fast_ms;
                    jb.x.resize(d);
                    for (std::size_t j = 0; j < d; ++j) jb.x[j] = bx[i * d + j];
                    work_q.push_back(std::move(jb));
                    if (dispatch_tp >= deadline) ++dispatched_after;
                }
            }
            cv_work.notify_all();

            std::size_t rec = 0;
            while (rec < got) {
                Done dn;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_done.wait(lk, [&]() { return !done_q.empty(); });
                    dn = std::move(done_q.back());
                    done_q.pop_back();
                }
                bsc[dn.sync_slot] = dn.score;
                record_completion(dn);
                ++rec;
            }
            opt.tell_batch({bx.data(), got * d}, {bsc.data(), got}, got);
        }
    } else {
        // Asynchronous token protocol: keep all W workers continuously fed via ask_async() + tell(tok, score)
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
                const auto tok = opt.ask_async({x1.data(), d});
                if (!tok.valid()) break;
                const auto dispatch_tp = Clock::now();
                if (dispatch_tp >= deadline) {
                    opt.cancel(tok);
                    break;
                }
                if (post_lhs && !busy_pts.empty()) {
                    div_dist_sum += min_norm_dist_to_set(prob, x1.data(), busy_pts);
                    ++div_dist_cnt;
                }
                active_toks.push_back(tok);
                Job jb;
                jb.seq = seq_counter++;
                jb.tok = tok;
                jb.delay_ms = ((jb.seq & 3) == 0) ? slow_ms : fast_ms;
                jb.x = x1;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    work_q.push_back(std::move(jb));
                    if (dispatch_tp >= deadline) ++dispatched_after;
                }
                cv_work.notify_one();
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
            record_completion(dn);
            opt.tell(dn.tok, dn.score);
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

    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double util = (wall_ms > 0.0) ? (worker_busy_ms_sum / (double(W) * wall_ms)) : 0.0;
    const double mean_div = (div_dist_cnt > 0) ? (div_dist_sum / double(div_dist_cnt)) : 0.0;

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"bimodal_wallclock\""
              << ",\"bench\":\"" << bench << "\""
              << ",\"q\":" << q
              << ",\"mode\":\"" << mode << "\""
              << ",\"budget_ms\":" << budget_ms
              << ",\"fast_ms\":" << fast_ms
              << ",\"slow_ms\":" << slow_ms
              << ",\"seed\":" << seed
              << ",\"wall_ms\":" << wall_ms
              << ",\"worker_busy_ms_sum\":" << worker_busy_ms_sum
              << ",\"worker_utilization\":" << util
              << ",\"dispatched_after_deadline\":" << dispatched_after
              << ",\"started_before_deadline\":" << started_before
              << ",\"started_after_deadline\":" << started_after
              << ",\"completed_before_deadline\":" << completed_before
              << ",\"completed_after_deadline\":" << completed_after
              << ",\"total_completed\":" << (completed_before + completed_after)
              << ",\"evaluations\":" << opt.evaluations
              << ",\"async_busy_conditionings\":" << opt.async_busy_conditionings
              << ",\"busy_schur_updates_completed\":" << opt.busy_schur_updates_completed
              << ",\"mean_min_busy_norm_dist\":" << mean_div
              << ",\"has_admissible\":" << (has_adm ? "true" : "false");
    if (has_adm) {
        std::cout << ",\"admissible_score\":" << adm_best_score
                  << ",\"admissible_x\":" << fmt_vec_std(adm_best_x);
    } else {
        std::cout << ",\"admissible_score\":null";
    }
    std::cout << ",\"final_score\":" << opt.best_score()
              << ",\"final_x\":" << fmt_vec(opt.best())
              << "}\n";
}

// ============================================================================
// Command 3: discrete_async (zero-jitter deterministic discrete-event bimodal simulator)
// ============================================================================

template<class Prob>
void run_discrete_async_impl(const std::string& bench, Prob const& prob, std::size_t q,
                             const std::string& mode, std::size_t total_evals,
                             double fast_ms, double slow_ms, std::uint64_t seed) {
    bool is_async = false;
    const auto div_mode = parse_mode_div(mode, is_async);
    const std::size_t d = prob.size();

    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = q;
    cfg.max_in_flight = q;
    cfg.init_samples = std::max<std::size_t>(8, 2 * q);
    cfg.candidates_per_step = 128;
    cfg.max_archive = 160;
    cfg.diversity_mode = div_mode;
    cfg.ard_refit_interval = 16;
    ga::surrogate::BatchBayesOpt<const Prob> opt(prob, seed, cfg);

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
              << ",\"fast_ms\":" << fast_ms
              << ",\"slow_ms\":" << slow_ms
              << ",\"seed\":" << seed
              << ",\"evaluations\":" << opt.evaluations
              << ",\"sim_makespan_ms\":" << sim_clock_ms
              << ",\"sim_worker_busy_ms_sum\":" << worker_busy_sum_ms
              << ",\"sim_worker_utilization\":" << util
              << ",\"async_busy_conditionings\":" << opt.async_busy_conditionings
              << ",\"busy_schur_updates_completed\":" << opt.busy_schur_updates_completed
              << ",\"mean_min_busy_norm_dist\":" << mean_div
              << ",\"best_score\":" << opt.best_score()
              << ",\"best_x\":" << fmt_vec(opt.best())
              << "}\n";
}

// ============================================================================
// Command 4: timed_busy_cancel (warm-screening timed ask_async with B busy points)
// ============================================================================

void run_timed_busy_cancel(std::size_t M, std::size_t B, const std::string& mode, double budget_ms, std::uint64_t seed) {
    Sphere6Prob prob;
    const auto div_mode = (mode == "posterior_schur") ? ga::surrogate::BatchDiversityMode::posterior_schur
                                                      : ga::surrogate::BatchDiversityMode::prior_kernel;
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = 4;
    cfg.max_in_flight = std::max<std::size_t>(B + 4, 8);
    cfg.init_samples = M;
    cfg.max_archive = M + 32;
    cfg.candidates_per_step = 256;
    cfg.diversity_mode = div_mode;
    cfg.refit_interval = 1000000;
    cfg.refit_on_improvement = false;
    ga::surrogate::BatchBayesOpt<const Sphere6Prob> opt(prob, seed, cfg);
    {
        ga::Budget bw(M + 4);
        opt.run(bw);
    }
    std::vector<double> bx(B * 6, 0.0);
    std::vector<ga::surrogate::ProposalToken> bt(B);
    const std::size_t got_b = opt.ask_async_batch({bx.data(), bx.size()}, {bt.data(), bt.size()}, B);
    if (got_b != B) throw std::runtime_error("failed to populate B busy points");

    const std::uint64_t fits0 = opt.gp_fit_attempts;
    const std::uint64_t ts0 = opt.tiles_started, tc0 = opt.tiles_completed, tcan0 = opt.tiles_cancelled;
    const std::uint64_t scc0 = opt.schur_conditioning_cancellations;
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
    if (produced) (void)opt.cancel(tok);
    (void)opt.cancel_all_async();

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"timed_busy_cancel\""
              << ",\"M\":" << M
              << ",\"B\":" << B
              << ",\"mode\":\"" << mode << "\""
              << ",\"budget_ms\":" << budget_ms
              << ",\"seed\":" << seed
              << ",\"fitted_size\":" << opt.gp_fitted_size()
              << ",\"delta_gp_fit_attempts\":" << (opt.gp_fit_attempts - fits0)
              << ",\"delta_tiles_started\":" << (opt.tiles_started - ts0)
              << ",\"delta_tiles_completed\":" << (opt.tiles_completed - tc0)
              << ",\"delta_tiles_cancelled\":" << (opt.tiles_cancelled - tcan0)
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
// Command 5: late_reply_stress (multi-threaded cancel + late-reply isolation)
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
    std::uint64_t issued_seq = 0;
    std::uint64_t strict_rejects = 0;
    std::uint64_t cancels_done = 0;
    std::uint64_t stale_injected = 0;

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
        if (st == ga::surrogate::AsyncTokenState::cancelled || st == ga::surrogate::AsyncTokenState::completed) {
            // Prove strict tell() throws without mutating state AND try_tell() ignores cleanly!
            bool threw = false;
            try { opt.tell(dn.tok, dn.score); } catch (std::invalid_argument const&) { threw = true; }
            if (threw) ++strict_rejects;
            ++stale_injected;
            (void)opt.try_tell(dn.tok, dn.score);
        } else {
            const auto ts = opt.try_tell(dn.tok, dn.score);
            if (ts != ga::surrogate::AsyncTellStatus::accepted) throw std::runtime_error("expected accepted");
        }
        // Deterministically cancel slow in-flight tokens so their replies arrive late while replacement runs!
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
        bool threw = false;
        try { opt.tell(dn.tok, dn.score); } catch (std::invalid_argument const&) { threw = true; }
        if (threw) ++strict_rejects;
        ++stale_injected;
        (void)opt.try_tell(dn.tok, dn.score);
    }

    std::cout << std::setprecision(17)
              << "{\"cmd\":\"late_reply_stress\""
              << ",\"q\":" << q
              << ",\"total_evals\":" << total_evals
              << ",\"target_cancels\":" << n_cancels
              << ",\"seed\":" << seed
              << ",\"evaluations\":" << opt.evaluations
              << ",\"async_proposals_issued\":" << opt.async_proposals_issued
              << ",\"async_completions\":" << opt.async_completions
              << ",\"async_cancellations\":" << opt.async_cancellations
              << ",\"midrun_cancels\":" << cancels_done
              << ",\"tail_cancels\":" << tail_cancelled
              << ",\"stale_replies_injected\":" << stale_injected
              << ",\"strict_tell_rejects\":" << strict_rejects
              << ",\"async_stale_ignored\":" << opt.async_stale_ignored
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
            std::cerr << "usage: qual <pool_slice|bimodal_wallclock|discrete_async|timed_busy_cancel|late_reply_stress> ...\n";
            return 2;
        }
        const std::string cmd = argv[1];
        if (cmd == "pool_slice") {
            if (argc != 10) return 2;
            const std::string bench = argv[2];
            const std::size_t q = std::stoull(argv[3]);
            const std::size_t threads = std::stoull(argv[4]);
            const std::size_t slice_work = std::stoull(argv[5]);
            const std::size_t total_evals = std::stoull(argv[6]);
            const int delay_us = std::stoi(argv[7]);
            const std::uint64_t seed = std::stoull(argv[8]);
            const int persist = std::stoi(argv[9]);
            if (bench == "hartmann6") {
                Hartmann6Prob p{delay_us};
                run_pool_slice_impl(bench, p, q, threads, slice_work, total_evals, delay_us, seed, persist);
            } else if (bench == "ackley10") {
                Ackley10Prob p{delay_us};
                run_pool_slice_impl(bench, p, q, threads, slice_work, total_evals, delay_us, seed, persist);
            } else {
                return 2;
            }
            return 0;
        }
#ifdef V80B_OPT
        if (cmd == "bimodal_wallclock") {
            if (argc != 9) return 2;
            const std::string bench = argv[2];
            const std::size_t q = std::stoull(argv[3]);
            const std::string mode = argv[4];
            const double budget_ms = std::stod(argv[5]);
            const double fast_ms = std::stod(argv[6]);
            const double slow_ms = std::stod(argv[7]);
            const std::uint64_t seed = std::stoull(argv[8]);
            if (bench == "hartmann6") {
                Hartmann6Prob p{0};
                run_bimodal_wallclock_impl(bench, p, q, mode, budget_ms, fast_ms, slow_ms, seed);
            } else if (bench == "ackley10") {
                Ackley10Prob p{0};
                run_bimodal_wallclock_impl(bench, p, q, mode, budget_ms, fast_ms, slow_ms, seed);
            } else {
                return 2;
            }
            return 0;
        }
        if (cmd == "discrete_async") {
            if (argc != 9) return 2;
            const std::string bench = argv[2];
            const std::size_t q = std::stoull(argv[3]);
            const std::string mode = argv[4];
            const std::size_t total_evals = std::stoull(argv[5]);
            const double fast_ms = std::stod(argv[6]);
            const double slow_ms = std::stod(argv[7]);
            const std::uint64_t seed = std::stoull(argv[8]);
            if (bench == "hartmann6") {
                Hartmann6Prob p{0};
                run_discrete_async_impl(bench, p, q, mode, total_evals, fast_ms, slow_ms, seed);
            } else if (bench == "ackley10") {
                Ackley10Prob p{0};
                run_discrete_async_impl(bench, p, q, mode, total_evals, fast_ms, slow_ms, seed);
            } else if (bench == "rosenbrock10") {
                Rosenbrock10Prob p{0};
                run_discrete_async_impl(bench, p, q, mode, total_evals, fast_ms, slow_ms, seed);
            } else {
                return 2;
            }
            return 0;
        }
        if (cmd == "timed_busy_cancel") {
            if (argc != 7) return 2;
            run_timed_busy_cancel(std::stoull(argv[2]), std::stoull(argv[3]), argv[4], std::stod(argv[5]), std::stoull(argv[6]));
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
