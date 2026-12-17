// Complete, self-contained V8.0b Asynchronous Token Ask/Tell Coordinator Example (I01).
//
// Demonstrates:
//   1. Creating BatchBayesOpt with posterior_schur busy-point conditioning.
//   2. Proposing candidates via ask_async_batch() and ask_async() (with cooperative Budget).
//   3. Copying coordinates into job-owned memory BEFORE dispatching to external workers
//      (never holding borrowed active_token_coords() views across worker threads).
//   4. Parallel external worker execution decoupled from libga's internal BatchWorkerPool,
//      guarded by an exception-safe RAII WorkerPoolGuard (zero joinable-thread leaks).
//   5. Returning (ProposalToken, score) to the single coordinator thread.
//   6. Resilient ingestion via try_tell().
//   7. Mid-flight cancellation via cancel() (note: token cancellation does NOT preempt a
//      running external worker thread, so physical worker load can briefly exceed
//      async_in_flight() if a cancelled slot is immediately refilled).
//   8. Safe late-reply ignoring (AsyncTellStatus::cancelled) with zero archive corruption.
//   9. Deadlock-free refill recovery after timed ask_async() aborts, plus clean drain & shutdown.
//
// Scope note (R2-E02): libga does NOT bundle a general-purpose production or distributed
// asynchronous scheduler; the internal persistent BatchWorkerPool (used by run_parallel())
// and the external asynchronous ProposalToken protocol shown here are independent,
// orthogonal features. The demonstration objective `Quadratic4D::evaluate()` below is
// `noexcept`; production coordinators calling throwing user objectives should catch and
// propagate worker exceptions (e.g. via std::exception_ptr) and cancel the corresponding token.

#include "ga/batch.hpp"
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

namespace {

struct Quadratic4D {
    std::size_t size() const noexcept { return 4; }
    double lower(std::size_t) const noexcept { return 0.0; }
    double upper(std::size_t) const noexcept { return 1.0; }
    double evaluate(ga::View<const double> x) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            const double target = 0.25 + 0.15 * double(i);
            const double d = x[i] - target;
            s += d * d;
        }
        return s;
    }
};

struct Job {
    ga::surrogate::ProposalToken token{};
    std::vector<double> x; // Job-owned copy of coordinates (never a borrowed view!)
    bool slow = false;
};

struct Completion {
    ga::surrogate::ProposalToken token{};
    double score = 0.0;
};

// RAII teardown guard: guarantees every started worker is signalled and joined even on early error return or exception.
struct WorkerPoolGuard {
    std::mutex& mtx;
    std::condition_variable& cv_work;
    std::condition_variable& cv_slow;
    bool& release_slow;
    bool& stop;
    std::vector<std::thread>& workers;
    bool joined = false;

    void join_all() noexcept {
        if (joined) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            release_slow = true;
            stop = true;
        }
        cv_slow.notify_all();
        cv_work.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        joined = true;
    }
    ~WorkerPoolGuard() { join_all(); }
};

} // namespace

int main() {
    Quadratic4D prob;
    ga::surrogate::BatchBayesOptConfig cfg;
    cfg.batch_size = 4;
    cfg.max_in_flight = 4;
    cfg.init_samples = 8;
    cfg.candidates_per_step = 64;
    cfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;

    // 1. Create optimizer (single-threaded on coordinator side; non-copyable/non-movable).
    ga::surrogate::BatchBayesOpt<const Quadratic4D> opt(prob, /*seed=*/42, cfg);

    std::mutex mtx;
    std::condition_variable cv_work, cv_done, cv_slow_started;
    std::vector<Job> work_q;
    std::vector<Completion> done_q;
    bool stop = false;
    bool slow_entered = false;
    bool release_slow = false;

    const std::size_t num_workers = 4;
    std::vector<std::thread> workers;
    workers.reserve(num_workers);
    WorkerPoolGuard pool_guard{mtx, cv_work, cv_slow_started, release_slow, stop, workers};

    // 4. Launch external worker pool (independent of BatchBayesOpt's internal BatchWorkerPool).
    for (std::size_t w = 0; w < num_workers; ++w) {
        workers.emplace_back([&]() {
            for (;;) {
                Job jb;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv_work.wait(lk, [&]() { return stop || !work_q.empty(); });
                    if (stop && work_q.empty()) return;
                    jb = std::move(work_q.back());
                    work_q.pop_back();
                }
                if (jb.slow) {
                    std::unique_lock<std::mutex> lk(mtx);
                    slow_entered = true;
                    cv_slow_started.notify_all();
                    cv_slow_started.wait(lk, [&]() { return release_slow || stop; });
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                const double score = prob.evaluate({jb.x.data(), jb.x.size()});
                // 5. Return (ProposalToken, score) to the single coordinator thread.
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    done_q.push_back(Completion{jb.token, score});
                }
                cv_done.notify_one();
            }
        });
    }

    // 2 & 3. Initial batch via ask_async_batch(), copying coordinates into job-owned storage.
    std::vector<double> init_x(4 * prob.size(), 0.0);
    std::vector<ga::surrogate::ProposalToken> init_toks(4);
    const std::size_t got = opt.ask_async_batch({init_x.data(), init_x.size()}, {init_toks.data(), init_toks.size()}, 4);
    if (got != 4) return 1;

    const ga::surrogate::ProposalToken slow_tok = init_toks[0];
    {
        std::lock_guard<std::mutex> lk(mtx);
        for (std::size_t i = 0; i < got; ++i) {
            Job jb;
            jb.token = init_toks[i];
            jb.slow = (i == 0);
            jb.x.assign(init_x.data() + i * prob.size(), init_x.data() + (i + 1) * prob.size());
            work_q.push_back(std::move(jb));
        }
    }
    cv_work.notify_all();

    // Wait until a worker has actually started the slow job, then continue feeding fast jobs.
    {
        std::unique_lock<std::mutex> lk(mtx);
        cv_slow_started.wait(lk, [&]() { return slow_entered; });
    }

    const std::size_t target_evals = 20;
    bool cancelled_slow = false;
    std::vector<double> x_buf(prob.size(), 0.0);
    std::size_t pending_jobs = got; // Total jobs dispatched to workers and not yet popped from done_q

    auto enqueue_one = [&](bool use_timed_budget) -> bool {
        ga::surrogate::ProposalToken tok{};
        if (use_timed_budget) {
            ga::Budget ask_budget(ga::Budget::Clock::now(), 0.05); // 50 ms cooperative ask budget
            tok = opt.ask_async({x_buf.data(), x_buf.size()}, &ask_budget);
        } else {
            tok = opt.ask_async({x_buf.data(), x_buf.size()});
        }
        if (!tok.valid()) return false;
        Job jb;
        jb.token = tok;
        jb.x = x_buf; // Copy into job-owned memory BEFORE enqueueing!
        {
            std::lock_guard<std::mutex> lk(mtx);
            work_q.push_back(std::move(jb));
        }
        ++pending_jobs;
        cv_work.notify_one();
        return true;
    };

    while (opt.evaluations < target_evals) {
        // Deadlock guard: never block on cv_done when zero worker jobs are outstanding (e.g., after a timed ask abort).
        if (pending_jobs == 0) {
            if (opt.async_available_slots() == 0 || !enqueue_one(/*use_timed_budget=*/false)) {
                break; // Orderly exit if no new proposal can be produced
            }
        }
        Completion comp{};
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return !done_q.empty(); });
            comp = done_q.back();
            done_q.pop_back();
        }
        --pending_jobs;

        // 6 & 8. Resilient coordinator ingestion: accepts active tokens, safely ignores cancelled/stale replies.
        const auto st = opt.try_tell(comp.token, comp.score);
        if (st != ga::surrogate::AsyncTellStatus::accepted &&
            st != ga::surrogate::AsyncTellStatus::cancelled) {
            return 2;
        }

        // 7. Mid-flight cancellation of the stalled slow token (worker keeps running until it finishes;
        //    its late reply will arrive later and be ignored cleanly as AsyncTellStatus::cancelled).
        if (!cancelled_slow && opt.evaluations >= 6) {
            if (!opt.cancel(slow_tok)) return 3;
            cancelled_slow = true;
            {
                std::lock_guard<std::mutex> lk(mtx);
                release_slow = true;
            }
            cv_slow_started.notify_all();
        }

        // Refill free slots using cooperative timed Budget on ask_async() (falling back to untimed if all jobs drained).
        while (opt.async_available_slots() > 0 && opt.evaluations + opt.async_in_flight() < target_evals) {
            if (!enqueue_one(/*use_timed_budget=*/true)) {
                if (pending_jobs == 0) (void)enqueue_one(/*use_timed_budget=*/false);
                break;
            }
        }
    }

    // 9. Clean drain & shutdown: cancel any remaining in-flight tokens, join workers, drain lingering replies.
    (void)opt.cancel_all_async();
    pool_guard.join_all();

    for (auto const& comp : done_q) {
        const auto st = opt.try_tell(comp.token, comp.score);
        if (st != ga::surrogate::AsyncTellStatus::cancelled &&
            st != ga::surrogate::AsyncTellStatus::already_completed) {
            return 4;
        }
    }

    if (opt.evaluations != target_evals || opt.async_in_flight() != 0 || opt.async_stale_ignored < 1) {
        return 5;
    }
    std::cout << "async_coordinator OK: evals=" << opt.evaluations
              << " best_score=" << opt.best_score()
              << " cancelled=" << opt.async_cancellations
              << " stale_ignored=" << opt.async_stale_ignored
              << " busy_schur=" << opt.busy_schur_updates_completed << "\n";
    return 0;
}
