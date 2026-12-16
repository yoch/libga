#pragma once
#include "ga/surrogate.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ga::surrogate {

struct BatchBayesOptConfig {
    std::size_t batch_size = 4;         // Number of parallel candidates proposed per batch (q >= 1)
    std::size_t init_samples = 0;       // 0 => auto clamp(2 * dim + 2, 8, 40)
    std::size_t candidates_per_step = 256;
    std::size_t max_archive = 112;
    double init_trust_radius = 0.35;
    double min_trust_radius = 0.015;
    double max_trust_radius = 0.80;
    std::size_t refit_interval = 1;     // Refit GP whenever >= refit_interval new samples arrived since last fit
    bool refit_on_improvement = true;
};

// Parallel q-Batch Trust-Region Bayesian Optimizer (TuRBO-q) with Exact Schur-Complement Variance Deflation:
// - Exposes both an Ask/Tell API (for external clusters/MPI/GPUs) and built-in run() / run_parallel(budget, threads).
// - Slot 0 selects the highest acquisition candidate (EI or shifted LCB); subsequent slots j = 1..q-1 exclude
//   exact coordinate duplicates and deflate each candidate's score by prod_{r < j} sqrt(max(0, 1 - k(x_c, x_r)^2))
//   using the fitted ARD Matérn-5/2 kernel (exact 1-point Schur complement variance reduction).
// - Preserves pending batch proposals across split Budget(work) calls, so split run() / run_parallel() trajectories
//   remain BIT-FOR-BIT IDENTICAL to a single contiguous run across any chunking or thread count!
// - run_parallel(budget, num_threads) evaluates each batch concurrently across a reusable preallocated worker pool
//   (exception-safe constructor, zero per-batch thread spawn, zero TSan races on const Problem) and commits results
//   in strict slot order 0..k-1.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class BatchBayesOpt {
    ContinuousProblem& problem_;
    BatchBayesOptConfig cfg_;
    Random rng_;
    std::size_t n_, q_, init_n_, init_asked_ = 0;
    RankGpModel gp_;
    std::vector<double> cand_pool_, cand_acq_, cand_pen_, best_;
    std::vector<double> batch_x_, batch_scores_;
    std::vector<std::uint8_t> cand_picked_;
    std::vector<std::size_t> lhs_perm_;
    std::vector<double> lhs_grid_;
    double best_score_;
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0, fallback_pending_ = 0;
    std::size_t pending_k_ = 0, pending_done_ = 0;
    double pending_prev_best_ = 0.0;
    bool pending_had_best_ = false;
    bool lhs_built_ = false, has_best_ = false, improved_since_fit_ = false, fallback_next_step_ = false;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static double orient(double sc) noexcept {
        if constexpr (Direction == Objective::minimize) return sc;
        else return -sc;
    }

    bool coord_equal(const double* a, const double* b) const noexcept {
        for (std::size_t d = 0; d < n_; ++d) {
            if (a[d] != b[d]) return false;
        }
        return true;
    }

    void ensure_lhs() {
        if (lhs_built_) return;
        gp_.reset(problem_);
        for (std::size_t d = 0; d < n_; ++d) {
            std::iota(lhs_perm_.begin(), lhs_perm_.end(), 0);
            rng_.shuffle(lhs_perm_.data(), init_n_);
            const double lo = problem_.lower(d), hi = problem_.upper(d);
            for (std::size_t i = 0; i < init_n_; ++i) {
                const double u = (double(lhs_perm_[i]) + rng_.unit()) / double(init_n_);
                lhs_grid_[i * n_ + d] = real::safe_lerp(lo, hi, u);
            }
        }
        tr_radius_ = cfg_.init_trust_radius;
        succ_streak_ = 0;
        fail_streak_ = 0;
        lhs_built_ = true;
    }

    void finish_batch(bool had_best_before, double prev_best) noexcept {
        ++batches_completed;
        if (evaluations <= init_n_) return;
        const bool improved = !had_best_before || better(best_score_, prev_best);
        const std::size_t succ_tol = (q_ == 1) ? 3 : 2;
        const std::size_t base_fail = std::max<std::size_t>(4, n_ / 2 + 1);
        const std::size_t fail_tol = std::max<std::size_t>(2, (base_fail + q_ - 1) / q_);
        if (improved) {
            ++succ_streak_;
            fail_streak_ = 0;
            if (succ_streak_ >= succ_tol) {
                tr_radius_ = std::min(cfg_.max_trust_radius, tr_radius_ * 1.5);
                succ_streak_ = 0;
            }
        } else {
            succ_streak_ = 0;
            ++fail_streak_;
            if (fail_streak_ >= fail_tol) {
                tr_radius_ *= 0.5;
                fail_streak_ = 0;
                if (tr_radius_ < cfg_.min_trust_radius) tr_radius_ = cfg_.init_trust_radius;
            }
        }
    }

    // Reusable fixed-size worker pool constructed once per run_parallel() call (zero per-batch thread spawn).
    // Exception-safe constructor: joins all already-started workers if any thread spawn throws.
    struct BatchWorkerPool {
        std::vector<std::thread> workers;
        std::mutex mtx;
        std::condition_variable cv_start, cv_done;
        const ContinuousProblem* prob = nullptr;
        const double* bx = nullptr;
        double* scores = nullptr;
        std::size_t dim = 0, count = 0, next_slot = 0, active = 0;
        std::uint64_t epoch = 0;
        bool stop = false;
        std::exception_ptr first_exc;

        void shutdown() noexcept {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv_start.notify_all();
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
        }

        explicit BatchWorkerPool(std::size_t n_workers) {
            workers.reserve(n_workers);
            try {
                for (std::size_t w = 0; w < n_workers; ++w) {
                    workers.emplace_back([this]() {
                        std::uint64_t my_epoch = 0;
                        for (;;) {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv_start.wait(lk, [&]() { return stop || epoch != my_epoch; });
                            if (stop) return;
                            my_epoch = epoch;
                            for (;;) {
                                const std::size_t slot = next_slot++;
                                if (slot >= count) break;
                                const ContinuousProblem* p = prob;
                                const double* x = bx + slot * dim;
                                const std::size_t d = dim;
                                lk.unlock();
                                double sc = 0.0;
                                std::exception_ptr ep;
                                try {
                                    sc = p->evaluate(View<const double>{x, d});
                                } catch (...) {
                                    ep = std::current_exception();
                                }
                                lk.lock();
                                if (ep && !first_exc) first_exc = ep;
                                else if (!ep) scores[slot] = sc;
                            }
                            if (--active == 0) cv_done.notify_one();
                        }
                    });
                }
            } catch (...) {
                shutdown();
                throw;
            }
        }

        void eval_batch(ContinuousProblem const& p, const double* x_ptr, double* s_ptr,
                        std::size_t d, std::size_t k) {
            if (k == 0) return;
            {
                std::lock_guard<std::mutex> lk(mtx);
                prob = &p; bx = x_ptr; scores = s_ptr; dim = d; count = k;
                next_slot = 0; active = workers.size(); first_exc = nullptr;
                ++epoch;
            }
            cv_start.notify_all();
            // Main thread participates in evaluating slots too!
            for (;;) {
                std::size_t slot = 0;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    slot = next_slot++;
                    if (slot >= count) break;
                }
                double sc = 0.0;
                std::exception_ptr ep;
                try {
                    sc = p.evaluate(View<const double>{x_ptr + slot * d, d});
                } catch (...) {
                    ep = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mtx);
                if (ep && !first_exc) first_exc = ep;
                else if (!ep) s_ptr[slot] = sc;
            }
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active == 0; });
            if (first_exc) std::rethrow_exception(first_exc);
        }

        ~BatchWorkerPool() { shutdown(); }
    };

public:
    std::uint64_t evaluations = 0;
    std::uint64_t batches_completed = 0;
    std::uint64_t surrogate_queries = 0;
    std::uint64_t gp_fits = 0;
    std::uint64_t gp_fit_attempts = 0;
    std::uint64_t gp_fit_aborts = 0;
    std::uint64_t gp_fit_failures_ = 0;
    std::uint64_t abandoned_steps = 0;
    std::uint64_t fallback_evals = 0;

    BatchBayesOpt(ContinuousProblem& problem, std::uint64_t seed, BatchBayesOptConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        n_(problem.size()), q_(cfg.batch_size),
        init_n_(cfg.init_samples ? cfg.init_samples
                                 : std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(problem.size(), 20) + 2))),
        gp_(std::max<std::size_t>(1, problem.size()),
            SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, 1.0, 1e-5, true}),
        tr_radius_(cfg.init_trust_radius) {
        if (!n_ || !q_ || q_ > 256 || init_n_ > (std::size_t(1) << 24) || cfg.candidates_per_step < q_ ||
            cfg.candidates_per_step < 8 || cfg.refit_interval < 1 ||
            !std::isfinite(cfg.min_trust_radius) || !std::isfinite(cfg.init_trust_radius) || !std::isfinite(cfg.max_trust_radius) ||
            !(cfg.min_trust_radius > 0.0 && cfg.min_trust_radius <= cfg.init_trust_radius && cfg.init_trust_radius <= cfg.max_trust_radius))
            throw std::invalid_argument("BatchBayesOpt invalid configuration");
        detail::validate_box_bounds(problem_, n_);
        cand_pool_.assign(detail::checked_mul(cfg_.candidates_per_step, n_), 0.0);
        cand_acq_.assign(cfg_.candidates_per_step, 0.0);
        cand_pen_.assign(cfg_.candidates_per_step, 1.0);
        cand_picked_.assign(cfg_.candidates_per_step, 0);
        batch_x_.assign(detail::checked_mul(q_, n_), 0.0);
        batch_scores_.assign(q_, 0.0);
        best_.assign(n_, 0.0);
        lhs_perm_.assign(init_n_, 0);
        lhs_grid_.assign(detail::checked_mul(init_n_, n_), 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    // Proposes up to k_req <= batch_size pairwise-distinct candidate points packed row-major into batch_x_out [>= k_req * n].
    // Returns 0 if a timed budget expires before proposing a batch (setting fallback_next_step_ for anti-starvation).
    std::size_t ask(View<double> batch_x_out, std::size_t k_req, Budget* budget = nullptr) {
        if (k_req == 0) return 0;
        if (k_req > q_ || batch_x_out.size < k_req * n_)
            throw std::invalid_argument("BatchBayesOpt::ask invalid k_req or output buffer size");
        pending_k_ = 0;
        pending_done_ = 0;
        ensure_lhs();

        // Phase 1: Initial LHS design points (respects timed expiration before consuming LHS positions)
        if (init_asked_ < init_n_) {
            if (budget && budget->deadline_expired()) return 0;
            const std::size_t take = std::min(k_req, init_n_ - init_asked_);
            for (std::size_t b = 0; b < take; ++b) {
                copy(View<const double>{lhs_grid_.data() + (init_asked_ + b) * n_, n_},
                     View<double>{batch_x_out.data + b * n_, n_});
            }
            init_asked_ += take;
            return take;
        }

        // Phase 2: Surrogate refit (full-phase interruptible) + Schur-complement penalized distinct q-batch selection
        const bool bypass_surr = fallback_next_step_;
        if (!bypass_surr && gp_.size() >= 4 &&
            (!gp_.ready() || gp_.samples_since_fit() >= cfg_.refit_interval ||
             (cfg_.refit_on_improvement && improved_since_fit_))) {
            ++gp_fit_attempts;
            const FitStatus fst = gp_.fit_status(budget);
            if (fst == FitStatus::success) {
                ++gp_fits;
                improved_since_fit_ = false;
            } else if (fst == FitStatus::cancelled) {
                fallback_next_step_ = true;
                ++gp_fit_aborts;
                ++abandoned_steps;
                return 0;
            } else {
                ++gp_fit_failures_;
                improved_since_fit_ = false;
            }
        }
        if (!bypass_surr && budget && budget->deadline_expired()) {
            fallback_next_step_ = true;
            ++abandoned_steps;
            return 0;
        }

        const double dycors_prob = std::min(1.0, 12.0 / double(n_));
        const std::size_t n_cand = bypass_surr ? k_req : cfg_.candidates_per_step;
        const bool use_ei = ((batches_completed & 3) != 3);
        const double kappa = 0.5 + 1.5 * rng_.unit();
        const std::size_t screen_mask = (gp_.fitted_size() >= 256) ? 0 : ((gp_.fitted_size() >= 96) ? 3 : 15);

        double min_raw_acq = std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < n_cand; ++c) {
            if (!bypass_surr && budget && (c & screen_mask) == screen_mask && budget->deadline_expired()) {
                fallback_next_step_ = true;
                ++abandoned_steps;
                return 0;
            }
            double* xc = cand_pool_.data() + c * n_;
            const bool fine_tr = has_best_ && (c < n_cand / 4);
            const bool local_tr = has_best_ && (c < (n_cand * 3) / 4);
            if (local_tr) {
                const double rad = fine_tr ? (0.2 * tr_radius_) : tr_radius_;
                std::size_t changed = 0;
                for (std::size_t d = 0; d < n_; ++d) {
                    const double lo = problem_.lower(d), hi = problem_.upper(d);
                    if (rng_.unit() < dycors_prob) {
                        xc[d] = real::clamp_box(best_[d] + rng_.normal() * rad * (hi - lo), lo, hi);
                        ++changed;
                    } else {
                        xc[d] = best_[d];
                    }
                }
                if (!changed) {
                    const std::size_t d = rng_.index(n_);
                    const double lo = problem_.lower(d), hi = problem_.upper(d);
                    xc[d] = real::clamp_box(best_[d] + rng_.normal() * rad * (hi - lo), lo, hi);
                }
            } else {
                for (std::size_t d = 0; d < n_; ++d) {
                    const double lo = problem_.lower(d), hi = problem_.upper(d);
                    xc[d] = real::safe_lerp(lo, hi, rng_.unit());
                }
            }

            cand_picked_[c] = 0;
            cand_pen_[c] = 1.0;
            if (bypass_surr || !gp_.ready()) {
                cand_acq_[c] = 1.0;
                min_raw_acq = 0.0;
            } else {
                const double acq = use_ei ? gp_.expected_improvement({xc, n_})
                                          : -gp_.lcb({xc, n_}, kappa);
                ++surrogate_queries;
                cand_acq_[c] = std::isfinite(acq) ? acq : -1e30;
                if (cand_acq_[c] < min_raw_acq) min_raw_acq = cand_acq_[c];
            }
        }

        if (bypass_surr || !gp_.ready()) {
            std::size_t selected = 0;
            for (std::size_t b = 0; b < n_cand && selected < k_req; ++b) {
                const double* xb = cand_pool_.data() + b * n_;
                bool dup = false;
                for (std::size_t s = 0; s < selected; ++s) {
                    if (coord_equal(xb, batch_x_out.data + s * n_)) { dup = true; break; }
                }
                if (dup) continue;
                copy(View<const double>{xb, n_}, View<double>{batch_x_out.data + selected * n_, n_});
                ++selected;
            }
            if (selected == 0) {
                copy(View<const double>{cand_pool_.data(), n_}, View<double>{batch_x_out.data, n_});
                selected = 1;
            }
            if (bypass_surr) fallback_pending_ = selected;
            if (!budget) fallback_next_step_ = false;
            return selected;
        }

        // Shift acquisition strictly positive so multiplicative Schur variance-deflation preserves ordering
        const double shift = (min_raw_acq <= 0.0) ? (-min_raw_acq + 1e-9) : 0.0;
        for (std::size_t c = 0; c < n_cand; ++c) cand_acq_[c] = std::max(1e-12, cand_acq_[c] + shift);

        std::size_t selected = 0;
        const std::size_t defl_mask = (n_ >= 16) ? 15 : 63;
        for (std::size_t slot = 0; slot < k_req; ++slot) {
            if (slot > 0 && budget && budget->deadline_expired()) {
                fallback_next_step_ = true;
                ++abandoned_steps;
                return 0;
            }
            std::size_t best_c = n_cand;
            double best_val = -std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (cand_picked_[c]) continue;
                const double* xc = cand_pool_.data() + c * n_;
                bool dup = false;
                for (std::size_t s = 0; s < selected; ++s) {
                    if (coord_equal(xc, batch_x_out.data + s * n_)) { dup = true; break; }
                }
                if (dup) { cand_picked_[c] = 1; continue; }
                const double v = cand_acq_[c] * cand_pen_[c];
                if (v > best_val) { best_val = v; best_c = c; }
            }
            if (best_c == n_cand) break; // No more distinct candidates in pool
            cand_picked_[best_c] = 1;
            const double* x_win = cand_pool_.data() + best_c * n_;
            copy(View<const double>{x_win, n_}, View<double>{batch_x_out.data + selected * n_, n_});
            ++selected;

            // Apply exact 1-point Schur-complement variance deflation sqrt(max(0, 1 - k(x_c, x_win)^2))
            if (selected < k_req) {
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (cand_picked_[c]) continue;
                    if (budget && (c & defl_mask) == defl_mask && budget->deadline_expired()) {
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return 0;
                    }
                    const double k_val = gp_.kernel_corr({cand_pool_.data() + c * n_, n_}, {x_win, n_});
                    const double defl = std::sqrt(std::max(0.0, 1.0 - k_val * k_val));
                    cand_pen_[c] *= defl;
                }
            }
        }
        return selected;
    }

    // Ingests a single evaluated point with strong exception safety (validates all coordinates & score before mutating state).
    void tell(View<const double> x, double score) {
        if (x.size != n_) throw std::invalid_argument("BatchBayesOpt::tell dimension mismatch");
        if (!std::isfinite(score)) throw std::domain_error("nonfinite BatchBayesOpt fitness");
        for (std::size_t d = 0; d < n_; ++d) {
            if (!std::isfinite(x[d])) throw std::domain_error("nonfinite BatchBayesOpt coordinate");
        }
        ensure_lhs();
        gp_.add_sample(x, orient(score));
        ++evaluations;
        if (fallback_pending_ > 0) {
            --fallback_pending_;
            ++fallback_evals;
            fallback_next_step_ = false;
        }
        if (!has_best_ || better(score, best_score_)) {
            best_score_ = score;
            copy(x, {best_.data(), n_});
            has_best_ = true;
            improved_since_fit_ = true;
        }
    }

    // Ingests k evaluated batch slots in strict order 0..k-1 and updates trust-region radius once per batch.
    // Strong exception safety: validates all k points and scores before mutating archive/incumbent state.
    void tell_batch(View<const double> batch_x, View<const double> batch_scores, std::size_t k) {
        if (k == 0) return;
        if (batch_x.size < k * n_ || batch_scores.size < k)
            throw std::invalid_argument("BatchBayesOpt::tell_batch buffer size mismatch");
        for (std::size_t i = 0; i < k; ++i) {
            if (!std::isfinite(batch_scores[i])) throw std::domain_error("nonfinite BatchBayesOpt fitness");
            for (std::size_t d = 0; d < n_; ++d) {
                if (!std::isfinite(batch_x[i * n_ + d])) throw std::domain_error("nonfinite BatchBayesOpt coordinate");
            }
        }
        const bool had_best = has_best_;
        const double prev_best = best_score_;
        for (std::size_t i = 0; i < k; ++i) {
            tell(View<const double>{batch_x.data + i * n_, n_}, batch_scores[i]);
        }
        finish_batch(had_best, prev_best);
    }

    // Single-threaded deterministic run (strictly zero hot-loop heap allocations; bit-exact across split work budgets).
    void run(Budget& budget) {
        budget.reset_poll();
        ensure_lhs();
        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                const std::size_t k = ask({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr);
                if (k == 0) return;
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
            }

            while (pending_done_ < pending_k_) {
                if (evaluations == 0 && pending_done_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) return;
                View<const double> xi{batch_x_.data() + pending_done_ * n_, n_};
                const double sc = problem_.evaluate(xi);
                if (!std::isfinite(sc)) throw std::domain_error("nonfinite BatchBayesOpt fitness");
                tell(xi, sc);
                ++pending_done_;
            }

            finish_batch(pending_had_best_, pending_prev_best_);
            pending_k_ = 0;
            pending_done_ = 0;
            fallback_pending_ = 0;
        }
    }

    // Parallel batch execution using a reusable worker pool (requires thread-safe const ContinuousProblem::evaluate).
    // Commits worker scores in strict deterministic slot order 0..k-1 and preserves pending batches across work chunks:
    // produces BIT-FOR-BIT IDENTICAL trajectories to run(Budget(work)) across any num_threads >= 1 or budget split!
    // Cooperative deadline granularity on timed budgets: checks deadline before reserving each slot of the next
    // parallel batch (up to 1 in-flight batch of size <= q may complete once dispatched).
    void run_parallel(Budget& budget, std::size_t num_threads = 0) {
        if (num_threads == 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            num_threads = std::min<std::size_t>(q_, hc ? std::size_t(hc) : std::size_t(1));
        }
        if (num_threads <= 1 || q_ <= 1) {
            run(budget);
            return;
        }
        budget.reset_poll();
        ensure_lhs();
        const std::size_t n_workers = std::min(num_threads, q_) - 1;
        BatchWorkerPool pool(n_workers);

        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                const std::size_t k = ask({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr);
                if (k == 0) return;
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
            }

            const std::size_t rem_slots = pending_k_ - pending_done_;
            std::size_t reserved = 0;
            for (std::size_t i = 0; i < rem_slots; ++i) {
                if (evaluations == 0 && pending_done_ == 0 && i == 0) { (void)budget.evaluation_tick(); ++reserved; }
                else if (budget.evaluation_tick()) ++reserved;
                else break;
            }
            if (reserved == 0) return;

            const double* x_base = batch_x_.data() + pending_done_ * n_;
            double* s_base = batch_scores_.data() + pending_done_;
            pool.eval_batch(problem_, x_base, s_base, n_, reserved);
            // Validate all parallel scores before mutating state so nonfinite results preserve pending_done_ cleanly!
            for (std::size_t i = 0; i < reserved; ++i) {
                if (!std::isfinite(s_base[i])) throw std::domain_error("nonfinite BatchBayesOpt fitness");
            }
            for (std::size_t i = 0; i < reserved; ++i) {
                tell(View<const double>{x_base + i * n_, n_}, s_base[i]);
            }
            pending_done_ += reserved;
            if (pending_done_ >= pending_k_) {
                finish_batch(pending_had_best_, pending_prev_best_);
                pending_k_ = 0;
                pending_done_ = 0;
                fallback_pending_ = 0;
            }
        }
    }

    bool has_best() const noexcept { return has_best_; }
    std::size_t batch_size() const noexcept { return q_; }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

} // namespace ga::surrogate
