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
    std::size_t batch_size = 4;             // Number of parallel candidates proposed per batch (q >= 1)
    std::size_t init_samples = 0;           // 0 => auto clamp(2 * dim + 2, 8, 40)
    std::size_t candidates_per_step = 256;
    std::size_t max_archive = 112;
    double init_trust_radius = 0.35;
    double min_trust_radius = 0.015;
    double max_trust_radius = 0.80;
    std::size_t refit_interval = 1;         // Refit GP whenever >= refit_interval new samples arrived since last fit
    bool refit_on_improvement = true;
    bool diversity_penalization = true;     // Approximate kernel-correlation variance deflation between batch slots
    bool exclude_history_duplicates = false;// Optional: reject candidates already observed in the GP archive
};

// Parallel q-Batch Trust-Region Bayesian Optimizer (TuRBO-q) with Approximate Kernel-Correlation Local Penalization:
// - Exposes two cleanly separated execution protocols:
//     1) Built-in internal execution: run(budget) and run_parallel(budget, num_threads).
//     2) External Ask/Tell protocol: ask() -> tell_batch() (or k x tell()) -> optional cancel_ask().
//        Mixing modes while an internal or external batch is active throws std::logic_error.
//        Free warm-start observations via tell() / tell_batch() are permitted when idle (no active batch).
// - Diversity penalization (A05): slot 0 selects the top acquisition candidate (EI or shifted LCB); subsequent
//   slots j = 1..q-1 exclude exact coordinate duplicates and deflate each candidate's acquisition by
//   prod_{r < j} sqrt(max(0, 1 - k(x_c, x_r)^2)) using the fitted ARD Matérn-5/2 prior kernel (an O(q * C * d)
//   approximate local penalization, NOT the exact conditioned posterior Schur complement over archive D).
// - Preserves pending internal batches across split Budget(work) calls and across exceptions/nonfinite failures:
//   * Fixed-work runs produce BIT-FOR-BIT IDENTICAL trajectories across any chunking and num_threads >= 1.
//   * Timed run_parallel() dispatches at most one parallel wave of min(remaining_slots, num_threads) evaluations
//     at a time and re-checks the deadline before launching any subsequent wave (zero queued slots started late).
//   * If a parallel wave encounters an exception or NaN/Inf in any slot, valid results from other slots in that
//     wave are preserved in memory and NOT re-evaluated upon resume (followed by strict 0..k-1 ordered commit).
// - Thread-safety contract (D03): run_parallel() requires a thread-safe reentrant const Problem::evaluate()
//   with no unsynchronized mutable/global state; BatchBayesOpt itself is not concurrently reentrant across calls.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class BatchBayesOpt {
    ContinuousProblem& problem_;
    BatchBayesOptConfig cfg_;
    Random rng_;
    std::size_t n_, q_, init_n_, init_asked_ = 0;
    RankGpModel gp_;
    std::vector<double> cand_pool_, cand_acq_, cand_pen_, best_;
    std::vector<double> batch_x_, batch_scores_;
    std::vector<std::uint8_t> cand_picked_, batch_valid_;
    std::vector<std::size_t> lhs_perm_, wave_slots_;
    std::vector<double> lhs_grid_;
    double best_score_;
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0, fallback_pending_ = 0;

    // Internal run()/run_parallel() pending batch state (never mixed with external Ask/Tell)
    std::size_t pending_k_ = 0, pending_done_ = 0;
    double pending_prev_best_ = 0.0;
    bool pending_had_best_ = false;

    // External Ask/Tell active batch state (at most one active external batch at a time)
    bool ext_active_ = false, ext_from_lhs_ = false, ext_had_best_ = false;
    std::size_t ext_k_ = 0, ext_received_ = 0, ext_prev_init_asked_ = 0;
    double ext_prev_best_ = 0.0;

    bool lhs_built_ = false, has_best_ = false, improved_since_fit_ = false, fallback_next_step_ = false;

    static constexpr std::size_t max_tell_batch_ = 256;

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

    void validate_point_in_bounds(View<const double> x, const char* ctx) const {
        if (x.size != n_) throw std::invalid_argument(ctx);
        for (std::size_t d = 0; d < n_; ++d) {
            const double v = x[d];
            if (!std::isfinite(v)) throw std::domain_error("nonfinite BatchBayesOpt coordinate");
            if (v < problem_.lower(d) || v > problem_.upper(d))
                throw std::domain_error("BatchBayesOpt observation outside problem bounds");
        }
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

    void commit_sample_validated(View<const double> x, double score) {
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

    std::size_t ask_internal(View<double> batch_x_out, std::size_t k_req, Budget* budget, bool& from_lhs) {
        from_lhs = false;
        ensure_lhs();

        // Phase 1: Initial LHS design points (checks expiration before advancing LHS cursor; deduplicates ultra-narrow boxes)
        if (init_asked_ < init_n_) {
            if (budget && budget->deadline_expired()) return 0;
            from_lhs = true;
            std::size_t selected = 0;
            while (init_asked_ < init_n_ && selected < k_req) {
                const double* cand = lhs_grid_.data() + init_asked_ * n_;
                ++init_asked_;
                bool dup = false;
                for (std::size_t s = 0; s < selected; ++s) {
                    if (coord_equal(cand, batch_x_out.data + s * n_)) { dup = true; break; }
                }
                if (dup) continue;
                copy(View<const double>{cand, n_}, View<double>{batch_x_out.data + selected * n_, n_});
                ++selected;
            }
            if (selected == 0 && init_asked_ > 0) {
                copy(View<const double>{lhs_grid_.data() + (init_asked_ - 1) * n_, n_},
                     View<double>{batch_x_out.data, n_});
                selected = 1;
            }
            return selected;
        }

        // Phase 2: Interruptible GP refit + correlation-penalized distinct q-batch selection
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
            if (cfg_.exclude_history_duplicates && gp_.contains_point({xc, n_})) {
                cand_picked_[c] = 1;
                cand_acq_[c] = -1e30;
                continue;
            }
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
                if (cand_picked_[b]) continue;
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

        // Shift acquisition strictly positive so multiplicative kernel-correlation deflation preserves ordering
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
            if (best_c == n_cand) break; // No more distinct unvisited candidates in pool
            cand_picked_[best_c] = 1;
            const double* x_win = cand_pool_.data() + best_c * n_;
            copy(View<const double>{x_win, n_}, View<double>{batch_x_out.data + selected * n_, n_});
            ++selected;

            // Approximate kernel-correlation local penalization: sqrt(max(0, 1 - k(x_c, x_win)^2))
            if (cfg_.diversity_penalization && selected < k_req) {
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
        if (selected == 0) {
            // Fallback if every pool candidate was filtered as an archive duplicate
            copy(View<const double>{cand_pool_.data(), n_}, View<double>{batch_x_out.data, n_});
            selected = 1;
        }
        return selected;
    }

    // Reusable fixed-size worker pool constructed once per run_parallel() call (zero per-batch thread spawn).
    // Exception-safe constructor: joins all already-started workers if any thread spawn throws.
    // Preserves valid slot scores in batch_scores_/batch_valid_ even when another slot throws or returns NaN/Inf.
    struct BatchWorkerPool {
        std::vector<std::thread> workers;
        std::mutex mtx;
        std::condition_variable cv_start, cv_done;
        const ContinuousProblem* prob = nullptr;
        const double* bx = nullptr;
        double* scores = nullptr;
        std::uint8_t* valid = nullptr;
        const std::size_t* slot_list = nullptr;
        std::size_t dim = 0, count = 0, next_wi = 0, active = 0;
        std::uint64_t epoch = 0, wave_attempts = 0, wave_succeeded = 0, wave_failed = 0;
        bool stop = false, any_nonfinite = false;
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
                                const std::size_t wi = next_wi++;
                                if (wi >= count) break;
                                const std::size_t slot = slot_list[wi];
                                const ContinuousProblem* p = prob;
                                const double* x = bx + slot * dim;
                                const std::size_t d = dim;
                                ++wave_attempts;
                                lk.unlock();
                                double sc = 0.0;
                                std::exception_ptr ep;
                                try {
                                    sc = p->evaluate(View<const double>{x, d});
                                } catch (...) {
                                    ep = std::current_exception();
                                }
                                lk.lock();
                                if (ep) {
                                    ++wave_failed;
                                    if (!first_exc) first_exc = ep;
                                } else if (!std::isfinite(sc)) {
                                    ++wave_failed;
                                    any_nonfinite = true;
                                } else {
                                    scores[slot] = sc;
                                    valid[slot] = 1;
                                    ++wave_succeeded;
                                }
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

        void eval_wave(ContinuousProblem const& p, const double* x_ptr, double* s_ptr, std::uint8_t* v_ptr,
                       const std::size_t* slots, std::size_t k, std::size_t d,
                       std::uint64_t& out_attempts, std::uint64_t& out_succeeded, std::uint64_t& out_failed) {
            if (k == 0) return;
            {
                std::lock_guard<std::mutex> lk(mtx);
                prob = &p; bx = x_ptr; scores = s_ptr; valid = v_ptr; slot_list = slots;
                dim = d; count = k; next_wi = 0; active = workers.size();
                wave_attempts = 0; wave_succeeded = 0; wave_failed = 0;
                any_nonfinite = false; first_exc = nullptr;
                ++epoch;
            }
            cv_start.notify_all();
            // Main thread participates in evaluating wave slots too!
            for (;;) {
                std::size_t slot = 0;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    const std::size_t wi = next_wi++;
                    if (wi >= count) break;
                    slot = slots[wi];
                    ++wave_attempts;
                }
                double sc = 0.0;
                std::exception_ptr ep;
                try {
                    sc = p.evaluate(View<const double>{x_ptr + slot * d, d});
                } catch (...) {
                    ep = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mtx);
                if (ep) {
                    ++wave_failed;
                    if (!first_exc) first_exc = ep;
                } else if (!std::isfinite(sc)) {
                    ++wave_failed;
                    any_nonfinite = true;
                } else {
                    s_ptr[slot] = sc;
                    v_ptr[slot] = 1;
                    ++wave_succeeded;
                }
            }
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [&]() { return active == 0; });
            out_attempts += wave_attempts;
            out_succeeded += wave_succeeded;
            out_failed += wave_failed;
            if (first_exc) std::rethrow_exception(first_exc);
            if (any_nonfinite) throw std::domain_error("nonfinite BatchBayesOpt fitness");
        }

        ~BatchWorkerPool() { shutdown(); }
    };

public:
    std::uint64_t evaluations = 0;       // Committed observations in GP archive & incumbent
    std::uint64_t eval_attempts = 0;     // Real calls to problem_.evaluate() attempted by run()/run_parallel()
    std::uint64_t eval_succeeded = 0;    // Real calls returning a finite score
    std::uint64_t eval_failed = 0;       // Real calls throwing an exception or returning NaN/Inf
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
        batch_valid_.assign(q_, 0);
        wave_slots_.assign(q_, 0);
        best_.assign(n_, 0.0);
        lhs_perm_.assign(init_n_, 0);
        lhs_grid_.assign(detail::checked_mul(init_n_, n_), 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    bool has_pending_internal() const noexcept { return pending_k_ > pending_done_; }
    bool has_active_external() const noexcept { return ext_active_; }
    std::size_t active_external_remaining() const noexcept { return ext_active_ ? (ext_k_ - ext_received_) : 0; }

    // External Ask/Tell: proposes up to k_req <= batch_size pairwise-distinct candidates into batch_x_out.
    // Throws std::logic_error if an internal run() batch is pending or another external ask() batch is still active.
    std::size_t ask(View<double> batch_x_out, std::size_t k_req, Budget* budget = nullptr) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::ask cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::ask called while an external batch is still active (call tell_batch or cancel_ask first)");
        if (k_req == 0) return 0;
        const std::size_t need = detail::checked_mul(k_req, n_);
        if (k_req > q_ || batch_x_out.size < need)
            throw std::invalid_argument("BatchBayesOpt::ask invalid k_req or output buffer size");

        const std::size_t prev_lhs = init_asked_;
        const bool had_b = has_best_;
        const double prev_b = best_score_;
        bool from_lhs = false;
        const std::size_t got = ask_internal(batch_x_out, k_req, budget, from_lhs);
        if (got > 0) {
            ext_active_ = true;
            ext_from_lhs_ = from_lhs;
            ext_k_ = got;
            ext_received_ = 0;
            ext_prev_init_asked_ = prev_lhs;
            ext_had_best_ = had_b;
            ext_prev_best_ = prev_b;
        }
        return got;
    }

    // Explicitly cancels an active external ask() batch, rolling back any unreceived LHS positions.
    // If partial observations were already submitted via tell(), closes that partial batch cleanly.
    void cancel_ask() noexcept {
        if (!ext_active_) return;
        if (ext_from_lhs_) {
            const std::size_t keep = std::min(init_asked_ - ext_prev_init_asked_, ext_received_);
            init_asked_ = ext_prev_init_asked_ + keep;
        }
        if (ext_received_ > 0) {
            finish_batch(ext_had_best_, ext_prev_best_);
        }
        ext_active_ = false;
        ext_from_lhs_ = false;
        ext_k_ = 0;
        ext_received_ = 0;
        fallback_pending_ = 0;
    }

    // External observation ingestion (strong exception safety: validates bounds & finiteness before any mutation).
    // - When an external ask() batch is active: tracks received count and automatically finalizes the batch
    //   (updating trust region & batches_completed) once all ext_k_ observations are received.
    // - When idle (no active batch): ingests a free external / warm-start observation without altering trust region.
    // - Throws std::logic_error if an internal run()/run_parallel() batch is pending.
    void tell(View<const double> x, double score) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell cannot be called while an internal run() batch is pending");
        validate_point_in_bounds(x, "BatchBayesOpt::tell dimension mismatch");
        if (!std::isfinite(score)) throw std::domain_error("nonfinite BatchBayesOpt fitness");
        commit_sample_validated(x, score);
        if (ext_active_) {
            ++ext_received_;
            if (ext_received_ >= ext_k_) {
                finish_batch(ext_had_best_, ext_prev_best_);
                ext_active_ = false;
                ext_from_lhs_ = false;
                ext_k_ = 0;
                ext_received_ = 0;
                fallback_pending_ = 0;
            }
        }
    }

    // Ingests k evaluated batch slots in strict order 0..k-1 and updates trust-region radius once per batch.
    // Strong exception safety: checked size arithmetic + full bounds/finiteness validation before mutating any state.
    void tell_batch(View<const double> batch_x, View<const double> batch_scores, std::size_t k) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell_batch cannot be called while an internal run() batch is pending");
        if (k == 0) return;
        if (k > max_tell_batch_)
            throw std::invalid_argument("BatchBayesOpt::tell_batch exceeds maximum batch size (256)");
        const std::size_t need = detail::checked_mul(k, n_);
        if (batch_x.size < need || batch_scores.size < k)
            throw std::invalid_argument("BatchBayesOpt::tell_batch buffer size mismatch");
        if (ext_active_ && (ext_received_ != 0 || k > ext_k_))
            throw std::logic_error("BatchBayesOpt::tell_batch count incompatible with active external batch");
        for (std::size_t i = 0; i < k; ++i) {
            validate_point_in_bounds(View<const double>{batch_x.data + i * n_, n_},
                                     "BatchBayesOpt::tell_batch dimension mismatch");
            if (!std::isfinite(batch_scores[i])) throw std::domain_error("nonfinite BatchBayesOpt fitness");
        }
        const bool had_best = ext_active_ ? ext_had_best_ : has_best_;
        const double prev_best = ext_active_ ? ext_prev_best_ : best_score_;
        if (ext_active_ && ext_from_lhs_ && k < ext_k_) {
            const std::size_t keep = std::min(init_asked_ - ext_prev_init_asked_, k);
            init_asked_ = ext_prev_init_asked_ + keep;
        }
        for (std::size_t i = 0; i < k; ++i) {
            commit_sample_validated(View<const double>{batch_x.data + i * n_, n_}, batch_scores[i]);
        }
        finish_batch(had_best, prev_best);
        if (ext_active_) {
            ext_active_ = false;
            ext_from_lhs_ = false;
            ext_k_ = 0;
            ext_received_ = 0;
            fallback_pending_ = 0;
        }
    }

    // Single-threaded deterministic run (zero hot-loop allocations; bit-exact across split work budgets;
    // preserves any already-evaluated valid slots after a parallel exception/NaN failure without re-evaluating them).
    void run(Budget& budget) {
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::run cannot be called while an external ask() batch is active");
        budget.reset_poll();
        ensure_lhs();
        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                bool from_lhs = false;
                const std::size_t k = ask_internal({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr, from_lhs);
                if (k == 0) return;
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
                std::fill(batch_valid_.begin(), batch_valid_.begin() + k, 0);
            }

            while (pending_done_ < pending_k_) {
                View<const double> xi{batch_x_.data() + pending_done_ * n_, n_};
                if (batch_valid_[pending_done_]) {
                    // Already evaluated successfully in an earlier interrupted parallel wave: commit without re-evaluating!
                    commit_sample_validated(xi, batch_scores_[pending_done_]);
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                    continue;
                }
                if (evaluations == 0 && pending_done_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) return;
                ++eval_attempts;
                double sc = 0.0;
                try {
                    sc = problem_.evaluate(xi);
                } catch (...) {
                    ++eval_failed;
                    throw;
                }
                if (!std::isfinite(sc)) {
                    ++eval_failed;
                    throw std::domain_error("nonfinite BatchBayesOpt fitness");
                }
                ++eval_succeeded;
                commit_sample_validated(xi, sc);
                ++pending_done_;
            }

            finish_batch(pending_had_best_, pending_prev_best_);
            pending_k_ = 0;
            pending_done_ = 0;
            fallback_pending_ = 0;
        }
    }

    // Parallel batch execution using a reusable worker pool (requires thread-safe reentrant const Problem::evaluate).
    // - Commits worker scores in strict deterministic slot order 0..k-1 and preserves pending batches across work splits:
    //   produces BIT-FOR-BIT IDENTICAL trajectories to run(Budget(work)) across any num_threads >= 1 or budget split!
    // - Under timed budgets (A03): dispatches at most one parallel wave of min(remaining_slots, num_threads) slots at a
    //   time, checking evaluation_tick() before each wave so zero queued slots are launched after deadline expiration.
    // - Under exceptions or nonfinite returns (A04): preserves all valid scores from the failed wave in batch_valid_
    //   so resuming (even with a different thread count) evaluates ONLY the missing slots without re-evaluating valid ones!
    void run_parallel(Budget& budget, std::size_t num_threads = 0) {
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::run_parallel cannot be called while an external ask() batch is active");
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
        const std::size_t effective_threads = std::min(num_threads, q_);
        const std::size_t n_workers = effective_threads - 1;
        BatchWorkerPool pool(n_workers);

        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                bool from_lhs = false;
                const std::size_t k = ask_internal({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr, from_lhs);
                if (k == 0) return;
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
                std::fill(batch_valid_.begin(), batch_valid_.begin() + k, 0);
            }

            while (pending_done_ < pending_k_) {
                // Commit any contiguous prefix of slots already evaluated successfully in a prior wave
                while (pending_done_ < pending_k_ && batch_valid_[pending_done_]) {
                    commit_sample_validated(View<const double>{batch_x_.data() + pending_done_ * n_, n_},
                                            batch_scores_[pending_done_]);
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                }
                if (pending_done_ >= pending_k_) break;

                // Under timed budgets, dispatch at most 1 parallel wave (<= effective_threads) so queued slots never start late.
                // Under fixed work budgets, dispatch all remaining un-evaluated slots in one pool barrier.
                const std::size_t wave_limit = budget.is_timed() ? effective_threads : (pending_k_ - pending_done_);
                std::size_t wave_cnt = 0;
                for (std::size_t s = pending_done_; s < pending_k_ && wave_cnt < wave_limit; ++s) {
                    if (batch_valid_[s]) continue;
                    if (evaluations == 0 && pending_done_ == 0 && wave_cnt == 0) {
                        (void)budget.evaluation_tick();
                        wave_slots_[wave_cnt++] = s;
                    } else if (budget.evaluation_tick()) {
                        wave_slots_[wave_cnt++] = s;
                    } else {
                        break;
                    }
                }
                if (wave_cnt == 0) return;

                pool.eval_wave(problem_, batch_x_.data(), batch_scores_.data(), batch_valid_.data(),
                               wave_slots_.data(), wave_cnt, n_,
                               eval_attempts, eval_succeeded, eval_failed);

                // Commit contiguous prefix in strict deterministic slot order 0..k-1
                while (pending_done_ < pending_k_ && batch_valid_[pending_done_]) {
                    commit_sample_validated(View<const double>{batch_x_.data() + pending_done_ * n_, n_},
                                            batch_scores_[pending_done_]);
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                }
            }

            finish_batch(pending_had_best_, pending_prev_best_);
            pending_k_ = 0;
            pending_done_ = 0;
            fallback_pending_ = 0;
        }
    }

    bool has_best() const noexcept { return has_best_; }
    std::size_t batch_size() const noexcept { return q_; }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

} // namespace ga::surrogate
