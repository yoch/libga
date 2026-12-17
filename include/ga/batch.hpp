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
#include <type_traits>
#include <vector>

namespace ga::surrogate {

enum class BatchDiversityMode : std::uint8_t {
    posterior_schur = 0, // Exact conditioned posterior Schur-complement variance update (Kriging Believer)
    prior_kernel = 1,    // V7 legacy approximate prior-kernel local penalization sqrt(max(0, 1 - k(x, x_r)^2))
    none = 2             // No inter-slot diversity penalization (ablation; distinct coordinates still enforced)
};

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
    bool diversity_penalization = true;     // false overrides diversity_mode to BatchDiversityMode::none (V7 backward compatibility)
    bool exclude_history_duplicates = false;// Best-effort active-archive duplicate avoidance (subject to max_archive eviction; not applied in LHS; falls back if pool exhausted)
    BatchDiversityMode diversity_mode = BatchDiversityMode::prior_kernel; // Default preserved from V7 (A01); select posterior_schur explicitly for exact Kriging-Believer Schur conditioning
    std::size_t ard_refit_interval = 16;    // Hold ARD lengthscales up to K samples for O(M^2) incremental Cholesky appends
};

namespace detail {

inline bool batch_coords_equal(const double* a, const double* b, std::size_t n) noexcept {
    for (std::size_t d = 0; d < n; ++d) {
        if (a[d] != b[d]) return false;
    }
    return true;
}

struct BatchSelectBuffers {
    const double* cand_pool = nullptr;   // [n_cand * n]
    double* cand_mu = nullptr;           // [n_cand] (posterior_schur means, or shifted -LCB tie-break buffer for prior_kernel/none)
    double* cand_var = nullptr;          // [n_cand] (posterior_schur conditioned variances, updated in place)
    const double* cand_v = nullptr;      // [n_cand * gp_cap] (whitened vectors L_D^{-1} k(x_c, X_D))
    double* cand_wb = nullptr;           // [n_cand * q] (batch Cholesky projection weights)
    double* batch_L = nullptr;           // [q * q] (incremental lower-triangular batch Cholesky factor L_B)
    double* cand_acq = nullptr;          // [n_cand] (raw/shifted acquisition for prior_kernel / none / Schur fallback)
    double* cand_pen = nullptr;          // [n_cand] (local penalization multipliers, initialized to 1.0)
    std::uint8_t* cand_picked = nullptr; // [n_cand] (1 = excluded/already picked)
};

struct BatchSelectResult {
    std::size_t selected = 0;
    bool aborted = false;
    std::uint64_t schur_numerical_fallbacks = 0;
    std::uint64_t schur_selection_entries = 0;
    std::uint64_t schur_slots_selected = 0;
    std::uint64_t schur_updates_started = 0;
    std::uint64_t schur_updates_completed = 0;
    std::uint64_t schur_conditioning_cancellations = 0;
};

struct BatchSelectTrace {
    std::size_t* picked_idx = nullptr;        // [k_req]
    double* picked_mu = nullptr;              // [k_req]
    double* picked_var = nullptr;             // [k_req]
    double* picked_score = nullptr;           // [k_req]
    std::uint8_t* picked_used_lcb = nullptr;  // [k_req]
    double* post_slot_var_snap = nullptr;     // [k_req * n_cand]
    int inject_schur_anomaly_slot = -1;       // >= 0 triggers deterministic C04 Schur fallback at slot
    int mutate_mode = 0;                      // 1..3 Schur formula bugs (A02); 4 premature Pass-1 cand_var mutation (R2-C02)
};

// Shared production batch selection & conditioning kernel used directly by both BatchBayesOpt::ask_internal()
// and audit_test.cpp (A02). Zero heap allocations; cooperative deadline checkpoints under timed budgets (A03, R2-A04);
// atomic two-pass Schur variance commit with deterministic hybrid fallback (retaining Schur conditioning from
// already-committed slots < s and switching to prior_kernel penalization from failing slot s onward, C04/R2-C02).
// When lexicographic_lcb_tiebreak is true, exact EI ties (both zero-EI and strictly positive-EI ties) are broken
// lexicographically by larger -LCB (R2-C03).
template<bool WithTrace = false>
inline BatchSelectResult select_batch_from_pool(
    RankGpModel const& gp,
    BatchDiversityMode div_mode,
    bool use_ei,
    bool lexicographic_lcb_tiebreak,
    double y_min_w,
    double kappa,
    std::size_t n,
    std::size_t q,
    std::size_t n_cand,
    std::size_t k_req,
    double min_raw_acq,
    double min_raw_nlcb,
    BatchSelectBuffers& buf,
    double* batch_x_out,
    Budget* budget,
    [[maybe_unused]] BatchSelectTrace* trace = nullptr) {

    BatchSelectResult res{};
    const bool timed = (budget != nullptr && budget->is_timed());
    const std::size_t gp_cap = gp.capacity();
    const std::size_t m_fit = gp.fitted_size();
    const std::size_t argmax_mask = 63;

    bool schur_active = (div_mode == BatchDiversityMode::posterior_schur);
    bool apply_prior_pen = (div_mode == BatchDiversityMode::prior_kernel);
    double* tie_nlcb_buf = buf.cand_mu; // Holds shifted -LCB for prior_kernel/none when lexicographic_lcb_tiebreak
    bool use_prior_tie = false;

    auto init_prior_buffers_from_raw = [&]() noexcept -> bool {
        if (use_ei && lexicographic_lcb_tiebreak && tie_nlcb_buf != nullptr) {
            const double shift_nlcb = (min_raw_nlcb <= 0.0) ? (-min_raw_nlcb + 1e-9) : 0.0;
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (timed && n_cand >= 64 && (c & argmax_mask) == argmax_mask && budget->deadline_expired()) {
                    return false;
                }
                if (buf.cand_picked[c]) continue;
                const double ei_c = buf.cand_acq[c];
                buf.cand_acq[c] = (std::isfinite(ei_c) && ei_c > 0.0) ? ei_c : 0.0;
                const double nl_c = tie_nlcb_buf[c];
                tie_nlcb_buf[c] = std::max(1e-12, (std::isfinite(nl_c) ? nl_c : min_raw_nlcb) + shift_nlcb);
            }
            use_prior_tie = true;
        } else {
            const double shift = (min_raw_acq <= 0.0) ? (-min_raw_acq + 1e-9) : 0.0;
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (timed && n_cand >= 64 && (c & argmax_mask) == argmax_mask && budget->deadline_expired()) {
                    return false;
                }
                buf.cand_acq[c] = std::max(1e-12, buf.cand_acq[c] + shift);
            }
            use_prior_tie = false;
        }
        return true;
    };

    if (schur_active) {
        ++res.schur_selection_entries;
    } else {
        if (!init_prior_buffers_from_raw()) {
            res.aborted = true;
            return res;
        }
    }

    const double nug = std::max(1e-9, gp.active_nugget());
    const std::size_t schur_mask = (m_fit >= 256 || n >= 16) ? 7 : 31;
    const std::size_t defl_mask = (n >= 16) ? 15 : 63;

    for (std::size_t slot = 0; slot < k_req; ++slot) {
        if (slot > 0 && timed && budget->deadline_expired()) {
            if (schur_active) ++res.schur_conditioning_cancellations;
            res.aborted = true;
            return res;
        }

        if (schur_active) {
            std::size_t best_c = n_cand;
            bool best_pos_ei = false;
            double best_val = -std::numeric_limits<double>::infinity();
            double best_tie = -std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (timed && n_cand >= 64 && (c & argmax_mask) == argmax_mask && budget->deadline_expired()) {
                    ++res.schur_conditioning_cancellations;
                    res.aborted = true;
                    return res;
                }
                if (buf.cand_picked[c]) continue;
                const double mu = buf.cand_mu[c];
                const double sd = std::sqrt(buf.cand_var[c]);
                if (use_ei) {
                    const double ei = RankGpModel::ei_from_moments(mu, sd, y_min_w);
                    if (lexicographic_lcb_tiebreak) {
                        const double nlcb = -RankGpModel::lcb_from_moments(mu, sd, kappa);
                        const bool pos_ei = std::isfinite(ei) && (ei > 0.0);
                        bool take = false;
                        if (best_c == n_cand) {
                            take = true;
                        } else if (pos_ei) {
                            take = !best_pos_ei || (ei > best_val) ||
                                   (ei == best_val && std::isfinite(nlcb) && nlcb > best_tie);
                        } else if (!best_pos_ei) {
                            take = std::isfinite(nlcb) && nlcb > best_tie;
                        }
                        if (take) {
                            best_c = c;
                            best_pos_ei = pos_ei;
                            best_val = pos_ei ? ei : 0.0;
                            best_tie = std::isfinite(nlcb) ? nlcb : -std::numeric_limits<double>::infinity();
                        }
                    } else {
                        const double ev = std::isfinite(ei) ? ei : -std::numeric_limits<double>::infinity();
                        if (best_c == n_cand || ev > best_val) {
                            best_c = c;
                            best_pos_ei = (ev > 0.0);
                            best_val = ev;
                        }
                    }
                } else {
                    const double nlcb = -RankGpModel::lcb_from_moments(mu, sd, kappa);
                    if (best_c == n_cand || (std::isfinite(nlcb) && nlcb > best_val)) {
                        best_c = c;
                        best_val = std::isfinite(nlcb) ? nlcb : -std::numeric_limits<double>::infinity();
                    }
                }
            }
            if (best_c == n_cand) break;
            buf.cand_picked[best_c] = 1;
            const double* x_win = buf.cand_pool + best_c * n;
            const std::size_t s = res.selected;
            copy(View<const double>{x_win, n}, View<double>{batch_x_out + s * n, n});
            if constexpr (WithTrace) {
                if (trace) {
                    if (trace->picked_idx) trace->picked_idx[s] = best_c;
                    if (trace->picked_mu) trace->picked_mu[s] = buf.cand_mu[best_c];
                    if (trace->picked_var) trace->picked_var[s] = buf.cand_var[best_c];
                    if (trace->picked_score) trace->picked_score[s] = (use_ei && lexicographic_lcb_tiebreak && !best_pos_ei) ? best_tie : best_val;
                    if (trace->picked_used_lcb) trace->picked_used_lcb[s] = (use_ei && lexicographic_lcb_tiebreak && !best_pos_ei) ? 1 : 0;
                }
            }
            ++res.selected;
            ++res.schur_slots_selected;

            if (res.selected < k_req) {
                ++res.schur_updates_started;
                const double diag_sq = buf.cand_var[best_c] + nug;
                bool slot_anomaly = (!std::isfinite(diag_sq) || !(diag_sq > 1e-13));
                if constexpr (WithTrace) {
                    if (trace && trace->inject_schur_anomaly_slot == static_cast<int>(s)) slot_anomaly = true;
                }
                if (!slot_anomaly) {
                    const double* v_win = buf.cand_v + best_c * gp_cap;
                    const double* wb_win = buf.cand_wb + best_c * q;
                    double* Ls = buf.batch_L + s * q;
                    for (std::size_t r = 0; r < s; ++r) Ls[r] = wb_win[r];
                    const double diag = std::sqrt(diag_sq);
                    Ls[s] = diag;
                    const double inv_diag = 1.0 / diag;

                    // Pass 1 (read-only on cand_var): compute projection weights w_s and verify numerical coherence (C04).
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (timed && (c & schur_mask) == schur_mask && budget->deadline_expired()) {
                            ++res.schur_conditioning_cancellations;
                            res.aborted = true;
                            return res;
                        }
                        if (buf.cand_picked[c]) continue;
                        const double* xc = buf.cand_pool + c * n;
                        if (batch_coords_equal(xc, x_win, n)) {
                            buf.cand_picked[c] = 1;
                            continue;
                        }
                        const double cov_d = gp.posterior_cov_from_v(
                            {xc, n}, {buf.cand_v + c * gp_cap, m_fit},
                            {x_win, n}, {v_win, m_fit});
                        double* wb_c = buf.cand_wb + c * q;
                        double num = cov_d;
                        if constexpr (WithTrace) {
                            if (trace && trace->mutate_mode == 1) {
                                for (std::size_t r = 0; r < s; ++r) num -= wb_c[(r + 1) % q] * Ls[r];
                            } else if (!(trace && trace->mutate_mode == 2)) {
                                for (std::size_t r = 0; r < s; ++r) num -= wb_c[r] * Ls[r];
                            }
                        } else {
                            for (std::size_t r = 0; r < s; ++r) num -= wb_c[r] * Ls[r];
                        }
                        const double w_s = num * inv_diag;
                        const double raw_var = buf.cand_var[c] - w_s * w_s;
                        if (!std::isfinite(cov_d) || !std::isfinite(w_s) || !std::isfinite(raw_var) || raw_var < -1e-9) {
                            slot_anomaly = true;
                            break;
                        }
                        wb_c[s] = w_s;
                        if constexpr (WithTrace) {
                            // Deliberate negative-test mutation (R2-C02): prematurely mutates cand_var during Pass 1
                            if (trace && trace->mutate_mode == 4) buf.cand_var[c] = std::max(0.0, raw_var);
                        }
                    }
                    // Pass 2 (indivisible atomic commit on cand_var only when entire Pass 1 succeeded, C04/R2-A04).
                    if (!slot_anomaly) {
                        for (std::size_t c = 0; c < n_cand; ++c) {
                            if (buf.cand_picked[c]) continue;
                            if constexpr (WithTrace) {
                                if (trace && trace->mutate_mode == 3) continue;
                            }
                            const double w_s = buf.cand_wb[c * q + s];
                            buf.cand_var[c] = std::max(0.0, buf.cand_var[c] - w_s * w_s);
                        }
                        ++res.schur_updates_completed;
                        if constexpr (WithTrace) {
                            if (trace && trace->post_slot_var_snap) {
                                std::copy(buf.cand_var, buf.cand_var + n_cand, trace->post_slot_var_snap + s * n_cand);
                            }
                        }
                    }
                }

                if (slot_anomaly) {
                    // Deterministic C04/R2-C02 hybrid fallback: retain Schur conditioning from already-committed slots < s,
                    // abandon Schur L_B propagation for remaining slots >= s of this batch, build base acquisition from
                    // pre-slot conditioned (cand_mu, cand_var), and deflate via prior_kernel against x_win and later winners.
                    ++res.schur_numerical_fallbacks;
                    schur_active = false;
                    apply_prior_pen = true;
                    min_raw_acq = std::numeric_limits<double>::infinity();
                    min_raw_nlcb = std::numeric_limits<double>::infinity();
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (timed && (c & defl_mask) == defl_mask && budget->deadline_expired()) {
                            ++res.schur_conditioning_cancellations;
                            res.aborted = true;
                            return res;
                        }
                        if (buf.cand_picked[c]) continue;
                        const double* xc = buf.cand_pool + c * n;
                        if (batch_coords_equal(xc, x_win, n)) {
                            buf.cand_picked[c] = 1;
                            continue;
                        }
                        const double mu = buf.cand_mu[c];
                        const double sd = std::sqrt(std::max(0.0, buf.cand_var[c]));
                        const double nlcb = -RankGpModel::lcb_from_moments(mu, sd, kappa);
                        const double acq = use_ei ? RankGpModel::ei_from_moments(mu, sd, y_min_w) : nlcb;
                        buf.cand_acq[c] = std::isfinite(acq) ? acq : -1e30;
                        if (buf.cand_acq[c] < min_raw_acq) min_raw_acq = buf.cand_acq[c];
                        if (use_ei && lexicographic_lcb_tiebreak) {
                            const double fnl = std::isfinite(nlcb) ? nlcb : -1e30;
                            buf.cand_var[c] = fnl;
                            if (fnl < min_raw_nlcb) min_raw_nlcb = fnl;
                        }
                        const double k_val = gp.kernel_corr({xc, n}, {x_win, n});
                        buf.cand_pen[c] = std::sqrt(std::max(0.0, 1.0 - k_val * k_val));
                    }
                    if (!std::isfinite(min_raw_acq)) min_raw_acq = 0.0;
                    if (!std::isfinite(min_raw_nlcb)) min_raw_nlcb = 0.0;
                    tie_nlcb_buf = buf.cand_var;
                    if (!init_prior_buffers_from_raw()) {
                        ++res.schur_conditioning_cancellations;
                        res.aborted = true;
                        return res;
                    }
                }
            }
        } else {
            std::size_t best_c = n_cand;
            bool best_pos_ei = false;
            double best_val = -std::numeric_limits<double>::infinity();
            double best_tie = -std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (timed && n_cand >= 64 && (c & argmax_mask) == argmax_mask && budget->deadline_expired()) {
                    res.aborted = true;
                    return res;
                }
                if (buf.cand_picked[c]) continue;
                if (use_prior_tie) {
                    const double v = buf.cand_acq[c] * buf.cand_pen[c];
                    const double vt = tie_nlcb_buf[c] * buf.cand_pen[c];
                    const bool pos_ei = (v > 0.0);
                    bool take = false;
                    if (best_c == n_cand) {
                        take = true;
                    } else if (pos_ei) {
                        take = !best_pos_ei || (v > best_val) || (v == best_val && vt > best_tie);
                    } else if (!best_pos_ei) {
                        take = (vt > best_tie);
                    }
                    if (take) {
                        best_c = c;
                        best_pos_ei = pos_ei;
                        best_val = pos_ei ? v : 0.0;
                        best_tie = vt;
                    }
                } else {
                    const double v = buf.cand_acq[c] * buf.cand_pen[c];
                    if (v > best_val) { best_val = v; best_c = c; }
                }
            }
            if (best_c == n_cand) break;
            buf.cand_picked[best_c] = 1;
            const double* x_win = buf.cand_pool + best_c * n;
            const std::size_t s = res.selected;
            copy(View<const double>{x_win, n}, View<double>{batch_x_out + s * n, n});
            if constexpr (WithTrace) {
                if (trace) {
                    if (trace->picked_idx) trace->picked_idx[s] = best_c;
                    if (trace->picked_score) trace->picked_score[s] = (use_prior_tie && !best_pos_ei) ? best_tie : best_val;
                    if (trace->picked_used_lcb) trace->picked_used_lcb[s] = (use_prior_tie && !best_pos_ei) ? 1 : 0;
                }
            }
            ++res.selected;

            if (res.selected < k_req) {
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (timed && (c & defl_mask) == defl_mask && budget->deadline_expired()) {
                        res.aborted = true;
                        return res;
                    }
                    if (buf.cand_picked[c]) continue;
                    const double* xc = buf.cand_pool + c * n;
                    if (batch_coords_equal(xc, x_win, n)) {
                        buf.cand_picked[c] = 1;
                        continue;
                    }
                    if (apply_prior_pen) {
                        const double k_val = gp.kernel_corr({xc, n}, {x_win, n});
                        const double defl = std::sqrt(std::max(0.0, 1.0 - k_val * k_val));
                        buf.cand_pen[c] *= defl;
                    }
                }
            }
        }
    }
    return res;
}

struct BatchTestAccessor;

} // namespace detail

// Parallel q-Batch Trust-Region Bayesian Optimizer (TuRBO-q) with Exact Conditioned Posterior Schur-Complement Batch Acquisition:
// - Exposes two strictly isolated execution protocols:
//     1) Built-in internal execution: run(budget) and run_parallel(budget, num_threads).
//     2) Strict ordered synchronous External Ask/Tell protocol:
//        ask() -> tell_batch() (or k ordered tell() calls matching slots 0..k-1 bit-for-bit) -> optional cancel_ask().
//        * Mixing internal and external modes while a batch is active throws std::logic_error.
//        * Out-of-order, repeated, foreign, or stale observations during an active external batch throw
//          std::invalid_argument before any mutation (even if the caller mutated its ask() output buffer).
//        * Free warm-start observations via tell() or tell_batch() are permitted when idle (pure archive ingestion:
//          updates GP archive & incumbent without modifying trust-region radius or batches_completed).
//        * Partial cancel_ask() or partial tell_batch(k < ext_k) preserves the accepted prefix, rolls back the LHS
//          cursor to the exact raw index of the first unreceived distinct LHS slot (leaving raw duplicates skipped
//          between already-accepted slots consumed), and closes the partial batch cleanly.
// - Diversity selection modes (V8.0a):
//     * prior_kernel (default, V7 compatibility; A01): approximate local penalization prod_{r < j} sqrt(max(0, 1 - k(x_c, x_r)^2));
//       avoids allocating Schur buffers cand_v_, cand_wb_, batch_L_.
//     * posterior_schur (opt-in): exact greedy Kriging-Believer conditioned posterior variance update (NOT joint Monte-Carlo q-EI, D01).
//       Caches v_D(x_c) = L_D^{-1} k(x_c, X_D) once during slot 0 and incrementally updates v_{D U S}(x_c) = max(0, v_D(x_c) - ||w_B(x_c)||^2)
//       via a q x q block Cholesky factor L_B of (Sigma_D(S, S) + sigma_n^2 I), directly recomputing exact Kriging-Believer EI
//       (with lexicographic -LCB tie-breaking on exact EI ties, both zero and strictly positive, R2-C03) or -LCB in O(q * C * (M + d + q))
//       with zero hot-loop allocations.
//       Memory cost (C05): preallocates O(C * M + C * q + q^2) doubles (e.g., ~72.5 MiB for C=4096, M=2048, q=256).
//       On numerical anomaly (raw_var < -1e-9 or non-finite projection), executes a deterministic hybrid fallback (C04/R2-C02):
//       retains Schur conditioning from already-committed slots < s and switches to prior_kernel penalization for slots >= s,
//       incrementing schur_numerical_fallbacks.
//     * none: ablation without inter-slot penalization (exact pairwise coordinate distinctness still enforced).
// - Preserves pending internal batches across split Budget(work) calls and across exceptions/nonfinite failures:
//   * Fixed-work runs produce BIT-FOR-BIT IDENTICAL ordered commit trajectories across any chunking and num_threads >= 1
//     for deterministic thread-safe objectives under the same compilation (D03).
//   * Overload preference migration note (D03): when ContinuousProblem exposes BOTH const and non-const evaluate() overloads,
//     run() dispatches through the shared non-inlined const entry point invoke_eval_const() (matching run_parallel()).
//   * Timed run_parallel() enforces a cooperative wave-level deadline contract (R2-A04): at most one parallel wave of
//     min(remaining_slots, effective_threads) slots is reserved per deadline check; no new wave is reserved after
//     expiration is observed, while already-reserved slots in the active wave (bounded by effective_threads) may start
//     or finish after the deadline under OS scheduling preemption.
//   * If a parallel wave encounters an exception or NaN/Inf in any slot, valid results from other slots in that
//     wave are preserved in memory and NOT re-evaluated upon resume (followed by strict 0..k-1 ordered commit).
//     Draining already-evaluated valid prefix slots consumes zero new evaluation ticks (even under Budget(0)).
// - Thread-safety contract (D03): run_parallel() requires a thread-safe reentrant const Problem::evaluate()
//   with no unsynchronized mutable/global state; BatchBayesOpt itself is not concurrently reentrant across calls.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class BatchBayesOpt {
    friend struct detail::BatchTestAccessor;
    ContinuousProblem& problem_;
    BatchBayesOptConfig cfg_;
    Random rng_;
    std::size_t n_, q_, init_n_, init_asked_ = 0;
    RankGpModel gp_;
    RankGpModel::QueryScratch q_scratch_;
    RankGpModel::BlockScratch block_q_;
    std::vector<double> cand_pool_, cand_acq_, cand_pen_, best_;
    std::vector<double> cand_mu_, cand_var_, cand_v_, cand_wb_, batch_L_, tile_mu_, tile_var_;
    std::vector<double> batch_x_, batch_scores_;
    std::vector<std::uint8_t> cand_picked_, batch_valid_, lhs_is_dup_;
    std::vector<std::size_t> lhs_perm_, wave_slots_;
    std::vector<double> lhs_grid_;
    double best_score_;
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0, fallback_pending_ = 0;

    // Internal run()/run_parallel() pending batch state (never mixed with external Ask/Tell)
    std::size_t pending_k_ = 0, pending_done_ = 0;
    double pending_prev_best_ = 0.0;
    bool pending_had_best_ = false, pending_from_lhs_ = false;

    // External Ask/Tell active batch state (at most one active external batch at a time; stores exact proposed coordinates)
    std::vector<double> ext_batch_x_;
    std::vector<std::size_t> ext_lhs_slot_start_;
    bool ext_active_ = false, ext_from_lhs_ = false, ext_had_best_ = false;
    std::size_t ext_k_ = 0, ext_received_ = 0, ext_prev_init_asked_ = 0;
    double ext_prev_best_ = 0.0;

    bool lhs_built_ = false, has_best_ = false, improved_since_fit_ = false, fallback_next_step_ = false;
    int lcb_tiebreak_override_ = -1; // -1 => auto (true for posterior_schur, false for prior_kernel/none); 0/1 => D02/R2-C03 ablation

    static constexpr std::size_t max_tell_batch_ = 256;

    template<class P, class = void> struct has_const_eval : std::false_type {};
    template<class P> struct has_const_eval<P, std::void_t<decltype(std::declval<const P&>().evaluate(std::declval<View<const double>>()))>> : std::true_type {};

    // Single shared non-inlined evaluation entry point so main thread (run / eval_wave) and worker threads
    // execute identical compiled FP instructions (preventing compiler-dependent FMA contraction drift across threads).
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    static double invoke_eval_const(ContinuousProblem const& p, View<const double> x) {
        return p.evaluate(x);
    }

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static double orient(double sc) noexcept {
        if constexpr (Direction == Objective::minimize) return sc;
        else return -sc;
    }

    BatchDiversityMode effective_diversity_mode() const noexcept {
        return cfg_.diversity_penalization ? cfg_.diversity_mode : BatchDiversityMode::none;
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
        // Precompute exact bit-for-bit prior LHS duplicates in O(init_n * log(init_n) * d) (zero allocs;
        // immune to max_archive eviction and normalized-coordinate collapse on wide asymmetric boxes).
        std::iota(lhs_perm_.begin(), lhs_perm_.end(), 0);
        std::sort(lhs_perm_.begin(), lhs_perm_.end(), [&](std::size_t a, std::size_t b) noexcept {
            const double* pa = lhs_grid_.data() + a * n_;
            const double* pb = lhs_grid_.data() + b * n_;
            for (std::size_t d = 0; d < n_; ++d) {
                if (pa[d] != pb[d]) return pa[d] < pb[d];
            }
            return a < b;
        });
        std::fill(lhs_is_dup_.begin(), lhs_is_dup_.end(), 0);
        for (std::size_t k = 1; k < init_n_; ++k) {
            if (coord_equal(lhs_grid_.data() + lhs_perm_[k] * n_, lhs_grid_.data() + lhs_perm_[k - 1] * n_)) {
                lhs_is_dup_[lhs_perm_[k]] = 1;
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

    void finish_batch(bool had_best_before, double prev_best, bool from_lhs) noexcept {
        ++batches_completed;
        if (from_lhs) return;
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

    void drain_valid_internal_prefix() {
        if (pending_k_ == 0) return;
        while (pending_done_ < pending_k_ && batch_valid_[pending_done_]) {
            commit_sample_validated(View<const double>{batch_x_.data() + pending_done_ * n_, n_},
                                    batch_scores_[pending_done_]);
            ++internal_evaluations;
            batch_valid_[pending_done_] = 0;
            ++pending_done_;
        }
        if (pending_done_ >= pending_k_) {
            finish_batch(pending_had_best_, pending_prev_best_, pending_from_lhs_);
            pending_k_ = 0;
            pending_done_ = 0;
            pending_from_lhs_ = false;
            fallback_pending_ = 0;
        }
    }

    std::size_t ask_internal(View<double> batch_x_out, std::size_t k_req, Budget* budget,
                             bool& from_lhs, std::size_t* lhs_slot_start_out = nullptr) {
        from_lhs = false;
        ensure_lhs();

        // Phase 1: Initial LHS design points (checks expiration before advancing LHS cursor; uses precomputed
        // exact bit-for-bit prior LHS deduplication; falls through cleanly to Phase 2 if only duplicates remain).
        if (init_asked_ < init_n_) {
            if (budget && budget->deadline_expired()) return 0;
            std::size_t selected = 0;
            while (init_asked_ < init_n_ && selected < k_req) {
                const std::size_t raw_idx = init_asked_;
                ++init_asked_;
                if (lhs_is_dup_[raw_idx]) continue;
                if (lhs_slot_start_out) lhs_slot_start_out[selected] = raw_idx;
                copy(View<const double>{lhs_grid_.data() + raw_idx * n_, n_},
                     View<double>{batch_x_out.data + selected * n_, n_});
                ++selected;
            }
            if (selected > 0) {
                from_lhs = true;
                return selected;
            }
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
        const BatchDiversityMode div_mode = effective_diversity_mode();
        const bool use_schur = !bypass_surr && gp_.ready() && (div_mode == BatchDiversityMode::posterior_schur);
        const std::size_t gp_cap = gp_.capacity();
        const std::size_t m_fit = gp_.fitted_size();
        const bool timed = (budget != nullptr && budget->is_timed());
        const std::size_t tile_cap = RankGpModel::adaptive_tile_cap(m_fit, timed);
        const double y_min_w = gp_.y_min_warped();
        const bool lexicographic_lcb_tiebreak = (lcb_tiebreak_override_ >= 0)
            ? (lcb_tiebreak_override_ != 0)
            : use_schur;

        auto gen_pool_cand = [&](std::size_t c) {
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
            }
        };

        double min_raw_acq = std::numeric_limits<double>::infinity();
        double min_raw_nlcb = std::numeric_limits<double>::infinity();
        const bool track_prior_tie = (!use_schur && use_ei && lexicographic_lcb_tiebreak && !cand_mu_.empty());
        if (bypass_surr || !gp_.ready()) {
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (!bypass_surr && timed && (c & 15) == 15 && budget->deadline_expired()) {
                    fallback_next_step_ = true;
                    ++abandoned_steps;
                    return 0;
                }
                gen_pool_cand(c);
                if (!cand_picked_[c]) {
                    cand_acq_[c] = 1.0;
                    min_raw_acq = 0.0;
                }
            }
        } else {
            if (use_schur) ++schur_screenings_started;
            for (std::size_t c0 = 0; c0 < n_cand; c0 += tile_cap) {
                if (c0 > 0 && timed && budget->deadline_expired()) {
                    fallback_next_step_ = true;
                    ++abandoned_steps;
                    return 0;
                }
                const std::size_t b_cnt = std::min(tile_cap, n_cand - c0);
                std::size_t active_cnt = 0;
                for (std::size_t b = 0; b < b_cnt; ++b) {
                    gen_pool_cand(c0 + b);
                    if (!cand_picked_[c0 + b]) ++active_cnt;
                }
                if (active_cnt == 0) continue;
                if (active_cnt == b_cnt) {
                    // Zero-copy contiguous block TRSM across the entire tile (interruptible when timed, A03)
                    if (use_schur && k_req > 1) {
                        ++tiles_started;
                        if (!gp_.predict_block_with_v_status(
                                {cand_pool_.data() + c0 * n_, b_cnt * n_}, b_cnt,
                                {cand_mu_.data() + c0, b_cnt}, {cand_var_.data() + c0, b_cnt},
                                {cand_v_.data() + c0 * gp_cap, b_cnt * gp_cap}, gp_cap, block_q_, budget)) {
                            ++tiles_cancelled;
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return 0;
                        }
                        ++tiles_completed;
                        surrogate_queries += b_cnt;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const std::size_t c = c0 + b;
                            if (!std::isfinite(cand_mu_[c])) cand_mu_[c] = 1e30;
                            if (!std::isfinite(cand_var_[c]) || cand_var_[c] < 0.0) cand_var_[c] = 0.0;
                        }
                    } else {
                        ++tiles_started;
                        if (!gp_.predict_block_status(
                                {cand_pool_.data() + c0 * n_, b_cnt * n_}, b_cnt,
                                {tile_mu_.data(), b_cnt}, {tile_var_.data(), b_cnt}, block_q_, budget)) {
                            ++tiles_cancelled;
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return 0;
                        }
                        ++tiles_completed;
                        surrogate_queries += b_cnt;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const std::size_t c = c0 + b;
                            const double mu = std::isfinite(tile_mu_[b]) ? tile_mu_[b] : 1e30;
                            const double var = (std::isfinite(tile_var_[b]) && tile_var_[b] >= 0.0) ? tile_var_[b] : 0.0;
                            if (use_schur) {
                                cand_mu_[c] = mu;
                                cand_var_[c] = var;
                            } else {
                                const double sd = std::sqrt(var);
                                const double nlcb = -RankGpModel::lcb_from_moments(mu, sd, kappa);
                                const double acq = use_ei ? RankGpModel::ei_from_moments(mu, sd, y_min_w) : nlcb;
                                cand_acq_[c] = std::isfinite(acq) ? acq : -1e30;
                                if (cand_acq_[c] < min_raw_acq) min_raw_acq = cand_acq_[c];
                                if (track_prior_tie) {
                                    const double fnl = std::isfinite(nlcb) ? nlcb : -1e30;
                                    cand_mu_[c] = fnl;
                                    if (fnl < min_raw_nlcb) min_raw_nlcb = fnl;
                                }
                            }
                        }
                    }
                } else {
                    // Sparse tile when history-duplicate filtering removed part of the tile (R2-A02).
                    // Under timed budgets, route active candidates through interruptible count=1 block TRSM
                    // so even M=2048 sparse tiles remain cooperatively cancellable inside kernel/TRSM loops;
                    // fixed-work retains the fast scalar path with zero clock reads.
                    for (std::size_t b = 0; b < b_cnt; ++b) {
                        const std::size_t c = c0 + b;
                        if (cand_picked_[c]) continue;
                        if (timed && budget->deadline_expired()) {
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return 0;
                        }
                        const double* xc = cand_pool_.data() + c * n_;
                        if (use_schur) {
                            double mu = 0.0, var = 1.0;
                            if (k_req > 1) {
                                ++tiles_started;
                                ++sparse_tiles_started;
                                if (timed) {
                                    if (!gp_.predict_block_with_v_status(
                                            {xc, n_}, 1, {&mu, 1}, {&var, 1},
                                            {cand_v_.data() + c * gp_cap, gp_cap}, gp_cap, block_q_, budget)) {
                                        ++tiles_cancelled;
                                        ++sparse_tiles_cancelled;
                                        fallback_next_step_ = true;
                                        ++abandoned_steps;
                                        return 0;
                                    }
                                } else {
                                    gp_.predict_with_v({xc, n_}, mu, var,
                                                       View<double>{cand_v_.data() + c * gp_cap, gp_cap}, q_scratch_);
                                }
                                ++tiles_completed;
                            } else {
                                ++tiles_started;
                                ++sparse_tiles_started;
                                if (timed) {
                                    if (!gp_.predict_block_status({xc, n_}, 1, {&mu, 1}, {&var, 1}, block_q_, budget)) {
                                        ++tiles_cancelled;
                                        ++sparse_tiles_cancelled;
                                        fallback_next_step_ = true;
                                        ++abandoned_steps;
                                        return 0;
                                    }
                                } else {
                                    double sd = 1.0;
                                    gp_.predict({xc, n_}, mu, sd, q_scratch_);
                                    var = sd * sd;
                                }
                                ++tiles_completed;
                            }
                            ++surrogate_queries;
                            cand_mu_[c] = std::isfinite(mu) ? mu : 1e30;
                            cand_var_[c] = (std::isfinite(var) && var >= 0.0) ? var : 0.0;
                        } else {
                            double mu = 0.0, sd = 1.0;
                            ++tiles_started;
                            ++sparse_tiles_started;
                            if (timed) {
                                double var = 1.0;
                                if (!gp_.predict_block_status({xc, n_}, 1, {&mu, 1}, {&var, 1}, block_q_, budget)) {
                                    ++tiles_cancelled;
                                    ++sparse_tiles_cancelled;
                                    fallback_next_step_ = true;
                                    ++abandoned_steps;
                                    return 0;
                                }
                                sd = std::sqrt((std::isfinite(var) && var >= 0.0) ? var : 0.0);
                            } else {
                                gp_.predict({xc, n_}, mu, sd, q_scratch_);
                            }
                            ++tiles_completed;
                            ++surrogate_queries;
                            const double nlcb = -RankGpModel::lcb_from_moments(mu, sd, kappa);
                            const double acq = use_ei ? RankGpModel::ei_from_moments(mu, sd, y_min_w) : nlcb;
                            cand_acq_[c] = std::isfinite(acq) ? acq : -1e30;
                            if (cand_acq_[c] < min_raw_acq) min_raw_acq = cand_acq_[c];
                            if (track_prior_tie) {
                                const double fnl = std::isfinite(nlcb) ? nlcb : -1e30;
                                cand_mu_[c] = fnl;
                                if (fnl < min_raw_nlcb) min_raw_nlcb = fnl;
                            }
                        }
                    }
                }
            }
            if (use_schur) ++schur_screenings_completed;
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

        detail::BatchSelectBuffers sbuf;
        sbuf.cand_pool = cand_pool_.data();
        sbuf.cand_mu = cand_mu_.empty() ? nullptr : cand_mu_.data();
        sbuf.cand_var = cand_var_.empty() ? nullptr : cand_var_.data();
        sbuf.cand_v = cand_v_.empty() ? nullptr : cand_v_.data();
        sbuf.cand_wb = cand_wb_.empty() ? nullptr : cand_wb_.data();
        sbuf.batch_L = batch_L_.empty() ? nullptr : batch_L_.data();
        sbuf.cand_acq = cand_acq_.data();
        sbuf.cand_pen = cand_pen_.data();
        sbuf.cand_picked = cand_picked_.data();

        const detail::BatchSelectResult sres = detail::select_batch_from_pool<false>(
            gp_, div_mode, use_ei, lexicographic_lcb_tiebreak, y_min_w, kappa,
            n_, q_, n_cand, k_req,
            std::isfinite(min_raw_acq) ? min_raw_acq : 0.0,
            std::isfinite(min_raw_nlcb) ? min_raw_nlcb : 0.0,
            sbuf, batch_x_out.data, budget, nullptr);
        schur_numerical_fallbacks += sres.schur_numerical_fallbacks;
        schur_selection_entries += sres.schur_selection_entries;
        schur_slots_selected += sres.schur_slots_selected;
        schur_updates_started += sres.schur_updates_started;
        schur_updates_completed += sres.schur_updates_completed;
        schur_conditioning_cancellations += sres.schur_conditioning_cancellations;
        if (sres.aborted) {
            fallback_next_step_ = true;
            ++abandoned_steps;
            return 0;
        }
        std::size_t selected = sres.selected;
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
                                    sc = invoke_eval_const(*p, View<const double>{x, d});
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
                    sc = invoke_eval_const(p, View<const double>{x_ptr + slot * d, d});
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
    std::uint64_t evaluations = 0;           // Total committed observations (internal_evaluations + external_observations)
    std::uint64_t internal_evaluations = 0;  // Observations committed via run()/run_parallel()
    std::uint64_t external_observations = 0; // Observations committed via tell()/tell_batch()
    std::uint64_t eval_attempts = 0;         // Real calls to problem_.evaluate() attempted by run()/run_parallel()
    std::uint64_t eval_succeeded = 0;        // Real calls returning a finite score (equals internal_evaluations + buffered valid slots)
    std::uint64_t eval_failed = 0;           // Real calls throwing an exception or returning NaN/Inf
    std::uint64_t batches_completed = 0;
    std::uint64_t surrogate_queries = 0;
    std::uint64_t gp_fits = 0;
    std::uint64_t gp_fit_attempts = 0;
    std::uint64_t gp_fit_aborts = 0;
    std::uint64_t gp_fit_failures_ = 0;
    std::uint64_t abandoned_steps = 0;
    std::uint64_t fallback_evals = 0;
    std::uint64_t tiles_started = 0;
    std::uint64_t tiles_completed = 0;
    std::uint64_t tiles_cancelled = 0;
    std::uint64_t sparse_tiles_started = 0;
    std::uint64_t sparse_tiles_cancelled = 0;
    std::uint64_t schur_numerical_fallbacks = 0;
    std::uint64_t schur_screenings_started = 0;
    std::uint64_t schur_screenings_completed = 0;
    std::uint64_t schur_selection_entries = 0;
    std::uint64_t schur_slots_selected = 0;
    std::uint64_t schur_updates_started = 0;
    std::uint64_t schur_updates_completed = 0;
    std::uint64_t schur_conditioning_cancellations = 0;

    BatchBayesOpt(ContinuousProblem& problem, std::uint64_t seed, BatchBayesOptConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        n_(problem.size()), q_(cfg.batch_size),
        init_n_(cfg.init_samples ? cfg.init_samples
                                 : std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(problem.size(), 20) + 2))),
        gp_(std::max<std::size_t>(1, problem.size()),
            SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, 1.0, 1e-5, true, cfg.ard_refit_interval}),
        q_scratch_(gp_.make_query_scratch()),
        block_q_(gp_.make_block_scratch()),
        tr_radius_(cfg.init_trust_radius) {
        const bool valid_div_mode =
            cfg.diversity_mode == BatchDiversityMode::posterior_schur ||
            cfg.diversity_mode == BatchDiversityMode::prior_kernel ||
            cfg.diversity_mode == BatchDiversityMode::none;
        if (!n_ || !q_ || q_ > 256 || init_n_ > (std::size_t(1) << 24) || cfg.candidates_per_step < q_ ||
            cfg.candidates_per_step < 8 || cfg.refit_interval < 1 || cfg.ard_refit_interval < 1 || !valid_div_mode ||
            !std::isfinite(cfg.min_trust_radius) || !std::isfinite(cfg.init_trust_radius) || !std::isfinite(cfg.max_trust_radius) ||
            !(cfg.min_trust_radius > 0.0 && cfg.min_trust_radius <= cfg.init_trust_radius && cfg.init_trust_radius <= cfg.max_trust_radius))
            throw std::invalid_argument("BatchBayesOpt invalid configuration");
        detail::validate_box_bounds(problem_, n_);
        cand_pool_.assign(detail::checked_mul(cfg_.candidates_per_step, n_), 0.0);
        cand_acq_.assign(cfg_.candidates_per_step, 0.0);
        cand_pen_.assign(cfg_.candidates_per_step, 1.0);
        cand_picked_.assign(cfg_.candidates_per_step, 0);
        tile_mu_.assign(RankGpModel::block_width, 0.0);
        tile_var_.assign(RankGpModel::block_width, 1.0);
        if (effective_diversity_mode() == BatchDiversityMode::posterior_schur) {
            cand_mu_.assign(cfg_.candidates_per_step, 0.0);
            cand_var_.assign(cfg_.candidates_per_step, 1.0);
            if (q_ > 1) {
                cand_v_.assign(detail::checked_mul(cfg_.candidates_per_step, gp_.capacity()), 0.0);
                cand_wb_.assign(detail::checked_mul(cfg_.candidates_per_step, q_), 0.0);
                batch_L_.assign(detail::checked_mul(q_, q_), 0.0);
            }
        }
        batch_x_.assign(detail::checked_mul(q_, n_), 0.0);
        ext_batch_x_.assign(detail::checked_mul(q_, n_), 0.0);
        ext_lhs_slot_start_.assign(q_, 0);
        batch_scores_.assign(q_, 0.0);
        batch_valid_.assign(q_, 0);
        wave_slots_.assign(q_, 0);
        best_.assign(n_, 0.0);
        lhs_perm_.assign(init_n_, 0);
        lhs_is_dup_.assign(init_n_, 0);
        lhs_grid_.assign(detail::checked_mul(init_n_, n_), 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    bool has_pending_internal() const noexcept { return pending_k_ > pending_done_; }
    bool has_active_external() const noexcept { return ext_active_; }
    std::size_t active_external_remaining() const noexcept { return ext_active_ ? (ext_k_ - ext_received_) : 0; }

    // External Ask/Tell: proposes up to k_req <= batch_size pairwise-distinct candidates into batch_x_out,
    // saving an internal immutable copy for strict ordered proposition-identity verification in tell()/tell_batch().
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
        const std::size_t got = ask_internal(batch_x_out, k_req, budget, from_lhs, ext_lhs_slot_start_.data());
        if (got > 0) {
            std::copy(batch_x_out.data, batch_x_out.data + got * n_, ext_batch_x_.data());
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

    // Explicitly cancels an active external ask() batch:
    // - If ext_received_ == 0 and batch came from LHS: restores init_asked_ to its pre-ask() raw cursor.
    // - If 0 < ext_received_ < ext_k_ and batch came from LHS: restores init_asked_ to ext_lhs_slot_start_[ext_received_],
    //   the exact raw LHS index of the first unreceived distinct slot (raw duplicates skipped between already-accepted
    //   slots remain consumed), and finalizes the accepted prefix as a completed partial batch.
    void cancel_ask() noexcept {
        if (!ext_active_) return;
        if (ext_from_lhs_) {
            if (ext_received_ == 0) init_asked_ = ext_prev_init_asked_;
            else if (ext_received_ < ext_k_) init_asked_ = ext_lhs_slot_start_[ext_received_];
        }
        if (ext_received_ > 0) {
            finish_batch(ext_had_best_, ext_prev_best_, ext_from_lhs_);
        }
        ext_active_ = false;
        ext_from_lhs_ = false;
        ext_k_ = 0;
        ext_received_ = 0;
        fallback_pending_ = 0;
    }

    // External observation ingestion (strong exception safety: validates bounds, finiteness & slot identity before mutation).
    // - When an external ask() batch is active (R2-A01): x MUST bit-exactly match the next expected slot
    //   (ext_received_) from ask(); out-of-order, repeated, foreign, or stale points throw std::invalid_argument
    //   without mutating any state. Automatically finalizes the batch when all ext_k_ slots have been received.
    // - When idle (R2-B02): ingests a free warm-start observation into the GP archive & incumbent without modifying
    //   trust-region radius or batches_completed (consistent with idle tell_batch()).
    // - Throws std::logic_error if an internal run()/run_parallel() batch is pending.
    void tell(View<const double> x, double score) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell cannot be called while an internal run() batch is pending");
        validate_point_in_bounds(x, "BatchBayesOpt::tell dimension mismatch");
        if (!std::isfinite(score)) throw std::domain_error("nonfinite BatchBayesOpt fitness");
        if (ext_active_) {
            if (!coord_equal(x.data, ext_batch_x_.data() + ext_received_ * n_))
                throw std::invalid_argument("BatchBayesOpt::tell observation does not match next active ask() slot");
        }
        commit_sample_validated(x, score);
        ++external_observations;
        if (ext_active_) {
            ++ext_received_;
            if (ext_received_ >= ext_k_) {
                finish_batch(ext_had_best_, ext_prev_best_, ext_from_lhs_);
                ext_active_ = false;
                ext_from_lhs_ = false;
                ext_k_ = 0;
                ext_received_ = 0;
                fallback_pending_ = 0;
            }
        }
    }

    // Ingests k evaluated batch slots in strict order 0..k-1.
    // Strong exception safety: checked size arithmetic + full bounds, finiteness, and active-proposal identity
    // validation before mutating any state.
    // - When an external ask() batch is active (R2-A01, R2-A02): requires ext_received_ == 0, k <= ext_k_, and bit-exact
    //   match of every slot 0..k-1 against the active ask() proposal; rolls back any unreceived LHS suffix accurately
    //   to ext_lhs_slot_start_[k] when k < ext_k_, updates trust-region radius via finish_batch(), and closes the batch.
    // - When idle (R2-B02): pure warm-start archive ingestion identical to k idle tell() calls (no trust-region mutation
    //   and no batches_completed increment).
    void tell_batch(View<const double> batch_x, View<const double> batch_scores, std::size_t k) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell_batch cannot be called while an internal run() batch is pending");
        if (k == 0) {
            if (ext_active_)
                throw std::logic_error("BatchBayesOpt::tell_batch(k=0) cannot close an active external batch; call cancel_ask()");
            return;
        }
        if (k > max_tell_batch_)
            throw std::invalid_argument("BatchBayesOpt::tell_batch exceeds maximum batch size (256)");
        const std::size_t need = detail::checked_mul(k, n_);
        if (batch_x.size < need || batch_scores.size < k)
            throw std::invalid_argument("BatchBayesOpt::tell_batch buffer size mismatch");
        if (ext_active_ && (ext_received_ != 0 || k > ext_k_))
            throw std::logic_error("BatchBayesOpt::tell_batch count incompatible with active external batch");
        for (std::size_t i = 0; i < k; ++i) {
            View<const double> xi{batch_x.data + i * n_, n_};
            validate_point_in_bounds(xi, "BatchBayesOpt::tell_batch dimension mismatch");
            if (!std::isfinite(batch_scores[i])) throw std::domain_error("nonfinite BatchBayesOpt fitness");
            if (ext_active_ && !coord_equal(xi.data, ext_batch_x_.data() + i * n_))
                throw std::invalid_argument("BatchBayesOpt::tell_batch slot does not match active ask() proposal");
        }
        if (ext_active_ && ext_from_lhs_ && k < ext_k_) {
            init_asked_ = ext_lhs_slot_start_[k];
        }
        for (std::size_t i = 0; i < k; ++i) {
            commit_sample_validated(View<const double>{batch_x.data + i * n_, n_}, batch_scores[i]);
            ++external_observations;
        }
        if (ext_active_) {
            finish_batch(ext_had_best_, ext_prev_best_, ext_from_lhs_);
            ext_active_ = false;
            ext_from_lhs_ = false;
            ext_k_ = 0;
            ext_received_ = 0;
            fallback_pending_ = 0;
        }
    }

    // Single-threaded deterministic run (zero hot-loop allocations; bit-exact across split work budgets;
    // drains any already-evaluated valid prefix slots from an interrupted wave without consuming new budget ticks).
    void run(Budget& budget) {
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::run cannot be called while an external ask() batch is active");
        budget.reset_poll();
        ensure_lhs();
        drain_valid_internal_prefix();
        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                bool from_lhs = false;
                const std::size_t k = ask_internal({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr, from_lhs);
                if (k == 0) return;
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
                pending_from_lhs_ = from_lhs;
                std::fill(batch_valid_.begin(), batch_valid_.begin() + k, 0);
            }

            while (pending_done_ < pending_k_) {
                View<const double> xi{batch_x_.data() + pending_done_ * n_, n_};
                if (batch_valid_[pending_done_]) {
                    // Already evaluated successfully in an earlier interrupted wave: commit without re-evaluating!
                    commit_sample_validated(xi, batch_scores_[pending_done_]);
                    ++internal_evaluations;
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                    continue;
                }
                if (evaluations == 0 && pending_done_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) return;
                ++eval_attempts;
                double sc = 0.0;
                try {
                    if constexpr (has_const_eval<ContinuousProblem>::value) {
                        sc = invoke_eval_const(problem_, xi);
                    } else {
                        sc = problem_.evaluate(xi);
                    }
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
                ++internal_evaluations;
                ++pending_done_;
            }

            finish_batch(pending_had_best_, pending_prev_best_, pending_from_lhs_);
            pending_k_ = 0;
            pending_done_ = 0;
            pending_from_lhs_ = false;
            fallback_pending_ = 0;
        }
    }

    // Parallel batch execution using a reusable worker pool (requires thread-safe reentrant const Problem::evaluate).
    // - Commits worker scores in strict deterministic slot order 0..k-1 and preserves pending batches across work splits:
    //   produces BIT-FOR-BIT IDENTICAL ordered commit trajectories to run(Budget(work)) across any num_threads >= 1!
    // - Under timed budgets (A03, R2-A04): reserves at most 1 parallel wave of <= min(remaining, effective_threads) slots
    //   per deadline check; no new wave is reserved after deadline expiration is observed, while already-reserved slots
    //   in the active wave (bounded by effective_threads) may start or finish after the deadline under OS preemption.
    // - Under exceptions or nonfinite returns (A04, R2-B03): preserves all valid scores from the failed wave in
    //   batch_valid_ so resuming (even with a different thread count or Budget(0) drain) commits valid results without
    //   re-evaluating them and re-runs only the failed slots!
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
        drain_valid_internal_prefix();
        if (budget.stopped() && evaluations > 0) return;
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
                pending_from_lhs_ = from_lhs;
                std::fill(batch_valid_.begin(), batch_valid_.begin() + k, 0);
            }

            while (pending_done_ < pending_k_) {
                // Commit any contiguous prefix of slots already evaluated successfully in a prior wave
                while (pending_done_ < pending_k_ && batch_valid_[pending_done_]) {
                    commit_sample_validated(View<const double>{batch_x_.data() + pending_done_ * n_, n_},
                                            batch_scores_[pending_done_]);
                    ++internal_evaluations;
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                }
                if (pending_done_ >= pending_k_) break;

                // Under timed budgets, reserve at most 1 parallel wave (<= effective_threads) per deadline check.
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
                    ++internal_evaluations;
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                }
            }

            finish_batch(pending_had_best_, pending_prev_best_, pending_from_lhs_);
            pending_k_ = 0;
            pending_done_ = 0;
            pending_from_lhs_ = false;
            fallback_pending_ = 0;
        }
    }

    bool has_best() const noexcept { return has_best_; }
    bool gp_ready() const noexcept { return gp_.ready(); }
    std::size_t gp_fitted_size() const noexcept { return gp_.fitted_size(); }
    std::size_t batch_size() const noexcept { return q_; }
    BatchDiversityMode diversity_mode() const noexcept { return effective_diversity_mode(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept { return gp_.full_fits(); }
    std::uint64_t gp_incremental_fits() const noexcept { return gp_.incremental_fits(); }
    std::uint64_t gp_noop_fits() const noexcept { return gp_.noop_fits(); }
    std::uint64_t gp_ard_refits() const noexcept { return gp_.ard_refits(); }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

namespace detail {

struct BatchTestAccessor {
    template<class Opt>
    static void set_lcb_tiebreak(Opt& opt, bool enable) {
        opt.lcb_tiebreak_override_ = enable ? 1 : 0;
        if (enable && opt.cand_mu_.empty()) {
            opt.cand_mu_.assign(opt.cfg_.candidates_per_step, 0.0);
        }
    }
    template<class Opt>
    static void set_zero_ei_tiebreak(Opt& opt, bool enable) {
        set_lcb_tiebreak(opt, enable);
    }
};

} // namespace detail

} // namespace ga::surrogate
