#pragma once
#include "ga/surrogate.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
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

// Monotonic identity token for asynchronous Ask/Tell proposals (V8.0b).
// Process-local, non-persistent, non-secret correlation identifier (not cryptographic authentication,
// and not valid across process restarts or reconstructed optimizer instances).
// Eliminates ambiguity between consecutive proposals sharing identical coordinates and enables
// out-of-order completion, targeted cancellation, and strict late-reply / cross-instance isolation.
struct ProposalToken {
    std::uint64_t batch_id = 0;   // Monotonically increasing call ID (> 0 for valid issued proposals)
    std::uint32_t slot = 0;       // Active slot index in [0, max_in_flight)
    std::uint64_t generation = 0; // Globally monotonic sequence ID (> 0; unique for optimizer lifetime)
    std::uint64_t owner_id = 0;   // Unique optimizer instance ID (rejects tokens from other instances)

    constexpr bool valid() const noexcept {
        return owner_id != 0 && batch_id != 0 && generation != 0;
    }
    constexpr bool operator==(ProposalToken const& o) const noexcept {
        return owner_id == o.owner_id && batch_id == o.batch_id &&
               slot == o.slot && generation == o.generation;
    }
    constexpr bool operator!=(ProposalToken const& o) const noexcept { return !(*this == o); }
};

enum class AsyncTokenState : std::uint8_t {
    invalid = 0,   // Null, foreign owner_id, out-of-range slot, forged fields, or never issued
    active = 1,    // Currently in-flight in the async slot table
    completed = 2, // Retired via tell(token, score) / try_tell(token, score) (in recent history ring)
    cancelled = 3, // Retired via cancel(token) / cancel_all_async() (in recent history ring)
    retired = 4    // Valid past token evicted from the bounded retirement history ring (stale)
};

enum class AsyncTellStatus : std::uint8_t {
    accepted = 0,          // Active token matched and observation committed
    already_completed = 1, // Late/duplicate reply for an already-completed token
    cancelled = 2,         // Late reply for a previously cancelled token
    retired = 3            // Late reply for an older retired token evicted from the history ring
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
    std::size_t max_in_flight = 0;          // 0 => defaults to batch_size (maximum concurrent async proposals, 1..256)
    bool persistent_worker_pool = true;     // Retain BatchWorkerPool across run_parallel() calls (lazy init; shutdown_pool() releases early)
    bool noisy_observations = false;        // Opt-in: GP-denoised incumbent, trust-region center & plug-in noisy EI (see refresh_incumbent()); set max_archive >= planned evaluations
};

namespace detail {

inline std::uint64_t next_batch_optimizer_id() noexcept {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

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
    double* cand_wb = nullptr;           // [n_cand * q] (batch Cholesky projection weights, stride q >= n_busy + k_req)
    double* batch_L = nullptr;           // [q * q] (incremental lower-triangular Cholesky factor L_{U U S}, stride q)
    double* cand_acq = nullptr;          // [n_cand] (raw/shifted acquisition for prior_kernel / none / Schur fallback)
    double* cand_pen = nullptr;          // [n_cand] (local penalization multipliers, initialized to 1.0)
    std::uint8_t* cand_picked = nullptr; // [n_cand] (1 = excluded/already picked)
    // Optional V8.0b busy in-flight conditioning inputs (n_busy == 0 reproduces V8.0a bit-identically):
    const double* busy_x = nullptr;      // [n_busy * n] coordinates of currently in-flight proposals U
    const double* busy_var = nullptr;    // [n_busy] GP latent variance at each busy point (posterior_schur)
    const double* busy_v = nullptr;      // [n_busy * gp_cap] whitened vectors L_D^{-1} k(u_r, X_D) (posterior_schur)
    std::size_t n_busy = 0;              // Number of busy points to condition on before picking slots 0..k_req-1
    double* cand_var_tmp = nullptr;      // [n_cand] optional staging buffer for O(C) atomic Pass-2 busy variance commit (B02)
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
    std::uint64_t busy_schur_updates_started = 0;
    std::uint64_t busy_schur_updates_completed = 0;
    std::uint64_t busy_factor_started = 0;
    std::uint64_t busy_factor_completed = 0;
    std::uint64_t busy_factor_cancelled = 0;
    std::uint64_t busy_proj_started = 0;
    std::uint64_t busy_proj_completed = 0;
    std::uint64_t busy_proj_cancelled = 0;
    std::uint64_t busy_commit_completed = 0;
    std::uint64_t slot_select_started = 0;
    std::uint64_t slot_select_cancelled = 0;
    std::uint64_t prior_pen_saturations = 0;
};

struct BatchSelectTrace {
    std::size_t* picked_idx = nullptr;        // [k_req]
    double* picked_mu = nullptr;              // [k_req]
    double* picked_var = nullptr;             // [k_req]
    double* picked_score = nullptr;           // [k_req]
    std::uint8_t* picked_used_lcb = nullptr;  // [k_req]
    double* post_slot_var_snap = nullptr;     // [k_req * n_cand]
    int inject_schur_anomaly_slot = -1;       // >= 0 triggers deterministic C04 Schur fallback at slot
    int mutate_mode = 0;                      // 1..3 Schur formula bugs (A02); 4 premature Pass-1 write (R2-C02); 5 omit busy col; 6 wrong busy col offset; 7 omit busy pt in fallback (C03); 8 double-count busy/Schur slots in log rescore (R2-A01)
    double* post_busy_var_snap = nullptr;     // [n_cand] snapshot of cand_var after busy-point Schur conditioning (V8.0b)
    int inject_busy_anomaly_slot = -1;        // >= 0 triggers deterministic Schur fallback during busy point r (V8.0b)
};

// Shared production batch selection & conditioning kernel used directly by both BatchBayesOpt::ask_internal()
// and audit_test.cpp (A02). Zero heap allocations; cooperative deadline checkpoints under timed budgets (A03, R2-A04);
// atomic two-pass Schur variance commit with deterministic hybrid fallback (retaining Schur conditioning from
// already-committed slots < s and switching to prior_kernel penalization from failing slot s onward, C04/R2-C02).
// When lexicographic_lcb_tiebreak is true, exact EI ties (both zero-EI and strictly positive-EI ties) are broken
// lexicographically by larger -LCB (R2-C03).
template<bool WithTrace = false, class BudgetT = Budget>
inline BatchSelectResult select_batch_from_pool_budget(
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
    BudgetT* budget,
    [[maybe_unused]] BatchSelectTrace* trace = nullptr) {

    BatchSelectResult res{};
    const bool timed = (budget != nullptr && budget->is_timed());
    const std::size_t gp_cap = gp.capacity();
    const std::size_t m_fit = gp.fitted_size();
    const std::size_t argmax_mask = 63;

    bool schur_active = (div_mode == BatchDiversityMode::posterior_schur);
    bool apply_prior_pen = (div_mode == BatchDiversityMode::prior_kernel);
    // R2-A01: Track exact provenance of buf.cand_pen so log-space saturation recovery reconstructs ONLY
    // the factors actually multiplied into cand_pen (never double-counting busy points or slots already
    // conditioned by Schur).
    bool prior_penalizes_busy = apply_prior_pen && (buf.n_busy > 0 && buf.busy_x != nullptr);
    std::size_t prior_first_selected_slot = 0;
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
    const std::size_t busy_fac_r_mask = (m_fit >= 512 || buf.n_busy >= 32) ? 0 : 3;
    const std::size_t busy_fac_j_mask = (m_fit >= 1024) ? 1 : ((m_fit >= 256 || n >= 32) ? 3 : 15);
    const std::size_t busy_proj_r_mask = (m_fit >= 1024) ? 1 : ((m_fit >= 256 || n >= 32) ? 3 : 15);
    const std::size_t busy_pen_r_mask = (n >= 16) ? 7 : 31;
    std::size_t schur_col_offset = 0;

    // V8.0b Busy-Point Hallucination: condition candidate pool on all currently in-flight proposals U
    // before selecting new slots 0..k_req-1. For posterior_schur, factors L_U of (Sigma_D(U,U) + nug*I)
    // in the leading n_busy x n_busy block of batch_L and atomically commits cand_var to v_{D U U}(x_c)
    // in O(C) via cand_var_tmp (preserving exact equivalence to a joint (M + n_busy + k_req) Cholesky Kriging-Believer posterior).
    if (buf.n_busy > 0 && buf.busy_x != nullptr) {
        const std::size_t n_busy = buf.n_busy;
        if (schur_active) {
            ++res.busy_schur_updates_started;
            bool busy_anomaly = (buf.busy_var == nullptr || buf.busy_v == nullptr ||
                                 buf.cand_v == nullptr || buf.cand_wb == nullptr || buf.batch_L == nullptr ||
                                 n_busy + k_req > q);
            if (!busy_anomaly) {
                // Step 1: Cholesky factorization L_U of Sigma_D(U, U) + nug * I into batch_L[0..n_busy-1]
                // Granular row- and column-level cooperative checkpoints under timed budgets (B02).
                ++res.busy_factor_started;
                for (std::size_t r = 0; r < n_busy; ++r) {
                    if (timed && (r == 0 || (r & busy_fac_r_mask) == busy_fac_r_mask) && budget->deadline_expired()) {
                        ++res.busy_factor_cancelled;
                        ++res.schur_conditioning_cancellations;
                        res.aborted = true;
                        return res;
                    }
                    if constexpr (WithTrace) {
                        if (trace && trace->inject_busy_anomaly_slot == static_cast<int>(r)) {
                            busy_anomaly = true;
                            break;
                        }
                    }
                    const double* ur = buf.busy_x + r * n;
                    const double* vr = buf.busy_v + r * gp_cap;
                    double* Lr = buf.batch_L + r * q;
                    double row_sq = 0.0;
                    for (std::size_t j = 0; j < r; ++j) {
                        if (timed && (j & busy_fac_j_mask) == busy_fac_j_mask && budget->deadline_expired()) {
                            ++res.busy_factor_cancelled;
                            ++res.schur_conditioning_cancellations;
                            res.aborted = true;
                            return res;
                        }
                        const double* uj = buf.busy_x + j * n;
                        const double* vj = buf.busy_v + j * gp_cap;
                        const double* Lj = buf.batch_L + j * q;
                        const double cov_rj = gp.posterior_cov_from_v({ur, n}, {vr, m_fit}, {uj, n}, {vj, m_fit});
                        double s_acc = cov_rj;
                        for (std::size_t t = 0; t < j; ++t) s_acc -= Lr[t] * Lj[t];
                        const double val = s_acc / Lj[j];
                        if (!std::isfinite(cov_rj) || !std::isfinite(val)) {
                            busy_anomaly = true;
                            break;
                        }
                        Lr[j] = val;
                        row_sq += val * val;
                    }
                    if (busy_anomaly) break;
                    const double diag_sq = (buf.busy_var[r] + nug) - row_sq;
                    if (!std::isfinite(diag_sq) || !(diag_sq > 1e-13)) {
                        busy_anomaly = true;
                        break;
                    }
                    Lr[r] = std::sqrt(diag_sq);
                }
                if (!busy_anomaly) ++res.busy_factor_completed;
            }
            if (!busy_anomaly) {
                // Step 2 (Pass 1, read-only on cand_var): forward-solve w_U(x_c) = L_U^{-1} Sigma_D(U, x_c)
                // and stage validated conditioned variances into cand_var_tmp for O(C) Pass-2 commit (B02).
                ++res.busy_proj_started;
                const std::size_t busy_schur_mask = (n_busy >= 32 || m_fit >= 256 || n >= 16) ? 1
                                                  : ((n_busy >= 8) ? 7 : 31);
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (timed && (c == 0 || (c & busy_schur_mask) == busy_schur_mask) && budget->deadline_expired()) {
                        ++res.busy_proj_cancelled;
                        ++res.schur_conditioning_cancellations;
                        res.aborted = true;
                        return res;
                    }
                    if (buf.cand_picked[c]) continue;
                    const double* xc = buf.cand_pool + c * n;
                    bool dup_busy = false;
                    for (std::size_t r = 0; r < n_busy; ++r) {
                        if (batch_coords_equal(xc, buf.busy_x + r * n, n)) {
                            dup_busy = true;
                            break;
                        }
                    }
                    if (dup_busy) {
                        buf.cand_picked[c] = 1;
                        continue;
                    }
                    const double* vc = buf.cand_v + c * gp_cap;
                    double* wb_c = buf.cand_wb + c * q;
                    double acc_sq = 0.0;
                    for (std::size_t r = 0; r < n_busy; ++r) {
                        if (timed && (r & busy_proj_r_mask) == busy_proj_r_mask && budget->deadline_expired()) {
                            ++res.busy_proj_cancelled;
                            ++res.schur_conditioning_cancellations;
                            res.aborted = true;
                            return res;
                        }
                        if constexpr (WithTrace) {
                            if (trace && trace->mutate_mode == 5 && r + 1 == n_busy) {
                                wb_c[r] = 0.0;
                                continue;
                            }
                        }
                        const double* ur = buf.busy_x + r * n;
                        const double* vr = buf.busy_v + r * gp_cap;
                        const double* Lr = buf.batch_L + r * q;
                        const double cov_d = gp.posterior_cov_from_v({xc, n}, {vc, m_fit}, {ur, n}, {vr, m_fit});
                        double num = cov_d;
                        if constexpr (WithTrace) {
                            if (trace && trace->mutate_mode == 1) {
                                for (std::size_t t = 0; t < r; ++t) num -= wb_c[(t + 1) % q] * Lr[t];
                            } else if (!(trace && trace->mutate_mode == 2)) {
                                for (std::size_t t = 0; t < r; ++t) num -= wb_c[t] * Lr[t];
                            }
                        } else {
                            for (std::size_t t = 0; t < r; ++t) num -= wb_c[t] * Lr[t];
                        }
                        const double w_r = num / Lr[r];
                        if (!std::isfinite(cov_d) || !std::isfinite(w_r)) {
                            busy_anomaly = true;
                            break;
                        }
                        wb_c[r] = w_r;
                        acc_sq += w_r * w_r;
                    }
                    if (busy_anomaly) break;
                    const double raw_var = buf.cand_var[c] - acc_sq;
                    if (!std::isfinite(raw_var) || raw_var < -1e-9) {
                        busy_anomaly = true;
                        break;
                    }
                    if (buf.cand_var_tmp != nullptr) {
                        buf.cand_var_tmp[c] = std::max(0.0, raw_var);
                    }
                    if constexpr (WithTrace) {
                        if (trace && trace->mutate_mode == 4) buf.cand_var[c] = std::max(0.0, raw_var);
                    }
                }
                if (!busy_anomaly) ++res.busy_proj_completed;
            }
            if (!busy_anomaly) {
                // Step 3 (Pass 2, O(C) indivisible atomic commit on cand_var only when entire busy Pass 1 succeeded)
                if (buf.cand_var_tmp != nullptr) {
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (buf.cand_picked[c]) continue;
                        if constexpr (WithTrace) {
                            if (trace && trace->mutate_mode == 3) continue;
                        }
                        buf.cand_var[c] = buf.cand_var_tmp[c];
                    }
                } else {
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (buf.cand_picked[c]) continue;
                        if constexpr (WithTrace) {
                            if (trace && trace->mutate_mode == 3) continue;
                        }
                        const double* wb_c = buf.cand_wb + c * q;
                        double acc_sq = 0.0;
                        for (std::size_t r = 0; r < n_busy; ++r) acc_sq += wb_c[r] * wb_c[r];
                        buf.cand_var[c] = std::max(0.0, buf.cand_var[c] - acc_sq);
                    }
                }
                schur_col_offset = n_busy;
                if constexpr (WithTrace) {
                    if (trace && trace->mutate_mode == 6 && n_busy > 0) {
                        schur_col_offset = n_busy - 1;
                    }
                }
                ++res.busy_commit_completed;
                ++res.busy_schur_updates_completed;
                if constexpr (WithTrace) {
                    if (trace && trace->post_busy_var_snap) {
                        std::copy(buf.cand_var, buf.cand_var + n_cand, trace->post_busy_var_snap);
                    }
                }
            } else {
                // Deterministic hybrid fallback on busy-phase numerical anomaly: build base acquisition from
                // untouched pre-busy (cand_mu, cand_var) and deflate via prior_kernel against all busy points.
                ++res.schur_numerical_fallbacks;
                schur_active = false;
                apply_prior_pen = true;
                prior_penalizes_busy = true;
                prior_first_selected_slot = 0;
                min_raw_acq = std::numeric_limits<double>::infinity();
                min_raw_nlcb = std::numeric_limits<double>::infinity();
                const std::size_t busy_defl_c_mask = (n_busy >= 64) ? 1 : ((n_busy >= 16 || n >= 16) ? 7 : 31);
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (timed && (c & busy_defl_c_mask) == busy_defl_c_mask && budget->deadline_expired()) {
                        ++res.schur_conditioning_cancellations;
                        res.aborted = true;
                        return res;
                    }
                    if (buf.cand_picked[c]) continue;
                    const double* xc = buf.cand_pool + c * n;
                    bool dup_busy = false;
                    double pen = 1.0;
                    for (std::size_t r = 0; r < n_busy; ++r) {
                        if (timed && n_busy >= 32 && (r & busy_pen_r_mask) == busy_pen_r_mask && budget->deadline_expired()) {
                            ++res.schur_conditioning_cancellations;
                            res.aborted = true;
                            return res;
                        }
                        if constexpr (WithTrace) {
                            if (trace && trace->mutate_mode == 7 && r + 1 == n_busy) continue;
                        }
                        const double* ur = buf.busy_x + r * n;
                        if (batch_coords_equal(xc, ur, n)) {
                            dup_busy = true;
                            break;
                        }
                        const double k_val = gp.kernel_corr({xc, n}, {ur, n});
                        pen *= std::sqrt(std::max(0.0, 1.0 - k_val * k_val));
                    }
                    if (dup_busy) {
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
                    buf.cand_pen[c] = pen;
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
        } else {
            // prior_kernel / none busy-point exclusion + local penalization (inner-loop timed checkpoints for large B, B02)
            const std::size_t busy_defl_c_mask = (n_busy >= 64) ? 1 : ((n_busy >= 16 || n >= 16) ? 7 : 31);
            for (std::size_t c = 0; c < n_cand; ++c) {
                if (timed && (c & busy_defl_c_mask) == busy_defl_c_mask && budget->deadline_expired()) {
                    res.aborted = true;
                    return res;
                }
                if (buf.cand_picked[c]) continue;
                const double* xc = buf.cand_pool + c * n;
                for (std::size_t r = 0; r < n_busy; ++r) {
                    if (timed && n_busy >= 32 && (r & busy_pen_r_mask) == busy_pen_r_mask && budget->deadline_expired()) {
                        res.aborted = true;
                        return res;
                    }
                    const double* ur = buf.busy_x + r * n;
                    if (batch_coords_equal(xc, ur, n)) {
                        buf.cand_picked[c] = 1;
                        break;
                    }
                    if (apply_prior_pen) {
                        const double k_val = gp.kernel_corr({xc, n}, {ur, n});
                        buf.cand_pen[c] *= std::sqrt(std::max(0.0, 1.0 - k_val * k_val));
                    }
                }
            }
        }
    }

    ++res.slot_select_started;
    for (std::size_t slot = 0; slot < k_req; ++slot) {
        if (slot > 0 && timed && budget->deadline_expired()) {
            ++res.slot_select_cancelled;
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
                    ++res.slot_select_cancelled;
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
                    const std::size_t col = schur_col_offset + s;
                    const double* v_win = buf.cand_v + best_c * gp_cap;
                    const double* wb_win = buf.cand_wb + best_c * q;
                    double* Ls = buf.batch_L + col * q;
                    for (std::size_t r = 0; r < col; ++r) Ls[r] = wb_win[r];
                    const double diag = std::sqrt(diag_sq);
                    Ls[col] = diag;
                    const double inv_diag = 1.0 / diag;

                    // Pass 1 (read-only on cand_var): compute projection weights w_col and verify numerical coherence (C04).
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (timed && (c & schur_mask) == schur_mask && budget->deadline_expired()) {
                            ++res.slot_select_cancelled;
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
                                for (std::size_t r = 0; r < col; ++r) num -= wb_c[(r + 1) % q] * Ls[r];
                            } else if (!(trace && trace->mutate_mode == 2)) {
                                for (std::size_t r = 0; r < col; ++r) num -= wb_c[r] * Ls[r];
                            }
                        } else {
                            for (std::size_t r = 0; r < col; ++r) {
                                if (timed && col >= 64 && (r & 63) == 63 && budget->deadline_expired()) {
                                    ++res.slot_select_cancelled;
                                    ++res.schur_conditioning_cancellations;
                                    res.aborted = true;
                                    return res;
                                }
                                num -= wb_c[r] * Ls[r];
                            }
                        }
                        const double w_s = num * inv_diag;
                        const double raw_var = buf.cand_var[c] - w_s * w_s;
                        if (!std::isfinite(cov_d) || !std::isfinite(w_s) || !std::isfinite(raw_var) || raw_var < -1e-9) {
                            slot_anomaly = true;
                            break;
                        }
                        wb_c[col] = w_s;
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
                            const double w_s = buf.cand_wb[c * q + col];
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
                    prior_penalizes_busy = false;
                    prior_first_selected_slot = s;
                    min_raw_acq = std::numeric_limits<double>::infinity();
                    min_raw_nlcb = std::numeric_limits<double>::infinity();
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        if (timed && (c & defl_mask) == defl_mask && budget->deadline_expired()) {
                            ++res.slot_select_cancelled;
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
                        ++res.slot_select_cancelled;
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
                    ++res.slot_select_cancelled;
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
            // C04 / R2-A01: Deterministic log-space recovery ONLY when all active candidates underflowed
            // to zero under prior_kernel product penalization (preserves 100% bit-identity on non-saturated steps).
            // Reconstructs strictly the factors represented in buf.cand_pen (controlled by prior_penalizes_busy and
            // prior_first_selected_slot so hybrid Schur->prior_kernel fallbacks never double-count Schur-conditioned
            // busy points or earlier Schur-committed slots).
            // Three numerical regimes are explicitly separated:
            //   1) Positive product underflow (zero_factors == 0): exact log-order reconstruction via std::log(1 - k^2).
            //   2) Exact zero kernel factor (1 - k^2 <= 0): tracked via zero_factors and ranked strictly below any
            //      candidate with a strictly positive mathematical product (zero_factors == 0).
            //   3) Regularized plateau escape (all remaining candidates have zero_factors > 0): ranks by fewest
            //      zero factors, then regularized 1e-300 floor log-score, then deterministic lowest candidate index.
            const bool total_prior_sat = apply_prior_pen && best_c != n_cand &&
                ((use_prior_tie && !best_pos_ei && best_tie == 0.0) || (!use_prior_tie && best_val == 0.0));
            if (total_prior_sat) {
                ++res.prior_pen_saturations;
                bool log_inc_busy = prior_penalizes_busy;
                std::size_t log_first_slot = prior_first_selected_slot;
                if constexpr (WithTrace) {
                    // Deliberate negative-test mutation (R2-A01): wrongly re-introduces busy points and earlier Schur slots
                    if (trace && trace->mutate_mode == 8) {
                        log_inc_busy = (buf.n_busy > 0 && buf.busy_x != nullptr);
                        log_first_slot = 0;
                    }
                }
                std::size_t log_best_c = n_cand;
                int log_best_tier = -1; // tie mode: 2=strictly pos EI*pen, 1=zero EI & pos -LCB*pen, 0=regularized zero-factor
                std::size_t log_best_zeros = std::numeric_limits<std::size_t>::max();
                bool log_best_pos_ei = false;
                double log_best_val = -std::numeric_limits<double>::infinity();
                double log_best_tie = -std::numeric_limits<double>::infinity();
                const std::size_t n_pen_terms = (log_inc_busy ? buf.n_busy : 0) +
                                                (res.selected > log_first_slot ? (res.selected - log_first_slot) : 0);
                const std::size_t log_c_mask = (n_pen_terms >= 32) ? 1 : 7;
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (timed && (c & log_c_mask) == log_c_mask && budget->deadline_expired()) {
                        ++res.slot_select_cancelled;
                        res.aborted = true;
                        return res;
                    }
                    if (buf.cand_picked[c]) continue;
                    const double* xc = buf.cand_pool + c * n;
                    double log_pen = 0.0;
                    std::size_t zero_factors = 0;
                    auto accum_log_factor = [&](const double* other) noexcept {
                        const double k_val = gp.kernel_corr({xc, n}, {other, n});
                        const double one_m_k2 = 1.0 - k_val * k_val;
                        if (!(one_m_k2 > 0.0)) {
                            ++zero_factors;
                            log_pen += 0.5 * std::log(1e-300);
                        } else {
                            log_pen += 0.5 * std::log(one_m_k2);
                        }
                    };
                    if (log_inc_busy) {
                        for (std::size_t r = 0; r < buf.n_busy; ++r) {
                            if (timed && buf.n_busy >= 32 && (r & busy_pen_r_mask) == busy_pen_r_mask && budget->deadline_expired()) {
                                ++res.slot_select_cancelled;
                                res.aborted = true;
                                return res;
                            }
                            accum_log_factor(buf.busy_x + r * n);
                        }
                    }
                    for (std::size_t ps = log_first_slot; ps < res.selected; ++ps) {
                        if (timed && res.selected - log_first_slot >= 32 &&
                            ((ps - log_first_slot) & busy_pen_r_mask) == busy_pen_r_mask && budget->deadline_expired()) {
                            ++res.slot_select_cancelled;
                            res.aborted = true;
                            return res;
                        }
                        accum_log_factor(batch_x_out + ps * n);
                    }
                    if (use_prior_tie) {
                        const bool pos_ei = (buf.cand_acq[c] > 0.0);
                        // Preserve exact ordering even for subnormal positive EI values (< 1e-300, Codex #7)
                        const double lv = pos_ei ? (std::log(buf.cand_acq[c]) + log_pen)
                                                 : -std::numeric_limits<double>::infinity();
                        const double lvt = (tie_nlcb_buf[c] > 0.0 ? std::log(tie_nlcb_buf[c]) : std::log(1e-300)) + log_pen;
                        const int tier = (zero_factors == 0) ? (pos_ei ? 2 : 1) : 0;
                        bool take = false;
                        if (log_best_c == n_cand || tier > log_best_tier) {
                            take = true;
                        } else if (tier == log_best_tier) {
                            if (tier == 2) {
                                take = (lv > log_best_val) || (lv == log_best_val && lvt > log_best_tie);
                            } else if (tier == 1) {
                                take = (lvt > log_best_tie);
                            } else {
                                // Tier 0 (regularized plateau escape when all candidates have exact zero kernel factors)
                                if (zero_factors < log_best_zeros) {
                                    take = true;
                                } else if (zero_factors == log_best_zeros) {
                                    if (pos_ei) {
                                        take = !log_best_pos_ei || (lv > log_best_val) || (lv == log_best_val && lvt > log_best_tie);
                                    } else if (!log_best_pos_ei) {
                                        take = (lvt > log_best_tie);
                                    }
                                }
                            }
                        }
                        if (take) {
                            log_best_c = c;
                            log_best_tier = tier;
                            log_best_zeros = zero_factors;
                            log_best_pos_ei = pos_ei;
                            log_best_val = lv;
                            log_best_tie = lvt;
                        }
                    } else {
                        const double lv = (buf.cand_acq[c] > 0.0 ? std::log(buf.cand_acq[c]) : std::log(1e-300)) + log_pen;
                        const int tier = (zero_factors == 0) ? 1 : 0;
                        bool take = false;
                        if (log_best_c == n_cand || tier > log_best_tier) {
                            take = true;
                        } else if (tier == log_best_tier) {
                            if (tier == 1) {
                                take = (lv > log_best_val);
                            } else {
                                take = (zero_factors < log_best_zeros) ||
                                       (zero_factors == log_best_zeros && lv > log_best_val);
                            }
                        }
                        if (take) {
                            log_best_c = c;
                            log_best_tier = tier;
                            log_best_zeros = zero_factors;
                            log_best_val = lv;
                        }
                    }
                }
                if (log_best_c != n_cand) {
                    best_c = log_best_c;
                    best_pos_ei = log_best_pos_ei;
                    best_val = log_best_val;
                    best_tie = log_best_tie;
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
                        ++res.slot_select_cancelled;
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
    BatchSelectTrace* trace = nullptr) {
    return select_batch_from_pool_budget<WithTrace, Budget>(
        gp, div_mode, use_ei, lexicographic_lcb_tiebreak, y_min_w, kappa, n, q, n_cand, k_req,
        min_raw_acq, min_raw_nlcb, buf, batch_x_out, budget, trace);
}

// Preallocated, zero-allocation, non-throwing diagnostic buffer for R2-B01 per-commit ordered trace verification (Codex #7).
struct CommitTraceBuffer {
    std::size_t dim = 0;
    std::size_t capacity = 0;
    std::size_t count = 0;
    bool overflowed = false;
    std::vector<std::uint64_t> seqs;
    std::vector<double> coords;     // [capacity * dim]
    std::vector<double> scores;     // [capacity]
    std::vector<double> best_after; // [capacity]

    CommitTraceBuffer(std::size_t d, std::size_t cap) :
        dim(d), capacity(cap), seqs(cap, 0), coords(checked_mul(cap, d), 0.0), scores(cap, 0.0), best_after(cap, 0.0) {}

    void reset() noexcept {
        count = 0;
        overflowed = false;
    }
    void record(std::uint64_t seq, const double* x, std::size_t n, double score, double best) noexcept {
        if (count >= capacity || n != dim) {
            overflowed = true;
            return;
        }
        seqs[count] = seq;
        std::memcpy(coords.data() + count * dim, x, dim * sizeof(double));
        scores[count] = score;
        best_after[count] = best;
        ++count;
    }
};

struct BatchTestAccessor;

} // namespace detail

// Parallel q-Batch Trust-Region Bayesian Optimizer (TuRBO-q) with Exact Conditioned Posterior Schur-Complement
// Batch Acquisition, Monotonic Token Asynchronous Ask/Tell, and Persistent Worker Pool (V8.0b):
// - Exposes three strictly isolated execution protocols (idle state allows free warm-start tell()/tell_batch()
//   and switching cleanly between any protocol):
//     1) Built-in internal execution: run(budget) and run_parallel(budget, num_threads).
//        * Persistent BatchWorkerPool (V8.0b, enabled by default via cfg.persistent_worker_pool): lazily allocated
//          on first multi-threaded run_parallel() call and reused with zero thread spawns and zero heap allocations
//          across subsequent run_parallel() slices of the same worker count; release early via shutdown_pool().
//        * run() creates and wakes zero worker threads and performs zero hot-loop allocations (a previously
//          created persistent pool from run_parallel() remains quiescent until reused or released via shutdown_pool()).
//     2) Legacy strict ordered synchronous External Ask/Tell protocol:
//        ask() -> tell_batch() (or k ordered tell() calls matching slots 0..k-1 bit-for-bit) -> optional cancel_ask().
//        * Out-of-order, repeated, foreign, or stale observations throw std::invalid_argument before any mutation.
//     3) Asynchronous Token External Ask/Tell protocol (V8.0b):
//        ask_async() / ask_async_batch() -> out-of-order tell(token, score) / try_tell(token, score) / cancel(token) / cancel_all_async().
//        * Every issued proposal receives a process-local, non-persistent monotonic ProposalToken
//          { batch_id, slot, generation, owner_id } uniquely identifying the proposal within the optimizer lifetime
//          (not a secret or distributed persistent token).
//        * Busy-point hallucination: while B > 0 proposals are in-flight, new GP-backed proposals condition on
//          ALL in-flight busy points U (exact joint (M+B+k) Kriging-Believer Schur conditioning under posterior_schur,
//          prior-kernel local penalization with deterministic log-space saturation tie-break under prior_kernel,
//          and coordinate deduplication under none).
//        * Resilient late-reply handling & cross-instance isolation (A01): tell(token, score) throws std::invalid_argument
//          without mutation on any non-active/foreign/forged token; try_tell(token, score) classifies the token first and
//          safely ignores completed, cancelled, or retired replies (returning AsyncTellStatus and incrementing only
//          async_stale_ignored without mutating archive, incumbent, TR, sync, or internal state — EVEN after transitioning
//          to sync ask() or internal run()), while still throwing on invalid/forged tokens or non-finite scores.
//        * Out-of-order LHS cancellations are deterministically re-queued (bounded zero-allocation retry queue;
//          inductive conservation invariant active_lhs + lhs_retry_.size() <= schur_q_ strictly enforced without silent drop)
//          so no LHS design point is skipped or duplicated, even when switching back to sync modes.
//        * Async TuRBO trust-region updates trigger once per batch-equivalent window of q non-LHS completions
//          (cancelled proposals never shrink the trust region). Entering run(), run_parallel(), or opening a sync
//          ask() batch resets any leftover partial async TR window (A02); temporary idle periods inside a pure
//          async workflow preserve the window.
//        * Async anti-starvation (B05): a screening/conditioning deadline abort arms one fallback proposal attempt
//          (fallback_next_step_ is cleared upon fallback token emission, NOT completion); cancelling the fallback
//          returns to normal acquisition on the next call.
//     * Mixing active internal, synchronous external, and asynchronous token modes throws std::logic_error
//       (except late-reply try_tell() on genuinely retired/completed/cancelled tokens, A01).
// - Diversity selection modes (V8.0a/V8.0b):
//     * prior_kernel (default, V7 compatibility; A01): approximate local penalization prod_{r < j} sqrt(max(0, 1 - k(x_c, x_r)^2))
//       with deterministic log-space rescore only upon total underflow saturation across all active candidates (C04);
//       avoids allocating Schur buffers cand_v_, cand_wb_, batch_L_, busy_v_, cand_var_tmp_.
//     * posterior_schur (opt-in): exact greedy Kriging-Believer conditioned posterior variance update (NOT joint Monte-Carlo q-EI, D01).
//       Caches v_D(x_c) = L_D^{-1} k(x_c, X_D) once during screening and incrementally updates v_{D U U U S}(x_c)
//       via a schur_q x schur_q block Cholesky factor L_{U U S} of (Sigma_D(U U S, U U S) + sigma_n^2 I).
//       On numerical anomaly (raw_var < -1e-9 or non-finite projection), executes an atomic two-pass deterministic
//       hybrid fallback to prior_kernel penalization, incrementing schur_numerical_fallbacks.
//     * none: ablation without inter-slot penalization (exact pairwise coordinate distinctness still enforced).
// - Preserves pending internal batches across split Budget(work) calls and across exceptions/nonfinite failures:
//   * Fixed-work runs produce BIT-FOR-BIT IDENTICAL ordered commit trajectories across any chunking and num_threads >= 1
//     for deterministic, thread-safe, thread-identity-independent objectives under the same compilation and FP environment (D03, D05).
//   * Timed run_parallel() enforces a cooperative wave-level deadline contract (R2-A04): at most one parallel wave of
//     min(remaining_slots, effective_threads) slots is reserved per deadline check; no new wave is reserved after
//     expiration is observed.
// - Thread-safety & resource contract (D03, D04, D05): BatchBayesOpt is non-copyable and non-movable (owns persistent
//   worker threads and unique token owner_id); run_parallel() requires a thread-safe reentrant const Problem::evaluate()
//   independent of thread-local state or thread identity; BatchBayesOpt itself (including token/view queries) is NOT
//   concurrently reentrant across calls without external synchronization.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class BatchBayesOpt {
    friend struct detail::BatchTestAccessor;
    struct AsyncSlot {
        ProposalToken token{};
        std::size_t lhs_raw_idx = 0;
        bool active = false;
        bool from_lhs = false;
        bool is_fallback = false;
    };
    struct RetiredTokenEntry {
        ProposalToken token{};
        AsyncTokenState state = AsyncTokenState::invalid;
    };
    static constexpr std::size_t kRetiredRingCap = 1024; // Power-of-two O(1) bounded history ring (zero hot-loop allocs)

    ContinuousProblem& problem_;
    BatchBayesOptConfig cfg_;
    Random rng_;
    std::uint64_t instance_id_ = 0;
    std::size_t n_, q_, max_in_flight_, schur_q_, init_n_, init_asked_ = 0;
    RankGpModel gp_;
    RankGpModel::QueryScratch q_scratch_;
    RankGpModel::BlockScratch block_q_;
    std::vector<double> cand_pool_, cand_acq_, cand_pen_, best_;
    std::vector<double> cand_mu_, cand_var_, cand_var_tmp_, cand_v_, cand_wb_, batch_L_, tile_mu_, tile_var_;
    std::vector<double> busy_x_, busy_mu_, busy_var_, busy_v_;
    std::vector<double> batch_x_, batch_scores_;
    std::vector<std::uint8_t> cand_picked_, batch_valid_, lhs_is_dup_;
    std::vector<std::size_t> lhs_perm_, lhs_retry_, wave_slots_, busy_order_;
    std::vector<double> lhs_grid_;
    double best_score_;
    // noisy_observations only: scratch copy of gp_ fitted by refresh_incumbent(), and the incumbent it found. The search
    // never reads them, so refreshing cannot change the trajectory. The next successful fit of gp_ supersedes them.
    std::optional<RankGpModel> report_gp_;
    std::vector<double> report_best_;
    double report_score_ = 0.0;
    std::uint64_t report_evaluations_ = 0; // Value of `evaluations` at the last refresh
    bool report_valid_ = false;
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0, fallback_pending_ = 0;

    // Internal run()/run_parallel() pending batch state (never mixed with external sync or async Ask/Tell)
    std::size_t pending_k_ = 0, pending_done_ = 0;
    double pending_prev_best_ = 0.0;
    bool pending_had_best_ = false, pending_from_lhs_ = false;

    // Legacy synchronous External Ask/Tell active batch state (at most one active external batch at a time)
    std::vector<double> ext_batch_x_;
    std::vector<std::size_t> ext_lhs_slot_start_;
    bool ext_active_ = false, ext_from_lhs_ = false, ext_had_best_ = false;
    std::size_t ext_k_ = 0, ext_received_ = 0, ext_prev_init_asked_ = 0, ext_lhs_from_retry_cnt_ = 0;
    double ext_prev_best_ = 0.0;

    // Asynchronous Token External Ask/Tell state (V8.0b, zero hot-loop allocations)
    std::vector<AsyncSlot> async_slots_;
    std::vector<double> async_slot_x_;
    std::vector<std::size_t> async_tmp_lhs_idx_;
    std::vector<RetiredTokenEntry> async_retired_;
    std::size_t async_in_flight_ = 0;
    std::uint64_t async_next_batch_id_ = 0;
    std::uint64_t async_next_gen_ = 0;
    std::uint64_t async_retire_seq_ = 0; // Monotonic FIFO retirement count (prevents slow completions from evicting recent retirements)
    std::size_t async_tr_window_count_ = 0;
    bool async_tr_window_improved_ = false;

    bool lhs_built_ = false, has_best_ = false, improved_since_fit_ = false, fallback_next_step_ = false;
    bool model_incumbent_ = false; // noisy_observations only: best_ comes from a fitted model
    bool batch_improved_ = false; // An observation of the current batch beat the incumbent (trust-region success in noisy mode)
    bool force_pre_publish_abort_once_ = false; // White-box deterministic test hook for B01 rollback verification
    int lcb_tiebreak_override_ = -1; // -1 => auto (true for posterior_schur, false for prior_kernel/none); 0/1 => D02/R2-C03 ablation
    // R2-B01: Opt-in per-commit ordered trajectory tracking (disabled by default: 0 allocs, 0 overhead in production;
    // when attached, CommitTraceBuffer is preallocated and strictly noexcept so tracing can never abort a commit, Codex #7).
    bool track_commit_order_ = false;
    std::uint64_t commit_order_fp_ = 14695981039346656037ULL;
    std::uint64_t commit_order_count_ = 0;
    detail::CommitTraceBuffer* commit_trace_sink_ = nullptr;

    // Fine-grained internal phase counters for B03/C04 qualification (exposed via detail::BatchTestAccessor)
    std::uint64_t busy_screening_started_ = 0;
    std::uint64_t busy_screening_completed_ = 0;
    std::uint64_t busy_screening_cancelled_ = 0;
    std::uint64_t busy_factor_started_ = 0;
    std::uint64_t busy_factor_completed_ = 0;
    std::uint64_t busy_factor_cancelled_ = 0;
    std::uint64_t busy_proj_started_ = 0;
    std::uint64_t busy_proj_completed_ = 0;
    std::uint64_t busy_proj_cancelled_ = 0;
    std::uint64_t busy_commit_completed_ = 0;
    std::uint64_t slot_select_started_ = 0;
    std::uint64_t slot_select_cancelled_ = 0;
    std::uint64_t prior_pen_saturations_ = 0;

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

    // Returns true when the observation beats the incumbent.
    bool commit_sample_validated(View<const double> x, double score) {
        ensure_lhs();
        gp_.add_sample(x, orient(score));
        ++evaluations;
        if (fallback_pending_ > 0) {
            --fallback_pending_;
            ++fallback_evals;
            fallback_next_step_ = false;
        }
        const bool improved = !has_best_ || better(score, best_score_);
        if (improved) {
            // Noisy mode: once a model has been fitted, one lucky draw does not replace the incumbent, even if a deadline
            // has cancelled a later fit (gp_ not ready). It still counts as trust-region progress and requests a refit,
            // which then picks the point of best posterior mean.
            if (!cfg_.noisy_observations || !model_incumbent_) {
                best_score_ = score;
                copy(x, {best_.data(), n_});
                has_best_ = true;
            }
            improved_since_fit_ = true;
            batch_improved_ = true;
        }
        if (track_commit_order_) {
            auto fnv = [](std::uint64_t h, std::uint64_t v) noexcept -> std::uint64_t {
                h ^= v;
                h *= 1099511628211ULL;
                return h;
            };
            auto dbl_bits = [](double v) noexcept -> std::uint64_t {
                std::uint64_t u = 0;
                std::memcpy(&u, &v, sizeof(u));
                return u;
            };
            commit_order_fp_ = fnv(commit_order_fp_, commit_order_count_);
            for (std::size_t d = 0; d < n_; ++d) commit_order_fp_ = fnv(commit_order_fp_, dbl_bits(x[d]));
            commit_order_fp_ = fnv(commit_order_fp_, dbl_bits(score));
            commit_order_fp_ = fnv(commit_order_fp_, dbl_bits(best_score_));
            if (commit_trace_sink_) {
                commit_trace_sink_->record(commit_order_count_, x.data, n_, score, best_score_);
            }
            ++commit_order_count_;
        }
        return improved;
    }

    // Reads the archived point of best posterior mean and its observed score from a fitted model.
    static bool read_posterior_incumbent(const RankGpModel& gp, std::vector<double>& x_out, double& score_out) {
        if (!gp.best_posterior_point({x_out.data(), x_out.size()})) return false;
        score_out = orient(gp.best_posterior_oriented_y());
        return true;
    }

    // Like BayesOpt, fixed-work runs report an incumbent that accounts for their last evaluations; timed runs do not
    // start a fit past their deadline.
    void refresh_after_run(const Budget& budget) {
        if (cfg_.noisy_observations && !budget.is_timed()) (void)refresh_incumbent();
    }

    // LHS retry queue conservation invariant (A04):
    // Let A_lhs be the number of currently active LHS slots across the sole active protocol (sync ext batch or async slots).
    // Inductive proof that A_lhs + lhs_retry_.size() <= schur_q_ = max(q_, max_in_flight_) holds at every transition:
    //   1) Initial state: A_lhs = 0, |lhs_retry_| = 0 => sum = 0 <= schur_q_.
    //   2) ask_internal() Phase 1 drains lhs_retry_ completely BEFORE advancing init_asked_:
    //      - If |lhs_retry_| >= k_req: k_req indices move from lhs_retry_ to active slots => sum unchanged.
    //      - If |lhs_retry_| < k_req: |lhs_retry_| becomes 0 and active LHS becomes <= active protocol cap <= schur_q_.
    //   3) Async cancel / cancel_all / sync partial rollback / B01 timed rollback only push indices that were just active
    //      (sync cursor slots roll back into init_asked_, not lhs_retry_) => sum unchanged or strictly decreased.
    //   4) Completions (tell / try_tell / tell_batch / run) strictly decrease A_lhs => sum decreases.
    // Never silently drop an LHS index if a future bug violates this invariant: Debug builds trap via assert(),
    // non-noexcept callers throw std::logic_error, and noexcept sync cancel_ask() fails fast via std::terminate().
    void push_lhs_retry(std::size_t raw_idx) {
        auto it = std::lower_bound(lhs_retry_.begin(), lhs_retry_.end(), raw_idx);
        const bool is_dup = (it != lhs_retry_.end() && *it == raw_idx);
        assert(!is_dup && "BatchBayesOpt internal invariant violated: duplicate LHS retry index");
        if (is_dup) {
            throw std::logic_error("BatchBayesOpt internal invariant violated: duplicate LHS retry index");
        }
        const bool has_cap = (lhs_retry_.size() < lhs_retry_.capacity());
        assert(has_cap && "BatchBayesOpt internal invariant violated: lhs_retry_ capacity exceeded");
        if (!has_cap) {
            throw std::logic_error("BatchBayesOpt internal invariant violated: lhs_retry_ capacity exceeded");
        }
        lhs_retry_.insert(it, raw_idx);
    }

    void reset_async_tr_window() noexcept {
        async_tr_window_count_ = 0;
        async_tr_window_improved_ = false;
    }

    void record_retired_token(ProposalToken tok, AsyncTokenState state) noexcept {
        async_retired_[async_retire_seq_++ & (kRetiredRingCap - 1)] = RetiredTokenEntry{tok, state};
    }

    void finish_batch_improved(bool improved, bool from_lhs) noexcept {
        ++batches_completed;
        if (from_lhs) return;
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

    void finish_batch(bool had_best_before, double prev_best, bool from_lhs) noexcept {
        const bool improved = cfg_.noisy_observations ? batch_improved_
                                                      : (!had_best_before || better(best_score_, prev_best));
        finish_batch_improved(improved, from_lhs);
    }

    void drain_valid_internal_prefix() {
        if (pending_k_ == 0) return;
        bool drained_any = false;
        while (pending_done_ < pending_k_ && batch_valid_[pending_done_]) {
            if (!drained_any) {
                reset_async_tr_window(); // R2-E01: internal commit work actually undertaken
                drained_any = true;
            }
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
                             bool& from_lhs, std::size_t* lhs_slot_start_out = nullptr,
                             std::size_t* lhs_from_retry_cnt_out = nullptr,
                             const double* busy_x_ptr = nullptr, std::size_t n_busy = 0,
                             bool is_async_call = false, bool* out_is_fallback = nullptr) {
        from_lhs = false;
        if (lhs_from_retry_cnt_out) *lhs_from_retry_cnt_out = 0;
        if (out_is_fallback) *out_is_fallback = false;
        ensure_lhs();

        // Phase 1: Initial LHS design points (drains deterministic out-of-order async retry queue first,
        // then advances raw LHS cursor; uses precomputed exact bit-for-bit prior LHS deduplication;
        // falls through cleanly to Phase 2 if only duplicates remain).
        if (!lhs_retry_.empty() || init_asked_ < init_n_) {
            if (budget && budget->deadline_expired()) return 0;
            std::size_t selected = 0;
            std::size_t retry_taken = 0;
            while (!lhs_retry_.empty() && selected < k_req) {
                const std::size_t raw_idx = lhs_retry_.front();
                lhs_retry_.erase(lhs_retry_.begin());
                if (lhs_slot_start_out) lhs_slot_start_out[selected] = raw_idx;
                copy(View<const double>{lhs_grid_.data() + raw_idx * n_, n_},
                     View<double>{batch_x_out.data + selected * n_, n_});
                ++selected;
                ++retry_taken;
            }
            while (init_asked_ < init_n_ && selected < k_req) {
                const std::size_t raw_idx = init_asked_;
                ++init_asked_;
                if (lhs_is_dup_[raw_idx]) continue;
                if (lhs_slot_start_out) lhs_slot_start_out[selected] = raw_idx;
                copy(View<const double>{lhs_grid_.data() + raw_idx * n_, n_},
                     View<double>{batch_x_out.data + selected * n_, n_});
                ++selected;
            }
            if (lhs_from_retry_cnt_out) *lhs_from_retry_cnt_out = retry_taken;
            if (selected > 0) {
                from_lhs = true;
                return selected;
            }
        }

        // Phase 2: Interruptible GP refit + correlation-penalized / Schur-conditioned distinct q-batch selection
        // Async calls NEVER emit a proposal when passed an already-expired budget (even on fallback_next_step_;
        // arms/preserves pending fallback for a subsequent usable budget).
        if (is_async_call && budget && budget->deadline_expired()) {
            fallback_next_step_ = true;
            ++abandoned_steps;
            return 0;
        }
        const bool bypass_surr = fallback_next_step_;
        if (!bypass_surr && gp_.size() >= 4 &&
            (!gp_.ready() || gp_.samples_since_fit() >= cfg_.refit_interval ||
             (cfg_.refit_on_improvement && improved_since_fit_))) {
            ++gp_fit_attempts;
            const FitStatus fst = gp_.fit_status(budget);
            if (fst == FitStatus::success) {
                ++gp_fits;
                improved_since_fit_ = false;
                if (cfg_.noisy_observations && read_posterior_incumbent(gp_, best_, best_score_)) {
                    has_best_ = true;
                    model_incumbent_ = true;
                    report_valid_ = false;
                }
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
        const std::size_t n_cand = bypass_surr ? std::min(cfg_.candidates_per_step, k_req + n_busy)
                                               : cfg_.candidates_per_step;
        const bool use_ei = ((batches_completed & 3) != 3);
        const double kappa = 0.5 + 1.5 * rng_.unit();
        const BatchDiversityMode div_mode = effective_diversity_mode();
        const bool use_schur = !bypass_surr && gp_.ready() && (div_mode == BatchDiversityMode::posterior_schur);
        const bool need_cand_v = use_schur && (k_req > 1 || n_busy > 0);
        const std::size_t gp_cap = gp_.capacity();
        const std::size_t m_fit = gp_.fitted_size();
        const bool timed = (budget != nullptr && budget->is_timed());
        const std::size_t tile_cap = RankGpModel::adaptive_tile_cap(m_fit, timed);
        const double y_min_w = cfg_.noisy_observations ? gp_.best_posterior_mean() : gp_.y_min_warped();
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
                    if (need_cand_v) {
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
                            if (need_cand_v) {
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
            if (use_schur && n_busy > 0 && busy_x_ptr != nullptr) {
                // Compute whitened vectors v_D(u_r) and latent variances for all in-flight busy points U
                // via interruptible block TRSM tiles (zero heap allocations).
                ++busy_screening_started_;
                for (std::size_t b0 = 0; b0 < n_busy; b0 += tile_cap) {
                    if (timed && budget->deadline_expired()) {
                        ++busy_screening_cancelled_;
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return 0;
                    }
                    const std::size_t b_cnt = std::min(tile_cap, n_busy - b0);
                    ++tiles_started;
                    if (!gp_.predict_block_with_v_status(
                            {busy_x_ptr + b0 * n_, b_cnt * n_}, b_cnt,
                            {busy_mu_.data() + b0, b_cnt}, {busy_var_.data() + b0, b_cnt},
                            {busy_v_.data() + b0 * gp_cap, b_cnt * gp_cap}, gp_cap, block_q_, budget)) {
                        ++tiles_cancelled;
                        ++busy_screening_cancelled_;
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return 0;
                    }
                    ++tiles_completed;
                    surrogate_queries += b_cnt;
                    for (std::size_t b = 0; b < b_cnt; ++b) {
                        const std::size_t r = b0 + b;
                        if (!std::isfinite(busy_var_[r]) || busy_var_[r] < 0.0) busy_var_[r] = 0.0;
                    }
                }
                ++busy_screening_completed_;
            }
            if (use_schur) ++schur_screenings_completed;
        }

        if (bypass_surr || !gp_.ready()) {
            if (is_async_call && budget && budget->deadline_expired()) {
                fallback_next_step_ = true;
                ++abandoned_steps;
                return 0;
            }
            std::size_t selected = 0;
            const std::size_t fb_mask = (n_busy >= 32) ? 3 : 15;
            for (std::size_t b = 0; b < n_cand && selected < k_req; ++b) {
                if (is_async_call && timed && (b & fb_mask) == fb_mask && budget->deadline_expired()) {
                    fallback_next_step_ = true;
                    ++abandoned_steps;
                    return 0;
                }
                if (cand_picked_[b]) continue;
                const double* xb = cand_pool_.data() + b * n_;
                bool dup = false;
                for (std::size_t r = 0; r < n_busy; ++r) {
                    if (coord_equal(xb, busy_x_ptr + r * n_)) { dup = true; break; }
                }
                if (dup) continue;
                for (std::size_t s = 0; s < selected; ++s) {
                    if (coord_equal(xb, batch_x_out.data + s * n_)) { dup = true; break; }
                }
                if (dup) continue;
                copy(View<const double>{xb, n_}, View<double>{batch_x_out.data + selected * n_, n_});
                ++selected;
            }
            if (selected == 0) {
                if (n_busy > 0 && busy_x_ptr != nullptr) {
                    // Relax archive-duplicate filtering while STRICTLY preserving busy-point exclusion;
                    // if every candidate in the pool duplicates an active busy point, return 0.
                    for (std::size_t b = 0; b < n_cand; ++b) {
                        if (is_async_call && timed && (b & fb_mask) == fb_mask && budget->deadline_expired()) {
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return 0;
                        }
                        const double* xb = cand_pool_.data() + b * n_;
                        bool dup_busy = false;
                        for (std::size_t r = 0; r < n_busy; ++r) {
                            if (coord_equal(xb, busy_x_ptr + r * n_)) { dup_busy = true; break; }
                        }
                        if (!dup_busy) {
                            copy(View<const double>{xb, n_}, View<double>{batch_x_out.data, n_});
                            selected = 1;
                            break;
                        }
                    }
                    if (selected == 0) return 0;
                } else {
                    copy(View<const double>{cand_pool_.data(), n_}, View<double>{batch_x_out.data, n_});
                    selected = 1;
                }
            }
            if (is_async_call) {
                if (bypass_surr) {
                    if (out_is_fallback) *out_is_fallback = true;
                    fallback_next_step_ = false;
                }
            } else {
                if (bypass_surr) fallback_pending_ = selected;
                if (!budget) fallback_next_step_ = false;
            }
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
        sbuf.busy_x = (n_busy > 0) ? busy_x_ptr : nullptr;
        sbuf.busy_var = (use_schur && n_busy > 0 && !busy_var_.empty()) ? busy_var_.data() : nullptr;
        sbuf.busy_v = (use_schur && n_busy > 0 && !busy_v_.empty()) ? busy_v_.data() : nullptr;
        sbuf.n_busy = n_busy;
        sbuf.cand_var_tmp = cand_var_tmp_.empty() ? nullptr : cand_var_tmp_.data();

        const detail::BatchSelectResult sres = detail::select_batch_from_pool<false>(
            gp_, div_mode, use_ei, lexicographic_lcb_tiebreak, y_min_w, kappa,
            n_, schur_q_, n_cand, k_req,
            std::isfinite(min_raw_acq) ? min_raw_acq : 0.0,
            std::isfinite(min_raw_nlcb) ? min_raw_nlcb : 0.0,
            sbuf, batch_x_out.data, budget, nullptr);
        schur_numerical_fallbacks += sres.schur_numerical_fallbacks;
        schur_selection_entries += sres.schur_selection_entries;
        schur_slots_selected += sres.schur_slots_selected;
        schur_updates_started += sres.schur_updates_started;
        schur_updates_completed += sres.schur_updates_completed;
        schur_conditioning_cancellations += sres.schur_conditioning_cancellations;
        busy_schur_updates_started += sres.busy_schur_updates_started;
        busy_schur_updates_completed += sres.busy_schur_updates_completed;
        busy_factor_started_ += sres.busy_factor_started;
        busy_factor_completed_ += sres.busy_factor_completed;
        busy_factor_cancelled_ += sres.busy_factor_cancelled;
        busy_proj_started_ += sres.busy_proj_started;
        busy_proj_completed_ += sres.busy_proj_completed;
        busy_proj_cancelled_ += sres.busy_proj_cancelled;
        busy_commit_completed_ += sres.busy_commit_completed;
        slot_select_started_ += sres.slot_select_started;
        slot_select_cancelled_ += sres.slot_select_cancelled;
        prior_pen_saturations_ += sres.prior_pen_saturations;
        if (sres.aborted) {
            fallback_next_step_ = true;
            ++abandoned_steps;
            return 0;
        }
        std::size_t selected = sres.selected;
        if (selected == 0) {
            if (n_busy > 0 && busy_x_ptr != nullptr) {
                // Relax archive-duplicate filtering while STRICTLY preserving busy-point exclusion;
                // if every candidate in the pool duplicates an active busy point, return 0.
                const std::size_t fb_mask = (n_busy >= 32) ? 3 : 15;
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (timed && (c & fb_mask) == fb_mask && budget->deadline_expired()) {
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return 0;
                    }
                    const double* xc = cand_pool_.data() + c * n_;
                    bool dup_busy = false;
                    for (std::size_t r = 0; r < n_busy; ++r) {
                        if (coord_equal(xc, busy_x_ptr + r * n_)) { dup_busy = true; break; }
                    }
                    if (!dup_busy) {
                        copy(View<const double>{xc, n_}, View<double>{batch_x_out.data, n_});
                        selected = 1;
                        break;
                    }
                }
                if (selected == 0) return 0;
            } else {
                // Fallback if every pool candidate was filtered as an archive duplicate
                copy(View<const double>{cand_pool_.data(), n_}, View<double>{batch_x_out.data, n_});
                selected = 1;
            }
        }
        if (n_busy > 0 && selected > 0) {
            ++async_busy_conditionings;
        }
        return selected;
    }

    // Persistent reusable fixed-size worker pool (V8.0b): lazily initialized on first run_parallel() call,
    // reused with zero thread spawn and zero heap allocations across subsequent run_parallel() slices of matching size.
    // Exception-safe constructor: joins all already-started workers if any thread spawn throws.
    // Quiescent between eval_wave() calls (all pointers cleared before return/rethrow; zero busy-waiting).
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

        std::size_t worker_count() const noexcept { return workers.size(); }

        void shutdown() noexcept {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv_start.notify_all();
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
            workers.clear();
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
            if (k == 1) {
                const std::size_t slot = slots[0];
                ++out_attempts;
                double sc = 0.0;
                try {
                    sc = invoke_eval_const(p, View<const double>{x_ptr + slot * d, d});
                } catch (...) {
                    ++out_failed;
                    throw;
                }
                if (!std::isfinite(sc)) {
                    ++out_failed;
                    throw std::domain_error("nonfinite BatchBayesOpt fitness");
                }
                s_ptr[slot] = sc;
                v_ptr[slot] = 1;
                ++out_succeeded;
                return;
            }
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
            std::exception_ptr exc = std::move(first_exc);
            const bool nonfinite = any_nonfinite;
            prob = nullptr;
            bx = nullptr;
            scores = nullptr;
            valid = nullptr;
            slot_list = nullptr;
            first_exc = nullptr;
            any_nonfinite = false;
            lk.unlock();
            if (exc) std::rethrow_exception(exc);
            if (nonfinite) throw std::domain_error("nonfinite BatchBayesOpt fitness");
        }

        ~BatchWorkerPool() { shutdown(); }
    };

    // Declared last among data members so worker threads are always joined first on destruction.
    std::unique_ptr<BatchWorkerPool> pool_;

    void run_parallel_with_pool(Budget& budget, std::size_t effective_threads, BatchWorkerPool& pool) {
        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                bool from_lhs = false;
                const std::size_t k = ask_internal({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr, from_lhs);
                if (k == 0) return;
                reset_async_tr_window(); // R2-E01: genuine transition once internal batch is produced
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
                pending_from_lhs_ = from_lhs;
                batch_improved_ = false;
                std::fill(batch_valid_.begin(), batch_valid_.begin() + k, 0);
            }

            while (pending_done_ < pending_k_) {
                // Commit any contiguous prefix of slots already evaluated successfully in a prior wave
                while (pending_done_ < pending_k_ && batch_valid_[pending_done_]) {
                    reset_async_tr_window();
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
                reset_async_tr_window(); // R2-E01: genuine transition once internal evaluation wave is dispatched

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

    void rollback_ext_lhs_from(std::size_t accepted_k) noexcept {
        if (!ext_from_lhs_ || accepted_k >= ext_k_) return;
        for (std::size_t s = accepted_k; s < ext_lhs_from_retry_cnt_; ++s) {
            push_lhs_retry(ext_lhs_slot_start_[s]);
        }
        if (ext_lhs_from_retry_cnt_ < ext_k_) {
            const std::size_t first_cursor_unrec = std::max(accepted_k, ext_lhs_from_retry_cnt_);
            if (first_cursor_unrec == ext_lhs_from_retry_cnt_) {
                init_asked_ = ext_prev_init_asked_;
            } else if (first_cursor_unrec < ext_k_) {
                init_asked_ = ext_lhs_slot_start_[first_cursor_unrec];
            }
        }
    }

public:
    std::uint64_t evaluations = 0;           // Total committed observations (internal_evaluations + external_observations)
    std::uint64_t internal_evaluations = 0;  // Observations committed via run()/run_parallel()
    std::uint64_t external_observations = 0; // Observations committed via tell()/tell_batch()/try_tell()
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
    std::uint64_t busy_schur_updates_started = 0;
    std::uint64_t busy_schur_updates_completed = 0;
    std::uint64_t async_proposals_issued = 0;
    std::uint64_t async_completions = 0;
    std::uint64_t async_cancellations = 0;
    std::uint64_t async_stale_ignored = 0;
    std::uint64_t async_busy_conditionings = 0;
    std::uint64_t pool_spawns = 0;
    std::uint64_t pool_reuses = 0;

    BatchBayesOpt(const BatchBayesOpt&) = delete;
    BatchBayesOpt& operator=(const BatchBayesOpt&) = delete;
    BatchBayesOpt(BatchBayesOpt&&) = delete;
    BatchBayesOpt& operator=(BatchBayesOpt&&) = delete;

    BatchBayesOpt(ContinuousProblem& problem, std::uint64_t seed, BatchBayesOptConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        instance_id_(detail::next_batch_optimizer_id()),
        n_(problem.size()), q_(cfg.batch_size),
        max_in_flight_(cfg.max_in_flight ? cfg.max_in_flight : cfg.batch_size),
        schur_q_(std::max(q_, max_in_flight_)),
        init_n_(cfg.init_samples ? cfg.init_samples
                                 : std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(problem.size(), 20) + 2))),
        gp_(std::max<std::size_t>(1, problem.size()),
            SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, 1.0,
                            cfg.noisy_observations ? 0.15 : 1e-5, true, cfg.ard_refit_interval}),
        q_scratch_(gp_.make_query_scratch()),
        block_q_(gp_.make_block_scratch()),
        tr_radius_(cfg.init_trust_radius) {
        const bool valid_div_mode =
            cfg.diversity_mode == BatchDiversityMode::posterior_schur ||
            cfg.diversity_mode == BatchDiversityMode::prior_kernel ||
            cfg.diversity_mode == BatchDiversityMode::none;
        if (!n_ || !q_ || q_ > 256 || !max_in_flight_ || max_in_flight_ > 256 ||
            init_n_ > (std::size_t(1) << 24) || cfg.candidates_per_step < schur_q_ ||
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
            if (schur_q_ > 1) {
                cand_var_tmp_.assign(cfg_.candidates_per_step, 0.0);
                cand_v_.assign(detail::checked_mul(cfg_.candidates_per_step, gp_.capacity()), 0.0);
                cand_wb_.assign(detail::checked_mul(cfg_.candidates_per_step, schur_q_), 0.0);
                batch_L_.assign(detail::checked_mul(schur_q_, schur_q_), 0.0);
                busy_mu_.assign(max_in_flight_, 0.0);
                busy_var_.assign(max_in_flight_, 1.0);
                busy_v_.assign(detail::checked_mul(max_in_flight_, gp_.capacity()), 0.0);
            }
        }
        busy_x_.assign(detail::checked_mul(max_in_flight_, n_), 0.0);
        busy_order_.assign(max_in_flight_, 0);
        batch_x_.assign(detail::checked_mul(q_, n_), 0.0);
        ext_batch_x_.assign(detail::checked_mul(q_, n_), 0.0);
        ext_lhs_slot_start_.assign(q_, 0);
        batch_scores_.assign(q_, 0.0);
        batch_valid_.assign(q_, 0);
        wave_slots_.assign(q_, 0);
        best_.assign(n_, 0.0);
        if (cfg_.noisy_observations) {
            report_gp_.emplace(gp_);
            report_best_.assign(n_, 0.0);
        }
        lhs_perm_.assign(init_n_, 0);
        lhs_is_dup_.assign(init_n_, 0);
        lhs_retry_.reserve(schur_q_);
        lhs_grid_.assign(detail::checked_mul(init_n_, n_), 0.0);
        async_slots_.assign(max_in_flight_, AsyncSlot{});
        async_slot_x_.assign(detail::checked_mul(max_in_flight_, n_), 0.0);
        async_tmp_lhs_idx_.assign(max_in_flight_, 0);
        async_retired_.assign(kRetiredRingCap, RetiredTokenEntry{});
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    bool has_pending_internal() const noexcept { return pending_k_ > pending_done_; }
    bool has_active_external() const noexcept { return ext_active_; }
    bool has_active_async() const noexcept { return async_in_flight_ > 0; }
    std::size_t active_external_remaining() const noexcept { return ext_active_ ? (ext_k_ - ext_received_) : 0; }
    std::size_t async_in_flight() const noexcept { return async_in_flight_; }
    std::size_t max_in_flight() const noexcept { return max_in_flight_; }
    std::size_t async_available_slots() const noexcept { return max_in_flight_ - async_in_flight_; }
    std::uint64_t instance_id() const noexcept { return instance_id_; }

    // Explicitly shuts down and releases the persistent worker pool (safe/idempotent; also called automatically on destruction).
    void shutdown_pool() noexcept {
        if (pool_) {
            pool_->shutdown();
            pool_.reset();
        }
    }
    bool has_active_pool() const noexcept { return pool_ != nullptr; }
    std::size_t pool_worker_count() const noexcept { return pool_ ? pool_->worker_count() : 0; }

    // Queries the lifecycle state of a ProposalToken without mutating optimizer state.
    // - Process-local, non-secret correlation identity (A05): NOT valid across process restarts.
    // - O(1) fast path for active tokens (arbitrarily long-running active tokens stay active indefinitely).
    // - Exact forgery detection across all active tokens and the most recent 1,024 FIFO-retired tokens
    //   (indexed by monotonic retirement order so completing a slow token never evicts recent retirements).
    // - Beyond the 1,024-entry FIFO retirement window, enforces structural monotonicity bounds (sufficient to
    //   reject cross-instance, future, out-of-range, or structurally impossible tokens and guarantee zero archive
    //   mutation), but does NOT prove an exact historical field combination was issued: a structurally plausible
    //   modified old token evicted beyond 1,024 retirements may classify as `retired` (stale, ignored without mutation).
    AsyncTokenState token_state(ProposalToken tok) const noexcept {
        if (!tok.valid() || tok.owner_id != instance_id_ || tok.slot >= max_in_flight_ ||
            tok.batch_id > async_next_batch_id_ || tok.generation > async_next_gen_ ||
            tok.batch_id > tok.generation ||
            ((tok.generation - 1) / max_in_flight_) >= tok.batch_id ||
            (tok.generation - tok.batch_id) > (async_next_gen_ - async_next_batch_id_)) {
            return AsyncTokenState::invalid;
        }
        const AsyncSlot& sl = async_slots_[tok.slot];
        if (sl.active && sl.token == tok) return AsyncTokenState::active;
        // Detect forged slot/batch_id reusing an active generation
        for (std::size_t s = 0; s < max_in_flight_; ++s) {
            if (async_slots_[s].active && async_slots_[s].token.generation == tok.generation) {
                return AsyncTokenState::invalid;
            }
        }
        const std::size_t n_ret = static_cast<std::size_t>(std::min<std::uint64_t>(async_retire_seq_, kRetiredRingCap));
        for (std::size_t i = 0; i < n_ret; ++i) {
            const RetiredTokenEntry& re = async_retired_[i];
            if (re.token.generation == tok.generation) {
                return (re.token == tok) ? re.state : AsyncTokenState::invalid;
            }
        }
        if (async_retire_seq_ <= kRetiredRingCap) {
            // No retirement has ever been evicted yet -> an unseen token was never issued!
            return AsyncTokenState::invalid;
        }
        return AsyncTokenState::retired;
    }

    bool is_token_active(ProposalToken tok) const noexcept {
        return token_state(tok) == AsyncTokenState::active;
    }

    // Returns a BORROWED read-only view into internal slot storage for an active token, or an empty view if not active (A06).
    // Lifetime contract:
    // - Valid ONLY while `tok` remains active AND no concurrent optimizer call is executing.
    // - Becomes invalid/reused immediately after tell(), try_tell(), cancel(), or cancel_all_async() retires `tok`
    //   and a later proposal reuses the slot.
    // - Coordinators MUST copy coordinates into job-owned memory before dispatching work to external worker threads.
    View<const double> active_token_coords(ProposalToken tok) const noexcept {
        if (!is_token_active(tok)) return {nullptr, 0};
        return {async_slot_x_.data() + std::size_t(tok.slot) * n_, n_};
    }

    // Asynchronous Ask/Tell (V8.0b): proposes up to k_req <= async_available_slots() candidates conditioned on
    // all currently in-flight busy proposals U, writing coordinates into batch_x_out and monotonic ProposalTokens
    // into tokens_out. Zero heap allocations; cooperatively interruptible under timed Budget with a final
    // pre-publication deadline check & transactional LHS rollback (B01: returns 0 without mutating slots,
    // advancing token counters, or losing LHS points if the deadline expired or if no candidate distinct from
    // active busy points can be generated).
    // Throws std::logic_error if internal run() or legacy sync ask() is active, or if k_req > async_available_slots();
    // throws std::overflow_error if monotonic 64-bit token counters would overflow (A05).
    std::size_t ask_async_batch(View<double> batch_x_out, View<ProposalToken> tokens_out,
                                std::size_t k_req, Budget* budget = nullptr) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::ask_async_batch cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::ask_async_batch cannot be called while a synchronous external ask() batch is active");
        if (k_req == 0) return 0;
        const std::size_t need = detail::checked_mul(k_req, n_);
        if (k_req > max_in_flight_ || batch_x_out.size < need || tokens_out.size < k_req)
            throw std::invalid_argument("BatchBayesOpt::ask_async_batch invalid k_req or output buffer size");
        if (k_req > async_available_slots())
            throw std::logic_error("BatchBayesOpt::ask_async_batch exceeds remaining max_in_flight capacity");
        if (async_next_batch_id_ == std::numeric_limits<std::uint64_t>::max() ||
            async_next_gen_ > std::numeric_limits<std::uint64_t>::max() - static_cast<std::uint64_t>(k_req))
            throw std::overflow_error("BatchBayesOpt::ask_async_batch monotonic token counter exhausted");

        // Gather all currently active busy proposals in canonical ascending-generation order (zero allocs)
        std::size_t n_busy = 0;
        for (std::size_t s = 0; s < max_in_flight_; ++s) {
            if (async_slots_[s].active) busy_order_[n_busy++] = s;
        }
        if (n_busy > 1) {
            std::sort(busy_order_.begin(), busy_order_.begin() + n_busy, [&](std::size_t a, std::size_t b) noexcept {
                return async_slots_[a].token.generation < async_slots_[b].token.generation;
            });
        }
        for (std::size_t r = 0; r < n_busy; ++r) {
            const std::size_t s = busy_order_[r];
            copy(View<const double>{async_slot_x_.data() + s * n_, n_},
                 View<double>{busy_x_.data() + r * n_, n_});
        }

        const std::size_t prev_lhs_cursor = init_asked_;
        bool from_lhs = false;
        bool is_fb = false;
        std::size_t from_retry_cnt = 0;
        const std::size_t got = ask_internal(
            batch_x_out, k_req, budget, from_lhs,
            async_tmp_lhs_idx_.data(), &from_retry_cnt,
            (n_busy > 0) ? busy_x_.data() : nullptr, n_busy,
            /*is_async_call=*/true, &is_fb);
        if (got == 0) return 0;

        // B01: Final cooperative deadline checkpoint immediately before publishing tokens or advancing counters.
        // Zero clock reads under fixed-work budgets (budget == nullptr || !budget->is_timed()).
        const bool pre_pub_abort = (budget != nullptr && budget->is_timed() &&
                                    (budget->deadline_expired() || force_pre_publish_abort_once_));
        if (pre_pub_abort) {
            force_pre_publish_abort_once_ = false;
            if (from_lhs) {
                for (std::size_t i = 0; i < from_retry_cnt; ++i) {
                    push_lhs_retry(async_tmp_lhs_idx_[i]);
                }
                init_asked_ = prev_lhs_cursor;
            } else {
                fallback_next_step_ = true;
            }
            ++abandoned_steps;
            return 0;
        }

        const std::uint64_t bid = ++async_next_batch_id_;
        std::size_t next_slot_scan = 0;
        for (std::size_t i = 0; i < got; ++i) {
            while (next_slot_scan < max_in_flight_ && async_slots_[next_slot_scan].active) ++next_slot_scan;
            const std::size_t s = next_slot_scan++;
            ProposalToken tok;
            tok.batch_id = bid;
            tok.slot = static_cast<std::uint32_t>(s);
            tok.generation = ++async_next_gen_;
            tok.owner_id = instance_id_;

            AsyncSlot& sl = async_slots_[s];
            sl.token = tok;
            sl.lhs_raw_idx = from_lhs ? async_tmp_lhs_idx_[i] : 0;
            sl.active = true;
            sl.from_lhs = from_lhs;
            sl.is_fallback = is_fb;
            copy(View<const double>{batch_x_out.data + i * n_, n_},
                 View<double>{async_slot_x_.data() + s * n_, n_});
            tokens_out[i] = tok;
            ++async_in_flight_;
            ++async_proposals_issued;
        }
        return got;
    }

    // Convenience single-proposal asynchronous Ask: returns a valid ProposalToken, or an invalid
    // ProposalToken{} if a timed Budget expired before a candidate could be produced.
    ProposalToken ask_async(View<double> x_out, Budget* budget = nullptr) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::ask_async cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::ask_async cannot be called while a synchronous external ask() batch is active");
        if (x_out.size < n_)
            throw std::invalid_argument("BatchBayesOpt::ask_async output buffer size mismatch");
        if (async_available_slots() == 0)
            throw std::logic_error("BatchBayesOpt::ask_async max_in_flight capacity reached");
        ProposalToken tok{};
        const std::size_t got = ask_async_batch(x_out, View<ProposalToken>{&tok, 1}, 1, budget);
        return (got == 1) ? tok : ProposalToken{};
    }

    // Resilient asynchronous observation ingestion by ProposalToken (V8.0b, A01):
    // - Strong exception safety: classifies the token and validates score finiteness FIRST; throws
    //   std::invalid_argument on null, foreign-instance, out-of-range, future, or forged tokens, and
    //   std::domain_error on non-finite scores before mutating any state.
    // - If the token was previously completed, cancelled, or retired (genuine late reply), safely ignores it
    //   EVEN if the optimizer has since transitioned to a synchronous ask() batch or a pending internal run():
    //   does NOT mutate archive, incumbent, trust region, sync batch, or internal batch; increments ONLY
    //   async_stale_ignored and returns the exact AsyncTellStatus.
    // - If active (throws std::logic_error if another protocol were active), commits the observation, retires
    //   the token, and updates the TuRBO trust region once every batch-equivalent window of q non-LHS completions.
    AsyncTellStatus try_tell(ProposalToken tok, double score) {
        const AsyncTokenState st = token_state(tok);
        if (st == AsyncTokenState::invalid)
            throw std::invalid_argument("BatchBayesOpt::try_tell invalid, foreign, or forged ProposalToken");
        if (!std::isfinite(score))
            throw std::domain_error("nonfinite BatchBayesOpt fitness");
        if (st != AsyncTokenState::active) {
            ++async_stale_ignored;
            if (st == AsyncTokenState::completed) return AsyncTellStatus::already_completed;
            if (st == AsyncTokenState::cancelled) return AsyncTellStatus::cancelled;
            return AsyncTellStatus::retired;
        }
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::try_tell cannot commit active token while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::try_tell cannot commit active token while a synchronous external ask() batch is active");

        AsyncSlot& sl = async_slots_[tok.slot];
        const bool slot_from_lhs = sl.from_lhs;
        const bool slot_is_fb = sl.is_fallback;
        sl.active = false;
        sl.from_lhs = false;
        sl.is_fallback = false;
        --async_in_flight_;
        record_retired_token(tok, AsyncTokenState::completed);

        const bool improved = commit_sample_validated(View<const double>{async_slot_x_.data() + std::size_t(tok.slot) * n_, n_}, score);
        ++external_observations;
        ++async_completions;
        if (slot_is_fb) ++fallback_evals;

        if (!slot_from_lhs) {
            if (improved) async_tr_window_improved_ = true;
            ++async_tr_window_count_;
            if (async_tr_window_count_ >= q_) {
                finish_batch_improved(async_tr_window_improved_, false);
                async_tr_window_count_ = 0;
                async_tr_window_improved_ = false;
            }
        }
        return AsyncTellStatus::accepted;
    }

    // Strict asynchronous observation ingestion by ProposalToken (V8.0b):
    // Identical to try_tell(), except any non-active token (already completed, cancelled, or retired) throws
    // std::invalid_argument with strong exception safety (zero state or counter mutation).
    void tell(ProposalToken tok, double score) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::tell(token) cannot be called while a synchronous external ask() batch is active");
        const AsyncTokenState st = token_state(tok);
        if (st == AsyncTokenState::invalid)
            throw std::invalid_argument("BatchBayesOpt::tell invalid, foreign, or forged ProposalToken");
        if (!std::isfinite(score))
            throw std::domain_error("nonfinite BatchBayesOpt fitness");
        if (st != AsyncTokenState::active)
            throw std::invalid_argument("BatchBayesOpt::tell stale, already-completed, or cancelled ProposalToken");
        (void)try_tell(tok, score);
    }

    // Cancels a specific in-flight asynchronous ProposalToken:
    // - Throws std::logic_error on mode conflict, std::invalid_argument on null/foreign/forged token.
    // - Idempotent for already-cancelled, already-completed, or retired tokens (returns false, zero mutation).
    // - For an active token: releases its slot, records cancellation in the retirement ring (blocking late replies),
    //   deterministically re-queues its raw LHS index if it came from Phase 1, and returns true.
    bool cancel(ProposalToken tok) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::cancel cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::cancel cannot be called while a synchronous external ask() batch is active");
        const AsyncTokenState st = token_state(tok);
        if (st == AsyncTokenState::invalid)
            throw std::invalid_argument("BatchBayesOpt::cancel invalid, foreign, or forged ProposalToken");
        if (st != AsyncTokenState::active) return false;

        AsyncSlot& sl = async_slots_[tok.slot];
        if (sl.from_lhs) push_lhs_retry(sl.lhs_raw_idx);
        sl.active = false;
        sl.from_lhs = false;
        sl.is_fallback = false;
        --async_in_flight_;
        record_retired_token(tok, AsyncTokenState::cancelled);
        ++async_cancellations;
        return true;
    }

    // Cancels all currently in-flight asynchronous proposals in deterministic slot order and returns the count cancelled.
    // Throws std::logic_error if internal run() or legacy sync ask() is active.
    std::size_t cancel_all_async() {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::cancel_all_async cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::cancel_all_async cannot be called while a synchronous external ask() batch is active");
        std::size_t cancelled = 0;
        for (std::size_t s = 0; s < max_in_flight_; ++s) {
            AsyncSlot& sl = async_slots_[s];
            if (!sl.active) continue;
            if (sl.from_lhs) push_lhs_retry(sl.lhs_raw_idx);
            const ProposalToken tok = sl.token;
            sl.active = false;
            sl.from_lhs = false;
            sl.is_fallback = false;
            --async_in_flight_;
            record_retired_token(tok, AsyncTokenState::cancelled);
            ++async_cancellations;
            ++cancelled;
        }
        return cancelled;
    }

    // Legacy synchronous External Ask/Tell: proposes up to k_req <= batch_size pairwise-distinct candidates into batch_x_out,
    // saving an internal immutable copy for strict ordered proposition-identity verification in tell()/tell_batch().
    // Throws std::logic_error if an internal run() batch, sync ask() batch, or async proposal is active.
    std::size_t ask(View<double> batch_x_out, std::size_t k_req, Budget* budget = nullptr) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::ask cannot be called while an internal run() batch is pending");
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::ask called while an external batch is still active (call tell_batch or cancel_ask first)");
        if (has_active_async())
            throw std::logic_error("BatchBayesOpt::ask cannot be called while asynchronous proposals are in-flight");
        if (k_req == 0) return 0;
        const std::size_t need = detail::checked_mul(k_req, n_);
        if (k_req > q_ || batch_x_out.size < need)
            throw std::invalid_argument("BatchBayesOpt::ask invalid k_req or output buffer size");

        const std::size_t prev_lhs = init_asked_;
        const bool had_b = has_best_;
        const double prev_b = best_score_;
        bool from_lhs = false;
        std::size_t from_retry_cnt = 0;
        const std::size_t got = ask_internal(batch_x_out, k_req, budget, from_lhs, ext_lhs_slot_start_.data(), &from_retry_cnt);
        if (got > 0) {
            reset_async_tr_window(); // A02: genuine transition to synchronous protocol resets leftover partial async TR window
            std::copy(batch_x_out.data, batch_x_out.data + got * n_, ext_batch_x_.data());
            ext_active_ = true;
            ext_from_lhs_ = from_lhs;
            ext_k_ = got;
            ext_received_ = 0;
            ext_prev_init_asked_ = prev_lhs;
            ext_lhs_from_retry_cnt_ = from_retry_cnt;
            ext_had_best_ = had_b;
            ext_prev_best_ = prev_b;
            batch_improved_ = false;
        }
        return got;
    }

    // Explicitly cancels an active synchronous external ask() batch:
    // - Restores unreceived LHS slots (both retry-queue slots and raw LHS cursor) accurately, and finalizes
    //   any accepted prefix as a completed partial batch.
    // - noexcept contract: enforces the A04 retry-queue conservation invariant fail-fast (terminating if an
    //   impossible internal corruption ever exceeded capacity rather than silently dropping an LHS point).
    void cancel_ask() noexcept {
        if (!ext_active_) return;
        rollback_ext_lhs_from(ext_received_);
        if (ext_received_ > 0) {
            finish_batch(ext_had_best_, ext_prev_best_, ext_from_lhs_);
        }
        ext_active_ = false;
        ext_from_lhs_ = false;
        ext_k_ = 0;
        ext_received_ = 0;
        ext_lhs_from_retry_cnt_ = 0;
        fallback_pending_ = 0;
    }

    // External coordinate observation ingestion (strong exception safety: validates bounds, finiteness & slot identity before mutation).
    // - When an external ask() batch is active (R2-A01): x MUST bit-exactly match the next expected slot
    //   (ext_received_) from ask(); out-of-order, repeated, foreign, or stale points throw std::invalid_argument
    //   without mutating any state. Automatically finalizes the batch when all ext_k_ slots have been received.
    // - When idle (R2-B02): ingests a free warm-start observation into the GP archive & incumbent without modifying
    //   trust-region radius or batches_completed (consistent with idle tell_batch()).
    // - Throws std::logic_error if an internal run()/run_parallel() batch or async proposals are active.
    void tell(View<const double> x, double score) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell cannot be called while an internal run() batch is pending");
        if (has_active_async())
            throw std::logic_error("BatchBayesOpt::tell(x, score) cannot be called while asynchronous proposals are in-flight; use tell(token, score)");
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
                ext_lhs_from_retry_cnt_ = 0;
                fallback_pending_ = 0;
            }
        }
    }

    // Ingests k evaluated batch slots in strict order 0..k-1.
    // Strong exception safety: checked size arithmetic + full bounds, finiteness, and active-proposal identity
    // validation before mutating any state.
    // - When an external ask() batch is active (R2-A01, R2-A02): requires ext_received_ == 0, k <= ext_k_, and bit-exact
    //   match of every slot 0..k-1 against the active ask() proposal; rolls back any unreceived LHS suffix accurately
    //   when k < ext_k_, updates trust-region radius via finish_batch(), and closes the batch.
    // - When idle (R2-B02): pure warm-start archive ingestion identical to k idle tell() calls (no trust-region mutation
    //   and no batches_completed increment).
    void tell_batch(View<const double> batch_x, View<const double> batch_scores, std::size_t k) {
        if (has_pending_internal())
            throw std::logic_error("BatchBayesOpt::tell_batch cannot be called while an internal run() batch is pending");
        if (has_active_async())
            throw std::logic_error("BatchBayesOpt::tell_batch cannot be called while asynchronous proposals are in-flight");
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
        if (ext_active_) rollback_ext_lhs_from(k);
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
            ext_lhs_from_retry_cnt_ = 0;
            fallback_pending_ = 0;
        }
    }

    // Single-threaded deterministic run (creates/wakes zero worker threads, zero hot-loop allocations;
    // bit-exact across split work budgets; drains any already-evaluated valid prefix slots without consuming
    // new budget ticks; resets any leftover partial async TR window ONLY when internal work is actually
    // undertaken — zero-work no-op calls such as run(Budget(0)) with evaluations > 0 preserve it, A02/R2-E01).
    void run(Budget& budget) {
        run_sequential(budget);
        refresh_after_run(budget);
    }

private:
    void run_sequential(Budget& budget) {
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::run cannot be called while an external ask() batch is active");
        if (has_active_async())
            throw std::logic_error("BatchBayesOpt::run cannot be called while asynchronous proposals are in-flight");
        budget.reset_poll();
        ensure_lhs();
        drain_valid_internal_prefix();
        while (!budget.stopped() || evaluations == 0) {
            if (pending_done_ >= pending_k_) {
                bool from_lhs = false;
                const std::size_t k = ask_internal({batch_x_.data(), q_ * n_}, q_, (evaluations > 0) ? &budget : nullptr, from_lhs);
                if (k == 0) return;
                reset_async_tr_window(); // R2-E01: genuine transition once internal batch is produced
                pending_k_ = k;
                pending_done_ = 0;
                pending_had_best_ = has_best_;
                pending_prev_best_ = best_score_;
                pending_from_lhs_ = from_lhs;
                batch_improved_ = false;
                std::fill(batch_valid_.begin(), batch_valid_.begin() + k, 0);
            }

            while (pending_done_ < pending_k_) {
                View<const double> xi{batch_x_.data() + pending_done_ * n_, n_};
                if (batch_valid_[pending_done_]) {
                    reset_async_tr_window();
                    // Already evaluated successfully in an earlier interrupted wave: commit without re-evaluating!
                    commit_sample_validated(xi, batch_scores_[pending_done_]);
                    ++internal_evaluations;
                    batch_valid_[pending_done_] = 0;
                    ++pending_done_;
                    continue;
                }
                if (evaluations == 0 && pending_done_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) return;
                reset_async_tr_window(); // R2-E01: genuine transition once internal evaluation starts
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

public:
    // Parallel batch execution using a persistent reusable worker pool (requires thread-safe reentrant const Problem::evaluate).
    // - Commits worker scores in strict deterministic slot order 0..k-1 and preserves pending batches across work splits:
    //   produces BIT-FOR-BIT IDENTICAL ordered commit trajectories to run(Budget(work)) across any num_threads >= 1!
    // - When cfg.persistent_worker_pool is true (default), lazily spawns the pool once and reuses it across subsequent
    //   run_parallel() calls of matching worker count with zero thread spawns and zero heap allocations; call shutdown_pool()
    //   to release worker threads early.
    // - Under timed budgets (A03, R2-A04): reserves at most 1 parallel wave of <= min(remaining, effective_threads) slots
    //   per deadline check; no new wave is reserved after deadline expiration is observed.
    // - Under exceptions or nonfinite returns (A04, R2-B03): preserves all valid scores from the failed wave in
    //   batch_valid_ and leaves the persistent pool quiescent and immediately reusable on resume.
    void run_parallel(Budget& budget, std::size_t num_threads = 0) {
        if (ext_active_)
            throw std::logic_error("BatchBayesOpt::run_parallel cannot be called while an external ask() batch is active");
        if (has_active_async())
            throw std::logic_error("BatchBayesOpt::run_parallel cannot be called while asynchronous proposals are in-flight");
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
        if (budget.stopped() && evaluations > 0) { // R2-E01: zero-work no-op preserves partial async TR window & spawns no pool
            refresh_after_run(budget);
            return;
        }
        const std::size_t effective_threads = std::min(num_threads, q_);
        const std::size_t n_workers = effective_threads - 1;
        if (cfg_.persistent_worker_pool) {
            if (!pool_ || pool_->worker_count() != n_workers) {
                shutdown_pool();
                pool_ = std::make_unique<BatchWorkerPool>(n_workers);
                ++pool_spawns;
            } else {
                ++pool_reuses;
            }
            run_parallel_with_pool(budget, effective_threads, *pool_);
        } else {
            shutdown_pool();
            BatchWorkerPool local_pool(n_workers);
            ++pool_spawns;
            run_parallel_with_pool(budget, effective_threads, local_pool);
        }
        refresh_after_run(budget);
    }

    // noisy_observations only: makes best() / best_score() account for the latest observations, including an unfinished
    // batch. The model holds at most max_archive observations: the best quarter by raw score and the most recent others. run() and run_parallel() already do this at the end of a fixed-work budget; call it after the
    // last tell() of an Ask/Tell campaign or after a timed run. Costs at most one GP fit (on a private copy of the model),
    // no evaluation, no random draw and no allocation, and never changes later proposals; proposals may be in flight.
    // Returns whether best() is up to date. Without noisy_observations, best() always is, and this does nothing.
    bool refresh_incumbent() {
        if (!cfg_.noisy_observations || gp_.fresh()) return has_best_;
        if (gp_.size() < 4) return has_best_; // Too few points for a model: best observation
        if (report_valid_ && report_evaluations_ == evaluations) return true;
        *report_gp_ = gp_;
        if (!report_gp_->fit() || !read_posterior_incumbent(*report_gp_, report_best_, report_score_)) return false;
        report_valid_ = true;
        report_evaluations_ = evaluations;
        return true;
    }

    bool has_best() const noexcept { return has_best_; }
    bool gp_ready() const noexcept { return gp_.ready(); }
    std::size_t gp_fitted_size() const noexcept { return gp_.fitted_size(); }
    std::size_t batch_size() const noexcept { return q_; }
    double trust_radius() const noexcept { return tr_radius_; }
    BatchDiversityMode diversity_mode() const noexcept { return effective_diversity_mode(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept { return gp_.full_fits(); }
    std::uint64_t gp_incremental_fits() const noexcept { return gp_.incremental_fits(); }
    std::uint64_t gp_noop_fits() const noexcept { return gp_.noop_fits(); }
    std::uint64_t gp_ard_refits() const noexcept { return gp_.ard_refits(); }
    // With noisy_observations: the archived point of best posterior mean at the last model fit, and its observed score
    // (which may be worse than the best raw observation). Before the first fit: the best observation.
    View<const double> best() const noexcept { return {report_valid_ ? report_best_.data() : best_.data(), n_}; }
    double best_score() const noexcept { return report_valid_ ? report_score_ : best_score_; }
};

namespace detail {

struct BatchPhaseMetrics {
    std::uint64_t busy_screening_started = 0;
    std::uint64_t busy_screening_completed = 0;
    std::uint64_t busy_screening_cancelled = 0;
    std::uint64_t busy_factor_started = 0;
    std::uint64_t busy_factor_completed = 0;
    std::uint64_t busy_factor_cancelled = 0;
    std::uint64_t busy_proj_started = 0;
    std::uint64_t busy_proj_completed = 0;
    std::uint64_t busy_proj_cancelled = 0;
    std::uint64_t busy_commit_completed = 0;
    std::uint64_t slot_select_started = 0;
    std::uint64_t slot_select_cancelled = 0;
    std::uint64_t prior_pen_saturations = 0;
};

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
    template<class Opt>
    static BatchPhaseMetrics phase_metrics(const Opt& opt) noexcept {
        BatchPhaseMetrics m{};
        m.busy_screening_started = opt.busy_screening_started_;
        m.busy_screening_completed = opt.busy_screening_completed_;
        m.busy_screening_cancelled = opt.busy_screening_cancelled_;
        m.busy_factor_started = opt.busy_factor_started_;
        m.busy_factor_completed = opt.busy_factor_completed_;
        m.busy_factor_cancelled = opt.busy_factor_cancelled_;
        m.busy_proj_started = opt.busy_proj_started_;
        m.busy_proj_completed = opt.busy_proj_completed_;
        m.busy_proj_cancelled = opt.busy_proj_cancelled_;
        m.busy_commit_completed = opt.busy_commit_completed_;
        m.slot_select_started = opt.slot_select_started_;
        m.slot_select_cancelled = opt.slot_select_cancelled_;
        m.prior_pen_saturations = opt.prior_pen_saturations_;
        return m;
    }
    template<class Opt>
    static std::size_t async_tr_window_count(const Opt& opt) noexcept { return opt.async_tr_window_count_; }
    template<class Opt>
    static bool async_tr_window_improved(const Opt& opt) noexcept { return opt.async_tr_window_improved_; }
    template<class Opt>
    static std::size_t lhs_retry_size(const Opt& opt) noexcept { return opt.lhs_retry_.size(); }
    template<class Opt>
    static std::size_t init_asked(const Opt& opt) noexcept { return opt.init_asked_; }
    template<class Opt>
    static std::size_t lhs_unique_count(const Opt& opt) noexcept {
        if (!opt.lhs_built_) return 0;
        std::size_t cnt = 0;
        for (std::size_t i = 0; i < opt.init_n_; ++i) {
            if (!opt.lhs_is_dup_[i]) ++cnt;
        }
        return cnt;
    }
    template<class Opt>
    static std::size_t active_lhs_count(const Opt& opt) noexcept {
        if (opt.ext_active_ && opt.ext_from_lhs_) return opt.ext_k_ - opt.ext_received_;
        std::size_t cnt = 0;
        for (const auto& sl : opt.async_slots_) {
            if (sl.active && sl.from_lhs) ++cnt;
        }
        return cnt;
    }
    template<class Opt>
    static std::size_t lhs_retry_capacity(const Opt& opt) noexcept { return opt.lhs_retry_.capacity(); }
    template<class Opt>
    static void enable_commit_order_tracking(Opt& opt, CommitTraceBuffer* sink = nullptr) noexcept {
        opt.track_commit_order_ = true;
        opt.commit_order_fp_ = 14695981039346656037ULL;
        opt.commit_order_count_ = 0;
        opt.commit_trace_sink_ = sink;
    }
    template<class Opt>
    static std::uint64_t commit_order_fp(const Opt& opt) noexcept { return opt.commit_order_fp_; }
    template<class Opt>
    static std::uint64_t commit_order_count(const Opt& opt) noexcept { return opt.commit_order_count_; }
    template<class Opt>
    static void cancel_full_fit(Opt& opt) noexcept { GpTestAccessor::cancel_full_fit(opt.gp_); }
    template<class Opt>
    static std::uint64_t raw_archive_fingerprint(const Opt& opt) noexcept {
        return GpTestAccessor::raw_archive_fingerprint(opt.gp_);
    }
    // R2-C02: Preserved-data fingerprint for interrupted timed ask_async() verification.
    // Hashes the FULL raw GP archive (every observation & age), GP snapshot metadata + 3 posterior probes,
    // incumbent, TR radius/streaks, async TR window, LHS cursor & retry queue, pending internal/sync batches
    // & coordinates, and ALL active async tokens & coordinates (optionally excluding one newly issued token
    // when checking preexisting state preservation on a successful call). Legitimately excludes RNG state,
    // diagnostic phase counters, scratch buffers, fallback_next_step_, and async_stale_ignored.
    template<class Opt>
    static std::uint64_t preserved_data_fingerprint(Opt& opt, ProposalToken ignore_tok = {}) {
        auto fnv = [](std::uint64_t h, std::uint64_t v) noexcept -> std::uint64_t {
            h ^= v;
            h *= 1099511628211ULL;
            return h;
        };
        auto dbl_bits = [](double x) noexcept -> std::uint64_t {
            std::uint64_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            return u;
        };
        std::uint64_t h = 14695981039346656037ULL;
        h = fnv(h, GpTestAccessor::raw_archive_fingerprint(opt.gp_));
        h = fnv(h, opt.evaluations);
        h = fnv(h, opt.internal_evaluations);
        h = fnv(h, opt.external_observations);
        h = fnv(h, opt.batches_completed);
        h = fnv(h, opt.has_best_ ? 1ULL : 0ULL);
        h = fnv(h, dbl_bits(opt.best_score_));
        h = fnv(h, dbl_bits(opt.tr_radius_));
        h = fnv(h, opt.succ_streak_);
        h = fnv(h, opt.fail_streak_);
        h = fnv(h, opt.async_tr_window_count_);
        h = fnv(h, opt.async_tr_window_improved_ ? 1ULL : 0ULL);
        h = fnv(h, (opt.cfg_.noisy_observations && opt.batch_improved_) ? 1ULL : 0ULL);
        for (std::size_t d = 0; d < opt.n_; ++d) h = fnv(h, dbl_bits(opt.best_[d]));
        // LHS cursor & retry queue
        h = fnv(h, opt.lhs_built_ ? 1ULL : 0ULL);
        h = fnv(h, opt.init_asked_);
        h = fnv(h, opt.lhs_retry_.size());
        for (std::size_t idx : opt.lhs_retry_) h = fnv(h, idx);
        // Pending internal batch state & coordinates
        h = fnv(h, opt.pending_k_);
        h = fnv(h, opt.pending_done_);
        h = fnv(h, opt.pending_from_lhs_ ? 1ULL : 0ULL);
        h = fnv(h, opt.pending_had_best_ ? 1ULL : 0ULL);
        h = fnv(h, dbl_bits(opt.pending_prev_best_));
        for (std::size_t s = 0; s < opt.pending_k_; ++s) {
            h = fnv(h, opt.batch_valid_[s]);
            if (opt.batch_valid_[s]) h = fnv(h, dbl_bits(opt.batch_scores_[s]));
            for (std::size_t d = 0; d < opt.n_; ++d) h = fnv(h, dbl_bits(opt.batch_x_[s * opt.n_ + d]));
        }
        // Pending synchronous external ask() batch state & coordinates (Codex #5: include ext_had_best_/ext_prev_best_)
        h = fnv(h, opt.ext_active_ ? 1ULL : 0ULL);
        if (opt.ext_active_) {
            h = fnv(h, opt.ext_k_);
            h = fnv(h, opt.ext_received_);
            h = fnv(h, opt.ext_from_lhs_ ? 1ULL : 0ULL);
            h = fnv(h, opt.ext_had_best_ ? 1ULL : 0ULL);
            h = fnv(h, dbl_bits(opt.ext_prev_best_));
            h = fnv(h, opt.ext_prev_init_asked_);
            h = fnv(h, opt.ext_lhs_from_retry_cnt_);
            for (std::size_t s = 0; s < opt.ext_k_; ++s) {
                if (opt.ext_from_lhs_) h = fnv(h, opt.ext_lhs_slot_start_[s]);
                for (std::size_t d = 0; d < opt.n_; ++d) h = fnv(h, dbl_bits(opt.ext_batch_x_[s * opt.n_ + d]));
            }
        }
        // Active async slots, tokens (including owner_id validity relative to instance_id_), flags (is_fallback), and exact coordinates
        std::size_t counted_active = 0;
        for (std::size_t s = 0; s < opt.async_slots_.size(); ++s) {
            const auto& sl = opt.async_slots_[s];
            if (!sl.active) continue;
            if (ignore_tok.valid() && sl.token == ignore_tok) continue;
            ++counted_active;
            h = fnv(h, s);
            h = fnv(h, sl.token.batch_id);
            h = fnv(h, sl.token.slot);
            h = fnv(h, sl.token.generation);
            h = fnv(h, (sl.token.owner_id == opt.instance_id_) ? 1ULL : 0ULL);
            h = fnv(h, sl.from_lhs ? 1ULL : 0ULL);
            h = fnv(h, sl.is_fallback ? 1ULL : 0ULL);
            h = fnv(h, sl.lhs_raw_idx);
            const double* sx = opt.async_slot_x_.data() + s * opt.n_;
            for (std::size_t d = 0; d < opt.n_; ++d) h = fnv(h, dbl_bits(sx[d]));
        }
        h = fnv(h, counted_active);
        if (opt.gp_.ready()) {
            std::vector<double> probe(opt.n_, 0.0);
            for (std::size_t p = 0; p < 3; ++p) {
                const double t = 0.25 * double(p + 1);
                for (std::size_t d = 0; d < opt.n_; ++d) {
                    probe[d] = real::safe_lerp(opt.problem_.lower(d), opt.problem_.upper(d), t);
                }
                double mu = 0.0, sd = 0.0;
                opt.gp_.predict({probe.data(), opt.n_}, mu, sd, opt.q_scratch_);
                h = fnv(h, dbl_bits(mu));
                h = fnv(h, dbl_bits(sd));
            }
        }
        return h;
    }
    // R2-C02: Strict state fingerprint for stale/late reply invariance (G04/A01).
    // Covers everything in preserved_data_fingerprint() PLUS evaluation-attempt counters, fallback flags,
    // monotonic token counters, and retired token FIFO contents — explicitly EXCLUDING async_stale_ignored.
    template<class Opt>
    static std::uint64_t strict_state_fingerprint(Opt& opt) {
        auto fnv = [](std::uint64_t h, std::uint64_t v) noexcept -> std::uint64_t {
            h ^= v;
            h *= 1099511628211ULL;
            return h;
        };
        std::uint64_t h = preserved_data_fingerprint(opt);
        h = fnv(h, opt.eval_attempts);
        h = fnv(h, opt.eval_succeeded);
        h = fnv(h, opt.eval_failed);
        h = fnv(h, opt.fallback_next_step_ ? 1ULL : 0ULL);
        h = fnv(h, opt.fallback_pending_);
        h = fnv(h, opt.fallback_evals);
        h = fnv(h, opt.improved_since_fit_ ? 1ULL : 0ULL);
        h = fnv(h, opt.async_in_flight_);
        h = fnv(h, opt.async_proposals_issued);
        h = fnv(h, opt.async_completions);
        h = fnv(h, opt.async_cancellations);
        h = fnv(h, opt.async_next_batch_id_);
        h = fnv(h, opt.async_next_gen_);
        h = fnv(h, opt.async_retire_seq_);
        for (const auto& re : opt.async_retired_) {
            h = fnv(h, re.token.valid() ? 1ULL : 0ULL);
            if (re.token.valid()) {
                h = fnv(h, re.token.batch_id);
                h = fnv(h, re.token.slot);
                h = fnv(h, re.token.generation);
                h = fnv(h, (re.token.owner_id == opt.instance_id_) ? 1ULL : 0ULL);
                h = fnv(h, static_cast<std::uint64_t>(re.state));
            }
        }
        return h;
    }
    template<class Opt>
    static std::uint64_t state_fingerprint(Opt& opt) {
        return strict_state_fingerprint(opt);
    }
    template<class Opt>
    static void set_token_counters_for_test(Opt& opt, std::uint64_t next_batch_id, std::uint64_t next_gen) noexcept {
        opt.async_next_batch_id_ = next_batch_id;
        opt.async_next_gen_ = next_gen;
    }
    template<class Opt>
    static void poison_schur_scratch_for_test(Opt& opt) noexcept {
        for (double& v : opt.cand_wb_) v = 1e6;
        for (double& v : opt.batch_L_) v = -1e6;
    }
    template<class Opt>
    static std::size_t get_lhs_raw_idx_of_active_slot(const Opt& opt, std::size_t slot) noexcept {
        return opt.async_slots_[slot].lhs_raw_idx;
    }
    template<class Opt>
    static void arm_pre_publish_abort_once(Opt& opt) noexcept {
        opt.force_pre_publish_abort_once_ = true;
    }
};

} // namespace detail

} // namespace ga::surrogate
