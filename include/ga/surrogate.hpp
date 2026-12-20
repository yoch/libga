#pragma once
#include "ga/real.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ga::surrogate {

enum class TargetTransform {
    rank_normal,        // Blom rank-quantile normal warping (Copula GP: exact monotone invariance, robust to plateaus & outliers)
    standardized,       // Classical z-score standardization (y - mean) / std
    bilog_standardized  // Scale-invariant signed-log h(y)=sign(y)*log1p(|y|/s) + z-score (zero- & sign-preserving for constraints)
};

enum class FitStatus : std::uint8_t {
    success = 0,
    numerical_failure = 1,
    cancelled = 2
};

struct SurrogateConfig {
    std::size_t max_archive = 96;       // Preallocated GP archive capacity
    TargetTransform transform = TargetTransform::rank_normal;
    double lcb_kappa = 0.85;            // Exploration weight in LCB = mean - kappa * std
    double nugget = 1e-5;               // Base diagonal jitter for SPD guarantee
    bool ard_lengthscales = true;       // Coordinate-wise Automatic Relevance Determination from elite spread
    std::size_t ard_refit_interval = 1; // 1 => full ARD on every fit(); K > 1 => hold ARD up to K samples & use O(M^2) incremental Cholesky row appends
    bool optimize_hyperparams = false;  // Opt-in: profile Log-Marginal Likelihood tuning of lengthscale scale & noise nugget
};

namespace detail {

struct GpTestAccessor;

// Peter J. Acklam's rational approximation to the standard normal inverse CDF Phi^{-1}(p) for p in (0, 1).
// Max relative error < 1.15e-9; pure arithmetic, zero allocations.
inline double norm_inv_cdf(double p) noexcept {
    if (p <= 1e-12) p = 1e-12;
    if (p >= 1.0 - 1e-12) p = 1.0 - 1e-12;
    static constexpr double a1 = -3.969683028665376e+01, a2 =  2.209460984245205e+02,
                            a3 = -2.759285104469687e+02, a4 =  1.383577518672690e+02,
                            a5 = -3.066479806614716e+01, a6 =  2.506628277459239e+00;
    static constexpr double b1 = -5.447609879822406e+01, b2 =  1.615858368580409e+02,
                            b3 = -1.556989798598866e+02, b4 =  6.680131188771972e+01,
                            b5 = -1.328068155288572e+01;
    static constexpr double c1 = -7.784894002430293e-03, c2 = -3.223964580411365e-01,
                            c3 = -2.400758277161838e+00, c4 = -2.549732539343734e+00,
                            c5 =  4.374664141464968e+00, c6 =  2.938163982698783e+00;
    static constexpr double d1 =  7.784695709041462e-03, d2 =  3.224671290700398e-01,
                            d3 =  2.445134137142996e+00, d4 =  3.754408661907416e+00;
    static constexpr double p_low = 0.02425, p_high = 1.0 - p_low;

    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (p <= p_high) {
        const double q = p - 0.5, r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    const double q = std::sqrt(-2.0 * std::log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
             ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

inline double norm_pdf(double z) noexcept {
    return 0.39894228040143267794 * std::exp(-0.5 * z * z);
}

inline double norm_cdf(double z) noexcept {
    return 0.5 * std::erfc(-z * 0.70710678118654752440);
}

// Overflow- and underflow-safe log(Phi(z)) accurate across (-inf, +inf) without collapsing to -inf in far left tails.
// Note (C01): saturates at -DBL_MAX for z < -1.8e154 (non-strict ordering beyond saturation).
inline double log_norm_cdf(double z) noexcept {
    if (std::isnan(z)) return std::numeric_limits<double>::quiet_NaN();
    if (z > 0.0) {
        const double q = 0.5 * std::erfc(z * 0.70710678118654752440);
        return (q <= 0.0) ? 0.0 : std::log1p(-q);
    }
    if (z >= -30.0) {
        return std::log(std::max(1e-300, 0.5 * std::erfc(-z * 0.70710678118654752440)));
    }
    const double u = -z;
    if (u > 1.8e154) return -std::numeric_limits<double>::max();
    const double inv_u2 = 1.0 / (u * u);
    const double series = 1.0 - inv_u2 * (1.0 - inv_u2 * (3.0 - 15.0 * inv_u2));
    return -0.5 * u * u - 0.91893853320467274178 - std::log(u) + std::log(series);
}

inline std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::invalid_argument("surrogate buffer size overflow");
    return a * b;
}

inline std::size_t safe_round_size(double x, std::size_t hi_cap) noexcept {
    if (!std::isfinite(x) || x <= 0.0) return 0;
    const double cap_d = double(std::min<std::size_t>(hi_cap, std::size_t(1) << 52));
    if (x >= cap_d) return hi_cap;
    return static_cast<std::size_t>(std::llround(x));
}

template<class Problem>
void validate_box_bounds(Problem const& problem, std::size_t n) {
    for (std::size_t d = 0; d < n; ++d) {
        const double lo = problem.lower(d), hi = problem.upper(d);
        const double span = hi - lo;
        if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi) ||
            !std::isfinite(span) || !(span >= std::numeric_limits<double>::min()))
            throw std::invalid_argument("ContinuousProblem requires finite normal-span bounds lo < hi");
    }
}

} // namespace detail

// Zero-allocation Rank-Warped Matérn-5/2 Gaussian Process (Copula Kriging) surrogate model.
// - Exact tie handling (`==`, no epsilon collapse) guarantees true monotone invariance across all objective scales.
// - Explicit QueryScratch allows lock-free concurrent const predictions across threads; non-const convenience
//   overloads reuse an internal scratch buffer without hidden `mutable` data races.
class RankGpModel {
public:
    struct QueryScratch {
        std::vector<double> u_q, k_q, v_q;
        QueryScratch(std::size_t d, std::size_t cap) : u_q(d, 0.0), k_q(cap, 0.0), v_q(cap, 0.0) {}
    };

    static constexpr std::size_t block_width = 16;

    struct BlockScratch {
        std::vector<double> u_q; // [block_width * d]
        std::vector<double> k_q; // [cap * block_width] row-major [i * count + b]
        std::vector<double> v_q; // [cap * block_width] row-major [i * count + b]
        BlockScratch(std::size_t d, std::size_t cap) :
            u_q(detail::checked_mul(block_width, d), 0.0),
            k_q(detail::checked_mul(cap, block_width), 0.0),
            v_q(detail::checked_mul(cap, block_width), 0.0) {}
    };

private:
    friend struct detail::GpTestAccessor;

    std::size_t d_, cap_, m_ = 0, m_fit_ = 0;
    std::uint64_t step_ = 0, samples_since_fit_ = 0, samples_since_ard_fit_ = 0;
    std::uint64_t full_fits_ = 0, incremental_fits_ = 0, noop_fits_ = 0, ard_refits_ = 0;
    SurrogateConfig cfg_;
    bool fitted_ = false, evicted_since_fit_ = false, ard_fitted_ = false, ard_from_data_ = false;
    FitStatus last_fit_status_ = FitStatus::numerical_failure;
    double y_min_warped_ = 0.0;
    double active_nugget_ = 0.0;
    double best_post_mu_ = 0.0;
    double best_post_oriented_y_ = 0.0;
    // Committed standardization stats (used by prob_leq / log_prob_leq / warped_target_of when standardized/bilog)
    double std_y_lo_ = 0.0, std_span_ = 1.0, std_half_lo_ = 0.0, std_half_span_ = 1.0;
    double std_mean_u_ = 0.0, std_sd_u_ = 1.0, std_bilog_scale_ = 1.0;
    bool std_finite_span_ = true, std_is_const_ = true;

    std::vector<double> lo_, hi_, span_;
    std::vector<double> u_arch_;       // [cap_ * d_] normalized archive coordinates in [0, 1]^d
    std::vector<double> u_fit_scaled_; // [cap_ * d_] immutable snapshot of fitted points pre-scaled by 1/ell_
    std::vector<double> y_oriented_;   // [cap_] oriented objective (smaller = better)
    std::vector<std::uint64_t> age_;   // [cap_] insertion timestamp for hybrid elite+recency eviction
    std::vector<double> y_warped_;     // [cap_] rank-normal or z-score target
    std::vector<double> y_fit_oriented_, y_fit_warped_; // [cap_] committed sorted snapshot for exact target lookup
    std::vector<double> ell_, ell_fit_, inv_ell_; // [d_] ARD lengthscales, committed snapshot ell_, and reciprocals
    std::vector<double> L_;            // [cap_ * cap_] lower-triangular Cholesky factor
    std::vector<double> inv_L_diag_;   // [cap_] precomputed 1 / L[i, i]
    std::vector<double> alpha_, alpha_tmp_; // [cap_] L^{-T} L^{-1} y_warped_ and pre-commit incremental scratch
    std::vector<double> best_post_u_;       // [d_] normalized coordinates of fitted point with minimum GP posterior mean
    std::vector<std::size_t> order_;   // [cap_] rank sorting scratch
    QueryScratch default_q_;

    static double apply_bilog(double y, double scale) noexcept {
        const double ay = std::abs(y);
        if (ay == 0.0) return 0.0;
        const double ratio = ay / scale;
        if (std::isfinite(ratio)) {
            return std::copysign(std::log1p(ratio), y);
        }
        // Overflow-safe exact log(1 + ay/scale) = log(ay) - log(scale) + log1p(scale/ay)
        const double inv = scale / ay;
        const double mag = std::log(ay) - std::log(scale) + (std::isfinite(inv) ? std::log1p(inv) : 0.0);
        return std::copysign(mag, y);
    }

    double matern52_scaled(const double* sa, const double* sb) const noexcept {
        double r2 = 0.0;
        for (std::size_t j = 0; j < d_; ++j) {
            const double diff = sa[j] - sb[j];
            r2 += diff * diff;
        }
        const double r = std::sqrt(r2);
        const double s5r = 2.2360679774997896964 * r;
        return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
    }

    void to_unit_checked(View<const double> x, double* u_out, const char* ctx) const {
        if (x.size != d_) throw std::invalid_argument(ctx);
        for (std::size_t j = 0; j < d_; ++j) {
            if (!std::isfinite(x[j])) throw std::domain_error("nonfinite RankGpModel coordinate");
            const double lo = lo_[j], hi = hi_[j];
            if (x[j] <= lo) u_out[j] = 0.0;
            else if (x[j] >= hi) u_out[j] = 1.0;
            else u_out[j] = real::clamp_box((x[j] - lo) / span_[j], 0.0, 1.0);
        }
    }

    bool factor_cholesky_row(std::size_t i, double nug) noexcept {
        const double* si = u_fit_scaled_.data() + i * d_;
        double* Li = L_.data() + i * cap_;
        for (std::size_t j = 0; j < i; ++j) {
            const double* Lj = L_.data() + j * cap_;
            double sum = matern52_scaled(si, u_fit_scaled_.data() + j * d_);
            for (std::size_t k = 0; k < j; ++k) sum -= Li[k] * Lj[k];
            Li[j] = sum * inv_L_diag_[j];
        }
        double diag_s = 1.0 + nug;
        for (std::size_t k = 0; k < i; ++k) diag_s -= Li[k] * Li[k];
        if (diag_s <= 1e-13 || !std::isfinite(diag_s)) return false;
        const double diag = std::sqrt(diag_s);
        Li[i] = diag;
        inv_L_diag_[i] = 1.0 / diag;
        return true;
    }

    template<std::size_t B_STATIC, bool Interruptible, class CancelFn>
    bool solve_trsm_fixed(double* var_out, double* v_out_rows, std::size_t v_stride,
                          BlockScratch& bs, [[maybe_unused]] CancelFn&& is_cancelled) const noexcept {
        double v_norm2[B_STATIC] = {};
        const double* inv_d = inv_L_diag_.data();
        const double* k_mat = bs.k_q.data();
        double* v_mat = bs.v_q.data();
        [[maybe_unused]] const std::size_t chk_mask = (m_fit_ >= 512) ? 15 : 63;
        for (std::size_t i = 0; i < m_fit_; ++i) {
            if constexpr (Interruptible) {
                if ((i & chk_mask) == chk_mask && is_cancelled()) return false;
            }
            const double* Li = L_.data() + i * cap_;
            const double* ki = k_mat + i * B_STATIC;
            double s[B_STATIC];
            for (std::size_t b = 0; b < B_STATIC; ++b) s[b] = ki[b];
            for (std::size_t k = 0; k < i; ++k) {
                const double lik = Li[k];
                const double* vk = v_mat + k * B_STATIC;
                for (std::size_t b = 0; b < B_STATIC; ++b) s[b] -= lik * vk[b];
            }
            const double id = inv_d[i];
            double* vi = v_mat + i * B_STATIC;
            for (std::size_t b = 0; b < B_STATIC; ++b) {
                const double val = s[b] * id;
                vi[b] = val;
                v_norm2[b] += val * val;
            }
        }
        if constexpr (Interruptible) {
            if (is_cancelled()) return false;
        }
        for (std::size_t b = 0; b < B_STATIC; ++b) {
            var_out[b] = std::max(0.0, 1.0 - v_norm2[b]);
        }
        if (v_out_rows) {
            for (std::size_t b = 0; b < B_STATIC; ++b) {
                double* dst = v_out_rows + b * v_stride;
                for (std::size_t i = 0; i < m_fit_; ++i) dst[i] = v_mat[i * B_STATIC + b];
            }
        }
        return true;
    }

    template<bool Interruptible, class CancelFn>
    bool predict_block_impl_cancel(View<const double> xs, std::size_t count, double* mu_out, double* var_out,
                                   double* v_out_rows, std::size_t v_stride, bool write_v, BlockScratch& bs,
                                   [[maybe_unused]] CancelFn&& is_cancelled) const {
        if (count == 0) return true;
        if (count > block_width)
            throw std::invalid_argument("RankGpModel::predict_block count exceeds block_width");
        if (!xs.data || !mu_out || !var_out)
            throw std::invalid_argument("RankGpModel::predict_block null buffer");
        if (bs.u_q.size() != detail::checked_mul(block_width, d_) ||
            bs.k_q.size() != detail::checked_mul(cap_, block_width) ||
            bs.v_q.size() != detail::checked_mul(cap_, block_width))
            throw std::invalid_argument("RankGpModel::predict_block incompatible BlockScratch");
        if (xs.size < detail::checked_mul(count, d_))
            throw std::invalid_argument("RankGpModel::predict_block input buffer too small");
        for (std::size_t b = 0; b < count; ++b) {
            to_unit_checked({xs.data + b * d_, d_}, bs.u_q.data() + b * d_,
                            "RankGpModel::predict_block input dimension mismatch");
        }
        if (!ready()) {
            for (std::size_t b = 0; b < count; ++b) { mu_out[b] = 0.0; var_out[b] = 1.0; }
            return true;
        }
        if (write_v && (!v_out_rows || v_stride < m_fit_))
            throw std::invalid_argument("RankGpModel::predict_block_with_v invalid v_out buffer or stride");
        if constexpr (Interruptible) {
            if (is_cancelled()) return false;
        }
        for (std::size_t b = 0; b < count; ++b) {
            double* uq = bs.u_q.data() + b * d_;
            for (std::size_t j = 0; j < d_; ++j) uq[j] *= inv_ell_[j];
            mu_out[b] = 0.0;
        }
        const double* alpha = alpha_.data();
        [[maybe_unused]] const std::size_t kern_chk_mask = (m_fit_ >= 512 || d_ >= 32) ? 15 : 63;
        for (std::size_t i = 0; i < m_fit_; ++i) {
            if constexpr (Interruptible) {
                if ((i & kern_chk_mask) == kern_chk_mask && is_cancelled()) return false;
            }
            const double* si = u_fit_scaled_.data() + i * d_;
            const double ai = alpha[i];
            double* ki_row = bs.k_q.data() + i * count;
            for (std::size_t b = 0; b < count; ++b) {
                const double ki = matern52_scaled(bs.u_q.data() + b * d_, si);
                ki_row[b] = ki;
                mu_out[b] += ki * ai;
            }
        }
        if (count == 16) {
            return solve_trsm_fixed<16, Interruptible>(var_out, v_out_rows, v_stride, bs, is_cancelled);
        } else if (count == 8) {
            return solve_trsm_fixed<8, Interruptible>(var_out, v_out_rows, v_stride, bs, is_cancelled);
        } else if (count == 4) {
            return solve_trsm_fixed<4, Interruptible>(var_out, v_out_rows, v_stride, bs, is_cancelled);
        } else if (count == 2) {
            return solve_trsm_fixed<2, Interruptible>(var_out, v_out_rows, v_stride, bs, is_cancelled);
        } else if (count == 1) {
            return solve_trsm_fixed<1, Interruptible>(var_out, v_out_rows, v_stride, bs, is_cancelled);
        } else {
            double v_norm2[block_width] = {};
            const double* inv_d = inv_L_diag_.data();
            const double* k_mat = bs.k_q.data();
            double* v_mat = bs.v_q.data();
            [[maybe_unused]] const std::size_t chk_mask = (m_fit_ >= 512) ? 15 : 63;
            for (std::size_t i = 0; i < m_fit_; ++i) {
                if constexpr (Interruptible) {
                    if ((i & chk_mask) == chk_mask && is_cancelled()) return false;
                }
                const double* Li = L_.data() + i * cap_;
                const double* ki = k_mat + i * count;
                double s[block_width];
                for (std::size_t b = 0; b < count; ++b) s[b] = ki[b];
                for (std::size_t k = 0; k < i; ++k) {
                    const double lik = Li[k];
                    const double* vk = v_mat + k * count;
                    for (std::size_t b = 0; b < count; ++b) s[b] -= lik * vk[b];
                }
                const double id = inv_d[i];
                double* vi = v_mat + i * count;
                for (std::size_t b = 0; b < count; ++b) {
                    const double val = s[b] * id;
                    vi[b] = val;
                    v_norm2[b] += val * val;
                }
            }
            if constexpr (Interruptible) {
                if (is_cancelled()) return false;
            }
            for (std::size_t b = 0; b < count; ++b) var_out[b] = std::max(0.0, 1.0 - v_norm2[b]);
            if (v_out_rows) {
                for (std::size_t b = 0; b < count; ++b) {
                    double* dst = v_out_rows + b * v_stride;
                    for (std::size_t i = 0; i < m_fit_; ++i) dst[i] = v_mat[i * count + b];
                }
            }
            return true;
        }
    }

    // Cache the winning observation before later samples can evict it from the archive.
    void commit_posterior_best() noexcept {
        std::size_t winner = 0;
        best_post_mu_ = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < m_; ++i) {
            const double mu = y_warped_[i] - active_nugget_ * alpha_[i];
            if (mu < best_post_mu_) {
                winner = i;
                best_post_mu_ = mu;
            }
        }
        best_post_oriented_y_ = y_oriented_[winner];
        std::copy_n(u_arch_.data() + winner * d_, d_, best_post_u_.data());
    }

    template<bool ForceFull, int InjectFail, class CancelFn>
    FitStatus fit_impl(CancelFn&& is_cancelled, bool force_ard) noexcept {
        auto fail_fit = [&](FitStatus st) noexcept -> FitStatus {
            fitted_ = false;
            evicted_since_fit_ = false;
            ard_fitted_ = false;
            ard_from_data_ = false;
            m_fit_ = 0;
            y_min_warped_ = 0.0;
            active_nugget_ = 0.0;
            best_post_mu_ = 0.0;
            best_post_oriented_y_ = 0.0;
            std::fill(best_post_u_.begin(), best_post_u_.end(), 0.0);
            std::fill(alpha_.begin(), alpha_.end(), 0.0);
            // Reset lengthscales back to deterministic isotropic prior so kernel_corr() never exposes
            // partially-updated lengthscales when !ready() (C05).
            const double init_ell = std::sqrt(double(d_)) * 0.35;
            std::fill(ell_.begin(), ell_.end(), init_ell);
            std::fill(ell_fit_.begin(), ell_fit_.end(), init_ell);
            std::fill(inv_ell_.begin(), inv_ell_.end(), 1.0 / init_ell);
            last_fit_status_ = st;
            return st;
        };
        if (m_ < 4) return fail_fit(FitStatus::numerical_failure);
        if (is_cancelled()) { last_fit_status_ = FitStatus::cancelled; return FitStatus::cancelled; }
        if constexpr (!ForceFull && InjectFail == 0) {
            const bool want_data_ard_fast = cfg_.ard_lengthscales && m_ >= 6;
            if (fitted_ && m_fit_ == m_ && samples_since_fit_ == 0 && !evicted_since_fit_ &&
                ard_fitted_ && (!want_data_ard_fast || (ard_from_data_ && !force_ard && samples_since_ard_fit_ < cfg_.ard_refit_interval))) {
                ++noop_fits_;
                last_fit_status_ = FitStatus::success;
                return FitStatus::success;
            }
        }

        std::iota(order_.begin(), order_.begin() + m_, 0);
        std::sort(order_.begin(), order_.begin() + m_, [&](std::size_t a, std::size_t b) {
            return y_oriented_[a] == y_oriented_[b] ? a < b : y_oriented_[a] < y_oriented_[b];
        });
        if (is_cancelled()) { last_fit_status_ = FitStatus::cancelled; return FitStatus::cancelled; }

        double new_std_y_lo = 0.0, new_std_span = 1.0, new_std_half_lo = 0.0, new_std_half_span = 1.0;
        double new_std_mean_u = 0.0, new_std_sd_u = 1.0, new_bilog_scale = 1.0;
        bool new_std_finite_span = true, new_std_is_const = true;

        if (cfg_.transform == TargetTransform::rank_normal) {
            new_std_is_const = (y_oriented_[order_[0]] == y_oriented_[order_[m_ - 1]]);
            std::size_t r = 0;
            while (r < m_) {
                std::size_t r_end = r + 1;
                // Exact equality preserves strict monotone invariance across arbitrary objective scales (1e-300..1e300).
                while (r_end < m_ && y_oriented_[order_[r_end]] == y_oriented_[order_[r]]) ++r_end;
                // Blom's formula for 1-based rank i = r + 1: p = (i - 3/8) / (m + 1/4) = (r_0based + 0.625) / (m + 0.25).
                // Symmetric around 0.5: an all-tied archive maps exactly to p = 0.5 (z = 0.0).
                const double avg_rank = 0.5 * double(r + r_end - 1);
                const double p = (avg_rank + 0.625) / (double(m_) + 0.25);
                const double z = detail::norm_inv_cdf(p);
                for (std::size_t t = r; t < r_end; ++t) y_warped_[order_[t]] = z;
                r = r_end;
            }
        } else {
            // Overflow- and subnormal-safe z-score standardization (or scale-invariant bilog + z-score):
            // - Never forms 1/span (which overflows for subnormal spans like 1e-310).
            // - Handles opposite-sign +/-DBL_MAX spans (where y_hi - y_lo overflows) via 0.5 rescaling.
            if (cfg_.transform == TargetTransform::bilog_standardized) {
                // Scale s = median non-zero |y| (uses default_q_.v_q scratch before Cholesky; zero allocations)
                double* abs_buf = default_q_.v_q.data();
                std::size_t nz = 0;
                for (std::size_t i = 0; i < m_; ++i) {
                    const double ay = std::abs(y_oriented_[i]);
                    if (ay > 0.0) abs_buf[nz++] = ay;
                }
                if (nz > 0) {
                    const std::size_t mid = nz / 2;
                    std::nth_element(abs_buf, abs_buf + mid, abs_buf + nz);
                    new_bilog_scale = abs_buf[mid];
                }
            }
            const bool is_bilog = (cfg_.transform == TargetTransform::bilog_standardized);
            auto raw_val = [&](std::size_t idx) noexcept -> double {
                return is_bilog ? apply_bilog(y_oriented_[idx], new_bilog_scale) : y_oriented_[idx];
            };
            const double y_lo = raw_val(order_[0]);
            const double y_hi = raw_val(order_[m_ - 1]);
            new_std_y_lo = is_bilog ? y_oriented_[order_[0]] : y_lo;
            if (y_lo == y_hi) {
                std::fill(y_warped_.begin(), y_warped_.begin() + m_, 0.0);
            } else {
                const double span = y_hi - y_lo;
                const bool finite_span = std::isfinite(span) && span > 0.0;
                const double half_lo = 0.5 * y_lo;
                const double half_span = 0.5 * y_hi - half_lo;
                auto to_unit_y = [&](double y) noexcept -> double {
                    if (finite_span) return (y - y_lo) / span;
                    return (0.5 * y - half_lo) / half_span;
                };
                if (!finite_span && (!std::isfinite(half_span) || !(half_span > 0.0))) {
                    std::fill(y_warped_.begin(), y_warped_.begin() + m_, 0.0);
                } else {
                    double mean_u = 0.0;
                    for (std::size_t i = 0; i < m_; ++i) mean_u += to_unit_y(raw_val(i));
                    mean_u /= double(m_);
                    double var_u = 0.0;
                    for (std::size_t i = 0; i < m_; ++i) {
                        const double df = to_unit_y(raw_val(i)) - mean_u;
                        var_u += df * df;
                    }
                    const double sd_u = std::sqrt(var_u / double(m_));
                    if (!std::isfinite(sd_u) || sd_u <= 1e-15) {
                        std::fill(y_warped_.begin(), y_warped_.begin() + m_, 0.0);
                    } else {
                        for (std::size_t i = 0; i < m_; ++i) {
                            y_warped_[i] = (to_unit_y(raw_val(i)) - mean_u) / sd_u;
                        }
                        new_std_y_lo = y_lo;
                        new_std_span = span;
                        new_std_half_lo = half_lo;
                        new_std_half_span = half_span;
                        new_std_finite_span = finite_span;
                        new_std_mean_u = mean_u;
                        new_std_sd_u = sd_u;
                        new_std_is_const = false;
                    }
                }
            }
        }

        for (std::size_t i = 0; i < m_; ++i) {
            if (!std::isfinite(y_warped_[i])) return fail_fit(FitStatus::numerical_failure);
        }
        const double new_y_min = y_warped_[order_[0]];
        if (is_cancelled()) { last_fit_status_ = FitStatus::cancelled; return FitStatus::cancelled; }

        // Two-speed hybrid ARD + incremental O(M^2) Cholesky append (V8.0a):
        // - Hold committed ARD lengthscales for up to ard_refit_interval samples when no eviction occurred and
        //   data-driven ARD has already run (if enabled and m_ >= 6); recompute ARD whenever forced by interval,
        //   eviction, first fit, or m_ crossing 6.
        // - ARD writes only to ell_ (not read by predict()), so cancelling here preserves any prior snapshot.
        const double base_scale = std::sqrt(double(d_));
        const bool want_data_ard = cfg_.ard_lengthscales && m_ >= 6;
        const bool need_ard_recompute =
            !fitted_ || !ard_fitted_ || evicted_since_fit_ ||
            (want_data_ard && (!ard_from_data_ || force_ard || samples_since_ard_fit_ >= cfg_.ard_refit_interval));
        [[maybe_unused]] bool ell_unchanged = false;
        bool computed_data_ard = ard_from_data_;

        if (need_ard_recompute) {
            if (want_data_ard) {
                const std::size_t top_m = std::max<std::size_t>(4, m_ / 2);
                const std::size_t ard_chk_mask = (m_ >= 128) ? 0 : 3;
                for (std::size_t j = 0; j < d_; ++j) {
                    if ((j & ard_chk_mask) == ard_chk_mask && is_cancelled()) {
                        last_fit_status_ = FitStatus::cancelled;
                        return FitStatus::cancelled;
                    }
                    double mu = 0.0;
                    for (std::size_t r = 0; r < top_m; ++r) mu += u_arch_[order_[r] * d_ + j];
                    mu /= double(top_m);
                    double v = 0.0;
                    for (std::size_t r = 0; r < top_m; ++r) {
                        const double df = u_arch_[order_[r] * d_ + j] - mu;
                        v += df * df;
                    }
                    const double sd = std::sqrt(v / double(top_m));
                    ell_[j] = real::clamp_box(sd * base_scale * 1.4, 0.06 * base_scale, 1.8 * base_scale);
                }
                computed_data_ard = true;
            } else {
                std::fill(ell_.begin(), ell_.end(), 0.35 * base_scale);
                computed_data_ard = false;
            }
            if (is_cancelled()) { last_fit_status_ = FitStatus::cancelled; return FitStatus::cancelled; }
            if constexpr (!ForceFull) {
                ell_unchanged = fitted_ && ard_fitted_ && std::equal(ell_.begin(), ell_.end(), ell_fit_.begin());
            }
        } else {
            if constexpr (!ForceFull) {
                ell_unchanged = true;
            }
        }

        // Fast incremental O(M^2) Cholesky row-append path when archive only grew and lengthscales are unchanged.
        // Writes strictly to rows >= m_fit_ and alpha_tmp_, so cancelling anywhere here preserves the prior snapshot!
        // Nugget policy (B03): appends continue at the active snapshot's active_nugget_ (by Cauchy interlacing,
        // lowering an already-escalated nugget requires full re-factorization); any fallback to full Cholesky
        // restarts jitter from max(1e-9, cfg_.nugget).
        if constexpr (!ForceFull) {
            if (fitted_ && m_fit_ >= 4 && m_ >= m_fit_ && !evicted_since_fit_ && ell_unchanged && active_nugget_ > 0.0) {
                if constexpr (InjectFail == 0) {
                    if (m_ == m_fit_ && samples_since_fit_ == 0) {
                        if (need_ard_recompute) {
                            samples_since_ard_fit_ = 0;
                            ard_from_data_ = computed_data_ard;
                            if (want_data_ard) ++ard_refits_;
                        }
                        ++noop_fits_;
                        last_fit_status_ = FitStatus::success;
                        return FitStatus::success;
                    }
                }
                const std::size_t m0 = m_fit_;
                const double nug_inc = active_nugget_;
                const std::size_t scale_chk_mask = (d_ >= 32) ? 7 : 31;
                for (std::size_t i = m0; i < m_; ++i) {
                    if (((i - m0) & scale_chk_mask) == scale_chk_mask && is_cancelled()) {
                        last_fit_status_ = FitStatus::cancelled;
                        return FitStatus::cancelled;
                    }
                    const double* ui = u_arch_.data() + i * d_;
                    double* si = u_fit_scaled_.data() + i * d_;
                    for (std::size_t j = 0; j < d_; ++j) si[j] = ui[j] * inv_ell_[j];
                }

                bool inc_ok = true;
                const std::size_t inc_row_mask = (m_ >= 256) ? 1 : 7;
                for (std::size_t i = m0; i < m_; ++i) {
                    if (((i - m0) & inc_row_mask) == inc_row_mask && is_cancelled()) {
                        last_fit_status_ = FitStatus::cancelled;
                        return FitStatus::cancelled;
                    }
                    if (!factor_cholesky_row(i, nug_inc)) { inc_ok = false; break; }
                    if constexpr (InjectFail == 1 || InjectFail == 3 || InjectFail == 4) {
                        if (i == m0) { inc_ok = false; break; }
                    }
                }

                if (inc_ok) {
                    const std::size_t tri_chk_mask = (m_ >= 256) ? 15 : 31;
                    double* vq = default_q_.v_q.data();
                    for (std::size_t i = 0; i < m_; ++i) {
                        if ((i & tri_chk_mask) == tri_chk_mask && is_cancelled()) {
                            last_fit_status_ = FitStatus::cancelled;
                            return FitStatus::cancelled;
                        }
                        const double* Li = L_.data() + i * cap_;
                        double s = y_warped_[i];
                        for (std::size_t k = 0; k < i; ++k) s -= Li[k] * vq[k];
                        const double vi = s * inv_L_diag_[i];
                        if constexpr (InjectFail == 2) {
                            if (i == m0) { inc_ok = false; break; }
                        }
                        if (!std::isfinite(vi)) { inc_ok = false; break; }
                        vq[i] = vi;
                    }
                    for (std::size_t ii = m_; inc_ok && ii-- > 0;) {
                        if ((ii & tri_chk_mask) == 0 && is_cancelled()) {
                            last_fit_status_ = FitStatus::cancelled;
                            return FitStatus::cancelled;
                        }
                        double s = vq[ii];
                        for (std::size_t k = ii + 1; k < m_; ++k) s -= L_[k * cap_ + ii] * alpha_tmp_[k];
                        const double ai = s * inv_L_diag_[ii];
                        if (!std::isfinite(ai)) { inc_ok = false; break; }
                        alpha_tmp_[ii] = ai;
                    }
                    if (inc_ok && is_cancelled()) {
                        last_fit_status_ = FitStatus::cancelled;
                        return FitStatus::cancelled;
                    }
                    if (inc_ok) {
                        std::copy(alpha_tmp_.begin(), alpha_tmp_.begin() + m_, alpha_.begin());
                        for (std::size_t r = 0; r < m_; ++r) {
                            y_fit_oriented_[r] = y_oriented_[order_[r]];
                            y_fit_warped_[r] = y_warped_[order_[r]];
                        }
                        std_y_lo_ = new_std_y_lo;
                        std_span_ = new_std_span;
                        std_half_lo_ = new_std_half_lo;
                        std_half_span_ = new_std_half_span;
                        std_finite_span_ = new_std_finite_span;
                        std_mean_u_ = new_std_mean_u;
                        std_sd_u_ = new_std_sd_u;
                        std_bilog_scale_ = new_bilog_scale;
                        std_is_const_ = new_std_is_const;
                        y_min_warped_ = new_y_min;
                        commit_posterior_best();
                        m_fit_ = m_;
                        samples_since_fit_ = 0;
                        if (need_ard_recompute) {
                            samples_since_ard_fit_ = 0;
                            ard_from_data_ = computed_data_ard;
                            if (want_data_ard) ++ard_refits_;
                        }
                        ++incremental_fits_;
                        last_fit_status_ = FitStatus::success;
                        return FitStatus::success;
                    }
                }
                // Check cancellation right before invalidating the prior snapshot for full fallback (B03).
                if (is_cancelled()) {
                    last_fit_status_ = FitStatus::cancelled;
                    return FitStatus::cancelled;
                }
            }
        }

        // Ensure ell_ matches committed ell_fit_ whenever ARD was not recomputed on this call (protects against
        // partially mutated ell_ left over from an earlier cancelled ARD attempt, B05).
        if (!need_ard_recompute) std::copy(ell_fit_.begin(), ell_fit_.end(), ell_.begin());

        // Explicitly invalidate old snapshot before mutating in-place fitted buffers for full O(M^3) Cholesky.
        fitted_ = false;
        m_fit_ = 0;
        active_nugget_ = 0.0;

        double nug = std::max(1e-9, cfg_.nugget);
        const std::size_t row_chk_mask = (m_ >= 256) ? 3 : 15;

        // Zero-allocation profile Log-Marginal Likelihood (LML) tuning of global lengthscale factor & noise nugget.
        // Concentrates out optimal signal variance sigma_f^2 = ||v||^2 / m, adapting automatically to sharp/oscillatory
        // landscapes (small lengthscale), smooth landscapes (large lengthscale), and noisy evaluations (higher nugget).
        if (cfg_.optimize_hyperparams && need_ard_recompute && m_ >= 8) {
            const double min_nug = std::max(1e-5, cfg_.nugget);
            double best_lml = -std::numeric_limits<double>::infinity();
            double best_s = 1.0;
            double best_nug = nug;
            const double m_d = double(m_);
            auto eval_lml = [&](double s_mult, double cand_nug) noexcept -> double {
                for (std::size_t j = 0; j < d_; ++j) {
                    const double ej = real::clamp_box(ell_[j] * s_mult, 0.02 * base_scale, 3.0 * base_scale);
                    inv_ell_[j] = 1.0 / ej;
                }
                for (std::size_t i = 0; i < m_; ++i) {
                    const double* ui = u_arch_.data() + i * d_;
                    double* si = u_fit_scaled_.data() + i * d_;
                    for (std::size_t j = 0; j < d_; ++j) si[j] = ui[j] * inv_ell_[j];
                }
                double log_det = 0.0;
                for (std::size_t i = 0; i < m_; ++i) {
                    if (!factor_cholesky_row(i, cand_nug)) return -std::numeric_limits<double>::infinity();
                    log_det += std::log(L_[i * cap_ + i]);
                }
                double* vq = default_q_.v_q.data();
                double v_norm2 = 0.0;
                for (std::size_t i = 0; i < m_; ++i) {
                    const double* Li = L_.data() + i * cap_;
                    double s = y_warped_[i];
                    for (std::size_t k = 0; k < i; ++k) s -= Li[k] * vq[k];
                    const double vi = s * inv_L_diag_[i];
                    if (!std::isfinite(vi)) return -std::numeric_limits<double>::infinity();
                    vq[i] = vi;
                    v_norm2 += vi * vi;
                }
                const double sigma2 = std::max(1e-12, v_norm2 / m_d);
                return -0.5 * m_d * std::log(sigma2) - log_det;
            };
            static constexpr double s_grid[5] = {0.10, 0.25, 0.55, 1.15, 2.20};
            const double nug_grid[3] = {min_nug, std::max(min_nug, 0.03), std::max(min_nug, 0.25)};
            for (double s_mult : s_grid) {
                for (double cand_nug : nug_grid) {
                    if (is_cancelled()) return fail_fit(FitStatus::cancelled);
                    const double lml = eval_lml(s_mult, cand_nug);
                    if (std::isfinite(lml) && lml > best_lml) {
                        best_lml = lml;
                        best_s = s_mult;
                        best_nug = cand_nug;
                    }
                }
            }
            if (std::isfinite(best_lml)) {
                const double s_ref[2] = {best_s * 0.65, best_s * 1.50};
                for (double s_mult : s_ref) {
                    if (is_cancelled()) return fail_fit(FitStatus::cancelled);
                    const double lml = eval_lml(s_mult, best_nug);
                    if (std::isfinite(lml) && lml > best_lml) {
                        best_lml = lml;
                        best_s = s_mult;
                    }
                }
                const double n_ref[2] = {std::max(min_nug, best_nug * 0.25), std::min(0.80, best_nug * 3.0)};
                for (double cand_nug : n_ref) {
                    if (cand_nug == best_nug) continue;
                    if (is_cancelled()) return fail_fit(FitStatus::cancelled);
                    const double lml = eval_lml(best_s, cand_nug);
                    if (std::isfinite(lml) && lml > best_lml) {
                        best_lml = lml;
                        best_nug = cand_nug;
                    }
                }
                for (std::size_t j = 0; j < d_; ++j) {
                    ell_[j] = real::clamp_box(ell_[j] * best_s, 0.02 * base_scale, 3.0 * base_scale);
                }
                nug = best_nug;
            }
        }

        for (std::size_t j = 0; j < d_; ++j) inv_ell_[j] = 1.0 / ell_[j];
        const std::size_t scale_chk_mask = (d_ >= 32) ? 7 : 31;
        for (std::size_t i = 0; i < m_; ++i) {
            if ((i & scale_chk_mask) == scale_chk_mask && is_cancelled()) return fail_fit(FitStatus::cancelled);
            const double* ui = u_arch_.data() + i * d_;
            double* si = u_fit_scaled_.data() + i * d_;
            for (std::size_t j = 0; j < d_; ++j) si[j] = ui[j] * inv_ell_[j];
        }
        bool spd_ok = false;
        for (int attempt = 0; attempt < 6 && !spd_ok; ++attempt) {
            if (is_cancelled()) return fail_fit(FitStatus::cancelled);
            spd_ok = true;
            for (std::size_t i = 0; i < m_; ++i) {
                if ((i & row_chk_mask) == row_chk_mask && is_cancelled()) return fail_fit(FitStatus::cancelled);
                if constexpr (InjectFail == 3) {
                    if (attempt == 0 && i == 0) { spd_ok = false; break; }
                } else if constexpr (InjectFail == 4) {
                    if (i == 0) { spd_ok = false; break; }
                }
                if (!factor_cholesky_row(i, nug)) { spd_ok = false; break; }
            }
            if (!spd_ok) nug *= 10.0;
        }
        if (!spd_ok) return fail_fit(FitStatus::numerical_failure);

        const std::size_t tri_chk_mask = (m_ >= 256) ? 15 : 31;
        if (is_cancelled()) return fail_fit(FitStatus::cancelled);
        double* vq = default_q_.v_q.data();
        for (std::size_t i = 0; i < m_; ++i) {
            if ((i & tri_chk_mask) == tri_chk_mask && is_cancelled()) return fail_fit(FitStatus::cancelled);
            const double* Li = L_.data() + i * cap_;
            double s = y_warped_[i];
            for (std::size_t k = 0; k < i; ++k) s -= Li[k] * vq[k];
            const double vi = s * inv_L_diag_[i];
            if (!std::isfinite(vi)) return fail_fit(FitStatus::numerical_failure);
            vq[i] = vi;
        }
        for (std::size_t ii = m_; ii-- > 0;) {
            if ((ii & tri_chk_mask) == 0 && is_cancelled()) return fail_fit(FitStatus::cancelled);
            double s = vq[ii];
            for (std::size_t k = ii + 1; k < m_; ++k) s -= L_[k * cap_ + ii] * alpha_[k];
            const double ai = s * inv_L_diag_[ii];
            if (!std::isfinite(ai)) return fail_fit(FitStatus::numerical_failure);
            alpha_[ii] = ai;
        }
        if (is_cancelled()) return fail_fit(FitStatus::cancelled);

        for (std::size_t r = 0; r < m_; ++r) {
            y_fit_oriented_[r] = y_oriented_[order_[r]];
            y_fit_warped_[r] = y_warped_[order_[r]];
        }
        std_y_lo_ = new_std_y_lo;
        std_span_ = new_std_span;
        std_half_lo_ = new_std_half_lo;
        std_half_span_ = new_std_half_span;
        std_finite_span_ = new_std_finite_span;
        std_mean_u_ = new_std_mean_u;
        std_sd_u_ = new_std_sd_u;
        std_bilog_scale_ = new_bilog_scale;
        std_is_const_ = new_std_is_const;
        std::copy(ell_.begin(), ell_.end(), ell_fit_.begin());
        ard_fitted_ = true;
        ard_from_data_ = computed_data_ard;
        evicted_since_fit_ = false;
        y_min_warped_ = new_y_min;
        active_nugget_ = nug;
        commit_posterior_best();
        m_fit_ = m_;
        samples_since_fit_ = 0;
        if (need_ard_recompute) {
            samples_since_ard_fit_ = 0;
            if (want_data_ard) ++ard_refits_;
        }
        fitted_ = true;
        ++full_fits_;
        last_fit_status_ = FitStatus::success;
        return FitStatus::success;
    }

public:
    RankGpModel(std::size_t dim, SurrogateConfig cfg = {}) :
        d_(dim), cap_(std::max<std::size_t>(8, cfg.max_archive)), cfg_(cfg), default_q_(1, 1) {
        if (!d_ || cap_ > 2048 || cfg.ard_refit_interval < 1 || !std::isfinite(cfg.lcb_kappa) || cfg.lcb_kappa < 0.0 ||
            !std::isfinite(cfg.nugget) || cfg.nugget <= 0.0)
            throw std::invalid_argument("RankGpModel invalid dimension, archive capacity (<=2048) or hyperparameters");
        lo_.assign(d_, 0.0);
        hi_.assign(d_, 1.0);
        span_.assign(d_, 1.0);
        u_arch_.assign(detail::checked_mul(cap_, d_), 0.0);
        u_fit_scaled_.assign(detail::checked_mul(cap_, d_), 0.0);
        y_oriented_.assign(cap_, 0.0);
        age_.assign(cap_, 0);
        y_warped_.assign(cap_, 0.0);
        y_fit_oriented_.assign(cap_, 0.0);
        y_fit_warped_.assign(cap_, 0.0);
        const double init_ell = std::sqrt(double(d_)) * 0.35;
        ell_.assign(d_, init_ell);
        ell_fit_.assign(d_, init_ell);
        inv_ell_.assign(d_, 1.0 / init_ell);
        L_.assign(detail::checked_mul(cap_, cap_), 0.0);
        inv_L_diag_.assign(cap_, 1.0);
        alpha_.assign(cap_, 0.0);
        alpha_tmp_.assign(cap_, 0.0);
        best_post_u_.assign(d_, 0.0);
        order_.assign(cap_, 0);
        default_q_ = QueryScratch(d_, cap_);
    }

    QueryScratch make_query_scratch() const { return QueryScratch(d_, cap_); }
    BlockScratch make_block_scratch() const { return BlockScratch(d_, cap_); }

    template<class Problem>
    void reset(Problem const& problem) {
        if (problem.size() != d_)
            throw std::invalid_argument("RankGpModel::reset problem dimension mismatch");
        detail::validate_box_bounds(problem, d_);
        m_ = 0;
        m_fit_ = 0;
        step_ = 0;
        samples_since_fit_ = 0;
        samples_since_ard_fit_ = 0;
        full_fits_ = 0;
        incremental_fits_ = 0;
        noop_fits_ = 0;
        ard_refits_ = 0;
        fitted_ = false;
        evicted_since_fit_ = false;
        ard_fitted_ = false;
        ard_from_data_ = false;
        last_fit_status_ = FitStatus::numerical_failure;
        y_min_warped_ = 0.0;
        active_nugget_ = 0.0;
        best_post_mu_ = 0.0;
        best_post_oriented_y_ = 0.0;
        std::fill(best_post_u_.begin(), best_post_u_.end(), 0.0);
        std_y_lo_ = 0.0; std_span_ = 1.0; std_half_lo_ = 0.0; std_half_span_ = 1.0;
        std_mean_u_ = 0.0; std_sd_u_ = 1.0; std_bilog_scale_ = 1.0; std_finite_span_ = true; std_is_const_ = true;
        std::fill(alpha_.begin(), alpha_.end(), 0.0);
        std::fill(alpha_tmp_.begin(), alpha_tmp_.end(), 0.0);
        const double init_ell = std::sqrt(double(d_)) * 0.35;
        for (std::size_t j = 0; j < d_; ++j) {
            lo_[j] = problem.lower(j);
            hi_[j] = problem.upper(j);
            span_[j] = hi_[j] - lo_[j];
            ell_[j] = init_ell;
            ell_fit_[j] = init_ell;
            inv_ell_[j] = 1.0 / init_ell;
        }
    }

    std::size_t dim() const noexcept { return d_; }
    std::size_t size() const noexcept { return m_; }
    std::size_t fitted_size() const noexcept { return fitted_ ? m_fit_ : 0; }
    std::uint64_t samples_since_fit() const noexcept { return samples_since_fit_; }
    std::uint64_t samples_since_ard_fit() const noexcept { return samples_since_ard_fit_; }
    std::uint64_t full_fits() const noexcept { return full_fits_; }
    std::uint64_t incremental_fits() const noexcept { return incremental_fits_; }
    std::uint64_t noop_fits() const noexcept { return noop_fits_; }
    std::uint64_t ard_refits() const noexcept { return ard_refits_; }
    static std::size_t adaptive_tile_cap(std::size_t m_fit, bool is_timed) noexcept {
        if (!is_timed) return block_width;
        if (m_fit >= 1024) return 2;
        if (m_fit >= 512) return 4;
        if (m_fit >= 256) return 8;
        return block_width;
    }
    std::size_t capacity() const noexcept { return cap_; }
    // True whenever a valid immutable fitted snapshot exists (may be slightly stale if add_sample() was called
    // after fit(); V6.1 migration note: callers requiring a fit over every recorded sample should check fresh()).
    bool ready() const noexcept { return fitted_ && m_fit_ >= 4; }
    // True strictly when fitted on all currently recorded samples (zero pending samples since last fit()).
    bool fresh() const noexcept { return fitted_ && m_fit_ >= 4 && samples_since_fit_ == 0; }
    // Exact committed nugget of the active fitted snapshot when ready(), or 0.0 when !ready().
    double active_nugget() const noexcept { return ready() ? active_nugget_ : 0.0; }
    double y_min_warped() const noexcept { return ready() ? y_min_warped_ : 0.0; }
    // Exact latent GP posterior mean min_i (K * alpha)_i = min_i (y_warped[i] - active_nugget * alpha[i]) on the committed snapshot.
    double best_posterior_mean() const noexcept { return ready() ? best_post_mu_ : 0.0; }
    double best_posterior_oriented_y() const noexcept { return ready() ? best_post_oriented_y_ : 0.0; }
    // Writes unnormalized coordinates of the fitted archive point achieving best_posterior_mean() into dst[0..dim()-1]. Zero allocations.
    bool best_posterior_point(View<double> dst) const {
        if (dst.size != d_) throw std::invalid_argument("RankGpModel::best_posterior_point dimension mismatch");
        if (!ready()) return false;
        for (std::size_t j = 0; j < d_; ++j) {
            dst[j] = real::clamp_box(lo_[j] + best_post_u_[j] * span_[j], lo_[j], hi_[j]);
        }
        return true;
    }
    // True when ready() and the active snapshot has degenerate/constant targets (exact target equality on rank_normal,
    // or identical / numerically degenerate transformed span or variance on standardized/bilog_standardized; R2-C02).
    bool is_constant_snapshot() const noexcept { return ready() && std_is_const_; }
    TargetTransform transform() const noexcept { return cfg_.transform; }
    FitStatus last_fit_status() const noexcept { return last_fit_status_; }

    // Checks whether normalized coordinates of x exactly match any point currently in the archive (zero allocations).
    bool contains_point(View<const double> x) const {
        if (x.size != d_) throw std::invalid_argument("RankGpModel::contains_point dimension mismatch");
        for (std::size_t j = 0; j < d_; ++j) {
            if (!std::isfinite(x[j])) throw std::domain_error("nonfinite RankGpModel coordinate");
        }
        for (std::size_t i = 0; i < m_; ++i) {
            const double* ui = u_arch_.data() + i * d_;
            bool same = true;
            for (std::size_t j = 0; j < d_; ++j) {
                const double lo = lo_[j], hi = hi_[j];
                const double u = (x[j] <= lo) ? 0.0 : ((x[j] >= hi) ? 1.0 : real::clamp_box((x[j] - lo) / span_[j], 0.0, 1.0));
                if (u != ui[j]) { same = false; break; }
            }
            if (same) return true;
        }
        return false;
    }

    // Records (x, oriented_y) where smaller oriented_y is strictly better. Zero allocations on valid inputs.
    // Finite coordinates outside [lo, hi] are clamped to box boundaries; non-finite coordinates or targets throw domain_error.
    void add_sample(View<const double> x, double oriented_y) {
        if (x.size != d_) throw std::invalid_argument("RankGpModel::add_sample dimension mismatch");
        if (!std::isfinite(oriented_y)) throw std::domain_error("nonfinite RankGpModel target");
        for (std::size_t j = 0; j < d_; ++j) {
            if (!std::isfinite(x[j])) throw std::domain_error("nonfinite RankGpModel coordinate");
        }
        std::size_t slot = m_;
        if (m_ < cap_) {
            ++m_;
        } else {
            // Protect top 25% elites so local basin precision continually sharpens; evict oldest non-elite.
            std::iota(order_.begin(), order_.begin() + cap_, 0);
            std::sort(order_.begin(), order_.begin() + cap_, [&](std::size_t a, std::size_t b) {
                return y_oriented_[a] == y_oriented_[b] ? age_[a] > age_[b] : y_oriented_[a] < y_oriented_[b];
            });
            const std::size_t protect = std::max<std::size_t>(2, cap_ / 4);
            std::size_t victim = order_[protect];
            std::uint64_t oldest_age = age_[victim];
            for (std::size_t r = protect + 1; r < cap_; ++r) {
                const std::size_t idx = order_[r];
                if (age_[idx] < oldest_age) {
                    oldest_age = age_[idx];
                    victim = idx;
                }
            }
            slot = victim;
            evicted_since_fit_ = true;
        }
        to_unit_checked(x, u_arch_.data() + slot * d_, "RankGpModel::add_sample dimension mismatch");
        y_oriented_[slot] = oriented_y;
        age_[slot] = ++step_;
        // Preserve any previously fitted immutable snapshot (u_fit_scaled_, L_, alpha_, m_fit_) for amortized refit;
        // callers requiring an exact fresh model check fresh() or call fit().
        ++samples_since_fit_;
        ++samples_since_ard_fit_;
    }

    // Fits rank-warped targets, ARD lengthscales, and Cholesky factorization in place. Zero allocations.
    // Cooperative cancellation contract (fit_with_cancel / fit_status / fit):
    // - Pre-invalidation phases (entry, target sort/transform, ARD lengthscales into ell_, and the entire
    //   incremental O(M^2) append path writing strictly rows >= m_fit_ and alpha_tmp_) never mutate the
    //   active snapshot (inv_ell_, u_fit_scaled_[0..m_fit_-1], L_[0..m_fit_-1], inv_L_diag_[0..m_fit_-1],
    //   alpha_, y_min_warped_, active_nugget_): cancelling before invalidation leaves any prior fitted snapshot
    //   100% bit-exact intact.
    // - Once in-place snapshot buffers begin updating for a full O(M^3) Cholesky, fitted_ is cleared
    //   (m_fit_ = 0, active_nugget_ = 0.0) and checkpoints cover scaling, Cholesky rows, forward solve,
    //   backward solve, and pre-commit. Cancelling or failing after invalidation leaves ready() == false,
    //   fitted_size() == 0, active_nugget() == 0.0.
    // - Non-timed budgets (or budget == nullptr) perform zero clock reads (bit-exact work behavior).
    // - Every FitStatus::success return increments strictly one of full_fits(), incremental_fits(), or noop_fits().
    template<class CancelFn>
    FitStatus fit_with_cancel(CancelFn&& is_cancelled, bool force_ard = false) noexcept {
        return fit_impl<false, 0>(std::forward<CancelFn>(is_cancelled), force_ard);
    }

    FitStatus fit_status(Budget* budget = nullptr, bool force_ard = false) noexcept {
        if (!budget || !budget->is_timed()) {
            return fit_with_cancel([]() noexcept { return false; }, force_ard);
        }
        return fit_with_cancel([&]() noexcept { return budget->deadline_expired(); }, force_ard);
    }

    bool fit(Budget* budget = nullptr, bool force_ard = false) noexcept {
        return fit_status(budget, force_ard) == FitStatus::success;
    }

    // Thread-safe const posterior (mean, latent_std) using explicit QueryScratch. Zero allocations on valid inputs.
    // Latent GP variance: k(x, x) - k_*^T (K + sigma_n^2 I)^{-1} k_* = max(0, 1.0 - ||v||^2) in [0, 1].
    // Immutability guarantee: repeated calls on the same compiled call path yield bit-exact results across
    // archive evictions until fit()/reset(); distinct compiled call sites (e.g., inlined vs out-of-line
    // threads under -O3 FP contraction) are numerically equivalent up to a few ULPs.
    void predict(View<const double> x, double& mean_out, double& std_out, QueryScratch& q) const {
        if (q.u_q.size() != d_ || q.k_q.size() != cap_ || q.v_q.size() != cap_)
            throw std::invalid_argument("RankGpModel::predict incompatible QueryScratch");
        to_unit_checked(x, q.u_q.data(), "RankGpModel::predict input dimension mismatch");
        if (!ready()) { mean_out = 0.0; std_out = 1.0; return; }
        double* uq = q.u_q.data();
        for (std::size_t j = 0; j < d_; ++j) uq[j] *= inv_ell_[j];
        double* kq = q.k_q.data();
        double* vq = q.v_q.data();
        const double* alpha = alpha_.data();
        const double* inv_d = inv_L_diag_.data();
        double mu = 0.0;
        for (std::size_t i = 0; i < m_fit_; ++i) {
            const double ki = matern52_scaled(uq, u_fit_scaled_.data() + i * d_);
            kq[i] = ki;
            mu += ki * alpha[i];
        }
        double v_norm2 = 0.0;
        for (std::size_t i = 0; i < m_fit_; ++i) {
            const double* Li = L_.data() + i * cap_;
            double s = kq[i];
            for (std::size_t k = 0; k < i; ++k) s -= Li[k] * vq[k];
            const double vi = s * inv_d[i];
            vq[i] = vi;
            v_norm2 += vi * vi;
        }
        mean_out = mu;
        std_out = std::sqrt(std::max(0.0, 1.0 - v_norm2));
    }
    void predict(View<const double> x, double& mean_out, double& std_out) {
        predict(x, mean_out, std_out, default_q_);
    }

    // Zero-allocation prediction returning posterior mean, latent variance v_D(x) = max(0, 1 - ||v||^2),
    // and the Cholesky-whitened kernel vector v_D(x) = L^{-1} k(x, X) in v_out[0..fitted_size()-1].
    // Used by exact conditioned posterior batch acquisition without repeating triangular solves.
    void predict_with_v(View<const double> x, double& mean_out, double& var_out,
                        View<double> v_out, QueryScratch& q) const {
        if (q.u_q.size() != d_ || q.k_q.size() != cap_ || q.v_q.size() != cap_)
            throw std::invalid_argument("RankGpModel::predict_with_v incompatible QueryScratch");
        to_unit_checked(x, q.u_q.data(), "RankGpModel::predict_with_v input dimension mismatch");
        if (!ready()) { mean_out = 0.0; var_out = 1.0; return; }
        if (v_out.size < m_fit_)
            throw std::invalid_argument("RankGpModel::predict_with_v v_out buffer too small");
        double* uq = q.u_q.data();
        for (std::size_t j = 0; j < d_; ++j) uq[j] *= inv_ell_[j];
        double* kq = q.k_q.data();
        const double* alpha = alpha_.data();
        const double* inv_d = inv_L_diag_.data();
        double mu = 0.0;
        for (std::size_t i = 0; i < m_fit_; ++i) {
            const double ki = matern52_scaled(uq, u_fit_scaled_.data() + i * d_);
            kq[i] = ki;
            mu += ki * alpha[i];
        }
        double v_norm2 = 0.0;
        for (std::size_t i = 0; i < m_fit_; ++i) {
            const double* Li = L_.data() + i * cap_;
            double s = kq[i];
            for (std::size_t k = 0; k < i; ++k) s -= Li[k] * v_out[k];
            const double vi = s * inv_d[i];
            v_out[i] = vi;
            v_norm2 += vi * vi;
        }
        mean_out = mu;
        var_out = std::max(0.0, 1.0 - v_norm2);
    }
    void predict_with_v(View<const double> x, double& mean_out, double& var_out, View<double> v_out) {
        predict_with_v(x, mean_out, var_out, v_out, default_q_);
    }

    // Thread-safe zero-allocation block prediction for up to block_width (16) query points simultaneously.
    // Performs identical source arithmetic order (k = 0..i-1) while streaming L_ once per block (friendly to SIMD).
    // Memory & edge-case contract (C01):
    // - Buffers xs, mu_out, var_out, v_out_rows, and BlockScratch internal storage MUST be pairwise disjoint (no aliasing).
    // - When count == 0: returns immediately without reading or writing any buffer.
    // - When !ready(): writes mu_out[0..count-1] = 0.0, var_out[0..count-1] = 1.0, and leaves v_out_rows untouched.
    // - When ready() and writing v: writes strictly v_out_rows[b * v_stride + 0 .. fitted_size()-1] and leaves any
    //   stride padding [fitted_size() .. v_stride - 1] untouched.
    // - Interruptible *_with_cancel / *_status overloads perform ZERO clock reads when budget == nullptr or !budget->is_timed();
    //   on timed cancellation they return false immediately without mutating RankGpModel (output buffers may be partial
    //   and must be ignored by the caller).
    void predict_block(View<const double> xs, std::size_t count,
                       View<double> mu_out, View<double> var_out, BlockScratch& bs) const {
        if (count == 0) return;
        if (mu_out.size < count || var_out.size < count)
            throw std::invalid_argument("RankGpModel::predict_block output buffer too small");
        (void)predict_block_impl_cancel<false>(xs, count, mu_out.data, var_out.data, nullptr, 0, false, bs,
                                               []() noexcept { return false; });
    }

    template<class CancelFn>
    bool predict_block_with_cancel(View<const double> xs, std::size_t count,
                                   View<double> mu_out, View<double> var_out,
                                   BlockScratch& bs, CancelFn&& is_cancelled) const {
        if (count == 0) return true;
        if (mu_out.size < count || var_out.size < count)
            throw std::invalid_argument("RankGpModel::predict_block output buffer too small");
        return predict_block_impl_cancel<true>(xs, count, mu_out.data, var_out.data, nullptr, 0, false, bs,
                                               std::forward<CancelFn>(is_cancelled));
    }

    bool predict_block_status(View<const double> xs, std::size_t count,
                              View<double> mu_out, View<double> var_out,
                              BlockScratch& bs, Budget* budget) const {
        if (count == 0) return true;
        if (mu_out.size < count || var_out.size < count)
            throw std::invalid_argument("RankGpModel::predict_block output buffer too small");
        if (!budget || !budget->is_timed()) {
            return predict_block_impl_cancel<false>(xs, count, mu_out.data, var_out.data, nullptr, 0, false, bs,
                                                    []() noexcept { return false; });
        }
        return predict_block_impl_cancel<true>(xs, count, mu_out.data, var_out.data, nullptr, 0, false, bs,
                                               [&]() noexcept { return budget->deadline_expired(); });
    }

    void predict_block_with_v(View<const double> xs, std::size_t count,
                              View<double> mu_out, View<double> var_out,
                              View<double> v_out_rows, std::size_t v_stride, BlockScratch& bs) const {
        if (count == 0) return;
        if (mu_out.size < count || var_out.size < count ||
            v_out_rows.size < detail::checked_mul(count, v_stride))
            throw std::invalid_argument("RankGpModel::predict_block_with_v output buffer too small");
        (void)predict_block_impl_cancel<false>(xs, count, mu_out.data, var_out.data, v_out_rows.data, v_stride, true, bs,
                                               []() noexcept { return false; });
    }

    template<class CancelFn>
    bool predict_block_with_v_with_cancel(View<const double> xs, std::size_t count,
                                          View<double> mu_out, View<double> var_out,
                                          View<double> v_out_rows, std::size_t v_stride,
                                          BlockScratch& bs, CancelFn&& is_cancelled) const {
        if (count == 0) return true;
        if (mu_out.size < count || var_out.size < count ||
            v_out_rows.size < detail::checked_mul(count, v_stride))
            throw std::invalid_argument("RankGpModel::predict_block_with_v output buffer too small");
        return predict_block_impl_cancel<true>(xs, count, mu_out.data, var_out.data, v_out_rows.data, v_stride, true, bs,
                                               std::forward<CancelFn>(is_cancelled));
    }

    bool predict_block_with_v_status(View<const double> xs, std::size_t count,
                                     View<double> mu_out, View<double> var_out,
                                     View<double> v_out_rows, std::size_t v_stride,
                                     BlockScratch& bs, Budget* budget) const {
        if (count == 0) return true;
        if (mu_out.size < count || var_out.size < count ||
            v_out_rows.size < detail::checked_mul(count, v_stride))
            throw std::invalid_argument("RankGpModel::predict_block_with_v output buffer too small");
        if (!budget || !budget->is_timed()) {
            return predict_block_impl_cancel<false>(xs, count, mu_out.data, var_out.data, v_out_rows.data, v_stride, true, bs,
                                                    []() noexcept { return false; });
        }
        return predict_block_impl_cancel<true>(xs, count, mu_out.data, var_out.data, v_out_rows.data, v_stride, true, bs,
                                               [&]() noexcept { return budget->deadline_expired(); });
    }

    // Conditioned posterior covariance cov_D(a, b) = k(a, b) - v_D(a)^T v_D(b) given cached whitened vectors.
    // Snapshot ownership contract (C02): v_a and v_b MUST have been computed by predict_with_v() /
    // predict_block_with_v() on THIS RankGpModel's currently active committed snapshot for the exact coordinates
    // a and b (with no intervening fit() modifying the posterior or reset()). Stale vectors from a prior snapshot
    // are NOT tracked by tokens and will yield invalid covariances if reused across refits.
    double posterior_cov_from_v(View<const double> a, View<const double> v_a,
                                View<const double> b, View<const double> v_b) const {
        const double k_ab = kernel_corr(a, b);
        if (!ready()) return k_ab;
        if (v_a.size < m_fit_ || v_b.size < m_fit_)
            throw std::invalid_argument("RankGpModel::posterior_cov_from_v v buffer too small");
        double dot = 0.0;
        for (std::size_t i = 0; i < m_fit_; ++i) dot += v_a[i] * v_b[i];
        return k_ab - dot;
    }

    static double ei_from_moments(double mu, double sd, double target_warped, double xi = 0.01) noexcept {
        const double imp = target_warped - mu - xi;
        if (sd <= 1e-12) return std::max(0.0, imp);
        const double z = imp / sd;
        return std::max(0.0, imp * detail::norm_cdf(z) + sd * detail::norm_pdf(z));
    }

    // Underflow-free Log Expected Improvement (Ament et al., NeurIPS 2023):
    // returns log(sd * (z * Phi(z) + phi(z))) with exact asymptotic Mills-ratio expansion for z <= -8.
    static double log_ei_from_moments(double mu, double sd, double target_warped, double xi = 0.0) noexcept {
        const double imp = target_warped - mu - xi;
        if (sd <= 1e-12) {
            return (imp > 1e-300) ? std::log(imp) : (-1e100 + imp);
        }
        const double z = imp / sd;
        double log_h = 0.0;
        if (z > -8.0) {
            const double h = z * detail::norm_cdf(z) + detail::norm_pdf(z);
            log_h = std::log(std::max(1e-300, h));
        } else {
            const double u = -z;
            if (u > 1.8e154) return -std::numeric_limits<double>::max();
            const double inv_u2 = 1.0 / (u * u);
            const double series = 1.0 - inv_u2 * (3.0 - inv_u2 * (15.0 - 105.0 * inv_u2));
            log_h = -0.5 * u * u - 0.91893853320467274178 - 2.0 * std::log(u) + std::log(std::max(1e-300, series));
        }
        return std::log(sd) + log_h;
    }

    static double lcb_from_moments(double mu, double sd, double kappa) noexcept {
        return mu - kappa * sd;
    }

    double lcb(View<const double> x, QueryScratch& q, double kappa_override = -1.0) const {
        double mu = 0.0, sd = 1.0;
        predict(x, mu, sd, q);
        const double kap = (kappa_override >= 0.0) ? kappa_override : cfg_.lcb_kappa;
        return mu - kap * sd;
    }
    double lcb(View<const double> x, double kappa_override = -1.0) {
        return lcb(x, default_q_, kappa_override);
    }

    // Maps an oriented raw target value into the committed warped/standardized space of the active snapshot.
    // Saturates symmetrically at +/-1e150 to preserve strict monotonicity across all finite binary64 thresholds.
    double warped_target_of(double oriented_y) const noexcept {
        if (!ready() || !std::isfinite(oriented_y)) return 0.0;
        if (cfg_.transform == TargetTransform::standardized || cfg_.transform == TargetTransform::bilog_standardized) {
            if (std_is_const_) return 0.0;
            const double val = (cfg_.transform == TargetTransform::bilog_standardized)
                ? apply_bilog(oriented_y, std_bilog_scale_)
                : oriented_y;
            const double u = std_finite_span_
                ? (std::isfinite(val - std_y_lo_) ? ((val - std_y_lo_) / std_span_)
                                                  : ((0.5 * val - 0.5 * std_y_lo_) / (0.5 * std_span_)))
                : ((0.5 * val - std_half_lo_) / std_half_span_);
            const double z = (u - std_mean_u_) / std_sd_u_;
            static constexpr double z_cap = 1e150;
            if (!std::isfinite(z)) return (val < std_y_lo_) ? -z_cap : z_cap;
            if (z < -z_cap) return -z_cap;
            if (z > z_cap) return z_cap;
            return z;
        }
        if (oriented_y <= y_fit_oriented_[0]) return y_fit_warped_[0];
        if (oriented_y >= y_fit_oriented_[m_fit_ - 1]) return y_fit_warped_[m_fit_ - 1];
        const auto it = std::lower_bound(y_fit_oriented_.begin(), y_fit_oriented_.begin() + m_fit_, oriented_y);
        const std::size_t idx = static_cast<std::size_t>(it - y_fit_oriented_.begin());
        if (idx == 0 || y_fit_oriented_[idx] == oriented_y) return y_fit_warped_[idx];
        const double y0 = y_fit_oriented_[idx - 1], y1 = y_fit_oriented_[idx];
        const double dy = y1 - y0;
        double t = 0.5;
        if (std::isfinite(dy) && dy > 0.0) {
            t = real::clamp_box((oriented_y - y0) / dy, 0.0, 1.0);
        } else {
            const double hdy = 0.5 * y1 - 0.5 * y0;
            if (std::isfinite(hdy) && hdy > 0.0)
                t = real::clamp_box((0.5 * oriented_y - 0.5 * y0) / hdy, 0.0, 1.0);
        }
        return y_fit_warped_[idx - 1] + t * (y_fit_warped_[idx] - y_fit_warped_[idx - 1]);
    }

    double expected_improvement_at(View<const double> x, double target_warped, QueryScratch& q, double xi = 0.01) const {
        double mu = 0.0, sd = 1.0;
        predict(x, mu, sd, q);
        const double imp = target_warped - mu - xi;
        if (sd <= 1e-12) return std::max(0.0, imp);
        const double z = imp / sd;
        return std::max(0.0, imp * detail::norm_cdf(z) + sd * detail::norm_pdf(z));
    }
    double expected_improvement_at(View<const double> x, double target_warped, double xi = 0.01) {
        return expected_improvement_at(x, target_warped, default_q_, xi);
    }

    double expected_improvement_for_raw(View<const double> x, double target_oriented, QueryScratch& q, double xi = 0.01) const {
        return expected_improvement_at(x, warped_target_of(target_oriented), q, xi);
    }
    double expected_improvement_for_raw(View<const double> x, double target_oriented, double xi = 0.01) {
        return expected_improvement_for_raw(x, target_oriented, default_q_, xi);
    }

    double expected_improvement(View<const double> x, QueryScratch& q, double xi = 0.01) const {
        return expected_improvement_at(x, y_min_warped_, q, xi);
    }
    double expected_improvement(View<const double> x, double xi = 0.01) {
        return expected_improvement(x, default_q_, xi);
    }

    // Posterior log-probability log P(Y(x) <= threshold) for standardized or bilog_standardized GP models.
    // Requires TargetTransform::standardized or TargetTransform::bilog_standardized.
    // Constant-archive policy (A06): when all transformed observations are identical (is_constant_snapshot()),
    // returns deterministic saturation 0.0 if std_y_lo_ <= threshold else -1e6 (prob_leq() returns 1.0 / 0.0,
    // matching exp(log_prob_leq()) in binary64); this is a deterministic saturation policy, not a non-degenerate
    // stationary-prior GP posterior. Callers exploring flat plateaus should inspect is_constant_snapshot().
    double log_prob_leq_from_moments(double mu, double sd, double threshold) const {
        if (cfg_.transform == TargetTransform::rank_normal)
            throw std::logic_error("RankGpModel::log_prob_leq_from_moments requires standardized or bilog_standardized transform");
        if (!std::isfinite(threshold)) throw std::domain_error("nonfinite RankGpModel threshold");
        if (!ready()) return -0.69314718055994530942; // log(0.5)
        if (std_is_const_) return (std_y_lo_ <= threshold) ? 0.0 : -1e6;
        const double z_thr = warped_target_of(threshold);
        const double t = (z_thr - mu) / std::max(sd, 1e-12);
        return detail::log_norm_cdf(t);
    }

    double log_prob_leq(View<const double> x, double threshold, QueryScratch& q) const {
        if (cfg_.transform == TargetTransform::rank_normal)
            throw std::logic_error("RankGpModel::log_prob_leq requires standardized or bilog_standardized transform");
        if (!std::isfinite(threshold)) throw std::domain_error("nonfinite RankGpModel threshold");
        if (q.u_q.size() != d_ || q.k_q.size() != cap_ || q.v_q.size() != cap_)
            throw std::invalid_argument("RankGpModel::log_prob_leq incompatible QueryScratch");
        if (!ready()) {
            to_unit_checked(x, q.u_q.data(), "RankGpModel::log_prob_leq input dimension mismatch");
            return -0.69314718055994530942; // log(0.5)
        }
        if (std_is_const_) {
            to_unit_checked(x, q.u_q.data(), "RankGpModel::log_prob_leq input dimension mismatch");
            return (std_y_lo_ <= threshold) ? 0.0 : -1e6;
        }
        double mu = 0.0, sd = 1.0;
        predict(x, mu, sd, q);
        const double z_thr = warped_target_of(threshold);
        const double t = (z_thr - mu) / std::max(sd, 1e-12);
        return detail::log_norm_cdf(t);
    }
    double log_prob_leq(View<const double> x, double threshold) {
        return log_prob_leq(x, threshold, default_q_);
    }

    double prob_leq(View<const double> x, double threshold, QueryScratch& q) const {
        if (cfg_.transform == TargetTransform::rank_normal)
            throw std::logic_error("RankGpModel::prob_leq requires standardized or bilog_standardized transform");
        if (!std::isfinite(threshold)) throw std::domain_error("nonfinite RankGpModel threshold");
        if (q.u_q.size() != d_ || q.k_q.size() != cap_ || q.v_q.size() != cap_)
            throw std::invalid_argument("RankGpModel::prob_leq incompatible QueryScratch");
        if (ready() && std_is_const_) {
            to_unit_checked(x, q.u_q.data(), "RankGpModel::prob_leq input dimension mismatch");
            return (std_y_lo_ <= threshold) ? 1.0 : 0.0;
        }
        const double lp = log_prob_leq(x, threshold, q);
        return (lp >= 0.0) ? 1.0 : std::exp(lp);
    }
    double prob_leq(View<const double> x, double threshold) {
        return prob_leq(x, threshold, default_q_);
    }

    // ARD-scaled Matérn-5/2 correlation k(a, b) in [0, 1].
    // Snapshot contract (C05): uses the committed snapshot's ARD lengthscales whenever ready() is true, and
    // the deterministic isotropic prior lengthscale 0.35 * sqrt(d) whenever !ready() (never partial lengthscales).
    // Computes scaled differences directly without aliasing hazard (safe even if &qa == &qb).
    double kernel_corr(View<const double> a, View<const double> b) const {
        if (a.size != d_) throw std::invalid_argument("RankGpModel::kernel_corr input a dimension mismatch");
        if (b.size != d_) throw std::invalid_argument("RankGpModel::kernel_corr input b dimension mismatch");
        double r2 = 0.0;
        for (std::size_t j = 0; j < d_; ++j) {
            if (!std::isfinite(a[j]) || !std::isfinite(b[j]))
                throw std::domain_error("nonfinite RankGpModel coordinate");
            const double lo = lo_[j], hi = hi_[j], sp = span_[j];
            const double ua = (a[j] <= lo) ? 0.0 : ((a[j] >= hi) ? 1.0 : real::clamp_box((a[j] - lo) / sp, 0.0, 1.0));
            const double ub = (b[j] <= lo) ? 0.0 : ((b[j] >= hi) ? 1.0 : real::clamp_box((b[j] - lo) / sp, 0.0, 1.0));
            // Canonical ordered pre-scaled difference guarantees bit-exact symmetry k(a,b)==k(b,a)
            // and exact k(a,a)==1.0 even under aggressive -O3 FMA contraction (C03). Note (R2-B04):
            // factorization uses materialized pre-scaled archive rows u_fit_scaled_, so cross-path
            // evaluations can still differ by a few ULPs under FMA (bounded by covariance residual tests).
            if (ua != ub) {
                const double hi_u = (ua > ub) ? ua : ub;
                const double lo_u = (ua > ub) ? ub : ua;
                const double diff = hi_u * inv_ell_[j] - lo_u * inv_ell_[j];
                r2 += diff * diff;
            }
        }
        const double r = std::sqrt(r2);
        const double s5r = 2.2360679774997896964 * r;
        return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
    }
    double kernel_corr(View<const double> a, View<const double> b, QueryScratch& qa, QueryScratch& qb) const {
        if (qa.u_q.size() != d_ || qb.u_q.size() != d_)
            throw std::invalid_argument("RankGpModel::kernel_corr incompatible QueryScratch");
        return kernel_corr(a, b);
    }
};

namespace detail {

// Internal qualification & causal-ablation accessor (zero public API surface, zero production overhead).
struct GpTestAccessor {
    static FitStatus fit_force_full(RankGpModel& gp, bool force_ard = false) noexcept {
        return gp.fit_impl<true, 0>([]() noexcept { return false; }, force_ard);
    }
    template<int Mode, class CancelFn>
    static FitStatus fit_inject_fail(RankGpModel& gp, CancelFn&& cancel, bool force_ard = false) noexcept {
        return gp.fit_impl<false, Mode>(std::forward<CancelFn>(cancel), force_ard);
    }
    static View<const double> ell_fit(RankGpModel const& gp) noexcept { return {gp.ell_fit_.data(), gp.d_}; }
    static View<const double> ell_scratch(RankGpModel const& gp) noexcept { return {gp.ell_.data(), gp.d_}; }
    static View<const double> inv_ell(RankGpModel const& gp) noexcept { return {gp.inv_ell_.data(), gp.d_}; }
    static View<const double> L_row(RankGpModel const& gp, std::size_t i) noexcept { return {gp.L_.data() + i * gp.cap_, gp.m_fit_}; }
    static View<const double> alpha(RankGpModel const& gp) noexcept { return {gp.alpha_.data(), gp.m_fit_}; }
    static View<const double> y_warped(RankGpModel const& gp) noexcept { return {gp.y_warped_.data(), gp.m_fit_}; }
    static View<const double> u_arch(RankGpModel const& gp, std::size_t i) noexcept { return {gp.u_arch_.data() + i * gp.d_, gp.d_}; }
    static View<const double> u_fit_scaled(RankGpModel const& gp, std::size_t i) noexcept { return {gp.u_fit_scaled_.data() + i * gp.d_, gp.d_}; }
    static std::size_t L_stride(RankGpModel const& gp) noexcept { return gp.cap_; }
    // R2-C02: Full raw-archive fingerprint hashing every stored observation (u_arch_, y_oriented_, age_)
    // plus box bounds and snapshot counters — catches un-refitted archive mutations invisible to posterior probes.
    static std::uint64_t raw_archive_fingerprint(RankGpModel const& gp) noexcept {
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
        h = fnv(h, gp.d_);
        h = fnv(h, gp.cap_);
        h = fnv(h, gp.m_);
        h = fnv(h, gp.m_fit_);
        h = fnv(h, gp.fitted_ ? 1ULL : 0ULL);
        h = fnv(h, gp.step_);
        h = fnv(h, gp.samples_since_fit_);
        h = fnv(h, gp.evicted_since_fit_ ? 1ULL : 0ULL);
        for (std::size_t j = 0; j < gp.d_; ++j) {
            h = fnv(h, dbl_bits(gp.lo_[j]));
            h = fnv(h, dbl_bits(gp.hi_[j]));
        }
        for (std::size_t i = 0; i < gp.m_; ++i) {
            h = fnv(h, gp.age_[i]);
            h = fnv(h, dbl_bits(gp.y_oriented_[i]));
            const double* ui = gp.u_arch_.data() + i * gp.d_;
            for (std::size_t j = 0; j < gp.d_; ++j) {
                h = fnv(h, dbl_bits(ui[j]));
            }
        }
        return h;
    }
};

} // namespace detail

struct BayesOptConfig {
    std::size_t init_samples = 0;       // 0 => auto clamp(2 * dim + 2, 8, 40)
    std::size_t candidates_per_step = 256;
    std::size_t max_archive = 112;
    double init_trust_radius = 0.35;    // Fraction of box span [lo, hi]
    double min_trust_radius = 0.015;
    double max_trust_radius = 0.80;
    std::size_t refit_interval = 1;     // Refit GP every K new samples (1 = exact every step)
    bool refit_on_improvement = true;   // When refit_interval > 1, also refit immediately after a new incumbent
    std::size_t ard_refit_interval = 8; // Hold ARD lengthscales up to K samples for O(M^2) incremental Cholesky appends
    bool noisy_observations = false;    // Opt-in: GP-denoised incumbent, trust-region center & plug-in noisy EI
    bool learn_hyperparameters = false; // Opt-in: profile-LML grid over a global lengthscale factor and the nugget (V9.0;
                                        // helps some low-dimensional problems, hurts rugged or higher-dimensional ones)
};

// Lightweight Trust-Region Bayesian Optimizer (TuRBO / DYCORS + Rank-Warped Matérn-5/2 GP).
// 1 budget.tick() == 1 real problem.evaluate() call! Zero heap allocations inside run(); resumable.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class BayesOpt {
    ContinuousProblem& problem_;
    BayesOptConfig cfg_;
    Random rng_;
    std::size_t n_, init_n_, init_done_ = 0;
    RankGpModel gp_;
    RankGpModel::BlockScratch block_q_;
    std::vector<double> cand_, cand_tile_, mu_tile_, var_tile_, win_cand_, best_;
    std::vector<std::size_t> lhs_perm_;
    std::vector<double> lhs_grid_;
    double best_score_;
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0;
    bool lhs_built_ = false;
    bool has_best_ = false;
    bool improved_since_fit_ = false;
    bool fallback_next_step_ = false;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static double orient(double sc) noexcept {
        if constexpr (Direction == Objective::minimize) return sc;
        else return -sc;
    }

public:
    std::uint64_t evaluations = 0;
    std::uint64_t surrogate_queries = 0;
    std::uint64_t gp_fits = 0;
    std::uint64_t gp_fit_attempts = 0;
    std::uint64_t gp_fit_aborts = 0;
    std::uint64_t gp_fit_failures_ = 0;
    std::uint64_t gp_snapshot_age_sum = 0;
    std::uint64_t gp_screen_steps = 0;
    std::uint64_t abandoned_steps = 0;
    std::uint64_t fallback_evals = 0; // Evaluation-level fallback count after an aborted timed GP/screening step
    std::uint64_t tiles_started = 0;
    std::uint64_t tiles_completed = 0;
    std::uint64_t tiles_cancelled = 0;

    BayesOpt(ContinuousProblem& problem, std::uint64_t seed, BayesOptConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()),
        init_n_(cfg.init_samples ? cfg.init_samples
                                 : std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(problem.size(), 20) + 2))),
        gp_(std::max<std::size_t>(1, problem.size()),
            SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, 1.0,
                            cfg.noisy_observations ? 0.15 : 1e-5, true, cfg.ard_refit_interval, cfg.learn_hyperparameters}),
        block_q_(gp_.make_block_scratch()),
        tr_radius_(cfg.init_trust_radius) {
        if (!n_ || init_n_ > (std::size_t(1) << 24) || cfg.candidates_per_step < 8 || cfg.refit_interval < 1 ||
            cfg.ard_refit_interval < 1 ||
            !std::isfinite(cfg.min_trust_radius) || !std::isfinite(cfg.init_trust_radius) || !std::isfinite(cfg.max_trust_radius) ||
            !(cfg.min_trust_radius > 0.0 && cfg.min_trust_radius <= cfg.init_trust_radius && cfg.init_trust_radius <= cfg.max_trust_radius))
            throw std::invalid_argument("BayesOpt invalid configuration");
        detail::validate_box_bounds(problem_, n_);
        cand_.assign(n_, 0.0);
        cand_tile_.assign(detail::checked_mul(RankGpModel::block_width, n_), 0.0);
        mu_tile_.assign(RankGpModel::block_width, 0.0);
        var_tile_.assign(RankGpModel::block_width, 1.0);
        win_cand_.assign(n_, 0.0);
        best_.assign(n_, 0.0);
        lhs_perm_.assign(init_n_, 0);
        lhs_grid_.assign(detail::checked_mul(init_n_, n_), 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (!lhs_built_) {
            gp_.reset(problem_);
            for (std::size_t d = 0; d < n_; ++d) {
                std::iota(lhs_perm_.begin(), lhs_perm_.end(), 0);
                rng_.shuffle(lhs_perm_.data(), init_n_);
                const double lo = problem_.lower(d), hi = problem_.upper(d);
                for (std::size_t i = 0; i < init_n_; ++i) {
                    const double u = (double(lhs_perm_[i]) + rng_.unit()) / double(init_n_);
                    lhs_grid_[i * n_ + d] = lo + u * (hi - lo);
                }
            }
            tr_radius_ = cfg_.init_trust_radius;
            succ_streak_ = 0;
            fail_streak_ = 0;
            lhs_built_ = true;
        }

        while (init_done_ < init_n_) {
            View<const double> xi{lhs_grid_.data() + init_done_ * n_, n_};
            if (init_done_ > 0 && !budget.evaluation_tick()) return;
            if (init_done_ == 0) (void)budget.evaluation_tick();
            const double sc = problem_.evaluate(xi);
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite BayesOpt fitness");
            ++evaluations;
            ++init_done_;
            gp_.add_sample(xi, orient(sc));
            if (!has_best_ || better(sc, best_score_)) {
                best_score_ = sc;
                copy(xi, {best_.data(), n_});
                has_best_ = true;
            }
        }

        const double dycors_prob = std::min(1.0, 12.0 / double(n_));

        for (;;) {
            // A scheduled fit costs no evaluations. Commit it at a fixed-work boundary
            // so the last observation can affect the reported noisy incumbent.
            const bool finished = budget.stopped();
            if (finished && (!cfg_.noisy_observations || budget.is_timed())) return;
            const bool bypass_surr = fallback_next_step_;
            if (!bypass_surr && gp_.size() >= 4 &&
                (!gp_.ready() || gp_.samples_since_fit() >= cfg_.refit_interval ||
                 (cfg_.refit_on_improvement && improved_since_fit_))) {
                ++gp_fit_attempts;
                const FitStatus fst = gp_.fit_status(&budget);
                if (fst == FitStatus::success) {
                    ++gp_fits;
                    improved_since_fit_ = false;
                    if (cfg_.noisy_observations && gp_.best_posterior_point({best_.data(), n_})) {
                        const double oy = gp_.best_posterior_oriented_y();
                        best_score_ = orient(oy);
                        has_best_ = true;
                    }
                } else if (fst == FitStatus::cancelled) {
                    fallback_next_step_ = true;
                    ++gp_fit_aborts;
                    ++abandoned_steps;
                    return;
                } else {
                    ++gp_fit_failures_;
                    improved_since_fit_ = false;
                }
            }
            if (finished) return;
            if (!bypass_surr && budget.deadline_expired()) { fallback_next_step_ = true; ++abandoned_steps; return; }
            if (!bypass_surr && gp_.ready()) {
                gp_snapshot_age_sum += gp_.samples_since_fit();
                ++gp_screen_steps;
            }
            const bool use_ei = ((evaluations & 3) != 3);
            const double kappa = 0.5 + 1.5 * rng_.unit();
            double best_acq = -std::numeric_limits<double>::infinity();
            bool have_win = false;

            const std::size_t n_cand = bypass_surr ? 1 : cfg_.candidates_per_step;
            const std::size_t tile_cap = RankGpModel::adaptive_tile_cap(gp_.fitted_size(), budget.is_timed());
            const double y_min_w = cfg_.noisy_observations ? gp_.best_posterior_mean() : gp_.y_min_warped();
            auto gen_cand = [&](std::size_t c, double* dst) {
                const bool local_tr = (c < (cfg_.candidates_per_step * 3) / 4);
                if (local_tr) {
                    std::size_t changed = 0;
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        if (rng_.unit() < dycors_prob) {
                            const double step = rng_.normal() * tr_radius_ * (hi - lo);
                            dst[d] = real::clamp_box(best_[d] + step, lo, hi);
                            ++changed;
                        } else {
                            dst[d] = best_[d];
                        }
                    }
                    if (!changed) {
                        const std::size_t d = rng_.index(n_);
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        dst[d] = real::clamp_box(best_[d] + rng_.normal() * tr_radius_ * (hi - lo), lo, hi);
                    }
                } else {
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        dst[d] = lo + rng_.unit() * (hi - lo);
                    }
                }
            };
            if (bypass_surr) {
                gen_cand(0, cand_.data());
                have_win = true;
                copy(View<const double>{cand_.data(), n_}, View<double>{win_cand_.data(), n_});
            } else {
                for (std::size_t c0 = 0; c0 < n_cand; c0 += tile_cap) {
                    if (c0 > 0 && budget.deadline_expired()) {
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return;
                    }
                    const std::size_t b_cnt = std::min(tile_cap, n_cand - c0);
                    for (std::size_t b = 0; b < b_cnt; ++b) gen_cand(c0 + b, cand_tile_.data() + b * n_);
                    ++tiles_started;
                    if (!gp_.predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
                                                  {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                  block_q_, &budget)) {
                        ++tiles_cancelled;
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return;
                    }
                    ++tiles_completed;
                    surrogate_queries += b_cnt;
                    for (std::size_t b = 0; b < b_cnt; ++b) {
                        const double sd = std::sqrt(var_tile_[b]);
                        const double acq = use_ei ? RankGpModel::log_ei_from_moments(mu_tile_[b], sd, y_min_w)
                                                  : -RankGpModel::lcb_from_moments(mu_tile_[b], sd, kappa);
                        if (!have_win || (std::isfinite(acq) && acq > best_acq)) {
                            best_acq = std::isfinite(acq) ? acq : best_acq;
                            have_win = true;
                            copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                        }
                    }
                }
                // Zero-allocation batched local acquisition polish around the best screened candidate (2 x 16 points).
                if (have_win && gp_.ready() && !cfg_.noisy_observations) {
                    static constexpr double polish_scales[2] = {0.12, 0.035};
                    const double pol_prob = std::min(1.0, 4.0 / double(n_));
                    for (double p_scale : polish_scales) {
                        if (budget.deadline_expired()) break;
                        const std::size_t b_cnt = std::min<std::size_t>(tile_cap, RankGpModel::block_width);
                        const double step_r = std::max(0.004, tr_radius_ * p_scale);
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            double* dst = cand_tile_.data() + b * n_;
                            std::size_t chg = 0;
                            for (std::size_t d = 0; d < n_; ++d) {
                                if (rng_.unit() < pol_prob) {
                                    const double lo = problem_.lower(d), hi = problem_.upper(d);
                                    dst[d] = real::clamp_box(win_cand_[d] + rng_.normal() * step_r * (hi - lo), lo, hi);
                                    ++chg;
                                } else {
                                    dst[d] = win_cand_[d];
                                }
                            }
                            if (!chg) {
                                const std::size_t d = rng_.index(n_);
                                const double lo = problem_.lower(d), hi = problem_.upper(d);
                                dst[d] = real::clamp_box(win_cand_[d] + rng_.normal() * step_r * (hi - lo), lo, hi);
                            }
                        }
                        ++tiles_started;
                        if (!gp_.predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
                                                      {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                      block_q_, &budget)) {
                            ++tiles_cancelled;
                            break;
                        }
                        ++tiles_completed;
                        surrogate_queries += b_cnt;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const double sd = std::sqrt(var_tile_[b]);
                            const double acq = use_ei ? RankGpModel::log_ei_from_moments(mu_tile_[b], sd, y_min_w)
                                                      : -RankGpModel::lcb_from_moments(mu_tile_[b], sd, kappa);
                            if (std::isfinite(acq) && acq > best_acq) {
                                best_acq = acq;
                                copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                            }
                        }
                    }
                }
            }

            if (!budget.evaluation_tick()) {
                if (budget.deadline_expired()) fallback_next_step_ = true;
                ++abandoned_steps;
                return;
            }
            const double sc = problem_.evaluate({win_cand_.data(), n_});
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite BayesOpt candidate fitness");
            if (bypass_surr) ++fallback_evals;
            fallback_next_step_ = false;
            ++evaluations;
            gp_.add_sample({win_cand_.data(), n_}, orient(sc));

            if (!has_best_ || better(sc, best_score_)) {
                if (!cfg_.noisy_observations || !gp_.ready()) {
                    best_score_ = sc;
                    copy(View<const double>{win_cand_.data(), n_}, View<double>{best_.data(), n_});
                    has_best_ = true;
                }
                improved_since_fit_ = true;
                ++succ_streak_;
                fail_streak_ = 0;
                if (succ_streak_ >= 3) {
                    tr_radius_ = std::min(cfg_.max_trust_radius, tr_radius_ * 1.5);
                    succ_streak_ = 0;
                }
            } else {
                succ_streak_ = 0;
                ++fail_streak_;
                if (fail_streak_ >= std::max<std::size_t>(5, n_ / 2 + 2)) {
                    tr_radius_ *= 0.5;
                    fail_streak_ = 0;
                    if (tr_radius_ < cfg_.min_trust_radius) tr_radius_ = cfg_.init_trust_radius;
                }
            }
        }
    }

    bool has_best() const noexcept { return has_best_; }
    bool gp_ready() const noexcept { return gp_.ready(); }
    std::size_t gp_fitted_size() const noexcept { return gp_.fitted_size(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept { return gp_.full_fits(); }
    std::uint64_t gp_incremental_fits() const noexcept { return gp_.incremental_fits(); }
    std::uint64_t gp_noop_fits() const noexcept { return gp_.noop_fits(); }
    std::uint64_t gp_ard_refits() const noexcept { return gp_.ard_refits(); }
    std::uint64_t samples_since_fit() const noexcept { return gp_.samples_since_fit(); }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

struct SurrogateLShadeConfig {
    real::LShadeConfig base{};
    std::size_t pre_candidates = 4;     // K trial vectors generated & Rank-GP screened per 1 real evaluation
    std::size_t max_archive = 96;
    double lcb_kappa = 0.75;
    double epsilon_random = 0.10;       // 10% unfiltered evaluation preventing surrogate blind-spots
    std::size_t refit_interval = 4;     // 0 = once per generation; K >= 1 = every K new samples (default 4: amortized GP refit)
    bool refit_on_improvement = true;   // Also trigger GP refit immediately after a new global best
    std::size_t ard_refit_interval = 16;// Hold ARD lengthscales up to K samples for O(M^2) incremental Cholesky appends
};

// Surrogate-Assisted L-SHADE (SA-L-SHADE): generates K current-to-pbest/1/bin trials per slot, selects the single
// best trial via Rank-Warped Matérn-5/2 GP LCB, and runs only 1 real problem.evaluate() per slot.
// Zero allocations in run(); resumable generation cursor & overflow-safe Lehmer mean.
// Bit-for-bit chunk-invariance across multiple run() calls holds when an explicit LPSR horizon
// (`cfg.base.lpsr_evaluations > 0`) is configured; in default adaptive mode (`lpsr_evaluations == 0`),
// LPSR tracks the active work Budget's horizon (`budget.work / budget.limit()`).
template<class ContinuousProblem, Objective Direction = Objective::minimize> class SurrogateLShade {
    ContinuousProblem& problem_;
    SurrogateLShadeConfig cfg_;
    Random rng_;
    std::size_t n_, max_pop_, cur_pop_, max_arch_, cur_max_arch_, cur_arch_ = 0, mem_idx_ = 0, init_done_ = 0;
    std::size_t gen_cursor_ = 0, gen_n_succ_ = 0;
    double gen_max_gain_ = 0.0;
    bool gp_ready_init_ = false, gen_sorted_ = false, lpsr_started_ = false, has_best_ = false, improved_since_fit_ = false;
    bool fallback_next_step_ = false, init_cand_ready_ = false;
    RankGpModel gp_;
    RankGpModel::BlockScratch block_q_;
    std::vector<double> pop_, next_pop_, archive_, cand_, cand_tile_, f_tile_, cr_tile_, mu_tile_, var_tile_, win_trial_, fitness_, next_fitness_;
    std::vector<double> mem_f_, mem_cr_, s_f_, s_cr_, weights_;
    std::vector<std::size_t> order_;
    std::vector<double> best_;
    double best_score_;

    static constexpr std::size_t max_safe_pop_ = std::size_t(1) << 30;

    static std::size_t compute_arch_size(std::size_t pop, double rate) {
        const double raw = rate * double(pop);
        if (!std::isfinite(raw) || raw < 0.0 || raw > double(max_safe_pop_))
            throw std::invalid_argument("SurrogateLShade archive size overflow");
        return detail::safe_round_size(raw, max_safe_pop_);
    }

    static std::size_t validate_max_pop(ContinuousProblem const& problem, SurrogateLShadeConfig const& cfg) {
        const std::size_t dim = problem.size();
        if (!dim || dim > max_safe_pop_ / 8)
            throw std::invalid_argument("SurrogateLShade invalid dimension");
        const std::size_t mp = cfg.base.init_pop ? cfg.base.init_pop
                                                 : std::min<std::size_t>(48, std::max<std::size_t>(14, 3 * dim));
        if (mp < 4 || mp > max_safe_pop_ || cfg.base.min_pop < 4 || cfg.base.history_size < 1 || cfg.pre_candidates < 1 ||
            !std::isfinite(cfg.base.archive_rate) || cfg.base.archive_rate < 0.0 || cfg.base.archive_rate > 100.0 ||
            !std::isfinite(cfg.base.p_best_rate) || cfg.base.p_best_rate <= 0.0 || cfg.base.p_best_rate > 1.0 ||
            !std::isfinite(cfg.epsilon_random) || cfg.epsilon_random < 0.0 || cfg.epsilon_random > 1.0)
            throw std::invalid_argument("SurrogateLShade invalid configuration");
        const std::size_t ma = compute_arch_size(mp, cfg.base.archive_rate);
        (void)detail::checked_mul(mp, dim);
        (void)detail::checked_mul(std::max<std::size_t>(1, ma), dim);
        detail::validate_box_bounds(problem, dim);
        return mp;
    }

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static double orient(double sc) noexcept {
        if constexpr (Direction == Objective::minimize) return sc;
        else return -sc;
    }
    View<double> indiv(std::vector<double>& buf, std::size_t i) noexcept { return {buf.data() + i * n_, n_}; }
    View<const double> indiv(std::vector<double> const& buf, std::size_t i) const noexcept { return {buf.data() + i * n_, n_}; }

    void push_archive(View<const double> x) noexcept {
        if (cur_max_arch_ == 0) return;
        if (cur_arch_ < cur_max_arch_) copy(x, indiv(archive_, cur_arch_++));
        else copy(x, indiv(archive_, rng_.index(cur_max_arch_)));
    }
    void shrink_archive(std::size_t target) noexcept {
        cur_max_arch_ = std::min(max_arch_, target);
        while (cur_arch_ > cur_max_arch_) {
            const std::size_t idx = rng_.index(cur_arch_);
            if (idx + 1 < cur_arch_) copy(readonly(indiv(archive_, cur_arch_ - 1)), indiv(archive_, idx));
            --cur_arch_;
        }
    }

public:
    std::uint64_t evaluations = 0;
    std::uint64_t surrogate_queries = 0;
    std::uint64_t gp_fits = 0;
    std::uint64_t gp_fit_attempts = 0;
    std::uint64_t gp_fit_aborts = 0;
    std::uint64_t gp_fit_failures_ = 0;
    std::uint64_t gp_snapshot_age_sum = 0;
    std::uint64_t gp_screen_steps = 0;
    std::uint64_t abandoned_steps = 0;
    std::uint64_t fallback_evals = 0;       // Evaluation-level fallback count after an aborted timed GP/screening step
    std::uint64_t fallback_generations = 0; // Generation-level refit bypass count when refit_interval == 0 aborts at gen start

    SurrogateLShade(ContinuousProblem& problem, std::uint64_t seed, SurrogateLShadeConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()),
        max_pop_(validate_max_pop(problem, cfg)),
        cur_pop_(max_pop_),
        max_arch_(compute_arch_size(max_pop_, cfg.base.archive_rate)),
        cur_max_arch_(max_arch_),
        gp_(n_, SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, cfg.lcb_kappa, 1e-5, true, cfg.ard_refit_interval}),
        block_q_(gp_.make_block_scratch()) {
        pop_.resize(detail::checked_mul(max_pop_, n_));
        next_pop_.resize(detail::checked_mul(max_pop_, n_));
        archive_.resize(detail::checked_mul(std::max<std::size_t>(1, max_arch_), n_));
        cand_.resize(n_);
        cand_tile_.assign(detail::checked_mul(RankGpModel::block_width, n_), 0.0);
        f_tile_.assign(RankGpModel::block_width, 0.5);
        cr_tile_.assign(RankGpModel::block_width, 0.8);
        mu_tile_.assign(RankGpModel::block_width, 0.0);
        var_tile_.assign(RankGpModel::block_width, 1.0);
        win_trial_.resize(n_);
        fitness_.resize(max_pop_);
        next_fitness_.resize(max_pop_);
        mem_f_.assign(cfg.base.history_size, 0.5);
        mem_cr_.assign(cfg.base.history_size, 0.8);
        s_f_.resize(max_pop_);
        s_cr_.resize(max_pop_);
        weights_.resize(max_pop_);
        order_.resize(max_pop_);
        best_.assign(n_, 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (!gp_ready_init_) {
            gp_.reset(problem_);
            gp_ready_init_ = true;
        }
        const std::size_t min_p = std::min(max_pop_, std::max<std::size_t>(4, cfg_.base.min_pop));

        while (init_done_ < max_pop_) {
            if (init_done_ > 0 && budget.stopped()) break;
            const std::size_t i = init_done_;
            auto xi = indiv(pop_, i);
            if (!init_cand_ready_) {
                for (std::size_t d = 0; d < n_; ++d) {
                    const double lo = problem_.lower(d), hi = problem_.upper(d);
                    xi[d] = lo + rng_.unit() * (hi - lo);
                }
                init_cand_ready_ = true;
            }
            if (init_done_ > 0 && !budget.evaluation_tick()) break;
            if (init_done_ == 0) (void)budget.evaluation_tick();
            init_cand_ready_ = false;
            const double sc = problem_.evaluate(readonly(xi));
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite SurrogateLShade fitness");
            fitness_[i] = sc;
            ++evaluations;
            ++init_done_;
            if (!lpsr_started_) cur_pop_ = init_done_;
            gp_.add_sample(readonly(xi), orient(sc));
            if (!has_best_ || better(sc, best_score_)) {
                best_score_ = sc;
                copy(readonly(xi), {best_.data(), n_});
                has_best_ = true;
            }
        }
        if (!lpsr_started_) cur_pop_ = init_done_;
        if (init_done_ < max_pop_ || cur_pop_ < 4) return;

        while (!budget.stopped()) {
            if (!gen_sorted_) {
                if (cfg_.refit_interval == 0 && gp_.size() >= 4 && !gp_.fresh()) {
                    if (fallback_next_step_) {
                        // Generation-level refit bypass: defer per-generation refit after an aborted timed fit.
                        ++fallback_generations;
                    } else {
                        ++gp_fit_attempts;
                        const FitStatus fst = gp_.fit_status(&budget);
                        if (fst == FitStatus::success) {
                            ++gp_fits;
                            improved_since_fit_ = false;
                        } else if (fst == FitStatus::cancelled) {
                            fallback_next_step_ = true;
                            ++gp_fit_aborts;
                            ++abandoned_steps;
                            break;
                        } else {
                            ++gp_fit_failures_;
                            improved_since_fit_ = false;
                        }
                    }
                }
                std::iota(order_.begin(), order_.begin() + cur_pop_, 0);
                std::sort(order_.begin(), order_.begin() + cur_pop_, [&](std::size_t a, std::size_t b) {
                    return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
                });
                gen_sorted_ = true;
                gen_cursor_ = 0;
                gen_n_succ_ = 0;
                gen_max_gain_ = 0.0;
            }
            const std::size_t p_top = std::max<std::size_t>(2,
                std::min(cur_pop_, detail::safe_round_size(cfg_.base.p_best_rate * double(cur_pop_), cur_pop_)));

            for (; gen_cursor_ < cur_pop_; ++gen_cursor_) {
                if (budget.stopped()) break;
                const std::size_t i = gen_cursor_;
                const bool bypass_surr = fallback_next_step_;
                if (!bypass_surr && gp_.size() >= 4) {
                    const bool need_refit =
                        (cfg_.refit_interval > 0 && (!gp_.ready() || gp_.samples_since_fit() >= cfg_.refit_interval))
                        || (cfg_.refit_on_improvement && improved_since_fit_);
                    if (need_refit) {
                        ++gp_fit_attempts;
                        const FitStatus fst = gp_.fit_status(&budget);
                        if (fst == FitStatus::success) {
                            ++gp_fits;
                            improved_since_fit_ = false;
                        } else if (fst == FitStatus::cancelled) {
                            fallback_next_step_ = true;
                            ++gp_fit_aborts;
                            ++abandoned_steps;
                            break;
                        } else {
                            ++gp_fit_failures_;
                            improved_since_fit_ = false;
                        }
                    }
                }
                if (!bypass_surr && budget.deadline_expired()) { fallback_next_step_ = true; ++abandoned_steps; break; }
                const auto xi = indiv(pop_, i);
                const bool use_surr = !bypass_surr && gp_.ready() && cfg_.pre_candidates > 1 && (rng_.unit() >= cfg_.epsilon_random);
                if (use_surr) {
                    gp_snapshot_age_sum += gp_.samples_since_fit();
                    ++gp_screen_steps;
                }
                const std::size_t n_trials = use_surr ? cfg_.pre_candidates : 1;

                double win_F = 0.5, win_CR = 0.8;
                double best_lcb = std::numeric_limits<double>::infinity();
                bool have_win = false;

                const std::size_t tile_cap = RankGpModel::adaptive_tile_cap(gp_.fitted_size(), budget.is_timed());
                bool aborted_screen = false;
                auto gen_trial = [&](double* dst, double& f_out, double& cr_out) {
                    const std::size_t r_mem = rng_.index(mem_f_.size());
                    double F = 0.0;
                    for (int tries = 0; tries < 64 && F <= 0.0; ++tries) F = rng_.cauchy(mem_f_[r_mem], 0.1);
                    if (F <= 0.0 || !std::isfinite(F)) F = real::clamp_box(mem_f_[r_mem], 0.05, 1.0);
                    if (F > 1.0) F = 1.0;
                    const double CR = (mem_cr_[r_mem] < 0.0) ? 0.0 : real::clamp_box(mem_cr_[r_mem] + 0.1 * rng_.normal(), 0.0, 1.0);

                    const std::size_t pbest = order_[rng_.index(p_top)];
                    std::size_t r1;
                    do { r1 = rng_.index(cur_pop_); } while (r1 == i);
                    const std::size_t pool = cur_pop_ + cur_arch_;
                    std::size_t r2;
                    do { r2 = rng_.index(pool); } while (r2 == i || r2 == r1);

                    const auto xp = indiv(pop_, pbest);
                    const auto x1 = indiv(pop_, r1);
                    const auto x2 = (r2 < cur_pop_) ? indiv(pop_, r2) : indiv(archive_, r2 - cur_pop_);

                    const std::size_t j_rand = rng_.index(n_);
                    for (std::size_t d = 0; d < n_; ++d) {
                        if (d == j_rand || rng_.unit() < CR) {
                            const double lo = problem_.lower(d), hi = problem_.upper(d);
                            double v;
                            const double d1 = xp[d] - xi[d];
                            const double d2 = x1[d] - x2[d];
                            if (std::isfinite(d1) && std::isfinite(d2)) {
                                v = xi[d] + F * d1 + F * d2;
                            } else {
                                const double step_half = F * (0.5 * xp[d] - 0.5 * xi[d]) + F * (0.5 * x1[d] - 0.5 * x2[d]);
                                v = (xi[d] + step_half) + step_half;
                            }
                            if (v < lo) v = real::safe_midpoint(lo, xi[d]);
                            else if (v > hi) v = real::safe_midpoint(hi, xi[d]);
                            dst[d] = real::clamp_box(v, lo, hi);
                        } else {
                            dst[d] = xi[d];
                        }
                    }
                    f_out = F;
                    cr_out = CR;
                };
                if (!use_surr) {
                    gen_trial(cand_.data(), win_F, win_CR);
                    copy(View<const double>{cand_.data(), n_}, View<double>{win_trial_.data(), n_});
                    have_win = true;
                } else {
                    for (std::size_t tc0 = 0; tc0 < n_trials; tc0 += tile_cap) {
                        if (tc0 > 0 && budget.deadline_expired()) {
                            aborted_screen = true;
                            break;
                        }
                        const std::size_t b_cnt = std::min(tile_cap, n_trials - tc0);
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            gen_trial(cand_tile_.data() + b * n_, f_tile_[b], cr_tile_[b]);
                        }
                        if (!gp_.predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
                                                      {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                      block_q_, &budget)) {
                            aborted_screen = true;
                            break;
                        }
                        surrogate_queries += b_cnt;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const double sc_lcb = RankGpModel::lcb_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), cfg_.lcb_kappa);
                            if (!have_win || sc_lcb < best_lcb) {
                                best_lcb = sc_lcb;
                                have_win = true;
                                copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_trial_.data(), n_});
                                win_F = f_tile_[b];
                                win_CR = cr_tile_[b];
                            }
                        }
                    }
                }

                if (aborted_screen) { fallback_next_step_ = true; ++abandoned_steps; break; }
                if (!budget.evaluation_tick()) {
                    if (budget.deadline_expired()) fallback_next_step_ = true;
                    ++abandoned_steps;
                    break;
                }
                const double f_trial = problem_.evaluate({win_trial_.data(), n_});
                if (!std::isfinite(f_trial)) throw std::domain_error("nonfinite SurrogateLShade trial fitness");
                if (bypass_surr) ++fallback_evals;
                fallback_next_step_ = false;
                ++evaluations;
                gp_.add_sample({win_trial_.data(), n_}, orient(f_trial));

                if (!has_best_ || better(f_trial, best_score_)) {
                    best_score_ = f_trial;
                    copy(View<const double>{win_trial_.data(), n_}, View<double>{best_.data(), n_});
                    has_best_ = true;
                    improved_since_fit_ = true;
                }

                if (better(f_trial, fitness_[i])) {
                    copy(View<const double>{win_trial_.data(), n_}, indiv(next_pop_, i));
                    next_fitness_[i] = f_trial;
                    push_archive(xi);
                    const double gain = std::abs(f_trial - fitness_[i]);
                    weights_[gen_n_succ_] = gain;
                    if (gain > gen_max_gain_) gen_max_gain_ = gain;
                    s_f_[gen_n_succ_] = win_F;
                    s_cr_[gen_n_succ_] = win_CR;
                    ++gen_n_succ_;
                } else if (f_trial == fitness_[i]) {
                    copy(View<const double>{win_trial_.data(), n_}, indiv(next_pop_, i));
                    next_fitness_[i] = f_trial;
                } else {
                    copy(readonly(xi), indiv(next_pop_, i));
                    next_fitness_[i] = fitness_[i];
                }
            }

            if (gen_cursor_ < cur_pop_) break;

            for (std::size_t i = 0; i < cur_pop_; ++i) {
                copy(readonly(indiv(next_pop_, i)), indiv(pop_, i));
                fitness_[i] = next_fitness_[i];
            }

            if (gen_n_succ_ > 0) {
                const bool finite_scale = std::isfinite(gen_max_gain_) && gen_max_gain_ > 0.0;
                double sw = 0.0, num_f = 0.0, den_f = 0.0, num_cr = 0.0, den_cr = 0.0;
                double max_cr = 0.0;
                for (std::size_t k = 0; k < gen_n_succ_; ++k) {
                    const double wk = finite_scale ? (weights_[k] / gen_max_gain_) : 1.0;
                    sw += wk;
                    num_f += wk * s_f_[k] * s_f_[k];
                    den_f += wk * s_f_[k];
                    num_cr += wk * s_cr_[k] * s_cr_[k];
                    den_cr += wk * s_cr_[k];
                    if (s_cr_[k] > max_cr) max_cr = s_cr_[k];
                }
                if (sw > 0.0) {
                    const double nf = (den_f > 1e-15) ? (num_f / den_f) : 0.5;
                    mem_f_[mem_idx_] = real::clamp_box(nf, 1e-4, 1.0);
                    mem_cr_[mem_idx_] = (max_cr == 0.0 || mem_cr_[mem_idx_] < 0.0) ? -1.0
                                      : ((den_cr > 1e-15) ? real::clamp_box(num_cr / den_cr, 0.0, 1.0) : 0.0);
                    mem_idx_ = (mem_idx_ + 1) % mem_f_.size();
                }
            }

            gen_cursor_ = 0;
            gen_n_succ_ = 0;
            gen_max_gain_ = 0.0;
            gen_sorted_ = false;

            double frac = -1.0;
            if (cfg_.base.lpsr_evaluations > 0) {
                frac = std::min(1.0, double(evaluations) / double(cfg_.base.lpsr_evaluations));
            } else if (!budget.stopped() && !budget.is_timed() &&
                       budget.limit() < std::numeric_limits<std::uint64_t>::max() / 2) {
                frac = std::min(1.0, double(budget.work) / double(std::max<std::uint64_t>(1, budget.limit())));
            }
            if (frac >= 0.0) {
                const std::size_t target_pop = std::max(min_p,
                    detail::safe_round_size(double(max_pop_) - frac * double(max_pop_ - min_p), max_pop_));
                if (target_pop < cur_pop_) {
                    std::iota(order_.begin(), order_.begin() + cur_pop_, 0);
                    std::sort(order_.begin(), order_.begin() + cur_pop_, [&](std::size_t a, std::size_t b) {
                        return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
                    });
                    for (std::size_t i = 0; i < target_pop; ++i) {
                        copy(readonly(indiv(pop_, order_[i])), indiv(next_pop_, i));
                        next_fitness_[i] = fitness_[order_[i]];
                    }
                    for (std::size_t i = 0; i < target_pop; ++i) {
                        copy(readonly(indiv(next_pop_, i)), indiv(pop_, i));
                        fitness_[i] = next_fitness_[i];
                    }
                    cur_pop_ = target_pop;
                    lpsr_started_ = true;
                    shrink_archive(detail::safe_round_size(std::max(0.0, cfg_.base.archive_rate) * double(cur_pop_), max_arch_));
                }
            }
        }
    }

    bool has_best() const noexcept { return has_best_; }
    bool gp_ready() const noexcept { return gp_.ready(); }
    std::size_t gp_fitted_size() const noexcept { return gp_.fitted_size(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept { return gp_.full_fits(); }
    std::uint64_t gp_incremental_fits() const noexcept { return gp_.incremental_fits(); }
    std::uint64_t gp_noop_fits() const noexcept { return gp_.noop_fits(); }
    std::uint64_t gp_ard_refits() const noexcept { return gp_.ard_refits(); }
    std::uint64_t samples_since_fit() const noexcept { return gp_.samples_since_fit(); }
    std::size_t population_size() const noexcept { return lpsr_started_ ? cur_pop_ : init_done_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

struct SurrogateSepCmaConfig {
    real::SepCmaConfig base{};
    std::size_t oversample_factor = 4;  // Sample M * lambda Gaussian points, pre-screen top lambda via Rank-GP LCB
    std::size_t max_archive = 96;
    double lcb_kappa = 0.65;
    std::size_t ard_refit_interval = 24;// Hold ARD lengthscales up to K samples (~2 generations, refreshing on improvement) for O(M^2) incremental Cholesky
};

// Surrogate-Assisted Separable CMA-ES (Rank-GP sep-CMA-ES):
// Draws (oversample_factor * lambda) Gaussian candidates per generation, ranks them on the Rank-Warped Matérn-5/2 GP,
// evaluates only the top (lambda - 1) candidates + 1 unbiased Gaussian witness on the real objective, and updates
// unit-normalized CSA step-size + diagonal covariance via shared real::detail::SepCmaCore.
// Zero heap allocations inside run(); bit-for-bit chunk-invariant resumable.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class SurrogateSepCmaEs {
    ContinuousProblem& problem_;
    SurrogateSepCmaConfig cfg_;
    Random rng_;
    real::detail::SepCmaCore core_;
    std::size_t pool_sz_ = 0, gen_cursor_ = 0;
    RankGpModel gp_;
    RankGpModel::BlockScratch block_q_;
    std::vector<double> pool_u_, pool_samples_, pool_lcb_, mu_tile_, var_tile_, samples_u_, cur_x_, fitness_;
    std::vector<std::size_t> pool_order_, order_;
    std::vector<double> best_;
    double best_score_;
    std::uint64_t gen_ = 0;
    bool initialized_ = false, pool_drawn_ = false, gen_used_surr_ = false, has_best_ = false;
    bool fallback_next_step_ = false, gen_is_fallback_ = false, cand_ready_ = false, improved_since_fit_ = false;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static double orient(double sc) noexcept {
        if constexpr (Direction == Objective::minimize) return sc;
        else return -sc;
    }

public:
    std::uint64_t evaluations = 0;
    std::uint64_t surrogate_queries = 0;
    std::uint64_t gp_fits = 0;
    std::uint64_t gp_fit_attempts = 0;
    std::uint64_t gp_fit_aborts = 0;
    std::uint64_t gp_fit_failures_ = 0;
    std::uint64_t gp_snapshot_age_sum = 0;
    std::uint64_t gp_screen_steps = 0;
    std::uint64_t abandoned_steps = 0;
    std::uint64_t fallback_evals = 0;       // Evaluations executed inside generation-level fallback generations
    std::uint64_t fallback_generations = 0; // Full generations run without surrogate after an aborted timed GP/screening step

    SurrogateSepCmaEs(ContinuousProblem& problem, std::uint64_t seed, SurrogateSepCmaConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        gp_(std::max<std::size_t>(1, problem.size()),
            SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, cfg.lcb_kappa, 1e-5, true, cfg.ard_refit_interval}),
        block_q_(gp_.make_block_scratch()) {
        if (cfg.oversample_factor < 1)
            throw std::invalid_argument("SurrogateSepCmaEs requires oversample_factor >= 1");
        core_.configure(problem_, cfg.base.lambda, cfg.base.initial_sigma);
        pool_sz_ = detail::checked_mul(core_.lambda_, cfg.oversample_factor);

        pool_u_.resize(detail::checked_mul(pool_sz_, core_.n_));
        pool_samples_.resize(detail::checked_mul(pool_sz_, core_.n_));
        pool_lcb_.resize(pool_sz_);
        mu_tile_.assign(RankGpModel::block_width, 0.0);
        var_tile_.assign(RankGpModel::block_width, 1.0);
        pool_order_.resize(pool_sz_);
        samples_u_.resize(detail::checked_mul(core_.lambda_, core_.n_));
        cur_x_.resize(core_.n_);
        fitness_.resize(core_.lambda_);
        order_.resize(core_.lambda_);
        best_.assign(core_.n_, 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (!initialized_) {
            gp_.reset(problem_);
            core_.init_state(rng_);
            initialized_ = true;
        }

        while (!budget.stopped() || evaluations == 0) {
            if (!pool_drawn_) {
                gen_used_surr_ = false;
                gen_is_fallback_ = false;
                const bool bypass_surr = fallback_next_step_;
                if (gen_ >= 1 && pool_sz_ > core_.lambda_ && gp_.size() >= 4) {
                    if (bypass_surr) {
                        // Generation-level fallback: run this entire generation with lazy unscreened CMA sampling
                        // so eff_chi and CMA selection statistics remain mathematically consistent.
                        gen_is_fallback_ = true;
                        ++fallback_generations;
                        fallback_next_step_ = false;
                    } else {
                        ++gp_fit_attempts;
                        const FitStatus fst = gp_.fit_status(&budget, improved_since_fit_);
                        if (fst == FitStatus::success) {
                            gen_used_surr_ = true;
                            ++gp_fits;
                            improved_since_fit_ = false;
                        } else if (fst == FitStatus::cancelled && evaluations > 0) {
                            fallback_next_step_ = true;
                            ++gp_fit_aborts;
                            ++abandoned_steps;
                            break;
                        } else if (fst == FitStatus::numerical_failure) {
                            ++gp_fit_failures_;
                        }
                        if (evaluations > 0 && budget.deadline_expired()) {
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            break;
                        }
                        if (gen_used_surr_) {
                            gp_snapshot_age_sum += gp_.samples_since_fit();
                            ++gp_screen_steps;
                        }
                    }
                }
                if (gen_used_surr_) {
                    const std::size_t tile_cap = RankGpModel::adaptive_tile_cap(gp_.fitted_size(), budget.is_timed());
                    bool aborted = false;
                    for (std::size_t p0 = 0; p0 < pool_sz_; p0 += tile_cap) {
                        if (evaluations > 0 && p0 > 0 && budget.deadline_expired()) {
                            aborted = true;
                            break;
                        }
                        const std::size_t b_cnt = std::min(tile_cap, pool_sz_ - p0);
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const std::size_t p = p0 + b;
                            core_.sample_point(rng_, pool_u_.data() + p * core_.n_, pool_samples_.data() + p * core_.n_);
                            pool_order_[p] = p;
                        }
                        if (!gp_.predict_block_status({pool_samples_.data() + p0 * core_.n_, b_cnt * core_.n_}, b_cnt,
                                                      {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                      block_q_, (evaluations > 0) ? &budget : nullptr)) {
                            aborted = true;
                            break;
                        }
                        surrogate_queries += b_cnt;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            pool_lcb_[p0 + b] = RankGpModel::lcb_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), cfg_.lcb_kappa);
                        }
                    }
                    if (aborted) { fallback_next_step_ = true; ++abandoned_steps; break; }

                    std::partial_sort(pool_order_.begin(), pool_order_.begin() + (core_.lambda_ - 1),
                                      pool_order_.begin() + pool_sz_, [&](std::size_t a, std::size_t b) {
                        return pool_lcb_[a] == pool_lcb_[b] ? a < b : pool_lcb_[a] < pool_lcb_[b];
                    });
                    const std::size_t rand_pick = (core_.lambda_ - 1) + rng_.index(pool_sz_ - (core_.lambda_ - 1));
                    std::swap(pool_order_[core_.lambda_ - 1], pool_order_[rand_pick]);
                }
                pool_drawn_ = true;
                gen_cursor_ = 0;
                if (!bypass_surr && evaluations > 0 && budget.deadline_expired()) {
                    ++abandoned_steps;
                    break;
                }
            }

            for (; gen_cursor_ < core_.lambda_; ++gen_cursor_) {
                if (!(evaluations == 0 && gen_cursor_ == 0) && budget.stopped()) break;
                double* uk = samples_u_.data() + gen_cursor_ * core_.n_;
                if (!cand_ready_) {
                    if (gen_used_surr_) {
                        const std::size_t src_idx = pool_order_[gen_cursor_];
                        const double* src_u = pool_u_.data() + src_idx * core_.n_;
                        const double* src_x = pool_samples_.data() + src_idx * core_.n_;
                        copy(View<const double>{src_u, core_.n_}, View<double>{uk, core_.n_});
                        copy(View<const double>{src_x, core_.n_}, View<double>{cur_x_.data(), core_.n_});
                    } else {
                        // Lazy per-candidate sampling when surrogate screening is inactive (including gen 0 and fallback gens):
                        // exact same RNG order under work budgets, zero wasted draws on expired initial deadlines.
                        core_.sample_point(rng_, uk, cur_x_.data());
                    }
                    cand_ready_ = true;
                }
                if (evaluations == 0 && gen_cursor_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) break;
                cand_ready_ = false;

                const double sc = problem_.evaluate(View<const double>{cur_x_.data(), core_.n_});
                if (!std::isfinite(sc)) throw std::domain_error("nonfinite SurrogateSepCmaEs fitness");
                if (gen_is_fallback_) ++fallback_evals;
                fitness_[gen_cursor_] = sc;
                ++evaluations;
                gp_.add_sample({cur_x_.data(), core_.n_}, orient(sc));
                if (!has_best_ || better(sc, best_score_)) {
                    best_score_ = sc;
                    copy(View<const double>{cur_x_.data(), core_.n_}, View<double>{best_.data(), core_.n_});
                    copy(View<const double>{uk, core_.n_}, View<double>{core_.best_u_.data(), core_.n_});
                    has_best_ = true;
                    improved_since_fit_ = true;
                }
            }
            if (gen_cursor_ < core_.lambda_) break;
            pool_drawn_ = false;
            gen_cursor_ = 0;
            ++gen_;

            std::iota(order_.begin(), order_.end(), 0);
            std::sort(order_.begin(), order_.end(), [&](std::size_t a, std::size_t b) {
                return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
            });
            const double eff_chi = gen_used_surr_ ? (core_.chi_n_ * (1.0 + 0.15 * std::log(double(cfg_.oversample_factor)))) : core_.chi_n_;
            core_.update_generation(samples_u_, order_, gen_, eff_chi);
        }
    }

    bool has_best() const noexcept { return has_best_; }
    bool gp_ready() const noexcept { return gp_.ready(); }
    std::size_t gp_fitted_size() const noexcept { return gp_.fitted_size(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept { return gp_.full_fits(); }
    std::uint64_t gp_incremental_fits() const noexcept { return gp_.incremental_fits(); }
    std::uint64_t gp_noop_fits() const noexcept { return gp_.noop_fits(); }
    std::uint64_t gp_ard_refits() const noexcept { return gp_.ard_refits(); }
    std::uint64_t samples_since_fit() const noexcept { return gp_.samples_since_fit(); }
    std::uint64_t generations() const noexcept { return gen_; }
    std::size_t lambda() const noexcept { return core_.lambda_; }
    double sigma() const noexcept { return core_.sigma_; }
    View<const double> mean() const noexcept { return {core_.mean_.data(), core_.n_}; }
    View<const double> diag_cov() const noexcept { return {core_.diag_c_.data(), core_.n_}; }
    View<const double> diag_d() const noexcept { return {core_.diag_d_.data(), core_.n_}; }
    View<const double> ps() const noexcept { return {core_.ps_.data(), core_.n_}; }
    View<const double> pc() const noexcept { return {core_.pc_.data(), core_.n_}; }
    View<const double> best() const noexcept { return {best_.data(), core_.n_}; }
    double best_score() const noexcept { return best_score_; }
};

} // namespace ga::surrogate
