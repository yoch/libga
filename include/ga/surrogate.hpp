#pragma once
#include "ga/real.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ga::surrogate {

enum class TargetTransform {
    rank_normal,   // Blom rank-quantile normal warping (Copula GP: exact monotone invariance, robust to plateaus & outliers)
    standardized   // Classical z-score standardization (y - mean) / std
};

struct SurrogateConfig {
    std::size_t max_archive = 96;       // Preallocated GP archive capacity (Cholesky O(M^3/3) stays < 50 us)
    TargetTransform transform = TargetTransform::rank_normal;
    double lcb_kappa = 0.85;            // Exploration weight in LCB = mean - kappa * std
    double nugget = 1e-5;               // Base diagonal jitter for SPD guarantee
    bool ard_lengthscales = true;       // Coordinate-wise Automatic Relevance Determination from elite spread
};

namespace detail {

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

private:
    std::size_t d_, cap_, m_ = 0;
    std::uint64_t step_ = 0;
    SurrogateConfig cfg_;
    bool fitted_ = false;
    double y_min_warped_ = 0.0;
    double active_nugget_ = 1e-5;

    std::vector<double> lo_, span_;
    std::vector<double> u_arch_;      // [cap_ * d_] normalized archive coordinates in [0, 1]^d
    std::vector<double> y_oriented_;  // [cap_] oriented objective (smaller = better)
    std::vector<std::uint64_t> age_;  // [cap_] insertion timestamp for hybrid elite+recency eviction
    std::vector<double> y_warped_;    // [cap_] rank-normal or z-score target
    std::vector<double> ell_;         // [d_] ARD lengthscales in [0, 1]^d
    std::vector<double> L_;           // [cap_ * cap_] lower-triangular Cholesky factor
    std::vector<double> alpha_;       // [cap_] L^{-T} L^{-1} y_warped_
    std::vector<std::size_t> order_;  // [cap_] rank sorting scratch
    QueryScratch default_q_;

    double matern52(const double* ua, const double* ub) const noexcept {
        double r2 = 0.0;
        for (std::size_t j = 0; j < d_; ++j) {
            const double diff = (ua[j] - ub[j]) / ell_[j];
            r2 += diff * diff;
        }
        const double r = std::sqrt(r2);
        const double s5r = 2.2360679774997896964 * r;
        return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
    }

    void to_unit(View<const double> x, double* u_out) const noexcept {
        for (std::size_t j = 0; j < d_; ++j) {
            u_out[j] = real::clamp_box((x[j] - lo_[j]) / span_[j], 0.0, 1.0);
        }
    }

public:
    RankGpModel(std::size_t dim, SurrogateConfig cfg = {}) :
        d_(dim), cap_(std::max<std::size_t>(8, cfg.max_archive)), cfg_(cfg), default_q_(1, 1) {
        if (!d_ || cap_ > 2048 || !std::isfinite(cfg.lcb_kappa) || cfg.lcb_kappa < 0.0 ||
            !std::isfinite(cfg.nugget) || cfg.nugget <= 0.0)
            throw std::invalid_argument("RankGpModel invalid dimension, archive capacity (<=2048) or hyperparameters");
        lo_.assign(d_, 0.0);
        span_.assign(d_, 1.0);
        u_arch_.assign(detail::checked_mul(cap_, d_), 0.0);
        y_oriented_.assign(cap_, 0.0);
        age_.assign(cap_, 0);
        y_warped_.assign(cap_, 0.0);
        ell_.assign(d_, std::sqrt(double(d_)) * 0.35);
        L_.assign(detail::checked_mul(cap_, cap_), 0.0);
        alpha_.assign(cap_, 0.0);
        order_.assign(cap_, 0);
        default_q_ = QueryScratch(d_, cap_);
    }

    QueryScratch make_query_scratch() const { return QueryScratch(d_, cap_); }

    template<class Problem>
    void reset(Problem const& problem) {
        detail::validate_box_bounds(problem, d_);
        m_ = 0;
        step_ = 0;
        fitted_ = false;
        y_min_warped_ = 0.0;
        std::fill(alpha_.begin(), alpha_.end(), 0.0);
        for (std::size_t j = 0; j < d_; ++j) {
            lo_[j] = problem.lower(j);
            span_[j] = problem.upper(j) - lo_[j];
            ell_[j] = std::sqrt(double(d_)) * 0.35;
        }
    }

    std::size_t size() const noexcept { return m_; }
    std::size_t capacity() const noexcept { return cap_; }
    bool ready() const noexcept { return fitted_ && m_ >= 4; }
    double active_nugget() const noexcept { return active_nugget_; }

    // Records (x, oriented_y) where smaller oriented_y is strictly better. Zero allocations.
    void add_sample(View<const double> x, double oriented_y) noexcept {
        if (!std::isfinite(oriented_y)) return;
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
        }
        to_unit(x, u_arch_.data() + slot * d_);
        y_oriented_[slot] = oriented_y;
        age_[slot] = ++step_;
        fitted_ = false;
    }

    // Fits rank-warped targets, ARD lengthscales, and Cholesky factorization in place. Zero allocations.
    bool fit() noexcept {
        auto fail_fit = [&]() noexcept -> bool {
            fitted_ = false;
            y_min_warped_ = 0.0;
            std::fill(alpha_.begin(), alpha_.end(), 0.0);
            return false;
        };
        if (m_ < 4) return fail_fit();

        std::iota(order_.begin(), order_.begin() + m_, 0);
        std::sort(order_.begin(), order_.begin() + m_, [&](std::size_t a, std::size_t b) {
            return y_oriented_[a] == y_oriented_[b] ? a < b : y_oriented_[a] < y_oriented_[b];
        });

        if (cfg_.transform == TargetTransform::rank_normal) {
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
            // Overflow- and subnormal-safe z-score standardization:
            // - Never forms 1/span (which overflows for subnormal spans like 1e-310).
            // - Handles opposite-sign +/-DBL_MAX spans (where y_hi - y_lo overflows) via 0.5 rescaling.
            const double y_lo = y_oriented_[order_[0]];
            const double y_hi = y_oriented_[order_[m_ - 1]];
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
                    for (std::size_t i = 0; i < m_; ++i) mean_u += to_unit_y(y_oriented_[i]);
                    mean_u /= double(m_);
                    double var_u = 0.0;
                    for (std::size_t i = 0; i < m_; ++i) {
                        const double df = to_unit_y(y_oriented_[i]) - mean_u;
                        var_u += df * df;
                    }
                    const double sd_u = std::sqrt(var_u / double(m_));
                    if (!std::isfinite(sd_u) || sd_u <= 1e-15) {
                        std::fill(y_warped_.begin(), y_warped_.begin() + m_, 0.0);
                    } else {
                        for (std::size_t i = 0; i < m_; ++i) {
                            y_warped_[i] = (to_unit_y(y_oriented_[i]) - mean_u) / sd_u;
                        }
                    }
                }
            }
        }

        for (std::size_t i = 0; i < m_; ++i) {
            if (!std::isfinite(y_warped_[i])) return fail_fit();
        }
        y_min_warped_ = y_warped_[order_[0]];

        const double base_scale = std::sqrt(double(d_));
        if (cfg_.ard_lengthscales && m_ >= 6) {
            const std::size_t top_m = std::max<std::size_t>(4, m_ / 2);
            for (std::size_t j = 0; j < d_; ++j) {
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
        } else {
            std::fill(ell_.begin(), ell_.end(), 0.35 * base_scale);
        }

        double nug = std::max(1e-9, cfg_.nugget);
        bool spd_ok = false;
        for (int attempt = 0; attempt < 6 && !spd_ok; ++attempt) {
            spd_ok = true;
            for (std::size_t i = 0; i < m_; ++i) {
                const double* ui = u_arch_.data() + i * d_;
                for (std::size_t j = 0; j <= i; ++j) {
                    double sum = (i == j) ? (1.0 + nug) : matern52(ui, u_arch_.data() + j * d_);
                    for (std::size_t k = 0; k < j; ++k) sum -= L_[i * cap_ + k] * L_[j * cap_ + k];
                    if (i == j) {
                        if (sum <= 1e-13 || !std::isfinite(sum)) { spd_ok = false; break; }
                        L_[i * cap_ + i] = std::sqrt(sum);
                    } else {
                        L_[i * cap_ + j] = sum / L_[j * cap_ + j];
                    }
                }
                if (!spd_ok) break;
            }
            if (!spd_ok) nug *= 10.0;
        }
        if (!spd_ok) return fail_fit();
        active_nugget_ = nug;

        for (std::size_t i = 0; i < m_; ++i) {
            double s = y_warped_[i];
            for (std::size_t k = 0; k < i; ++k) s -= L_[i * cap_ + k] * default_q_.v_q[k];
            const double vi = s / L_[i * cap_ + i];
            if (!std::isfinite(vi)) return fail_fit();
            default_q_.v_q[i] = vi;
        }
        for (std::size_t ii = m_; ii-- > 0;) {
            double s = default_q_.v_q[ii];
            for (std::size_t k = ii + 1; k < m_; ++k) s -= L_[k * cap_ + ii] * alpha_[k];
            const double ai = s / L_[ii * cap_ + ii];
            if (!std::isfinite(ai)) return fail_fit();
            alpha_[ii] = ai;
        }
        fitted_ = true;
        return true;
    }

    // Thread-safe const posterior (mean, latent_std) using explicit QueryScratch. Zero allocations.
    // Latent GP variance: k(x, x) - k_*^T (K + sigma_n^2 I)^{-1} k_* = max(0, 1.0 - ||v||^2) in [0, 1].
    void predict(View<const double> x, double& mean_out, double& std_out, QueryScratch& q) const noexcept {
        if (!ready()) { mean_out = 0.0; std_out = 1.0; return; }
        to_unit(x, q.u_q.data());
        double mu = 0.0;
        for (std::size_t i = 0; i < m_; ++i) {
            const double ki = matern52(q.u_q.data(), u_arch_.data() + i * d_);
            q.k_q[i] = ki;
            mu += ki * alpha_[i];
        }
        double v_norm2 = 0.0;
        for (std::size_t i = 0; i < m_; ++i) {
            double s = q.k_q[i];
            for (std::size_t k = 0; k < i; ++k) s -= L_[i * cap_ + k] * q.v_q[k];
            const double vi = s / L_[i * cap_ + i];
            q.v_q[i] = vi;
            v_norm2 += vi * vi;
        }
        mean_out = mu;
        std_out = std::sqrt(std::max(0.0, 1.0 - v_norm2));
    }
    void predict(View<const double> x, double& mean_out, double& std_out) noexcept {
        predict(x, mean_out, std_out, default_q_);
    }

    double lcb(View<const double> x, QueryScratch& q, double kappa_override = -1.0) const noexcept {
        double mu = 0.0, sd = 1.0;
        predict(x, mu, sd, q);
        const double kap = (kappa_override >= 0.0) ? kappa_override : cfg_.lcb_kappa;
        return mu - kap * sd;
    }
    double lcb(View<const double> x, double kappa_override = -1.0) noexcept {
        return lcb(x, default_q_, kappa_override);
    }

    double expected_improvement(View<const double> x, QueryScratch& q, double xi = 0.01) const noexcept {
        double mu = 0.0, sd = 1.0;
        predict(x, mu, sd, q);
        const double imp = y_min_warped_ - mu - xi;
        if (sd <= 1e-12) return std::max(0.0, imp);
        const double z = imp / sd;
        return std::max(0.0, imp * detail::norm_cdf(z) + sd * detail::norm_pdf(z));
    }
    double expected_improvement(View<const double> x, double xi = 0.01) noexcept {
        return expected_improvement(x, default_q_, xi);
    }
};

struct BayesOptConfig {
    std::size_t init_samples = 0;       // 0 => auto clamp(2 * dim + 2, 8, 40)
    std::size_t candidates_per_step = 256;
    std::size_t max_archive = 112;
    double init_trust_radius = 0.35;    // Fraction of box span [lo, hi]
    double min_trust_radius = 0.015;
    double max_trust_radius = 0.80;
};

// Lightweight Trust-Region Bayesian Optimizer (TuRBO / DYCORS + Rank-Warped Matérn-5/2 GP).
// 1 budget.tick() == 1 real problem.evaluate() call! Zero heap allocations inside run(); resumable.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class BayesOpt {
    ContinuousProblem& problem_;
    BayesOptConfig cfg_;
    Random rng_;
    std::size_t n_, init_n_, init_done_ = 0;
    RankGpModel gp_;
    std::vector<double> cand_, win_cand_, best_;
    std::vector<std::size_t> lhs_perm_;
    std::vector<double> lhs_grid_;
    double best_score_;
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0;
    bool lhs_built_ = false;
    bool has_best_ = false;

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

    BayesOpt(ContinuousProblem& problem, std::uint64_t seed, BayesOptConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()),
        init_n_(cfg.init_samples ? cfg.init_samples
                                 : std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(problem.size(), 20) + 2))),
        gp_(std::max<std::size_t>(1, problem.size()), SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, 1.0, 1e-5, true}),
        tr_radius_(cfg.init_trust_radius) {
        if (!n_ || init_n_ > (std::size_t(1) << 24) || cfg.candidates_per_step < 8 ||
            !std::isfinite(cfg.min_trust_radius) || !std::isfinite(cfg.init_trust_radius) || !std::isfinite(cfg.max_trust_radius) ||
            !(cfg.min_trust_radius > 0.0 && cfg.min_trust_radius <= cfg.init_trust_radius && cfg.init_trust_radius <= cfg.max_trust_radius))
            throw std::invalid_argument("BayesOpt invalid configuration");
        detail::validate_box_bounds(problem_, n_);
        cand_.assign(n_, 0.0);
        win_cand_.assign(n_, 0.0);
        best_.assign(n_, 0.0);
        lhs_perm_.assign(init_n_, 0);
        lhs_grid_.assign(detail::checked_mul(init_n_, n_), 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    void run(Budget& budget) {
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
            if (init_done_ > 0 && !budget.tick()) return;
            if (init_done_ == 0) (void)budget.tick();
            View<const double> xi{lhs_grid_.data() + init_done_ * n_, n_};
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

        while (!budget.stopped() && budget.tick()) {
            gp_.fit();
            const bool use_ei = ((evaluations & 3) != 3);
            const double kappa = 0.5 + 1.5 * rng_.unit();
            double best_acq = -std::numeric_limits<double>::infinity();
            bool have_win = false;

            for (std::size_t c = 0; c < cfg_.candidates_per_step; ++c) {
                const bool local_tr = (c < (cfg_.candidates_per_step * 3) / 4);
                if (local_tr) {
                    std::size_t changed = 0;
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        if (rng_.unit() < dycors_prob) {
                            const double step = rng_.normal() * tr_radius_ * (hi - lo);
                            cand_[d] = real::clamp_box(best_[d] + step, lo, hi);
                            ++changed;
                        } else {
                            cand_[d] = best_[d];
                        }
                    }
                    if (!changed) {
                        const std::size_t d = rng_.index(n_);
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        cand_[d] = real::clamp_box(best_[d] + rng_.normal() * tr_radius_ * (hi - lo), lo, hi);
                    }
                } else {
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        cand_[d] = lo + rng_.unit() * (hi - lo);
                    }
                }

                const double acq = use_ei ? gp_.expected_improvement({cand_.data(), n_})
                                          : -gp_.lcb({cand_.data(), n_}, kappa);
                ++surrogate_queries;
                if (!have_win || (std::isfinite(acq) && acq > best_acq)) {
                    best_acq = std::isfinite(acq) ? acq : best_acq;
                    have_win = true;
                    copy(View<const double>{cand_.data(), n_}, View<double>{win_cand_.data(), n_});
                }
            }

            const double sc = problem_.evaluate({win_cand_.data(), n_});
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite BayesOpt candidate fitness");
            ++evaluations;
            gp_.add_sample({win_cand_.data(), n_}, orient(sc));

            if (!has_best_ || better(sc, best_score_)) {
                best_score_ = sc;
                copy(View<const double>{win_cand_.data(), n_}, View<double>{best_.data(), n_});
                has_best_ = true;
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
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

struct SurrogateLShadeConfig {
    real::LShadeConfig base{};
    std::size_t pre_candidates = 4;     // K trial vectors generated & Rank-GP screened per 1 real evaluation
    std::size_t max_archive = 96;
    double lcb_kappa = 0.75;
    double epsilon_random = 0.10;       // 10% unfiltered evaluation preventing surrogate blind-spots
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
    bool gp_ready_init_ = false, gen_sorted_ = false, lpsr_started_ = false, has_best_ = false;
    RankGpModel gp_;
    std::vector<double> pop_, next_pop_, archive_, cand_, win_trial_, fitness_, next_fitness_;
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

    SurrogateLShade(ContinuousProblem& problem, std::uint64_t seed, SurrogateLShadeConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()),
        max_pop_(validate_max_pop(problem, cfg)),
        cur_pop_(max_pop_),
        max_arch_(compute_arch_size(max_pop_, cfg.base.archive_rate)),
        cur_max_arch_(max_arch_),
        gp_(n_, SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, cfg.lcb_kappa, 1e-5, true}) {
        pop_.resize(detail::checked_mul(max_pop_, n_));
        next_pop_.resize(detail::checked_mul(max_pop_, n_));
        archive_.resize(detail::checked_mul(std::max<std::size_t>(1, max_arch_), n_));
        cand_.resize(n_);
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
        if (!gp_ready_init_) {
            gp_.reset(problem_);
            gp_ready_init_ = true;
        }
        const std::size_t min_p = std::min(max_pop_, std::max<std::size_t>(4, cfg_.base.min_pop));

        while (init_done_ < max_pop_) {
            if (init_done_ > 0 && !budget.tick()) break;
            if (init_done_ == 0) (void)budget.tick();
            const std::size_t i = init_done_;
            auto xi = indiv(pop_, i);
            for (std::size_t d = 0; d < n_; ++d) {
                const double lo = problem_.lower(d), hi = problem_.upper(d);
                xi[d] = lo + rng_.unit() * (hi - lo);
            }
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
                gp_.fit();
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
                if (!budget.tick()) break;
                const std::size_t i = gen_cursor_;
                if (!gp_.ready() && gp_.size() >= 6) gp_.fit();
                const auto xi = indiv(pop_, i);
                const bool use_surr = gp_.ready() && cfg_.pre_candidates > 1 && (rng_.unit() >= cfg_.epsilon_random);
                const std::size_t n_trials = use_surr ? cfg_.pre_candidates : 1;

                double win_F = 0.5, win_CR = 0.8;
                double best_lcb = std::numeric_limits<double>::infinity();
                bool have_win = false;

                for (std::size_t tc = 0; tc < n_trials; ++tc) {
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
                            cand_[d] = real::clamp_box(v, lo, hi);
                        } else {
                            cand_[d] = xi[d];
                        }
                    }

                    if (!use_surr) {
                        copy(View<const double>{cand_.data(), n_}, View<double>{win_trial_.data(), n_});
                        win_F = F; win_CR = CR; have_win = true;
                    } else {
                        const double sc_lcb = gp_.lcb({cand_.data(), n_});
                        ++surrogate_queries;
                        if (!have_win || sc_lcb < best_lcb) {
                            best_lcb = sc_lcb;
                            have_win = true;
                            copy(View<const double>{cand_.data(), n_}, View<double>{win_trial_.data(), n_});
                            win_F = F; win_CR = CR;
                        }
                    }
                }

                const double f_trial = problem_.evaluate({win_trial_.data(), n_});
                if (!std::isfinite(f_trial)) throw std::domain_error("nonfinite SurrogateLShade trial fitness");
                ++evaluations;
                gp_.add_sample({win_trial_.data(), n_}, orient(f_trial));

                if (!has_best_ || better(f_trial, best_score_)) {
                    best_score_ = f_trial;
                    copy(View<const double>{win_trial_.data(), n_}, View<double>{best_.data(), n_});
                    has_best_ = true;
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
    std::size_t population_size() const noexcept { return lpsr_started_ ? cur_pop_ : init_done_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

struct SurrogateSepCmaConfig {
    real::SepCmaConfig base{};
    std::size_t oversample_factor = 4;  // Sample M * lambda Gaussian points, pre-screen top lambda via Rank-GP LCB
    std::size_t max_archive = 96;
    double lcb_kappa = 0.65;
};

// Surrogate-Assisted Separable CMA-ES (Rank-GP sep-CMA-ES):
// Draws (oversample_factor * lambda) Gaussian candidates per generation, ranks them on the Rank-Warped Matérn-5/2 GP,
// evaluates only the top (lambda - 1) candidates + 1 unbiased Gaussian witness on the real objective, and updates
// CSA step-size + diagonal covariance. Zero heap allocations inside run(); bit-for-bit chunk-invariant resumable.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class SurrogateSepCmaEs {
    ContinuousProblem& problem_;
    SurrogateSepCmaConfig cfg_;
    Random rng_;
    std::size_t n_, lambda_, mu_, pool_sz_, gen_cursor_ = 0;
    RankGpModel gp_;
    std::vector<double> mean_, old_mean_, ps_, pc_, diag_d_, diag_c_, scale_;
    std::vector<double> weights_, pool_samples_, pool_lcb_, samples_, fitness_;
    std::vector<std::size_t> pool_order_, order_;
    std::vector<double> best_;
    double sigma_ = 1.0, best_score_;
    double mueff_, cs_, damps_, cc_, ccov1_, ccovmu_, chi_n_;
    std::uint64_t gen_ = 0;
    bool initialized_ = false, pool_drawn_ = false, gen_used_surr_ = false, has_best_ = false;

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

    SurrogateSepCmaEs(ContinuousProblem& problem, std::uint64_t seed, SurrogateSepCmaConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()),
        lambda_(cfg.base.lambda ? cfg.base.lambda : std::max<std::size_t>(6, 4 + static_cast<std::size_t>(
            3.0 * std::log(double(std::max<std::size_t>(2, problem.size())))))),
        mu_(lambda_ / 2),
        pool_sz_(detail::checked_mul(lambda_, std::max<std::size_t>(1, cfg.oversample_factor))),
        gp_(std::max<std::size_t>(1, problem.size()),
            SurrogateConfig{cfg.max_archive, TargetTransform::rank_normal, cfg.lcb_kappa, 1e-5, true}) {
        if (!n_ || lambda_ < 4 || cfg.base.initial_sigma <= 0.0 || !std::isfinite(cfg.base.initial_sigma) ||
            cfg.base.initial_sigma > 1e6 || cfg.oversample_factor < 1)
            throw std::invalid_argument("SurrogateSepCmaEs invalid configuration");
        detail::validate_box_bounds(problem_, n_);

        mean_.resize(n_);
        old_mean_.resize(n_);
        ps_.assign(n_, 0.0);
        pc_.assign(n_, 0.0);
        diag_d_.assign(n_, 1.0);
        diag_c_.assign(n_, 1.0);
        scale_.assign(n_, 1.0);
        weights_.resize(mu_);
        pool_samples_.resize(detail::checked_mul(pool_sz_, n_));
        pool_lcb_.resize(pool_sz_);
        pool_order_.resize(pool_sz_);
        samples_.resize(detail::checked_mul(lambda_, n_));
        fitness_.resize(lambda_);
        order_.resize(lambda_);
        best_.assign(n_, 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();

        double w_sum = 0.0, w_sq = 0.0;
        for (std::size_t i = 0; i < mu_; ++i) {
            weights_[i] = std::log(double(mu_) + 0.5) - std::log(double(i + 1));
            w_sum += weights_[i];
        }
        for (std::size_t i = 0; i < mu_; ++i) {
            weights_[i] /= w_sum;
            w_sq += weights_[i] * weights_[i];
        }
        mueff_ = 1.0 / w_sq;
        const double dn = double(n_);
        cs_ = (mueff_ + 2.0) / (dn + mueff_ + 3.0);
        damps_ = 1.0 + 2.0 * std::max(0.0, std::sqrt((mueff_ - 1.0) / (dn + 1.0)) - 1.0) + cs_;
        cc_ = 4.0 / (dn + 4.0);
        const double c1_base = 2.0 / ((dn + 1.3) * (dn + 1.3) + mueff_);
        const double cmu_base = std::min(1.0 - c1_base, 2.0 * (mueff_ - 2.0 + 1.0 / mueff_) / ((dn + 2.0) * (dn + 2.0) + mueff_));
        const double sep_factor = (dn + 2.0) / 3.0;
        ccov1_ = std::min(0.5, sep_factor * c1_base);
        ccovmu_ = std::min(1.0 - ccov1_ - 1e-6, sep_factor * cmu_base);
        chi_n_ = std::sqrt(dn) * (1.0 - 1.0 / (4.0 * dn) + 1.0 / (21.0 * dn * dn));
    }

    void run(Budget& budget) {
        if (!initialized_) {
            gp_.reset(problem_);
            sigma_ = cfg_.base.initial_sigma;
            std::fill(ps_.begin(), ps_.end(), 0.0);
            std::fill(pc_.begin(), pc_.end(), 0.0);
            for (std::size_t d = 0; d < n_; ++d) {
                const double lo = problem_.lower(d), hi = problem_.upper(d);
                scale_[d] = hi - lo;
                mean_[d] = lo + (0.25 + 0.5 * rng_.unit()) * (hi - lo);
                diag_c_[d] = 1.0;
                diag_d_[d] = 1.0;
            }
            initialized_ = true;
        }

        while (!budget.stopped() || evaluations == 0) {
            if (!pool_drawn_) {
                gen_used_surr_ = (gen_ >= 1) && (pool_sz_ > lambda_) && gp_.fit();
                const std::size_t draw_cnt = gen_used_surr_ ? pool_sz_ : lambda_;

                for (std::size_t p = 0; p < draw_cnt; ++p) {
                    double* xp = pool_samples_.data() + p * n_;
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        const double raw = mean_[d] + sigma_ * scale_[d] * diag_d_[d] * rng_.normal();
                        xp[d] = real::clamp_box(raw, lo, hi);
                    }
                    if (gen_used_surr_) {
                        pool_lcb_[p] = gp_.lcb({xp, n_});
                        ++surrogate_queries;
                    }
                    pool_order_[p] = p;
                }

                if (gen_used_surr_) {
                    std::partial_sort(pool_order_.begin(), pool_order_.begin() + (lambda_ - 1),
                                      pool_order_.begin() + draw_cnt, [&](std::size_t a, std::size_t b) {
                        return pool_lcb_[a] == pool_lcb_[b] ? a < b : pool_lcb_[a] < pool_lcb_[b];
                    });
                    const std::size_t rand_pick = (lambda_ - 1) + rng_.index(draw_cnt - (lambda_ - 1));
                    std::swap(pool_order_[lambda_ - 1], pool_order_[rand_pick]);
                }
                pool_drawn_ = true;
                gen_cursor_ = 0;
            }

            for (; gen_cursor_ < lambda_; ++gen_cursor_) {
                if (evaluations == 0 && gen_cursor_ == 0) (void)budget.tick();
                else if (!budget.tick()) break;
                const double* src = pool_samples_.data() + pool_order_[gen_cursor_] * n_;
                double* xk = samples_.data() + gen_cursor_ * n_;
                copy(View<const double>{src, n_}, View<double>{xk, n_});

                const double sc = problem_.evaluate(View<const double>{xk, n_});
                if (!std::isfinite(sc)) throw std::domain_error("nonfinite SurrogateSepCmaEs fitness");
                fitness_[gen_cursor_] = sc;
                ++evaluations;
                gp_.add_sample({xk, n_}, orient(sc));
                if (!has_best_ || better(sc, best_score_)) {
                    best_score_ = sc;
                    copy(View<const double>{xk, n_}, View<double>{best_.data(), n_});
                    has_best_ = true;
                }
            }
            if (gen_cursor_ < lambda_) break;
            pool_drawn_ = false;
            gen_cursor_ = 0;
            ++gen_;

            std::iota(order_.begin(), order_.end(), 0);
            std::sort(order_.begin(), order_.end(), [&](std::size_t a, std::size_t b) {
                return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
            });

            std::copy(mean_.begin(), mean_.end(), old_mean_.begin());
            std::fill(mean_.begin(), mean_.end(), 0.0);
            for (std::size_t i = 0; i < mu_; ++i) {
                const double w = weights_[i];
                const double* xk = samples_.data() + order_[i] * n_;
                for (std::size_t d = 0; d < n_; ++d) mean_[d] += w * xk[d];
            }

            const double eff_chi = gen_used_surr_ ? (chi_n_ * (1.0 + 0.15 * std::log(double(cfg_.oversample_factor)))) : chi_n_;
            const double cs_fac = std::sqrt(cs_ * (2.0 - cs_) * mueff_);
            const double cc_fac = std::sqrt(cc_ * (2.0 - cc_) * mueff_);
            double ps_norm2 = 0.0;
            for (std::size_t d = 0; d < n_; ++d) {
                const double denom = sigma_ * scale_[d] * std::max(1e-30, diag_d_[d]);
                const double step_std = (denom > 0.0) ? ((mean_[d] - old_mean_[d]) / denom) : 0.0;
                ps_[d] = (1.0 - cs_) * ps_[d] + cs_fac * step_std;
                ps_norm2 += ps_[d] * ps_[d];
            }
            const double ps_norm = std::sqrt(ps_norm2);
            const double hsig_thresh = (1.4 + 2.0 / (double(n_) + 1.0)) * eff_chi *
                                       std::sqrt(1.0 - std::pow(1.0 - cs_, 2.0 * double(gen_)));
            const double hsig = (ps_norm < hsig_thresh) ? 1.0 : 0.0;

            for (std::size_t d = 0; d < n_; ++d) {
                const double denom_c = sigma_ * scale_[d];
                const double step_cov = (denom_c > 0.0) ? ((mean_[d] - old_mean_[d]) / denom_c) : 0.0;
                pc_[d] = (1.0 - cc_) * pc_[d] + hsig * cc_fac * step_cov;
                double rank_mu = 0.0;
                for (std::size_t i = 0; i < mu_; ++i) {
                    const double* xk = samples_.data() + order_[i] * n_;
                    const double y = (denom_c > 0.0) ? ((xk[d] - old_mean_[d]) / denom_c) : 0.0;
                    rank_mu += weights_[i] * y * y;
                }
                const double old_loss = (1.0 - hsig) * cc_ * (2.0 - cc_);
                diag_c_[d] = (1.0 - ccov1_ - ccovmu_ + ccov1_ * old_loss) * diag_c_[d]
                           + ccov1_ * pc_[d] * pc_[d]
                           + ccovmu_ * rank_mu;
                diag_c_[d] = real::clamp_box(diag_c_[d], 1e-24, 1e12);
                diag_d_[d] = std::sqrt(diag_c_[d]);
            }

            const double exponent = real::clamp_box((cs_ / damps_) * (ps_norm / eff_chi - 1.0), -2.0, 2.0);
            sigma_ *= std::exp(exponent);
            const double max_sigma = std::max(1e3, 4.0 * cfg_.base.initial_sigma);
            if (!std::isfinite(sigma_) || sigma_ < 1e-15 || sigma_ > max_sigma) {
                sigma_ = cfg_.base.initial_sigma * 0.5;
                std::fill(ps_.begin(), ps_.end(), 0.0);
                std::fill(pc_.begin(), pc_.end(), 0.0);
                std::fill(diag_c_.begin(), diag_c_.end(), 1.0);
                std::fill(diag_d_.begin(), diag_d_.end(), 1.0);
                std::copy(best_.begin(), best_.end(), mean_.begin());
            }
        }
    }

    bool has_best() const noexcept { return has_best_; }
    std::uint64_t generations() const noexcept { return gen_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

} // namespace ga::surrogate
