#pragma once
#include "ga/core.hpp"

namespace ga::real {

// Continuous box-bounds contract:
// All operators and LShade support arbitrary finite bounds lo <= hi (including degenerate lo == hi,
// ultra-narrow intervals, same-sign bounds near DBL_MAX, and opposite-sign [-1e308, +1e308] where hi - lo
// or lo + hi overflows double) using overflow-safe C++17 midpoint and interpolation arithmetic.
// Every produced coordinate is guaranteed finite and within [lo, hi].

inline double safe_midpoint(double a, double b) noexcept {
    if (a > b) std::swap(a, b);
    const double diff = b - a;
    if (std::isfinite(diff)) return a + 0.5 * diff;
    return 0.5 * a + 0.5 * b;
}

inline double clamp_box(double x, double lo, double hi) noexcept {
    if (hi < lo) std::swap(lo, hi);
    if (!std::isfinite(x)) return safe_midpoint(lo, hi);
    return x < lo ? lo : (x > hi ? hi : x);
}

inline double safe_lerp(double lo, double hi, double u) noexcept {
    if (hi < lo) std::swap(lo, hi);
    if (lo == hi) return lo;
    const double t = clamp_box(u, 0.0, 1.0);
    if (t <= 0.0) return lo;
    if (t >= 1.0) return hi;
    const double span = hi - lo;
    if (std::isfinite(span)) {
        const double val = (t <= 0.5) ? (lo + t * span) : (hi - (1.0 - t) * span);
        if (std::isfinite(val)) return val < lo ? lo : (val > hi ? hi : val);
        return (t <= 0.5) ? lo : hi;
    }
    // Opposite-sign huge bounds where hi - lo overflows DBL_MAX: lo*(1-t) and hi*t have opposite signs -> never overflows.
    return clamp_box(lo * (1.0 - t) + hi * t, lo, hi);
}

// Simulated Binary Crossover (Deb & Agrawal) with overflow-safe exact box bound handling; zero allocation.
inline void sbx_crossover(View<const double> a, View<const double> b, View<double> out,
                          double lo, double hi, double eta_c, Random& rng) noexcept {
    const std::size_t n = out.size;
    if (hi < lo) std::swap(lo, hi);
    const double eta = (std::isfinite(eta_c) && eta_c >= 0.0) ? eta_c : 0.0;
    const double inv = 1.0 / (eta + 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double ax = clamp_box(a[i], lo, hi), bx = clamp_box(b[i], lo, hi);
        const double x1 = std::min(ax, bx), x2 = std::max(ax, bx);
        const double half_diff = 0.5 * x2 - 0.5 * x1;
        if (rng.unit() > 0.5 || !(half_diff > 0.5e-14) || !std::isfinite(half_diff)) {
            out[i] = (rng.next() & 1) ? ax : bx;
            continue;
        }
        const bool lower_child = (rng.next() & 1) != 0;
        const double dist_to_bound = lower_child ? (x1 - lo) : (hi - x2);
        const double ratio = std::isfinite(dist_to_bound)
            ? (dist_to_bound / half_diff)
            : ((lower_child ? (0.5 * x1 - 0.5 * lo) : (0.5 * hi - 0.5 * x2)) / (0.5 * half_diff));
        const double beta = 1.0 + std::max(0.0, ratio);
        const double alpha = std::isfinite(beta) ? (2.0 - std::pow(beta, -(eta + 1.0))) : 2.0;
        const double u = rng.unit();
        const double bq = (u <= 1.0 / alpha) ? std::pow(u * alpha, inv) : std::pow(1.0 / (2.0 - u * alpha), inv);
        const double mid = safe_midpoint(x1, x2);
        const double step = bq * half_diff;
        const double c = lower_child ? (mid - step) : (mid + step);
        out[i] = clamp_box(c, lo, hi);
    }
}

// Polynomial Mutation (Deb) with overflow-safe box bounds [lo, hi]; zero allocation.
inline void polynomial_mutation(View<double> x, double lo, double hi, double prob, double eta_m, Random& rng) noexcept {
    if (hi < lo) std::swap(lo, hi);
    if (lo == hi) {
        for (std::size_t i = 0; i < x.size; ++i) x[i] = lo;
        return;
    }
    const double eta = (std::isfinite(eta_m) && eta_m >= 0.0) ? eta_m : 0.0;
    const double inv = 1.0 / (eta + 1.0);
    const double span = hi - lo;
    const bool finite_span = std::isfinite(span);
    const double half_span = finite_span ? (0.5 * span) : (0.5 * hi - 0.5 * lo);
    for (std::size_t i = 0; i < x.size; ++i) {
        const double y = clamp_box(x[i], lo, hi);
        if (rng.unit() >= prob) { x[i] = y; continue; }
        const double d1 = finite_span ? ((y - lo) / span) : ((0.5 * y - 0.5 * lo) / half_span);
        const double d2 = finite_span ? ((hi - y) / span) : ((0.5 * hi - 0.5 * y) / half_span);
        const double r = rng.unit();
        double deltaq;
        if (r <= 0.5) {
            const double val = 2.0 * r + (1.0 - 2.0 * r) * std::pow(1.0 - clamp_box(d1, 0.0, 1.0), eta + 1.0);
            deltaq = std::pow(val, inv) - 1.0;
        } else {
            const double val = 2.0 * (1.0 - r) + 2.0 * (r - 0.5) * std::pow(1.0 - clamp_box(d2, 0.0, 1.0), eta + 1.0);
            deltaq = 1.0 - std::pow(val, inv);
        }
        if (finite_span) {
            x[i] = clamp_box(y + deltaq * span, lo, hi);
        } else {
            const double step_half = deltaq * half_span;
            x[i] = clamp_box((y + step_half) + step_half, lo, hi);
        }
    }
}

// Heavy-tailed Laplace Crossover (Deep & Thakur) for multimodal continuous optimization.
inline void laplace_crossover(View<const double> a, View<const double> b, View<double> out,
                              double lo, double hi, double scale_b, Random& rng) noexcept {
    if (hi < lo) std::swap(lo, hi);
    const double sb = (std::isfinite(scale_b) && scale_b >= 0.0) ? scale_b : 0.0;
    for (std::size_t i = 0; i < out.size; ++i) {
        const double ax = clamp_box(a[i], lo, hi), bx = clamp_box(b[i], lo, hi);
        double u = rng.unit();
        if (u < 1e-15) u = 1e-15;
        const double beta = (rng.next() & 1) ? -sb * std::log(u) : sb * std::log(u);
        const double base = (rng.next() & 1) ? ax : bx;
        const double half_diff = std::abs(0.5 * ax - 0.5 * bx);
        const double step_half = beta * half_diff;
        out[i] = clamp_box((base + step_half) + step_half, lo, hi);
    }
}

// 3-parent rotation-invariant Parent-Centric Crossover (PCX, Deb et al.) using caller scratch of size 2 * n.
inline void pcx_crossover(View<const double> p0, View<const double> p1, View<const double> p2,
                          View<double> out, View<double> scratch, double lo, double hi,
                          double sigma_eta, double sigma_zeta, Random& rng) noexcept {
    if (hi < lo) std::swap(lo, hi);
    const std::size_t n = out.size;
    double* d = scratch.data;
    double* e1 = scratch.data + n;
    double d_norm2 = 0.0, e1_dot_d = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x0 = clamp_box(p0[i], lo, hi);
        const double x1 = clamp_box(p1[i], lo, hi);
        const double x2 = clamp_box(p2[i], lo, hi);
        const double mean = x0 / 3.0 + x1 / 3.0 + x2 / 3.0;
        d[i] = x0 - mean;
        e1[i] = x1 - x0;
        d_norm2 += d[i] * d[i];
        e1_dot_d += e1[i] * d[i];
    }
    if (d_norm2 <= 1e-24 || !std::isfinite(d_norm2) || !std::isfinite(e1_dot_d)) {
        sbx_crossover(p0, p1, out, lo, hi, 10.0, rng);
        return;
    }
    // Exact perpendicular distance via residual e1 - proj_d(e1) (avoids cos^2 cancellation/overflow).
    const double d_inv = 1.0 / std::sqrt(d_norm2);
    const double proj_scale = e1_dot_d / d_norm2;
    double perp2 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = e1[i] - proj_scale * d[i];
        perp2 += r * r;
    }
    const double perp_dist = std::isfinite(perp2) ? std::sqrt(perp2) : 0.0;
    // Generate true rotation-invariant isotropic noise orthogonal to u = d / ||d||.
    double z_dot_u = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        e1[i] = rng.normal();
        z_dot_u += e1[i] * (d[i] * d_inv);
    }
    const double w_zeta = rng.normal() * sigma_zeta;
    const double scale_eta = sigma_eta * perp_dist;
    for (std::size_t i = 0; i < n; ++i) {
        const double ortho = (e1[i] - z_dot_u * (d[i] * d_inv)) * scale_eta;
        out[i] = clamp_box(p0[i] + w_zeta * d[i] + ortho, lo, hi);
    }
}

struct LShadeConfig {
    std::size_t init_pop = 0;          // 0 => auto max(18, 8 * dim)
    std::size_t min_pop = 4;
    std::size_t history_size = 6;
    double p_best_rate = 0.15;
    double archive_rate = 1.4;
    std::uint64_t lpsr_evaluations = 0; // Optional explicit total eval horizon for chunk-invariant LPSR across run() calls
};

// Self-adaptive Differential Evolution (L-SHADE / jSO style: current-to-pbest/1/bin + archive + Lehmer memory + LPSR).
// Zero allocations inside run(); deterministic and resumable across Budgets.
// Bit-for-bit chunk-invariance across multiple run() calls holds when an explicit LPSR horizon
// (`cfg.lpsr_evaluations > 0`) is configured; in default adaptive mode (`lpsr_evaluations == 0`), LPSR tracks
// the active work Budget's horizon (`budget.work / budget.limit()`).
// ContinuousProblem exposes: size(), lower(i), upper(i), evaluate(View<const double>) with finite bounds lo <= hi.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class LShade {
    ContinuousProblem& problem_;
    LShadeConfig cfg_;
    Random rng_;
    std::size_t n_, max_pop_, cur_pop_, initialized_ = 0, max_arch_, cur_max_arch_, cur_arch_ = 0, mem_idx_ = 0;
    std::size_t gen_cursor_ = 0, gen_n_succ_ = 0;
    bool gen_sorted_ = false;
    bool lpsr_started_ = false;
    bool has_best_ = false;
    bool init_cand_ready_ = false;
    bool trial_ready_ = false;
    double pending_f_ = 0.5, pending_cr_ = 0.8;
    std::vector<double> pop_, next_pop_, archive_, trial_, fitness_, next_fitness_;
    std::vector<double> mem_f_, mem_cr_, s_f_, s_cr_, weights_;
    std::vector<std::size_t> order_;
    std::vector<double> best_;
    double best_score_;

    static constexpr std::size_t max_safe_pop_ = std::size_t(1) << 30;

    static std::size_t checked_mul(std::size_t a, std::size_t b) {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::invalid_argument("LShade buffer size overflow");
        return a * b;
    }
    static std::size_t safe_round_size(double x, std::size_t hi_cap) noexcept {
        if (!std::isfinite(x) || x <= 0.0) return 0;
        const double cap_d = double(std::min<std::size_t>(hi_cap, std::size_t(1) << 52));
        if (x >= cap_d) return hi_cap;
        return static_cast<std::size_t>(std::llround(x));
    }
    static std::size_t compute_arch_size(std::size_t pop, double rate) {
        const double raw = rate * double(pop);
        if (!std::isfinite(raw) || raw < 0.0 || raw > double(max_safe_pop_))
            throw std::invalid_argument("LShade archive size overflow");
        return safe_round_size(raw, max_safe_pop_);
    }

    static std::size_t validate_max_pop(ContinuousProblem& problem, LShadeConfig const& cfg) {
        const std::size_t dim = problem.size();
        if (!dim || dim > max_safe_pop_ / 8)
            throw std::invalid_argument("invalid LShade dimension");
        const std::size_t mp = cfg.init_pop ? cfg.init_pop : std::max<std::size_t>(18, 8 * dim);
        if (mp < 4 || mp > max_safe_pop_ || cfg.min_pop < 4 || cfg.history_size < 1 ||
            !std::isfinite(cfg.archive_rate) || cfg.archive_rate < 0.0 || cfg.archive_rate > 100.0 ||
            !std::isfinite(cfg.p_best_rate) || cfg.p_best_rate <= 0.0 || cfg.p_best_rate > 1.0)
            throw std::invalid_argument("invalid LShade configuration");
        const std::size_t ma = compute_arch_size(mp, cfg.archive_rate);
        (void)checked_mul(mp, dim);
        (void)checked_mul(std::max<std::size_t>(1, ma), dim);
        for (std::size_t d = 0; d < dim; ++d) {
            const double lo = problem.lower(d), hi = problem.upper(d);
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi)
                throw std::invalid_argument("invalid LShade variable bounds");
        }
        return mp;
    }

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    View<double> indiv(std::vector<double>& buf, std::size_t i) noexcept { return {buf.data() + i * n_, n_}; }
    View<const double> indiv(std::vector<double> const& buf, std::size_t i) const noexcept { return {buf.data() + i * n_, n_}; }

    void push_archive(View<const double> x) noexcept {
        if (cur_max_arch_ == 0) return;
        if (cur_arch_ < cur_max_arch_) {
            copy(x, indiv(archive_, cur_arch_++));
        } else {
            copy(x, indiv(archive_, rng_.index(cur_max_arch_)));
        }
    }
public:
    std::uint64_t evaluations = 0;

    LShade(ContinuousProblem& problem, std::uint64_t seed, LShadeConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()),
        max_pop_(validate_max_pop(problem, cfg)),
        cur_pop_(max_pop_),
        max_arch_(compute_arch_size(max_pop_, cfg.archive_rate)),
        cur_max_arch_(max_arch_),
        pop_(checked_mul(max_pop_, n_)), next_pop_(checked_mul(max_pop_, n_)),
        archive_(checked_mul(std::max<std::size_t>(1, max_arch_), n_)),
        trial_(n_), fitness_(max_pop_), next_fitness_(max_pop_),
        mem_f_(cfg.history_size, 0.5),
        mem_cr_(cfg.history_size, 0.8),
        s_f_(max_pop_), s_cr_(max_pop_), weights_(max_pop_),
        order_(max_pop_), best_(n_),
        best_score_(Direction == Objective::minimize ? std::numeric_limits<double>::infinity()
                                                     : -std::numeric_limits<double>::infinity()) {}

    void run(Budget& budget) {
        budget.reset_poll();
        const std::size_t min_p = std::min(max_pop_, std::max<std::size_t>(4, cfg_.min_pop));
        // Resumable population initialization within box bounds (overflow-safe for arbitrary finite lo <= hi).
        // Candidate generation completes before budget.evaluation_tick() so the cooperative deadline check
        // immediately precedes problem_.evaluate(), while init_cand_ready_ preserves bit-exact resume.
        for (std::size_t i = initialized_; i < max_pop_; ++i) {
            if (i > 0 && budget.stopped()) break;
            auto xi = indiv(pop_, i);
            if (!init_cand_ready_) {
                for (std::size_t d = 0; d < n_; ++d) {
                    const double lo = problem_.lower(d), hi = problem_.upper(d);
                    xi[d] = safe_lerp(lo, hi, rng_.unit());
                }
                init_cand_ready_ = true;
            }
            if (i > 0 && !budget.evaluation_tick()) break;
            if (i == 0) (void)budget.evaluation_tick();
            init_cand_ready_ = false;
            const double sc = problem_.evaluate(readonly(xi));
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite LShade fitness");
            fitness_[i] = sc;
            ++evaluations;
            ++initialized_;
            if (!has_best_ || better(sc, best_score_)) {
                best_score_ = sc;
                copy(readonly(xi), {best_.data(), n_});
                has_best_ = true;
            }
        }
        if (!lpsr_started_) cur_pop_ = initialized_;
        if (cur_pop_ < 4) return;

        while (!budget.stopped()) {
            if (!gen_sorted_) {
                std::iota(order_.begin(), order_.begin() + cur_pop_, 0);
                std::sort(order_.begin(), order_.begin() + cur_pop_, [&](std::size_t a, std::size_t b) {
                    return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
                });
                gen_sorted_ = true;
                gen_cursor_ = 0;
                gen_n_succ_ = 0;
            }
            const std::size_t p_top = std::max<std::size_t>(2,
                std::min(cur_pop_, safe_round_size(cfg_.p_best_rate * double(cur_pop_), cur_pop_)));

            for (; gen_cursor_ < cur_pop_; ++gen_cursor_) {
                if (budget.stopped()) break;
                const std::size_t i = gen_cursor_;
                const auto xi = indiv(pop_, i);
                if (!trial_ready_) {
                    const std::size_t r_mem = rng_.index(mem_f_.size());
                    const double mu_f = mem_f_[r_mem];
                    const double mu_cr = mem_cr_[r_mem];

                    double F = 0.0;
                    for (int tries = 0; tries < 64 && F <= 0.0; ++tries) F = rng_.cauchy(mu_f, 0.1);
                    if (F <= 0.0 || !std::isfinite(F)) F = clamp_box(mu_f, 0.05, 1.0);
                    if (F > 1.0) F = 1.0;

                    double CR = (mu_cr < 0.0) ? 0.0 : clamp_box(mu_cr + 0.1 * rng_.normal(), 0.0, 1.0);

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
                            // Overflow-safe midpoint-target repair (standard SHADE boundary handling)
                            if (v < lo) v = safe_midpoint(lo, xi[d]);
                            else if (v > hi) v = safe_midpoint(hi, xi[d]);
                            trial_[d] = clamp_box(v, lo, hi);
                        } else {
                            trial_[d] = xi[d];
                        }
                    }
                    pending_f_ = F;
                    pending_cr_ = CR;
                    trial_ready_ = true;
                }
                if (!budget.evaluation_tick()) break;
                trial_ready_ = false;
                const double F = pending_f_;
                const double CR = pending_cr_;

                const double f_trial = problem_.evaluate({trial_.data(), n_});
                if (!std::isfinite(f_trial)) throw std::domain_error("nonfinite LShade trial fitness");
                ++evaluations;

                if (!has_best_ || better(f_trial, best_score_)) {
                    best_score_ = f_trial;
                    copy(View<const double>{trial_.data(), n_}, View<double>{best_.data(), n_});
                    has_best_ = true;
                }

                if (better(f_trial, fitness_[i])) {
                    copy(View<const double>{trial_.data(), n_}, indiv(next_pop_, i));
                    next_fitness_[i] = f_trial;
                    push_archive(xi);
                    const double gain = std::abs(f_trial - fitness_[i]);
                    weights_[gen_n_succ_] = gain;
                    s_f_[gen_n_succ_] = F;
                    s_cr_[gen_n_succ_] = CR;
                    ++gen_n_succ_;
                } else if (f_trial == fitness_[i]) {
                    copy(View<const double>{trial_.data(), n_}, indiv(next_pop_, i));
                    next_fitness_[i] = f_trial;
                } else {
                    copy(readonly(xi), indiv(next_pop_, i));
                    next_fitness_[i] = fitness_[i];
                }
            }

            // If budget expired mid-generation, preserve gen_cursor_ and resume cleanly on next run() call!
            if (gen_cursor_ < cur_pop_) break;

            for (std::size_t i = 0; i < cur_pop_; ++i) {
                copy(readonly(indiv(next_pop_, i)), indiv(pop_, i));
                fitness_[i] = next_fitness_[i];
            }

            if (gen_n_succ_ > 0) {
                // Scale gains by max_g to avoid sum_w overflow to +inf / NaN; weighted Lehmer mean with terminal -1.0.
                double max_g = 0.0;
                for (std::size_t k = 0; k < gen_n_succ_; ++k) max_g = std::max(max_g, weights_[k]);
                const bool finite_scale = std::isfinite(max_g) && max_g > 0.0;
                double sw = 0.0, num_f = 0.0, den_f = 0.0, num_cr = 0.0, den_cr = 0.0, max_cr = 0.0;
                for (std::size_t k = 0; k < gen_n_succ_; ++k) {
                    const double wk = finite_scale ? (weights_[k] / max_g) : 1.0;
                    sw += wk;
                    num_f += wk * s_f_[k] * s_f_[k];
                    den_f += wk * s_f_[k];
                    num_cr += wk * s_cr_[k] * s_cr_[k];
                    den_cr += wk * s_cr_[k];
                    max_cr = std::max(max_cr, s_cr_[k]);
                }
                if (sw > 0.0) {
                    const double next_f = (den_f > 1e-15) ? (num_f / den_f) : 0.5;
                    mem_f_[mem_idx_] = clamp_box(next_f, 1e-4, 1.0);
                    mem_cr_[mem_idx_] = (mem_cr_[mem_idx_] < 0.0 || max_cr == 0.0)
                        ? -1.0 : ((den_cr > 1e-15) ? clamp_box(num_cr / den_cr, 0.0, 1.0) : 0.0);
                    mem_idx_ = (mem_idx_ + 1) % mem_f_.size();
                }
            }

            gen_cursor_ = 0;
            gen_n_succ_ = 0;
            gen_sorted_ = false;

            // Linear Population Size Reduction (LPSR):
            // - If cfg_.lpsr_evaluations > 0: uses total evaluations / lpsr_evaluations (chunk- & timer-invariant).
            // - Otherwise on bounded work budgets: uses budget.work / budget.limit() only while budget still active.
            double frac = -1.0;
            if (cfg_.lpsr_evaluations > 0) {
                frac = std::min(1.0, double(evaluations) / double(cfg_.lpsr_evaluations));
            } else if (!budget.stopped() && !budget.is_timed() &&
                       budget.limit() < std::numeric_limits<std::uint64_t>::max() / 2) {
                frac = std::min(1.0, double(budget.work) / double(std::max<std::uint64_t>(1, budget.limit())));
            }
            if (frac >= 0.0) {
                const std::size_t target_pop = std::max(min_p,
                    safe_round_size(double(max_pop_) - frac * double(max_pop_ - min_p), max_pop_));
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
                    const std::size_t target_arch = std::min(max_arch_,
                        safe_round_size(cfg_.archive_rate * double(cur_pop_), max_arch_));
                    cur_max_arch_ = target_arch;
                    while (cur_arch_ > cur_max_arch_) {
                        const std::size_t k = rng_.index(cur_arch_);
                        --cur_arch_;
                        if (k != cur_arch_) copy(readonly(indiv(archive_, cur_arch_)), indiv(archive_, k));
                    }
                }
            }
        }
    }

    bool has_best() const noexcept { return has_best_; }
    std::size_t population_size() const noexcept { return initialized_ ? cur_pop_ : 0; }
    std::size_t archive_size() const noexcept { return cur_arch_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

struct BrkgaConfig {
    double bias = 0.72;          // Probability of inheriting allele from fitter parent
    double mutant_rate = 0.12;   // Per-offspring probability of injecting a pure random mutant
    double allele_mutation = 0.03;
    bool path_relinking = true;  // Direct Implicit Path Relinking (IPR) inside polish()
    std::size_t ipr_block = 0;   // 0 => auto max(1, ndiff / 8)
    double ipr_rate = 0.20;      // Probability of triggering IPR on a child
};

template<class D, class = void> struct HasDecodeWs : std::false_type {};
template<class D> struct HasDecodeWs<D, std::void_t<std::enable_if_t<HasWorkspace<D>::value>,
    decltype(std::declval<const D&>().decode(std::declval<View<const double>>(), std::declval<WorkspaceRef<D>>()))>> : std::true_type {};

// Multi-Parent / Biased Random-Key Genetic Algorithm with Direct Implicit Path-Relinking (BRKGA-IPR) adapter.
// Wraps any Decoder exposing size() and either decode(View<const double>, Workspace&) const or decode(View<const double>) const.
// Compatible directly with ga::Engine<BrkgaProblem<Decoder, Dir>, Dir> with zero hot-loop allocations
// and zero redundant parent or unmodified-child decodes.
template<class Decoder, Objective Direction = Objective::minimize> class BrkgaProblem {
public:
    using Gene = double;
    using DecWs = typename WorkspaceOf<Decoder>::type;
    struct Workspace {
        std::vector<double> guide;
        std::vector<double> candidate;
        std::vector<std::size_t> diff_idx;
        DecWs decoder_ws;
        bool has_guide = false;
        double guide_score = 0.0;
        explicit Workspace(DecWs dws) : decoder_ws(std::move(dws)) {}
    };
private:
    const Decoder& decoder_;
    BrkgaConfig cfg_;
    std::size_t n_;

    static DecWs init_dec_ws(const Decoder& d) {
        if constexpr (HasWorkspace<Decoder>::value) return d.make_workspace();
        else { (void)d; return EmptyWorkspace{}; }
    }
    double call_decode(View<const double> x, Workspace& ws) const {
        if constexpr (HasDecodeWs<Decoder>::value) return decoder_.decode(x, ws.decoder_ws);
        else return decoder_.decode(x);
    }
    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
public:
    BrkgaProblem(const Decoder& decoder, BrkgaConfig cfg = {}) :
        decoder_(decoder), cfg_(cfg), n_(decoder.size()) {
        if (!n_ || !std::isfinite(cfg.bias) || cfg.bias < 0.0 || cfg.bias > 1.0 ||
            !std::isfinite(cfg.mutant_rate) || cfg.mutant_rate < 0.0 || cfg.mutant_rate > 1.0 ||
            !std::isfinite(cfg.allele_mutation) || cfg.allele_mutation < 0.0 || cfg.allele_mutation > 1.0 ||
            !std::isfinite(cfg.ipr_rate) || cfg.ipr_rate < 0.0 || cfg.ipr_rate > 1.0)
            throw std::invalid_argument("BRKGA requires nonempty key vector and rates in [0, 1]");
    }
    std::size_t size() const noexcept { return n_; }
    Workspace make_workspace() const {
        Workspace ws(init_dec_ws(decoder_));
        ws.guide.resize(n_, 0.5);
        ws.candidate.resize(n_, 0.5);
        ws.diff_idx.resize(n_, 0);
        ws.guide_score = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                            : -std::numeric_limits<double>::infinity();
        return ws;
    }
    void initialize(View<double> x, Workspace&, Random& rng, std::size_t) const {
        for (std::size_t i = 0; i < n_; ++i) x[i] = rng.unit();
    }
    double evaluate(View<const double> x, Workspace& ws) const {
        return call_decode(x, ws);
    }
    // Primary Engine hook: uses Engine-cached parent scores (fa, fb) with zero redundant parent decodes.
    void recombine(View<const double> a, double fa, View<const double> b, double fb, View<double> out,
                   Workspace& ws, Random& rng, Budget&) const {
        if (rng.unit() < cfg_.mutant_rate) {
            for (std::size_t i = 0; i < n_; ++i) out[i] = rng.unit();
            return;
        }
        const bool a_elite = (fa == fb) ? ((rng.next() & 1) != 0) : better(fa, fb);
        const auto elite = a_elite ? a : b;
        const auto other = a_elite ? b : a;
        const double elite_sc = a_elite ? fa : fb;
        if (!ws.has_guide || better(elite_sc, ws.guide_score)) {
            copy(elite, View<double>{ws.guide.data(), n_});
            ws.guide_score = elite_sc;
            ws.has_guide = true;
        }
        for (std::size_t i = 0; i < n_; ++i) {
            if (rng.unit() < cfg_.allele_mutation) out[i] = rng.unit();
            else out[i] = (rng.unit() < cfg_.bias) ? elite[i] : other[i];
        }
    }
    // Direct standalone fallback overload when called outside Engine without precomputed parent scores.
    void recombine(View<const double> a, View<const double> b, View<double> out,
                   Workspace& ws, Random& rng, Budget& budget) const {
        if (rng.unit() < cfg_.mutant_rate) {
            for (std::size_t i = 0; i < n_; ++i) out[i] = rng.unit();
            return;
        }
        const double fa = call_decode(a, ws), fb = call_decode(b, ws);
        if (!std::isfinite(fa) || !std::isfinite(fb)) throw std::domain_error("nonfinite BRKGA parent fitness");
        const bool a_elite = (fa == fb) ? ((rng.next() & 1) != 0) : better(fa, fb);
        const auto elite = a_elite ? a : b;
        const auto other = a_elite ? b : a;
        const double elite_sc = a_elite ? fa : fb;
        if (!ws.has_guide || better(elite_sc, ws.guide_score)) {
            copy(elite, View<double>{ws.guide.data(), n_});
            ws.guide_score = elite_sc;
            ws.has_guide = true;
        }
        (void)budget;
        for (std::size_t i = 0; i < n_; ++i) {
            if (rng.unit() < cfg_.allele_mutation) out[i] = rng.unit();
            else out[i] = (rng.unit() < cfg_.bias) ? elite[i] : other[i];
        }
    }
    // Direct Implicit Path-Relinking (Andrade et al.) towards best seen guide vector.
    // Exact score contract: every accepted modification comes directly from call_decode(x, ws), so Engine::polish()
    // skips redundant verification re-decoding and every budget.tick() maps strictly 1-to-1 to a real decode call
    // (both inside Engine and on direct calls to improve()).
    static constexpr bool improve_returns_exact_score = true;
    bool improve(View<double> x, double& score, Workspace& ws, Random& rng, Budget& budget) const {
        if (!ws.has_guide || better(score, ws.guide_score)) {
            copy(readonly(x), View<double>{ws.guide.data(), n_});
            ws.guide_score = score;
            ws.has_guide = true;
        }
        if (!cfg_.path_relinking || n_ < 2 || cfg_.ipr_rate <= 0.0 || rng.unit() >= cfg_.ipr_rate) return false;
        std::size_t ndiff = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            if (std::abs(x[i] - ws.guide[i]) > 0.05) ws.diff_idx[ndiff++] = i;
        }
        if (ndiff < 2) return false;
        rng.shuffle(ws.diff_idx.data(), ndiff);
        const std::size_t blk = cfg_.ipr_block ? cfg_.ipr_block : std::max<std::size_t>(1, ndiff / 8);
        copy(readonly(x), View<double>{ws.candidate.data(), n_});
        bool modified = false;
        for (std::size_t pos = 0; pos + blk < ndiff; pos += blk) {
            if (!budget.tick()) break;
            for (std::size_t k = 0; k < blk; ++k) {
                const std::size_t idx = ws.diff_idx[pos + k];
                ws.candidate[idx] = ws.guide[idx];
            }
            const double sc = call_decode({ws.candidate.data(), n_}, ws);
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite BRKGA IPR fitness");
            if (better(sc, score)) {
                score = sc;
                copy(View<const double>{ws.candidate.data(), n_}, x);
                modified = true;
            }
        }
        if (better(score, ws.guide_score)) {
            copy(readonly(x), View<double>{ws.guide.data(), n_});
            ws.guide_score = score;
        }
        return modified;
    }
    double distance(View<const double> a, View<const double> b, Workspace&) const noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i < n_; ++i) s += std::abs(a[i] - b[i]);
        return s / double(n_);
    }
};

struct SepCmaConfig {
    std::size_t lambda = 0;     // 0 => auto max(6, 4 + floor(3 * ln(n)))
    double initial_sigma = 0.3; // fraction of (upper - lower) per coordinate; admissible in [1e-12, 1e6]
};

namespace detail {

// Shared normalized [0, 1]^n separable CMA-ES core (used by both SepCmaEs and SurrogateSepCmaEs).
// Operating evolution paths strictly in unit-box coordinates guarantees exact scale invariance and
// eliminates overflow/underflow of sigma * scale * diag_d across arbitrary spans in [DBL_MIN, DBL_MAX].
struct SepCmaCore {
    static constexpr double MIN_INITIAL_SIGMA = 1e-12;
    static constexpr double MAX_INITIAL_SIGMA = 1e6;
    static constexpr double MIN_ACTIVE_SIGMA = 1e-15;
    static constexpr double MIN_DIAG_C = 1e-24;
    static constexpr double MAX_DIAG_C = 1e12;

    std::size_t n_ = 0, lambda_ = 0, mu_ = 0;
    double initial_sigma_ = 0.3, sigma_ = 0.3;
    double mueff_ = 1.0, cs_ = 0.0, damps_ = 1.0, cc_ = 0.0, ccov1_ = 0.0, ccovmu_ = 0.0, chi_n_ = 1.0;
    std::vector<double> mean_u_, old_mean_u_, mean_, best_u_, ps_, pc_, diag_d_, diag_c_, lo_, hi_, scale_, weights_;

    static std::size_t checked_mul(std::size_t a, std::size_t b) {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::invalid_argument("SepCmaEs buffer size overflow");
        return a * b;
    }

    template<class ContinuousProblem>
    void configure(ContinuousProblem& problem, std::size_t lambda_cfg, double initial_sigma) {
        n_ = problem.size();
        lambda_ = lambda_cfg ? lambda_cfg : std::max<std::size_t>(6, 4 + static_cast<std::size_t>(
            3.0 * std::log(double(std::max<std::size_t>(2, n_)))));
        mu_ = lambda_ / 2;
        initial_sigma_ = initial_sigma;
        if (!n_ || lambda_ < 4 || !std::isfinite(initial_sigma_) ||
            initial_sigma_ < MIN_INITIAL_SIGMA || initial_sigma_ > MAX_INITIAL_SIGMA)
            throw std::invalid_argument("SepCmaEs requires dim >= 1, lambda >= 4 and initial_sigma in [1e-12, 1e6]");
        lo_.resize(n_);
        hi_.resize(n_);
        scale_.resize(n_);
        for (std::size_t d = 0; d < n_; ++d) {
            const double lo = problem.lower(d), hi = problem.upper(d);
            const double span = hi - lo;
            if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi) ||
                !std::isfinite(span) || !(span >= std::numeric_limits<double>::min()))
                throw std::invalid_argument("SepCmaEs requires finite normal-span bounds lo < hi");
            lo_[d] = lo;
            hi_[d] = hi;
            scale_[d] = span;
        }
        mean_u_.assign(n_, 0.5);
        old_mean_u_.assign(n_, 0.5);
        mean_.assign(n_, 0.0);
        best_u_.assign(n_, 0.5);
        ps_.assign(n_, 0.0);
        pc_.assign(n_, 0.0);
        diag_d_.assign(n_, 1.0);
        diag_c_.assign(n_, 1.0);
        weights_.resize(mu_);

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

    double map_coord(std::size_t d, double u) const noexcept {
        return safe_lerp(lo_[d], hi_[d], u);
    }

    void sync_mean_world() noexcept {
        for (std::size_t d = 0; d < n_; ++d) mean_[d] = map_coord(d, mean_u_[d]);
    }

    void init_state(Random& rng) noexcept {
        sigma_ = initial_sigma_;
        std::fill(ps_.begin(), ps_.end(), 0.0);
        std::fill(pc_.begin(), pc_.end(), 0.0);
        for (std::size_t d = 0; d < n_; ++d) {
            mean_u_[d] = 0.25 + 0.5 * rng.unit();
            diag_c_[d] = 1.0;
            diag_d_[d] = 1.0;
        }
        sync_mean_world();
    }

    void sample_point(Random& rng, double* u_out, double* x_out) const noexcept {
        for (std::size_t d = 0; d < n_; ++d) {
            const double z = rng.normal();
            const double raw_u = mean_u_[d] + sigma_ * diag_d_[d] * z;
            const double u = clamp_box(raw_u, 0.0, 1.0);
            u_out[d] = u;
            x_out[d] = map_coord(d, u);
        }
    }

    void update_generation(std::vector<double> const& samples_u, std::vector<std::size_t> const& order,
                           std::uint64_t gen, double eff_chi) noexcept {
        std::copy(mean_u_.begin(), mean_u_.end(), old_mean_u_.begin());
        std::fill(mean_u_.begin(), mean_u_.end(), 0.0);
        for (std::size_t i = 0; i < mu_; ++i) {
            const double w = weights_[i];
            const double* uk = samples_u.data() + order[i] * n_;
            for (std::size_t d = 0; d < n_; ++d) mean_u_[d] += w * uk[d];
        }
        for (std::size_t d = 0; d < n_; ++d) mean_u_[d] = clamp_box(mean_u_[d], 0.0, 1.0);

        const double cs_fac = std::sqrt(cs_ * (2.0 - cs_) * mueff_);
        const double cc_fac = std::sqrt(cc_ * (2.0 - cc_) * mueff_);
        double ps_norm2 = 0.0;
        bool state_ok = std::isfinite(sigma_) && sigma_ >= MIN_ACTIVE_SIGMA;
        for (std::size_t d = 0; d < n_ && state_ok; ++d) {
            const double denom = sigma_ * diag_d_[d];
            if (!std::isfinite(denom) || !(denom > 0.0)) { state_ok = false; break; }
            const double step_std = (mean_u_[d] - old_mean_u_[d]) / denom;
            ps_[d] = (1.0 - cs_) * ps_[d] + cs_fac * step_std;
            if (!std::isfinite(ps_[d])) { state_ok = false; break; }
            ps_norm2 += ps_[d] * ps_[d];
        }
        if (state_ok && !std::isfinite(ps_norm2)) state_ok = false;

        if (state_ok) {
            const double ps_norm = std::sqrt(ps_norm2);
            const double hsig_thresh = (1.4 + 2.0 / (double(n_) + 1.0)) * eff_chi *
                                       std::sqrt(1.0 - std::pow(1.0 - cs_, 2.0 * double(gen)));
            const double hsig = (ps_norm < hsig_thresh) ? 1.0 : 0.0;

            for (std::size_t d = 0; d < n_ && state_ok; ++d) {
                const double step_cov = (mean_u_[d] - old_mean_u_[d]) / sigma_;
                pc_[d] = (1.0 - cc_) * pc_[d] + hsig * cc_fac * step_cov;
                double rank_mu = 0.0;
                for (std::size_t i = 0; i < mu_; ++i) {
                    const double* uk = samples_u.data() + order[i] * n_;
                    const double y = (uk[d] - old_mean_u_[d]) / sigma_;
                    rank_mu += weights_[i] * y * y;
                }
                const double old_loss = (1.0 - hsig) * cc_ * (2.0 - cc_);
                const double next_c = (1.0 - ccov1_ - ccovmu_ + ccov1_ * old_loss) * diag_c_[d]
                                    + ccov1_ * pc_[d] * pc_[d]
                                    + ccovmu_ * rank_mu;
                if (!std::isfinite(pc_[d]) || !std::isfinite(rank_mu) || !std::isfinite(next_c)) {
                    state_ok = false;
                    break;
                }
                diag_c_[d] = clamp_box(next_c, MIN_DIAG_C, MAX_DIAG_C);
                diag_d_[d] = std::sqrt(diag_c_[d]);
            }

            if (state_ok) {
                const double exponent = clamp_box((cs_ / damps_) * (ps_norm / eff_chi - 1.0), -2.0, 2.0);
                sigma_ *= std::exp(exponent);
            }
        }

        const double max_sigma = std::max(1e3, 4.0 * initial_sigma_);
        if (!state_ok || !std::isfinite(sigma_) || sigma_ < MIN_ACTIVE_SIGMA || sigma_ > max_sigma) {
            sigma_ = std::max(MIN_INITIAL_SIGMA, initial_sigma_ * 0.5);
            std::fill(ps_.begin(), ps_.end(), 0.0);
            std::fill(pc_.begin(), pc_.end(), 0.0);
            std::fill(diag_c_.begin(), diag_c_.end(), 1.0);
            std::fill(diag_d_.begin(), diag_d_.end(), 1.0);
            std::copy(best_u_.begin(), best_u_.end(), mean_u_.begin());
        }
        sync_mean_world();
    }
};

} // namespace detail

// Separable Covariance Matrix Adaptation Evolution Strategy (sep-CMA-ES, Ros & Hansen 2008).
// O(n) memory and O(n) per candidate (diagonal covariance + cumulative step-size adaptation CSA).
// Internal evolution paths operate strictly in unit-normalized [0, 1]^n coordinates for exact scale invariance.
// Zero heap allocations inside run(); resumable across multiple run() calls; deterministic under fixed work Budget.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class SepCmaEs {
    ContinuousProblem& problem_;
    SepCmaConfig cfg_;
    Random rng_;
    detail::SepCmaCore core_;
    std::size_t gen_cursor_ = 0;
    std::vector<double> samples_u_, cur_x_, fitness_;
    std::vector<std::size_t> order_;
    std::vector<double> best_;
    double best_score_;
    std::uint64_t gen_ = 0;
    bool initialized_ = false;
    bool has_best_ = false;
    bool cand_ready_ = false;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
public:
    std::uint64_t evaluations = 0;

    SepCmaEs(ContinuousProblem& problem, std::uint64_t seed, SepCmaConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed) {
        core_.configure(problem_, cfg_.lambda, cfg_.initial_sigma);
        samples_u_.resize(detail::SepCmaCore::checked_mul(core_.lambda_, core_.n_));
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
            core_.init_state(rng_);
            initialized_ = true;
        }

        while (!budget.stopped() || evaluations == 0) {
            for (; gen_cursor_ < core_.lambda_; ++gen_cursor_) {
                if (!(evaluations == 0 && gen_cursor_ == 0) && budget.stopped()) break;
                double* uk = samples_u_.data() + gen_cursor_ * core_.n_;
                if (!cand_ready_) {
                    core_.sample_point(rng_, uk, cur_x_.data());
                    cand_ready_ = true;
                }
                if (evaluations == 0 && gen_cursor_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) break;
                cand_ready_ = false;
                const double sc = problem_.evaluate(View<const double>{cur_x_.data(), core_.n_});
                if (!std::isfinite(sc)) throw std::domain_error("nonfinite SepCmaEs fitness");
                fitness_[gen_cursor_] = sc;
                ++evaluations;
                if (!has_best_ || better(sc, best_score_)) {
                    best_score_ = sc;
                    copy(View<const double>{cur_x_.data(), core_.n_}, View<double>{best_.data(), core_.n_});
                    copy(View<const double>{uk, core_.n_}, View<double>{core_.best_u_.data(), core_.n_});
                    has_best_ = true;
                }
            }
            if (gen_cursor_ < core_.lambda_) break;
            gen_cursor_ = 0;
            ++gen_;

            std::iota(order_.begin(), order_.end(), 0);
            std::sort(order_.begin(), order_.end(), [&](std::size_t a, std::size_t b) {
                return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
            });
            core_.update_generation(samples_u_, order_, gen_, core_.chi_n_);
        }
    }

    bool has_best() const noexcept { return has_best_; }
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


// Smooth mirror reflection into [0, 1] (preserves gradient continuity across box boundaries without boundary pile-up).
inline double reflect_unit(double u) noexcept {
    if (!std::isfinite(u)) return 0.5;
    if (u >= 0.0 && u <= 1.0) return u;
    double t = std::fmod(u, 2.0);
    if (t < 0.0) t += 2.0;
    return (t <= 1.0) ? t : (2.0 - t);
}

struct CovCmaConfig {
    std::size_t lambda = 0;      // 0 => auto max(6, 4 + floor(3 * ln(n)))
    double initial_sigma = 0.25; // fraction of (upper - lower) per coordinate; admissible in [1e-12, 1e6]
};

// Full-Covariance Rank-(1 + mu) CMA-ES with Lazy Cyclic-Jacobi Eigendecomposition (Hansen 2016).
// C = B * D^2 * B^T is re-decomposed every max(lambda, ceil(lambda / ((c1 + cmu) * n * 10))) evaluations
// (Hansen's lazy-update rule), i.e. an O(n^3) Jacobi sweep amortized over O(n^2)-ish evaluations at large n.
// Internal state operates in unit-normalized [0, 1]^n coordinates with smooth mirror reflection.
// Zero heap allocations inside run(); resumable across Budgets; deterministic under fixed work Budget.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class CovCmaEs {
    static constexpr std::size_t MAX_DIM = 1024;
    static constexpr double MIN_INITIAL_SIGMA = 1e-12;
    static constexpr double MAX_INITIAL_SIGMA = 1e6;
    static constexpr double MIN_ACTIVE_SIGMA = 1e-15;

    ContinuousProblem& problem_;
    CovCmaConfig cfg_;
    Random rng_;
    std::size_t n_ = 0, lambda_ = 0, mu_ = 0, eigen_period_ = 1, gen_cursor_ = 0;
    double sigma_ = 0.25, mueff_ = 1.0, cs_ = 0.0, damps_ = 1.0, cc_ = 0.0, c1_ = 0.0, cmu_ = 0.0, chi_n_ = 1.0;
    std::vector<double> lo_, hi_, mean_u_, old_mean_u_, mean_, best_u_, ps_, pc_, diag_d_;
    std::vector<double> C_, B_, jacobi_a_, weights_;
    std::vector<double> samples_u_, cur_x_, y_mean_, cinv_y_, tmp_d_, fitness_, best_;
    std::vector<std::size_t> order_;
    double best_score_;
    std::uint64_t gen_ = 0, last_eigen_eval_ = 0, eigen_updates_ = 0;
    bool initialized_ = false, has_best_ = false, cand_ready_ = false;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }

    void sync_mean_world() noexcept {
        for (std::size_t d = 0; d < n_; ++d) mean_[d] = safe_lerp(lo_[d], hi_[d], mean_u_[d]);
    }

    void reset_isotropic() noexcept {
        sigma_ = std::max(MIN_INITIAL_SIGMA, std::min(1.0, cfg_.initial_sigma * 0.5));
        std::fill(ps_.begin(), ps_.end(), 0.0);
        std::fill(pc_.begin(), pc_.end(), 0.0);
        std::fill(diag_d_.begin(), diag_d_.end(), 1.0);
        std::fill(C_.begin(), C_.end(), 0.0);
        std::fill(B_.begin(), B_.end(), 0.0);
        for (std::size_t i = 0; i < n_; ++i) C_[i * n_ + i] = B_[i * n_ + i] = 1.0;
        std::copy(best_u_.begin(), best_u_.end(), mean_u_.begin());
        last_eigen_eval_ = evaluations;
        sync_mean_world();
    }

    void jacobi_eigen() noexcept {
        std::copy(C_.begin(), C_.end(), jacobi_a_.begin());
        std::fill(B_.begin(), B_.end(), 0.0);
        for (std::size_t i = 0; i < n_; ++i) B_[i * n_ + i] = 1.0;

        for (int sweep = 0; sweep < 18; ++sweep) {
            double max_off = 0.0;
            for (std::size_t p = 0; p < n_; ++p) {
                const double* row_p = jacobi_a_.data() + p * n_;
                for (std::size_t q = p + 1; q < n_; ++q) max_off = std::max(max_off, std::abs(row_p[q]));
            }
            if (max_off < 1e-13) break;

            for (std::size_t p = 0; p < n_; ++p) {
                for (std::size_t q = p + 1; q < n_; ++q) {
                    const double apq = jacobi_a_[p * n_ + q];
                    if (std::abs(apq) < 1e-15) continue;
                    const double app = jacobi_a_[p * n_ + p], aqq = jacobi_a_[q * n_ + q];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                    jacobi_a_[p * n_ + p] = app - t * apq;
                    jacobi_a_[q * n_ + q] = aqq + t * apq;
                    jacobi_a_[p * n_ + q] = jacobi_a_[q * n_ + p] = 0.0;

                    for (std::size_t r = 0; r < n_; ++r) {
                        if (r != p && r != q) {
                            const double arp = jacobi_a_[r * n_ + p], arq = jacobi_a_[r * n_ + q];
                            jacobi_a_[r * n_ + p] = jacobi_a_[p * n_ + r] = c * arp - s * arq;
                            jacobi_a_[r * n_ + q] = jacobi_a_[q * n_ + r] = s * arp + c * arq;
                        }
                        const double brp = B_[r * n_ + p], brq = B_[r * n_ + q];
                        B_[r * n_ + p] = c * brp - s * brq;
                        B_[r * n_ + q] = s * brp + c * brq;
                    }
                }
            }
        }
        for (std::size_t i = 0; i < n_; ++i) {
            const double ev = jacobi_a_[i * n_ + i];
            diag_d_[i] = std::isfinite(ev) ? std::sqrt(clamp_box(ev, 1e-24, 1e12)) : 1.0;
        }
        ++eigen_updates_;
    }

    void sample_point(double* u_out, double* x_out) noexcept {
        for (std::size_t j = 0; j < n_; ++j) tmp_d_[j] = diag_d_[j] * rng_.normal();
        for (std::size_t r = 0; r < n_; ++r) {
            const double* Br = B_.data() + r * n_;
            double s = 0.0;
            for (std::size_t c = 0; c < n_; ++c) s += Br[c] * tmp_d_[c];
            const double u = reflect_unit(mean_u_[r] + sigma_ * s);
            u_out[r] = u;
            x_out[r] = safe_lerp(lo_[r], hi_[r], u);
        }
    }

public:
    std::uint64_t evaluations = 0;

    CovCmaEs(ContinuousProblem& problem, std::uint64_t seed, CovCmaConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed), n_(problem.size()) {
        lambda_ = cfg_.lambda ? cfg_.lambda : std::max<std::size_t>(6, 4 + static_cast<std::size_t>(
            3.0 * std::log(double(std::max<std::size_t>(2, n_)))));
        mu_ = lambda_ / 2;
        if (!n_ || n_ > MAX_DIM || lambda_ < 4 || !std::isfinite(cfg_.initial_sigma) ||
            cfg_.initial_sigma < MIN_INITIAL_SIGMA || cfg_.initial_sigma > MAX_INITIAL_SIGMA)
            throw std::invalid_argument("CovCmaEs requires dim in 1..1024, lambda >= 4 and initial_sigma in [1e-12, 1e6]");
        lo_.resize(n_);
        hi_.resize(n_);
        for (std::size_t d = 0; d < n_; ++d) {
            const double lo = problem_.lower(d), hi = problem_.upper(d);
            const double half_span = 0.5 * hi - 0.5 * lo;
            if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi) ||
                !std::isfinite(half_span) || !(half_span > 0.0))
                throw std::invalid_argument("CovCmaEs requires finite bounds lo < hi");
            lo_[d] = lo;
            hi_[d] = hi;
        }
        const std::size_t n2 = detail::SepCmaCore::checked_mul(n_, n_);
        mean_u_.assign(n_, 0.5);
        old_mean_u_.assign(n_, 0.5);
        mean_.assign(n_, 0.0);
        best_u_.assign(n_, 0.5);
        ps_.assign(n_, 0.0);
        pc_.assign(n_, 0.0);
        diag_d_.assign(n_, 1.0);
        C_.assign(n2, 0.0);
        B_.assign(n2, 0.0);
        jacobi_a_.assign(n2, 0.0);
        for (std::size_t i = 0; i < n_; ++i) C_[i * n_ + i] = B_[i * n_ + i] = 1.0;

        weights_.resize(mu_);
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
        cc_ = (4.0 + mueff_ / dn) / (dn + 4.0 + 2.0 * mueff_ / dn);
        cs_ = (mueff_ + 2.0) / (dn + mueff_ + 5.0);
        c1_ = 2.0 / ((dn + 1.3) * (dn + 1.3) + mueff_);
        cmu_ = std::min(1.0 - c1_, 2.0 * (mueff_ - 2.0 + 1.0 / mueff_) / ((dn + 2.0) * (dn + 2.0) + mueff_));
        damps_ = 1.0 + 2.0 * std::max(0.0, std::sqrt((mueff_ - 1.0) / (dn + 1.0)) - 1.0) + cs_;
        chi_n_ = std::sqrt(dn) * (1.0 - 1.0 / (4.0 * dn) + 1.0 / (21.0 * dn * dn));
        // Hansen's lazy-update rule (purecma / CMA tutorial): refresh B, D once more than
        // lambda / ((c1 + cmu) * n * 10) evaluations have elapsed, i.e. at most every generation.
        eigen_period_ = std::max<std::size_t>(lambda_,
            static_cast<std::size_t>(std::ceil(double(lambda_) / ((c1_ + cmu_) * dn * 10.0))));

        samples_u_.resize(detail::SepCmaCore::checked_mul(lambda_, n_));
        cur_x_.resize(n_);
        y_mean_.resize(n_);
        cinv_y_.resize(n_);
        tmp_d_.resize(n_);
        fitness_.resize(lambda_);
        order_.resize(lambda_);
        best_.assign(n_, 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (!initialized_) {
            sigma_ = cfg_.initial_sigma;
            for (std::size_t d = 0; d < n_; ++d) mean_u_[d] = 0.25 + 0.5 * rng_.unit();
            sync_mean_world();
            initialized_ = true;
        }

        while (!budget.stopped() || evaluations == 0) {
            for (; gen_cursor_ < lambda_; ++gen_cursor_) {
                if (!(evaluations == 0 && gen_cursor_ == 0) && budget.stopped()) break;
                double* uk = samples_u_.data() + gen_cursor_ * n_;
                if (!cand_ready_) {
                    sample_point(uk, cur_x_.data());
                    cand_ready_ = true;
                }
                if (evaluations == 0 && gen_cursor_ == 0) (void)budget.evaluation_tick();
                else if (!budget.evaluation_tick()) break;
                cand_ready_ = false;
                const double sc = problem_.evaluate(View<const double>{cur_x_.data(), n_});
                if (!std::isfinite(sc)) throw std::domain_error("nonfinite CovCmaEs fitness");
                fitness_[gen_cursor_] = sc;
                ++evaluations;
                if (!has_best_ || better(sc, best_score_)) {
                    best_score_ = sc;
                    copy(View<const double>{cur_x_.data(), n_}, View<double>{best_.data(), n_});
                    copy(View<const double>{uk, n_}, View<double>{best_u_.data(), n_});
                    has_best_ = true;
                }
            }
            if (gen_cursor_ < lambda_) break;
            gen_cursor_ = 0;
            ++gen_;

            std::iota(order_.begin(), order_.end(), 0);
            std::sort(order_.begin(), order_.end(), [&](std::size_t a, std::size_t b) {
                return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
            });

            std::copy(mean_u_.begin(), mean_u_.end(), old_mean_u_.begin());
            std::fill(mean_u_.begin(), mean_u_.end(), 0.0);
            for (std::size_t r = 0; r < mu_; ++r) {
                const double w = weights_[r];
                const double* ur = samples_u_.data() + order_[r] * n_;
                for (std::size_t j = 0; j < n_; ++j) mean_u_[j] += w * ur[j];
            }
            for (std::size_t j = 0; j < n_; ++j) mean_u_[j] = clamp_box(mean_u_[j], 0.0, 1.0);

            const double inv_sig = 1.0 / std::max(MIN_ACTIVE_SIGMA, sigma_);
            for (std::size_t j = 0; j < n_; ++j) y_mean_[j] = (mean_u_[j] - old_mean_u_[j]) * inv_sig;

            for (std::size_t c = 0; c < n_; ++c) {
                double s = 0.0;
                for (std::size_t r = 0; r < n_; ++r) s += B_[r * n_ + c] * y_mean_[r];
                tmp_d_[c] = s / std::max(1e-18, diag_d_[c]);
            }
            for (std::size_t r = 0; r < n_; ++r) {
                const double* Br = B_.data() + r * n_;
                double s = 0.0;
                for (std::size_t c = 0; c < n_; ++c) s += Br[c] * tmp_d_[c];
                cinv_y_[r] = s;
            }

            const double cs_fac = std::sqrt(cs_ * (2.0 - cs_) * mueff_);
            double ps_norm2 = 0.0;
            bool state_ok = std::isfinite(sigma_) && sigma_ >= MIN_ACTIVE_SIGMA;
            for (std::size_t j = 0; j < n_ && state_ok; ++j) {
                ps_[j] = (1.0 - cs_) * ps_[j] + cs_fac * cinv_y_[j];
                if (!std::isfinite(ps_[j])) { state_ok = false; break; }
                ps_norm2 += ps_[j] * ps_[j];
            }
            if (!state_ok || !std::isfinite(ps_norm2)) {
                reset_isotropic();
                continue;
            }

            const double ps_norm = std::sqrt(ps_norm2);
            const double hsig = (ps_norm < (1.4 + 2.0 / (double(n_) + 1.0)) * chi_n_ *
                                           std::sqrt(1.0 - std::pow(1.0 - cs_, 2.0 * double(gen_))))
                ? 1.0 : 0.0;
            const double cc_fac = hsig * std::sqrt(cc_ * (2.0 - cc_) * mueff_);
            for (std::size_t j = 0; j < n_; ++j) pc_[j] = (1.0 - cc_) * pc_[j] + cc_fac * y_mean_[j];

            const double old_cov_w = 1.0 - c1_ - cmu_ + (1.0 - hsig) * c1_ * cc_ * (2.0 - cc_);
            for (std::size_t i = 0; i < n_; ++i) {
                double* Ci = C_.data() + i * n_;
                for (std::size_t j = 0; j <= i; ++j) Ci[j] = old_cov_w * Ci[j] + c1_ * pc_[i] * pc_[j];
            }
            for (std::size_t r = 0; r < mu_; ++r) {
                const double* ur = samples_u_.data() + order_[r] * n_;
                const double wr = cmu_ * weights_[r];
                for (std::size_t i = 0; i < n_; ++i) tmp_d_[i] = (ur[i] - old_mean_u_[i]) * inv_sig;
                for (std::size_t i = 0; i < n_; ++i) {
                    double* Ci = C_.data() + i * n_;
                    for (std::size_t j = 0; j <= i; ++j) Ci[j] += wr * tmp_d_[i] * tmp_d_[j];
                }
            }
            for (std::size_t i = 0; i < n_; ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    if (!std::isfinite(C_[i * n_ + j])) state_ok = false;
                    C_[j * n_ + i] = C_[i * n_ + j];
                }
                if (!std::isfinite(C_[i * n_ + i])) state_ok = false;
            }

            const double exponent = clamp_box((cs_ / damps_) * (ps_norm / chi_n_ - 1.0), -2.0, 2.0);
            sigma_ *= std::exp(exponent);
            const double max_sigma = std::max(1.0, 4.0 * cfg_.initial_sigma);
            if (!state_ok || !std::isfinite(sigma_) || sigma_ < MIN_ACTIVE_SIGMA || sigma_ > max_sigma) {
                reset_isotropic();
                continue;
            }
            if (evaluations - last_eigen_eval_ >= eigen_period_) {
                jacobi_eigen();
                last_eigen_eval_ = evaluations;
            }
            sync_mean_world();
        }
    }

    bool has_best() const noexcept { return has_best_; }
    std::uint64_t generations() const noexcept { return gen_; }
    std::uint64_t eigen_updates() const noexcept { return eigen_updates_; }
    std::size_t lambda() const noexcept { return lambda_; }
    double sigma() const noexcept { return sigma_; }
    View<const double> mean() const noexcept { return {mean_.data(), n_}; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

struct PowellConfig {
    double initial_step = 0.02; // Initial line-search step in unit-normalized [0, 1]^n coordinates
    double tol = 1e-13;         // Relative per-cycle improvement threshold before step contraction
    std::size_t max_cycles = 45;
};

// Scale-invariant derivative-free Powell conjugate-direction local polisher in unit-normalized [0, 1]^n coordinates.
// Supports arbitrary finite box bounds lo <= hi (including fixed coordinates lo == hi and huge spans near DBL_MAX).
// Can run standalone or warm-started from LShade/SepCmaEs/CovCmaEs via seed_from(). Zero heap allocations inside run().
// Resumable: splitting a work budget across several run() calls yields a bit-identical trajectory to a single run().
// A line search interrupted by the budget commits nothing; the next run() replays it from a bounded memo of the
// evaluations already paid for (no re-evaluation, no extra budget). One polishing round lasts at most
// `max_cycles` cycles (or until the step underflows); converged() then reports true and run() returns immediately.
// Call seed_from() (e.g. seed_from(best(), best_score())) to start a new round.
template<class ContinuousProblem, Objective Direction = Objective::minimize> class PowellPolisher {
    static constexpr std::size_t MAX_DIM = 2048;

    ContinuousProblem& problem_;
    PowellConfig cfg_;
    std::size_t n_ = 0;
    std::vector<double> lo_, hi_, u_, u0_, cand_x_, new_dir_, dirs_, best_;
    double cur_obj_ = std::numeric_limits<double>::infinity();
    double best_score_;
    bool has_best_ = false, need_init_eval_ = true;

    // Persistent round state (resumability across run() calls).
    enum class Phase : unsigned char { cycle_start, directions, new_direction, cycle_end, done };
    Phase phase_ = Phase::cycle_start;
    std::size_t cycle_ = 0, dir_i_ = 0, biggest_idx_ = 0;
    double step_ = 0.0, f0_ = 0.0, biggest_drop_ = 0.0;
    // Replay memo of the evaluations of the current (possibly interrupted) line search. A line search performs at
    // most 1 + 1 + 6 + 1 = 9 evaluations, so the memo is fixed-size and never allocates.
    static constexpr std::size_t MEMO_CAP = 16;
    double memo_alpha_[MEMO_CAP] = {};
    double memo_raw_[MEMO_CAP] = {};
    std::size_t memo_n_ = 0, memo_pos_ = 0;

    void reset_round() noexcept {
        phase_ = Phase::cycle_start;
        cycle_ = 0;
        dir_i_ = 0;
        biggest_idx_ = n_;
        step_ = cfg_.initial_step;
        f0_ = 0.0;
        biggest_drop_ = 0.0;
        memo_n_ = memo_pos_ = 0;
    }

    static double to_min_obj(double raw) noexcept {
        if constexpr (Direction == Objective::minimize) return raw;
        else return -raw;
    }
    static bool better(double a, double b) noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static double world_to_unit(double x, double lo, double hi) noexcept {
        if (!(lo < hi)) return 0.0;
        const double xc = clamp_box(x, lo, hi);
        const double span = hi - lo;
        if (std::isfinite(span)) return clamp_box((xc - lo) / span, 0.0, 1.0);
        return clamp_box((0.5 * xc - 0.5 * lo) / (0.5 * hi - 0.5 * lo), 0.0, 1.0);
    }
    static bool try_parabola(double x1, double y1, double x2, double y2, double x3, double y3, double& xp) noexcept {
        const double num = (x2 - x1) * (x2 - x1) * (y2 - y3) - (x2 - x3) * (x2 - x3) * (y2 - y1);
        const double den = 2.0 * ((x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1));
        if (!std::isfinite(num) || !std::isfinite(den) || std::abs(den) <= 1e-18) return false;
        xp = x2 - num / den;
        return std::isfinite(xp) && xp >= std::min(x1, x3) && xp <= std::max(x1, x3);
    }

    void reset_directions() noexcept {
        std::fill(dirs_.begin(), dirs_.end(), 0.0);
        for (std::size_t j = 0; j < n_; ++j) {
            if (lo_[j] < hi_[j]) dirs_[j * n_ + j] = 1.0;
        }
    }

    bool eval_alpha(const double* dir, double alpha, Budget& budget, double& f_min_out) {
        if (memo_pos_ < memo_n_) { // Replay of an interrupted line search: already evaluated & budgeted.
            if (memo_alpha_[memo_pos_] != alpha) throw std::logic_error("PowellPolisher replay diverged");
            f_min_out = to_min_obj(memo_raw_[memo_pos_++]);
            return true;
        }
        if (evaluations > 0 && !budget.evaluation_tick()) return false;
        if (evaluations == 0) (void)budget.evaluation_tick();
        for (std::size_t j = 0; j < n_; ++j) {
            const double uj = clamp_box(u_[j] + alpha * dir[j], 0.0, 1.0);
            cand_x_[j] = safe_lerp(lo_[j], hi_[j], uj);
        }
        const double raw = problem_.evaluate(View<const double>{cand_x_.data(), n_});
        if (!std::isfinite(raw)) throw std::domain_error("nonfinite PowellPolisher fitness");
        ++evaluations;
        if (!has_best_ || better(raw, best_score_)) {
            best_score_ = raw;
            copy(View<const double>{cand_x_.data(), n_}, View<double>{best_.data(), n_});
            has_best_ = true;
        }
        if (memo_n_ >= MEMO_CAP) throw std::logic_error("PowellPolisher line-search memo overflow");
        memo_alpha_[memo_n_] = alpha;
        memo_raw_[memo_n_] = raw;
        memo_pos_ = ++memo_n_;
        f_min_out = to_min_obj(raw);
        return true;
    }

    // Returns false iff the budget interrupted the line search; nothing is committed then, and the next attempt
    // (same u_, dir, step) replays the memoized evaluations, so the outcome is independent of budget splitting.
    bool line_search(const double* dir, double step_init, Budget& budget) {
        memo_pos_ = 0;
        const bool done = line_search_impl(dir, step_init, budget);
        if (done) memo_n_ = memo_pos_ = 0;
        return done;
    }

    bool line_search_impl(const double* dir, double step_init, Budget& budget) {
        double fa = cur_obj_, b = step_init, fb = 0.0;
        if (!eval_alpha(dir, b, budget, fb)) return false;
        if (fb >= fa) {
            double fb2 = 0.0;
            if (!eval_alpha(dir, -step_init, budget, fb2)) return false;
            if (fb2 < fa) {
                b = -step_init;
                fb = fb2;
            } else {
                double ap = 0.0, fp = 0.0;
                if (try_parabola(-step_init, fb2, 0.0, fa, step_init, fb, ap)) {
                    if (!eval_alpha(dir, ap, budget, fp)) return false;
                    if (fp < fa) {
                        for (std::size_t j = 0; j < n_; ++j) u_[j] = clamp_box(u_[j] + ap * dir[j], 0.0, 1.0);
                        cur_obj_ = fp;
                    }
                }
                return true;
            }
        }
        double prev_a = 0.0, prev_fa = fa, cur_b = b, cur_fb = fb, step = b;
        for (int k = 0; k < 6; ++k) {
            step *= 1.8;
            const double nxt = cur_b + step;
            double fnxt = 0.0;
            if (!eval_alpha(dir, nxt, budget, fnxt)) return false;
            if (fnxt < cur_fb) {
                prev_a = cur_b; prev_fa = cur_fb;
                cur_b = nxt; cur_fb = fnxt;
            } else {
                double xp = 0.0, fp = 0.0;
                if (try_parabola(prev_a, prev_fa, cur_b, cur_fb, nxt, fnxt, xp)) {
                    if (!eval_alpha(dir, xp, budget, fp)) return false;
                    if (fp < cur_fb) {
                        cur_b = xp; cur_fb = fp;
                    }
                }
                break;
            }
        }
        for (std::size_t j = 0; j < n_; ++j) u_[j] = clamp_box(u_[j] + cur_b * dir[j], 0.0, 1.0);
        cur_obj_ = cur_fb;
        return true;
    }

public:
    std::uint64_t evaluations = 0;

    PowellPolisher(ContinuousProblem& problem, PowellConfig cfg = {}) :
        problem_(problem), cfg_(cfg), n_(problem.size()) {
        if (!n_ || n_ > MAX_DIM || !std::isfinite(cfg_.initial_step) || cfg_.initial_step <= 0.0 ||
            cfg_.initial_step > 1.0 || !std::isfinite(cfg_.tol) || cfg_.tol < 0.0 || cfg_.max_cycles < 1)
            throw std::invalid_argument("invalid PowellPolisher configuration");
        lo_.resize(n_);
        hi_.resize(n_);
        for (std::size_t d = 0; d < n_; ++d) {
            const double lo = problem_.lower(d), hi = problem_.upper(d);
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi)
                throw std::invalid_argument("invalid PowellPolisher variable bounds");
            lo_[d] = lo;
            hi_[d] = hi;
        }
        u_.assign(n_, 0.5);
        u0_.assign(n_, 0.5);
        cand_x_.assign(n_, 0.0);
        new_dir_.assign(n_, 0.0);
        dirs_.assign(detail::SepCmaCore::checked_mul(n_, n_), 0.0);
        best_.assign(n_, 0.0);
        best_score_ = (Direction == Objective::minimize) ? std::numeric_limits<double>::infinity()
                                                         : -std::numeric_limits<double>::infinity();
        reset_directions();
        reset_round();
    }

    // Warm-start from an existing point (and optional already-verified objective score). Zero allocation.
    void seed_from(View<const double> x) {
        if (x.size != n_) throw std::invalid_argument("PowellPolisher::seed_from dimension mismatch");
        for (std::size_t d = 0; d < n_; ++d) u_[d] = world_to_unit(x[d], lo_[d], hi_[d]);
        reset_directions();
        reset_round();
        need_init_eval_ = true;
    }
    // `known_score` must be the objective value at `x`. If `x` lies outside the box, it is clamped and the score is
    // not trusted: the clamped point is re-evaluated on the next run() instead.
    void seed_from(View<const double> x, double known_score) {
        if (x.size != n_ || !std::isfinite(known_score))
            throw std::invalid_argument("PowellPolisher::seed_from invalid point or nonfinite score");
        bool inside = true;
        for (std::size_t d = 0; d < n_; ++d) {
            u_[d] = world_to_unit(x[d], lo_[d], hi_[d]);
            cand_x_[d] = clamp_box(x[d], lo_[d], hi_[d]);
            if (!(cand_x_[d] == x[d])) inside = false;
        }
        reset_directions();
        reset_round();
        if (!inside) {
            need_init_eval_ = true;
            return;
        }
        cur_obj_ = to_min_obj(known_score);
        if (!has_best_ || better(known_score, best_score_)) {
            best_score_ = known_score;
            copy(View<const double>{cand_x_.data(), n_}, View<double>{best_.data(), n_});
            has_best_ = true;
        }
        need_init_eval_ = false;
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (need_init_eval_) {
            double f0 = 0.0;
            memo_n_ = memo_pos_ = 0;
            if (!eval_alpha(dirs_.data(), 0.0, budget, f0)) return;
            memo_n_ = memo_pos_ = 0;
            cur_obj_ = f0;
            need_init_eval_ = false;
        }
        while (phase_ != Phase::done) {
            if (budget.stopped()) return;
            switch (phase_) {
            case Phase::cycle_start:
                if (cycle_ >= cfg_.max_cycles) {
                    phase_ = Phase::done;
                    break;
                }
                std::copy(u_.begin(), u_.end(), u0_.begin());
                f0_ = cur_obj_;
                biggest_drop_ = 0.0;
                biggest_idx_ = n_;
                dir_i_ = 0;
                phase_ = Phase::directions;
                break;
            case Phase::directions: {
                if (dir_i_ >= n_) {
                    phase_ = Phase::new_direction;
                    break;
                }
                const double* dir_i = dirs_.data() + dir_i_ * n_;
                double norm2 = 0.0;
                for (std::size_t j = 0; j < n_; ++j) norm2 += dir_i[j] * dir_i[j];
                if (norm2 >= 1e-24) {
                    const double f_before = cur_obj_;
                    if (!line_search(dir_i, step_, budget)) return; // interrupted: replayed by the next run()
                    if (f_before - cur_obj_ > biggest_drop_) {
                        biggest_drop_ = f_before - cur_obj_;
                        biggest_idx_ = dir_i_;
                    }
                }
                ++dir_i_;
                break;
            }
            case Phase::new_direction: {
                double norm2 = 0.0;
                for (std::size_t j = 0; j < n_; ++j) {
                    new_dir_[j] = u_[j] - u0_[j];
                    norm2 += new_dir_[j] * new_dir_[j];
                }
                const double norm = std::sqrt(norm2);
                if (norm > 1e-13 && biggest_idx_ < n_) {
                    for (std::size_t j = 0; j < n_; ++j) new_dir_[j] /= norm;
                    if (!line_search(new_dir_.data(), norm, budget)) return; // interrupted: replayed by the next run()
                    std::copy(new_dir_.begin(), new_dir_.end(), dirs_.data() + biggest_idx_ * n_);
                }
                phase_ = Phase::cycle_end;
                break;
            }
            case Phase::cycle_end:
                if (f0_ - cur_obj_ < cfg_.tol * (1.0 + std::abs(f0_))) {
                    step_ *= 0.25;
                    if (step_ < 1e-12) {
                        phase_ = Phase::done;
                        break;
                    }
                }
                ++cycle_;
                phase_ = Phase::cycle_start;
                break;
            case Phase::done:
                break;
            }
        }
    }

    // True once the current polishing round has finished (max_cycles reached or step underflow).
    bool converged() const noexcept { return phase_ == Phase::done; }
    bool has_best() const noexcept { return has_best_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};

} // namespace ga::real
