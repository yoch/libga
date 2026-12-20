#pragma once
#include "ga/surrogate.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ga::constrained {

// Feasible-first Deb comparison metrics for inequality-constrained problems with convention:
//   g_k(x) <= 0.0  <==>  constraint k satisfied (feasible).
// All K constraint values must be finite; NaN or Inf throws std::domain_error.
// Total violation is ALSO stored in canonical overflow-free (viol_mant in [0.5, 1.0), viol_exp)
// form representing exact sum_{g_k > 0} g_k = viol_mant * 2^viol_exp so deb_better() guarantees
// a true strict weak ordering even when raw sums overflow binary64 (e.g. 1024 * DBL_MAX).
struct FeasibleMetrics {
    double obj = 0.0;
    double max_viol = 0.0;
    double sum_viol = 0.0;
    double viol_mant = 0.0;
    int viol_exp = 0;
    bool feasible = true;
};

inline FeasibleMetrics compute_metrics(double obj, View<const double> g) {
    if (!std::isfinite(obj)) throw std::domain_error("nonfinite constrained objective");
    double max_v = 0.0;
    double sum_v = 0.0;
    for (std::size_t k = 0; k < g.size; ++k) {
        const double gk = g[k];
        if (!std::isfinite(gk)) throw std::domain_error("nonfinite constraint value");
        if (gk > 0.0) {
            if (gk > max_v) max_v = gk;
            sum_v += gk;
        }
    }
    if (max_v <= 0.0) {
        return FeasibleMetrics{obj, 0.0, 0.0, 0.0, 0, true};
    }
    double norm_sum = 0.0;
    for (std::size_t k = 0; k < g.size; ++k) {
        if (g[k] > 0.0) norm_sum += g[k] / max_v;
    }
    int em = 0, en = 0;
    const double mm = std::frexp(max_v, &em);
    const double mant = std::frexp(mm * norm_sum, &en);
    return FeasibleMetrics{obj, max_v, sum_v, mant, em + en, false};
}

// Deb's strict feasibility rule (guaranteed strict weak ordering across the full binary64 range):
//   1) Feasible strictly beats infeasible.
//   2) Between two feasible solutions: better objective wins.
//   3) Between two infeasible solutions: lexicographic on (viol_exp, viol_mant, max_viol, objective).
template<Objective Direction = Objective::minimize>
inline bool deb_better(FeasibleMetrics const& a, FeasibleMetrics const& b) noexcept {
    if (a.feasible != b.feasible) return a.feasible;
    auto obj_better = [](double x, double y) noexcept {
        if constexpr (Direction == Objective::minimize) return x < y;
        else return x > y;
    };
    if (a.feasible) return obj_better(a.obj, b.obj);
    if (a.viol_exp != b.viol_exp) return a.viol_exp < b.viol_exp;
    if (a.viol_mant != b.viol_mant) return a.viol_mant < b.viol_mant;
    if (a.max_viol != b.max_viol) return a.max_viol < b.max_viol;
    return obj_better(a.obj, b.obj);
}

template<Objective Direction = Objective::minimize>
inline bool deb_equal(FeasibleMetrics const& a, FeasibleMetrics const& b) noexcept {
    return !deb_better<Direction>(a, b) && !deb_better<Direction>(b, a);
}

// Overflow-safe positive improvement magnitude for L-SHADE Lehmer weights when trial beats parent.
inline double deb_improvement_gain(FeasibleMetrics const& trial, FeasibleMetrics const& parent) noexcept {
    if (trial.feasible && parent.feasible) {
        const double d = std::abs(trial.obj - parent.obj);
        if (std::isfinite(d)) return d;
        return std::abs(0.5 * trial.obj - 0.5 * parent.obj);
    }
    if (trial.feasible && !parent.feasible) {
        if (std::isfinite(parent.sum_viol)) return parent.sum_viol;
        return std::ldexp(parent.viol_mant, std::min(parent.viol_exp, 1000));
    }
    if (std::isfinite(parent.sum_viol) && std::isfinite(trial.sum_viol)) {
        return std::max(0.0, parent.sum_viol - trial.sum_viol);
    }
    const int de = trial.viol_exp - parent.viol_exp;
    const double scaled_trial = (de < -60) ? 0.0 : std::ldexp(trial.viol_mant, de);
    const double mant_diff = std::max(0.0, parent.viol_mant - scaled_trial);
    if (mant_diff > 0.0) return std::ldexp(mant_diff, std::min(parent.viol_exp, 1000));
    return std::max(0.0, parent.max_viol - trial.max_viol);
}

struct ConstrainedLShadeConfig {
    real::LShadeConfig base{};
};

// Constrained L-SHADE using Deb's feasibility rule (zero hot-loop allocations, cooperative evaluation_tick()
// immediately before evaluate_constrained(), NaN pre-fill partial-output rejection, resumable chunk-invariant
// when cfg.base.lpsr_evaluations > 0).
// ConstrainedProblem concept:
//   - size() const noexcept              (dimension n >= 1)
//   - num_constraints() const noexcept   (number of inequalities K >= 1, feasible iff g_k(x) <= 0)
//   - lower(size_t d) const noexcept, upper(size_t d) const noexcept
//   - double evaluate_constrained(View<const double> x, View<double> g_out)
template<class ConstrainedProblem, Objective Direction = Objective::minimize> class ConstrainedLShade {
    ConstrainedProblem& problem_;
    ConstrainedLShadeConfig cfg_;
    Random rng_;
    std::size_t n_, k_cons_, max_pop_, cur_pop_, initialized_ = 0, max_arch_, cur_max_arch_, cur_arch_ = 0, mem_idx_ = 0;
    std::size_t gen_cursor_ = 0, gen_n_succ_ = 0;
    bool gen_sorted_ = false, lpsr_started_ = false, has_best_ = false, has_feasible_ = false;
    bool init_cand_ready_ = false, trial_ready_ = false;
    double pending_f_ = 0.5, pending_cr_ = 0.8;

    std::vector<double> pop_, next_pop_, archive_, trial_, g_buf_, best_, best_g_;
    std::vector<FeasibleMetrics> metrics_, next_metrics_;
    std::vector<double> mem_f_, mem_cr_, s_f_, s_cr_, weights_;
    std::vector<std::size_t> order_;
    FeasibleMetrics best_m_{};

    static constexpr std::size_t max_safe_pop_ = std::size_t(1) << 30;

    static std::size_t checked_mul(std::size_t a, std::size_t b) {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::invalid_argument("ConstrainedLShade buffer size overflow");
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
            throw std::invalid_argument("ConstrainedLShade archive size overflow");
        return safe_round_size(raw, max_safe_pop_);
    }
    static std::size_t validate_config(ConstrainedProblem const& problem, ConstrainedLShadeConfig const& cfg) {
        const std::size_t dim = problem.size();
        const std::size_t kc = problem.num_constraints();
        if (!dim || dim > max_safe_pop_ / 8 || !kc || kc > 1024)
            throw std::invalid_argument("ConstrainedLShade requires n >= 1 and 1 <= num_constraints <= 1024");
        const std::size_t mp = cfg.base.init_pop ? cfg.base.init_pop : std::max<std::size_t>(18, 8 * dim);
        if (mp < 4 || mp > max_safe_pop_ || cfg.base.min_pop < 4 || cfg.base.history_size < 1 ||
            !std::isfinite(cfg.base.archive_rate) || cfg.base.archive_rate < 0.0 || cfg.base.archive_rate > 100.0 ||
            !std::isfinite(cfg.base.p_best_rate) || cfg.base.p_best_rate <= 0.0 || cfg.base.p_best_rate > 1.0)
            throw std::invalid_argument("ConstrainedLShade invalid configuration");
        for (std::size_t d = 0; d < dim; ++d) {
            const double lo = problem.lower(d), hi = problem.upper(d);
            if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi)
                throw std::invalid_argument("ConstrainedLShade requires finite bounds lo <= hi");
        }
        return mp;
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
    FeasibleMetrics eval_point(View<const double> x) {
        std::fill(g_buf_.begin(), g_buf_.end(), std::numeric_limits<double>::quiet_NaN());
        const double sc = problem_.evaluate_constrained(x, {g_buf_.data(), k_cons_});
        return compute_metrics(sc, {g_buf_.data(), k_cons_});
    }
    void maybe_update_best(View<const double> x, FeasibleMetrics const& m) noexcept {
        if (m.feasible) {
            ++feasible_evaluations;
            has_feasible_ = true;
        }
        if (!has_best_ || deb_better<Direction>(m, best_m_)) {
            best_m_ = m;
            copy(x, {best_.data(), n_});
            copy(View<const double>{g_buf_.data(), k_cons_}, {best_g_.data(), k_cons_});
            has_best_ = true;
        }
    }

public:
    std::uint64_t evaluations = 0;
    std::uint64_t feasible_evaluations = 0;

    ConstrainedLShade(ConstrainedProblem& problem, std::uint64_t seed, ConstrainedLShadeConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        n_(problem.size()), k_cons_(problem.num_constraints()),
        max_pop_(validate_config(problem, cfg)), cur_pop_(max_pop_),
        max_arch_(compute_arch_size(max_pop_, cfg.base.archive_rate)), cur_max_arch_(max_arch_),
        pop_(checked_mul(max_pop_, n_)), next_pop_(checked_mul(max_pop_, n_)),
        archive_(checked_mul(std::max<std::size_t>(1, max_arch_), n_)),
        trial_(n_), g_buf_(k_cons_, 0.0), best_(n_, 0.0), best_g_(k_cons_, 0.0),
        metrics_(max_pop_), next_metrics_(max_pop_),
        mem_f_(cfg.base.history_size, 0.5), mem_cr_(cfg.base.history_size, 0.8),
        s_f_(max_pop_), s_cr_(max_pop_), weights_(max_pop_), order_(max_pop_) {}

    void run(Budget& budget) {
        budget.reset_poll();
        const std::size_t min_p = std::min(max_pop_, std::max<std::size_t>(4, cfg_.base.min_pop));

        for (std::size_t i = initialized_; i < max_pop_; ++i) {
            if (i > 0 && budget.stopped()) break;
            auto xi = indiv(pop_, i);
            if (!init_cand_ready_) {
                for (std::size_t d = 0; d < n_; ++d) {
                    xi[d] = real::safe_lerp(problem_.lower(d), problem_.upper(d), rng_.unit());
                }
                init_cand_ready_ = true;
            }
            if (i > 0 && !budget.evaluation_tick()) break;
            if (i == 0) (void)budget.evaluation_tick();
            init_cand_ready_ = false;
            const FeasibleMetrics m = eval_point(readonly(xi));
            metrics_[i] = m;
            ++evaluations;
            ++initialized_;
            maybe_update_best(readonly(xi), m);
        }
        if (!lpsr_started_) cur_pop_ = initialized_;
        if (cur_pop_ < 4) return;

        while (!budget.stopped()) {
            if (!gen_sorted_) {
                std::iota(order_.begin(), order_.begin() + cur_pop_, 0);
                std::sort(order_.begin(), order_.begin() + cur_pop_, [&](std::size_t a, std::size_t b) {
                    if (deb_equal<Direction>(metrics_[a], metrics_[b])) return a < b;
                    return deb_better<Direction>(metrics_[a], metrics_[b]);
                });
                gen_sorted_ = true;
                gen_cursor_ = 0;
                gen_n_succ_ = 0;
            }
            const std::size_t p_top = std::max<std::size_t>(2,
                std::min(cur_pop_, safe_round_size(cfg_.base.p_best_rate * double(cur_pop_), cur_pop_)));

            for (; gen_cursor_ < cur_pop_; ++gen_cursor_) {
                if (budget.stopped()) break;
                const std::size_t i = gen_cursor_;
                const auto xi = indiv(pop_, i);
                if (!trial_ready_) {
                    const std::size_t r_mem = rng_.index(mem_f_.size());
                    const double mu_f = mem_f_[r_mem], mu_cr = mem_cr_[r_mem];
                    double F = 0.0;
                    for (int tries = 0; tries < 64 && F <= 0.0; ++tries) F = rng_.cauchy(mu_f, 0.1);
                    if (F <= 0.0 || !std::isfinite(F)) F = real::clamp_box(mu_f, 0.05, 1.0);
                    if (F > 1.0) F = 1.0;
                    const double CR = (mu_cr < 0.0) ? 0.0 : real::clamp_box(mu_cr + 0.1 * rng_.normal(), 0.0, 1.0);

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
                            const double d1 = xp[d] - xi[d], d2 = x1[d] - x2[d];
                            if (std::isfinite(d1) && std::isfinite(d2)) {
                                v = xi[d] + F * d1 + F * d2;
                            } else {
                                const double sh = F * (0.5 * xp[d] - 0.5 * xi[d]) + F * (0.5 * x1[d] - 0.5 * x2[d]);
                                v = (xi[d] + sh) + sh;
                            }
                            if (v < lo) v = real::safe_midpoint(lo, xi[d]);
                            else if (v > hi) v = real::safe_midpoint(hi, xi[d]);
                            trial_[d] = real::clamp_box(v, lo, hi);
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
                const double F = pending_f_, CR = pending_cr_;

                const FeasibleMetrics mt = eval_point({trial_.data(), n_});
                ++evaluations;
                maybe_update_best({trial_.data(), n_}, mt);

                if (deb_better<Direction>(mt, metrics_[i])) {
                    copy(View<const double>{trial_.data(), n_}, indiv(next_pop_, i));
                    next_metrics_[i] = mt;
                    push_archive(xi);
                    weights_[gen_n_succ_] = deb_improvement_gain(mt, metrics_[i]);
                    s_f_[gen_n_succ_] = F;
                    s_cr_[gen_n_succ_] = CR;
                    ++gen_n_succ_;
                } else if (deb_equal<Direction>(mt, metrics_[i])) {
                    copy(View<const double>{trial_.data(), n_}, indiv(next_pop_, i));
                    next_metrics_[i] = mt;
                } else {
                    copy(readonly(xi), indiv(next_pop_, i));
                    next_metrics_[i] = metrics_[i];
                }
            }
            if (gen_cursor_ < cur_pop_) break;

            for (std::size_t i = 0; i < cur_pop_; ++i) {
                copy(readonly(indiv(next_pop_, i)), indiv(pop_, i));
                metrics_[i] = next_metrics_[i];
            }
            if (gen_n_succ_ > 0) {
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
                    if (s_cr_[k] > max_cr) max_cr = s_cr_[k];
                }
                if (sw > 0.0 && den_f > 0.0 && std::isfinite(num_f) && std::isfinite(den_f)) {
                    mem_f_[mem_idx_] = real::clamp_box(num_f / den_f, 0.05, 1.0);
                    mem_cr_[mem_idx_] = (max_cr == 0.0 || den_cr == 0.0 || !std::isfinite(num_cr))
                                        ? -1.0
                                        : real::clamp_box(num_cr / den_cr, 0.0, 1.0);
                    mem_idx_ = (mem_idx_ + 1) % mem_f_.size();
                }
            }
            gen_sorted_ = false;
            gen_cursor_ = 0;

            double progress = 0.0;
            if (cfg_.base.lpsr_evaluations > 0) {
                progress = std::min(1.0, double(evaluations) / double(cfg_.base.lpsr_evaluations));
            } else if (!budget.is_timed() && budget.limit() < std::numeric_limits<std::uint64_t>::max() && budget.limit() > 0) {
                progress = std::min(1.0, double(budget.work) / double(budget.limit()));
            }
            if (progress > 0.0 && cur_pop_ > min_p) {
                const double raw_pop = double(min_p) + (1.0 - progress) * double(max_pop_ - min_p);
                const std::size_t target = std::max(min_p, std::min(cur_pop_, safe_round_size(raw_pop, cur_pop_)));
                if (target < cur_pop_) {
                    std::iota(order_.begin(), order_.begin() + cur_pop_, 0);
                    std::sort(order_.begin(), order_.begin() + cur_pop_, [&](std::size_t a, std::size_t b) {
                        if (deb_equal<Direction>(metrics_[a], metrics_[b])) return a < b;
                        return deb_better<Direction>(metrics_[a], metrics_[b]);
                    });
                    for (std::size_t i = 0; i < target; ++i) {
                        copy(readonly(indiv(pop_, order_[i])), indiv(next_pop_, i));
                        next_metrics_[i] = metrics_[order_[i]];
                    }
                    for (std::size_t i = 0; i < target; ++i) {
                        copy(readonly(indiv(next_pop_, i)), indiv(pop_, i));
                        metrics_[i] = next_metrics_[i];
                    }
                    cur_pop_ = target;
                    lpsr_started_ = true;
                    shrink_archive(safe_round_size(std::max(0.0, cfg_.base.archive_rate) * double(cur_pop_), max_arch_));
                }
            }
        }
    }

    bool has_best() const noexcept { return has_best_; }
    bool has_feasible() const noexcept { return has_feasible_; }
    std::size_t population_size() const noexcept { return lpsr_started_ ? cur_pop_ : initialized_; }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_m_.obj; }
    double best_violation() const noexcept { return best_m_.sum_viol; }
    double best_max_violation() const noexcept { return best_m_.max_viol; }
    View<const double> best_constraints() const noexcept { return {best_g_.data(), k_cons_}; }
};

struct ConstrainedBayesOptConfig {
    std::size_t init_samples = 0;       // 0 => auto clamp(2 * dim + 4, 8, 40)
    std::size_t candidates_per_step = 256;
    std::size_t max_archive = 112;
    double init_trust_radius = 0.35;
    double min_trust_radius = 0.015;
    double max_trust_radius = 0.80;
    std::size_t refit_interval = 1;
    bool refit_on_improvement = true;
    bool use_bilog_constraints = true;    // true => scale-invariant bilog_standardized; false => plain standardized (ablation)
    std::size_t ard_refit_interval = 4;   // Hold ARD lengthscales up to K samples for O(M^2) incremental Cholesky appends
    bool mixed_plateau_weighting = true;  // true => weight plateau sd by non-plateau log-PoF; false => pure plateau sd (E01 ablation)
    bool learn_hyperparameters = false;   // Opt-in profile-LML tuning of the objective GP (see BayesOptConfig, V9.0)
};

// Constrained Trust-Region Bayesian Optimizer (SCBO / Gardner-style Constrained EI with Rank-Warped Objective GP
// + K independent Standardized/Bilog Constraint GPs).
// - Models joint feasibility via sum_k log_prob_leq_k(x, 0) under the standard independent-constraint-posterior
//   assumption (B04). Individual constraint GPs use scale-invariant bilog_standardized by default (preserving
//   log_prob_leq under positive constraint rescaling), while Deb incumbent ranking during infeasible phases
//   compares canonical raw violation sums (B03).
// - Constant-plateau escape (A06, R2-C01): when !has_feasible_ and any constraint GP observes a flat infeasible plateau
//   (is_constant_snapshot() && log_prob_leq(0) < 0), switches candidate generation to global space-filling and scores
//   candidates by pure sum_k sd_k(x) if all constraints are saturated, or by log(max(sum_plateau_sd, 1e-12)) +
//   sum_{j non-plateau} log_prob_leq_j(x, 0) when informative non-saturated constraints also exist (avoiding strongly
//   infeasible regions of informative constraints while escaping saturated plateaus).
// - Zero hot-loop allocations; per-GP full-phase interruptible refits (each individual GP snapshot is preserved or
//   cleanly invalidated independently on cancellation — not a cross-GP atomic transaction, so mixed snapshot ages may
//   exist temporarily until all GPs refit, R2-C03); evaluation_tick() immediately before evaluation; intermediate
//   multi-constraint screening checkpoints for K >= 8 (B07); NaN pre-fill partial-output rejection.
template<class ConstrainedProblem, Objective Direction = Objective::minimize> class ConstrainedBayesOpt {
    ConstrainedProblem& problem_;
    ConstrainedBayesOptConfig cfg_;
    Random rng_;
    std::size_t n_, k_cons_, init_n_, init_done_ = 0;
    surrogate::RankGpModel gp_obj_;
    surrogate::RankGpModel::BlockScratch block_q_;
    std::vector<surrogate::RankGpModel> gp_cons_;
    std::vector<double> cand_, cand_tile_, mu_tile_, var_tile_, acc_primary_, acc_info_, win_cand_, best_, g_buf_, best_g_;
    std::vector<std::uint8_t> plateau_cons_;
    std::vector<std::size_t> lhs_perm_;
    std::vector<double> lhs_grid_;
    FeasibleMetrics best_m_{};
    double tr_radius_ = 0.35;
    std::size_t succ_streak_ = 0, fail_streak_ = 0;
    bool lhs_built_ = false, has_best_ = false, has_feasible_ = false;
    bool improved_since_fit_ = false, fallback_next_step_ = false;

    static double orient(double sc) noexcept {
        if constexpr (Direction == Objective::minimize) return sc;
        else return -sc;
    }

    FeasibleMetrics eval_point(View<const double> x) {
        std::fill(g_buf_.begin(), g_buf_.end(), std::numeric_limits<double>::quiet_NaN());
        const double sc = problem_.evaluate_constrained(x, {g_buf_.data(), k_cons_});
        return compute_metrics(sc, {g_buf_.data(), k_cons_});
    }

    bool all_cons_ready() const noexcept {
        for (auto const& gp : gp_cons_) {
            if (!gp.ready()) return false;
        }
        return true;
    }

    bool any_cons_stale() const noexcept {
        for (auto const& gp : gp_cons_) {
            if (!gp.ready() || gp.samples_since_fit() >= cfg_.refit_interval) return true;
        }
        return false;
    }

public:
    std::uint64_t evaluations = 0;
    std::uint64_t feasible_evaluations = 0;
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

    ConstrainedBayesOpt(ConstrainedProblem& problem, std::uint64_t seed, ConstrainedBayesOptConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        n_(problem.size()), k_cons_(problem.num_constraints()),
        init_n_(cfg.init_samples ? cfg.init_samples
                                 : std::min<std::size_t>(40, std::max<std::size_t>(8, 2 * std::min<std::size_t>(problem.size(), 20) + 4))),
        gp_obj_(std::max<std::size_t>(1, problem.size()),
                surrogate::SurrogateConfig{cfg.max_archive, surrogate::TargetTransform::rank_normal, 1.0, 1e-5, true, cfg.ard_refit_interval, cfg.learn_hyperparameters}),
        block_q_(gp_obj_.make_block_scratch()),
        tr_radius_(cfg.init_trust_radius) {
        if (!n_ || !k_cons_ || k_cons_ > 64 || init_n_ > (std::size_t(1) << 24) || cfg.candidates_per_step < 8 ||
            cfg.refit_interval < 1 || cfg.ard_refit_interval < 1 || !std::isfinite(cfg.min_trust_radius) ||
            !std::isfinite(cfg.init_trust_radius) || !std::isfinite(cfg.max_trust_radius) ||
            !(cfg.min_trust_radius > 0.0 && cfg.min_trust_radius <= cfg.init_trust_radius && cfg.init_trust_radius <= cfg.max_trust_radius))
            throw std::invalid_argument("ConstrainedBayesOpt invalid configuration (requires n>=1, 1<=K<=64)");
        surrogate::detail::validate_box_bounds(problem_, n_);
        gp_cons_.reserve(k_cons_);
        const auto c_tr = cfg.use_bilog_constraints
            ? surrogate::TargetTransform::bilog_standardized
            : surrogate::TargetTransform::standardized;
        for (std::size_t k = 0; k < k_cons_; ++k) {
            gp_cons_.emplace_back(n_, surrogate::SurrogateConfig{cfg.max_archive, c_tr, 1.0, 1e-5, true, cfg.ard_refit_interval, false});
        }
        cand_.assign(n_, 0.0);
        cand_tile_.assign(surrogate::detail::checked_mul(surrogate::RankGpModel::block_width, n_), 0.0);
        mu_tile_.assign(surrogate::RankGpModel::block_width, 0.0);
        var_tile_.assign(surrogate::RankGpModel::block_width, 1.0);
        acc_primary_.assign(surrogate::RankGpModel::block_width, 0.0);
        acc_info_.assign(surrogate::RankGpModel::block_width, 0.0);
        win_cand_.assign(n_, 0.0);
        best_.assign(n_, 0.0);
        g_buf_.assign(k_cons_, 0.0);
        best_g_.assign(k_cons_, 0.0);
        plateau_cons_.assign(k_cons_, 0);
        lhs_perm_.assign(init_n_, 0);
        lhs_grid_.assign(surrogate::detail::checked_mul(init_n_, n_), 0.0);
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (!lhs_built_) {
            gp_obj_.reset(problem_);
            for (auto& gpc : gp_cons_) gpc.reset(problem_);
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

        while (init_done_ < init_n_) {
            View<const double> xi{lhs_grid_.data() + init_done_ * n_, n_};
            if (init_done_ > 0 && !budget.evaluation_tick()) return;
            if (init_done_ == 0) (void)budget.evaluation_tick();
            const FeasibleMetrics m = eval_point(xi);
            ++evaluations;
            ++init_done_;
            gp_obj_.add_sample(xi, orient(m.obj));
            for (std::size_t k = 0; k < k_cons_; ++k) gp_cons_[k].add_sample(xi, g_buf_[k]);
            if (m.feasible) {
                ++feasible_evaluations;
                has_feasible_ = true;
            }
            if (!has_best_ || deb_better<Direction>(m, best_m_)) {
                best_m_ = m;
                copy(xi, {best_.data(), n_});
                copy(View<const double>{g_buf_.data(), k_cons_}, {best_g_.data(), k_cons_});
                has_best_ = true;
            }
        }

        const double dycors_prob = std::min(1.0, 12.0 / double(n_));

        while (!budget.stopped()) {
            const bool bypass_surr = fallback_next_step_;
            if (!bypass_surr && gp_obj_.size() >= 4) {
                const bool need_refit =
                    !gp_obj_.ready() || any_cons_stale() ||
                    gp_obj_.samples_since_fit() >= cfg_.refit_interval ||
                    (cfg_.refit_on_improvement && improved_since_fit_);
                if (need_refit) {
                    auto fit_one = [&](surrogate::RankGpModel& gp) noexcept -> surrogate::FitStatus {
                        if (gp.fresh()) return surrogate::FitStatus::success;
                        ++gp_fit_attempts;
                        const auto st = gp.fit_status(&budget);
                        if (st == surrogate::FitStatus::success) ++gp_fits;
                        else if (st == surrogate::FitStatus::cancelled) ++gp_fit_aborts;
                        else ++gp_fit_failures_;
                        return st;
                    };
                    if (fit_one(gp_obj_) == surrogate::FitStatus::cancelled) {
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return;
                    }
                    for (std::size_t k = 0; k < k_cons_; ++k) {
                        if (fit_one(gp_cons_[k]) == surrogate::FitStatus::cancelled) {
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return;
                        }
                    }
                    improved_since_fit_ = false;
                }
            }
            if (!bypass_surr && budget.deadline_expired()) {
                fallback_next_step_ = true;
                ++abandoned_steps;
                return;
            }

            const bool use_gp = !bypass_surr && gp_obj_.ready() && all_cons_ready();
            const std::size_t n_cand = bypass_surr ? 1 : cfg_.candidates_per_step;
            const bool timed = budget.is_timed();
            std::size_t tile_cap = surrogate::RankGpModel::adaptive_tile_cap(gp_obj_.fitted_size(), timed);
            if (timed) {
                if (k_cons_ >= 32) tile_cap = std::min<std::size_t>(tile_cap, 2);
                else if (k_cons_ >= 8) tile_cap = std::min<std::size_t>(tile_cap, 4);
            }
            const bool check_every_cons = timed && (gp_obj_.fitted_size() >= 256 || k_cons_ >= 8);
            const double target_w = has_feasible_ ? gp_obj_.warped_target_of(orient(best_m_.obj)) : 0.0;

            // Detect flat infeasible plateau (A06, R2-C01): any constraint GP snapshot is constant at a strictly infeasible level
            bool infeasible_plateau = false;
            std::size_t n_plateau = 0;
            std::fill(plateau_cons_.begin(), plateau_cons_.end(), 0);
            if (use_gp && !has_feasible_) {
                for (std::size_t k = 0; k < k_cons_; ++k) {
                    if (gp_cons_[k].is_constant_snapshot() &&
                        gp_cons_[k].log_prob_leq({best_.data(), n_}, 0.0) < 0.0) {
                        plateau_cons_[k] = 1;
                        infeasible_plateau = true;
                        ++n_plateau;
                    }
                }
            }

            bool have_win = false;
            bool have_finite_primary = false;
            double best_primary = -std::numeric_limits<double>::infinity();
            double best_fallback_score = -std::numeric_limits<double>::infinity();
            double best_log_pof = -std::numeric_limits<double>::infinity();
            bool win_has_pos_ei = false;

            auto gen_cand = [&](std::size_t c, double* dst) {
                const bool fine_tr = !infeasible_plateau && has_best_ && (c < n_cand / 4);
                const bool local_tr = !infeasible_plateau && has_best_ && (c < (n_cand * 3) / 4);
                if (local_tr) {
                    const double rad = fine_tr ? (0.15 * tr_radius_) : tr_radius_;
                    std::size_t changed = 0;
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        if (rng_.unit() < dycors_prob) {
                            const double step = rng_.normal() * rad * (hi - lo);
                            dst[d] = real::clamp_box(best_[d] + step, lo, hi);
                            ++changed;
                        } else {
                            dst[d] = best_[d];
                        }
                    }
                    if (!changed) {
                        const std::size_t d = rng_.index(n_);
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        dst[d] = real::clamp_box(best_[d] + rng_.normal() * rad * (hi - lo), lo, hi);
                    }
                } else {
                    for (std::size_t d = 0; d < n_; ++d) {
                        const double lo = problem_.lower(d), hi = problem_.upper(d);
                        dst[d] = real::safe_lerp(lo, hi, rng_.unit());
                    }
                }
            };

            if (!use_gp) {
                for (std::size_t c = 0; c < n_cand; ++c) {
                    if (!bypass_surr && (c & 15) == 15 && budget.deadline_expired()) {
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return;
                    }
                    gen_cand(c, cand_.data());
                    if (!have_win) {
                        have_win = true;
                        copy(View<const double>{cand_.data(), n_}, View<double>{win_cand_.data(), n_});
                    }
                }
            } else {
                // Use 0.5 / K so summing K values of (-DBL_MAX * inv_k_cons) is guaranteed finite for every 1 <= K <= 64 (E03).
                const double inv_k_cons = 0.5 / double(k_cons_);
                for (std::size_t c0 = 0; c0 < n_cand; c0 += tile_cap) {
                    if (c0 > 0 && timed && budget.deadline_expired()) {
                        fallback_next_step_ = true;
                        ++abandoned_steps;
                        return;
                    }
                    const std::size_t b_cnt = std::min(tile_cap, n_cand - c0);
                    for (std::size_t b = 0; b < b_cnt; ++b) gen_cand(c0 + b, cand_tile_.data() + b * n_);

                    if (infeasible_plateau) {
                        const bool use_mixed = cfg_.mixed_plateau_weighting && (n_plateau < k_cons_);
                        std::fill(acc_primary_.begin(), acc_primary_.begin() + b_cnt, 0.0);
                        std::fill(acc_info_.begin(), acc_info_.begin() + b_cnt, 0.0);
                        for (std::size_t k = 0; k < k_cons_; ++k) {
                            if (check_every_cons && k > 0 && budget.deadline_expired()) {
                                fallback_next_step_ = true;
                                ++abandoned_steps;
                                return;
                            }
                            if (plateau_cons_[k]) {
                                ++tiles_started;
                                if (!gp_cons_[k].predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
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
                                    const double sd_tmp = std::sqrt(var_tile_[b]);
                                    if (std::isfinite(sd_tmp)) acc_primary_[b] += sd_tmp;
                                }
                            } else if (use_mixed) {
                                if (gp_cons_[k].is_constant_snapshot()) {
                                    const double lp = gp_cons_[k].log_prob_leq_from_moments(0.0, 0.0, 0.0);
                                    surrogate_queries += b_cnt;
                                    for (std::size_t b = 0; b < b_cnt; ++b) acc_info_[b] += lp;
                                } else {
                                    ++tiles_started;
                                    if (!gp_cons_[k].predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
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
                                        acc_info_[b] += gp_cons_[k].log_prob_leq_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), 0.0);
                                    }
                                }
                            }
                        }
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const double sd_sum = acc_primary_[b];
                            const double score = use_mixed
                                ? (std::log(std::max(sd_sum, 1e-12)) + acc_info_[b])
                                : sd_sum;
                            if (std::isfinite(score)) {
                                if (!have_finite_primary || score > best_primary) {
                                    have_finite_primary = true;
                                    have_win = true;
                                    best_primary = score;
                                    copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                                }
                            } else if (!have_finite_primary) {
                                // E03 deterministic fallback when sum(log_PoF) saturates to -inf across all candidates:
                                // prefer maximum plateau uncertainty sum_plateau_sd rather than arbitrary candidate 0.
                                if (!have_win || (std::isfinite(sd_sum) && sd_sum > best_fallback_score)) {
                                    have_win = true;
                                    best_fallback_score = std::isfinite(sd_sum) ? sd_sum : best_fallback_score;
                                    copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                                }
                            }
                        }
                        continue;
                    }

                    std::fill(acc_info_.begin(), acc_info_.begin() + b_cnt, 0.0);
                    std::fill(acc_primary_.begin(), acc_primary_.begin() + b_cnt, 0.0); // finite mean log-PoF fallback (E03)
                    for (std::size_t k = 0; k < k_cons_; ++k) {
                        if (check_every_cons && k > 0 && budget.deadline_expired()) {
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return;
                        }
                        if (gp_cons_[k].is_constant_snapshot()) {
                            const double lp = gp_cons_[k].log_prob_leq_from_moments(0.0, 0.0, 0.0);
                            surrogate_queries += b_cnt;
                            const double lp_scaled = lp * inv_k_cons;
                            for (std::size_t b = 0; b < b_cnt; ++b) {
                                acc_info_[b] += lp;
                                acc_primary_[b] += lp_scaled;
                            }
                        } else {
                            ++tiles_started;
                            if (!gp_cons_[k].predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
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
                                const double lp = gp_cons_[k].log_prob_leq_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), 0.0);
                                acc_info_[b] += lp;
                                acc_primary_[b] += lp * inv_k_cons;
                            }
                        }
                    }

                    if (has_feasible_) {
                        if (check_every_cons && budget.deadline_expired()) {
                            fallback_next_step_ = true;
                            ++abandoned_steps;
                            return;
                        }
                        ++tiles_started;
                        if (!gp_obj_.predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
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
                            const double log_pof = acc_info_[b];
                            const double mean_lp = acc_primary_[b];
                            const double log_ei = surrogate::RankGpModel::log_ei_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), target_w);
                            const bool pos_ei = std::isfinite(log_ei) && (log_ei > -1e90);
                            bool take = false;
                            if (!have_win) {
                                take = true;
                                win_has_pos_ei = pos_ei && std::isfinite(log_pof);
                                best_primary = win_has_pos_ei ? (log_ei + log_pof) : log_pof;
                                best_log_pof = log_pof;
                                best_fallback_score = std::isfinite(mean_lp) ? mean_lp : -std::numeric_limits<double>::infinity();
                            } else if (pos_ei && std::isfinite(log_pof)) {
                                const double score = log_ei + log_pof;
                                if (!win_has_pos_ei || (std::isfinite(score) && score > best_primary)) {
                                    take = true;
                                    win_has_pos_ei = true;
                                    best_primary = score;
                                    best_log_pof = log_pof;
                                    best_fallback_score = mean_lp;
                                }
                            } else if (!win_has_pos_ei) {
                                if (std::isfinite(log_pof) && (!std::isfinite(best_log_pof) || log_pof > best_log_pof)) {
                                    take = true;
                                    best_primary = log_pof;
                                    best_log_pof = log_pof;
                                    best_fallback_score = mean_lp;
                                } else if (!std::isfinite(best_log_pof) && std::isfinite(mean_lp) && mean_lp > best_fallback_score) {
                                    take = true;
                                    best_fallback_score = mean_lp;
                                }
                            }
                            if (take) {
                                have_win = true;
                                copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                            }
                        }
                    } else {
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const double log_pof = acc_info_[b];
                            const double mean_lp = acc_primary_[b];
                            if (std::isfinite(log_pof)) {
                                if (!have_finite_primary || log_pof > best_log_pof) {
                                    have_finite_primary = true;
                                    have_win = true;
                                    best_primary = log_pof;
                                    best_log_pof = log_pof;
                                    best_fallback_score = mean_lp;
                                    copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                                }
                            } else if (!have_finite_primary) {
                                if (!have_win || (std::isfinite(mean_lp) && mean_lp > best_fallback_score)) {
                                    have_win = true;
                                    best_fallback_score = std::isfinite(mean_lp) ? mean_lp : best_fallback_score;
                                    copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                                }
                            }
                        }
                    }
                }
                if (have_win && has_feasible_ && !infeasible_plateau && gp_obj_.ready()) {
                    static constexpr double polish_scales[2] = {0.25, 0.08};
                    for (double p_scale : polish_scales) {
                        if (budget.deadline_expired()) break;
                        const std::size_t b_cnt = std::min<std::size_t>(tile_cap, surrogate::RankGpModel::block_width);
                        const double step_r = std::max(0.005, tr_radius_ * p_scale);
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            double* dst = cand_tile_.data() + b * n_;
                            for (std::size_t d = 0; d < n_; ++d) {
                                const double lo = problem_.lower(d), hi = problem_.upper(d);
                                dst[d] = real::clamp_box(win_cand_[d] + rng_.normal() * step_r * (hi - lo), lo, hi);
                            }
                        }
                        std::fill(acc_info_.begin(), acc_info_.begin() + b_cnt, 0.0);
                        bool ok_p = true;
                        for (std::size_t k = 0; k < k_cons_; ++k) {
                            if (gp_cons_[k].is_constant_snapshot()) {
                                const double lp = gp_cons_[k].log_prob_leq_from_moments(0.0, 0.0, 0.0);
                                surrogate_queries += b_cnt;
                                for (std::size_t b = 0; b < b_cnt; ++b) acc_info_[b] += lp;
                            } else {
                                ++tiles_started;
                                if (!gp_cons_[k].predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
                                                                      {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                                      block_q_, &budget)) {
                                    ++tiles_cancelled;
                                    ok_p = false;
                                    break;
                                }
                                ++tiles_completed;
                                surrogate_queries += b_cnt;
                                for (std::size_t b = 0; b < b_cnt; ++b) {
                                    acc_info_[b] += gp_cons_[k].log_prob_leq_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), 0.0);
                                }
                            }
                        }
                        if (!ok_p) break;
                        ++tiles_started;
                        if (!gp_obj_.predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
                                                          {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                          block_q_, &budget)) {
                            ++tiles_cancelled;
                            break;
                        }
                        ++tiles_completed;
                        surrogate_queries += b_cnt;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            const double log_pof = acc_info_[b];
                            const double log_ei = surrogate::RankGpModel::log_ei_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), target_w);
                            if (std::isfinite(log_ei) && log_ei > -1e90 && std::isfinite(log_pof)) {
                                const double score = log_ei + log_pof;
                                if (!win_has_pos_ei || (std::isfinite(score) && score > best_primary)) {
                                    win_has_pos_ei = true;
                                    best_primary = score;
                                    best_log_pof = log_pof;
                                    copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_cand_.data(), n_});
                                }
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
            const FeasibleMetrics m = eval_point({win_cand_.data(), n_});
            if (bypass_surr) ++fallback_evals;
            fallback_next_step_ = false;
            ++evaluations;
            gp_obj_.add_sample({win_cand_.data(), n_}, orient(m.obj));
            for (std::size_t k = 0; k < k_cons_; ++k) gp_cons_[k].add_sample({win_cand_.data(), n_}, g_buf_[k]);

            if (m.feasible) {
                ++feasible_evaluations;
                has_feasible_ = true;
            }
            if (!has_best_ || deb_better<Direction>(m, best_m_)) {
                best_m_ = m;
                copy(View<const double>{win_cand_.data(), n_}, View<double>{best_.data(), n_});
                copy(View<const double>{g_buf_.data(), k_cons_}, {best_g_.data(), k_cons_});
                has_best_ = true;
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
    bool has_feasible() const noexcept { return has_feasible_; }
    bool gp_ready() const noexcept { return gp_obj_.ready() && all_cons_ready(); }
    std::size_t gp_fitted_size() const noexcept { return gp_obj_.fitted_size(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept {
        std::uint64_t tot = gp_obj_.full_fits();
        for (auto const& gp : gp_cons_) tot += gp.full_fits();
        return tot;
    }
    std::uint64_t gp_incremental_fits() const noexcept {
        std::uint64_t tot = gp_obj_.incremental_fits();
        for (auto const& gp : gp_cons_) tot += gp.incremental_fits();
        return tot;
    }
    std::uint64_t gp_noop_fits() const noexcept {
        std::uint64_t tot = gp_obj_.noop_fits();
        for (auto const& gp : gp_cons_) tot += gp.noop_fits();
        return tot;
    }
    std::uint64_t gp_ard_refits() const noexcept {
        std::uint64_t tot = gp_obj_.ard_refits();
        for (auto const& gp : gp_cons_) tot += gp.ard_refits();
        return tot;
    }
    View<const double> best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_m_.obj; }
    double best_violation() const noexcept { return best_m_.sum_viol; }
    double best_max_violation() const noexcept { return best_m_.max_viol; }
    View<const double> best_constraints() const noexcept { return {best_g_.data(), k_cons_}; }
};

} // namespace ga::constrained
