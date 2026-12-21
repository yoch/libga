#pragma once
#include "ga/moqd.hpp"
#include "ga/surrogate.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ga::surrogate {

enum class MoeadVariation {
    mixed,                 // Alternate DE and SBX with polynomial mutation.
    sbx,                   // Two sampled parents, polynomial mutation.
    sbx_single_mutation    // Two sampled parents, one Gaussian step using mut_sigma.
};

struct SurrogateMoeadConfig {
    std::size_t subproblems = 24;       // Compact decomposition grid suited to expensive 100-300 eval budgets
    std::size_t neighborhood = 6;
    double neighbor_mating_prob = 0.85;
    std::size_t max_replacements = 2;
    std::size_t pre_candidates = 24;    // Mixed DE/SBX trial candidates screened per 1 real multi-objective evaluation
    std::size_t max_archive = 128;      // Per-objective GP archive capacity
    double lcb_kappa = 0.85;            // Exploration weight in standardized Tchebycheff LCB scalarization
    double de_f = 0.65;
    double de_cr = 0.85;
    double mut_prob = 0.15;
    double mut_sigma = 0.10;
    std::size_t refit_interval = 4;     // Amortized refit interval (in real evaluations)
    bool refit_on_improvement = true;   // Also refit immediately when an ideal-point objective improves
    bool use_surrogate_screening = true;// true => GP LCB Tchebycheff screening; false => random pick among pre_candidates (E01 ablation)
    std::size_t ard_refit_interval = 8; // Hold ARD lengthscales up to K non-improving samples for O(M^2) incremental Cholesky
    MoeadVariation variation = MoeadVariation::mixed;

    // Favor convergence over front coverage on rugged problems with few evaluations.
    static SurrogateMoeadConfig compact_sbx() noexcept {
        SurrogateMoeadConfig cfg;
        cfg.variation = MoeadVariation::sbx_single_mutation;
        cfg.subproblems = 6;
        cfg.neighborhood = 4;
        cfg.max_replacements = cfg.neighborhood;
        cfg.lcb_kappa = 0.0; // Rank candidates by predicted means.
        cfg.mut_sigma = 0.025;
        return cfg;
    }
};

// Surrogate-Assisted MOEA/D (SA-MOEA/D): combines normalized MOEA/D Tchebycheff decomposition with M independent
// standardized RankGpModel surrogates (one per objective). Screens K mixed DE/SBX trial candidates per subproblem
// via standardized LCB Tchebycheff scalarization anchored at warped_target_of(ideal_[j]) (a positive-scale-invariant
// GP-dispersion heuristic distinct from ideal/nadir scaling, R2-D01), and replaces neighbors using overflow-/subnormal-safe
// ideal/nadir-normalized Tchebycheff comparison (nadir computed over population U {candidate} as a shared comparison
// scale, R2-D02) with Pareto dominance tie-breaking (A07, E03).
// - Zero hot-loop allocations; NaN pre-fill partial-output rejection; scale-invariant normalized replacement across
//   heterogeneous objective scales (e.g. 1e-100 vs 1e100); per-GP full-phase interruptible refits (screening active
//   strictly when all_gps_ready(), E05); cooperative deadline checkpoints during candidate generation both with and
//   without surrogate screening (R2-D05, zero clock reads on fixed work budgets); evaluation_tick() immediately before
//   evaluate_multi(); evaluation-level anti-starvation fallback; bit-exact chunk-invariant resume on fixed work budgets.
// ContinuousMultiObjProblem concept (minimization of M >= 2 objectives):
//   - size() const noexcept, num_objectives() const noexcept
//   - lower(size_t d) const noexcept, upper(size_t d) const noexcept
//   - void evaluate_multi(View<const double> x, View<double> objs_out)
template<class ContinuousMultiObjProblem> class SurrogateMoeaD {
    ContinuousMultiObjProblem& problem_;
    SurrogateMoeadConfig cfg_;
    Random rng_;
    std::size_t n_, m_, pop_, T_, init_done_ = 0, step_cursor_ = 0;
    bool lhs_built_ = false, perm_ready_ = false, improved_since_fit_ = false, fallback_next_step_ = false;
    std::vector<RankGpModel> gps_;
    RankGpModel::BlockScratch block_q_;
    std::vector<double> pop_x_, objs_, weights_, ideal_, nadir_, ideal_warped_;
    std::vector<double> lhs_grid_, cand_x_, cand_tile_, mu_tile_, var_tile_, tch_tile_, win_x_, child_objs_;
    std::vector<std::size_t> lhs_perm_, neighbors_, perm_, upd_order_;

    bool all_gps_ready() const noexcept {
        for (auto const& gp : gps_) {
            if (!gp.ready()) return false;
        }
        return true;
    }

    bool any_gp_stale() const noexcept {
        for (auto const& gp : gps_) {
            if (!gp.ready() || gp.samples_since_fit() >= cfg_.refit_interval) return true;
        }
        return false;
    }

    // Overflow- and subnormal-safe normalized distance from ideal_[j] scaled by (nadir_[j] - ideal_[j]) (A07).
    // Preserves positive scale invariance even across extreme heterogeneous objective scales (e.g. 1e-100 vs 1e100).
    double norm_obj_dist(double f_val, std::size_t j) const noexcept {
        const double lo = ideal_[j], hi = nadir_[j];
        if (f_val <= lo) return 0.0;
        if (hi <= lo) return 1.0;
        const double span = hi - lo;
        if (std::isfinite(span) && span > 0.0) {
            const double num = f_val - lo;
            if (std::isfinite(num)) {
                const double r = num / span;
                return std::isfinite(r) ? r : 1e100;
            }
            const double hr = (0.5 * f_val - 0.5 * lo) / (0.5 * span);
            return std::isfinite(hr) ? hr : 1e100;
        }
        const double hspan = 0.5 * hi - 0.5 * lo;
        if (std::isfinite(hspan) && hspan > 0.0) {
            const double hr = (0.5 * f_val - 0.5 * lo) / hspan;
            return std::isfinite(hr) ? hr : 1e100;
        }
        return 1.0;
    }

    // Normalized Tchebycheff acceptance with Pareto dominance tie-break (A07, E03):
    // strictly smaller normalized Tchebycheff wins; at exact tie, never allow a strictly dominated child to overwrite.
    bool tchebycheff_accept(const double* child, const double* cur, const double* w) const noexcept {
        double mxc = -1.0, mxp = -1.0;
        for (std::size_t j = 0; j < m_; ++j) {
            const double wj = (w[j] < 1e-6) ? 1e-6 : w[j];
            const double vc = wj * norm_obj_dist(child[j], j);
            const double vp = wj * norm_obj_dist(cur[j], j);
            if (vc > mxc) mxc = vc;
            if (vp > mxp) mxp = vp;
        }
        if (mxc < mxp) return true;
        if (mxc > mxp) return false;
        // Tie-break (E03): reject if cur strictly Pareto-dominates child
        bool cur_all_le = true, cur_any_lt = false;
        for (std::size_t j = 0; j < m_; ++j) {
            if (cur[j] > child[j]) { cur_all_le = false; break; }
            if (cur[j] < child[j]) cur_any_lt = true;
        }
        return !(cur_all_le && cur_any_lt);
    }

    void eval_multi_checked(View<const double> x) {
        std::fill(child_objs_.begin(), child_objs_.end(), std::numeric_limits<double>::quiet_NaN());
        problem_.evaluate_multi(x, {child_objs_.data(), m_});
        for (std::size_t j = 0; j < m_; ++j) {
            if (!std::isfinite(child_objs_[j])) throw std::domain_error("nonfinite SurrogateMoeaD objective");
        }
    }

public:
    std::uint64_t evaluations = 0;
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

    SurrogateMoeaD(ContinuousMultiObjProblem& problem, std::uint64_t seed, SurrogateMoeadConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        n_(problem.size()), m_(problem.num_objectives()),
        pop_(cfg.subproblems), T_(std::min(cfg.subproblems, std::max<std::size_t>(2, cfg.neighborhood))),
        block_q_(1, 1) {
        if (cfg.variation != MoeadVariation::mixed && cfg.variation != MoeadVariation::sbx &&
            cfg.variation != MoeadVariation::sbx_single_mutation)
            throw std::invalid_argument("Invalid SurrogateMoeadConfig variation");
        if (!n_ || m_ < 2 || m_ > 16 || pop_ < 4 || cfg.max_replacements < 1 || cfg.pre_candidates < 1 ||
            cfg.refit_interval < 1 || cfg.ard_refit_interval < 1 ||
            !std::isfinite(cfg.neighbor_mating_prob) || cfg.neighbor_mating_prob < 0.0 || cfg.neighbor_mating_prob > 1.0 ||
            !std::isfinite(cfg.de_f) || cfg.de_f <= 0.0 || cfg.de_f > 2.0 ||
            !std::isfinite(cfg.de_cr) || cfg.de_cr < 0.0 || cfg.de_cr > 1.0 ||
            !std::isfinite(cfg.mut_prob) || cfg.mut_prob < 0.0 || cfg.mut_prob > 1.0 ||
            !std::isfinite(cfg.mut_sigma) || cfg.mut_sigma < 0.0 ||
            !std::isfinite(cfg.lcb_kappa) || cfg.lcb_kappa < 0.0)
            throw std::invalid_argument("SurrogateMoeaD invalid configuration (requires n>=1, 2<=M<=16, subproblems>=4)");
        detail::validate_box_bounds(problem_, n_);

        gps_.reserve(m_);
        for (std::size_t j = 0; j < m_; ++j) {
            gps_.emplace_back(n_, SurrogateConfig{
                cfg.max_archive, TargetTransform::standardized, cfg.lcb_kappa, 1e-5, true, cfg.ard_refit_interval});
        }
        block_q_ = gps_[0].make_block_scratch();
        pop_x_.assign(detail::checked_mul(pop_, n_), 0.0);
        objs_.assign(detail::checked_mul(pop_, m_), std::numeric_limits<double>::infinity());
        weights_.assign(detail::checked_mul(pop_, m_), 0.0);
        ideal_.assign(m_, std::numeric_limits<double>::infinity());
        nadir_.assign(m_, -std::numeric_limits<double>::infinity());
        ideal_warped_.assign(m_, 0.0);
        lhs_grid_.assign(detail::checked_mul(pop_, n_), 0.0);
        lhs_perm_.assign(pop_, 0);
        cand_x_.assign(n_, 0.0);
        cand_tile_.assign(detail::checked_mul(RankGpModel::block_width, n_), 0.0);
        mu_tile_.assign(RankGpModel::block_width, 0.0);
        var_tile_.assign(RankGpModel::block_width, 1.0);
        tch_tile_.assign(RankGpModel::block_width, -std::numeric_limits<double>::infinity());
        win_x_.assign(n_, 0.0);
        child_objs_.assign(m_, 0.0);
        neighbors_.assign(detail::checked_mul(pop_, T_), 0);
        perm_.assign(pop_, 0);
        upd_order_.assign(pop_, 0);

        if (m_ == 2) {
            for (std::size_t i = 0; i < pop_; ++i) {
                const double w0 = double(i) / double(pop_ - 1);
                weights_[i * 2] = w0;
                weights_[i * 2 + 1] = 1.0 - w0;
            }
        } else {
            for (std::size_t i = 0; i < pop_; ++i) {
                double s = 0.0;
                for (std::size_t j = 0; j < m_; ++j) {
                    double u = rng_.unit();
                    if (u < 1e-12) u = 1e-12;
                    const double e = -std::log(u);
                    weights_[i * m_ + j] = e;
                    s += e;
                }
                for (std::size_t j = 0; j < m_; ++j) weights_[i * m_ + j] /= s;
            }
        }

        std::vector<std::pair<double, std::size_t>> dists(pop_);
        for (std::size_t i = 0; i < pop_; ++i) {
            for (std::size_t k = 0; k < pop_; ++k) {
                double d2 = 0.0;
                for (std::size_t j = 0; j < m_; ++j) {
                    const double df = weights_[i * m_ + j] - weights_[k * m_ + j];
                    d2 += df * df;
                }
                dists[k] = {d2, k};
            }
            std::partial_sort(dists.begin(), dists.begin() + T_, dists.end());
            for (std::size_t t = 0; t < T_; ++t) neighbors_[i * T_ + t] = dists[t].second;
        }
    }

    void run(Budget& budget) {
        budget.reset_poll();
        if (!lhs_built_) {
            for (auto& gp : gps_) gp.reset(problem_);
            for (std::size_t d = 0; d < n_; ++d) {
                std::iota(lhs_perm_.begin(), lhs_perm_.end(), 0);
                rng_.shuffle(lhs_perm_.data(), pop_);
                const double lo = problem_.lower(d), hi = problem_.upper(d);
                for (std::size_t i = 0; i < pop_; ++i) {
                    const double u = (double(lhs_perm_[i]) + rng_.unit()) / double(pop_);
                    lhs_grid_[i * n_ + d] = real::safe_lerp(lo, hi, u);
                }
            }
            lhs_built_ = true;
        }

        while (init_done_ < pop_) {
            View<const double> xi{lhs_grid_.data() + init_done_ * n_, n_};
            if (init_done_ > 0 && !budget.evaluation_tick()) return;
            if (init_done_ == 0) (void)budget.evaluation_tick();
            eval_multi_checked(xi);
            copy(xi, View<double>{pop_x_.data() + init_done_ * n_, n_});
            for (std::size_t j = 0; j < m_; ++j) {
                objs_[init_done_ * m_ + j] = child_objs_[j];
                if (child_objs_[j] < ideal_[j]) ideal_[j] = child_objs_[j];
                if (child_objs_[j] > nadir_[j]) nadir_[j] = child_objs_[j];
                gps_[j].add_sample(xi, child_objs_[j]);
            }
            ++evaluations;
            ++init_done_;
        }

        while (!budget.stopped()) {
            if (!perm_ready_) {
                std::iota(perm_.begin(), perm_.end(), 0);
                rng_.shuffle(perm_.data(), pop_);
                perm_ready_ = true;
                step_cursor_ = 0;
            }

            for (; step_cursor_ < pop_; ++step_cursor_) {
                if (budget.stopped()) return;
                const bool bypass_surr = fallback_next_step_ || !cfg_.use_surrogate_screening;
                if (!bypass_surr && cfg_.pre_candidates > 1 && gps_[0].size() >= 4) {
                    const bool need_refit =
                        any_gp_stale() ||
                        (cfg_.refit_on_improvement && improved_since_fit_);
                    if (need_refit) {
                        const bool refresh_ard = cfg_.refit_on_improvement && improved_since_fit_;
                        for (std::size_t j = 0; j < m_; ++j) {
                            if (gps_[j].fresh() && !refresh_ard) continue;
                            ++gp_fit_attempts;
                            const FitStatus fst = gps_[j].fit_status(&budget, refresh_ard);
                            if (fst == FitStatus::success) {
                                ++gp_fits;
                            } else if (fst == FitStatus::cancelled) {
                                fallback_next_step_ = true;
                                ++gp_fit_aborts;
                                ++abandoned_steps;
                                return;
                            } else {
                                ++gp_fit_failures_;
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

                const std::size_t i = perm_[step_cursor_];
                const double* wi = weights_.data() + i * m_;
                const double* xi = pop_x_.data() + i * n_;
                const bool use_surr = !bypass_surr && all_gps_ready() && cfg_.pre_candidates > 1;
                const std::size_t n_trials = (fallback_next_step_ ? 1 : cfg_.pre_candidates);
                const std::size_t rand_pick = (!use_surr && n_trials > 1) ? rng_.index(n_trials) : 0;
                const std::size_t trial_mask = (n_ >= 64) ? 7 : 31;
                if (use_surr) {
                    // Anchor screening at the true historical ideal_[j] mapped into each GP's standardized space (A07)
                    for (std::size_t j = 0; j < m_; ++j) {
                        ideal_warped_[j] = gps_[j].warped_target_of(ideal_[j]);
                    }
                }

                double best_tch = std::numeric_limits<double>::infinity();
                bool have_win = false;
                bool aborted_screen = false;

                auto gen_mo_trial = [&](std::size_t tc, double* dst) {
                    const bool use_nb = (rng_.unit() < cfg_.neighbor_mating_prob);
                    const std::size_t mate_pool = use_nb ? T_ : pop_;
                    const std::size_t r1 = rng_.index(mate_pool);
                    std::size_t r2 = rng_.index(mate_pool - 1);
                    if (r2 >= r1) ++r2;
                    const std::size_t p1 = use_nb ? neighbors_[i * T_ + r1] : r1;
                    const std::size_t p2 = use_nb ? neighbors_[i * T_ + r2] : r2;
                    const double* x1 = pop_x_.data() + p1 * n_;
                    const double* x2 = pop_x_.data() + p2 * n_;

                    const bool mixed = cfg_.variation == MoeadVariation::mixed;
                    const std::size_t j_rand = cfg_.variation == MoeadVariation::sbx ? n_ : rng_.index(n_);
                    const bool use_de = mixed && ((n_trials == 1 ? evaluations : tc) & 1u) == 0u;
                    if (use_de) {
                        const double F = cfg_.de_f * (0.7 + 0.6 * rng_.unit());
                        for (std::size_t d = 0; d < n_; ++d) {
                            const double lo = problem_.lower(d), hi = problem_.upper(d);
                            const double span = hi - lo;
                            const double ui = real::clamp_box((xi[d] - lo) / span, 0.0, 1.0);
                            double u_val = ui;
                            if (d == j_rand || rng_.unit() < cfg_.de_cr) {
                                const double u1 = real::clamp_box((x1[d] - lo) / span, 0.0, 1.0);
                                const double u2 = real::clamp_box((x2[d] - lo) / span, 0.0, 1.0);
                                u_val = ui + F * (u1 - u2);
                            }
                            if (rng_.unit() < cfg_.mut_prob) {
                                u_val += rng_.normal() * cfg_.mut_sigma;
                            }
                            dst[d] = real::safe_lerp(lo, hi, real::clamp_box(u_val, 0.0, 1.0));
                        }
                    } else {
                        const double* parent_a = mixed ? xi : x1;
                        const double* parent_b = mixed ? x1 : x2;
                        const double crossover = mixed ? 0.9 : 0.5;
                        const double p_mut = std::max(cfg_.mut_prob, 1.0 / double(n_));
                        for (std::size_t d = 0; d < n_; ++d) {
                            const double lo = problem_.lower(d), hi = problem_.upper(d);
                            const double span = hi - lo;
                            const double ui = real::clamp_box((parent_a[d] - lo) / span, 0.0, 1.0);
                            const double u1 = real::clamp_box((parent_b[d] - lo) / span, 0.0, 1.0);
                            double u_val = ui;
                            if (rng_.unit() < crossover) {
                                const double u = rng_.unit();
                                const double beta = (u <= 0.5)
                                    ? std::pow(2.0 * u, 1.0 / 16.0)
                                    : std::pow(1.0 / std::max(1e-12, 2.0 * (1.0 - u)), 1.0 / 16.0);
                                const double c1 = 0.5 * ((1.0 + beta) * ui + (1.0 - beta) * u1);
                                const double c2 = 0.5 * ((1.0 - beta) * ui + (1.0 + beta) * u1);
                                u_val = (rng_.unit() < 0.5) ? c1 : c2;
                            }
                            if (cfg_.variation == MoeadVariation::sbx_single_mutation) {
                                if (d == j_rand) u_val += cfg_.mut_sigma * rng_.normal();
                            } else if (d == j_rand || rng_.unit() < p_mut) {
                                const double u = rng_.unit();
                                const double dq = (u < 0.5)
                                    ? (std::pow(2.0 * u, 1.0 / 21.0) - 1.0)
                                    : (1.0 - std::pow(2.0 * (1.0 - u), 1.0 / 21.0));
                                u_val += dq;
                            }
                            dst[d] = real::safe_lerp(lo, hi, real::clamp_box(u_val, 0.0, 1.0));
                        }
                    }
                };

                if (!use_surr) {
                    for (std::size_t tc = 0; tc < n_trials; ++tc) {
                        if (n_trials > 1 && (tc & trial_mask) == trial_mask && budget.deadline_expired()) {
                            aborted_screen = true;
                            break;
                        }
                        gen_mo_trial(tc, cand_x_.data());
                        if (tc == rand_pick) {
                            copy(View<const double>{cand_x_.data(), n_}, View<double>{win_x_.data(), n_});
                            have_win = true;
                        }
                    }
                } else {
                    const bool timed = budget.is_timed();
                    std::size_t tile_cap = RankGpModel::adaptive_tile_cap(gps_[0].fitted_size(), timed);
                    if (timed && m_ >= 8) tile_cap = std::min<std::size_t>(tile_cap, 4);
                    const bool check_every_obj = timed && (gps_[0].fitted_size() >= 256 || m_ >= 4);
                    for (std::size_t tc0 = 0; tc0 < n_trials; tc0 += tile_cap) {
                        if (tc0 > 0 && timed && budget.deadline_expired()) {
                            aborted_screen = true;
                            break;
                        }
                        const std::size_t b_cnt = std::min(tile_cap, n_trials - tc0);
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            gen_mo_trial(tc0 + b, cand_tile_.data() + b * n_);
                            tch_tile_[b] = -std::numeric_limits<double>::infinity();
                        }
                        for (std::size_t j = 0; j < m_; ++j) {
                            if (check_every_obj && j > 0 && budget.deadline_expired()) {
                                aborted_screen = true;
                                break;
                            }
                            const double wj = (wi[j] < 1e-6) ? 1e-6 : wi[j];
                            ++tiles_started;
                            if (!gps_[j].predict_block_status({cand_tile_.data(), b_cnt * n_}, b_cnt,
                                                              {mu_tile_.data(), b_cnt}, {var_tile_.data(), b_cnt},
                                                              block_q_, &budget)) {
                                ++tiles_cancelled;
                                aborted_screen = true;
                                break;
                            }
                            ++tiles_completed;
                            surrogate_queries += b_cnt;
                            for (std::size_t b = 0; b < b_cnt; ++b) {
                                const double lcb_j = RankGpModel::lcb_from_moments(mu_tile_[b], std::sqrt(var_tile_[b]), cfg_.lcb_kappa);
                                const double val = wj * (lcb_j - ideal_warped_[j]);
                                if (val > tch_tile_[b]) tch_tile_[b] = val;
                            }
                        }
                        if (aborted_screen) break;
                        for (std::size_t b = 0; b < b_cnt; ++b) {
                            if (!have_win || (std::isfinite(tch_tile_[b]) && tch_tile_[b] < best_tch)) {
                                best_tch = tch_tile_[b];
                                have_win = true;
                                copy(View<const double>{cand_tile_.data() + b * n_, n_}, View<double>{win_x_.data(), n_});
                            }
                        }
                    }
                }

                if (aborted_screen) { fallback_next_step_ = true; ++abandoned_steps; return; }
                if (!budget.evaluation_tick()) {
                    if (budget.deadline_expired()) fallback_next_step_ = true;
                    ++abandoned_steps;
                    return;
                }
                eval_multi_checked({win_x_.data(), n_});
                if (fallback_next_step_) ++fallback_evals;
                fallback_next_step_ = false;
                ++evaluations;

                for (std::size_t j = 0; j < m_; ++j) {
                    if (child_objs_[j] < ideal_[j]) {
                        ideal_[j] = child_objs_[j];
                        improved_since_fit_ = true;
                    }
                    if (child_objs_[j] > nadir_[j]) nadir_[j] = child_objs_[j];
                    gps_[j].add_sample({win_x_.data(), n_}, child_objs_[j]);
                }

                // Refresh active population nadir so normalization tracks the current front scale without unbounded drift
                for (std::size_t j = 0; j < m_; ++j) {
                    double mx = child_objs_[j];
                    for (std::size_t p_idx = 0; p_idx < pop_; ++p_idx) {
                        const double v = objs_[p_idx * m_ + j];
                        if (v > mx) mx = v;
                    }
                    nadir_[j] = mx;
                }

                const bool upd_nb = (rng_.unit() < cfg_.neighbor_mating_prob);
                const std::size_t u_cnt = upd_nb ? T_ : pop_;
                for (std::size_t t = 0; t < u_cnt; ++t) upd_order_[t] = upd_nb ? neighbors_[i * T_ + t] : t;
                rng_.shuffle(upd_order_.data(), u_cnt);
                std::size_t replaced = 0;
                for (std::size_t t = 0; t < u_cnt && replaced < cfg_.max_replacements; ++t) {
                    const std::size_t nb = upd_order_[t];
                    if (tchebycheff_accept(child_objs_.data(), objs_.data() + nb * m_, weights_.data() + nb * m_)) {
                        copy(View<const double>{win_x_.data(), n_}, View<double>{pop_x_.data() + nb * n_, n_});
                        for (std::size_t j = 0; j < m_; ++j) objs_[nb * m_ + j] = child_objs_[j];
                        ++replaced;
                    }
                }
            }
            perm_ready_ = false;
            step_cursor_ = 0;
        }
    }

    std::size_t population_size() const noexcept { return init_done_; }
    std::size_t num_objectives() const noexcept { return m_; }
    bool gp_ready() const noexcept { return all_gps_ready(); }
    std::size_t gp_fitted_size() const noexcept { return gps_.empty() ? 0 : gps_[0].fitted_size(); }
    std::uint64_t gp_fit_failures() const noexcept { return gp_fit_failures_; }
    std::uint64_t gp_full_fits() const noexcept {
        std::uint64_t tot = 0;
        for (auto const& gp : gps_) tot += gp.full_fits();
        return tot;
    }
    std::uint64_t gp_incremental_fits() const noexcept {
        std::uint64_t tot = 0;
        for (auto const& gp : gps_) tot += gp.incremental_fits();
        return tot;
    }
    std::uint64_t gp_noop_fits() const noexcept {
        std::uint64_t tot = 0;
        for (auto const& gp : gps_) tot += gp.noop_fits();
        return tot;
    }
    std::uint64_t gp_ard_refits() const noexcept {
        std::uint64_t tot = 0;
        for (auto const& gp : gps_) tot += gp.ard_refits();
        return tot;
    }
    View<const double> individual(std::size_t i) const {
        if (i >= init_done_) throw std::out_of_range("SurrogateMoeaD::individual index out of range");
        return {pop_x_.data() + i * n_, n_};
    }
    View<const double> objectives(std::size_t i) const {
        if (i >= init_done_) throw std::out_of_range("SurrogateMoeaD::objectives index out of range");
        return {objs_.data() + i * m_, m_};
    }
    View<const double> ideal() const noexcept { return {ideal_.data(), m_}; }

    std::vector<std::size_t> pareto_indices() const {
        std::vector<std::size_t> nd;
        for (std::size_t i = 0; i < init_done_; ++i) {
            bool dominated = false;
            for (std::size_t j = 0; j < init_done_; ++j) {
                if (i == j) continue;
                bool all_le = true, any_lt = false;
                for (std::size_t k = 0; k < m_; ++k) {
                    const double oj = objs_[j * m_ + k], oi = objs_[i * m_ + k];
                    if (oj > oi) { all_le = false; break; }
                    if (oj < oi) any_lt = true;
                }
                if (all_le && any_lt) { dominated = true; break; }
            }
            if (!dominated) nd.push_back(i);
        }
        return nd;
    }
};

} // namespace ga::surrogate
