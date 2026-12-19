#pragma once
#include "ga/core.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace problems {

struct QapConfig {
    int tabu_steps = 128;
    int tabu_tenure = 8;
    double mutation = 0.25;
    int bls_escapes = 0; // Optional Breakout Local Search perturbation escapes in improve() (0 => fast short tabu)
};

// Quadratic Assignment Problem (QAPLIB: min_p sum_{i,j} F[i,j] * D[p[i], p[j]]):
// - O(n) exact transposition delta + general O(1)-per-pair Taillard delta matrix update
//   (covers both symmetric zero-diagonal and arbitrary asymmetric / non-zero-diagonal matrices)
// - Short Robust Tabu / 2-exchange local search inside improve()
// - Permutation Path-Relinking recombination exploring interior solutions along the cycle decomposition from A to B
// Zero heap allocations inside run().
class Qap {
    int n_;
    bool sym_zero_diag_ = true;
    QapConfig config_;
    std::vector<double> F_, D_;

public:
    struct Workspace {
        std::vector<double> delta; // n x n upper-triangular swap delta cache
        std::vector<int> tabu;     // n x n iteration matrix: facility i forbidden at location loc until iter
        std::vector<int> cur, best_x, inv_b, order;
        std::vector<double> df_row, df_col, dd_row, dd_col, diag_scratch;
        int problem_n = 0;
        std::uint64_t swaps = 0, pr_moves = 0, bls_escapes = 0, exact_resyncs = 0;

        explicit Workspace(int n) :
            delta(std::size_t(n >= 1 && n <= 1000 ? n : throw std::invalid_argument("Qap::Workspace requires n in 1..1000")) * n, 0.0),
            tabu(std::size_t(n) * n, 0),
            cur(n, 0), best_x(n, 0), inv_b(n, 0), order(n, 0),
            df_row(n, 0.0), df_col(n, 0.0), dd_row(n, 0.0), dd_col(n, 0.0), diag_scratch(n, 0.0),
            problem_n(n) {}
    };

private:
    Workspace default_ws_;

    static int validate_n(int n, std::size_t f_sz, std::size_t d_sz, QapConfig const& cfg) {
        if (n < 1 || n > 1000 || f_sz != std::size_t(n) * n || d_sz != std::size_t(n) * n)
            throw std::invalid_argument("invalid QAP dimensions");
        if (cfg.tabu_steps < 0 || cfg.tabu_tenure < 0 || cfg.bls_escapes < 0 ||
            !std::isfinite(cfg.mutation) || cfg.mutation < 0.0 || cfg.mutation > 1.0)
            throw std::invalid_argument("invalid QAP configuration");
        return n;
    }
    void validate_ws(Workspace const& ws, const char* ctx) const {
        if (ws.problem_n != n_ ||
            ws.delta.size() != std::size_t(n_) * std::size_t(n_) ||
            ws.tabu.size() != std::size_t(n_) * std::size_t(n_) ||
            ws.inv_b.size() != std::size_t(n_) ||
            ws.diag_scratch.size() != std::size_t(n_))
            throw std::invalid_argument(ctx);
    }
    void validate_genes(ga::ConstGenes x, const char* ctx) const {
        if (x.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument(ctx);
    }

    double f_at(int i, int j) const noexcept { return F_[std::size_t(i) * n_ + j]; }
    double d_at(int p, int q) const noexcept { return D_[std::size_t(p) * n_ + q]; }

public:
    Qap(int n, std::vector<double> flow, std::vector<double> dist, QapConfig cfg = {}) :
        n_(validate_n(n, flow.size(), dist.size(), cfg)), config_(cfg),
        F_(std::move(flow)), D_(std::move(dist)), default_ws_(n_) {
        for (double v : F_) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite QAP flow");
        for (double v : D_) if (!std::isfinite(v)) throw std::invalid_argument("nonfinite QAP distance");
        for (int i = 0; i < n_ && sym_zero_diag_; ++i) {
            if (f_at(i, i) != 0.0 || d_at(i, i) != 0.0) sym_zero_diag_ = false;
            for (int j = i + 1; j < n_; ++j) {
                if (f_at(i, j) != f_at(j, i) || d_at(i, j) != d_at(j, i)) {
                    sym_zero_diag_ = false;
                    break;
                }
            }
        }
    }

    Workspace make_workspace() const { return Workspace(std::max(1, n_)); }
    std::size_t size() const noexcept { return n_; }
    bool is_symmetric_zero_diag() const noexcept { return sym_zero_diag_; }

    bool valid(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Qap::valid incompatible Workspace");
        if (x.size != std::size_t(n_)) return false;
        std::fill(ws.inv_b.begin(), ws.inv_b.end(), 0);
        for (int loc : x) {
            if (loc < 0 || loc >= n_ || ws.inv_b[loc]++) return false;
        }
        return true;
    }
    bool valid(ga::ConstGenes x) { return valid(x, default_ws_); }

    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t) const {
        validate_ws(ws, "Qap::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "Qap::initialize genome dimension mismatch");
        std::iota(x.begin(), x.end(), 0);
        rng.shuffle(x.data, x.size);
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    double evaluate(ga::ConstGenes x) const {
        validate_genes(x, "Qap::evaluate genome dimension mismatch");
        double sum = 0.0;
        for (int i = 0; i < n_; ++i) {
            const double* fi = F_.data() + std::size_t(i) * n_;
            const double* dpi = D_.data() + std::size_t(x[i]) * n_;
            for (int j = 0; j < n_; ++j) sum += fi[j] * dpi[x[j]];
        }
        return sum;
    }
    double evaluate(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Qap::evaluate incompatible Workspace");
        return evaluate(x);
    }

    // Exact O(n) swap cost difference: evaluate(x with r<->s) - evaluate(x), general asymmetric + diagonal formula.
    double swap_delta(ga::ConstGenes x, int r, int s) const {
        validate_genes(x, "Qap::swap_delta genome dimension mismatch");
        if (r < 0 || r >= n_ || s < 0 || s >= n_)
            throw std::invalid_argument("Qap::swap_delta index out of range");
        if (r == s) return 0.0;
        const int pr = x[r], ps = x[s];
        if (sym_zero_diag_) {
            double acc = 0.0;
            const double* fr = F_.data() + std::size_t(r) * n_;
            const double* fs = F_.data() + std::size_t(s) * n_;
            const double* dpr = D_.data() + std::size_t(pr) * n_;
            const double* dps = D_.data() + std::size_t(ps) * n_;
            for (int k = 0; k < n_; ++k) if (k != r && k != s) {
                acc += (fr[k] - fs[k]) * (dps[x[k]] - dpr[x[k]]);
            }
            return 2.0 * acc;
        }
        double acc = (f_at(r, r) - f_at(s, s)) * (d_at(ps, ps) - d_at(pr, pr))
                   + (f_at(r, s) - f_at(s, r)) * (d_at(ps, pr) - d_at(pr, ps));
        for (int k = 0; k < n_; ++k) if (k != r && k != s) {
            const int pk = x[k];
            acc += (f_at(k, r) - f_at(k, s)) * (d_at(pk, ps) - d_at(pk, pr))
                 + (f_at(r, k) - f_at(s, k)) * (d_at(ps, pk) - d_at(pr, pk));
        }
        return acc;
    }

    std::uint64_t hash(ga::ConstGenes x) const {
        validate_genes(x, "Qap::hash genome dimension mismatch");
        std::uint64_t h = UINT64_C(0x517cc1b727220a95);
        for (int i = 0; i < n_; ++i)
            h ^= ga::mix64((static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint32_t>(x[i]));
        return h ? h : 1;
    }

    // Permutation Path-Relinking from parent A towards guide parent B with incremental O(n) delta evaluation!
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        validate_ws(ws, "Qap::recombine incompatible Workspace");
        validate_genes(a, "Qap::recombine genome a dimension mismatch");
        validate_genes(b, "Qap::recombine genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Qap::recombine output genome dimension mismatch");
        if (n_ < 3 || budget.stopped()) { ga::copy(a, out); return; }
        std::copy(a.begin(), a.end(), ws.cur.begin());
        for (int i = 0; i < n_; ++i) ws.inv_b[ws.cur[i]] = i;

        std::iota(ws.order.begin(), ws.order.end(), 0);
        rng.shuffle(ws.order.data(), std::size_t(n_));

        double cur_cost = 0.0;
        for (int i = 0; i < n_; ++i) {
            if (!budget.tick()) { ga::copy(a, out); return; }
            const double* fi = F_.data() + std::size_t(i) * n_;
            const double* dpi = D_.data() + std::size_t(a[i]) * n_;
            for (int j = 0; j < n_; ++j) cur_cost += fi[j] * dpi[a[j]];
        }
        double best_interior = std::numeric_limits<double>::infinity();
        bool found_interior = false;

        int diff_left = 0;
        for (int i = 0; i < n_; ++i) if (ws.cur[i] != b[i]) ++diff_left;

        for (int step = 0; step < n_ && diff_left > 2; ++step) {
            const int i = ws.order[step];
            if (ws.cur[i] == b[i]) continue;
            if (!budget.tick()) break;
            const int j = ws.inv_b[b[i]];
            assert(j != i);
            cur_cost += swap_delta({ws.cur.data(), std::size_t(n_)}, i, j);
            const int loc_i = ws.cur[i], loc_j = ws.cur[j];
            std::swap(ws.cur[i], ws.cur[j]);
            ws.inv_b[loc_i] = j;
            ws.inv_b[loc_j] = i;
            --diff_left;
            if (ws.cur[j] == b[j]) --diff_left;
            ++ws.pr_moves;

            if (diff_left >= 1 && cur_cost < best_interior) {
                best_interior = cur_cost;
                std::copy(ws.cur.begin(), ws.cur.end(), out.begin());
                found_interior = true;
            }
        }

        if (!found_interior) {
            ga::copy(a, out);
            // Apply a true k-cycle shift over k distinct indices (guaranteed non-identity).
            const int kicks = std::max(2, std::min(4, n_ / 4));
            std::iota(ws.order.begin(), ws.order.end(), 0);
            for (int k = 0; k < kicks; ++k) {
                const int pick = k + int(rng.index(std::size_t(n_ - k)));
                std::swap(ws.order[k], ws.order[pick]);
            }
            const int saved = out[ws.order[0]];
            for (int k = 0; k + 1 < kicks; ++k) out[ws.order[k]] = out[ws.order[k + 1]];
            out[ws.order[kicks - 1]] = saved;
        } else if (rng.unit() < config_.mutation * 0.30) {
            const int i = int(rng.index(n_)), j = (i + 1 + int(rng.index(n_ - 1))) % n_;
            std::swap(out[i], out[j]);
        }
    }

    // Populate full upper-triangular swap delta matrix ws.delta[r*n + s] (r < s).
    bool init_delta_matrix(ga::ConstGenes x, Workspace& ws, ga::Budget& budget) const {
        validate_ws(ws, "Qap::init_delta_matrix incompatible Workspace");
        validate_genes(x, "Qap::init_delta_matrix genome dimension mismatch");
        for (int r = 0; r < n_; ++r) {
            for (int s = r + 1; s < n_; ++s) {
                if (!budget.tick()) return false;
                ws.delta[std::size_t(r) * n_ + s] = swap_delta(x, r, s);
            }
        }
        return true;
    }

    // Exact O(n^2) incremental update of ws.delta after swapping positions u and v in x (x already reflects the swap).
    // Works for BOTH symmetric zero-diagonal AND arbitrary asymmetric / non-zero-diagonal matrices F, D.
    bool update_delta_after_swap(ga::ConstGenes x, int u, int v, Workspace& ws, ga::Budget& budget) const {
        validate_ws(ws, "Qap::update_delta_after_swap incompatible Workspace");
        validate_genes(x, "Qap::update_delta_after_swap genome dimension mismatch");
        if (u < 0 || u >= n_ || v < 0 || v >= n_)
            throw std::invalid_argument("Qap::update_delta_after_swap index out of range");
        const int qu = x[u], qv = x[v];
        const double* fu = F_.data() + std::size_t(u) * n_;
        const double* fv = F_.data() + std::size_t(v) * n_;
        const double* d_qu = D_.data() + std::size_t(qu) * n_;
        const double* d_qv = D_.data() + std::size_t(qv) * n_;

        // Branchless Rank-2 outer-product update over j in [i+1, n_):
        // All (u, k) and (v, k) entries touched at j == u or j == v are overwritten by exact O(n) swap_delta() below.
        if (sym_zero_diag_) {
            for (int k = 0; k < n_; ++k) {
                const double dfk = 2.0 * (fu[k] - fv[k]);
                const double ddk = d_qu[x[k]] - d_qv[x[k]];
                ws.df_row[k] = dfk;
                ws.dd_row[k] = ddk;
                ws.diag_scratch[k] = dfk * ddk;
            }
            for (int i = 0; i < n_; ++i) {
                if (i == u || i == v) continue;
                if (!budget.tick()) return false;
                const double dfi = ws.df_row[i], ddi = ws.dd_row[i], dii = ws.diag_scratch[i];
                double* row_i = ws.delta.data() + std::size_t(i) * n_;
                int j = i + 1;
#if defined(__AVX2__)
                const __m256d v_dfi = _mm256_set1_pd(dfi);
                const __m256d v_ddi = _mm256_set1_pd(ddi);
                const __m256d v_dii = _mm256_set1_pd(dii);
                for (; j + 4 <= n_; j += 4) {
                    __m256d cur = _mm256_loadu_pd(row_i + j);
                    const __m256d ddj = _mm256_loadu_pd(ws.dd_row.data() + j);
                    const __m256d dfj = _mm256_loadu_pd(ws.df_row.data() + j);
                    const __m256d dgj = _mm256_loadu_pd(ws.diag_scratch.data() + j);
#if defined(__FMA__)
                    cur = _mm256_fmadd_pd(v_dfi, ddj, cur);
                    cur = _mm256_fmadd_pd(v_ddi, dfj, cur);
#else
                    cur = _mm256_add_pd(cur, _mm256_mul_pd(v_dfi, ddj));
                    cur = _mm256_add_pd(cur, _mm256_mul_pd(v_ddi, dfj));
#endif
                    cur = _mm256_sub_pd(cur, _mm256_add_pd(v_dii, dgj));
                    _mm256_storeu_pd(row_i + j, cur);
                }
#endif
                for (; j < n_; ++j) {
                    row_i[j] += dfi * ws.dd_row[j] + ddi * ws.df_row[j] - dii - ws.diag_scratch[j];
                }
            }
        } else {
            for (int k = 0; k < n_; ++k) {
                const double dfr = fu[k] - fv[k];
                const double dfc = f_at(k, u) - f_at(k, v);
                const double ddr = d_qu[x[k]] - d_qv[x[k]];
                const double ddc = d_at(x[k], qu) - d_at(x[k], qv);
                ws.df_row[k] = dfr;
                ws.df_col[k] = dfc;
                ws.dd_row[k] = ddr;
                ws.dd_col[k] = ddc;
                ws.diag_scratch[k] = dfr * ddr + dfc * ddc;
            }
            for (int i = 0; i < n_; ++i) {
                if (i == u || i == v) continue;
                if (!budget.tick()) return false;
                const double dfri = ws.df_row[i], dfci = ws.df_col[i];
                const double ddri = ws.dd_row[i], ddci = ws.dd_col[i];
                const double dii = ws.diag_scratch[i];
                double* row_i = ws.delta.data() + std::size_t(i) * n_;
                int j = i + 1;
#if defined(__AVX2__)
                const __m256d v_dfri = _mm256_set1_pd(dfri), v_ddri = _mm256_set1_pd(ddri);
                const __m256d v_dfci = _mm256_set1_pd(dfci), v_ddci = _mm256_set1_pd(ddci);
                const __m256d v_dii = _mm256_set1_pd(dii);
                for (; j + 4 <= n_; j += 4) {
                    __m256d cur = _mm256_loadu_pd(row_i + j);
                    const __m256d ddrj = _mm256_loadu_pd(ws.dd_row.data() + j);
                    const __m256d dfrj = _mm256_loadu_pd(ws.df_row.data() + j);
                    const __m256d ddcj = _mm256_loadu_pd(ws.dd_col.data() + j);
                    const __m256d dfcj = _mm256_loadu_pd(ws.df_col.data() + j);
                    const __m256d dgj = _mm256_loadu_pd(ws.diag_scratch.data() + j);
#if defined(__FMA__)
                    cur = _mm256_fmadd_pd(v_dfri, ddrj, cur);
                    cur = _mm256_fmadd_pd(v_ddri, dfrj, cur);
                    cur = _mm256_fmadd_pd(v_dfci, ddcj, cur);
                    cur = _mm256_fmadd_pd(v_ddci, dfcj, cur);
#else
                    cur = _mm256_add_pd(cur, _mm256_mul_pd(v_dfri, ddrj));
                    cur = _mm256_add_pd(cur, _mm256_mul_pd(v_ddri, dfrj));
                    cur = _mm256_add_pd(cur, _mm256_mul_pd(v_dfci, ddcj));
                    cur = _mm256_add_pd(cur, _mm256_mul_pd(v_ddci, dfcj));
#endif
                    cur = _mm256_sub_pd(cur, _mm256_add_pd(v_dii, dgj));
                    _mm256_storeu_pd(row_i + j, cur);
                }
#endif
                for (; j < n_; ++j) {
                    row_i[j] += dfri * ws.dd_row[j] + ddri * ws.df_row[j]
                              + dfci * ws.dd_col[j] + ddci * ws.df_col[j]
                              - dii - ws.diag_scratch[j];
                }
            }
        }
        for (int k = 0; k < n_; ++k) {
            if (!budget.tick()) return false;
            if (k != u) {
                const int a = std::min(u, k), b = std::max(u, k);
                ws.delta[std::size_t(a) * n_ + b] = swap_delta(x, a, b);
            }
            if (k != v && k != u) {
                const int a = std::min(v, k), b = std::max(v, k);
                ws.delta[std::size_t(a) * n_ + b] = swap_delta(x, a, b);
            }
        }
        return true;
    }

    // Zero-allocation Breakout Local Search (Benlic & Hao) with drift-safe periodic exact delta resynchronization.
    void breakout_local_search(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng,
                               ga::Budget& budget, int max_escapes) const {
        validate_ws(ws, "Qap::breakout_local_search incompatible Workspace");
        validate_genes(ga::readonly(x), "Qap::breakout_local_search genome dimension mismatch");
        if (n_ < 2 || max_escapes < 0) return;
        std::fill(ws.tabu.begin(), ws.tabu.end(), 0);
        if (!init_delta_matrix(ga::readonly(x), ws, budget)) return;
        ++ws.exact_resyncs;

        double cur_cost = evaluate(ga::readonly(x));
        double best_cost = cur_cost;
        std::copy(x.begin(), x.end(), ws.best_x.begin());

        const int L_min = std::max(2, n_ / 10);
        const int L_max = std::max(4, n_ / 3);
        const int base_tenure = std::max(2, std::min(config_.tabu_tenure, n_ - 1));
        int L = L_min, omega = 0, step_id = 0;

        auto apply_swap = [&](int u, int v, double d_val, bool& ok_budget) -> bool {
            const int pu_old = x[u], pv_old = x[v];
            std::swap(x[u], x[v]);
            cur_cost += d_val;
            ++ws.swaps;
            ++step_id;
            ws.tabu[std::size_t(u) * n_ + pu_old] = step_id + base_tenure + int(rng.index(4));
            ws.tabu[std::size_t(v) * n_ + pv_old] = step_id + base_tenure + int(rng.index(4));

            bool hit_best = false;
            if (cur_cost < best_cost - 1e-9 * (1.0 + std::abs(best_cost))) {
                const double exact_c = evaluate(ga::readonly(x));
                cur_cost = exact_c;
                if (exact_c < best_cost - 1e-10) {
                    best_cost = exact_c;
                    std::copy(x.begin(), x.end(), ws.best_x.begin());
                    omega = 0;
                    L = L_min;
                    hit_best = true;
                }
            }
            if ((step_id & 2047) == 0) {
                cur_cost = evaluate(ga::readonly(x));
                ++ws.exact_resyncs;
                ok_budget = init_delta_matrix(ga::readonly(x), ws, budget);
            } else {
                ok_budget = update_delta_after_swap(ga::readonly(x), u, v, ws, budget);
            }
            return hit_best;
        };

        for (int esc = 0; esc <= max_escapes && !budget.stopped(); ++esc) {
            // 1. Steepest descent to a verified 2-exchange local minimum
            while (!budget.stopped()) {
                const double eps = -1e-9 * (1.0 + std::abs(cur_cost));
                double best_d = eps;
                int br = -1, bs = -1;
                for (int r = 0; r < n_; ++r) {
                    if (!budget.tick()) goto finish_bls;
                    const double* d_row = ws.delta.data() + std::size_t(r) * n_;
                    for (int s = r + 1; s < n_; ++s) {
                        if (d_row[s] < best_d) { best_d = d_row[s]; br = r; bs = s; }
                    }
                }
                if (br < 0) break;
                if (best_d > -1e-6 * (1.0 + std::abs(cur_cost))) {
                    const double exact_d = swap_delta(ga::readonly(x), br, bs);
                    if (exact_d >= eps) {
                        cur_cost = evaluate(ga::readonly(x));
                        ++ws.exact_resyncs;
                        if (!init_delta_matrix(ga::readonly(x), ws, budget)) goto finish_bls;
                        continue;
                    }
                    best_d = exact_d;
                }
                bool ok = true;
                (void)apply_swap(br, bs, best_d, ok);
                if (!ok) goto finish_bls;
            }
            if (esc == max_escapes || budget.stopped()) break;

            // 2. Adaptive directed-tabu / random-jump perturbation
            ++ws.bls_escapes;
            if (++omega > 4) { L = std::min(L_max, L + 1); omega = 0; }
            const bool random_jump = (rng.unit() < 0.15) || (n_ == 2);
            for (int p = 0; p < L && !budget.stopped(); ++p) {
                int br = -1, bs = -1;
                if (random_jump) {
                    if (!budget.tick()) goto finish_bls;
                    br = int(rng.index(std::size_t(n_)));
                    bs = int(rng.index(std::size_t(n_ - 1)));
                    if (bs >= br) ++bs;
                    if (br > bs) std::swap(br, bs);
                } else {
                    double best_d = std::numeric_limits<double>::infinity();
                    for (int r = 0; r < n_; ++r) {
                        if (!budget.tick()) goto finish_bls;
                        const double* d_row = ws.delta.data() + std::size_t(r) * n_;
                        for (int s = r + 1; s < n_; ++s) {
                            const double d = d_row[s];
                            const bool is_tabu = (ws.tabu[std::size_t(r) * n_ + x[s]] > step_id) &&
                                                 (ws.tabu[std::size_t(s) * n_ + x[r]] > step_id);
                            const bool aspires = (cur_cost + d < best_cost - 1e-10);
                            if ((!is_tabu || aspires) && d < best_d) { best_d = d; br = r; bs = s; }
                        }
                    }
                }
                if (br < 0) break;
                bool ok = true;
                const bool hit_best = apply_swap(br, bs, ws.delta[std::size_t(br) * n_ + bs], ok);
                if (!ok) goto finish_bls;
                if (hit_best) break;
            }
        }
finish_bls:
        std::copy(ws.best_x.begin(), ws.best_x.end(), x.begin());
        cost = best_cost;
    }
    void breakout_local_search(ga::Genes x, double& cost, ga::Random& rng, ga::Budget& budget, int max_escapes) {
        breakout_local_search(x, cost, default_ws_, rng, budget, max_escapes);
    }

    // Taillard Robust Tabu Search polish with exact O(n^2) incremental delta matrix update for all QAP instances.
    void improve(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        validate_ws(ws, "Qap::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "Qap::improve genome dimension mismatch");
        if (n_ < 2) return;
        if (config_.bls_escapes > 0) {
            breakout_local_search(x, cost, ws, rng, budget, config_.bls_escapes);
            return;
        }
        if (config_.tabu_steps == 0) return;
        std::fill(ws.tabu.begin(), ws.tabu.end(), 0);
        if (!init_delta_matrix(ga::readonly(x), ws, budget)) return;

        const double initial_cost = evaluate(ga::readonly(x));
        double cur_cost = initial_cost;
        double best_cost = initial_cost;
        std::copy(x.begin(), x.end(), ws.best_x.begin());

        const int steps = std::min(config_.tabu_steps, std::max(16, n_ * 3));
        const int base_tenure = std::max(2, std::min(config_.tabu_tenure, n_ - 1));

        for (int iter = 1; iter <= steps && !budget.stopped(); ++iter) {
            int best_r = -1, best_s = -1;
            double best_d = std::numeric_limits<double>::infinity();

            for (int r = 0; r < n_; ++r) {
                const double* d_row = ws.delta.data() + std::size_t(r) * n_;
                for (int s = r + 1; s < n_; ++s) {
                    if (!budget.tick()) goto finish_tabu;
                    const double d = d_row[s];
                    const bool is_tabu = (ws.tabu[std::size_t(r) * n_ + x[s]] > iter) &&
                                         (ws.tabu[std::size_t(s) * n_ + x[r]] > iter);
                    const bool aspires = (cur_cost + d < best_cost - 1e-10);
                    if ((!is_tabu || aspires) && d < best_d) {
                        best_d = d;
                        best_r = r;
                        best_s = s;
                    }
                }
            }
            if (best_r < 0) break;

            // Stop tabu ascent early once strictly locally optimal for fast memetic throughput
            if (best_d >= -1e-10 && iter > n_) break;

            const int u = best_r, v = best_s;
            const int pu_old = x[u], pv_old = x[v];
            std::swap(x[u], x[v]);
            cur_cost += best_d;
            ++ws.swaps;

            ws.tabu[std::size_t(u) * n_ + pu_old] = iter + base_tenure + int(rng.index(4));
            ws.tabu[std::size_t(v) * n_ + pv_old] = iter + base_tenure + int(rng.index(4));

            if (cur_cost < best_cost - 1e-10) {
                const double exact_c = evaluate(ga::readonly(x));
                cur_cost = exact_c;
                if (exact_c < best_cost) {
                    best_cost = exact_c;
                    std::copy(x.begin(), x.end(), ws.best_x.begin());
                }
            }

            if (iter == steps) break;
            if (!update_delta_after_swap(ga::readonly(x), u, v, ws, budget)) goto finish_tabu;
        }
finish_tabu:
        std::copy(ws.best_x.begin(), ws.best_x.end(), x.begin());
        cost = best_cost;
    }
    void improve(ga::Genes x, double& cost, ga::Random& rng, ga::Budget& budget) {
        improve(x, cost, default_ws_, rng, budget);
    }
};

} // namespace problems
