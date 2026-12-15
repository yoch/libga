#pragma once
#include "ga/core.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

namespace problems {

struct MaxCutEdge { int u, v; double weight; };

struct WeightedClause {
    double weight;
    std::vector<int> lits; // Nonzero 1-based signed literals: +v for x_{v-1}=1, -v for x_{v-1}=0
};

struct MaxSatConfig {
    bool partition_crossover = true;
    double walk_noise = 0.30;
    int tabu_tenure = 5;
    int max_flips = 256;
    double mutation = 0.02;
};

// Gray-box Weighted MAX-kSAT & Max-Cut adapter (ga::Objective::maximize satisfied weight):
// - Linear-time Partition Crossover (PX, Tinos, Whitley & Chicano) directly over the bipartite
//   variable-clause CSR (ignoring clauses already satisfied by shared variables a[v] == b[v]),
//   selecting the exact global optimum among all 2^q independent component combinations.
// - Incremental WalkSAT / Tabu local search maintaining sat_count[c] and flip_gain[v] in O(deg(v)) per flip.
// Zero heap allocations inside run().
class MaxSat {
    int n_, m_;
    MaxSatConfig config_;
    double total_weight_ = 0.0;
    double const_sat_weight_ = 0.0;
    double eps_scale_ = 1e-12;
    // Flat CSR storage of clauses and literals
    std::vector<double> c_weight_;
    std::vector<int> c_lits_, c_start_;
    // Per-variable positive and negative clause occurrence lists (CSR)
    std::vector<int> pos_clauses_, pos_start_;
    std::vector<int> neg_clauses_, neg_start_;

public:
    struct Workspace {
        std::vector<int> sat_count, unsat_list, unsat_pos, tabu;
        std::vector<double> flip_gain, comp_gain;
        std::vector<int> comp, bfs_q;
        std::vector<std::uint32_t> seen_clause;
        int unsat_cnt = 0;
        std::uint32_t stamp = 1;
        std::uint64_t px_calls = 0, px_success = 0, px_components = 0, flips = 0;

        Workspace(int n, int m) :
            sat_count(m, 0), unsat_list(m, 0), unsat_pos(m, -1), tabu(n, 0),
            flip_gain(n, 0.0), comp_gain(n, 0.0),
            comp(n, -1), bfs_q(n, 0), seen_clause(m, 0) {}
    };

private:
    Workspace default_ws_;

    static int validate_vars(int num_vars) {
        if (num_vars < 1) throw std::invalid_argument("MaxSat requires num_vars >= 1");
        return num_vars;
    }

    static int lit_var(int lit) noexcept {
        return (lit > 0 ? lit : -lit) - 1;
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.seen_clause.begin(), ws.seen_clause.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

    static bool lit_true(int lit, ga::ConstGenes x) noexcept {
        return (lit > 0) ? (x[lit - 1] != 0) : (x[-lit - 1] == 0);
    }

public:
    MaxSat(int num_vars, std::vector<WeightedClause> const& clauses, MaxSatConfig cfg = {}) :
        n_(validate_vars(num_vars)), m_(0), config_(cfg), default_ws_(1, 1) {
        c_start_.push_back(0);
        std::vector<std::vector<int>> pos_tmp(n_), neg_tmp(n_);
        std::vector<int> clean;
        double max_w = 1.0;

        for (auto const& cl : clauses) {
            if (!std::isfinite(cl.weight) || cl.weight < 0.0)
                throw std::invalid_argument("MaxSat clause weights must be finite and >= 0");
            if (cl.weight == 0.0) continue;
            total_weight_ += cl.weight;
            max_w = std::max(max_w, cl.weight);
            if (cl.lits.empty()) continue; // Empty clause is permanently unsatisfied but counted in total_weight_
            clean.clear();
            bool tautology = false;
            for (int l : cl.lits) {
                if (l == 0 || l < -n_ || l > n_) throw std::invalid_argument("MaxSat literal out of range");
                for (int prev : clean) {
                    if (prev == -l) tautology = true;
                }
                if (std::find(clean.begin(), clean.end(), l) == clean.end()) clean.push_back(l);
            }
            if (tautology) {
                const_sat_weight_ += cl.weight;
                continue;
            }
            const int cid = m_++;
            c_weight_.push_back(cl.weight);
            for (int l : clean) {
                c_lits_.push_back(l);
                const int v = lit_var(l);
                if (l > 0) pos_tmp[v].push_back(cid);
                else neg_tmp[v].push_back(cid);
            }
            c_start_.push_back(int(c_lits_.size()));
        }
        eps_scale_ = 1e-12 * std::max(1.0, std::min(max_w, total_weight_));

        pos_start_.resize(n_ + 1, 0);
        neg_start_.resize(n_ + 1, 0);
        for (int v = 0; v < n_; ++v) {
            for (int c : pos_tmp[v]) pos_clauses_.push_back(c);
            pos_start_[v + 1] = int(pos_clauses_.size());
            for (int c : neg_tmp[v]) neg_clauses_.push_back(c);
            neg_start_[v + 1] = int(neg_clauses_.size());
        }
        default_ws_ = Workspace(n_, std::max(1, m_));
    }

    // Exact reduction of weighted Max-Cut on undirected edges (u, v, w >= 0) into Weighted MAX-2SAT:
    // Each edge {u, v} contributes two clauses (x_u OR x_v) and (NOT x_u OR NOT x_v) of weight w/2 each:
    // satisfied weight = w when cut, w/2 when uncut => sat_weight = 0.5 * cut_weight + 0.5 * sum(w).
    static MaxSat from_maxcut(int num_vertices, std::vector<MaxCutEdge> const& edges, MaxSatConfig cfg = {}) {
        std::vector<WeightedClause> cls;
        cls.reserve(edges.size() * 2);
        for (auto const& e : edges) {
            if (e.u < 0 || e.u >= num_vertices || e.v < 0 || e.v >= num_vertices || e.u == e.v || e.weight <= 0.0) continue;
            cls.push_back(WeightedClause{0.5 * e.weight, {e.u + 1, e.v + 1}});
            cls.push_back(WeightedClause{0.5 * e.weight, {-(e.u + 1), -(e.v + 1)}});
        }
        return MaxSat(num_vertices, cls, cfg);
    }

    Workspace make_workspace() const { return Workspace(n_, std::max(1, m_)); }
    std::size_t size() const noexcept { return n_; }
    int num_clauses() const noexcept { return m_; }
    double total_weight() const noexcept { return total_weight_; }

    void initialize(ga::Genes x, Workspace&, ga::Random& rng, std::size_t ordinal) const {
        if (ordinal == 0) {
            for (int v = 0; v < n_; ++v) {
                double wp = 0.0, wn = 0.0;
                for (int idx = pos_start_[v]; idx < pos_start_[v + 1]; ++idx) wp += c_weight_[pos_clauses_[idx]];
                for (int idx = neg_start_[v]; idx < neg_start_[v + 1]; ++idx) wn += c_weight_[neg_clauses_[idx]];
                x[v] = (wp >= wn) ? 1 : 0;
            }
            return;
        }
        for (int v = 0; v < n_; ++v) x[v] = int(rng.next() & 1);
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    double evaluate(ga::ConstGenes x) const noexcept {
        double sat_w = const_sat_weight_;
        for (int c = 0; c < m_; ++c) {
            const int s = c_start_[c], e = c_start_[c + 1];
            for (int k = s; k < e; ++k) {
                if (lit_true(c_lits_[k], x)) { sat_w += c_weight_[c]; break; }
            }
        }
        return sat_w;
    }
    double evaluate(ga::ConstGenes x, Workspace&) const noexcept { return evaluate(x); }

    std::uint64_t hash(ga::ConstGenes x) const noexcept {
        std::uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
        for (int v = 0; v < n_; ++v) if (x[v]) h ^= ga::mix64(static_cast<std::uint64_t>(v) + 1);
        return h ? h : 1;
    }

    // Exact Gray-Box Partition Crossover (PX) directly over the bipartite variable-clause CSR:
    // O(total literals) with zero clique materialization; skips clauses already satisfied by shared variables.
    bool partition_crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws,
                             ga::Budget* budget = nullptr) const {
        ga::copy(a, out);
        ++ws.px_calls;
        int n_diff = 0;
        for (int v = 0; v < n_; ++v) {
            if (a[v] != b[v]) { ws.comp[v] = -2; ++n_diff; }
            else ws.comp[v] = -1;
        }
        if (n_diff < 2 || m_ == 0) return false;

        const std::uint32_t st = next_stamp(ws);
        int num_comps = 0;
        for (int v = 0; v < n_; ++v) if (ws.comp[v] == -2) {
            if (budget && !budget->tick()) return false;
            int qh = 0, qt = 0;
            ws.bfs_q[qt++] = v;
            ws.comp[v] = num_comps;
            ws.comp_gain[num_comps] = 0.0;
            while (qh < qt) {
                const int u = ws.bfs_q[qh++];
                auto visit_clause = [&](int c) noexcept {
                    if (ws.seen_clause[c] == st) return;
                    ws.seen_clause[c] = st;
                    const int cs = c_start_[c], ce = c_start_[c + 1];
                    bool shared_sat = false, sa = false, sb = false;
                    for (int k = cs; k < ce; ++k) {
                        const int l = c_lits_[k];
                        const int w = lit_var(l);
                        if (ws.comp[w] == -1) {
                            if (lit_true(l, a)) { shared_sat = true; break; }
                        } else {
                            if (!sa && lit_true(l, a)) sa = true;
                            if (!sb && lit_true(l, b)) sb = true;
                        }
                    }
                    if (shared_sat) return; // Clause is satisfied identically by shared vars -> does not couple!
                    if (sa != sb) ws.comp_gain[num_comps] += sb ? c_weight_[c] : -c_weight_[c];
                    for (int k = cs; k < ce; ++k) {
                        const int w = lit_var(c_lits_[k]);
                        if (ws.comp[w] == -2) {
                            ws.comp[w] = num_comps;
                            ws.bfs_q[qt++] = w;
                        }
                    }
                };
                for (int idx = pos_start_[u]; idx < pos_start_[u + 1]; ++idx) visit_clause(pos_clauses_[idx]);
                for (int idx = neg_start_[u]; idx < neg_start_[u + 1]; ++idx) visit_clause(neg_clauses_[idx]);
            }
            ++num_comps;
        }
        if (num_comps < 2) return false;

        int taken_b = 0, taken_a = 0;
        for (int r = 0; r < num_comps; ++r) {
            if (ws.comp_gain[r] > eps_scale_) ++taken_b;
            else ++taken_a;
        }
        ws.px_components += static_cast<std::uint64_t>(num_comps);
        for (int v = 0; v < n_; ++v) if (ws.comp[v] >= 0) {
            out[v] = (ws.comp_gain[ws.comp[v]] > eps_scale_) ? b[v] : a[v];
        }
        if (taken_b > 0 && taken_a > 0) {
            ++ws.px_success;
            return true;
        }
        return false;
    }
    bool partition_crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out) {
        return partition_crossover(a, b, out, default_ws_, nullptr);
    }

    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        if (config_.partition_crossover && partition_crossover(a, b, out, ws, &budget)) {
            return;
        }
        for (int v = 0; v < n_; ++v) {
            int bit = (rng.next() & 1) ? a[v] : b[v];
            if (rng.unit() < config_.mutation) bit ^= 1;
            out[v] = bit;
        }
    }

    // Incremental WalkSAT / Tabu search maintaining exact clause sat_count and variable flip_gain in O(deg(v)).
    void improve(ga::Genes x, double& score, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        if (m_ == 0 || budget.stopped()) { score = evaluate(ga::readonly(x)); return; }
        std::fill(ws.flip_gain.begin(), ws.flip_gain.end(), 0.0);
        std::fill(ws.tabu.begin(), ws.tabu.end(), 0);
        ws.unsat_cnt = 0;
        double cur_score = const_sat_weight_;

        auto push_unsat = [&](int c) noexcept {
            if (ws.unsat_pos[c] >= 0) return;
            ws.unsat_pos[c] = ws.unsat_cnt;
            ws.unsat_list[ws.unsat_cnt++] = c;
        };
        auto pop_unsat = [&](int c) noexcept {
            const int p = ws.unsat_pos[c];
            if (p < 0) return;
            const int last_c = ws.unsat_list[--ws.unsat_cnt];
            ws.unsat_list[p] = last_c;
            ws.unsat_pos[last_c] = p;
            ws.unsat_pos[c] = -1;
        };

        for (int c = 0; c < m_; ++c) {
            if ((c & 31) == 0 && !budget.tick()) return;
            ws.unsat_pos[c] = -1;
            int sc = 0, sole_var = -1;
            for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                const int l = c_lits_[k];
                if (lit_true(l, ga::readonly(x))) { ++sc; sole_var = lit_var(l); }
            }
            ws.sat_count[c] = sc;
            if (sc > 0) {
                cur_score += c_weight_[c];
                if (sc == 1) ws.flip_gain[sole_var] -= c_weight_[c];
            } else {
                push_unsat(c);
                for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                    ws.flip_gain[lit_var(c_lits_[k])] += c_weight_[c];
                }
            }
        }

        double best_sc = cur_score;
        std::copy(x.begin(), x.end(), ws.bfs_q.begin());

        auto flip_var = [&](int v) noexcept {
            const int old_val = x[v];
            x[v] = old_val ^ 1;
            cur_score += ws.flip_gain[v];
            ws.flip_gain[v] = -ws.flip_gain[v];

            const int make_s = (old_val == 0) ? pos_start_[v] : neg_start_[v];
            const int make_e = (old_val == 0) ? pos_start_[v + 1] : neg_start_[v + 1];
            for (int idx = make_s; idx < make_e; ++idx) {
                const int c = (old_val == 0) ? pos_clauses_[idx] : neg_clauses_[idx];
                const double w = c_weight_[c];
                const int prev_sc = ws.sat_count[c]++;
                if (prev_sc == 0) {
                    pop_unsat(c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (u != v) ws.flip_gain[u] -= w;
                    }
                } else if (prev_sc == 1) {
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int l = c_lits_[k];
                        const int u = lit_var(l);
                        if (u != v && lit_true(l, ga::readonly(x))) { ws.flip_gain[u] += w; break; }
                    }
                }
            }

            const int brk_s = (old_val == 1) ? pos_start_[v] : neg_start_[v];
            const int brk_e = (old_val == 1) ? pos_start_[v + 1] : neg_start_[v + 1];
            for (int idx = brk_s; idx < brk_e; ++idx) {
                const int c = (old_val == 1) ? pos_clauses_[idx] : neg_clauses_[idx];
                const double w = c_weight_[c];
                const int next_sc = --ws.sat_count[c];
                if (next_sc == 0) {
                    push_unsat(c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (u != v) ws.flip_gain[u] += w;
                    }
                } else if (next_sc == 1) {
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int l = c_lits_[k];
                        if (lit_true(l, ga::readonly(x))) { ws.flip_gain[lit_var(l)] -= w; break; }
                    }
                }
            }
        };

        const int max_steps = std::max(16, std::min(config_.max_flips, n_ * 4));
        for (int step = 1; step <= max_steps && ws.unsat_cnt > 0; ++step) {
            if (!budget.tick()) break;
            int chosen = -1;
            double best_g = eps_scale_;
            for (int v = 0; v < n_; ++v) {
                const double g = ws.flip_gain[v];
                if (g > best_g && (ws.tabu[v] <= step || cur_score + g > best_sc + eps_scale_)) {
                    best_g = g;
                    chosen = v;
                }
            }
            if (chosen < 0) {
                const int uc = ws.unsat_list[rng.index(std::size_t(ws.unsat_cnt))];
                const int cs = c_start_[uc], ce = c_start_[uc + 1];
                if (rng.unit() < config_.walk_noise) {
                    chosen = lit_var(c_lits_[cs + int(rng.index(std::size_t(ce - cs)))]);
                } else {
                    double best_ug = -std::numeric_limits<double>::infinity();
                    for (int k = cs; k < ce; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (ws.tabu[u] <= step && ws.flip_gain[u] > best_ug) {
                            best_ug = ws.flip_gain[u];
                            chosen = u;
                        }
                    }
                    if (chosen < 0) chosen = lit_var(c_lits_[cs + int(rng.index(std::size_t(ce - cs)))]);
                }
            }
            flip_var(chosen);
            ws.tabu[chosen] = step + config_.tabu_tenure + int(rng.index(3));
            ++ws.flips;
            if (cur_score > best_sc + eps_scale_) {
                best_sc = cur_score;
                std::copy(x.begin(), x.end(), ws.bfs_q.begin());
            }
        }

        std::copy(ws.bfs_q.begin(), ws.bfs_q.end(), x.begin());
        score = best_sc;
    }
    void improve(ga::Genes x, double& score, ga::Random& rng, ga::Budget& budget) {
        improve(x, score, default_ws_, rng, budget);
    }
};

} // namespace problems
