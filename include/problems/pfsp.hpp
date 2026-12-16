#pragma once
#include "ga/core.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace problems {

struct PfspConfig {
    int ig_destruction = 4;       // Number of jobs removed/reinserted in Ruiz-Stuetzle Iterated Greedy
    bool local_search = true;     // Cached-prefix/suffix Taillard O(n*m)-per-job Insertion Local Search
    bool swap_polish = false;     // Legacy adjacent swap polish (subsumed by exhaustive 1-job insertion; disabled by default)
    bool sjox_crossover = true;   // Similar Job Order Crossover (SJOX)
    double mutation = 0.25;
    int max_ls_passes = 0;        // 0 = full convergence; >0 = cap insertion LS passes per offspring
};

// Permutation Flowshop Scheduling Problem (PFSP, Taillard instances: minimize makespan C_max):
// - NEH (Nawaz-Enscore-Ham) O(n^2 * m) constructive heuristic + randomized NEH tie/window initialization
// - Exact Taillard O(L * m) bidirectional acceleration (heads e, tails q, completion f) evaluating
//   all (L + 1) insertion slots of a job in O(L * m) instead of O(L^2 * m)
// - Exhaustive Taillard-accelerated 1-job insertion local search + optional adjacent swap polish
// - Similar Job Order Crossover (SJOX) + Ruiz-Stuetzle Iterated Greedy (IG) destruction (O(n) index reset + O(d) partial Fisher-Yates) & NEH-reconstruction
// Zero heap allocations inside run(); const-safe with Workspace for concurrent multi-thread sharing.
class Pfsp {
    int n_, m_;
    PfspConfig config_;
    std::vector<int> proc_;      // Flat [job * m_ + machine] processing times
    std::vector<int> neh_order_; // Jobs sorted by non-increasing total processing time

public:
    struct Workspace {
        std::vector<int> heads, tails, full_heads, full_tails, comp;
        std::vector<int> seq, pos_of, order, removed;
        std::vector<std::uint32_t> seen;
        int problem_n = 0, problem_m = 0;
        std::uint32_t stamp = 1;
        std::uint64_t insert_evals = 0, local_moves = 0, ig_kicks = 0;

        Workspace(int n, int m) :
            heads(std::size_t((n >= 1 && n <= 2000 && m >= 1 && m <= 500
                                   ? n : throw std::invalid_argument("Pfsp::Workspace requires n in 1..2000 and m in 1..500")) + 2) * m, 0),
            tails(std::size_t(n + 2) * m, 0),
            full_heads(std::size_t(n + 2) * m, 0),
            full_tails(std::size_t(n + 2) * m, 0),
            comp(m, 0),
            seq(n + 1, 0), pos_of(n, 0), order(n, 0), removed(n, 0), seen(n, 0),
            problem_n(n), problem_m(m) {}
    };

private:
    Workspace default_ws_;

    static int validate_dims(int n, int m, std::size_t sz, PfspConfig const& cfg) {
        if (n < 1 || n > 2000 || m < 1 || m > 500 || sz != std::size_t(n) * m ||
            cfg.ig_destruction < 0 || cfg.max_ls_passes < 0 ||
            !std::isfinite(cfg.mutation) || cfg.mutation < 0.0 || cfg.mutation > 1.0)
            throw std::invalid_argument("invalid PFSP dimensions or configuration");
        return n;
    }
    void validate_ws(Workspace const& ws, const char* ctx) const {
        if (ws.problem_n != n_ || ws.problem_m != m_ ||
            ws.heads.size() != std::size_t(n_ + 2) * std::size_t(m_) ||
            ws.tails.size() != std::size_t(n_ + 2) * std::size_t(m_) ||
            ws.comp.size() != std::size_t(m_) ||
            ws.seen.size() != std::size_t(n_))
            throw std::invalid_argument(ctx);
    }
    void validate_genes(ga::ConstGenes x, const char* ctx) const {
        if (x.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument(ctx);
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.seen.begin(), ws.seen.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

    const int* job_row(int job) const noexcept { return proc_.data() + std::size_t(job) * m_; }

    // Taillard O(L * m) kernel: given seq[0..L-1] (L >= 0), find best insertion index pos in [0..L] for job u
    // minimizing C_max, insert u in place into seq (making length L + 1), and return the best makespan.
    int taillard_best_insert(int* seq, int L, int u, Workspace& ws, int* best_pos_out = nullptr) const noexcept {
        ++ws.insert_evals;
        const int* pu = job_row(u);
        if (L == 0) {
            seq[0] = u;
            if (best_pos_out) *best_pos_out = 0;
            int sum = 0;
            for (int j = 0; j < m_; ++j) sum += pu[j];
            return sum;
        }

        // 1. Forward heads e[pos][j] for pos = 0 .. L - 1
        for (int pos = 0; pos < L; ++pos) {
            const int* pj = job_row(seq[pos]);
            int* eh = ws.heads.data() + std::size_t(pos) * m_;
            const int* eprev = (pos > 0) ? (ws.heads.data() + std::size_t(pos - 1) * m_) : nullptr;
            int prev_m = 0;
            for (int j = 0; j < m_; ++j) {
                const int up = eprev ? eprev[j] : 0;
                const int val = (up > prev_m ? up : prev_m) + pj[j];
                eh[j] = val;
                prev_m = val;
            }
        }

        // 2. Backward tails q[pos][j] for pos = L - 1 .. 0 (q[L][j] = 0)
        std::fill(ws.tails.begin() + std::size_t(L) * m_, ws.tails.begin() + std::size_t(L + 1) * m_, 0);
        for (int pos = L - 1; pos >= 0; --pos) {
            const int* pj = job_row(seq[pos]);
            int* qt = ws.tails.data() + std::size_t(pos) * m_;
            const int* qnext = ws.tails.data() + std::size_t(pos + 1) * m_;
            int next_m = 0;
            for (int j = m_ - 1; j >= 0; --j) {
                const int dn = qnext[j];
                const int val = (dn > next_m ? dn : next_m) + pj[j];
                qt[j] = val;
                next_m = val;
            }
        }

        // 3. Evaluate all pos = 0 .. L in O(m) each
        int best_cmax = std::numeric_limits<int>::max();
        int best_pos = 0;
        for (int pos = 0; pos <= L; ++pos) {
            const int* eprev = (pos > 0) ? (ws.heads.data() + std::size_t(pos - 1) * m_) : nullptr;
            const int* qt = ws.tails.data() + std::size_t(pos) * m_;
            int prev_f = 0;
            int cmax = 0;
            for (int j = 0; j < m_; ++j) {
                const int up = eprev ? eprev[j] : 0;
                const int fj = (up > prev_f ? up : prev_f) + pu[j];
                prev_f = fj;
                const int path_len = fj + qt[j];
                if (path_len > cmax) cmax = path_len;
            }
            if (cmax < best_cmax) {
                best_cmax = cmax;
                best_pos = pos;
            }
        }

        for (int t = L; t > best_pos; --t) seq[t] = seq[t - 1];
        seq[best_pos] = u;
        if (best_pos_out) *best_pos_out = best_pos;
        return best_cmax;
    }

public:
    Pfsp(int n_jobs, int n_machines, std::vector<int> processing_job_major, PfspConfig cfg = {}) :
        n_(validate_dims(n_jobs, n_machines, processing_job_major.size(), cfg)),
        m_(n_machines), config_(cfg), proc_(std::move(processing_job_major)),
        neh_order_(n_), default_ws_(n_, m_) {
        std::int64_t total_all = 0;
        for (int p : proc_) {
            if (p < 0 || p > 1000000) throw std::invalid_argument("PFSP processing time out of range 0..1000000");
            total_all += p;
        }
        if (total_all > std::numeric_limits<int>::max() / 2)
            throw std::invalid_argument("PFSP total processing time overflows 32-bit int");

        std::vector<std::int64_t> totals(n_, 0);
        for (int i = 0; i < n_; ++i) {
            for (int j = 0; j < m_; ++j) totals[i] += job_row(i)[j];
            neh_order_[i] = i;
        }
        std::sort(neh_order_.begin(), neh_order_.end(), [&](int a, int b) {
            return totals[a] == totals[b] ? a < b : totals[a] > totals[b];
        });
    }

    Workspace make_workspace() const { return Workspace(n_, m_); }
    std::size_t size() const noexcept { return n_; }
    int num_machines() const noexcept { return m_; }

    bool valid(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Pfsp::valid incompatible Workspace");
        if (x.size != std::size_t(n_)) return false;
        const std::uint32_t st = next_stamp(ws);
        for (int u : x) {
            if (u < 0 || u >= n_ || ws.seen[u] == st) return false;
            ws.seen[u] = st;
        }
        return true;
    }
    bool valid(ga::ConstGenes x) { return valid(x, default_ws_); }

    int makespan(const int* perm, int len, Workspace& ws) const {
        validate_ws(ws, "Pfsp::makespan incompatible Workspace");
        if (len < 0 || len > n_ || (len > 0 && perm == nullptr))
            throw std::invalid_argument("Pfsp::makespan invalid length or pointer");
        if (len == 0) return 0;
        std::fill(ws.comp.begin(), ws.comp.end(), 0);
        for (int i = 0; i < len; ++i) {
            const int* pj = job_row(perm[i]);
            ws.comp[0] += pj[0];
            for (int j = 1; j < m_; ++j) {
                ws.comp[j] = (ws.comp[j] > ws.comp[j - 1] ? ws.comp[j] : ws.comp[j - 1]) + pj[j];
            }
        }
        return ws.comp[m_ - 1];
    }

    int insert_best_position(ga::Genes seq_out, int current_len, int job, Workspace& ws) const {
        validate_ws(ws, "Pfsp::insert_best_position incompatible Workspace");
        if (current_len < 0 || current_len >= n_ || seq_out.size <= static_cast<std::size_t>(current_len) ||
            job < 0 || job >= n_)
            throw std::invalid_argument("Pfsp::insert_best_position invalid length, buffer or job");
        return taillard_best_insert(seq_out.data, current_len, job, ws);
    }

    double evaluate(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Pfsp::evaluate incompatible Workspace");
        validate_genes(x, "Pfsp::evaluate genome dimension mismatch");
        return double(makespan(x.data, n_, ws));
    }
    double evaluate(ga::ConstGenes x) { return evaluate(x, default_ws_); }

    std::uint64_t hash(ga::ConstGenes x) const {
        validate_genes(x, "Pfsp::hash genome dimension mismatch");
        std::uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
        for (int i = 0; i < n_; ++i)
            h ^= ga::mix64((static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint32_t>(x[i]));
        return h ? h : 1;
    }

    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
        validate_ws(ws, "Pfsp::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "Pfsp::initialize genome dimension mismatch");
        if (ordinal % 6 == 5) {
            std::iota(x.begin(), x.end(), 0);
            rng.shuffle(x.data, x.size);
            return;
        }
        std::copy(neh_order_.begin(), neh_order_.end(), ws.order.begin());
        if (ordinal > 0 && n_ > 2) {
            const int swaps = std::min(n_, 2 + int(ordinal % 7));
            for (int s = 0; s < swaps; ++s) {
                const int i = int(rng.index(n_ - 1));
                const int span = std::min(n_ - 1 - i, 1 + int(rng.index(4)));
                std::swap(ws.order[i], ws.order[i + span]);
            }
        }
        for (int len = 0; len < n_; ++len) {
            taillard_best_insert(ws.seq.data(), len, ws.order[len], ws);
        }
        std::copy(ws.seq.begin(), ws.seq.begin() + n_, x.begin());
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        validate_ws(ws, "Pfsp::recombine incompatible Workspace");
        validate_genes(a, "Pfsp::recombine genome a dimension mismatch");
        validate_genes(b, "Pfsp::recombine genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Pfsp::recombine output genome dimension mismatch");
        if (n_ < 3) { ga::copy(a, out); return; }

        if (config_.sjox_crossover && (rng.next() & 1) == 0) {
            const std::uint32_t st = next_stamp(ws);
            std::fill(out.begin(), out.end(), -1);
            for (int i = 0; i < n_; ++i) {
                if (a[i] == b[i]) { out[i] = a[i]; ws.seen[a[i]] = st; }
            }
            int c1 = int(rng.index(n_)), c2 = int(rng.index(n_));
            if (c1 > c2) std::swap(c1, c2);
            for (int i = 0; i < c1; ++i) if (out[i] < 0) { out[i] = a[i]; ws.seen[a[i]] = st; }
            for (int i = c2 + 1; i < n_; ++i) if (out[i] < 0) { out[i] = a[i]; ws.seen[a[i]] = st; }
            int pb = 0;
            for (int i = c1; i <= c2; ++i) if (out[i] < 0) {
                while (pb < n_ && ws.seen[b[pb]] == st) ++pb;
                assert(pb < n_);
                out[i] = b[pb];
                ws.seen[b[pb]] = st;
            }
        } else {
            ga::copy(a, out);
        }

        if (config_.ig_destruction > 0 && (std::equal(out.begin(), out.end(), a.begin()) || rng.unit() < config_.mutation)) {
            const int d = std::min(n_ - 1, std::max(1, config_.ig_destruction));
            const std::uint32_t st = next_stamp(ws);
            std::iota(ws.order.begin(), ws.order.end(), 0);
            for (int r = 0; r < d; ++r) {
                const int pick = r + int(rng.index(std::size_t(n_ - r)));
                std::swap(ws.order[r], ws.order[pick]);
                const int job = out[ws.order[r]];
                ws.seen[job] = st;
                ws.removed[r] = job;
            }
            int len = 0;
            for (int i = 0; i < n_; ++i) if (ws.seen[out[i]] != st) ws.seq[len++] = out[i];
            for (int r = 0; r < d; ++r) {
                if (!budget.tick()) {
                    for (int rem_i = r; rem_i < d; ++rem_i) ws.seq[len++] = ws.removed[rem_i];
                    break;
                }
                taillard_best_insert(ws.seq.data(), len++, ws.removed[r], ws);
            }
            assert(len == n_);
            std::copy(ws.seq.begin(), ws.seq.begin() + n_, out.begin());
            ++ws.ig_kicks;
        } else if (config_.ig_destruction <= 0 && (std::equal(out.begin(), out.end(), a.begin()) || rng.unit() < config_.mutation)) {
            const int i = int(rng.index(n_)), j = int(rng.index(n_));
            std::swap(out[i], out[j]);
        }
    }

    // MoveObserver (ProbeObserver) receives (u, old_pos, best_pos, old_cmax, new_cmax, examined_pos, pruned_pos, ws)
    // right after each job insertion probe is evaluated & applied (and its cached full_heads/full_tails updated).
    template<class ProbeObserver>
    void improve_observed(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget,
                          ProbeObserver&& on_probe) const {
        validate_ws(ws, "Pfsp::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "Pfsp::improve genome dimension mismatch");
        if (!config_.local_search || n_ < 2 || budget.stopped()) {
            cost = double(makespan(x.data, n_, ws));
            return;
        }
        std::copy(x.begin(), x.end(), ws.seq.begin());
        std::iota(ws.order.begin(), ws.order.end(), 0);

        // Maintain exact forward heads full_heads[0..n-1] and backward tails full_tails[0..n] of ws.seq.
        // Probing any job at old_pos reuses full_heads[0..old_pos-1] and full_tails[old_pos+1..n],
        // cutting head+tail DP rows strictly in half (n-1 instead of 2*(n-1)) with zero sequence copy on misses.
        auto rebuild_full_dp = [&](int head_from, int tail_from) noexcept {
            for (int p = head_from; p < n_; ++p) {
                const int job = ws.seq[p];
                ws.pos_of[job] = p;
                const int* pj = job_row(job);
                int* eh = ws.full_heads.data() + std::size_t(p) * m_;
                const int* eprev = (p > 0) ? (ws.full_heads.data() + std::size_t(p - 1) * m_) : nullptr;
                int prev_m = 0;
                for (int j = 0; j < m_; ++j) {
                    const int up = eprev ? eprev[j] : 0;
                    const int val = (up > prev_m ? up : prev_m) + pj[j];
                    eh[j] = val;
                    prev_m = val;
                }
            }
            if (tail_from >= n_ - 1) {
                std::fill(ws.full_tails.begin() + std::size_t(n_) * m_,
                          ws.full_tails.begin() + std::size_t(n_ + 1) * m_, 0);
                tail_from = n_ - 1;
            }
            for (int p = tail_from; p >= 0; --p) {
                const int* pj = job_row(ws.seq[p]);
                int* qt = ws.full_tails.data() + std::size_t(p) * m_;
                const int* qnext = ws.full_tails.data() + std::size_t(p + 1) * m_;
                int next_m = 0;
                for (int j = m_ - 1; j >= 0; --j) {
                    const int dn = qnext[j];
                    const int val = (dn > next_m ? dn : next_m) + pj[j];
                    qt[j] = val;
                    next_m = val;
                }
            }
        };

        rebuild_full_dp(0, n_ - 1);
        int best_cmax = ws.full_heads[std::size_t(n_ - 1) * m_ + (m_ - 1)];

        const int L = n_ - 1;
        bool improved = true;
        int passes = 0;
        while (improved && !budget.stopped()) {
            if (config_.max_ls_passes > 0 && passes >= config_.max_ls_passes) break;
            ++passes;
            improved = false;
            rng.shuffle(ws.order.data(), std::size_t(n_));
            for (int idx = 0; idx < n_; ++idx) {
                if (!budget.tick()) goto finish_pfsp;
                ++ws.insert_evals;
                const int u = ws.order[idx];
                const int old_pos = ws.pos_of[u];
                const int* pu = job_row(u);

                // 1. Recompute only suffix forward heads e[old_pos .. L-1] of seq \ {u}
                for (int p = old_pos; p < L; ++p) {
                    const int* pj = job_row(ws.seq[p + 1]);
                    int* eh = ws.heads.data() + std::size_t(p) * m_;
                    const int* eprev = (p == 0) ? nullptr
                                     : ((p == old_pos) ? (ws.full_heads.data() + std::size_t(old_pos - 1) * m_)
                                                       : (ws.heads.data() + std::size_t(p - 1) * m_));
                    int prev_m = 0;
                    for (int j = 0; j < m_; ++j) {
                        const int up = eprev ? eprev[j] : 0;
                        const int val = (up > prev_m ? up : prev_m) + pj[j];
                        eh[j] = val;
                        prev_m = val;
                    }
                }

                // 2. Recompute only prefix backward tails q[old_pos-1 .. 0] of seq \ {u}
                for (int p = old_pos - 1; p >= 0; --p) {
                    const int* pj = job_row(ws.seq[p]);
                    int* qt = ws.tails.data() + std::size_t(p) * m_;
                    const int* qnext = (p == old_pos - 1) ? (ws.full_tails.data() + std::size_t(old_pos + 1) * m_)
                                                          : (ws.tails.data() + std::size_t(p + 1) * m_);
                    int next_m = 0;
                    for (int j = m_ - 1; j >= 0; --j) {
                        const int dn = qnext[j];
                        const int val = (dn > next_m ? dn : next_m) + pj[j];
                        qt[j] = val;
                        next_m = val;
                    }
                }

                // 3. Exact insertion scan across pos = 0 .. L with exact monotonic lower-bound early abort
                const int old_cmax = best_cmax;
                int cand_best = best_cmax;
                int best_pos = -1;
                int examined_pos = 0, pruned_pos = 0;
                for (int pos = 0; pos <= L; ++pos) {
                    if (pos == old_pos) continue;
                    ++examined_pos;
                    const int* eprev = (pos == 0) ? nullptr
                                     : ((pos - 1 < old_pos) ? (ws.full_heads.data() + std::size_t(pos - 1) * m_)
                                                            : (ws.heads.data() + std::size_t(pos - 1) * m_));
                    const int* qt = (pos < old_pos) ? (ws.tails.data() + std::size_t(pos) * m_)
                                                    : (ws.full_tails.data() + std::size_t(pos + 1) * m_);
                    int prev_f = 0;
                    int cmax = 0;
                    bool pruned = false, early_aborted = false;
                    for (int j = 0; j < m_; ++j) {
                        const int up = eprev ? eprev[j] : 0;
                        const int fj = (up > prev_f ? up : prev_f) + pu[j];
                        prev_f = fj;
                        const int path_len = fj + qt[j];
                        if (path_len >= cand_best) {
                            pruned = true;
                            early_aborted = (j + 1 < m_);
                            break;
                        }
                        if (path_len > cmax) cmax = path_len;
                    }
                    if (early_aborted) {
                        ++pruned_pos;
                    }
                    if (!pruned) {
                        cand_best = cmax;
                        best_pos = pos;
                    }
                }

                if (best_pos >= 0) {
                    if (best_pos < old_pos) {
                        for (int t = old_pos; t > best_pos; --t) ws.seq[t] = ws.seq[t - 1];
                        ws.seq[best_pos] = u;
                        rebuild_full_dp(best_pos, old_pos);
                    } else {
                        for (int t = old_pos; t < best_pos; ++t) ws.seq[t] = ws.seq[t + 1];
                        ws.seq[best_pos] = u;
                        rebuild_full_dp(old_pos, best_pos);
                    }
                    best_cmax = cand_best;
                    improved = true;
                    ++ws.local_moves;
                }
                on_probe(u, old_pos, best_pos, old_cmax, best_cmax, examined_pos, pruned_pos, ws);
            }
            if (!improved && config_.swap_polish && n_ >= 3 && !budget.stopped()) {
                for (int i = 0; i + 1 < n_; ++i) {
                    if (!budget.tick()) goto finish_pfsp;
                    std::swap(ws.seq[i], ws.seq[i + 1]);
                    const int sc = makespan(ws.seq.data(), n_, ws);
                    if (sc < best_cmax) {
                        best_cmax = sc;
                        improved = true;
                        ++ws.local_moves;
                        rebuild_full_dp(i, i + 1);
                    } else {
                        std::swap(ws.seq[i], ws.seq[i + 1]);
                    }
                }
            }
        }
finish_pfsp:
        std::copy(ws.seq.begin(), ws.seq.begin() + n_, x.begin());
        cost = double(best_cmax);
    }
    void improve(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        improve_observed(x, cost, ws, rng, budget,
                         [](int, int, int, int, int, int, int, Workspace const&) noexcept {});
    }
    void improve(ga::Genes x, double& cost, ga::Random& rng, ga::Budget& budget) {
        improve(x, cost, default_ws_, rng, budget);
    }
};

} // namespace problems
