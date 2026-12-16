#pragma once
#include "ga/core.hpp"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace problems {

struct GcpConfig {
    int tabu_steps = 300;
    int tabu_base_tenure = 7;
    bool use_gpx = true;      // True: Galinier & Hao GPX; False: Uniform crossover (for ablation)
    bool local_search = true; // True: Incremental O(1) TabuCol
    double mutation = 0.05;
};

// Graph Coloring Problem (GCP, simple undirected graphs, DIMACS .col format: minimize monochromatic conflicting edges for K colors):
// - Self-loops (u == v) are rejected explicitly (uncolorable); duplicate/reversed undirected edges are deduplicated.
// - Galinier & Hao (1999) Hybrid Evolutionary Algorithm (HEA):
//   * Greedy Partition Crossover (GPX) alternating maximum-cardinality color classes from Parent A and B
//   * Incremental TabuCol with O(1) per-pair delta lookup (`adj_col[v * K + c]`), dense conflicting-vertex list O(|C|*K) move scan, O(deg(v)) move update
//   * O(n + k) color-partition canonicalization, canonical-invariant hash() and same() breaking K! symmetry
// Zero heap allocations inside run(); const-safe with Workspace for concurrent multi-thread sharing.
class Gcp {
    int n_, k_;
    int num_edges_ = 0;
    GcpConfig config_;
    std::vector<int> adj_, adj_start_; // CSR undirected simple adjacency list

public:
    struct Workspace {
        std::vector<int> adj_col;    // [n * k] neighbors of v having color c
        std::vector<int> tabu;       // [n * k] iteration until color c is tabu for vertex v
        std::vector<int> conf_verts; // dense list of currently conflicting vertices (adj_col[v*k + x[v]] > 0)
        std::vector<int> conf_pos;   // inverse index into conf_verts, or -1 if non-conflicting
        int conf_cnt = 0;
        std::vector<int> best_x;
        std::vector<int> sz_a, sz_b, used_a, used_b, relabel, relabel_b;
        std::vector<std::uint32_t> assigned;
        int problem_n = 0, problem_k = 0;
        std::uint32_t stamp = 1;
        std::uint64_t gpx_calls = 0, tabu_moves = 0;

        Workspace(int n, int k) :
            adj_col(std::size_t(n >= 1 && n <= 10000 && k >= 2 && k <= 1000
                                    ? n : throw std::invalid_argument("Gcp::Workspace requires n in 1..10000 and k in 2..1000")) * k, 0),
            tabu(std::size_t(n) * k, 0),
            conf_verts(n, 0),
            conf_pos(n, -1),
            best_x(n, 0),
            sz_a(k, 0), sz_b(k, 0), used_a(k, 0), used_b(k, 0),
            relabel(k, -1), relabel_b(k, -1), assigned(n, 0),
            problem_n(n), problem_k(k) {}
    };

private:
    Workspace default_ws_;

    static int validate_n(int n, int k, GcpConfig const& cfg) {
        if (n < 1 || n > 10000 || k < 2 || k > 1000 ||
            cfg.tabu_steps < 0 || cfg.tabu_steps > 10000000 ||
            cfg.tabu_base_tenure < 0 || cfg.tabu_base_tenure > 1000000 ||
            !std::isfinite(cfg.mutation) || cfg.mutation < 0.0 || cfg.mutation > 1.0)
            throw std::invalid_argument("GCP requires n in 1..10000, num_colors in 2..1000 and bounded valid config");
        return n;
    }
    void validate_ws(Workspace const& ws, const char* ctx) const {
        if (ws.problem_n != n_ || ws.problem_k != k_ ||
            ws.adj_col.size() != std::size_t(n_) * std::size_t(k_) ||
            ws.conf_pos.size() != std::size_t(n_) ||
            ws.relabel.size() != std::size_t(k_))
            throw std::invalid_argument(ctx);
    }
    void validate_genes(ga::ConstGenes x, const char* ctx) const {
        if (x.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument(ctx);
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.assigned.begin(), ws.assigned.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

public:
    Gcp(int num_vertices, int num_colors, std::vector<std::pair<int, int>> const& edges, GcpConfig cfg = {}) :
        n_(validate_n(num_vertices, num_colors, cfg)), k_(num_colors), config_(cfg),
        default_ws_(n_, k_) {
        std::vector<std::vector<int>> tmp(n_);
        for (auto const& [u, v] : edges) {
            if (u < 0 || u >= n_ || v < 0 || v >= n_) throw std::invalid_argument("GCP edge vertex out of range");
            if (u == v) throw std::invalid_argument("GCP self-loop edge (u == v) is invalid for simple graph coloring");
            tmp[u].push_back(v);
            tmp[v].push_back(u);
        }
        adj_start_.resize(n_ + 1, 0);
        for (int v = 0; v < n_; ++v) {
            auto& nb = tmp[v];
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            for (int u : nb) adj_.push_back(u);
            adj_start_[v + 1] = int(adj_.size());
        }
        num_edges_ = int(adj_.size()) / 2;
    }

    Workspace make_workspace() const { return Workspace(n_, k_); }
    std::size_t size() const noexcept { return n_; }
    int num_colors() const noexcept { return k_; }
    int num_edges() const noexcept { return num_edges_; }

    bool valid(ga::ConstGenes x) const noexcept {
        if (x.size != std::size_t(n_)) return false;
        for (int c : x) if (c < 0 || c >= k_) return false;
        return true;
    }

    // Breaks K! color-label symmetry in O(n + k) so identical color partitions map to the exact same canonical genome.
    void canonicalize(ga::Genes x, Workspace& ws) const {
        validate_ws(ws, "Gcp::canonicalize incompatible Workspace");
        validate_genes(ga::readonly(x), "Gcp::canonicalize genome dimension mismatch");
        std::fill(ws.relabel.begin(), ws.relabel.end(), -1);
        int next_c = 0;
        for (int v = 0; v < n_; ++v) {
            const int c = x[v];
            if (ws.relabel[c] < 0) ws.relabel[c] = next_c++;
            x[v] = ws.relabel[c];
        }
    }
    void canonicalize(ga::Genes x) { canonicalize(x, default_ws_); }

    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
        validate_ws(ws, "Gcp::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "Gcp::initialize genome dimension mismatch");
        if (ordinal % 4 == 3) {
            for (int v = 0; v < n_; ++v) x[v] = int(rng.index(k_));
            canonicalize(x, ws);
            return;
        }
        const std::uint32_t st = next_stamp(ws);
        std::fill(ws.adj_col.begin(), ws.adj_col.end(), 0);
        for (int v = 0; v < n_; ++v) ws.best_x[v] = v;
        rng.shuffle(ws.best_x.data(), std::size_t(n_));
        if (ordinal == 0) {
            std::sort(ws.best_x.begin(), ws.best_x.end(), [&](int a, int b) {
                const int da = adj_start_[a + 1] - adj_start_[a];
                const int db = adj_start_[b + 1] - adj_start_[b];
                return da == db ? a < b : da > db;
            });
        }
        for (int idx = 0; idx < n_; ++idx) {
            const int v = ws.best_x[idx];
            int best_c = 0, min_conf = std::numeric_limits<int>::max(), ties = 0;
            const int* row = ws.adj_col.data() + std::size_t(v) * k_;
            for (int c = 0; c < k_; ++c) {
                if (row[c] < min_conf) { min_conf = row[c]; best_c = c; ties = 1; }
                else if (row[c] == min_conf && rng.index(++ties) == 0) best_c = c;
            }
            x[v] = best_c;
            ws.assigned[v] = st;
            for (int e = adj_start_[v]; e < adj_start_[v + 1]; ++e) {
                ++ws.adj_col[std::size_t(adj_[e]) * k_ + best_c];
            }
        }
        canonicalize(x, ws);
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    double evaluate(ga::ConstGenes x) const {
        validate_genes(x, "Gcp::evaluate genome dimension mismatch");
        int conflicts = 0;
        for (int v = 0; v < n_; ++v) {
            const int cv = x[v];
            for (int e = adj_start_[v]; e < adj_start_[v + 1]; ++e) {
                const int u = adj_[e];
                if (u > v && x[u] == cv) ++conflicts;
            }
        }
        return double(conflicts);
    }
    double evaluate(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Gcp::evaluate incompatible Workspace");
        return evaluate(x);
    }

    // Canonical color-partition-invariant Zobrist hash (even on uncanonicalized inputs).
    std::uint64_t hash(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Gcp::hash incompatible Workspace");
        validate_genes(x, "Gcp::hash genome dimension mismatch");
        std::fill(ws.relabel.begin(), ws.relabel.end(), -1);
        int next_c = 0;
        std::uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
        for (int v = 0; v < n_; ++v) {
            const int c = x[v];
            if (ws.relabel[c] < 0) ws.relabel[c] = next_c++;
            h ^= ga::mix64((static_cast<std::uint64_t>(v) << 32) | static_cast<std::uint32_t>(ws.relabel[c]));
        }
        return h ? h : 1;
    }
    std::uint64_t hash(ga::ConstGenes x) { return hash(x, default_ws_); }

    bool same(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws) const {
        validate_ws(ws, "Gcp::same incompatible Workspace");
        validate_genes(a, "Gcp::same genome a dimension mismatch");
        validate_genes(b, "Gcp::same genome b dimension mismatch");
        std::fill(ws.relabel.begin(), ws.relabel.end(), -1);
        std::fill(ws.relabel_b.begin(), ws.relabel_b.end(), -1);
        int na = 0, nb = 0;
        for (int v = 0; v < n_; ++v) {
            const int ca = a[v], cb = b[v];
            if (ws.relabel[ca] < 0) ws.relabel[ca] = na++;
            if (ws.relabel_b[cb] < 0) ws.relabel_b[cb] = nb++;
            if (ws.relabel[ca] != ws.relabel_b[cb]) return false;
        }
        return true;
    }
    bool same(ga::ConstGenes a, ga::ConstGenes b) { return same(a, b, default_ws_); }

    // Greedy Partition Crossover (GPX, Galinier & Hao 1999):
    // Alternates picking the largest remaining color class from Parent A and Parent B, preserving independent sets.
    void gpx_crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng) const {
        validate_ws(ws, "Gcp::gpx_crossover incompatible Workspace");
        validate_genes(a, "Gcp::gpx_crossover genome a dimension mismatch");
        validate_genes(b, "Gcp::gpx_crossover genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Gcp::gpx_crossover output genome dimension mismatch");
        ++ws.gpx_calls;
        std::fill(ws.sz_a.begin(), ws.sz_a.end(), 0);
        std::fill(ws.sz_b.begin(), ws.sz_b.end(), 0);
        std::fill(ws.used_a.begin(), ws.used_a.end(), 0);
        std::fill(ws.used_b.begin(), ws.used_b.end(), 0);
        const std::uint32_t st = next_stamp(ws);

        for (int v = 0; v < n_; ++v) {
            ++ws.sz_a[a[v]];
            ++ws.sz_b[b[v]];
        }

        int colored = 0;
        const int parity = int(rng.next() & 1);
        for (int c_out = 0; c_out < k_ && colored < n_; ++c_out) {
            const bool from_a = ((c_out + parity) & 1) == 0;
            const auto& sz = from_a ? ws.sz_a : ws.sz_b;
            auto& used = from_a ? ws.used_a : ws.used_b;
            const auto donor = from_a ? a : b;

            int best_c = -1, best_sz = -1, ties = 0;
            for (int c = 0; c < k_; ++c) if (!used[c]) {
                if (sz[c] > best_sz) { best_sz = sz[c]; best_c = c; ties = 1; }
                else if (sz[c] == best_sz && rng.index(++ties) == 0) best_c = c;
            }
            if (best_c < 0 || best_sz <= 0) continue;
            used[best_c] = 1;
            for (int v = 0; v < n_; ++v) {
                if (ws.assigned[v] != st && donor[v] == best_c) {
                    out[v] = c_out;
                    ws.assigned[v] = st;
                    --ws.sz_a[a[v]];
                    --ws.sz_b[b[v]];
                    ++colored;
                }
            }
        }

        if (colored < n_) {
            for (int v = 0; v < n_; ++v) if (ws.assigned[v] != st) {
                std::fill(ws.sz_a.begin(), ws.sz_a.end(), 0);
                for (int e = adj_start_[v]; e < adj_start_[v + 1]; ++e) {
                    const int u = adj_[e];
                    if (ws.assigned[u] == st) ++ws.sz_a[out[u]];
                }
                int best_c = 0, min_conf = std::numeric_limits<int>::max(), ties = 0;
                for (int c = 0; c < k_; ++c) {
                    if (ws.sz_a[c] < min_conf) { min_conf = ws.sz_a[c]; best_c = c; ties = 1; }
                    else if (ws.sz_a[c] == min_conf && rng.index(++ties) == 0) best_c = c;
                }
                out[v] = best_c;
                ws.assigned[v] = st;
            }
        }
    }

    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget&) const {
        validate_ws(ws, "Gcp::recombine incompatible Workspace");
        validate_genes(a, "Gcp::recombine genome a dimension mismatch");
        validate_genes(b, "Gcp::recombine genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Gcp::recombine output genome dimension mismatch");
        if (config_.use_gpx) {
            gpx_crossover(a, b, out, ws, rng);
        } else {
            for (int v = 0; v < n_; ++v) out[v] = (rng.next() & 1) ? a[v] : b[v];
        }
        if (config_.mutation > 0.0 && rng.unit() < config_.mutation) {
            const int v = int(rng.index(n_));
            out[v] = (out[v] + 1 + int(rng.index(k_ - 1))) % k_;
        }
        canonicalize(out, ws);
    }

    // TabuCol local search with O(1) incremental conflict delta table adj_col[v * K + c].
    // Falls back to best tabu move if every candidate is tabu (prevents premature stalls on small K).
    // MoveObserver receives (iter, best_v, old_c, best_c, best_delta, cur_conf, best_conf, tenure, x, ws) after every move.
    template<class MoveObserver>
    void improve_observed(ga::Genes x, double& score, Workspace& ws, ga::Random& rng, ga::Budget& budget,
                          MoveObserver&& on_move) const {
        validate_ws(ws, "Gcp::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "Gcp::improve genome dimension mismatch");
        if (!config_.local_search || budget.stopped()) {
            canonicalize(x, ws);
            score = evaluate(ga::readonly(x));
            return;
        }
        std::fill(ws.adj_col.begin(), ws.adj_col.end(), 0);
        std::fill(ws.tabu.begin(), ws.tabu.end(), 0);
        std::fill(ws.conf_pos.begin(), ws.conf_pos.end(), -1);
        ws.conf_cnt = 0;
        auto add_conf = [&](int v) noexcept {
            if (ws.conf_pos[v] < 0) {
                ws.conf_pos[v] = ws.conf_cnt;
                ws.conf_verts[ws.conf_cnt++] = v;
            }
        };
        auto rem_conf = [&](int v) noexcept {
            const int pos = ws.conf_pos[v];
            if (pos >= 0) {
                const int last_v = ws.conf_verts[--ws.conf_cnt];
                ws.conf_verts[pos] = last_v;
                ws.conf_pos[last_v] = pos;
                ws.conf_pos[v] = -1;
            }
        };
        int cur_conf = 0;
        for (int v = 0; v < n_; ++v) {
            const int cv = x[v];
            for (int e = adj_start_[v]; e < adj_start_[v + 1]; ++e) {
                const int u = adj_[e];
                ++ws.adj_col[std::size_t(v) * k_ + x[u]];
                if (u > v && x[u] == cv) ++cur_conf;
            }
            if (ws.adj_col[std::size_t(v) * k_ + cv] > 0) add_conf(v);
        }
        if (cur_conf == 0) {
            canonicalize(x, ws);
            score = 0.0;
            return;
        }

        int best_conf = cur_conf;
        std::copy(x.begin(), x.end(), ws.best_x.begin());

        for (int iter = 1; iter <= config_.tabu_steps && best_conf > 0; ++iter) {
            if (!budget.tick()) break;
            int best_v = -1, best_c = -1, best_delta = std::numeric_limits<int>::max(), ties = 0;
            int fb_v = -1, fb_c = -1, fb_delta = std::numeric_limits<int>::max(), fb_ties = 0;
            const int num_conf_verts = ws.conf_cnt;

            for (int ci = 0; ci < num_conf_verts; ++ci) {
                const int v = ws.conf_verts[ci];
                const int old_c = x[v];
                const int* row = ws.adj_col.data() + std::size_t(v) * k_;
                const int v_conf = row[old_c];
                const int* trow = ws.tabu.data() + std::size_t(v) * k_;
                for (int c = 0; c < k_; ++c) if (c != old_c) {
                    const int delta = row[c] - v_conf;
                    if (delta > best_delta && delta > fb_delta) continue;
                    const bool is_tabu = (trow[c] > iter);
                    if (!is_tabu || (cur_conf + delta < best_conf)) {
                        if (delta < best_delta) { best_delta = delta; best_v = v; best_c = c; ties = 1; }
                        else if (delta == best_delta && rng.index(++ties) == 0) { best_v = v; best_c = c; }
                    } else {
                        if (delta < fb_delta) { fb_delta = delta; fb_v = v; fb_c = c; fb_ties = 1; }
                        else if (delta == fb_delta && rng.index(++fb_ties) == 0) { fb_v = v; fb_c = c; }
                    }
                }
            }
            if (best_v < 0) { best_v = fb_v; best_c = fb_c; best_delta = fb_delta; }
            if (best_v < 0) break;

            const int old_c = x[best_v];
            x[best_v] = best_c;
            cur_conf += best_delta;
            const int tenure = config_.tabu_base_tenure + int(0.6 * num_conf_verts) + int(rng.index(10));
            ws.tabu[std::size_t(best_v) * k_ + old_c] = iter + tenure;

            if (ws.adj_col[std::size_t(best_v) * k_ + best_c] == 0) rem_conf(best_v);
            else add_conf(best_v);
            for (int e = adj_start_[best_v]; e < adj_start_[best_v + 1]; ++e) {
                const int u = adj_[e];
                int* urow = ws.adj_col.data() + std::size_t(u) * k_;
                --urow[old_c];
                ++urow[best_c];
                if (x[u] == old_c && urow[old_c] == 0) rem_conf(u);
                else if (x[u] == best_c && urow[best_c] == 1) add_conf(u);
            }
            ++ws.tabu_moves;

            if (cur_conf < best_conf) {
                best_conf = cur_conf;
                std::copy(x.begin(), x.end(), ws.best_x.begin());
            }
            on_move(iter, best_v, old_c, best_c, best_delta, cur_conf, best_conf, tenure, ga::readonly(x), ws);
        }

        std::copy(ws.best_x.begin(), ws.best_x.end(), x.begin());
        canonicalize(x, ws);
        score = double(best_conf);
    }

    void improve(ga::Genes x, double& score, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        improve_observed(x, score, ws, rng, budget,
                         [](int, int, int, int, int, int, int, int, ga::ConstGenes, Workspace const&) noexcept {});
    }
    void improve(ga::Genes x, double& score, ga::Random& rng, ga::Budget& budget) {
        improve(x, score, default_ws_, rng, budget);
    }
};

} // namespace problems
