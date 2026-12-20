#pragma once
#include "ga/core.hpp"
#include <array>
#ifndef GA_CODINGAME
#include <atomic>
#endif
#include <cassert>
#include <cstring>
#include <string>

namespace problems {
struct Point { double x, y; };
enum class Crossover { ox, eax, gpx2, hybrid, none };
struct TspConfig {
    Crossover crossover = Crossover::hybrid;
    int neighbours = 24;
    bool relocation = true;
    int three_opt = 0;
    bool alpha_candidates = true;
    int lk_depth = 4;
    bool nonseq_four_opt = true;
    bool incremental_dlb = true;
    int eax_brood = 2;
    bool eax_block2 = true;
    double mutation = 0.30;
#ifndef GA_CODINGAME
    bool sparse_alpha_candidates = false;
    bool geometric_kick = false;
#endif
};
struct TspStats {
    std::uint64_t opt_attempts = 0, opt_moves = 0, eax_cycles = 0, repairs = 0, repair_aborts = 0;
    std::uint64_t three_attempts = 0, three_moves = 0, lk_moves = 0, nonseq_moves = 0;
    std::uint64_t gpx_calls = 0, gpx_success = 0, gpx_components = 0, block2_uses = 0;
    std::array<std::uint64_t, 4> three_types{};
};

class Tsp {
    struct Neighbor { int city; double dist; };
    struct TourAdj { int c[2]; double d[2]; };
    static constexpr unsigned char BIT_2OPT = 1, BIT_OR = 2, BIT_3OPT = 4, BIT_LK = 8, BIT_NS = 16;

public:
    // Per-engine L1/L2 scratch buffers and adaptive operator bandit. Zero allocation during run().
    struct Workspace {
        std::vector<TourAdj> tadj;
        std::vector<int> pos, temp, best_cand, component, stack, order;
        std::vector<std::uint32_t> seen;
        std::vector<int> comp_head, comp_tail, comp_next, comp_size;
        std::vector<unsigned char> dont, dirty;
        std::vector<std::array<int, 2>> adjacency, base_adj;
        std::vector<std::array<int, 4>> incidence;
        std::vector<int> eu, ev, colour, paired_u, paired_v;
        std::vector<int> cycle, edge_used, cycle_starts;
        std::vector<double> cycle_deltas;
        // Block2 & true O(n) GPX2 scratch buffers (zero heap allocation inside run())
        std::vector<int> v_links, tabu, active_eset, best_eset;
        std::vector<int> gpx_pos_a, gpx_ghost, gpx_real;
        std::vector<int> gpx_anext, gpx_aprev, gpx_bnext, gpx_bprev, gpx_aseq, gpx_bseq;
        std::vector<int> gpx_comp, gpx_q, gpx_mate, gpx_ca, gpx_cb, gpx_dsu, gpx_remap;
        std::vector<int> gpx_cut_u, gpx_cut_v, gpx_cut_head, gpx_cut_nxt, gpx_cut_to;
        std::vector<int> gpx_mstamp, gpx_mcnt, gpx_brev, gpx_buf;
        std::vector<double> gpx_cost_a, gpx_cost_b;
        std::vector<unsigned char> gpx_feas, gpx_use_b;
        std::vector<std::array<int, 2>> gpx_cadj;
        int gpx_stamp = 1;
        // Per-workspace ring cache of fully-polished tour Zobrist hashes (for sound incremental DLB).
        std::array<std::uint64_t, 256> polished_hashes{};
        std::size_t polished_pos = 0;
        std::uint64_t dirty_tour_hash = 0;
        ga::OperatorBandit<2> bandit{0.985, 0.25}; // Arm 0: EAX-1AB/Brood, Arm 1: EAX-Block2 + GPX2
        std::size_t last_arm = 0;
        std::uint64_t arm_work_start = 0, last_arm_work = 1;
        std::array<double, 2> arm_work_ema{{20000.0, 20000.0}};
        bool last_arm_valid = false;
        bool tadj_valid = false;
        bool dirty_valid = false;
        std::uint32_t stamp = 1;
        std::uint64_t improve_calls = 0;
        TspStats stats{};
#ifndef GA_CODINGAME
        int problem_n = 0;
        std::uint64_t owner_id = 0;
#endif

        explicit Workspace(int n) :
#ifndef GA_CODINGAME
            tadj(n >= 1 && n <= MAX_CITIES ? n : throw std::invalid_argument("Tsp::Workspace invalid dimension")), pos(n), temp(n), best_cand(n), component(n), stack(n), order(n), seen(n, 0),
#else
            tadj(n), pos(n), temp(n), best_cand(n), component(n), stack(n), order(n), seen(n, 0),
#endif
            comp_head(n), comp_tail(n), comp_next(n), comp_size(n), dont(n, 0), dirty(n, 0),
            adjacency(n), base_adj(n), incidence(n),
            eu(2 * n), ev(2 * n), colour(2 * n), paired_u(2 * n), paired_v(2 * n),
            cycle(2 * n), edge_used(2 * n), cycle_starts(n + 1), cycle_deltas(n),
            v_links(n, 0), tabu(n + 1, 0), active_eset(n + 1, 0), best_eset(n + 1, 0),
            gpx_pos_a(n), gpx_ghost(n), gpx_real(2 * n),
            gpx_anext(2 * n), gpx_aprev(2 * n), gpx_bnext(2 * n), gpx_bprev(2 * n),
            gpx_aseq(2 * n), gpx_bseq(2 * n), gpx_comp(2 * n), gpx_q(2 * n), gpx_mate(2 * n),
            gpx_ca(2 * n), gpx_cb(2 * n), gpx_dsu(2 * n), gpx_remap(2 * n),
            gpx_cut_u(2 * n), gpx_cut_v(2 * n), gpx_cut_head(2 * n), gpx_cut_nxt(4 * n), gpx_cut_to(4 * n),
            gpx_mstamp(2 * n, 0), gpx_mcnt(2 * n, 0), gpx_brev(n), gpx_buf(n),
#ifndef GA_CODINGAME
            gpx_cost_a(2 * n), gpx_cost_b(2 * n), gpx_feas(2 * n), gpx_use_b(2 * n), gpx_cadj(2 * n), problem_n(n) {}
#else
            gpx_cost_a(2 * n), gpx_cost_b(2 * n), gpx_feas(2 * n), gpx_use_b(2 * n), gpx_cadj(2 * n) {}
#endif
    };

public:
#ifdef GA_CODINGAME
    static constexpr int DENSE_LIMIT = 300;
    static constexpr int MAX_CITIES = 300;
#else
    static constexpr int DENSE_LIMIT = 2000;
    static constexpr int MAX_CITIES = 15000;
    enum class SparseBuilder : int { none = 0, coincident_fast = 1, uniform_grid = 2, kdtree = 3 };
    // Diagnostic statistics populated once during sparse construction (zero hot-loop search overhead).
    struct SparseBuildStats {
        SparseBuilder builder = SparseBuilder::none;
        double aspect_ratio = 1.0;
        int grid_dim = 0;
        int max_cell_occupancy = 0;
        int nonempty_cells = 0;
        int kd_depth = 0;
        int kd_nodes = 0;
        int kd_leaves = 0;
        std::uint64_t kd_nodes_visited = 0;
        std::uint64_t kd_leaves_visited = 0;
        std::uint64_t dist_evals = 0;
        std::uint64_t sq_rejected = 0;
        std::uint64_t top_insertions = 0;
        int hk_edges = 0;
        double hk_1tree_bound = 0.0;
    };
#endif

private:
    int n_, k_, ka_;
#ifndef GA_CODINGAME
    bool dense_ = true;
    bool integer_distances_ = false;
    bool all_coincident_ = false;
    double hk_bound_ = 0.0;
    bool hk_bound_valid_ = false; // True iff hk_bound_ comes from a 1-tree on the complete graph (dense Held-Karp)
    std::uint64_t instance_id_ = next_instance_id();
    SparseBuildStats sparse_stats_{};
#endif
    TspConfig config_;
#ifndef GA_CODINGAME
    std::vector<Point> points_;
#endif
    std::vector<double> dist_;
    std::vector<Neighbor> near_, alpha_near_;
#ifndef GA_CODINGAME
    Workspace default_ws_;
#endif

    static int validate_args(std::size_t sz, TspConfig const& cfg) {
        if (sz < 1 || sz > std::size_t(MAX_CITIES) || cfg.neighbours < 1 || cfg.lk_depth < 0 || cfg.lk_depth > 7)
            throw std::invalid_argument("TSP size out of range, positive neighbours and lk_depth in 0..7 required");
        return int(sz);
    }
#ifndef GA_CODINGAME
    static std::uint64_t next_instance_id() noexcept {
        static std::atomic<std::uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }
    void sync_ws_owner(Workspace& ws) const noexcept {
        if (ws.owner_id != instance_id_) {
            ws.dirty_valid = false;
            ws.dirty_tour_hash = 0;
            ws.tadj_valid = false;
            ws.last_arm_valid = false;
            ws.last_arm_work = 1;
            ws.improve_calls = 0;
            ws.bandit.reset();
            ws.arm_work_ema = {{20000.0, 20000.0}};
            ws.polished_hashes.fill(0);
            ws.polished_pos = 0;
            ws.owner_id = instance_id_;
        }
    }
    void validate_ws(Workspace const& ws, const char* ctx) const {
        if (ws.problem_n != n_ ||
            ws.pos.size() != static_cast<std::size_t>(n_) ||
            ws.seen.size() != static_cast<std::size_t>(n_) ||
            ws.adjacency.size() != static_cast<std::size_t>(n_) ||
            ws.eu.size() != static_cast<std::size_t>(2 * n_))
            throw std::invalid_argument(ctx);
    }
    void validate_genes(ga::ConstGenes x, const char* ctx) const {
        if (x.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument(ctx);
    }
#endif

    static double euclid_distance(double dx, double dy) noexcept {
        const double m = std::max(std::abs(dx), std::abs(dy));
        if (m == 0.0) return 0.0;
        return (m > 1e-150 && m < 1e150) ? std::sqrt(dx * dx + dy * dy) : std::hypot(dx, dy);
    }

#ifndef GA_CODINGAME
    double pair_distance(int a, int b) const noexcept {
        if (a == b) return 0.0;
        const double d = euclid_distance(points_[a].x - points_[b].x, points_[a].y - points_[b].y);
        return integer_distances_ ? std::floor(d + 0.5) : d;
    }
    const double* row_or_null(int u) const noexcept {
        return dense_ ? (dist_.data() + std::size_t(u) * n_) : nullptr;
    }
    double dist_row(const double* row, int u, int v) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(row != nullptr, 1)) return row[v];
#else
        if (row != nullptr) return row[v];
#endif
        return pair_distance(u, v);
    }
#else
    const double* row_or_null(int u) const noexcept { return dist_.data() + std::size_t(u) * n_; }
    static double dist_row(const double* row, int, int v) noexcept { return row[v]; }
#endif

    static std::uint64_t undirected_edge_zobrist(int u, int v) noexcept {
        if (u > v) std::swap(u, v);
        const std::uint64_t packed = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(u)) << 32)
                                   | static_cast<std::uint32_t>(v);
        return ga::mix64(packed ^ UINT64_C(0x517cc1b727220a95));
    }

    static bool is_polished(Workspace const& ws, std::uint64_t h) noexcept {
        for (auto v : ws.polished_hashes) if (v == h) return true;
        return false;
    }
    static void record_polished(Workspace& ws, std::uint64_t h) noexcept {
        if (!is_polished(ws, h)) {
            ws.polished_hashes[ws.polished_pos] = h;
            ws.polished_pos = (ws.polished_pos + 1) & 255;
        }
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.seen.begin(), ws.seen.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

    void mark_dirty_diff(ga::ConstGenes base, ga::ConstGenes mod, Workspace& ws, bool reset) const noexcept {
        if (reset) std::fill(ws.dirty.begin(), ws.dirty.end(), 0);
        positions(base, ws);
        auto mark = [&](int u) noexcept {
            ws.dirty[u] = 1;
            const Neighbor* nb = alpha_near_.data() + std::size_t(u) * ka_;
            for (int q = 0; q < ka_; ++q) ws.dirty[nb[q].city] = 1;
        };
        bool any_diff = false;
        for (int i = 0; i < n_; ++i) {
            const int u = mod[i], v = mod[after(i)], p = ws.pos[u];
            if (base[after(p)] != v && base[before(p)] != v) { mark(u); mark(v); any_diff = true; }
        }
        ws.dirty_valid = any_diff || !reset;
        ws.dirty_tour_hash = ws.dirty_valid ? hash(mod) : 0;
    }

    void positions(ga::ConstGenes x, Workspace& ws) const noexcept {
        for (int i = 0; i < n_; ++i) ws.pos[x[i]] = i;
    }
    void sync_tadj(ga::ConstGenes x, Workspace& ws) const noexcept {
        int prev = x[n_ - 1];
        for (int i = 0; i < n_; ++i) {
            const int cur = x[i], nxt = (i + 1 == n_) ? x[0] : x[i + 1];
            ws.tadj[cur] = {{prev, nxt}, {distance_at(cur, prev), distance_at(cur, nxt)}};
            prev = cur;
        }
        ws.tadj_valid = true;
    }
    static void remove_edge(std::vector<std::array<int, 2>>& adj, int a, int b) noexcept {
        auto& v = adj[a]; if (v[0] == b) v[0] = -1; else { assert(v[1] == b); v[1] = -1; }
        auto& w = adj[b]; if (w[0] == a) w[0] = -1; else { assert(w[1] == a); w[1] = -1; }
    }
    static void add_edge(std::vector<std::array<int, 2>>& adj, int a, int b) noexcept {
        auto& v = adj[a]; assert(v[0] < 0 || v[1] < 0); v[v[0] < 0 ? 0 : 1] = b;
        auto& w = adj[b]; assert(w[0] < 0 || w[1] < 0); w[w[0] < 0 ? 0 : 1] = a;
    }
    bool trace_tour(Workspace& ws, ga::Genes out) const noexcept {
        int current = 0, previous = -1;
        for (int i = 0; i < n_; ++i) {
            ws.temp[i] = current;
            const auto adj = ws.adjacency[current];
            const int next = (adj[0] == previous) ? adj[1] : adj[0];
            if (next < 0 || (i + 1 < n_ && next == 0)) return false;
            previous = current; current = next;
        }
        if (current != 0) return false;
        std::copy(ws.temp.begin(), ws.temp.end(), out.begin());
        return true;
    }
    int init_components(Workspace& ws) const noexcept {
        std::fill(ws.component.begin(), ws.component.end(), -1);
        int count = 0;
        for (int i = 0; i < n_; ++i) if (ws.component[i] < 0) {
            int top = 0; ws.stack[top++] = i; ws.component[i] = count;
            ws.comp_head[count] = ws.comp_tail[count] = i; ws.comp_next[i] = -1; ws.comp_size[count] = 1;
            while (top) {
                const int u = ws.stack[--top];
                for (int v : ws.adjacency[u]) {
                    assert(v >= 0);
                    if (ws.component[v] < 0) {
                        ws.component[v] = count; ws.stack[top++] = v;
                        ws.comp_next[ws.comp_tail[count]] = v; ws.comp_tail[count] = v; ws.comp_next[v] = -1; ++ws.comp_size[count];
                    }
                }
            }
            ++count;
        }
        return count;
    }

    bool repair(Workspace& ws, ga::Budget& budget, int* merges_out = nullptr) const {
        const int total_comps = init_components(ws);
        if (merges_out) *merges_out = total_comps - 1;
        int active = total_comps;
        while (active > 1) {
            int c_min = -1, min_sz = n_ + 1;
            for (int c = 0; c < total_comps; ++c)
                if (ws.comp_size[c] > 0 && ws.comp_size[c] < min_sz) { min_sz = ws.comp_size[c]; c_min = c; }
            assert(c_min >= 0);
            double best = std::numeric_limits<double>::infinity();
            int a = -1, b = -1, c = -1, d = -1; bool flip = false;
            auto consider = [&](int u, std::array<int, 2> adj_u, double du0, double du1, int v, double duv) -> bool {
                const auto adj_v = ws.adjacency[v];
                for (int iv = 0; iv < 2; ++iv) {
                    const int vd = adj_v[iv];
                    const double dvd = distance_at(v, vd), duvd = distance_at(u, vd);
                    for (int iu = 0; iu < 2; ++iu) {
                        if (!budget.tick()) { ++ws.stats.repair_aborts; return false; }
                        const int ub = adj_u[iu];
                        const double du = (iu == 0 ? du0 : du1);
                        // Grouped subtraction avoids (+inf - +inf = NaN) on extreme finite coordinates.
                        const double delta = (duv - du) + (distance_at(ub, vd) - dvd);
                        const double alt = (duvd - du) + (distance_at(ub, v) - dvd);
                        if (delta < best) { best = delta; a = u; b = ub; c = v; d = vd; flip = false; }
                        if (alt < best) { best = alt; a = u; b = ub; c = v; d = vd; flip = true; }
                    }
                }
                return true;
            };
            for (int u = ws.comp_head[c_min]; u >= 0; u = ws.comp_next[u]) {
                const auto adj_u = ws.adjacency[u];
                const double du0 = distance_at(u, adj_u[0]), du1 = distance_at(u, adj_u[1]);
                const Neighbor* nbs = near_.data() + std::size_t(u) * k_;
                for (int q = 0; q < k_; ++q)
                    if (ws.component[nbs[q].city] != c_min && !consider(u, adj_u, du0, du1, nbs[q].city, nbs[q].dist))
                        return false;
            }
            if (a < 0) {
                for (int u = ws.comp_head[c_min]; u >= 0; u = ws.comp_next[u]) {
                    const auto adj_u = ws.adjacency[u];
                    const double du0 = distance_at(u, adj_u[0]), du1 = distance_at(u, adj_u[1]);
                    const double* dist_u = row_or_null(u);
                    for (int v = 0; v < n_; ++v)
                        if (ws.component[v] != c_min && !consider(u, adj_u, du0, du1, v, dist_row(dist_u, u, v)))
                            return false;
                }
            }
            if (a < 0) return false;
            const int c_other = ws.component[c];
            remove_edge(ws.adjacency, a, b); remove_edge(ws.adjacency, c, d);
            if (flip) { add_edge(ws.adjacency, a, d); add_edge(ws.adjacency, b, c); }
            else { add_edge(ws.adjacency, a, c); add_edge(ws.adjacency, b, d); }
            for (int u = ws.comp_head[c_min]; u >= 0; u = ws.comp_next[u]) ws.component[u] = c_other;
            ws.comp_next[ws.comp_tail[c_other]] = ws.comp_head[c_min];
            ws.comp_tail[c_other] = ws.comp_tail[c_min];
            ws.comp_size[c_other] += ws.comp_size[c_min];
            ws.comp_size[c_min] = 0;
            --active; ++ws.stats.repairs;
        }
        return true;
    }

    void flip_arc(ga::Genes x, Workspace& ws, int i, int j) const noexcept {
        if (i > j) std::swap(i, j);
        const int l = i + 1, r = j, len_in = r - l + 1, len_out = n_ - len_in;
        if (len_in <= len_out) {
            for (int p = l, q = r; p < q; ++p, --q) {
                std::swap(x[p], x[q]); ws.pos[x[p]] = p; ws.pos[x[q]] = q;
            }
        } else {
            int p = (r + 1 == n_) ? 0 : r + 1, q = (l == 0) ? n_ - 1 : l - 1;
            for (int steps = len_out / 2; steps--; ) {
                std::swap(x[p], x[q]); ws.pos[x[p]] = p; ws.pos[x[q]] = q;
                if (++p == n_) p = 0;
                if (--q < 0) q = n_ - 1;
            }
        }
        ws.tadj_valid = false;
    }

    // General exact k-opt verifier and applier (m in 2..7, sequential or non-sequential).
    bool try_apply_kopt(ga::Genes x, Workspace& ws, double& cost, double gain, int m,
                        const int broken[][2], const int added[][2], int* three_type_out = nullptr) const noexcept {
        assert(m >= 2 && m <= 7);
        int cuts[7];
        for (int s = 0; s < m; ++s) {
            const int pu = ws.pos[broken[s][0]], pv = ws.pos[broken[s][1]];
            if (after(pu) == pv) cuts[s] = pu;
            else if (after(pv) == pu) cuts[s] = pv;
            else return false;
            for (int prev = 0; prev < s; ++prev) if (cuts[prev] == cuts[s]) return false;
        }
        for (int s = 1; s < m; ++s) {
            int key = cuts[s], j = s - 1;
            while (j >= 0 && cuts[j] > key) { cuts[j + 1] = cuts[j]; --j; }
            cuts[j + 1] = key;
        }
        int ep[14], ext[14];
        for (int s = 0; s < m; ++s) {
            const int prev_cut = (s == 0) ? cuts[m - 1] : cuts[s - 1];
            ep[2 * s] = x[after(prev_cut)]; ep[2 * s + 1] = x[cuts[s]];
            ext[2 * s] = ext[2 * s + 1] = -1;
        }
        for (int s = 0; s < m; ++s) {
            const int u = added[s][0], v = added[s][1];
            int ea = -1, eb = -1;
            for (int e = 0; e < 2 * m; ++e) if (ext[e] < 0 && ep[e] == u) { ea = e; break; }
            if (ea < 0) return false;
            for (int e = 0; e < 2 * m; ++e) if (e != ea && ext[e] < 0 && ep[e] == v) { eb = e; break; }
            if (eb < 0) return false;
            ext[ea] = eb; ext[eb] = ea;
        }
        int order_seg[7], order_rev[7], cur = 0, visited = 0;
        do {
            order_seg[visited] = cur >> 1; order_rev[visited] = cur & 1;
            cur = ext[cur ^ 1]; ++visited;
        } while (cur != 0 && visited < m);
        if (visited != m || cur != 0) return false;
        if (three_type_out) {
            if (m != 3 || ext[1] == 2 || ext[3] == 4 || ext[5] == 0) return false;
            if (order_seg[1] == 1) *three_type_out = 0;
            else if (!order_rev[1] && !order_rev[2]) *three_type_out = 1;
            else if (!order_rev[1] && order_rev[2]) *three_type_out = 2;
            else *three_type_out = 3;
        }
        int p = cuts[0] + 1;
        for (int step = 1; step < m; ++step) {
            const int seg = order_seg[step], l = cuts[seg - 1] + 1, h = cuts[seg];
            if (order_rev[step]) for (int idx = h; idx >= l; --idx) ws.temp[p++] = x[idx];
            else for (int idx = l; idx <= h; ++idx) ws.temp[p++] = x[idx];
        }
        assert(p == cuts[m - 1] + 1);
        for (int idx = cuts[0] + 1; idx <= cuts[m - 1]; ++idx) { x[idx] = ws.temp[idx]; ws.pos[x[idx]] = idx; }
        if (ws.tadj_valid) {
            for (int s = 0; s < m; ++s) {
                const int u = broken[s][0], v = broken[s][1];
                if (ws.tadj[u].c[0] == v) ws.tadj[u].c[0] = -1; else { assert(ws.tadj[u].c[1] == v); ws.tadj[u].c[1] = -1; }
                if (ws.tadj[v].c[0] == u) ws.tadj[v].c[0] = -1; else { assert(ws.tadj[v].c[1] == u); ws.tadj[v].c[1] = -1; }
            }
            for (int s = 0; s < m; ++s) {
                const int u = added[s][0], v = added[s][1];
                const double d = distance_at(u, v);
                const int su = (ws.tadj[u].c[0] < 0) ? 0 : 1; ws.tadj[u].c[su] = v; ws.tadj[u].d[su] = d;
                const int sv = (ws.tadj[v].c[0] < 0) ? 0 : 1; ws.tadj[v].c[sv] = u; ws.tadj[v].d[sv] = d;
            }
        }
        cost -= gain;
        for (int s = 0; s < m; ++s) { ws.dont[broken[s][0]] = 0; ws.dont[broken[s][1]] = 0; }
        return true;
    }

    // Unified sequential gain-criterion k-opt DFS (m up to 7) trying highest-gain broken edge first.
    bool sequential_kopt(ga::Genes x, Workspace& ws, double& cost, ga::Budget& budget,
                         const Neighbor* cands, int stride, const int widths[6],
                         int max_depth, bool sorted_dist, unsigned char dlb_bit,
                         int max_nodes_per_root, bool count_three) const {
        if (max_depth < 3 || max_depth > 7 || n_ < 2 * max_depth || stride <= 0) return false;
        if (!ws.tadj_valid) sync_tadj(ga::readonly(x), ws);
        bool any_moved = false;
        int t[14];
        for (auto t1 : ws.order) {
            if (budget.stopped()) return any_moved;
            if (ws.dont[t1] & dlb_bit) continue;
            bool moved = false;
            int node_budget = max_nodes_per_root;
            const double* dist_t1 = row_or_null(t1);
            const auto adj1 = ws.tadj[t1];
            t[0] = t1;
            auto dfs = [&](auto& self, int depth, double g_prev) -> void {
                const int t_prev = t[2 * depth - 1];
                const auto adj_prev = ws.tadj[t_prev];
                const Neighbor* nbs = cands + std::size_t(t_prev) * stride;
                const int w = std::min(stride, widths[depth - 1]);
                int tried = 0;
                for (int q = 0; q < stride && tried < w && !moved && node_budget > 0; ++q) {
                    const double d_add = nbs[q].dist;
                    if (d_add >= g_prev - 1e-10) { if (sorted_dist) break; continue; }
                    const int t_odd = nbs[q].city;
                    if (t_odd == adj_prev.c[0] || t_odd == adj_prev.c[1]) continue;
                    ++tried;
                    if (depth >= 2) {
                        if (!budget.tick()) { node_budget = 0; return; }
                        --node_budget;
                    }
                    bool used = false;
                    for (int z = 0; z < 2 * depth; ++z) if (t[z] == t_odd) { used = true; break; }
                    if (used) continue;
                    t[2 * depth] = t_odd;
                    const double g_mid = g_prev - d_add;
                    const auto adj_odd = ws.tadj[t_odd];
                    const int m = depth + 1;
                    if (count_three && m == 3) ws.stats.three_attempts += 2;
                    // Greedy edge-break priority: try breaking the longer incident tour edge first.
                    const int first_s = (adj_odd.d[1] > adj_odd.d[0]) ? 1 : 0;
                    for (int step_s = 0; step_s < 2 && !moved && node_budget > 0; ++step_s) {
                        const int s = first_s ^ step_s;
                        const int t_even = adj_odd.c[s];
                        bool used_e = false;
                        for (int z = 0; z < 2 * depth; ++z) if (t[z] == t_even) { used_e = true; break; }
                        if (used_e) continue;
                        t[2 * depth + 1] = t_even;
                        const double g_next = g_mid + adj_odd.d[s];
                        if (m >= 3 && t_even != adj1.c[0] && t_even != adj1.c[1]) {
                            const double gain = g_next - dist_row(dist_t1, t1, t_even);
                            if (gain > 1e-10) {
                                int broken[7][2], added[7][2];
                                for (int k = 0; k < m; ++k) {
                                    broken[k][0] = t[2 * k]; broken[k][1] = t[2 * k + 1];
                                    added[k][0] = t[2 * k + 1]; added[k][1] = t[(2 * k + 2) % (2 * m)];
                                }
                                int type = 0;
                                if (try_apply_kopt(x, ws, cost, gain, m, broken, added, count_three ? &type : nullptr)) {
                                    if (count_three) { ++ws.stats.three_moves; ++ws.stats.three_types[type]; }
                                    else ++ws.stats.lk_moves;
                                    moved = any_moved = true;
                                    return;
                                }
                            }
                        }
                        if (m < max_depth && !budget.stopped()) self(self, depth + 1, g_next);
                    }
                }
            };
            const int first_dir = (adj1.d[1] > adj1.d[0]) ? 1 : 0;
            for (int step_d = 0; step_d < 2 && !moved && node_budget > 0; ++step_d) {
                const int dir = first_dir ^ step_d;
                t[1] = adj1.c[dir];
                dfs(dfs, 1, adj1.d[dir]);
            }
            if (!moved && !budget.stopped()) ws.dont[t1] |= dlb_bit;
        }
        return any_moved;
    }

    bool three_opt(ga::Genes x, Workspace& ws, double& cost, ga::Budget& budget) const {
        const int w = std::min(k_, config_.three_opt);
        if (w <= 0) return false;
        const int widths[6] = {w, w, 0, 0, 0, 0};
        return sequential_kopt(x, ws, cost, budget, near_.data(), k_, widths, 3, true, BIT_3OPT, 1000000, true);
    }

    bool lk_search(ga::Genes x, Workspace& ws, double& cost, ga::Budget& budget) const {
        const int depth = std::min({config_.lk_depth, 7, n_ / 2});
        if (depth < 3 || ka_ <= 0) return false;
        const int widths[6] = {8, 6, 5, 4, 3, 3};
        return sequential_kopt(x, ws, cost, budget, alpha_near_.data(), ka_, widths, depth, false, BIT_LK, 384, false);
    }

    // Non-sequential 4-opt (improving double-bridge) guided by alpha-nearness candidates.
    bool nonseq_four_opt(ga::Genes x, Workspace& ws, double& cost, ga::Budget& budget) const {
        if (!config_.nonseq_four_opt || n_ < 8 || ka_ <= 0) return false;
        const int w = std::min(ka_, 6);
        bool any_moved = false;
        for (auto a : ws.order) {
            if (budget.stopped()) return any_moved;
            if (ws.dont[a] & BIT_NS) continue;
            bool moved = false;
            int root_budget = 2048;
            for (int dir = 0; dir < 2 && !moved && root_budget > 0; ++dir) {
                const int i = ws.pos[a], ib = dir ? before(i) : after(i), b = x[ib];
                const double d_ab = distance_at(a, b);
                const Neighbor* nb_a = alpha_near_.data() + std::size_t(a) * ka_;
                const double* dist_b = row_or_null(b);
                for (int q = 0; q < w && !moved && root_budget > 0; ++q) {
                    const double d_ac = nb_a[q].dist;
                    if (d_ac >= d_ab - 1e-10) continue;
                    const int c = nb_a[q].city;
                    if (c == b) continue;
                    const int j = ws.pos[c], id = dir ? after(j) : before(j), d = x[id];
                    if (d == a || d == b) continue;
                    const double g1 = d_ab + distance_at(c, d) - d_ac - dist_row(dist_b, b, d);
                    if (g1 <= 1e-10) continue;
                    int lo = dir ? ib : i, hi = dir ? j : id;
                    if (lo > hi) std::swap(lo, hi);
                    const int len1 = hi - lo, len2 = n_ - len1;
                    if (len1 < 3 || len2 < 3) continue;
                    const bool iter_first = (len1 <= len2);
                    auto in_first = [&](int idx) -> bool { return idx > lo && idx <= hi; };
                    int idx = iter_first ? after(lo) : after(hi);
                    const int count_edges = (iter_first ? len1 : len2) - 1;
                    for (int step = 0; step < count_edges && !moved && root_budget > 0; ++step, idx = after(idx)) {
                        const int e = x[idx], f = x[after(idx)];
                        if (e == a || e == b || e == c || e == d || f == a || f == b || f == c || f == d) continue;
                        const double d_ef = distance_at(e, f);
                        const Neighbor* nb_e = alpha_near_.data() + std::size_t(e) * ka_;
                        const double* dist_f = row_or_null(f);
                        for (int r = 0; r < w && !moved && root_budget > 0; ++r) {
                            if (!budget.tick()) return any_moved;
                            --root_budget;
                            const int g = nb_e[r].city, kg = ws.pos[g];
                            if (in_first(kg) == iter_first) continue;
                            if (g == a || g == b || g == c || g == d || g == e || g == f) continue;
                            const double d_eg = nb_e[r].dist;
                            for (int sh = 0; sh < 2; ++sh) {
                                const int kh = sh ? before(kg) : after(kg), h = x[kh];
                                if (in_first(kh) == iter_first) continue;
                                if (h == a || h == b || h == c || h == d || h == e || h == f) continue;
                                const double d_gh = distance_at(g, h);
                                const double gd = g1 + d_ef + d_gh - d_eg - dist_row(dist_f, f, h);
                                const double gc = g1 + d_ef + d_gh - distance_at(e, h) - dist_row(dist_f, f, g);
                                const bool cross = (gc > gd);
                                const double gain = cross ? gc : gd;
                                if (gain <= 1e-10) continue;
                                const int b4[4][2] = {{a, b}, {c, d}, {e, f}, {g, h}};
                                const int a4[4][2] = {{a, c}, {b, d}, {e, cross ? h : g}, {f, cross ? g : h}};
                                if (try_apply_kopt(x, ws, cost, gain, 4, b4, a4)) {
                                    ++ws.stats.nonseq_moves; moved = any_moved = true; break;
                                }
                            }
                        }
                    }
                }
            }
            if (!moved && !budget.stopped()) ws.dont[a] |= BIT_NS;
        }
        return any_moved;
    }

    // Surgical O(|displacement|) Or-opt(1..3): shifts only the shorter displaced span between i and j.
    void relocate_segment(ga::Genes x, Workspace& ws, int i, int len, int j, bool rev) const noexcept {
        int seg[3];
        for (int s = 0; s < len; ++s) {
            int idx = i + s; if (idx >= n_) idx -= n_;
            seg[s] = x[idx];
        }
        if (rev) for (int l = 0, r = len - 1; l < r; ++l, --r) std::swap(seg[l], seg[r]);

        int i_end = i + len - 1; if (i_end >= n_) i_end -= n_;
        int fwd_count = j - i_end; if (fwd_count < 0) fwd_count += n_;
        const int bwd_count = n_ - len - fwd_count;

        if (fwd_count <= bwd_count) {
            int dst = i, src = after(i_end);
            for (int step = 0; step < fwd_count; ++step) {
                x[dst] = x[src];
                ws.pos[x[dst]] = dst;
                dst = after(dst);
                src = after(src);
            }
            for (int s = 0; s < len; ++s) {
                x[dst] = seg[s];
                ws.pos[seg[s]] = dst;
                dst = after(dst);
            }
        } else {
            int dst = i_end, src = before(i);
            for (int step = 0; step < bwd_count; ++step) {
                x[dst] = x[src];
                ws.pos[x[dst]] = dst;
                dst = before(dst);
                src = before(src);
            }
            int ins = after(j);
            for (int s = 0; s < len; ++s) {
                x[ins] = seg[s];
                ws.pos[seg[s]] = ins;
                ins = after(ins);
            }
        }
        ws.tadj_valid = false;
    }

    bool or_opt(ga::Genes x, Workspace& ws, double& cost, ga::Budget& budget) const {
        if (n_ < 5) return false;
        bool any_moved = false;
        const int max_len = std::min(3, n_ - 2), width = std::min(k_, 16);
        double max_edge = 0.0;
        for (int i = 0, prev = x[n_ - 1]; i < n_; ++i) {
            max_edge = std::max(max_edge, distance_at(prev, x[i])); prev = x[i];
        }
        for (auto a : ws.order) {
            if (budget.stopped()) return any_moved;
            if (ws.dont[a] & BIT_OR) continue;
            bool moved = false;
            for (int len = 1; len <= max_len && !moved; ++len) {
                const int i = ws.pos[a];
                int i_end = i + len - 1; if (i_end >= n_) i_end -= n_;
                const int prev = x[before(i)], next = x[after(i_end)], u1 = a, uL = x[i_end];
                const double d_pn = distance_at(prev, next);
                const double d_rem = distance_at(prev, u1) + distance_at(uL, next) - d_pn;
                const double cutoff = d_rem + max_edge - 1e-10;
                const Neighbor* nb_u1 = near_.data() + std::size_t(u1) * k_;
                const double* dist_uL = row_or_null(uL);
                for (int q = 0; q < width && !moved; ++q) {
                    const double d_bu1 = nb_u1[q].dist;
                    if (len == 1 && d_bu1 >= cutoff) break;
                    if (!budget.tick()) return any_moved;
                    ++ws.stats.opt_attempts;
                    const int b = nb_u1[q].city, j = ws.pos[b];
                    int rel = j - i; if (rel < 0) rel += n_;
                    if (rel < len || rel == n_ - 1) continue;
                    const int c = x[after(j)];
                    const double d_bc = distance_at(b, c);
                    const double d_uLc = dist_row(dist_uL, uL, c);
                    const double d_uLb = (len >= 2) ? dist_row(dist_uL, uL, b) : 0.0;
                    const double gain_fwd = d_rem + d_bc - d_bu1 - d_uLc;
                    const double gain_rev = (len >= 2) ? (d_rem + d_bc - d_uLb - distance_at(u1, c)) : -1.0;
                    const bool rev = gain_rev > gain_fwd;
                    const double gain = rev ? gain_rev : gain_fwd;
                    if (gain <= 1e-10) continue;
                    relocate_segment(x, ws, i, len, j, rev);
                    cost -= gain;
                    max_edge = std::max({max_edge, d_pn, rev ? d_uLb : d_bu1, rev ? distance_at(u1, c) : d_uLc});
                    ws.dont[prev] = ws.dont[u1] = ws.dont[uL] = ws.dont[next] = ws.dont[b] = ws.dont[c] = 0;
                    moved = any_moved = true; ++ws.stats.opt_moves;
                }
            }
            if (!moved && !budget.stopped()) ws.dont[a] |= BIT_OR;
        }
        return any_moved;
    }

#ifndef GA_CODINGAME
    // Exact flat-array 2D KD-tree k-NN builder:
    // - Build: O(N log N) time, O(N) auxiliary memory (candidate storage is O(N * k)).
    // - Queries: empirical O(N log N + N * k) on typical 2D distributions (including clustered, collinear,
    //   anisotropic, outlier, and extreme-scale clouds); theoretical worst case O(N^2) for exact k-NN.
    // - Coincident leaves: sorted by ascending city ID so each coincident leaf scans at most k + 1 entries.
    // - Exactness: 100% bit-identical to exhaustive search under pair_distance() with tie-break by smallest city ID.
    void build_sparse_kdtree_candidates(double gspan) {
        struct KdPt { double x, y; int id; };
        struct KdNode {
            double min_x, max_x, min_y, max_y;
            int left;   // >= 0: left child; -1: normal leaf; -2: coincident leaf
            int right;  // internal: right child; leaf: end index
            int beg;    // leaf: start index
        };
        constexpr int LEAF_MAX = 24;
        const bool use_sq = (gspan > 1e-130 && gspan < 1e130);
        const double int_pad = integer_distances_ ? 0.500001 : 0.0;
        sparse_stats_.builder = SparseBuilder::kdtree;

        std::vector<KdPt> pts(static_cast<std::size_t>(n_));
        for (int i = 0; i < n_; ++i) pts[static_cast<std::size_t>(i)] = {points_[i].x, points_[i].y, i};

        std::vector<KdNode> nodes;
        nodes.reserve(static_cast<std::size_t>(2 * (n_ / (LEAF_MAX / 2)) + 16));

        struct BuildFrame { int node_idx, beg, end, depth; };
        std::vector<BuildFrame> bstack;
        bstack.reserve(64);
        nodes.push_back({});
        bstack.push_back({0, 0, n_, 1});
        int max_depth = 1, leaf_cnt = 0;

        while (!bstack.empty()) {
            const auto f = bstack.back();
            bstack.pop_back();
            if (f.depth > max_depth) max_depth = f.depth;
            double min_x = pts[f.beg].x, max_x = min_x;
            double min_y = pts[f.beg].y, max_y = min_y;
            for (int p = f.beg + 1; p < f.end; ++p) {
                if (pts[p].x < min_x) min_x = pts[p].x;
                if (pts[p].x > max_x) max_x = pts[p].x;
                if (pts[p].y < min_y) min_y = pts[p].y;
                if (pts[p].y > max_y) max_y = pts[p].y;
            }
            const bool is_coinc = (min_x == max_x && min_y == max_y);
            if (is_coinc || (f.end - f.beg) <= LEAF_MAX) {
                if (is_coinc) {
                    auto cmp_id = [](const KdPt& a, const KdPt& b) noexcept { return a.id < b.id; };
                    if ((f.end - f.beg) > k_ + 1) {
                        std::nth_element(pts.begin() + f.beg, pts.begin() + f.beg + k_ + 1, pts.begin() + f.end, cmp_id);
                        std::sort(pts.begin() + f.beg, pts.begin() + f.beg + k_ + 1, cmp_id);
                    } else {
                        std::sort(pts.begin() + f.beg, pts.begin() + f.end, cmp_id);
                    }
                }
                nodes[f.node_idx] = {min_x, max_x, min_y, max_y, is_coinc ? -2 : -1, f.end, f.beg};
                ++leaf_cnt;
                continue;
            }
            const int mid = f.beg + (f.end - f.beg) / 2;
            if ((max_x - min_x) >= (max_y - min_y)) {
                std::nth_element(pts.begin() + f.beg, pts.begin() + mid, pts.begin() + f.end,
                    [](const KdPt& a, const KdPt& b) noexcept { return a.x < b.x; });
            } else {
                std::nth_element(pts.begin() + f.beg, pts.begin() + mid, pts.begin() + f.end,
                    [](const KdPt& a, const KdPt& b) noexcept { return a.y < b.y; });
            }
            const int left_idx = int(nodes.size());
            nodes.push_back({});
            const int right_idx = int(nodes.size());
            nodes.push_back({});
            nodes[f.node_idx] = {min_x, max_x, min_y, max_y, left_idx, right_idx, -1};
            bstack.push_back({right_idx, mid, f.end, f.depth + 1});
            bstack.push_back({left_idx, f.beg, mid, f.depth + 1});
        }
        sparse_stats_.kd_depth = max_depth;
        sparse_stats_.kd_nodes = int(nodes.size());
        sparse_stats_.kd_leaves = leaf_cnt;

        auto box_lb_sq = [](const KdNode& nd, double px, double py) noexcept -> double {
            const double dx = (px < nd.min_x) ? (nd.min_x - px) : (px > nd.max_x ? px - nd.max_x : 0.0);
            const double dy = (py < nd.min_y) ? (nd.min_y - py) : (py > nd.max_y ? py - nd.max_y : 0.0);
            return dx * dx + dy * dy;
        };
        auto box_lb_lin = [](const KdNode& nd, double px, double py) noexcept -> double {
            const double dx = (px < nd.min_x) ? (nd.min_x - px) : (px > nd.max_x ? px - nd.max_x : 0.0);
            const double dy = (py < nd.min_y) ? (nd.min_y - py) : (py > nd.max_y ? py - nd.max_y : 0.0);
            return euclid_distance(dx, dy);
        };

        std::vector<Neighbor> top(k_);
        struct QItem { int node; double lb; };
        QItem qstack[128];
        std::uint64_t tot_nodes = 0, tot_leaves = 0, tot_evals = 0, tot_sq_rej = 0, tot_ins = 0;

        // Iterate queries in spatial leaf order for cache locality.
        for (int q = 0; q < n_; ++q) {
            const int i = pts[q].id;
            const double px = pts[q].x, py = pts[q].y;
            int cnt = 0;
            double thresh = std::numeric_limits<double>::infinity();
            int sp = 0;
            qstack[sp++] = {0, 0.0};
            std::uint64_t q_nodes = 0, q_leaves = 0, q_evals = 0, q_sq_rej = 0, q_ins = 0;

            auto update_thresh = [&]() noexcept {
                const double b = top[k_ - 1].dist + int_pad;
                if (use_sq) {
                    if (b == 0.0) thresh = 0.0;
                    else if (b > 1e-140 && b < 1e140) thresh = b * b * (1.0 + 1e-11);
                    else thresh = std::numeric_limits<double>::infinity();
                } else {
                    thresh = b;
                }
            };

            while (sp > 0) {
                const QItem item = qstack[--sp];
                if (cnt == k_) {
                    if (use_sq ? (item.lb > thresh) : (item.lb * (1.0 - 1e-12) > thresh)) continue;
                }
                ++q_nodes;
                const KdNode& nd = nodes[item.node];
                if (nd.left < 0) {
                    ++q_leaves;
                    const int lim = (nd.left == -2) ? std::min(nd.right, nd.beg + k_ + 1) : nd.right;
                    for (int p = nd.beg; p < lim; ++p) {
                        const int v = pts[p].id;
                        if (v == i) continue;
                        const double dx = px - pts[p].x;
                        const double dy = py - pts[p].y;
                        double raw;
                        if (use_sq) {
                            const double d2 = dx * dx + dy * dy;
                            if (cnt == k_ && d2 > thresh) { ++q_sq_rej; continue; }
                            ++q_evals;
                            // d2 in (4e-300, 1e299) strictly implies max(|dx|,|dy|) in (1e-150, 1e150),
                            // matching euclid_distance(dx, dy) bit-for-bit without redundant squaring.
                            raw = (d2 > 4e-300 && d2 < 1e299) ? std::sqrt(d2) : euclid_distance(dx, dy);
                        } else {
                            ++q_evals;
                            raw = euclid_distance(dx, dy);
                        }
                        const double d = integer_distances_ ? std::floor(raw + 0.5) : raw;
                        if (cnt == k_ && (d > top[k_ - 1].dist || (d == top[k_ - 1].dist && v > top[k_ - 1].city)))
                            continue;
                        ++q_ins;
                        int pos = (cnt < k_) ? cnt++ : (k_ - 1);
                        while (pos > 0 && (d < top[pos - 1].dist || (d == top[pos - 1].dist && v < top[pos - 1].city))) {
                            top[pos] = top[pos - 1];
                            --pos;
                        }
                        top[pos] = {v, d};
                        if (cnt == k_) update_thresh();
                    }
                } else {
                    const double lb_l = use_sq ? box_lb_sq(nodes[nd.left], px, py) : box_lb_lin(nodes[nd.left], px, py);
                    const double lb_r = use_sq ? box_lb_sq(nodes[nd.right], px, py) : box_lb_lin(nodes[nd.right], px, py);
                    auto keep = [&](double lb) noexcept {
                        if (cnt < k_) return true;
                        return use_sq ? (lb <= thresh) : (lb * (1.0 - 1e-12) <= thresh);
                    };
                    if (lb_l <= lb_r) {
                        if (keep(lb_r)) qstack[sp++] = {nd.right, lb_r};
                        if (keep(lb_l)) qstack[sp++] = {nd.left, lb_l};
                    } else {
                        if (keep(lb_l)) qstack[sp++] = {nd.left, lb_l};
                        if (keep(lb_r)) qstack[sp++] = {nd.right, lb_r};
                    }
                }
            }
            tot_nodes += q_nodes;
            tot_leaves += q_leaves;
            tot_evals += q_evals;
            tot_sq_rej += q_sq_rej;
            tot_ins += q_ins;
            for (int j = 0; j < k_; ++j) near_[std::size_t(i) * k_ + j] = top[j];
            for (int j = 0; j < ka_; ++j) alpha_near_[std::size_t(i) * ka_ + j] = top[j];
        }
        sparse_stats_.kd_nodes_visited = tot_nodes;
        sparse_stats_.kd_leaves_visited = tot_leaves;
        sparse_stats_.dist_evals = tot_evals;
        sparse_stats_.sq_rejected = tot_sq_rej;
        sparse_stats_.top_insertions = tot_ins;
    }

    // Adaptive exact 2D sparse k-NN builder:
    // 1. All-coincident inputs: O(N * k) exact tie-broken construction.
    // 2. Well-balanced low-aspect point clouds: uniform spatial grid with exact squared-distance rejection.
    // 3. Adversarial/skewed/clustered/collinear/extreme-scale clouds: flat-array 2D KD-tree fallback.
    void build_sparse_grid_candidates() {
        sparse_stats_ = SparseBuildStats{};
        double min_x = points_[0].x, max_x = points_[0].x;
        double min_y = points_[0].y, max_y = points_[0].y;
        for (int i = 1; i < n_; ++i) {
            min_x = std::min(min_x, points_[i].x); max_x = std::max(max_x, points_[i].x);
            min_y = std::min(min_y, points_[i].y); max_y = std::max(max_y, points_[i].y);
        }
        const double span_x = max_x - min_x, span_y = max_y - min_y;
        if (span_x == 0.0 && span_y == 0.0) {
            sparse_stats_.builder = SparseBuilder::coincident_fast;
            sparse_stats_.aspect_ratio = 1.0;
            for (int i = 0; i < n_; ++i) {
                for (int j = 0; j < k_; ++j) {
                    const int v = (j < i) ? j : (j + 1);
                    near_[std::size_t(i) * k_ + j] = {v, 0.0};
                }
                for (int j = 0; j < ka_; ++j)
                    alpha_near_[std::size_t(i) * ka_ + j] = near_[std::size_t(i) * k_ + j];
            }
            return;
        }
        const double lo_span = std::min(span_x, span_y);
        const double hi_span = std::max(span_x, span_y);
        sparse_stats_.aspect_ratio = (lo_span > 0.0) ? (hi_span / lo_span) : std::numeric_limits<double>::infinity();
        const int G = std::min(256, std::max(4, int(std::sqrt(double(n_) / 4.0))));
        sparse_stats_.grid_dim = G;
        if (lo_span <= 1e-130 || hi_span >= 1e130 || hi_span > 4.0 * lo_span) {
            build_sparse_kdtree_candidates(hi_span);
            return;
        }
        const double cell_w = span_x / double(G);
        const double cell_h = span_y / double(G);
        if (!(cell_w > 0.0 && cell_h > 0.0)) {
            build_sparse_kdtree_candidates(hi_span);
            return;
        }

        const std::size_t ncells = std::size_t(G) * G;
        std::vector<int> cell_off(ncells + 1, 0);
        std::vector<int> city_cid(static_cast<std::size_t>(n_), 0);
        for (int i = 0; i < n_; ++i) {
            const double fx = std::floor((points_[i].x - min_x) / cell_w);
            const double fy = std::floor((points_[i].y - min_y) / cell_h);
            const int cx = int(std::min(double(G - 1), std::max(0.0, fx)));
            const int cy = int(std::min(double(G - 1), std::max(0.0, fy)));
            const int cid = cy * G + cx;
            city_cid[static_cast<std::size_t>(i)] = cid;
            ++cell_off[static_cast<std::size_t>(cid) + 1];
        }
        int max_cell = 0, nonempty = 0;
        for (std::size_t c = 0; c < ncells; ++c) {
            const int cnt_c = cell_off[c + 1];
            if (cnt_c > 0) {
                ++nonempty;
                if (cnt_c > max_cell) max_cell = cnt_c;
            }
            cell_off[c + 1] += cell_off[c];
        }
        sparse_stats_.max_cell_occupancy = max_cell;
        sparse_stats_.nonempty_cells = nonempty;
        const int max_allowed_cell = std::max(32, int(8.0 * double(n_) / double(ncells)));
        if (max_cell > max_allowed_cell) {
            build_sparse_kdtree_candidates(hi_span);
            return;
        }
        sparse_stats_.builder = SparseBuilder::uniform_grid;

        // Pack points contiguously by cell (cache-friendly sequential scan, zero linked-list chasing).
        struct GridPt { double x, y; int id; };
        std::vector<GridPt> gpts(static_cast<std::size_t>(n_));
        std::vector<int> cursor(cell_off.begin(), cell_off.begin() + static_cast<std::ptrdiff_t>(ncells));
        for (int i = 0; i < n_; ++i) {
            const int cid = city_cid[static_cast<std::size_t>(i)];
            gpts[static_cast<std::size_t>(cursor[static_cast<std::size_t>(cid)]++)] = {points_[i].x, points_[i].y, i};
        }

        std::vector<Neighbor> top(k_);
        const double int_pad = integer_distances_ ? 0.500001 : 0.0;
        const double margin = int_pad + 1e-11 * hi_span;
        std::uint64_t tot_evals = 0, tot_sq_rej = 0, tot_ins = 0;
        // Iterate queries in spatial cell order for L1/L2 cache reuse across adjacent queries.
        for (int cy = 0; cy < G; ++cy) {
            for (int cx = 0; cx < G; ++cx) {
                const int own_cid = cy * G + cx;
                for (int q = cell_off[static_cast<std::size_t>(own_cid)]; q < cell_off[static_cast<std::size_t>(own_cid) + 1]; ++q) {
                    const int i = gpts[static_cast<std::size_t>(q)].id;
                    const double px = gpts[static_cast<std::size_t>(q)].x;
                    const double py = gpts[static_cast<std::size_t>(q)].y;
                    int cnt = 0;
                    double thresh_sq = std::numeric_limits<double>::infinity();
                    std::uint64_t q_evals = 0, q_sq_rej = 0, q_ins = 0;

                    auto update_thresh = [&]() noexcept {
                        const double b = top[k_ - 1].dist + int_pad;
                        if (b == 0.0) thresh_sq = 0.0;
                        else if (b > 1e-140 && b < 1e140) thresh_sq = b * b * (1.0 + 1e-11);
                        else thresh_sq = std::numeric_limits<double>::infinity();
                    };

                    auto scan_cell = [&](int x, int y) noexcept {
                        const std::size_t cid = static_cast<std::size_t>(y * G + x);
                        const int beg = cell_off[cid], end = cell_off[cid + 1];
                        for (int p = beg; p < end; ++p) {
                            const int v = gpts[static_cast<std::size_t>(p)].id;
                            if (v == i) continue;
                            const double dx = px - gpts[static_cast<std::size_t>(p)].x;
                            const double dy = py - gpts[static_cast<std::size_t>(p)].y;
                            const double d2 = dx * dx + dy * dy;
                            if (cnt == k_ && d2 > thresh_sq) { ++q_sq_rej; continue; }
                            ++q_evals;
                            const double raw = (d2 > 4e-300 && d2 < 1e299) ? std::sqrt(d2) : euclid_distance(dx, dy);
                            const double d = integer_distances_ ? std::floor(raw + 0.5) : raw;
                            if (cnt == k_ && (d > top[k_ - 1].dist || (d == top[k_ - 1].dist && v > top[k_ - 1].city)))
                                continue;
                            ++q_ins;
                            int pos = (cnt < k_) ? cnt++ : (k_ - 1);
                            while (pos > 0 && (d < top[pos - 1].dist || (d == top[pos - 1].dist && v < top[pos - 1].city))) {
                                top[pos] = top[pos - 1];
                                --pos;
                            }
                            top[pos] = {v, d};
                            if (cnt == k_) update_thresh();
                        }
                    };

                    for (int r = 0; r < G; ++r) {
                        if (r > 0 && cnt == k_) {
                            double lb = std::numeric_limits<double>::infinity();
                            if (cx - r + 1 > 0)      lb = std::min(lb, px - (min_x + double(cx - r + 1) * cell_w));
                            if (cx + r - 1 < G - 1)  lb = std::min(lb, (min_x + double(cx + r) * cell_w) - px);
                            if (cy - r + 1 > 0)      lb = std::min(lb, py - (min_y + double(cy - r + 1) * cell_h));
                            if (cy + r - 1 < G - 1)  lb = std::min(lb, (min_y + double(cy + r) * cell_h) - py);
                            if (!std::isfinite(lb) || lb - margin > top[k_ - 1].dist) break;
                        }
                        if (r == 0) {
                            scan_cell(cx, cy);
                        } else {
                            const int x0 = std::max(0, cx - r), x1 = std::min(G - 1, cx + r);
                            if (cy - r >= 0) for (int x = x0; x <= x1; ++x) scan_cell(x, cy - r);
                            if (cy + r < G)  for (int x = x0; x <= x1; ++x) scan_cell(x, cy + r);
                            const int y0 = std::max(0, cy - r + 1), y1 = std::min(G - 1, cy + r - 1);
                            if (cx - r >= 0) for (int y = y0; y <= y1; ++y) scan_cell(cx - r, y);
                            if (cx + r < G)  for (int y = y0; y <= y1; ++y) scan_cell(cx + r, y);
                        }
                    }
                    tot_evals += q_evals;
                    tot_sq_rej += q_sq_rej;
                    tot_ins += q_ins;
                    for (int j = 0; j < k_; ++j) near_[std::size_t(i) * k_ + j] = top[j];
                    for (int j = 0; j < ka_; ++j) alpha_near_[std::size_t(i) * ka_ + j] = top[j];
                }
            }
        }
        sparse_stats_.dist_evals = tot_evals;
        sparse_stats_.sq_rejected = tot_sq_rej;
        sparse_stats_.top_insertions = tot_ins;
    }

    // Fast O(|E| log N) Sparse Quadrant-Bridged Held-Karp 1-Tree + Kruskal Union-by-Rank DSU Path-Max LCA.
    // Populates hybrid LKH near_ and alpha_near_ without allocating an N^2 distance matrix.
    void build_sparse_alpha_candidates(std::vector<Point> const& pts) {
        if (n_ < 6 || ka_ <= 0 || k_ <= 0) return;
        double min_x = pts[0].x, max_x = pts[0].x, min_y = pts[0].y, max_y = pts[0].y;
        for (int i = 1; i < n_; ++i) {
            min_x = std::min(min_x, pts[i].x); max_x = std::max(max_x, pts[i].x);
            min_y = std::min(min_y, pts[i].y); max_y = std::max(max_y, pts[i].y);
        }
        if (min_x == max_x && min_y == max_y) return;

        auto edge_dist = [&](int a, int b) noexcept -> double {
            if (dense_) return dist_[std::size_t(a) * n_ + b];
            const double d = euclid_distance(pts[a].x - pts[b].x, pts[a].y - pts[b].y);
            return integer_distances_ ? std::floor(d + 0.5) : d;
        };

        struct HkEdge { int u, v; double d; unsigned char in_tree; };
        std::vector<HkEdge> edges;
        const int knn_take = k_;
        edges.reserve(static_cast<std::size_t>(n_) * static_cast<std::size_t>(knn_take + 6));

        auto push_edge = [&](int a, int b, double d) {
            if (a == b || a < 0 || b < 0) return;
            if (a > b) std::swap(a, b);
            edges.push_back({a, b, d, 0});
        };

        // 1. Top Euclidean nearest-neighbor edges from near_
        for (int i = 0; i < n_; ++i) {
            const Neighbor* nb = near_.data() + std::size_t(i) * k_;
            for (int q = 0; q < knn_take; ++q) push_edge(i, nb[q].city, nb[q].dist);
        }

        // 2. Dual-axis (x & y) quadrant bridge edges + spatial ring backbone (guarantees valid 1-tree)
        std::vector<int> ord_x(static_cast<std::size_t>(n_)), ord_y(static_cast<std::size_t>(n_));
        std::vector<int> pos_y(static_cast<std::size_t>(n_));
        std::iota(ord_x.begin(), ord_x.end(), 0);
        std::sort(ord_x.begin(), ord_x.end(), [&](int a, int b) {
            return (pts[a].x != pts[b].x) ? (pts[a].x < pts[b].x)
                                          : ((pts[a].y != pts[b].y) ? (pts[a].y < pts[b].y) : (a < b));
        });
        std::iota(ord_y.begin(), ord_y.end(), 0);
        std::sort(ord_y.begin(), ord_y.end(), [&](int a, int b) {
            return (pts[a].y != pts[b].y) ? (pts[a].y < pts[b].y)
                                          : ((pts[a].x != pts[b].x) ? (pts[a].x < pts[b].x) : (a < b));
        });
        for (int idx = 0; idx < n_; ++idx) pos_y[static_cast<std::size_t>(ord_y[static_cast<std::size_t>(idx)])] = idx;

        const int stride = std::max(1, n_ / 16);
        for (int idx = 0; idx < n_; ++idx) {
            const int u = ord_x[static_cast<std::size_t>(idx)];
            const int nxt_u = ord_x[static_cast<std::size_t>((idx + 1) % n_)];
            push_edge(u, nxt_u, edge_dist(u, nxt_u));
            const int uy = ord_y[static_cast<std::size_t>(idx)];
            const int nxt_uy = ord_y[static_cast<std::size_t>((idx + 1) % n_)];
            push_edge(uy, nxt_uy, edge_dist(uy, nxt_uy));

            int q_best[4] = {-1, -1, -1, -1};
            double q_dist[4] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                                std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
            auto consider = [&](int v) noexcept {
                if (v == u) return;
                const double dx = pts[v].x - pts[u].x, dy = pts[v].y - pts[u].y;
                const int qid = (dx < 0.0 ? 1 : 0) + (dy < 0.0 ? 2 : 0);
                const double d = edge_dist(u, v);
                if (d < q_dist[qid]) { q_dist[qid] = d; q_best[qid] = v; }
            };
            const int lo = std::max(0, idx - 40), hi = std::min(n_ - 1, idx + 40);
            for (int t = lo; t <= hi; ++t) consider(ord_x[static_cast<std::size_t>(t)]);
            const int py = pos_y[static_cast<std::size_t>(u)];
            const int loy = std::max(0, py - 40), hiy = std::min(n_ - 1, py + 40);
            for (int t = loy; t <= hiy; ++t) consider(ord_y[static_cast<std::size_t>(t)]);
            for (int t = 0; t < n_; t += stride) consider(ord_x[static_cast<std::size_t>(t)]);
            for (int qid = 0; qid < 4; ++qid) {
                if (q_best[qid] >= 0) push_edge(u, q_best[qid], q_dist[qid]);
            }
        }
        push_edge(0, ord_x[0], edge_dist(0, ord_x[0]));
        push_edge(0, ord_x[static_cast<std::size_t>(n_ / 2)], edge_dist(0, ord_x[static_cast<std::size_t>(n_ / 2)]));

        // 2b. Inter-cluster portal bridging (k-NN connected components + coarse spatial grid cells)
        // Search small group pairs exhaustively and sample portals for larger pairs.
        {
            std::vector<int> cp(static_cast<std::size_t>(n_));
            std::iota(cp.begin(), cp.end(), 0);
            auto cfind = [&](int x) noexcept -> int {
                while (cp[static_cast<std::size_t>(x)] != x) {
                    cp[static_cast<std::size_t>(x)] = cp[static_cast<std::size_t>(cp[static_cast<std::size_t>(x)])];
                    x = cp[static_cast<std::size_t>(x)];
                }
                return x;
            };
            const int k_cc = std::min(k_, 8);
            for (int i = 0; i < n_; ++i) {
                const Neighbor* nb = near_.data() + std::size_t(i) * k_;
                int ri = cfind(i);
                for (int q = 0; q < k_cc; ++q) {
                    const int rj = cfind(nb[q].city);
                    if (ri != rj) { cp[static_cast<std::size_t>(rj)] = ri; }
                }
            }
            std::vector<int> cid(static_cast<std::size_t>(n_), -1);
            int num_comp = 0;
            for (int i = 0; i < n_; ++i) {
                const int r = cfind(i);
                if (cid[static_cast<std::size_t>(r)] < 0) cid[static_cast<std::size_t>(r)] = num_comp++;
            }
            for (int i = 0; i < n_; ++i) cid[static_cast<std::size_t>(i)] = cid[static_cast<std::size_t>(cfind(i))];

            auto bridge_groups = [&](std::vector<int> const& gid, int ng, int max_nbrs, int top_bridges) {
                if (ng < 2 || ng > 256) return;
                std::vector<int> goff(static_cast<std::size_t>(ng) + 1, 0);
                for (int i = 0; i < n_; ++i) ++goff[static_cast<std::size_t>(gid[static_cast<std::size_t>(i)]) + 1];
                for (int g = 0; g < ng; ++g) goff[static_cast<std::size_t>(g) + 1] += goff[static_cast<std::size_t>(g)];
                std::vector<int> gcur(goff.begin(), goff.begin() + ng);
                std::vector<int> gmem(static_cast<std::size_t>(n_));
                std::vector<double> gcx(static_cast<std::size_t>(ng), 0.0), gcy(static_cast<std::size_t>(ng), 0.0);
                for (int i = 0; i < n_; ++i) {
                    const int g = gid[static_cast<std::size_t>(i)];
                    gmem[static_cast<std::size_t>(gcur[static_cast<std::size_t>(g)]++)] = i;
                    gcx[static_cast<std::size_t>(g)] += pts[i].x;
                    gcy[static_cast<std::size_t>(g)] += pts[i].y;
                }
                for (int g = 0; g < ng; ++g) {
                    const int cnt = goff[static_cast<std::size_t>(g) + 1] - goff[static_cast<std::size_t>(g)];
                    if (cnt > 0) { gcx[static_cast<std::size_t>(g)] /= cnt; gcy[static_cast<std::size_t>(g)] /= cnt; }
                }
                // Precompute up to 8 extreme/boundary portal cities per group for large groups
                std::vector<int> portals(static_cast<std::size_t>(ng) * 8, -1);
                std::vector<int> pcnt(static_cast<std::size_t>(ng), 0);
                for (int g = 0; g < ng; ++g) {
                    const int b = goff[static_cast<std::size_t>(g)], e = goff[static_cast<std::size_t>(g) + 1];
                    if (b >= e) continue;
                    int ext[8];
                    for (int k = 0; k < 8; ++k) ext[k] = gmem[static_cast<std::size_t>(b)];
                    for (int t = b + 1; t < e; ++t) {
                        const int u = gmem[static_cast<std::size_t>(t)];
                        const double ux = pts[u].x, uy = pts[u].y;
                        if (ux < pts[ext[0]].x) ext[0] = u;
                        if (ux > pts[ext[1]].x) ext[1] = u;
                        if (uy < pts[ext[2]].y) ext[2] = u;
                        if (uy > pts[ext[3]].y) ext[3] = u;
                        if (ux + uy < pts[ext[4]].x + pts[ext[4]].y) ext[4] = u;
                        if (ux + uy > pts[ext[5]].x + pts[ext[5]].y) ext[5] = u;
                        if (ux - uy < pts[ext[6]].x - pts[ext[6]].y) ext[6] = u;
                        if (ux - uy > pts[ext[7]].x - pts[ext[7]].y) ext[7] = u;
                    }
                    int m = 0;
                    for (int k = 0; k < 8; ++k) {
                        bool dup = false;
                        for (int j = 0; j < m; ++j) if (portals[static_cast<std::size_t>(g) * 8 + j] == ext[k]) { dup = true; break; }
                        if (!dup) portals[static_cast<std::size_t>(g) * 8 + m++] = ext[k];
                    }
                    pcnt[static_cast<std::size_t>(g)] = m;
                }
                std::vector<int> gorder(static_cast<std::size_t>(ng));
                std::vector<double> gdist(static_cast<std::size_t>(ng));
                for (int g = 0; g < ng; ++g) {
                    const int b1 = goff[static_cast<std::size_t>(g)], e1 = goff[static_cast<std::size_t>(g) + 1];
                    const int s1 = e1 - b1;
                    if (s1 <= 0) continue;
                    int ocnt = 0;
                    for (int h = 0; h < ng; ++h) {
                        if (h == g || goff[static_cast<std::size_t>(h) + 1] <= goff[static_cast<std::size_t>(h)]) continue;
                        const double dx = gcx[static_cast<std::size_t>(h)] - gcx[static_cast<std::size_t>(g)];
                        const double dy = gcy[static_cast<std::size_t>(h)] - gcy[static_cast<std::size_t>(g)];
                        const double d2 = dx * dx + dy * dy;
                        gdist[static_cast<std::size_t>(h)] = std::isfinite(d2) ? d2 : std::numeric_limits<double>::infinity();
                        gorder[static_cast<std::size_t>(ocnt++)] = h;
                    }
                    const int take = std::min(max_nbrs, ocnt);
                    std::partial_sort(gorder.begin(), gorder.begin() + take, gorder.begin() + ocnt,
                        [&](int a, int b) {
                            const double da = gdist[static_cast<std::size_t>(a)], db = gdist[static_cast<std::size_t>(b)];
                            return (da != db) ? (da < db) : (a < b);
                        });
                    for (int ti = 0; ti < take; ++ti) {
                        const int h = gorder[static_cast<std::size_t>(ti)];
                        const int b2 = goff[static_cast<std::size_t>(h)], e2 = goff[static_cast<std::size_t>(h) + 1];
                        const int s2 = e2 - b2;
                        int bu[4] = {-1, -1, -1, -1}, bv[4] = {-1, -1, -1, -1};
                        double bd[4] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                                        std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
                        const int nb_keep = std::min(4, top_bridges);
                        auto try_pair = [&](int u, int v) noexcept {
                            const double d = edge_dist(u, v);
                            if (d >= bd[nb_keep - 1]) return;
                            int ins = nb_keep - 1;
                            while (ins > 0 && d < bd[ins - 1]) {
                                bd[ins] = bd[ins - 1]; bu[ins] = bu[ins - 1]; bv[ins] = bv[ins - 1];
                                --ins;
                            }
                            bd[ins] = d; bu[ins] = u; bv[ins] = v;
                        };
                        if (static_cast<std::size_t>(s1) * static_cast<std::size_t>(s2) <= 4096u) {
                            for (int i1 = b1; i1 < e1; ++i1) {
                                const int u = gmem[static_cast<std::size_t>(i1)];
                                for (int i2 = b2; i2 < e2; ++i2) try_pair(u, gmem[static_cast<std::size_t>(i2)]);
                            }
                        } else {
                            const int p1 = pcnt[static_cast<std::size_t>(g)], p2 = pcnt[static_cast<std::size_t>(h)];
                            const int st1 = std::max(1, s1 / 24), st2 = std::max(1, s2 / 24);
                            for (int k1 = 0; k1 < p1; ++k1) {
                                const int u = portals[static_cast<std::size_t>(g) * 8 + k1];
                                for (int k2 = 0; k2 < p2; ++k2) try_pair(u, portals[static_cast<std::size_t>(h) * 8 + k2]);
                                for (int i2 = b2; i2 < e2; i2 += st2) try_pair(u, gmem[static_cast<std::size_t>(i2)]);
                            }
                            for (int i1 = b1; i1 < e1; i1 += st1) {
                                const int u = gmem[static_cast<std::size_t>(i1)];
                                for (int k2 = 0; k2 < p2; ++k2) try_pair(u, portals[static_cast<std::size_t>(h) * 8 + k2]);
                            }
                        }
                        for (int k = 0; k < nb_keep; ++k) {
                            if (bu[k] >= 0) push_edge(bu[k], bv[k], bd[k]);
                        }
                    }
                }
            };

            if (num_comp >= 2 && num_comp <= 256) {
                bridge_groups(cid, num_comp, 8, 4);
            }
            // Coarse spatial grid cell bridging (handles multi-scale clusters bridged by sparse background points)
            const double dx_span = max_x - min_x;
            const double dy_span = max_y - min_y;
            if (std::isfinite(dx_span) && std::isfinite(dy_span) && (dx_span > 0.0 || dy_span > 0.0)) {
                const int gside = std::max(4, std::min(12, static_cast<int>(std::sqrt(double(n_) / 16.0))));
                const double inv_x = (dx_span > 0.0) ? (double(gside) / dx_span) : 0.0;
                const double inv_y = (dy_span > 0.0) ? (double(gside) / dy_span) : 0.0;
                std::vector<int> raw_cell(static_cast<std::size_t>(n_));
                std::vector<int> cell_map(static_cast<std::size_t>(gside * gside), -1);
                int num_cells = 0;
                for (int i = 0; i < n_; ++i) {
                    const double fx = (pts[i].x - min_x) * inv_x;
                    const double fy = (pts[i].y - min_y) * inv_y;
                    const int gx = std::isfinite(fx) ? std::max(0, std::min(gside - 1, static_cast<int>(fx))) : 0;
                    const int gy = std::isfinite(fy) ? std::max(0, std::min(gside - 1, static_cast<int>(fy))) : 0;
                    const int key = gy * gside + gx;
                    if (cell_map[static_cast<std::size_t>(key)] < 0) cell_map[static_cast<std::size_t>(key)] = num_cells++;
                    raw_cell[static_cast<std::size_t>(i)] = cell_map[static_cast<std::size_t>(key)];
                }
                if (num_cells >= 2 && num_cells <= 144) {
                    bridge_groups(raw_cell, num_cells, 6, 2);
                }
            }
        }

        std::sort(edges.begin(), edges.end(), [](HkEdge const& a, HkEdge const& b) {
            return (a.u != b.u) ? (a.u < b.u) : (a.v < b.v);
        });
        edges.erase(std::unique(edges.begin(), edges.end(), [](HkEdge const& a, HkEdge const& b) {
            return a.u == b.u && a.v == b.v;
        }), edges.end());
        const std::size_t m_edges = edges.size();
        if (m_edges < static_cast<std::size_t>(n_)) return;

        // 3. Held-Karp 1-tree subgradient ascent with Kruskal Union-by-Rank DSU (no path compression)
        std::vector<double> pi(static_cast<std::size_t>(n_), 0.0), best_pi(static_cast<std::size_t>(n_), 0.0);
        std::vector<double> dsu_w(static_cast<std::size_t>(n_), 0.0), e_cost(m_edges, 0.0);
        std::vector<int> deg(static_cast<std::size_t>(n_), 0), last_v(static_cast<std::size_t>(n_), 0);
        std::vector<int> dsu_p(static_cast<std::size_t>(n_), 0), dsu_r(static_cast<std::size_t>(n_), 0);
        std::vector<std::size_t> e_ord(m_edges);
        std::iota(e_ord.begin(), e_ord.end(), std::size_t(0));
        std::size_t spec_e2 = m_edges;

        auto dsu_root = [&](int x) noexcept -> int {
            while (dsu_p[static_cast<std::size_t>(x)] != x) x = dsu_p[static_cast<std::size_t>(x)];
            return x;
        };

        auto eval_1tree = [&](std::vector<double> const& p, bool mark_edges) -> double {
            for (std::size_t ei = 0; ei < m_edges; ++ei) {
                e_cost[ei] = edges[ei].d + p[static_cast<std::size_t>(edges[ei].u)] + p[static_cast<std::size_t>(edges[ei].v)];
                if (mark_edges) edges[ei].in_tree = 0;
            }
            std::sort(e_ord.begin(), e_ord.end(), [&](std::size_t a, std::size_t b) {
                return (e_cost[a] != e_cost[b]) ? (e_cost[a] < e_cost[b]) : (a < b);
            });
            std::fill(deg.begin(), deg.end(), 0);
            for (int i = 0; i < n_; ++i) {
                dsu_p[static_cast<std::size_t>(i)] = i;
                dsu_r[static_cast<std::size_t>(i)] = 0;
                dsu_w[static_cast<std::size_t>(i)] = 0.0;
            }
            double total = 0.0;
            int mst_cnt = 0, deg0 = 0;
            spec_e2 = m_edges;
            for (std::size_t ei : e_ord) {
                const int u = edges[ei].u, v = edges[ei].v;
                if (u == 0 || v == 0) {
                    if (deg0 == 1) {
                        if (spec_e2 == m_edges) spec_e2 = ei;
                        if (mst_cnt == n_ - 1 && spec_e2 < m_edges) break;
                        continue;
                    }
                    ++deg0;
                }
                int ru = dsu_root(u), rv = dsu_root(v);
                if (ru != rv) {
                    if (dsu_r[static_cast<std::size_t>(ru)] < dsu_r[static_cast<std::size_t>(rv)]) std::swap(ru, rv);
                    dsu_p[static_cast<std::size_t>(rv)] = ru;
                    dsu_w[static_cast<std::size_t>(rv)] = e_cost[ei];
                    if (dsu_r[static_cast<std::size_t>(ru)] == dsu_r[static_cast<std::size_t>(rv)])
                        ++dsu_r[static_cast<std::size_t>(ru)];
                    total += e_cost[ei];
                    ++deg[static_cast<std::size_t>(u)];
                    ++deg[static_cast<std::size_t>(v)];
                    if (mark_edges) edges[ei].in_tree = 1;
                    if (++mst_cnt == n_ - 1 && spec_e2 < m_edges) break;
                }
            }
            if (mst_cnt < n_ - 1 || spec_e2 == m_edges) return -std::numeric_limits<double>::infinity();
            total += e_cost[spec_e2];
            ++deg[static_cast<std::size_t>(edges[spec_e2].u)];
            ++deg[static_cast<std::size_t>(edges[spec_e2].v)];
            if (mark_edges) edges[spec_e2].in_tree = 1;
            double sum_p = 0.0;
            for (double x : p) sum_p += x;
            const double w = total - 2.0 * sum_p;
            return std::isfinite(w) ? w : -std::numeric_limits<double>::infinity();
        };

        const double W0 = eval_1tree(pi, false);
        if (!std::isfinite(W0) || W0 <= 1e-12) return;
        double best_W = W0, cur_W = W0;
        const int max_it = (n_ > 4000) ? 6 : ((n_ > 1500) ? 10 : 18);
        double step = W0 / (2.0 * double(n_));
        for (int it = 0; it < max_it; ++it) {
            // `deg` describes the 1-tree of the current `pi`: if it is already a tour, keep that exact `pi`
            // (checked BEFORE the subgradient step, like the dense ascent).
            bool all_two = true;
            for (int i = 0; i < n_ && all_two; ++i) all_two = (deg[static_cast<std::size_t>(i)] == 2);
            if (all_two) {
                if (cur_W >= best_W) { best_W = cur_W; best_pi = pi; }
                break;
            }
            double mean = 0.0;
            for (int i = 0; i < n_; ++i) {
                const int v = deg[static_cast<std::size_t>(i)] - 2;
                pi[static_cast<std::size_t>(i)] += step * (0.7 * double(v) + 0.3 * double(last_v[static_cast<std::size_t>(i)]));
                last_v[static_cast<std::size_t>(i)] = v;
                mean += pi[static_cast<std::size_t>(i)];
            }
            mean /= double(n_);
            for (double& x : pi) x -= mean;
            const double W = eval_1tree(pi, false);
            if (!std::isfinite(W)) break;
            cur_W = W;
            if (W > best_W) { best_W = W; best_pi = pi; }
            if (it == max_it / 2 || it == (3 * max_it) / 4) step *= 0.5;
        }
        if (eval_1tree(best_pi, true) < W0) {
            std::fill(best_pi.begin(), best_pi.end(), 0.0);
            best_W = eval_1tree(best_pi, true);
        }
        hk_bound_ = best_W;
        hk_bound_valid_ = false; // 1-tree restricted to the sparse candidate graph: NOT a proven lower bound
        sparse_stats_.hk_edges = static_cast<int>(m_edges);
        sparse_stats_.hk_1tree_bound = best_W;

        // 4. Exact MST path-max query directly on the height <= log2(N) Kruskal DSU tree (16 lines, O(log N))
        const double spec2_cost = (spec_e2 < m_edges) ? e_cost[spec_e2] : 0.0;
        const double eps_snap = 1e-12 * std::max(1.0, W0 / double(n_));
        auto dsu_path_max = [&](int u, int v) noexcept -> double {
            int du = 0, dv = 0;
            for (int x = u; dsu_p[static_cast<std::size_t>(x)] != x; x = dsu_p[static_cast<std::size_t>(x)]) ++du;
            for (int x = v; dsu_p[static_cast<std::size_t>(x)] != x; x = dsu_p[static_cast<std::size_t>(x)]) ++dv;
            double res = -std::numeric_limits<double>::infinity();
            while (du > dv) { res = std::max(res, dsu_w[static_cast<std::size_t>(u)]); u = dsu_p[static_cast<std::size_t>(u)]; --du; }
            while (dv > du) { res = std::max(res, dsu_w[static_cast<std::size_t>(v)]); v = dsu_p[static_cast<std::size_t>(v)]; --dv; }
            while (u != v) {
                res = std::max(res, std::max(dsu_w[static_cast<std::size_t>(u)], dsu_w[static_cast<std::size_t>(v)]));
                u = dsu_p[static_cast<std::size_t>(u)];
                v = dsu_p[static_cast<std::size_t>(v)];
            }
            return res;
        };

        struct AlphaEntry { double alpha, dist; int city; };
        std::vector<int> bucket_off(static_cast<std::size_t>(n_) + 1, 0);
        for (auto const& e : edges) {
            ++bucket_off[static_cast<std::size_t>(e.u) + 1];
            ++bucket_off[static_cast<std::size_t>(e.v) + 1];
        }
        for (int i = 0; i < n_; ++i)
            bucket_off[static_cast<std::size_t>(i) + 1] += bucket_off[static_cast<std::size_t>(i)];
        std::vector<int> cur_off(bucket_off.begin(), bucket_off.begin() + n_);
        std::vector<AlphaEntry> entries(m_edges * 2);

        for (std::size_t ei = 0; ei < m_edges; ++ei) {
            const int u = edges[ei].u, v = edges[ei].v;
            double a_val;
            if (edges[ei].in_tree) {
                a_val = -1.0;
            } else {
                const double beta = (u == 0 || v == 0) ? spec2_cost : dsu_path_max(u, v);
                a_val = std::max(0.0, e_cost[ei] - beta);
                if (a_val <= eps_snap) a_val = 0.0;
            }
            entries[static_cast<std::size_t>(cur_off[static_cast<std::size_t>(u)]++)] = {a_val, edges[ei].d, v};
            entries[static_cast<std::size_t>(cur_off[static_cast<std::size_t>(v)]++)] = {a_val, edges[ei].d, u};
        }

        const int alpha_quota = std::min(k_, std::max(8, k_ / 2));
        std::vector<Neighbor> merged(static_cast<std::size_t>(k_));
        for (int i = 0; i < n_; ++i) {
            const int beg = bucket_off[static_cast<std::size_t>(i)];
            const int end = bucket_off[static_cast<std::size_t>(i) + 1];
            const int len = end - beg;
            const int sort_k = std::min(std::max(ka_, alpha_quota), len);
            if (sort_k > 0) {
                std::partial_sort(entries.begin() + beg, entries.begin() + beg + sort_k, entries.begin() + end,
                    [](AlphaEntry const& a, AlphaEntry const& b) noexcept {
                        if (a.alpha != b.alpha) return a.alpha < b.alpha;
                        return (a.dist != b.dist) ? (a.dist < b.dist) : (a.city < b.city);
                    });
            }
            Neighbor* adst = alpha_near_.data() + std::size_t(i) * ka_;
            const int take_a = std::min(ka_, sort_k);
            for (int t = 0; t < take_a; ++t) {
                const auto& ent = entries[static_cast<std::size_t>(beg + t)];
                adst[t] = {ent.city, ent.dist};
            }
            Neighbor* ndst = near_.data() + std::size_t(i) * k_;
            if (take_a < ka_) {
                int filled = take_a;
                for (int q = 0; q < k_ && filled < ka_; ++q) {
                    bool dup = false;
                    for (int t = 0; t < filled; ++t) if (adst[t].city == ndst[q].city) { dup = true; break; }
                    if (!dup) adst[filled++] = ndst[q];
                }
            }
            if (!config_.sparse_alpha_candidates) continue;
            // Hybrid LKH candidate list in near_: top alpha_quota 1-tree candidates + Euclidean fill, sorted by (dist, city)
            int mcnt = 0;
            const int take_q = std::min(alpha_quota, sort_k);
            for (int t = 0; t < take_q; ++t) {
                const auto& ent = entries[static_cast<std::size_t>(beg + t)];
                merged[static_cast<std::size_t>(mcnt++)] = {ent.city, ent.dist};
            }
            for (int q = 0; q < k_ && mcnt < k_; ++q) {
                bool dup = false;
                for (int t = 0; t < mcnt; ++t) if (merged[static_cast<std::size_t>(t)].city == ndst[q].city) { dup = true; break; }
                if (!dup) merged[static_cast<std::size_t>(mcnt++)] = ndst[q];
            }
            std::sort(merged.begin(), merged.begin() + mcnt, [](Neighbor const& a, Neighbor const& b) noexcept {
                return (a.dist != b.dist) ? (a.dist < b.dist) : (a.city < b.city);
            });
            for (int j = 0; j < mcnt; ++j) ndst[j] = merged[static_cast<std::size_t>(j)];
        }
    }
#endif

    void build_candidates() {
        if (k_ <= 0) return;
#ifndef GA_CODINGAME
        if (!dense_) {
            build_sparse_grid_candidates();
            return;
        }
#endif
        std::vector<int> cand(n_);
#ifndef GA_CODINGAME
        const bool use_alpha = config_.alpha_candidates && !config_.sparse_alpha_candidates && n_ > k_ + 1 && n_ >= 6 && n_ <= 1500;
#else
        const bool use_alpha = config_.alpha_candidates && n_ > k_ + 1 && n_ >= 6 && n_ <= 1500;
#endif
        if (!use_alpha) {
            for (int i = 0; i < n_; ++i) {
                const double* row = dist_.data() + std::size_t(i) * n_;
                std::iota(cand.begin(), cand.end(), 0);
                std::partial_sort(cand.begin(), cand.begin() + k_ + 1, cand.end(), [&](int a, int b) {
                    if (a == i || b == i) return a == i && b != i;
                    return row[a] == row[b] ? a < b : row[a] < row[b];
                });
                for (int j = 0; j < k_; ++j) near_[std::size_t(i) * k_ + j] = {cand[j + 1], row[cand[j + 1]]};
                for (int j = 0; j < ka_; ++j) alpha_near_[std::size_t(i) * ka_ + j] = near_[std::size_t(i) * k_ + j];
            }
            return;
        }
        // Held-Karp 1-tree subgradient ascent (Helsgaun 2000).
        std::vector<double> pi(n_, 0.0), best_pi(n_, 0.0), key(n_), tree_w(n_);
        std::vector<int> parent(n_, -1), deg(n_, 0), last_v(n_, 0), in_mst(n_, 0);
        int special = 0, special_nb = 1;
        double special_cost = 0.0;
        auto one_tree = [&](std::vector<double> const& p) -> double {
            std::fill(in_mst.begin(), in_mst.end(), 0);
            std::fill(deg.begin(), deg.end(), 0);
            std::fill(parent.begin(), parent.end(), -1);
            const double* row0 = dist_.data();
            in_mst[0] = 1;
            for (int j = 1; j < n_; ++j) { key[j] = row0[j] + p[0] + p[j]; parent[j] = 0; }
            double total = 0.0;
            for (int step = 1; step < n_; ++step) {
                int u = -1; double best_k = std::numeric_limits<double>::infinity();
                for (int j = 1; j < n_; ++j) if (!in_mst[j] && key[j] < best_k) { best_k = key[j]; u = j; }
                if (u < 0) return -std::numeric_limits<double>::infinity();
                in_mst[u] = 1; tree_w[u] = best_k; total += best_k;
                ++deg[u]; ++deg[parent[u]];
                const double* row_u = dist_.data() + std::size_t(u) * n_;
                const double pu = p[u];
                for (int j = 1; j < n_; ++j) if (!in_mst[j]) {
                    const double c = row_u[j] + pu + p[j];
                    if (c < key[j]) { key[j] = c; parent[j] = u; }
                }
            }
            int child0 = -1;
            if (deg[0] == 1) for (int j = 1; j < n_; ++j) if (parent[j] == 0) { child0 = j; break; }
            special = -1; special_nb = -1; special_cost = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < n_; ++i) if (deg[i] == 1) {
                const int mst_nb = (i == 0) ? child0 : parent[i];
                const double* row_i = dist_.data() + std::size_t(i) * n_;
                const double pi_i = p[i];
                int best_j = -1; double best_c = std::numeric_limits<double>::infinity();
                for (int j = 0; j < n_; ++j) if (j != i && j != mst_nb) {
                    const double c = row_i[j] + pi_i + p[j];
                    if (c < best_c) { best_c = c; best_j = j; }
                }
                if (best_j >= 0 && best_c > special_cost) { special_cost = best_c; special = i; special_nb = best_j; }
            }
            if (special < 0) { special = 0; special_nb = 1; special_cost = dist_[1] + p[0] + p[1]; }
            ++deg[special]; ++deg[special_nb];
            double sum_p = 0.0; for (double x : p) sum_p += x;
            const double w = total + special_cost - 2.0 * sum_p;
            return std::isfinite(w) ? w : -std::numeric_limits<double>::infinity();
        };
        const double W0 = one_tree(pi);
        double W = W0, best_W = W0;
        if (std::isfinite(W0) && W0 > 1e-12) {
            const int max_iters = std::min(72, std::max(12, 24000 / n_));
            double step = W0 / (2.0 * n_);
#ifndef GA_CODINGAME
            int period = std::max(4, max_iters / 3);
#else
            int period = std::min(std::max(10, n_ / 2), 40);
#endif
            int total_iters = 0;
            while (period > 0 && step > 1e-9 * W0 / n_ && total_iters < max_iters) {
                for (int it = 0; it < period && total_iters < max_iters; ++it, ++total_iters) {
                    bool all_zero = true;
                    for (int i = 0; i < n_; ++i) if (deg[i] != 2) { all_zero = false; break; }
                    if (all_zero) {
                        if (W >= best_W) { best_W = W; best_pi = pi; }
                        period = 0; break;
                    }
                    double mean = 0.0;
                    for (int i = 0; i < n_; ++i) {
                        const int v = deg[i] - 2;
                        pi[i] += step * (0.7 * v + 0.3 * last_v[i]);
                        last_v[i] = v;
                        mean += pi[i];
                    }
                    mean /= n_;
                    for (double& x : pi) x -= mean;
                    W = one_tree(pi);
                    if (!std::isfinite(W)) { period = 0; break; }
                    if (W > best_W) { best_W = W; best_pi = pi; }
                }
                step *= 0.5;
                period /= 2;
            }
        }
        if (one_tree(best_pi) < W0) { std::fill(best_pi.begin(), best_pi.end(), 0.0); one_tree(best_pi); }
#ifndef GA_CODINGAME
        hk_bound_ = std::max(W0, best_W);
        hk_bound_valid_ = true;
#endif
        std::vector<int> head(n_, -1), to(2 * n_), nxt(2 * n_);
        std::vector<double> wgt(2 * n_);
        int ec = 0;
        auto add_arc = [&](int u, int v, double w) { to[ec] = v; wgt[ec] = w; nxt[ec] = head[u]; head[u] = ec++; };
        for (int u = 1; u < n_; ++u) {
            add_arc(u, parent[u], tree_w[u]);
            add_arc(parent[u], u, tree_w[u]);
        }
        std::vector<double> beta(n_), alpha(n_);
        std::vector<int> bfs_q(n_), bfs_p(n_);
        const int alpha_quota = std::min(k_, std::max(8, k_ / 2));
        const double eps_snap = 1e-12 * std::max(1.0, std::isfinite(W0) ? W0 / n_ : 1.0);
        for (int i = 0; i < n_; ++i) {
            int qh = 0, qt = 0;
            bfs_q[qt++] = i; bfs_p[i] = -1; beta[i] = -std::numeric_limits<double>::infinity();
            while (qh < qt) {
                const int u = bfs_q[qh++];
                for (int e = head[u]; e >= 0; e = nxt[e]) {
                    const int v = to[e];
                    if (v == bfs_p[u]) continue;
                    bfs_p[v] = u;
                    beta[v] = (u == i) ? wgt[e] : std::max(beta[u], wgt[e]);
                    bfs_q[qt++] = v;
                }
            }
            const double* row = dist_.data() + std::size_t(i) * n_;
            const double pi_i = best_pi[i];
            for (int j = 0; j < n_; ++j) {
                if (j == i) { alpha[j] = -2.0; continue; }
                const bool in_tree = (parent[j] == i || parent[i] == j ||
                                      (i == special && j == special_nb) || (j == special && i == special_nb));
                if (in_tree) alpha[j] = -1.0;
                else {
                    const double cij = row[j] + pi_i + best_pi[j];
                    double a_val = std::max(0.0, cij - ((i == special || j == special) ? special_cost : beta[j]));
                    if (a_val <= eps_snap) a_val = 0.0;
                    alpha[j] = a_val;
                }
            }
            std::iota(cand.begin(), cand.end(), 0);
            std::partial_sort(cand.begin(), cand.begin() + alpha_quota + 1, cand.end(), [&](int a, int b) {
                if (a == i || b == i) return a == i && b != i;
                if (alpha[a] != alpha[b]) return alpha[a] < alpha[b];
                return row[a] == row[b] ? a < b : row[a] < row[b];
            });
            for (int t = 0; t < ka_; ++t) alpha_near_[std::size_t(i) * ka_ + t] = {cand[t + 1], row[cand[t + 1]]};
            if (alpha_quota < k_) {
                std::partial_sort(cand.begin() + alpha_quota + 1, cand.begin() + k_ + 1, cand.end(), [&](int a, int b) {
                    return row[a] == row[b] ? a < b : row[a] < row[b];
                });
            }
            std::sort(cand.begin() + 1, cand.begin() + k_ + 1, [&](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] < row[b];
            });
            for (int j = 0; j < k_; ++j) near_[std::size_t(i) * k_ + j] = {cand[j + 1], row[cand[j + 1]]};
        }
    }

    // Uniform or localized non-sequential double-bridge perturbation (A B C D -> A D C B).
    void double_bridge(ga::Genes x, Workspace& ws, ga::Random& rng) const {
        if (n_ < 8) {
            if (n_ >= 4) {
                const int len = 2 + int(rng.index(n_ - 3));
                const int i = 1 + int(rng.index(n_ - len));
                std::reverse(x.begin() + i, x.begin() + i + len);
                normalize(x);
            }
            return;
        }
        const bool localized = (n_ >= 24 && (rng.next() & 1));
        const int span = localized ? std::min(n_ - 2, std::max(12, std::min(n_ / 2, 64))) : n_;
        const int rem = localized ? (span - 6) : (n_ - 8);
        const int m = rem + 3;
        int r[3];
        r[0] = int(rng.index(m - 2));
        r[1] = int(rng.index(m - 1)); if (r[1] == r[0]) r[1] = m - 2;
        r[2] = int(rng.index(m));     if (r[2] == r[0] || r[2] == r[1]) r[2] = m - 1;
        std::sort(r, r + 3);
        const int base = int(rng.index(n_));
        int cuts[4] = {
            base,
            (base + 2 + r[0]) % n_,
            (base + 3 + r[1]) % n_,
            (base + 4 + r[2]) % n_
        };
#ifndef GA_CODINGAME
        // Keep the original cuts as a fallback if the walk cannot separate four edges.
        if (config_.geometric_kick && n_ >= 24 && k_ >= 4 && (rng.next() & 1)) {
            positions(ga::readonly(x), ws);
            int walk[4] = {base};
            int count = 1;
            for (int trial = 0; trial < 24 && count < 4; ++trial) {
                const int city = x[walk[count - 1]];
                const auto idx = std::size_t(city) * k_ + rng.index(std::min(k_, 12));
                const int pos = ws.pos[near_[idx].city];
                bool separated = true;
                for (int j = 0; j < count; ++j) {
                    const int gap = std::abs(pos - walk[j]);
                    if (gap < 2 || gap == n_ - 1) { separated = false; break; }
                }
                if (separated) walk[count++] = pos;
            }
            if (count == 4) std::copy_n(walk, 4, cuts);
        }
#endif
        std::sort(cuts, cuts + 4);
        int p = 0;
        for (int i = 0; i <= cuts[0]; ++i) ws.temp[p++] = x[i];
        for (int i = cuts[2] + 1; i <= cuts[3]; ++i) ws.temp[p++] = x[i];
        for (int i = cuts[1] + 1; i <= cuts[2]; ++i) ws.temp[p++] = x[i];
        for (int i = cuts[0] + 1; i <= cuts[1]; ++i) ws.temp[p++] = x[i];
        for (int i = cuts[3] + 1; i < n_; ++i) ws.temp[p++] = x[i];
        assert(p == n_);
        std::copy(ws.temp.begin(), ws.temp.end(), x.begin());
        normalize(x);
    }

    // True O(n) Tinós-Whitley-Ochoa (2018) GPX2 pass:
    // Builds union graph G_u' (optionally ghost-splitting degree-4 vertices when split_deg4 == true),
    // finds connected components of G_u' \ E_common, verifies 2k-portal matching feasibility in O(n),
    // runs bounded max-cut-edge fusion (<= 6 O(n) rounds) for infeasible partitions, and selects the
    // exact minimum-cost parent independently across all 2^q combinations of feasible partitions.
    int gpx2_pass(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws,
                  bool split_deg4, double& gain_out, ga::Budget* budget) const {
        gain_out = 0.0;
        if (budget && !budget->tick()) return 0;
        for (int i = 0; i < n_; ++i) { ws.gpx_pos_a[a[i]] = i; ws.pos[b[i]] = i; }

        int V = n_;
        for (int v = 0; v < n_; ++v) {
            ws.gpx_ghost[v] = -1;
            ws.gpx_real[v] = v;
            if (split_deg4) {
                const int pa = ws.gpx_pos_a[v], pb = ws.pos[v];
                const int ap = a[before(pa)], an = a[after(pa)];
                const int bp = b[before(pb)], bn = b[after(pb)];
                const bool c_prev = (ap == bp || ap == bn);
                const bool c_next = (an == bp || an == bn);
                if (!c_prev && !c_next) {
                    ws.gpx_ghost[v] = V;
                    ws.gpx_real[V] = v;
                    ++V;
                }
            }
        }

        int len_a = 0, len_b = 0;
        for (int i = 0; i < n_; ++i) {
            const int v = a[i];
            ws.gpx_aseq[len_a++] = v;
            if (ws.gpx_ghost[v] >= 0) ws.gpx_aseq[len_a++] = ws.gpx_ghost[v];
        }
        for (int i = 0; i < n_; ++i) {
            const int v = b[i];
            ws.gpx_bseq[len_b++] = v;
            if (ws.gpx_ghost[v] >= 0) ws.gpx_bseq[len_b++] = ws.gpx_ghost[v];
        }
        assert(len_a == V && len_b == V);
        for (int i = 0; i < V; ++i) {
            const int u = ws.gpx_aseq[i], v = ws.gpx_aseq[(i + 1 == V) ? 0 : i + 1];
            ws.gpx_anext[u] = v; ws.gpx_aprev[v] = u;
        }
        for (int i = 0; i < V; ++i) {
            const int u = ws.gpx_bseq[i], v = ws.gpx_bseq[(i + 1 == V) ? 0 : i + 1];
            ws.gpx_bnext[u] = v; ws.gpx_bprev[v] = u;
        }

        auto is_common = [&](int u, int v) noexcept -> bool {
            return (ws.gpx_anext[u] == v || ws.gpx_aprev[u] == v) &&
                   (ws.gpx_bnext[u] == v || ws.gpx_bprev[u] == v);
        };

        std::fill(ws.gpx_comp.begin(), ws.gpx_comp.begin() + V, -1);
        int num_comps = 0;
        for (int u = 0; u < V; ++u) {
            if (ws.gpx_comp[u] >= 0) continue;
            if (is_common(u, ws.gpx_anext[u]) && is_common(u, ws.gpx_aprev[u])) continue;
            int qh = 0, qt = 0;
            ws.gpx_q[qt++] = u;
            ws.gpx_comp[u] = num_comps;
            while (qh < qt) {
                const int cur = ws.gpx_q[qh++];
                const int nbs[4] = {ws.gpx_anext[cur], ws.gpx_aprev[cur], ws.gpx_bnext[cur], ws.gpx_bprev[cur]};
                for (int w : nbs) {
                    if (ws.gpx_comp[w] < 0 && !is_common(cur, w)) {
                        ws.gpx_comp[w] = num_comps;
                        ws.gpx_q[qt++] = w;
                    }
                }
            }
            ++num_comps;
        }
        if (num_comps < 2) return 0;

        auto find_entry = [&](std::vector<int> const& seq, std::vector<int> const& prv) noexcept -> int {
            for (int i = 0; i < V; ++i) {
                const int u = seq[i], p = prv[u];
                if (ws.gpx_comp[u] >= 0 && is_common(p, u)) {
                    int cur = p;
                    while (ws.gpx_comp[cur] < 0) cur = prv[cur];
                    if (ws.gpx_comp[cur] != ws.gpx_comp[u]) return i;
                }
            }
            return -1;
        };

        int n_cuts = 0;
        auto evaluate_components = [&]() noexcept -> int {
            std::fill(ws.gpx_ca.begin(), ws.gpx_ca.begin() + num_comps, 0);
            std::fill(ws.gpx_cb.begin(), ws.gpx_cb.begin() + num_comps, 0);
            std::fill(ws.gpx_cost_a.begin(), ws.gpx_cost_a.begin() + num_comps, 0.0);
            std::fill(ws.gpx_cost_b.begin(), ws.gpx_cost_b.begin() + num_comps, 0.0);
            std::fill(ws.gpx_feas.begin(), ws.gpx_feas.begin() + num_comps, 1);
            std::fill(ws.gpx_mate.begin(), ws.gpx_mate.begin() + V, -1);
            n_cuts = 0;

            auto walk_parent = [&](std::vector<int> const& seq, std::vector<int> const& prv, bool is_b) noexcept -> bool {
                const int st = find_entry(seq, prv);
                if (st < 0) return false;
                int idx = st, cur_c = ws.gpx_comp[seq[idx]], entry_v = seq[idx], last_in_c = entry_v;
                double seg_cost = 0.0, chain_cost = 0.0;
                bool in_chain = false;
                for (int step = 0; step < V; ++step) {
                    if (budget && (step & 63) == 63 && !budget->tick()) return false;
                    const int u = seq[idx];
                    idx = (idx + 1 == V) ? 0 : idx + 1;
                    const int nxt = seq[idx];
                    const int ru = ws.gpx_real[u], rn = ws.gpx_real[nxt];
                    const double w = (ru == rn) ? 0.0 : distance_at(ru, rn);
                    if (ws.gpx_comp[nxt] < 0) {
                        in_chain = true; chain_cost += w;
                    } else if (ws.gpx_comp[nxt] == cur_c) {
                        seg_cost += (in_chain ? chain_cost : 0.0) + w;
                        chain_cost = 0.0; in_chain = false; last_in_c = nxt;
                    } else {
                        if (!is_b) {
                            ws.gpx_mate[entry_v] = last_in_c; ws.gpx_mate[last_in_c] = entry_v;
                            ws.gpx_cost_a[cur_c] += seg_cost; ++ws.gpx_ca[cur_c];
                            ws.gpx_cut_u[n_cuts] = cur_c; ws.gpx_cut_v[n_cuts] = ws.gpx_comp[nxt]; ++n_cuts;
                        } else {
                            if (ws.gpx_mate[entry_v] != last_in_c) ws.gpx_feas[cur_c] = 0;
                            ws.gpx_cost_b[cur_c] += seg_cost; ++ws.gpx_cb[cur_c];
                        }
                        cur_c = ws.gpx_comp[nxt]; entry_v = nxt; last_in_c = nxt;
                        seg_cost = 0.0; chain_cost = 0.0; in_chain = false;
                    }
                }
                return true;
            };
            if (!walk_parent(ws.gpx_aseq, ws.gpx_aprev, false) || !walk_parent(ws.gpx_bseq, ws.gpx_bprev, true))
                return -1;

            int infeas = 0;
            for (int c = 0; c < num_comps; ++c) {
                if (ws.gpx_ca[c] == 0 || ws.gpx_ca[c] != ws.gpx_cb[c]) ws.gpx_feas[c] = 0;
                if (!ws.gpx_feas[c]) ++infeas;
            }
            return infeas;
        };

        auto dsu_find = [&](int x) noexcept -> int {
            while (ws.gpx_dsu[x] != x) { ws.gpx_dsu[x] = ws.gpx_dsu[ws.gpx_dsu[x]]; x = ws.gpx_dsu[x]; }
            return x;
        };

        int infeas = evaluate_components();
        if (infeas < 0) return 0;
        for (int round = 0; round < 6 && infeas > 0 && num_comps > 1; ++round) {
            if (budget && !budget->tick()) return 0;
            std::fill(ws.gpx_cut_head.begin(), ws.gpx_cut_head.begin() + num_comps, -1);
            int ec = 0;
            for (int i = 0; i < n_cuts; ++i) {
                const int u = ws.gpx_cut_u[i], v = ws.gpx_cut_v[i];
                if (u == v) continue;
                ws.gpx_cut_to[ec] = v; ws.gpx_cut_nxt[ec] = ws.gpx_cut_head[u]; ws.gpx_cut_head[u] = ec++;
                ws.gpx_cut_to[ec] = u; ws.gpx_cut_nxt[ec] = ws.gpx_cut_head[v]; ws.gpx_cut_head[v] = ec++;
            }
            for (int c = 0; c < num_comps; ++c) ws.gpx_dsu[c] = c;
            bool merged_any = false;
            for (int c = 0; c < num_comps; ++c) {
                if (ws.gpx_feas[c]) continue;
                if (ws.gpx_stamp == std::numeric_limits<int>::max()) {
                    std::fill(ws.gpx_mstamp.begin(), ws.gpx_mstamp.end(), 0);
                    ws.gpx_stamp = 0;
                }
                const int cur_st = ++ws.gpx_stamp;
                int best_inf = -1, best_inf_cnt = 0;
                int best_any = -1, best_any_cnt = 0;
                for (int e = ws.gpx_cut_head[c]; e >= 0; e = ws.gpx_cut_nxt[e]) {
                    const int nb = ws.gpx_cut_to[e];
                    if (ws.gpx_mstamp[nb] != cur_st) { ws.gpx_mstamp[nb] = cur_st; ws.gpx_mcnt[nb] = 0; }
                    const int cnt = ++ws.gpx_mcnt[nb];
                    if (!ws.gpx_feas[nb] && cnt > best_inf_cnt) { best_inf_cnt = cnt; best_inf = nb; }
                    if (cnt > best_any_cnt) { best_any_cnt = cnt; best_any = nb; }
                }
                const int target = (best_inf >= 0) ? best_inf : best_any;
                if (target >= 0) {
                    const int r1 = dsu_find(c), r2 = dsu_find(target);
                    if (r1 != r2) { ws.gpx_dsu[r1] = r2; merged_any = true; }
                }
            }
            if (!merged_any) break;
            int new_comps = 0;
            std::fill(ws.gpx_remap.begin(), ws.gpx_remap.begin() + num_comps, -1);
            for (int c = 0; c < num_comps; ++c) {
                const int r = dsu_find(c);
                if (ws.gpx_remap[r] < 0) ws.gpx_remap[r] = new_comps++;
                ws.gpx_remap[c] = ws.gpx_remap[r];
            }
            if (new_comps == num_comps) break;
            for (int u = 0; u < V; ++u) if (ws.gpx_comp[u] >= 0) ws.gpx_comp[u] = ws.gpx_remap[ws.gpx_comp[u]];
            num_comps = new_comps;
            if (num_comps <= 1) return 0;
            infeas = evaluate_components();
            if (infeas < 0) return 0;
        }

        int switched = 0;
        double gain = 0.0;
        for (int c = 0; c < num_comps; ++c) {
            if (ws.gpx_feas[c] && ws.gpx_cost_b[c] < ws.gpx_cost_a[c] - 1e-11) {
                ws.gpx_use_b[c] = 1;
                ++switched;
                gain += ws.gpx_cost_a[c] - ws.gpx_cost_b[c];
            } else {
                ws.gpx_use_b[c] = 0;
            }
        }
        if (switched == 0) return 0;

        for (int u = 0; u < V; ++u) ws.gpx_cadj[u] = {-1, -1};
        bool graph_ok = true;
        auto add_e = [&](int u, int v) noexcept {
            if (u == v || u < 0 || u >= V || v < 0 || v >= V) { graph_ok = false; return; }
            if (ws.gpx_cadj[u][0] < 0) ws.gpx_cadj[u][0] = v;
            else if (ws.gpx_cadj[u][1] < 0) ws.gpx_cadj[u][1] = v;
            else graph_ok = false;
            if (ws.gpx_cadj[v][0] < 0) ws.gpx_cadj[v][0] = u;
            else if (ws.gpx_cadj[v][1] < 0) ws.gpx_cadj[v][1] = u;
            else graph_ok = false;
        };
        auto emit_edges = [&](std::vector<int> const& seq, std::vector<int> const& prv, bool is_b) noexcept {
            const int st = find_entry(seq, prv);
            if (st < 0) { graph_ok = false; return; }
            int idx = st, cur_c = ws.gpx_comp[seq[idx]], chain_start = -1;
            for (int step = 0; step < V; ++step) {
                const int u = seq[idx];
                const int next_idx = (idx + 1 == V) ? 0 : idx + 1;
                const int nxt = seq[next_idx];
                if (ws.gpx_comp[nxt] < 0) {
                    if (chain_start < 0) chain_start = idx;
                } else if (ws.gpx_comp[nxt] == cur_c) {
                    if (is_b ? (ws.gpx_use_b[cur_c] != 0) : (ws.gpx_use_b[cur_c] == 0)) {
                        if (chain_start >= 0) {
                            for (int p = chain_start; p != next_idx; p = (p + 1 == V) ? 0 : p + 1)
                                add_e(seq[p], seq[(p + 1 == V) ? 0 : p + 1]);
                        } else {
                            add_e(u, nxt);
                        }
                    }
                    chain_start = -1;
                } else {
                    if (!is_b) {
                        const int s_idx = (chain_start >= 0) ? chain_start : idx;
                        for (int p = s_idx; p != next_idx; p = (p + 1 == V) ? 0 : p + 1)
                            add_e(seq[p], seq[(p + 1 == V) ? 0 : p + 1]);
                    }
                    chain_start = -1;
                    cur_c = ws.gpx_comp[nxt];
                }
                idx = next_idx;
            }
        };
        emit_edges(ws.gpx_aseq, ws.gpx_aprev, false);
        emit_edges(ws.gpx_bseq, ws.gpx_bprev, true);
        if (!graph_ok) return 0;

        // Verify strict 2-regular single Hamiltonian cycle on G_u' and unique contraction of all n_ real cities.
        const std::uint32_t city_st = next_stamp(ws);
        int cur = 0, prev = -1, out_p = 0;
        for (int step = 0; step < V; ++step) {
            if (ws.gpx_cadj[cur][0] < 0 || ws.gpx_cadj[cur][1] < 0) return 0;
            const int city = ws.gpx_real[cur];
            if (out_p == 0 || ws.gpx_buf[out_p - 1] != city) {
                if (!(out_p == n_ && city == ws.gpx_buf[0])) {
                    if (out_p >= n_ || ws.seen[city] == city_st) return 0;
                    ws.seen[city] = city_st;
                    ws.gpx_buf[out_p++] = city;
                }
            }
            const int nxt = (ws.gpx_cadj[cur][0] == prev) ? ws.gpx_cadj[cur][1] : ws.gpx_cadj[cur][0];
            if (nxt < 0 || (step + 1 < V && nxt == 0)) return 0;
            prev = cur; cur = nxt;
        }
        if (cur != 0 || out_p != n_) return 0;
        gain_out = gain;
        return switched;
    }

    // Build a localized Block2 E-set via Tabu Search minimizing #C degree-4 portal vertices (Nagata Stage II).
    // Returns true strictly when a genuine multi-cycle E-set (best_selected >= 2) is constructed.
    bool build_block2_eset(Workspace& ws, int num_cycles, ga::Random& rng, ga::Budget& budget) const {
        if (num_cycles < 3) return false;
        std::fill(ws.v_links.begin(), ws.v_links.end(), 0);
        for (int c = 0; c < num_cycles; ++c) {
            ws.active_eset[c] = 0;
            ws.best_eset[c] = 0;
            ws.tabu[c] = 0;
        }

        int c_vertices = 0;
        int selected_count = 0;
        double sum_delta = 0.0;

        auto toggle_cycle = [&](int c) noexcept {
            const int sign = ws.active_eset[c] ? -1 : +1;
            ws.active_eset[c] ^= 1;
            selected_count += sign;
            sum_delta += sign * ws.cycle_deltas[c];
            for (int idx = ws.cycle_starts[c]; idx < ws.cycle_starts[c + 1]; ++idx) {
                const int e = ws.cycle[idx];
                for (int v : {ws.eu[e], ws.ev[e]}) {
                    if (ws.incidence[v][1] < 0) continue; // Only degree-4 G_AB vertices are mergeable C-portals
                    const bool was_c = (ws.v_links[v] == 2);
                    ws.v_links[v] += sign;
                    const bool now_c = (ws.v_links[v] == 2);
                    c_vertices += int(now_c) - int(was_c);
                }
            }
        };

        auto eval_toggle_c_diff = [&](int c) noexcept -> int {
            const int sign = ws.active_eset[c] ? -1 : +1;
            int dc = 0;
            for (int idx = ws.cycle_starts[c]; idx < ws.cycle_starts[c + 1]; ++idx) {
                const int e = ws.cycle[idx];
                for (int v : {ws.eu[e], ws.ev[e]}) {
                    if (ws.incidence[v][1] < 0) continue;
                    const bool was_c = (ws.v_links[v] == 2);
                    ws.v_links[v] += sign;
                    const bool now_c = (ws.v_links[v] == 2);
                    dc += int(now_c) - int(was_c);
                }
            }
            for (int idx = ws.cycle_starts[c]; idx < ws.cycle_starts[c + 1]; ++idx) {
                const int e = ws.cycle[idx];
                for (int v : {ws.eu[e], ws.ev[e]}) {
                    if (ws.incidence[v][1] < 0) continue;
                    ws.v_links[v] -= sign;
                }
            }
            return dc;
        };

        // Seed from a short AB-cycle that actually shares a degree-4 vertex with another cycle
        // (isolated AB-cycles have no mergeable neighbors for Block2).
        auto shares_deg4_with_other = [&](int c) noexcept -> bool {
            for (int idx = ws.cycle_starts[c]; idx < ws.cycle_starts[c + 1]; ++idx) {
                const int e = ws.cycle[idx];
                for (int v : {ws.eu[e], ws.ev[e]}) {
                    if (ws.incidence[v][1] < 0) continue;
                    // Count how many times cycle c touches v; if < 4, another cycle shares v!
                    int hits = 0;
                    for (int j = ws.cycle_starts[c]; j < ws.cycle_starts[c + 1]; ++j) {
                        const int ej = ws.cycle[j];
                        hits += int(ws.eu[ej] == v) + int(ws.ev[ej] == v);
                    }
                    if (hits < 4) return true;
                }
            }
            return false;
        };
        int seed_c = -1;
        for (int tries = 0; tries < 3; ++tries) {
            const int cand = int(rng.index(num_cycles));
            if (!shares_deg4_with_other(cand)) continue;
            if (seed_c < 0 || ws.cycle_starts[cand + 1] - ws.cycle_starts[cand] < ws.cycle_starts[seed_c + 1] - ws.cycle_starts[seed_c])
                seed_c = cand;
        }
        if (seed_c < 0) {
            for (int c = 0; c < num_cycles; ++c) {
                if (shares_deg4_with_other(c)) { seed_c = c; break; }
            }
            if (seed_c < 0) return false;
        }
        toggle_cycle(seed_c);
        int best_c = std::numeric_limits<int>::max();
        int best_selected = 0;
        double best_delta = std::numeric_limits<double>::infinity();

        const int max_steps = std::min(14, num_cycles * 2);
        for (int step = 1; step <= max_steps; ++step) {
            if (!budget.tick()) break;
            if (best_selected >= 2 && best_c <= 2) break;
            int chosen = -1;
            int chosen_c = std::numeric_limits<int>::max();
            double chosen_delta = std::numeric_limits<double>::infinity();

            for (int c = 0; c < num_cycles; ++c) {
                const int next_sel = selected_count + (ws.active_eset[c] ? -1 : +1);
                if (next_sel < 1 || next_sel >= num_cycles) continue;
                bool touches_eset = ws.active_eset[c] != 0;
                for (int idx = ws.cycle_starts[c]; idx < ws.cycle_starts[c + 1] && !touches_eset; ++idx) {
                    const int e = ws.cycle[idx];
                    if (ws.v_links[ws.eu[e]] > 0 || ws.v_links[ws.ev[e]] > 0) touches_eset = true;
                }
                if (!touches_eset) continue;
                const int cand_c = c_vertices + eval_toggle_c_diff(c);
                const double cand_d = sum_delta + (ws.active_eset[c] ? -ws.cycle_deltas[c] : ws.cycle_deltas[c]);
                const bool improves_best = (next_sel >= 2) &&
                    (cand_c < best_c || (cand_c == best_c && cand_d < best_delta - 1e-9));
                if (ws.tabu[c] > step && !improves_best) continue;
                if (cand_c < chosen_c || (cand_c == chosen_c && cand_d < chosen_delta)) {
                    chosen = c; chosen_c = cand_c; chosen_delta = cand_d;
                }
            }
            if (chosen < 0) break;
            toggle_cycle(chosen);
            ws.tabu[chosen] = step + 3 + int(rng.index(3));
            if (selected_count >= 2 &&
                (c_vertices < best_c || (c_vertices == best_c && sum_delta < best_delta - 1e-9))) {
                best_c = c_vertices;
                best_selected = selected_count;
                best_delta = sum_delta;
                for (int c = 0; c < num_cycles; ++c) ws.best_eset[c] = ws.active_eset[c];
            }
        }
        return best_selected >= 2;
    }

public:
#ifndef GA_CODINGAME
    TspStats& stats() noexcept { return default_ws_.stats; }
    TspStats const& stats() const noexcept { return default_ws_.stats; }
#endif

    Tsp(std::vector<Point> const& points, bool integer_distances = false, TspConfig config = {}) :
        n_(validate_args(points.size(), config)),
        k_(std::min(config.neighbours, std::max(0, n_ - 1))),
        ka_(std::min(k_, 8)),
#ifndef GA_CODINGAME
        dense_(n_ <= DENSE_LIMIT),
        integer_distances_(integer_distances),
#endif
        config_(config),
#ifndef GA_CODINGAME
        points_(dense_ ? std::vector<Point>{} : points),
        dist_(dense_ ? std::size_t(n_) * n_ : 0, 0.0),
#else
        dist_(std::size_t(n_) * n_, 0.0),
#endif
        near_(std::size_t(n_) * k_),
        alpha_near_(std::size_t(n_) * ka_)
#ifndef GA_CODINGAME
        , default_ws_(std::max(1, n_))
#endif
    {
        double min_x = points[0].x, max_x = points[0].x, min_y = points[0].y, max_y = points[0].y;
        for (auto const& pt : points) {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) throw std::invalid_argument("non-finite TSP coordinates");
            min_x = std::min(min_x, pt.x); max_x = std::max(max_x, pt.x);
            min_y = std::min(min_y, pt.y); max_y = std::max(max_y, pt.y);
        }
        if (!std::isfinite(std::hypot(max_x - min_x, max_y - min_y)))
            throw std::invalid_argument("overflowing TSP distance");
#ifndef GA_CODINGAME
        all_coincident_ = (!dense_ && min_x == max_x && min_y == max_y);
        if (dense_)
#endif
        {
            for (int i = 0; i < n_; ++i) for (int j = i + 1; j < n_; ++j) {
                const double d = euclid_distance(points[i].x - points[j].x, points[i].y - points[j].y);
                if (!std::isfinite(d)) throw std::invalid_argument("overflowing TSP distance");
                dist_[std::size_t(i) * n_ + j] = dist_[std::size_t(j) * n_ + i] = integer_distances ? std::floor(d + 0.5) : d;
            }
        }
        build_candidates();
#ifndef GA_CODINGAME
        // Dense mode always gets alpha-nearness LK candidates: the exact O(N^2) alpha above for N <= 1500 and the
        // sparse 1-tree alpha here for larger dense instances (alpha_near_ only; near_ keeps its Euclidean list).
        if (config_.alpha_candidates && (config_.sparse_alpha_candidates || (dense_ && n_ > 1500)) && n_ > k_ + 1 && n_ >= 6) {
            build_sparse_alpha_candidates(points);
        }
#endif
    }

    Workspace make_workspace() const { return Workspace(std::max(1, n_)); }

    std::size_t size() const noexcept { return n_; }
#ifndef GA_CODINGAME
    bool is_sparse() const noexcept { return !dense_; }
    std::uint64_t instance_id() const noexcept { return instance_id_; }
    SparseBuildStats const& sparse_build_stats() const noexcept { return sparse_stats_; }
    // Weight of the best Held-Karp 1-tree found during candidate construction (0 if none was built).
    // Dense mode: a proven lower bound on the optimal tour (one_tree_bound_valid() == true).
    // Sparse mode (`sparse_alpha_candidates`): the 1-tree is restricted to the sparse candidate graph, so the value
    // is only a quality estimate and may EXCEED the optimal tour (one_tree_bound_valid() == false).
    double one_tree_bound() const noexcept { return hk_bound_; }
    bool one_tree_bound_valid() const noexcept { return hk_bound_valid_; }
    int num_neighbours() const noexcept { return k_; }
    int num_alpha_neighbours() const noexcept { return ka_; }
    int neighbour_city(int u, int q) const noexcept { return near_[std::size_t(u) * k_ + q].city; }
    double neighbour_dist(int u, int q) const noexcept { return near_[std::size_t(u) * k_ + q].dist; }
    int alpha_neighbour_city(int u, int q) const noexcept { return alpha_near_[std::size_t(u) * ka_ + q].city; }
    double alpha_neighbour_dist(int u, int q) const noexcept { return alpha_near_[std::size_t(u) * ka_ + q].dist; }
    double distance_at(int a, int b) const noexcept {
#if defined(__GNUC__) || defined(__clang__)
        if (__builtin_expect(dense_, 1)) return dist_[std::size_t(a) * n_ + b];
#else
        if (dense_) return dist_[std::size_t(a) * n_ + b];
#endif
        return pair_distance(a, b);
    }
#else
    double distance_at(int a, int b) const noexcept { return dist_[std::size_t(a) * n_ + b]; }
#endif
    int after(int i) const noexcept { return i + 1 == n_ ? 0 : i + 1; }
    int before(int i) const noexcept { return i == 0 ? n_ - 1 : i - 1; }

#ifndef GA_CODINGAME
    double evaluate(ga::ConstGenes x) const {
        validate_genes(x, "Tsp::evaluate genome dimension mismatch");
#else
    double evaluate(ga::ConstGenes x) const noexcept {
#endif
        if (n_ <= 1) return 0.0;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int i = 1;
        for (; i + 3 < n_; i += 4) {
            s0 += distance_at(x[i - 1], x[i]);
            s1 += distance_at(x[i], x[i + 1]);
            s2 += distance_at(x[i + 1], x[i + 2]);
            s3 += distance_at(x[i + 2], x[i + 3]);
        }
        double score = (s0 + s1) + (s2 + s3);
        for (; i < n_; ++i) score += distance_at(x[i - 1], x[i]);
        return score + distance_at(x[n_ - 1], x[0]);
    }
#ifndef GA_CODINGAME
    double evaluate(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Tsp::evaluate incompatible Workspace");
        return evaluate(x);
    }

    std::uint64_t hash(ga::ConstGenes x) const {
        validate_genes(x, "Tsp::hash genome dimension mismatch");
#else
    double evaluate(ga::ConstGenes x, Workspace&) const noexcept { return evaluate(x); }

    std::uint64_t hash(ga::ConstGenes x) const noexcept {
#endif
        if (n_ < 3) return 1;
        std::uint64_t h = 0;
        int prev = x[n_ - 1];
        for (int i = 0; i < n_; ++i) {
            const int cur = x[i];
            h ^= undirected_edge_zobrist(prev, cur);
            prev = cur;
        }
        return h ? h : 1;
    }

    bool valid(ga::ConstGenes x, Workspace& ws) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::valid incompatible Workspace");
#endif
        if (x.size != std::size_t(n_) || x[0] != 0) return false;
        const std::uint32_t st = next_stamp(ws);
        for (auto i : x) {
            if (i < 0 || i >= n_ || ws.seen[i] == st) return false;
            ws.seen[i] = st;
        }
        return true;
    }
#ifndef GA_CODINGAME
    bool valid(ga::ConstGenes x) { return valid(x, default_ws_); }
#endif

    void normalize(ga::Genes x) const noexcept {
        auto i = std::find(x.begin(), x.end(), 0);
        if (i != x.begin() && i != x.end()) std::rotate(x.begin(), i, x.end());
    }

    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "Tsp::initialize genome dimension mismatch");
        sync_ws_owner(ws);
#endif
        ws.dirty_valid = false;
        ws.last_arm_valid = false;
        if (ordinal == 0) {
            ws.improve_calls = 0;
            ws.bandit.reset();
            ws.arm_work_ema = {{20000.0, 20000.0}};
            ws.polished_hashes.fill(0);
            ws.polished_pos = 0;
        }
        std::iota(x.begin(), x.end(), 0);
        if (n_ < 3) return;
#ifndef GA_CODINGAME
        if (all_coincident_) {
            if (ordinal > 0) rng.shuffle(x.data + 1, n_ - 1);
            return;
        }
#endif
        if (ordinal % 8 == 7) { rng.shuffle(x.data + 1, n_ - 1); return; }
        const std::uint32_t st = next_stamp(ws);
        int current = (ordinal == 0) ? 0 : int(rng.index(n_));
        x[0] = current; ws.seen[current] = st;
        const bool alpha_guided = (ka_ > 0 && (ordinal % 4 != 3));
        const int alpha_width = (ordinal % 4 == 0) ? 1 : (ordinal % 4 == 1 ? 2 : 3);
        for (int i = 1; i < n_; ++i) {
            int chosen = -1;
            if (alpha_guided) {
                const Neighbor* nb = alpha_near_.data() + std::size_t(current) * ka_;
                int avail[3], cnt = 0;
                for (int q = 0; q < ka_ && cnt < alpha_width; ++q)
                    if (ws.seen[nb[q].city] != st) avail[cnt++] = nb[q].city;
                if (cnt > 0) chosen = avail[rng.index(cnt)];
            }
            if (chosen < 0 && k_ > 0) {
                const Neighbor* nb = near_.data() + std::size_t(current) * k_;
                const int width = (ordinal % 4 >= 2) ? 3 : 1;
                int avail[3], cnt = 0;
                for (int q = 0; q < k_ && cnt < width; ++q)
                    if (ws.seen[nb[q].city] != st) avail[cnt++] = nb[q].city;
                if (cnt > 0) chosen = avail[rng.index(cnt)];
            }
            if (chosen < 0) {
                int choices[3] = {-1, -1, -1}; double costs[3] = {INFINITY, INFINITY, INFINITY};
                const int width = (ordinal % 4 >= 2) ? 3 : 1;
                const double* row = row_or_null(current);
                for (int v = 0; v < n_; ++v) if (ws.seen[v] != st) {
                    const double d = dist_row(row, current, v);
                    for (int s = 0; s < width; ++s) if (d < costs[s]) {
                        for (int t = width - 1; t > s; --t) { costs[t] = costs[t - 1]; choices[t] = choices[t - 1]; }
                        costs[s] = d; choices[s] = v; break;
                    }
                }
                chosen = choices[rng.index(std::min(width, n_ - i))];
            }
            current = chosen; x[i] = current; ws.seen[current] = st;
        }
        normalize(x);
    }
#ifndef GA_CODINGAME
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ordinal) { initialize(x, default_ws_, rng, ordinal); }
#endif

    double two_opt_delta(ga::ConstGenes x, int i, int j) const noexcept {
        return distance_at(x[i - 1], x[j]) + distance_at(x[i], x[after(j)])
             - distance_at(x[i - 1], x[i]) - distance_at(x[j], x[after(j)]);
    }
    void reverse(ga::Genes x, int i, int j, double& cost) const noexcept {
        cost += two_opt_delta(ga::readonly(x), i, j);
        std::reverse(x.begin() + i, x.begin() + j + 1);
    }

    void improve(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "Tsp::improve genome dimension mismatch");
        sync_ws_owner(ws);
#endif
        if (n_ < 4 || budget.stopped()) { ws.dirty_valid = false; ws.dirty_tour_hash = 0; return; }
#ifndef GA_CODINGAME
        // All-coincident fast-path: O(1) on already-normalized tours (x[0] == 0), O(N) if rotation is needed.
        // Explicitly clears all auxiliary DLB/adjacency/bandit scratch state (no local improvement is possible).
        if (all_coincident_) {
            normalize(x);
            cost = 0.0;
            ws.dirty_valid = false;
            ws.dirty_tour_hash = 0;
            ws.tadj_valid = false;
            ws.last_arm_valid = false;
            ws.last_arm_work = 1;
            return;
        }
#endif
        const bool want_inc = config_.incremental_dlb && ws.dirty_valid &&
                              (ws.dirty_tour_hash == hash(ga::readonly(x))) && ((++ws.improve_calls & 7) != 0);
        ws.dirty_valid = false;
        ws.dirty_tour_hash = 0;
        ws.tadj_valid = false;
        struct Normalizer {
            const Tsp& self; ga::Genes g; Workspace& w; ga::Budget& b; bool full;
            ~Normalizer() {
                self.normalize(g);
                if (full && !b.stopped()) record_polished(w, self.hash(ga::readonly(g)));
                w.last_arm_work = (b.work > w.arm_work_start) ? (b.work - w.arm_work_start) : 1;
            }
        } guard{*this, x, ws, budget, !want_inc};

        positions(ga::readonly(x), ws);
        const unsigned char skip_high = BIT_OR | BIT_3OPT | BIT_LK | BIT_NS;
        if (want_inc) {
            for (int i = 0; i < n_; ++i) ws.dont[i] = ws.dirty[i] ? 0 : skip_high;
        } else {
            std::fill(ws.dont.begin(), ws.dont.end(), 0);
        }
        std::iota(ws.order.begin(), ws.order.end(), 0); rng.shuffle(ws.order.data(), n_);
        bool changed = true;
        while (changed && !budget.stopped()) {
            changed = false;
            for (auto a : ws.order) {
                if (ws.dont[a] & BIT_2OPT) continue;
                bool moved = false;
                const Neighbor* nbs = near_.data() + std::size_t(a) * k_;
                for (int dir = 0; dir < 2 && !moved; ++dir) {
                    const int i = ws.pos[a], ib = dir ? before(i) : after(i), b = x[ib];
                    const double d_ab = distance_at(a, b);
                    const double* dist_b = row_or_null(b);
                    for (int q = 0; q < k_; ++q) {
                        const double d_ac = nbs[q].dist;
                        if (d_ac >= d_ab - 1e-10) break;
                        if (!budget.tick()) return;
                        ++ws.stats.opt_attempts;
                        const int c = nbs[q].city, j = ws.pos[c], id = dir ? before(j) : after(j), d = x[id];
                        if (c == b || d == a) continue;
                        const double delta = d_ac + dist_row(dist_b, b, d) - d_ab - distance_at(c, d);
                        if (delta < -1e-10) {
                            cost += delta;
                            flip_arc(x, ws, dir ? ib : i, dir ? id : j);
                            ws.dont[a] = ws.dont[b] = ws.dont[c] = ws.dont[d] = 0;
                            moved = changed = true; ++ws.stats.opt_moves; break;
                        }
                    }
                }
                if (!moved) ws.dont[a] |= BIT_2OPT;
            }
            if (changed) continue;
            if (config_.relocation && !budget.stopped()) changed = or_opt(x, ws, cost, budget);
            if (!changed && config_.three_opt > 0 && !budget.stopped()) changed = three_opt(x, ws, cost, budget);
            if (!changed && config_.lk_depth >= 3 && !budget.stopped()) changed = lk_search(x, ws, cost, budget);
            if (!changed && config_.nonseq_four_opt && !budget.stopped()) changed = nonseq_four_opt(x, ws, cost, budget);
        }
    }
#ifndef GA_CODINGAME
    void improve(ga::Genes x, double& cost, ga::Random& rng, ga::Budget& budget) {
        improve(x, cost, default_ws_, rng, budget);
    }
#endif

    // True O(n) Generalized Partition Crossover 2 (Tinós, Whitley & Ochoa 2018):
    // Evaluates three complementary O(n) union-graph decompositions on the original parents (a, b):
    //   1) G_u \ (E_A ∩ E_B) without degree-4 splitting (exact common-edge 2k-portal matching + bounded fusion),
    //   2) ghost-split degree-4 portals aligned with b forward,
    //   3) ghost-split degree-4 portals aligned with b reversed;
    // selects the strictly best improving candidate, then performs one refinement pass in the opposite orientation
    // so mixed-orientation components are also combined. Zero heap allocations.
    bool gpx2(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Budget* budget = nullptr) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::gpx2 incompatible Workspace");
        validate_genes(a, "Tsp::gpx2 genome a dimension mismatch");
        validate_genes(b, "Tsp::gpx2 genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Tsp::gpx2 output genome dimension mismatch");
        sync_ws_owner(ws);
#endif
        ga::copy(a, out);
        ws.dirty_valid = false;
        ws.dirty_tour_hash = 0;
        ++ws.stats.gpx_calls;
        if (n_ < 6 || (budget && budget->stopped())) return false;

        double best_gain = 0.0;
        int best_sw = 0, best_mode = 0;
        auto try_mode = [&](ga::ConstGenes p1, ga::ConstGenes p2, bool s4, int mode) {
            if (budget && budget->stopped()) return;
            double g = 0.0;
            const int sw = gpx2_pass(p1, p2, ws, s4, g, budget);
            if (sw > 0 && g > best_gain + 1e-11) {
                best_gain = g;
                best_sw = sw;
                best_mode = mode;
                std::copy(ws.gpx_buf.begin(), ws.gpx_buf.end(), out.begin());
            }
        };

        try_mode(a, b, false, 1);
        // Run degree-4 ghost-split passes only when Pass 1 did not already yield a distinct hybrid.
        if (best_sw == 0 || same(ga::readonly(out), b)) {
            try_mode(a, b, true, 2);
            for (int i = 0; i < n_; ++i) ws.gpx_brev[i] = b[n_ - 1 - i];
            const ga::ConstGenes bv_rev{ws.gpx_brev.data(), std::size_t(n_)};
            try_mode(a, bv_rev, true, 3);
            if (best_sw > 0 && !(budget && budget->stopped())) {
                double g2 = 0.0;
                const int sw2 = gpx2_pass(ga::readonly(out), (best_mode == 3) ? b : bv_rev, ws, true, g2, budget);
                if (sw2 > 0 && g2 > 1e-11) {
                    std::copy(ws.gpx_buf.begin(), ws.gpx_buf.end(), out.begin());
                    best_sw += sw2;
                }
            }
        }
        if (best_sw <= 0) return false;

        normalize(out);
        ws.stats.gpx_components += static_cast<std::uint64_t>(best_sw);
        ++ws.stats.gpx_success;
        return true;
    }
#ifndef GA_CODINGAME
    bool gpx2(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out) { return gpx2(a, b, out, default_ws_, nullptr); }
#endif

    void ox(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::ox incompatible Workspace");
        validate_genes(a, "Tsp::ox genome a dimension mismatch");
        validate_genes(b, "Tsp::ox genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Tsp::ox output genome dimension mismatch");
        sync_ws_owner(ws);
#endif
        ws.dirty_valid = false;
        if (n_ < 3) { ga::copy(a, out); return; }
        int l = int(rng.index(n_)), r = int(rng.index(n_)); if (l > r) std::swap(l, r);
        const std::uint32_t st = next_stamp(ws);
        for (int i = l; i <= r; ++i) { out[i] = a[i]; ws.seen[a[i]] = st; }
        int p = (r + 1 == n_) ? 0 : r + 1, idx = p;
        for (int j = 0; j < n_; ++j) {
            const auto v = b[idx];
            if (++idx == n_) idx = 0;
            if (ws.seen[v] != st) { out[p] = v; if (++p == n_) p = 0; }
        }
        normalize(out);
    }
#ifndef GA_CODINGAME
    void ox(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng) { ox(a, b, out, default_ws_, rng); }
#endif

    // EAX V4: adaptive brood on amortized G_AB + Stage II Block2 #C minimization.
    bool eax_core(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws,
                  ga::Random& rng, ga::Budget& budget, bool prefer_block2, int brood_limit) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::eax incompatible Workspace");
        validate_genes(a, "Tsp::eax genome a dimension mismatch");
        validate_genes(b, "Tsp::eax genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Tsp::eax output genome dimension mismatch");
        sync_ws_owner(ws);
#endif
        ga::copy(a, out);
        ws.dirty_valid = false;
        if (n_ < 4 || budget.stopped()) return false;

        for (int i = 0; i < n_; ++i) ws.base_adj[a[i]] = {a[before(i)], a[after(i)]};
        for (auto& v : ws.incidence) v = {-1, -1, -1, -1};
        int edges = 0;
        auto add_coloured = [&](int u, int v, int colour) {
            const int e = edges++; ws.eu[e] = u; ws.ev[e] = v; ws.colour[e] = colour;
            for (int node : {u, v}) {
                int slot = 2 * colour; if (ws.incidence[node][slot] >= 0) ++slot;
                ws.incidence[node][slot] = e;
            }
        };
        positions(b, ws);
        for (int i = 0; i < n_; ++i) {
            const int u = a[i], v = a[after(i)], p = ws.pos[u];
            if (b[after(p)] != v && b[before(p)] != v) add_coloured(u, v, 0);
        }
        const int red_edges = edges;
        if (!edges) return false;

        for (int i = 0; i < n_; ++i) {
            const int u = b[i], v = b[after(i)];
            if (ws.base_adj[u][0] != v && ws.base_adj[u][1] != v) add_coloured(u, v, 1);
        }
        auto set_pair = [&](int e, int v, int other) { if (ws.eu[e] == v) ws.paired_u[e] = other; else ws.paired_v[e] = other; };
        for (int v = 0; v < n_; ++v) {
            auto inc = ws.incidence[v];
            if (inc[0] < 0) continue;
            if (inc[1] >= 0 && (rng.next() & 1)) std::swap(inc[2], inc[3]);
            for (int i = 0; i < 2; ++i) if (inc[i] >= 0) {
                assert(inc[i + 2] >= 0);
                set_pair(inc[i], v, inc[i + 2]); set_pair(inc[i + 2], v, inc[i]);
            }
        }
        std::fill(ws.edge_used.begin(), ws.edge_used.begin() + edges, 0);
        int num_cycles = 0, total_len = 0;
        for (int seed_e = 0; seed_e < red_edges; ++seed_e) if (!ws.edge_used[seed_e]) {
            int e = seed_e, start = e, v = ws.eu[e], start_v = v;
            ws.cycle_starts[num_cycles] = total_len;
            double delta = 0.0;
            do {
                if (!budget.tick()) return false;
                assert(total_len < 2 * n_);
                ws.edge_used[e] = 1; ws.cycle[total_len++] = e;
                const double w_e = distance_at(ws.eu[e], ws.ev[e]);
                delta += (ws.colour[e] == 1) ? w_e : -w_e;
                const int w = (ws.eu[e] == v) ? ws.ev[e] : ws.eu[e];
                e = (ws.eu[e] == w) ? ws.paired_u[e] : ws.paired_v[e]; v = w;
            } while (e != start || v != start_v);
            ws.cycle_deltas[num_cycles++] = delta;
        }
        ws.cycle_starts[num_cycles] = total_len;
        if (num_cycles <= 1) return false;

        const int trials = std::max(1, std::min(brood_limit, num_cycles));
        double best_len = std::numeric_limits<double>::infinity();
        bool have_best = false;
        int picked_cycles[32];
        int num_picked = 0;

        for (int tr = 0; tr < trials && !budget.stopped(); ++tr) {
            std::fill(ws.active_eset.begin(), ws.active_eset.begin() + num_cycles, 0);
            double raw_delta = 0.0;
            const bool use_b2 = config_.eax_block2 && num_cycles >= 3 && prefer_block2 && tr == 0;
            if (use_b2 && build_block2_eset(ws, num_cycles, rng, budget)) {
                for (int c = 0; c < num_cycles; ++c) {
                    ws.active_eset[c] = ws.best_eset[c];
                    if (ws.active_eset[c]) raw_delta += ws.cycle_deltas[c];
                }
                ++ws.stats.block2_uses;
            } else if (num_cycles >= 3 && prefer_block2 && tr > 0) {
                int picked = 0;
                for (int c = 0; c < num_cycles; ++c) {
                    ws.active_eset[c] = int(rng.next() & 1);
                    picked += ws.active_eset[c];
                    if (ws.active_eset[c]) raw_delta += ws.cycle_deltas[c];
                }
                if (picked == 0) { int c = int(rng.index(num_cycles)); ws.active_eset[c] = 1; raw_delta = ws.cycle_deltas[c]; }
                else if (picked == num_cycles) { int c = int(rng.index(num_cycles)); ws.active_eset[c] = 0; raw_delta -= ws.cycle_deltas[c]; }
            } else {
                int pick = int(rng.index(num_cycles)), alt = int(rng.index(num_cycles));
                if (ws.cycle_deltas[alt] < ws.cycle_deltas[pick]) pick = alt;
                for (int tries = 0; tries < 4; ++tries) {
                    bool dup = false;
                    for (int p = 0; p < num_picked; ++p) if (picked_cycles[p] == pick) { dup = true; break; }
                    if (!dup) break;
                    pick = (pick + 1 + int(rng.index(num_cycles - 1))) % num_cycles;
                }
                if (num_picked < 32) picked_cycles[num_picked++] = pick;
                ws.active_eset[pick] = 1;
                raw_delta = ws.cycle_deltas[pick];
            }

            std::memcpy(ws.adjacency.data(), ws.base_adj.data(), std::size_t(n_) * sizeof(std::array<int, 2>));
            for (int col = 0; col < 2; ++col) {
                for (int c = 0; c < num_cycles; ++c) if (ws.active_eset[c]) {
                    for (int i = ws.cycle_starts[c]; i < ws.cycle_starts[c + 1]; ++i) {
                        const int e = ws.cycle[i];
                        if (ws.colour[e] == col) {
                            if (col == 0) remove_edge(ws.adjacency, ws.eu[e], ws.ev[e]);
                            else add_edge(ws.adjacency, ws.eu[e], ws.ev[e]);
                        }
                    }
                }
            }
            ++ws.stats.eax_cycles;
            int merges = 0;
            if (!repair(ws, budget, &merges)) break;
            if (!trace_tour(ws, out)) continue;
            normalize(out);

            // Fast zero-eval exit only when no repair merge added bridge cost and E-set itself improved cost.
            if (trials == 1 || (tr == 0 && merges == 0 && raw_delta <= 0.0)) {
                have_best = true;
                return true;
            }
            const double len = evaluate(ga::readonly(out));
            if (!have_best || len < best_len) {
                best_len = len;
                std::copy(out.begin(), out.end(), ws.best_cand.begin());
                have_best = true;
            }
        }

        if (!have_best) {
            ga::copy(a, out);
            return false;
        }
        std::copy(ws.best_cand.begin(), ws.best_cand.end(), out.begin());
        return true;
    }

#ifndef GA_CODINGAME
    void eax(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        const bool parent_ok = config_.incremental_dlb && is_polished(ws, hash(a));
        if (!eax_core(a, b, out, ws, rng, budget, false, std::max(1, config_.eax_brood))) {
            if (config_.mutation > 0.0 && !budget.stopped()) double_bridge(out, ws, rng);
        }
        if (parent_ok && !budget.stopped()) mark_dirty_diff(a, ga::readonly(out), ws, true);
    }
    void eax(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget& budget) {
        eax(a, b, out, default_ws_, rng, budget);
    }
#endif

    // Unified V4 variation hook: 2-arm UCB1 bandit (Arm 0: EAX-1AB/Brood, Arm 1: EAX-Block2 + GPX2)
    // and double_bridge when recombination yields a clone of either parent a or b.
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
#ifndef GA_CODINGAME
        validate_ws(ws, "Tsp::recombine incompatible Workspace");
        validate_genes(a, "Tsp::recombine genome a dimension mismatch");
        validate_genes(b, "Tsp::recombine genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Tsp::recombine output genome dimension mismatch");
        sync_ws_owner(ws);
#endif
        ws.last_arm_valid = false;
        ws.dirty_valid = false;
        if (budget.stopped()) { ga::copy(a, out); return; }
        const bool parent_ok = config_.incremental_dlb && is_polished(ws, hash(a));

        if (config_.crossover == Crossover::none) {
            ga::copy(a, out);
            if (config_.mutation > 0.0 && rng.unit() < config_.mutation) double_bridge(out, ws, rng);
            if (parent_ok) mark_dirty_diff(a, ga::readonly(out), ws, true);
            return;
        }
        if (config_.crossover == Crossover::ox) {
            ox(a, b, out, ws, rng);
            if (config_.mutation > 0.0 && rng.unit() < config_.mutation) double_bridge(out, ws, rng);
            return;
        }
        if (config_.crossover == Crossover::gpx2) {
            const bool ok = gpx2(a, b, out, ws, &budget) && !same(ga::readonly(out), a) && !same(ga::readonly(out), b);
            if (!ok && !budget.stopped() && config_.mutation > 0.0) { ga::copy(a, out); double_bridge(out, ws, rng); }
            if (parent_ok && !budget.stopped()) mark_dirty_diff(a, ga::readonly(out), ws, true);
            return;
        }
        if (config_.crossover == Crossover::eax) {
            const bool ok = eax_core(a, b, out, ws, rng, budget, false, std::max(1, config_.eax_brood));
            if (budget.stopped()) return;
            if (!ok || same(ga::readonly(out), a) || same(ga::readonly(out), b)) {
                ga::copy(a, out);
                if (config_.mutation > 0.0) double_bridge(out, ws, rng);
            } else if (config_.mutation > 0.0 && rng.unit() < config_.mutation) {
                double_bridge(out, ws, rng);
            }
            if (parent_ok) mark_dirty_diff(a, ga::readonly(out), ws, true);
            return;
        }

        // Crossover::hybrid (default V4):
        const std::size_t arm = ws.bandit.select(rng);
        ws.last_arm = arm;
        ws.arm_work_start = budget.work;
        ws.last_arm_work = 1;
        ws.last_arm_valid = true;

        bool produced = false;
        if (arm == 0) {
            produced = eax_core(a, b, out, ws, rng, budget, false, std::max(1, config_.eax_brood));
        } else {
            produced = eax_core(a, b, out, ws, rng, budget, true, std::max(1, config_.eax_brood));
            if (produced && !budget.stopped()) {
                std::copy(out.begin(), out.end(), ws.best_cand.begin());
                if (gpx2({ws.best_cand.data(), std::size_t(n_)}, b, out, ws, &budget) &&
                    (same(ga::readonly(out), a) || same(ga::readonly(out), b))) {
                    std::copy(ws.best_cand.begin(), ws.best_cand.end(), out.begin());
                }
            } else if (!produced && !budget.stopped() && gpx2(a, b, out, ws, &budget) &&
                       !same(ga::readonly(out), a) && !same(ga::readonly(out), b)) {
                produced = true;
            }
        }
        ws.last_arm_work = (budget.work > ws.arm_work_start) ? (budget.work - ws.arm_work_start) : 1;
        if (budget.stopped()) {
            ws.last_arm_valid = false; // Do not update bandit from a budget-truncated unpolished child.
            return;
        }

        if (!produced || same(ga::readonly(out), a) || same(ga::readonly(out), b)) {
            ga::copy(a, out);
            if (config_.mutation > 0.0) double_bridge(out, ws, rng);
        } else if (config_.mutation > 0.0 && rng.unit() < config_.mutation * 0.5) {
            double_bridge(out, ws, rng);
        }
        if (parent_ok) mark_dirty_diff(a, ga::readonly(out), ws, true);
    }

    void on_polished(Workspace& ws, double parent_score, double child_score) const noexcept {
#ifndef GA_CODINGAME
        sync_ws_owner(ws);
#endif
        if (!ws.last_arm_valid) return;
        ws.last_arm_valid = false;
        const std::size_t arm = ws.last_arm;
        const double cw = std::max(1.0, static_cast<double>(ws.last_arm_work));
        ws.arm_work_ema[arm] = 0.95 * ws.arm_work_ema[arm] + 0.05 * cw;
        double reward = 0.0;
        if (parent_score > 1e-12 && child_score < parent_score - 1e-10) {
            // Normalize by per-arm expected work cost (not single-child work, which would penalize deep LK basins).
            const double avg_all = 0.5 * (ws.arm_work_ema[0] + ws.arm_work_ema[1]);
            const double arm_scale = std::min(1.5, avg_all / std::max(1.0, ws.arm_work_ema[arm]));
            reward = std::min(1.0, (0.20 + 300.0 * (parent_score - child_score) / parent_score) * arm_scale);
        }
        ws.bandit.update(arm, reward);
    }

#ifndef GA_CODINGAME
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        validate_ws(ws, "Tsp::crossover incompatible Workspace");
        validate_genes(a, "Tsp::crossover genome a dimension mismatch");
        validate_genes(b, "Tsp::crossover genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Tsp::crossover output genome dimension mismatch");
        sync_ws_owner(ws);
        if (config_.crossover == Crossover::ox) ox(a, b, out, ws, rng);
        else if (config_.crossover == Crossover::gpx2) { if (!gpx2(a, b, out, ws, &budget)) ga::copy(a, out); }
        else if (config_.crossover == Crossover::eax || config_.crossover == Crossover::hybrid) eax(a, b, out, ws, rng, budget);
        else { ws.dirty_valid = false; ga::copy(a, out); }
    }
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget& budget) {
        crossover(a, b, out, default_ws_, rng, budget);
    }

    void mutate(ga::Genes x, Workspace& ws, ga::Random& rng) const {
        validate_ws(ws, "Tsp::mutate incompatible Workspace");
        validate_genes(ga::readonly(x), "Tsp::mutate genome dimension mismatch");
        sync_ws_owner(ws);
        if (n_ < 4 || rng.unit() >= config_.mutation) return;
        const bool keep_dirty = config_.incremental_dlb && ws.dirty_valid;
        if (keep_dirty) std::copy(x.begin(), x.end(), ws.best_cand.begin());
        double_bridge(x, ws, rng);
        if (keep_dirty) mark_dirty_diff({ws.best_cand.data(), std::size_t(n_)}, ga::readonly(x), ws, false);
    }
    void mutate(ga::Genes x, ga::Random& rng) { mutate(x, default_ws_, rng); }
#endif

#ifndef GA_CODINGAME
    bool same(ga::ConstGenes a, ga::ConstGenes b) const {
        validate_genes(a, "Tsp::same genome a dimension mismatch");
        validate_genes(b, "Tsp::same genome b dimension mismatch");
#else
    bool same(ga::ConstGenes a, ga::ConstGenes b) const noexcept {
#endif
        if (n_ < 3) return true;
        if (a[0] == b[0]) {
            if (a[1] == b[1]) return std::equal(a.begin() + 1, a.end(), b.begin() + 1);
            if (a[1] == b[n_ - 1]) {
                for (int i = 1; i < n_; ++i) if (a[i] != b[n_ - i]) return false;
                return true;
            }
            return false;
        }
        int start = 0;
        while (start < n_ && b[start] != a[0]) ++start;
        if (start == n_) return false;
        const int nxt = after(start), prv = before(start);
        if (b[nxt] == a[1]) {
            for (int i = 1, p = nxt; i < n_; ++i, p = after(p)) if (a[i] != b[p]) return false;
            return true;
        }
        if (b[prv] == a[1]) {
            for (int i = 1, p = prv; i < n_; ++i, p = before(p)) if (a[i] != b[p]) return false;
            return true;
        }
        return false;
    }

#ifndef GA_CODINGAME
    double distance(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws) const {
        validate_ws(ws, "Tsp::distance incompatible Workspace");
        validate_genes(a, "Tsp::distance genome a dimension mismatch");
        validate_genes(b, "Tsp::distance genome b dimension mismatch");
#else
    double distance(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws) const noexcept {
#endif
        if (n_ < 3) return 0.0;
        int prev = a[n_ - 1];
        for (int i = 0; i < n_; ++i) {
            const int cur = a[i], nxt = (i + 1 == n_) ? a[0] : a[i + 1];
            ws.adjacency[cur] = {prev, nxt}; prev = cur;
        }
        int u = b[n_ - 1], common = 0;
        for (int i = 0; i < n_; ++i) {
            const int v = b[i];
            const auto ad = ws.adjacency[u];
            common += int(ad[0] == v) + int(ad[1] == v);
            u = v;
        }
        return double(n_ - common) / n_;
    }
#ifndef GA_CODINGAME
    double distance(ga::ConstGenes a, ga::ConstGenes b) { return distance(a, b, default_ws_); }

    bool repair_cover(std::vector<std::array<int, 2>> const& cover, ga::Genes out, ga::Budget& budget) {
        if (cover.size() != std::size_t(n_)) throw std::invalid_argument("cover size");
        validate_genes(ga::readonly(out), "Tsp::repair_cover output genome dimension mismatch");
        default_ws_.adjacency = cover;
        return repair(default_ws_, budget) && trace_tour(default_ws_, out);
    }
#endif
};
} // namespace problems
