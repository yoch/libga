#pragma once
#include "ga/core.hpp"
#include <array>
#include <cassert>
#include <string>

namespace problems {
struct Point { double x, y; };
enum class Crossover { ox, eax, none };
struct TspConfig {
    Crossover crossover = Crossover::eax;
    int neighbours = 24;
    bool relocation = true;
    int three_opt = 0;
    bool alpha_candidates = true;
    int lk_depth = 4;
    bool nonseq_four_opt = true;
    bool incremental_dlb = true;
    double mutation = 0.30;
};
struct TspStats {
    std::uint64_t opt_attempts = 0, opt_moves = 0, eax_cycles = 0, repairs = 0, repair_aborts = 0;
    std::uint64_t three_attempts = 0, three_moves = 0, lk_moves = 0, nonseq_moves = 0;
    std::array<std::uint64_t, 4> three_types{};
};

class Tsp {
    struct Neighbor { int city; double dist; };
    struct TourAdj { int c[2]; double d[2]; };
    static constexpr unsigned char BIT_2OPT = 1, BIT_OR = 2, BIT_3OPT = 4, BIT_LK = 8, BIT_NS = 16;

    int n_, k_, ka_;
    TspConfig config_;
    std::vector<double> dist_;
    std::vector<Neighbor> near_, alpha_near_;
    std::vector<TourAdj> tadj_;
    std::vector<int> pos_, temp_, seen_, component_, stack_, order_;
    std::vector<int> comp_head_, comp_tail_, comp_next_, comp_size_;
    std::vector<unsigned char> dont_, seed_dirty_;
    std::vector<std::array<int, 2>> adjacency_;
    std::vector<std::array<int, 4>> incidence_;
    std::vector<int> eu_, ev_, colour_, paired_u_, paired_v_;
    std::vector<int> cycle_, edge_used_, cycle_starts_;
    std::vector<double> cycle_deltas_;
    // Fixed-size cache of recently polished tour hashes for incremental don't-look bits.
    std::array<std::uint64_t, 256> polished_hashes_{};
    std::size_t polished_pos_ = 0;
    std::uint64_t seed_hash_ = 0, improve_calls_ = 0;
    bool tadj_valid_ = false;

    std::uint64_t tour_hash(ga::ConstGenes x) const {
        std::uint64_t h = UINT64_C(14695981039346656037);
        for (int i = 0; i < n_; ++i) { h ^= static_cast<std::uint64_t>(x[i] + 1); h *= UINT64_C(1099511628211); }
        return h ? h : 1;
    }
    bool is_polished(std::uint64_t h) const {
        for (auto v : polished_hashes_) if (v == h) return true;
        return false;
    }
    void record_polished(std::uint64_t h) {
        if (!is_polished(h)) { polished_hashes_[polished_pos_] = h; polished_pos_ = (polished_pos_ + 1) & 255; }
    }
    void mark_seed_diff(ga::ConstGenes base, ga::ConstGenes mod, bool reset) {
        if (reset) std::fill(seed_dirty_.begin(), seed_dirty_.end(), 0);
        positions(base);
        auto mark = [&](int u) {
            seed_dirty_[u] = 1;
            const Neighbor* nb = alpha_near_.data() + std::size_t(u) * ka_;
            for (int q = 0; q < ka_; ++q) seed_dirty_[nb[q].city] = 1;
        };
        for (int i = 0; i < n_; ++i) {
            const int u = mod[i], v = mod[after(i)], p = pos_[u];
            if (base[after(p)] != v && base[before(p)] != v) { mark(u); mark(v); }
        }
    }
    void positions(ga::ConstGenes x) { for (int i = 0; i < n_; ++i) pos_[x[i]] = i; }
    void sync_tadj(ga::ConstGenes x) {
        int prev = x[n_ - 1];
        for (int i = 0; i < n_; ++i) {
            const int cur = x[i], nxt = (i + 1 == n_) ? x[0] : x[i + 1];
            tadj_[cur] = {{prev, nxt}, {distance_at(cur, prev), distance_at(cur, nxt)}};
            prev = cur;
        }
        tadj_valid_ = true;
    }
    void remove_edge(int a, int b) {
        auto& v = adjacency_[a]; if (v[0] == b) v[0] = -1; else { assert(v[1] == b); v[1] = -1; }
        auto& w = adjacency_[b]; if (w[0] == a) w[0] = -1; else { assert(w[1] == a); w[1] = -1; }
    }
    void add_edge(int a, int b) {
        auto& v = adjacency_[a]; assert(v[0] < 0 || v[1] < 0); v[v[0] < 0 ? 0 : 1] = b;
        auto& w = adjacency_[b]; assert(w[0] < 0 || w[1] < 0); w[w[0] < 0 ? 0 : 1] = a;
    }
    bool trace_tour(ga::Genes out) {
        int current = 0, previous = -1;
        for (int i = 0; i < n_; ++i) {
            temp_[i] = current;
            const auto adj = adjacency_[current];
            const int next = (adj[0] == previous) ? adj[1] : adj[0];
            previous = current; current = next;
        }
        if (current != 0) return false;
        std::copy(temp_.begin(), temp_.end(), out.begin());
        return true;
    }
    int init_components() {
        std::fill(component_.begin(), component_.end(), -1);
        int count = 0;
        for (int i = 0; i < n_; ++i) if (component_[i] < 0) {
            int top = 0; stack_[top++] = i; component_[i] = count;
            comp_head_[count] = comp_tail_[count] = i; comp_next_[i] = -1; comp_size_[count] = 1;
            while (top) {
                const int u = stack_[--top];
                for (int v : adjacency_[u]) {
                    assert(v >= 0);
                    if (component_[v] < 0) {
                        component_[v] = count; stack_[top++] = v;
                        comp_next_[comp_tail_[count]] = v; comp_tail_[count] = v; comp_next_[v] = -1; ++comp_size_[count];
                    }
                }
            }
            ++count;
        }
        return count;
    }
    bool repair(ga::Budget& budget) {
        // Nagata-style subtour merging: pick smallest component, try nearest-neighbour merges first,
        // fall back to all vertices if isolated, relabel small-to-large.
        const int total_comps = init_components();
        int active = total_comps;
        while (active > 1) {
            int c_min = -1, min_sz = n_ + 1;
            for (int c = 0; c < total_comps; ++c)
                if (comp_size_[c] > 0 && comp_size_[c] < min_sz) { min_sz = comp_size_[c]; c_min = c; }
            assert(c_min >= 0);
            double best = std::numeric_limits<double>::infinity();
            int a = -1, b = -1, c = -1, d = -1; bool flip = false;
            auto consider = [&](int u, std::array<int, 2> adj_u, double du0, double du1, int v, double duv) -> bool {
                const auto adj_v = adjacency_[v];
                for (int iv = 0; iv < 2; ++iv) {
                    const int vd = adj_v[iv];
                    const double dvd = distance_at(v, vd), duvd = distance_at(u, vd);
                    for (int iu = 0; iu < 2; ++iu) {
                        if (!budget.tick()) { ++stats.repair_aborts; return false; }
                        const int ub = adj_u[iu];
                        const double old = (iu == 0 ? du0 : du1) + dvd;
                        const double delta = duv + distance_at(ub, vd) - old;
                        const double alt = duvd + distance_at(ub, v) - old;
                        if (delta < best) { best = delta; a = u; b = ub; c = v; d = vd; flip = false; }
                        if (alt < best) { best = alt; a = u; b = ub; c = v; d = vd; flip = true; }
                    }
                }
                return true;
            };
            for (int u = comp_head_[c_min]; u >= 0; u = comp_next_[u]) {
                const auto adj_u = adjacency_[u];
                const double du0 = distance_at(u, adj_u[0]), du1 = distance_at(u, adj_u[1]);
                const Neighbor* nbs = near_.data() + std::size_t(u) * k_;
                for (int q = 0; q < k_; ++q)
                    if (component_[nbs[q].city] != c_min && !consider(u, adj_u, du0, du1, nbs[q].city, nbs[q].dist))
                        return false;
            }
            if (a < 0) {
                for (int u = comp_head_[c_min]; u >= 0; u = comp_next_[u]) {
                    const auto adj_u = adjacency_[u];
                    const double du0 = distance_at(u, adj_u[0]), du1 = distance_at(u, adj_u[1]);
                    const double* dist_u = dist_.data() + std::size_t(u) * n_;
                    for (int v = 0; v < n_; ++v)
                        if (component_[v] != c_min && !consider(u, adj_u, du0, du1, v, dist_u[v]))
                            return false;
                }
            }
            assert(a >= 0);
            const int c_other = component_[c];
            remove_edge(a, b); remove_edge(c, d);
            if (flip) { add_edge(a, d); add_edge(b, c); } else { add_edge(a, c); add_edge(b, d); }
            for (int u = comp_head_[c_min]; u >= 0; u = comp_next_[u]) component_[u] = c_other;
            comp_next_[comp_tail_[c_other]] = comp_head_[c_min];
            comp_tail_[c_other] = comp_tail_[c_min];
            comp_size_[c_other] += comp_size_[c_min];
            comp_size_[c_min] = 0;
            --active; ++stats.repairs;
        }
        return true;
    }
    void flip_arc(ga::Genes x, int i, int j) {
        if (i > j) std::swap(i, j);
        const int l = i + 1, r = j, len_in = r - l + 1, len_out = n_ - len_in;
        if (len_in <= len_out) {
            for (int p = l, q = r; p < q; ++p, --q) {
                std::swap(x[p], x[q]); pos_[x[p]] = p; pos_[x[q]] = q;
            }
        } else {
            int p = (r + 1 == n_) ? 0 : r + 1, q = (l == 0) ? n_ - 1 : l - 1;
            for (int steps = len_out / 2; steps--; ) {
                std::swap(x[p], x[q]); pos_[x[p]] = p; pos_[x[q]] = q;
                if (++p == n_) p = 0;
                if (--q < 0) q = n_ - 1;
            }
        }
        tadj_valid_ = false;
    }
    // General exact k-opt verifier and applier (m in 2..5, sequential or non-sequential).
    bool try_apply_kopt(ga::Genes x, double& cost, double gain, int m,
                        const int broken[][2], const int added[][2], int* three_type_out = nullptr) {
        assert(m >= 2 && m <= 5);
        int cuts[5];
        for (int s = 0; s < m; ++s) {
            const int pu = pos_[broken[s][0]], pv = pos_[broken[s][1]];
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
        int ep[10], ext[10];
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
        int order_seg[5], order_rev[5], cur = 0, visited = 0;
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
            if (order_rev[step]) for (int idx = h; idx >= l; --idx) temp_[p++] = x[idx];
            else for (int idx = l; idx <= h; ++idx) temp_[p++] = x[idx];
        }
        assert(p == cuts[m - 1] + 1);
        for (int idx = cuts[0] + 1; idx <= cuts[m - 1]; ++idx) { x[idx] = temp_[idx]; pos_[x[idx]] = idx; }
        if (tadj_valid_) {
            for (int s = 0; s < m; ++s) {
                const int u = broken[s][0], v = broken[s][1];
                if (tadj_[u].c[0] == v) tadj_[u].c[0] = -1; else { assert(tadj_[u].c[1] == v); tadj_[u].c[1] = -1; }
                if (tadj_[v].c[0] == u) tadj_[v].c[0] = -1; else { assert(tadj_[v].c[1] == u); tadj_[v].c[1] = -1; }
            }
            for (int s = 0; s < m; ++s) {
                const int u = added[s][0], v = added[s][1];
                const double d = distance_at(u, v);
                const int su = (tadj_[u].c[0] < 0) ? 0 : 1; tadj_[u].c[su] = v; tadj_[u].d[su] = d;
                const int sv = (tadj_[v].c[0] < 0) ? 0 : 1; tadj_[v].c[sv] = u; tadj_[v].d[sv] = d;
            }
        }
        cost -= gain;
        for (int s = 0; s < m; ++s) { dont_[broken[s][0]] = 0; dont_[broken[s][1]] = 0; }
        return true;
    }
    // Unified sequential gain-criterion k-opt DFS (handles both 3-opt on near_ and LK 4/5-opt on alpha_near_).
    // Filters out existing tour edges at every odd step to avoid dead-end 2-cycles.
    bool sequential_kopt(ga::Genes x, double& cost, ga::Budget& budget,
                         const Neighbor* cands, int stride, const int widths[4],
                         int max_depth, bool sorted_dist, unsigned char dlb_bit,
                         int max_nodes_per_root, bool count_three) {
        if (max_depth < 3 || max_depth > 5 || n_ < 2 * max_depth || stride <= 0) return false;
        assert(max_depth <= 5);
        if (!tadj_valid_) sync_tadj(ga::readonly(x));
        bool any_moved = false;
        int t[10];
        for (auto t1 : order_) {
            if (budget.stopped()) return any_moved;
            if (dont_[t1] & dlb_bit) continue;
            bool moved = false;
            int node_budget = max_nodes_per_root;
            const double* dist_t1 = dist_.data() + std::size_t(t1) * n_;
            const auto adj1 = tadj_[t1];
            t[0] = t1;
            auto dfs = [&](auto& self, int depth, double g_prev) -> void {
                const int t_prev = t[2 * depth - 1];
                const auto adj_prev = tadj_[t_prev];
                const Neighbor* nbs = cands + std::size_t(t_prev) * stride;
                const int w = std::min(stride, widths[depth - 1]);
                for (int q = 0; q < w && !moved && node_budget > 0; ++q) {
                    const double d_add = nbs[q].dist;
                    if (d_add >= g_prev - 1e-10) { if (sorted_dist) break; continue; }
                    if (depth >= 2) {
                        if (!budget.tick()) { node_budget = 0; return; }
                        --node_budget;
                    }
                    const int t_odd = nbs[q].city;
                    if (t_odd == adj_prev.c[0] || t_odd == adj_prev.c[1]) continue;
                    bool used = false;
                    for (int z = 0; z < 2 * depth; ++z) if (t[z] == t_odd) { used = true; break; }
                    if (used) continue;
                    t[2 * depth] = t_odd;
                    const double g_mid = g_prev - d_add;
                    const auto adj_odd = tadj_[t_odd];
                    const int m = depth + 1;
                    if (count_three && m == 3) stats.three_attempts += 2;
                    for (int s = 0; s < 2 && !moved && node_budget > 0; ++s) {
                        const int t_even = adj_odd.c[s];
                        bool used_e = false;
                        for (int z = 0; z < 2 * depth; ++z) if (t[z] == t_even) { used_e = true; break; }
                        if (used_e) continue;
                        t[2 * depth + 1] = t_even;
                        const double g_next = g_mid + adj_odd.d[s];
                        if (m >= 3 && t_even != adj1.c[0] && t_even != adj1.c[1]) {
                            const double gain = g_next - dist_t1[t_even];
                            if (gain > 1e-10) {
                                int broken[5][2], added[5][2];
                                for (int k = 0; k < m; ++k) {
                                    broken[k][0] = t[2 * k]; broken[k][1] = t[2 * k + 1];
                                    added[k][0] = t[2 * k + 1]; added[k][1] = t[(2 * k + 2) % (2 * m)];
                                }
                                int type = 0;
                                if (try_apply_kopt(x, cost, gain, m, broken, added, count_three ? &type : nullptr)) {
                                    if (count_three) { ++stats.three_moves; ++stats.three_types[type]; }
                                    else ++stats.lk_moves;
                                    moved = any_moved = true;
                                    return;
                                }
                            }
                        }
                        if (m < max_depth && !budget.stopped()) self(self, depth + 1, g_next);
                    }
                }
            };
            for (int dir = 0; dir < 2 && !moved && node_budget > 0; ++dir) {
                t[1] = adj1.c[dir];
                dfs(dfs, 1, adj1.d[dir]);
            }
            if (!moved && !budget.stopped()) dont_[t1] |= dlb_bit;
        }
        return any_moved;
    }
    bool three_opt(ga::Genes x, double& cost, ga::Budget& budget) {
        const int w = std::min(k_, config_.three_opt);
        if (w <= 0) return false;
        const int widths[4] = {w, w, 0, 0};
        return sequential_kopt(x, cost, budget, near_.data(), k_, widths, 3, true, BIT_3OPT, 1000000, true);
    }
    bool lk_search(ga::Genes x, double& cost, ga::Budget& budget) {
        const int depth = std::min({config_.lk_depth, 5, n_ / 2});
        if (depth < 3 || ka_ <= 0) return false;
        const int widths[4] = {8, 6, 5, 4};
        return sequential_kopt(x, cost, budget, alpha_near_.data(), ka_, widths, depth, false, BIT_LK, 384, false);
    }
    // Non-sequential 4-opt (improving double-bridge) guided by alpha-nearness candidates.
    bool nonseq_four_opt(ga::Genes x, double& cost, ga::Budget& budget) {
        if (!config_.nonseq_four_opt || n_ < 8 || ka_ <= 0) return false;
        const int w = std::min(ka_, 6);
        bool any_moved = false;
        for (auto a : order_) {
            if (budget.stopped()) return any_moved;
            if (dont_[a] & BIT_NS) continue;
            bool moved = false;
            for (int dir = 0; dir < 2 && !moved; ++dir) {
                const int i = pos_[a], ib = dir ? before(i) : after(i), b = x[ib];
                const double d_ab = distance_at(a, b);
                const Neighbor* nb_a = alpha_near_.data() + std::size_t(a) * ka_;
                const double* dist_b = dist_.data() + std::size_t(b) * n_;
                for (int q = 0; q < w && !moved; ++q) {
                    const double d_ac = nb_a[q].dist;
                    if (d_ac >= d_ab - 1e-10) continue;
                    const int c = nb_a[q].city;
                    if (c == b) continue;
                    const int j = pos_[c], id = dir ? after(j) : before(j), d = x[id];
                    if (d == a || d == b) continue;
                    const double g1 = d_ab + distance_at(c, d) - d_ac - dist_b[d];
                    if (g1 <= 1e-10) continue;
                    int lo = dir ? ib : i, hi = dir ? j : id;
                    if (lo > hi) std::swap(lo, hi);
                    const int len1 = hi - lo, len2 = n_ - len1;
                    // Require >= 3 vertices per subtour so the bridge edge cannot degenerate into a 3-opt.
                    if (len1 < 3 || len2 < 3) continue;
                    const bool iter_first = (len1 <= len2);
                    auto in_first = [&](int idx) -> bool { return idx > lo && idx <= hi; };
                    int idx = iter_first ? after(lo) : after(hi);
                    const int count_edges = (iter_first ? len1 : len2) - 1;
                    for (int step = 0; step < count_edges && !moved; ++step, idx = after(idx)) {
                        const int e = x[idx], f = x[after(idx)];
                        if (e == a || e == b || e == c || e == d || f == a || f == b || f == c || f == d) continue;
                        const double d_ef = distance_at(e, f);
                        const Neighbor* nb_e = alpha_near_.data() + std::size_t(e) * ka_;
                        const double* dist_f = dist_.data() + std::size_t(f) * n_;
                        for (int r = 0; r < w && !moved; ++r) {
                            if (!budget.tick()) return any_moved;
                            const int g = nb_e[r].city, kg = pos_[g];
                            if (in_first(kg) == iter_first) continue;
                            if (g == a || g == b || g == c || g == d || g == e || g == f) continue;
                            const double d_eg = nb_e[r].dist;
                            for (int sh = 0; sh < 2; ++sh) {
                                const int kh = sh ? before(kg) : after(kg), h = x[kh];
                                if (in_first(kh) == iter_first) continue;
                                if (h == a || h == b || h == c || h == d || h == e || h == f) continue;
                                const double d_gh = distance_at(g, h);
                                const double gd = g1 + d_ef + d_gh - d_eg - dist_f[h];
                                const double gc = g1 + d_ef + d_gh - distance_at(e, h) - dist_f[g];
                                const bool cross = (gc > gd);
                                const double gain = cross ? gc : gd;
                                if (gain <= 1e-10) continue;
                                const int b4[4][2] = {{a, b}, {c, d}, {e, f}, {g, h}};
                                const int a4[4][2] = {{a, c}, {b, d}, {e, cross ? h : g}, {f, cross ? g : h}};
                                if (try_apply_kopt(x, cost, gain, 4, b4, a4)) {
                                    ++stats.nonseq_moves; moved = any_moved = true; break;
                                }
                            }
                        }
                    }
                }
            }
            if (!moved && !budget.stopped()) dont_[a] |= BIT_NS;
        }
        return any_moved;
    }
    bool or_opt(ga::Genes x, double& cost, ga::Budget& budget) {
        if (n_ < 5) return false;
        bool any_moved = false;
        const int max_len = std::min(3, n_ - 2), width = std::min(k_, 16);
        double max_edge = 0.0;
        for (int i = 0, prev = x[n_ - 1]; i < n_; ++i) {
            max_edge = std::max(max_edge, distance_at(prev, x[i])); prev = x[i];
        }
        for (auto a : order_) {
            if (budget.stopped()) return any_moved;
            if (dont_[a] & BIT_OR) continue;
            bool moved = false;
            for (int len = 1; len <= max_len && !moved; ++len) {
                const int i = pos_[a];
                int i_end = i + len - 1; if (i_end >= n_) i_end -= n_;
                const int prev = x[before(i)], next = x[after(i_end)], u1 = a, uL = x[i_end];
                const double d_pn = distance_at(prev, next);
                const double d_rem = distance_at(prev, u1) + distance_at(uL, next) - d_pn;
                const double cutoff = d_rem + max_edge - 1e-10;
                const Neighbor* nb_u1 = near_.data() + std::size_t(u1) * k_;
                const double* dist_uL = dist_.data() + std::size_t(uL) * n_;
                for (int q = 0; q < width && !moved; ++q) {
                    const double d_bu1 = nb_u1[q].dist;
                    if (len == 1 && d_bu1 >= cutoff) break;
                    if (!budget.tick()) return any_moved;
                    ++stats.opt_attempts;
                    const int b = nb_u1[q].city, j = pos_[b];
                    int rel = j - i; if (rel < 0) rel += n_;
                    if (rel < len || rel == n_ - 1) continue;
                    const int c = x[after(j)];
                    const double d_bc = distance_at(b, c);
                    const double gain_fwd = d_rem + d_bc - d_bu1 - dist_uL[c];
                    const double gain_rev = (len >= 2) ? (d_rem + d_bc - dist_uL[b] - distance_at(u1, c)) : -1.0;
                    const bool rev = gain_rev > gain_fwd;
                    const double gain = rev ? gain_rev : gain_fwd;
                    if (gain <= 1e-10) continue;
                    int seg[3];
                    for (int s = 0; s < len; ++s) { int idx = i + s; if (idx >= n_) idx -= n_; seg[s] = x[idx]; }
                    int p = 0, idx = after(i_end);
                    while (true) {
                        temp_[p++] = x[idx];
                        if (idx == j) {
                            if (rev) for (int s = len - 1; s >= 0; --s) temp_[p++] = seg[s];
                            else for (int s = 0; s < len; ++s) temp_[p++] = seg[s];
                        }
                        idx = after(idx);
                        if (idx == i) break;
                    }
                    assert(p == n_);
                    for (int t = 0; t < n_; ++t) { x[t] = temp_[t]; pos_[x[t]] = t; }
                    tadj_valid_ = false;
                    cost -= gain;
                    max_edge = std::max({max_edge, d_pn, rev ? dist_uL[b] : d_bu1, rev ? distance_at(u1, c) : dist_uL[c]});
                    dont_[prev] = dont_[u1] = dont_[uL] = dont_[next] = dont_[b] = dont_[c] = 0;
                    moved = any_moved = true; ++stats.opt_moves;
                }
            }
            if (!moved && !budget.stopped()) dont_[a] |= BIT_OR;
        }
        return any_moved;
    }
    void build_candidates() {
        if (k_ <= 0) return;
        const bool use_alpha = config_.alpha_candidates && n_ > k_ + 1 && n_ >= 6;
        if (!use_alpha) {
            for (int i = 0; i < n_; ++i) {
                const double* row = dist_.data() + std::size_t(i) * n_;
                std::iota(temp_.begin(), temp_.end(), 0);
                std::partial_sort(temp_.begin(), temp_.begin() + k_ + 1, temp_.end(), [&](int a, int b) {
                    if (a == i || b == i) return a == i && b != i;
                    return row[a] == row[b] ? a < b : row[a] < row[b];
                });
                for (int j = 0; j < k_; ++j) near_[std::size_t(i) * k_ + j] = {temp_[j + 1], row[temp_[j + 1]]};
                for (int j = 0; j < ka_; ++j) alpha_near_[std::size_t(i) * ka_ + j] = near_[std::size_t(i) * k_ + j];
            }
            return;
        }
        // Held-Karp 1-tree subgradient ascent (Helsgaun 2000) directly on the full distance matrix (n <= 300).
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
            double step = W0 / (2.0 * n_);
            int period = std::min(std::max(10, n_ / 2), 40);
            int total_iters = 0;
            while (period > 0 && step > 1e-9 * W0 / n_ && total_iters < 72) {
                for (int it = 0; it < period && total_iters < 72; ++it, ++total_iters) {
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
        std::vector<int> head(n_, -1), to(2 * n_), nxt(2 * n_);
        std::vector<double> wgt(2 * n_);
        int ec = 0;
        auto add_arc = [&](int u, int v, double w) { to[ec] = v; wgt[ec] = w; nxt[ec] = head[u]; head[u] = ec++; };
        for (int u = 1; u < n_; ++u) {
            add_arc(u, parent[u], tree_w[u]);
            add_arc(parent[u], u, tree_w[u]);
        }
        std::vector<double> beta(n_), alpha(n_);
        std::vector<int> bfs_q(n_), bfs_p(n_), cand(n_);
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
                    // Snap tiny numerical noise before sorting so comparator is a strict weak ordering.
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
    // Exact Floyd stars-and-bars sampling guarantees O(1) termination and true uniformity.
    void double_bridge(ga::Genes x, ga::Random& rng) {
        if (n_ < 8) {
            if (n_ >= 4) {
                const int len = 2 + int(rng.index(n_ - 3));
                const int i = 1 + int(rng.index(n_ - len));
                std::reverse(x.begin() + i, x.begin() + i + len);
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
        std::sort(cuts, cuts + 4);
        int p = 0;
        for (int i = 0; i <= cuts[0]; ++i) temp_[p++] = x[i];
        for (int i = cuts[2] + 1; i <= cuts[3]; ++i) temp_[p++] = x[i];
        for (int i = cuts[1] + 1; i <= cuts[2]; ++i) temp_[p++] = x[i];
        for (int i = cuts[0] + 1; i <= cuts[1]; ++i) temp_[p++] = x[i];
        for (int i = cuts[3] + 1; i < n_; ++i) temp_[p++] = x[i];
        assert(p == n_);
        std::copy(temp_.begin(), temp_.end(), x.begin());
        normalize(x);
    }
public:
    TspStats stats;
    Tsp(std::vector<Point> const& points, bool integer_distances = false, TspConfig config = {}) :
        n_(int(points.size())),
        k_(std::min(std::max(0, config.neighbours), std::max(0, n_ - 1))),
        ka_(std::min(k_, 8)),
        config_(config),
        dist_(std::size_t(n_) * n_, 0.0), near_(std::size_t(n_) * k_), alpha_near_(std::size_t(n_) * ka_),
        tadj_(n_), pos_(n_), temp_(n_), seen_(n_), component_(n_), stack_(n_), order_(n_),
        comp_head_(n_), comp_tail_(n_), comp_next_(n_), comp_size_(n_), dont_(n_), seed_dirty_(n_),
        adjacency_(n_), incidence_(n_), eu_(2 * n_), ev_(2 * n_), colour_(2 * n_), paired_u_(2 * n_), paired_v_(2 * n_),
        cycle_(2 * n_), edge_used_(2 * n_), cycle_starts_(n_ + 1), cycle_deltas_(n_) {
        if (n_ < 1 || config.neighbours < 1 || config.lk_depth < 0 || config.lk_depth > 5)
            throw std::invalid_argument("positive TSP size/neighbours and lk_depth in 0..5 required");
        for (auto const& pt : points)
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) throw std::invalid_argument("non-finite TSP coordinates");
        for (int i = 0; i < n_; ++i) for (int j = i + 1; j < n_; ++j) {
            const double dx = points[i].x - points[j].x, dy = points[i].y - points[j].y;
            const double m = std::max(std::abs(dx), std::abs(dy));
            const double d = (m < 1e150) ? std::sqrt(dx * dx + dy * dy) : std::hypot(dx, dy);
            if (!std::isfinite(d)) throw std::invalid_argument("overflowing TSP distance");
            dist_[std::size_t(i) * n_ + j] = dist_[std::size_t(j) * n_ + i] = integer_distances ? std::floor(d + 0.5) : d;
        }
        build_candidates();
    }
    std::size_t size() const { return n_; }
    double distance_at(int a, int b) const { return dist_[std::size_t(a) * n_ + b]; }
    int after(int i) const { return i + 1 == n_ ? 0 : i + 1; }
    int before(int i) const { return i == 0 ? n_ - 1 : i - 1; }
    double evaluate(ga::ConstGenes x) const {
        double score = 0;
        for (int i = 1; i < n_; ++i) score += distance_at(x[i - 1], x[i]);
        return score + distance_at(x[n_ - 1], x[0]);
    }
    bool valid(ga::ConstGenes x) {
        if (x.size != std::size_t(n_) || x[0] != 0) return false;
        std::fill(seen_.begin(), seen_.end(), 0);
        for (auto i : x) if (i < 0 || i >= n_ || seen_[i]++) return false;
        return true;
    }
    void normalize(ga::Genes x) {
        auto i = std::find(x.begin(), x.end(), 0);
        if (i != x.begin()) std::rotate(x.begin(), i, x.end());
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ordinal) {
        seed_hash_ = 0;
        if (ordinal == 0) { polished_hashes_.fill(0); polished_pos_ = 0; improve_calls_ = 0; }
        std::iota(x.begin(), x.end(), 0);
        if (n_ < 3) return;
        if (ordinal % 8 == 7) { rng.shuffle(x.data + 1, n_ - 1); return; }
        std::fill(seen_.begin(), seen_.end(), 0);
        int current = (ordinal == 0) ? 0 : int(rng.index(n_)); x[0] = current; seen_[current] = 1;
        const bool alpha_guided = (ka_ > 0 && (ordinal % 4 != 3));
        const int alpha_width = (ordinal % 4 == 0) ? 1 : (ordinal % 4 == 1 ? 2 : 3);
        for (int i = 1; i < n_; ++i) {
            int chosen = -1;
            if (alpha_guided) {
                const Neighbor* nb = alpha_near_.data() + std::size_t(current) * ka_;
                int avail[3], cnt = 0;
                for (int q = 0; q < ka_ && cnt < alpha_width; ++q)
                    if (!seen_[nb[q].city]) avail[cnt++] = nb[q].city;
                if (cnt > 0) chosen = avail[rng.index(cnt)];
            }
            if (chosen < 0) {
                int choices[3] = {-1, -1, -1}; double costs[3] = {INFINITY, INFINITY, INFINITY};
                const int width = (ordinal % 4 >= 2) ? 3 : 1;
                const double* row = dist_.data() + std::size_t(current) * n_;
                for (int v = 0; v < n_; ++v) if (!seen_[v]) {
                    const double d = row[v];
                    for (int s = 0; s < width; ++s) if (d < costs[s]) {
                        for (int t = width - 1; t > s; --t) { costs[t] = costs[t - 1]; choices[t] = choices[t - 1]; }
                        costs[s] = d; choices[s] = v; break;
                    }
                }
                chosen = choices[rng.index(std::min(width, n_ - i))];
            }
            current = chosen; x[i] = current; seen_[current] = 1;
        }
        normalize(x);
    }
    double two_opt_delta(ga::ConstGenes x, int i, int j) const {
        return distance_at(x[i - 1], x[j]) + distance_at(x[i], x[after(j)])
             - distance_at(x[i - 1], x[i]) - distance_at(x[j], x[after(j)]);
    }
    void reverse(ga::Genes x, int i, int j, double& cost) {
        cost += two_opt_delta(ga::readonly(x), i, j);
        std::reverse(x.begin() + i, x.begin() + j + 1);
    }
    void improve(ga::Genes x, double& cost, ga::Random& rng, ga::Budget& budget) {
        if (n_ < 4) return;
        const bool want_inc = config_.incremental_dlb && seed_hash_ != 0 &&
                              ((++improve_calls_ & 7) != 0) && tour_hash(ga::readonly(x)) == seed_hash_;
        seed_hash_ = 0;
        tadj_valid_ = false;
        struct Normalizer {
            Tsp& self; ga::Genes g; ga::Budget& b; bool full;
            ~Normalizer() {
                self.normalize(g);
                if (full && !b.stopped()) self.record_polished(self.tour_hash(ga::readonly(g)));
            }
        } guard{*this, x, budget, !want_inc};
        positions(ga::readonly(x));
        const unsigned char skip_high = BIT_OR | BIT_3OPT | BIT_LK | BIT_NS;
        if (want_inc) {
            for (int i = 0; i < n_; ++i) dont_[i] = seed_dirty_[i] ? 0 : skip_high;
        } else {
            std::fill(dont_.begin(), dont_.end(), 0);
        }
        std::iota(order_.begin(), order_.end(), 0); rng.shuffle(order_.data(), n_);
        bool changed = true;
        while (changed && !budget.stopped()) {
            changed = false;
            for (auto a : order_) {
                if (dont_[a] & BIT_2OPT) continue;
                bool moved = false;
                const Neighbor* nbs = near_.data() + std::size_t(a) * k_;
                for (int dir = 0; dir < 2 && !moved; ++dir) {
                    const int i = pos_[a], ib = dir ? before(i) : after(i), b = x[ib];
                    const double d_ab = distance_at(a, b);
                    const double* dist_b = dist_.data() + std::size_t(b) * n_;
                    for (int q = 0; q < k_; ++q) {
                        const double d_ac = nbs[q].dist;
                        if (d_ac >= d_ab - 1e-10) break;
                        if (!budget.tick()) return;
                        ++stats.opt_attempts;
                        const int c = nbs[q].city, j = pos_[c], id = dir ? before(j) : after(j), d = x[id];
                        if (c == b || d == a) continue;
                        const double delta = d_ac + dist_b[d] - d_ab - distance_at(c, d);
                        if (delta < -1e-10) {
                            cost += delta;
                            flip_arc(x, dir ? ib : i, dir ? id : j);
                            dont_[a] = dont_[b] = dont_[c] = dont_[d] = 0;
                            moved = changed = true; ++stats.opt_moves; break;
                        }
                    }
                }
                if (!moved) dont_[a] |= BIT_2OPT;
            }
            if (changed) continue;
            if (config_.relocation && !budget.stopped()) changed = or_opt(x, cost, budget);
            if (!changed && config_.three_opt > 0 && !budget.stopped()) changed = three_opt(x, cost, budget);
            if (!changed && config_.lk_depth >= 3 && !budget.stopped()) changed = lk_search(x, cost, budget);
            if (!changed && config_.nonseq_four_opt && !budget.stopped()) changed = nonseq_four_opt(x, cost, budget);
        }
    }
    void ox(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng) {
        seed_hash_ = 0;
        if (n_ < 3) { ga::copy(a, out); return; }
        int l = int(rng.index(n_)), r = int(rng.index(n_)); if (l > r) std::swap(l, r);
        std::fill(seen_.begin(), seen_.end(), 0);
        for (int i = l; i <= r; ++i) { out[i] = a[i]; seen_[a[i]] = 1; }
        int p = (r + 1 == n_) ? 0 : r + 1, idx = p;
        for (int j = 0; j < n_; ++j) {
            const auto v = b[idx];
            if (++idx == n_) idx = 0;
            if (!seen_[v]) { out[p] = v; if (++p == n_) p = 0; }
        }
        normalize(out);
    }
    void eax(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget& budget) {
        ga::copy(a, out);
        seed_hash_ = 0;
        if (n_ < 4 || budget.stopped()) return;
        const bool parent_polished = config_.incremental_dlb && is_polished(tour_hash(a));
        for (int i = 0; i < n_; ++i) adjacency_[a[i]] = {a[before(i)], a[after(i)]};
        for (auto& v : incidence_) v = {-1, -1, -1, -1};
        int edges = 0;
        auto add_coloured = [&](int u, int v, int colour) {
            const int e = edges++; eu_[e] = u; ev_[e] = v; colour_[e] = colour;
            for (int node : {u, v}) {
                int slot = 2 * colour; if (incidence_[node][slot] >= 0) ++slot;
                incidence_[node][slot] = e;
            }
        };
        positions(b);
        for (int i = 0; i < n_; ++i) {
            const int u = a[i], v = a[after(i)], p = pos_[u];
            if (b[after(p)] != v && b[before(p)] != v) add_coloured(u, v, 0);
        }
        const int red_edges = edges;
        if (!edges) {
            if (config_.mutation > 0) {
                double_bridge(out, rng);
                if (parent_polished) { mark_seed_diff(a, ga::readonly(out), true); seed_hash_ = tour_hash(ga::readonly(out)); }
            }
            return;
        }
        for (int i = 0; i < n_; ++i) {
            const int u = b[i], v = b[after(i)];
            if (adjacency_[u][0] != v && adjacency_[u][1] != v) add_coloured(u, v, 1);
        }
        auto set_pair = [&](int e, int v, int other) { if (eu_[e] == v) paired_u_[e] = other; else paired_v_[e] = other; };
        for (int v = 0; v < n_; ++v) {
            auto inc = incidence_[v];
            if (inc[0] < 0) continue;
            if (inc[1] >= 0 && (rng.next() & 1)) std::swap(inc[2], inc[3]);
            for (int i = 0; i < 2; ++i) if (inc[i] >= 0) {
                assert(inc[i + 2] >= 0);
                set_pair(inc[i], v, inc[i + 2]); set_pair(inc[i + 2], v, inc[i]);
            }
        }
        std::fill(edge_used_.begin(), edge_used_.begin() + edges, 0);
        int num_cycles = 0, total_len = 0;
        for (int seed_e = 0; seed_e < red_edges; ++seed_e) if (!edge_used_[seed_e]) {
            int e = seed_e, start = e, v = eu_[e], start_v = v;
            cycle_starts_[num_cycles] = total_len;
            double delta = 0.0;
            do {
                if (!budget.tick()) return;
                assert(total_len < 2 * n_);
                edge_used_[e] = 1; cycle_[total_len++] = e;
                const double w_e = distance_at(eu_[e], ev_[e]);
                delta += (colour_[e] == 1) ? w_e : -w_e;
                const int w = (eu_[e] == v) ? ev_[e] : eu_[e];
                e = (eu_[e] == w) ? paired_u_[e] : paired_v_[e]; v = w;
            } while (e != start || v != start_v);
            cycle_deltas_[num_cycles++] = delta;
        }
        cycle_starts_[num_cycles] = total_len;
        if (num_cycles <= 1) {
            if (config_.mutation > 0) {
                double_bridge(out, rng);
                if (parent_polished) { mark_seed_diff(a, ga::readonly(out), true); seed_hash_ = tour_hash(ga::readonly(out)); }
            }
            return;
        }
        std::fill(seen_.begin(), seen_.begin() + num_cycles, 0);
        if (num_cycles >= 3 && rng.index(10) < 3) {
            int picked = 0;
            for (int c = 0; c < num_cycles; ++c) { seen_[c] = int(rng.next() & 1); picked += seen_[c]; }
            if (picked == 0) seen_[rng.index(num_cycles)] = 1;
            else if (picked == num_cycles) seen_[rng.index(num_cycles)] = 0;
        } else {
            int pick = int(rng.index(num_cycles)), alt = int(rng.index(num_cycles));
            if (cycle_deltas_[alt] < cycle_deltas_[pick]) pick = alt;
            seen_[pick] = 1;
        }
        for (int col = 0; col < 2; ++col) {
            for (int c = 0; c < num_cycles; ++c) if (seen_[c]) {
                for (int i = cycle_starts_[c]; i < cycle_starts_[c + 1]; ++i) {
                    const int e = cycle_[i];
                    if (colour_[e] == col) {
                        if (col == 0) remove_edge(eu_[e], ev_[e]); else add_edge(eu_[e], ev_[e]);
                    }
                }
            }
        }
        ++stats.eax_cycles;
        if (!repair(budget)) return;
        const bool ok = trace_tour(out);
        assert(ok); (void)ok;
        if (parent_polished) { mark_seed_diff(a, ga::readonly(out), true); seed_hash_ = tour_hash(ga::readonly(out)); }
    }
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget& budget) {
        if (config_.crossover == Crossover::ox) ox(a, b, out, rng);
        else if (config_.crossover == Crossover::eax) eax(a, b, out, rng, budget);
        else { seed_hash_ = 0; ga::copy(a, out); }
    }
    void mutate(ga::Genes x, ga::Random& rng) {
        if (n_ < 4 || rng.unit() >= config_.mutation) return;
        const std::uint64_t h = tour_hash(ga::readonly(x));
        const bool cont = config_.incremental_dlb && seed_hash_ != 0 && h == seed_hash_;
        const bool start = config_.incremental_dlb && !cont && is_polished(h);
        if (cont || start) std::copy(x.begin(), x.end(), seen_.begin());
        double_bridge(x, rng);
        if (cont || start) {
            mark_seed_diff({seen_.data(), std::size_t(n_)}, ga::readonly(x), start);
            seed_hash_ = tour_hash(ga::readonly(x));
        } else {
            seed_hash_ = 0;
        }
    }
    // O(1) average exact undirected tour equality for normalized tours (x[0] == 0).
    bool same(ga::ConstGenes a, ga::ConstGenes b) const {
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
    double distance(ga::ConstGenes a, ga::ConstGenes b) {
        if (n_ < 3) return 0;
        int prev = a[n_ - 1];
        for (int i = 0; i < n_; ++i) {
            const int cur = a[i], nxt = (i + 1 == n_) ? a[0] : a[i + 1];
            adjacency_[cur] = {prev, nxt}; prev = cur;
        }
        int u = b[n_ - 1], common = 0;
        for (int i = 0; i < n_; ++i) {
            const int v = b[i];
            const auto ad = adjacency_[u];
            common += int(ad[0] == v) + int(ad[1] == v);
            u = v;
        }
        return double(n_ - common) / n_;
    }
    bool repair_cover(std::vector<std::array<int, 2>> const& cover, ga::Genes out, ga::Budget& budget) {
        if (cover.size() != std::size_t(n_)) throw std::invalid_argument("cover size");
        adjacency_ = cover;
        return repair(budget) && trace_tour(out);
    }
};
} // namespace problems
