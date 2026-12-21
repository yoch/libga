#pragma once
#include "ga/core.hpp"
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace problems {

struct CvrpCustomer {
    double x, y;
    int demand;
};

struct CvrpConfig {
    int neighbours = 20;
    bool swap_star = true;
    double mutation = 0.25;
    bool penalty_search = true; // Vidal HGS adaptive capacity-penalty exploration + repair
    bool route_pair_swap_star = false; // With swap_star, defer free reinsertion to overlapping route pairs.
};

// Hybrid Genetic Search CVRP adapter (Vidal / Prins giant-tour paradigm):
// - Giant-tour permutation of customers 1..n (genome length n)
// - Exact O(n) monotonic-queue Split decoding (106-bit Dekker Double-Double, int64 loads)
// - Selective Route Exchange (SREX, Nagata & Bräysy 2009) alternating with Giant-Tour OX
// - O(1)-splice doubly-linked routes for Intra-route (2-opt, relocate) + Inter-route (relocate, swap,
//   Vidal SWAP* with O(n)-memory Top-3 insertion cache, and 2-opt* / route-merge) + adaptive capacity-penalty repair
// Zero heap allocations inside run().
class Cvrp {
    struct Neighbor { int node; double dist; };
    int n_; // number of customers (nodes 1..n_; node 0 is depot)
    int k_;
    int capacity_;
    bool int_round_ = false;
    double base_penalty_ = 1.0;
    CvrpConfig config_;
    std::vector<double> xs_, ys_, angles_;
    std::vector<int> demands_;
    std::vector<double> dist_; // (n_ + 1) x (n_ + 1)
    std::vector<Neighbor> near_; // (n_ + 1) x k_

public:
    struct Workspace {
        // O(n) Split DP buffers (full 106-bit Dekker Double-Double for pref_d, dp_v, and g_cache)
        std::vector<std::int64_t> pref_q;
        std::vector<double> pref_d, pref_d_lo, dp_v, dp_v_lo, g_cache, g_cache_lo, r_angle, r_span;
        std::vector<int> dp_pred, deque_idx;
        // Explicit decoded route representation (max n routes, total nodes <= n)
        std::vector<int> route_nodes;
        std::vector<int> r_start, r_len, r_order;
        std::vector<std::int64_t> r_load;
        std::vector<int> node_route, node_pos;
        // O(1)-splice doubly-linked route buffers & Vidal/PyVRP timestamp pruning for local search
        std::vector<int> r_head, r_tail, r_prev, r_next;
        std::vector<std::int64_t> cum_load;
        std::vector<std::uint32_t> route_mod_tick, route_intra_tick, node_tested_tick;
        std::uint32_t ls_tick = 1;
        // Vidal Top-3 insertion cache for O(1) amortized SWAP* evaluation (O(n) memory)
        std::vector<std::array<double, 3>> top3_cost;
        std::vector<std::array<int, 3>> top3_a, top3_b;
        std::vector<std::uint32_t> ins_stamp;
        std::uint32_t cur_ins_stamp = 1;
        // SREX secondary parent route snapshot
        std::vector<int> srex_nodes, srex_start, srex_len, srex_ord;
        std::vector<double> srex_angle;
        // Scratch & distance buffers
        std::vector<int> temp, order, aux_a, aux_b;
        std::vector<std::uint32_t> seen;
        std::vector<std::array<int, 2>> edge_adj;
        int problem_n = 0;
        std::uint64_t owner_id = 0;
        int num_routes = 0;
        std::uint32_t stamp = 1;
        double penalty_cap = 0.0;
        std::uint64_t split_calls = 0, local_moves = 0, swap_star_moves = 0, two_opt_star_moves = 0, penalty_repairs = 0;

        explicit Workspace(int n) :
            pref_q((n >= 1 && n <= 3000 ? n : throw std::invalid_argument("Cvrp::Workspace requires n in 1..3000")) + 1, 0),
            pref_d(n + 2, 0.0), pref_d_lo(n + 2, 0.0),
            dp_v(n + 1, 0.0), dp_v_lo(n + 1, 0.0),
            g_cache(n + 1, 0.0), g_cache_lo(n + 1, 0.0), r_angle(n + 1, 0.0), r_span(n + 1, 0.0),
            dp_pred(n + 1, 0), deque_idx(n + 2, 0),
            route_nodes(std::max(1, n * 3), 0),
            r_start(n + 1, 0), r_len(n + 1, 0), r_order(n + 1, 0), r_load(n + 1, 0),
            node_route(n + 1, -1), node_pos(n + 1, -1),
            r_head(n + 1, 0), r_tail(n + 1, 0), r_prev(n + 1, 0), r_next(n + 1, 0),
            cum_load(n + 1, 0),
            route_mod_tick(n + 1, 0), route_intra_tick(n + 1, 0), node_tested_tick(n + 1, 0),
            top3_cost(n + 1), top3_a(n + 1), top3_b(n + 1), ins_stamp(n + 1, 0),
            srex_nodes(std::max(1, n), 0), srex_start(n + 1, 0), srex_len(n + 1, 0),
            srex_ord(n + 1, 0), srex_angle(n + 1, 0.0),
            temp(n + 1, 0), order(n, 0), aux_a(n + 1, 0), aux_b(n + 1, 0), seen(n + 1, 0),
            edge_adj(n + 1, {-1, -1}), problem_n(n) {}
    };

private:
    std::uint64_t instance_id_ = next_instance_id();
    Workspace default_ws_;

    static std::uint64_t next_instance_id() noexcept {
        static std::atomic<std::uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }
    void sync_ws_owner(Workspace& ws) const noexcept {
        if (ws.owner_id != instance_id_) {
            ws.penalty_cap = 0.0;
            ws.owner_id = instance_id_;
        }
    }

    static int validate_args(std::size_t sz, int capacity, double depot_x, double depot_y) {
        if (sz < 1 || sz > 3000 || capacity < 1 || !std::isfinite(depot_x) || !std::isfinite(depot_y) ||
            std::abs(depot_x) > 1e100 || std::abs(depot_y) > 1e100)
            throw std::invalid_argument("invalid CVRP size, capacity or depot coordinates");
        return int(sz);
    }
    void validate_ws(Workspace const& ws, const char* ctx) const {
        if (ws.problem_n != n_ ||
            ws.pref_q.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.dp_pred.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.seen.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.edge_adj.size() != static_cast<std::size_t>(n_ + 1))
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

    std::uint32_t next_ins_stamp(Workspace& ws) const noexcept {
        if (ws.cur_ins_stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.ins_stamp.begin(), ws.ins_stamp.end(), 0);
            ws.cur_ins_stamp = 0;
        }
        return ++ws.cur_ins_stamp;
    }

    static std::uint64_t edge_zobrist(int u, int v) noexcept {
        if (u > v) std::swap(u, v);
        const std::uint64_t packed = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(u)) << 32)
                                   | static_cast<std::uint32_t>(v);
        return ga::mix64(packed ^ UINT64_C(0x27d4eb2f165667c5));
    }

    double route_centroid_angle(int const* nodes, int len) const noexcept {
        if (len <= 0) return 0.0;
        double dx_sum = 0.0, dy_sum = 0.0;
        for (int p = 0; p < len; ++p) {
            const int u = nodes[p];
            dx_sum += (xs_[u] - xs_[0]) / double(len);
            dy_sum += (ys_[u] - ys_[0]) / double(len);
        }
        return std::atan2(dy_sum, dx_sum);
    }

    static double angular_diff(double a, double b) noexcept {
        double d = std::abs(a - b);
        if (d > 3.14159265358979323846) d = 6.28318530717958647692 - d;
        return d;
    }

public:
    Cvrp(double depot_x, double depot_y, std::vector<CvrpCustomer> const& customers,
         int capacity, bool integer_distances = false, CvrpConfig cfg = {}) :
        n_(validate_args(customers.size(), capacity, depot_x, depot_y)),
        k_(std::min(std::max(0, cfg.neighbours), std::max(0, n_ - 1))),
        capacity_(capacity),
        int_round_(integer_distances),
        config_(cfg),
        xs_(n_ + 1), ys_(n_ + 1), angles_(n_ + 1, 0.0),
        demands_(n_ + 1, 0),
        dist_(std::size_t(n_ + 1) * (n_ + 1), 0.0),
        near_(std::size_t(n_ + 1) * k_),
        default_ws_(std::max(1, n_)) {
        xs_[0] = depot_x; ys_[0] = depot_y;
        for (int i = 0; i < n_; ++i) {
            const auto& c = customers[i];
            if (!std::isfinite(c.x) || !std::isfinite(c.y) || std::abs(c.x) > 1e100 || std::abs(c.y) > 1e100 ||
                c.demand < 0 || c.demand > capacity_)
                throw std::invalid_argument("invalid CVRP customer coordinates or demand > capacity");
            xs_[i + 1] = c.x;
            ys_[i + 1] = c.y;
            demands_[i + 1] = c.demand;
            angles_[i + 1] = std::atan2(c.y - depot_y, c.x - depot_x);
        }
        const int V = n_ + 1;
        for (int i = 0; i < V; ++i) for (int j = i + 1; j < V; ++j) {
            const double dx = xs_[i] - xs_[j], dy = ys_[i] - ys_[j];
            const double d = std::hypot(dx, dy);
            if (!std::isfinite(d)) throw std::invalid_argument("overflowing CVRP distance");
            dist_[std::size_t(i) * V + j] = dist_[std::size_t(j) * V + i] = integer_distances ? std::floor(d + 0.5) : d;
        }
        if (k_ > 0) {
            std::vector<int> cand(n_);
            for (int u = 1; u <= n_; ++u) {
                for (int idx = 0; idx < n_; ++idx) cand[idx] = idx + 1;
                const double* row = dist_.data() + std::size_t(u) * V;
                std::partial_sort(cand.begin(), cand.begin() + k_ + 1, cand.end(), [&](int a, int b) {
                    if (a == u || b == u) return a == u && b != u;
                    return row[a] == row[b] ? a < b : row[a] < row[b];
                });
                for (int q = 0; q < k_; ++q) near_[std::size_t(u) * k_ + q] = {cand[q + 1], row[cand[q + 1]]};
            }
        }
        double sum_dep = 0.0, sum_dem = 0.0;
        for (int u = 1; u <= n_; ++u) { sum_dep += dist_[u]; sum_dem += double(demands_[u]); }
        base_penalty_ = (sum_dem > 0.0 && sum_dep > 0.0) ? std::max(1e-6, (sum_dep / sum_dem)) : 1.0;
    }

    Workspace make_workspace() const { return Workspace(std::max(1, n_)); }
    std::uint64_t instance_id() const noexcept { return instance_id_; }
    std::size_t size() const noexcept { return n_; }
    int capacity() const noexcept { return capacity_; }
    int demand(int u) const noexcept { return demands_[u]; }
    double distance_at(int a, int b) const noexcept { return dist_[std::size_t(a) * (n_ + 1) + b]; }

    bool valid(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Cvrp::valid incompatible Workspace");
        if (x.size != std::size_t(n_)) return false;
        const std::uint32_t st = next_stamp(ws);
        for (int u : x) {
            if (u < 1 || u > n_ || ws.seen[u] == st) return false;
            ws.seen[u] = st;
        }
        return true;
    }
    bool valid(ga::ConstGenes x) { return valid(x, default_ws_); }

    struct DD {
        double hi, lo;
    };
    static DD dd_two_sum(double a, double b) noexcept {
        const double s = a + b;
        const double v = s - a;
        return {s, (a - (s - v)) + (b - v)};
    }
    static DD dd_add(DD a, double b) noexcept {
        const DD t = dd_two_sum(a.hi, b);
        return dd_two_sum(t.hi, t.lo + a.lo);
    }
    static DD dd_add(DD a, DD b) noexcept {
        const DD s = dd_two_sum(a.hi, b.hi);
        const DD t = dd_two_sum(a.lo, b.lo);
        const DD c = dd_two_sum(s.hi, s.lo + t.hi);
        return dd_two_sum(c.hi, c.lo + t.lo);
    }
    static DD dd_sub(DD a, DD b) noexcept { return dd_add(a, {-b.hi, -b.lo}); }
    static bool dd_ge(DD a, DD b) noexcept { return (a.hi > b.hi) || (a.hi == b.hi && a.lo >= b.lo); }

    // Exact O(n) Prins/Vidal Split decoder via monotonic double-ended queue with full 106-bit Dekker
    // Double-Double arithmetic for pref_d, dp_v, and g_cache (eliminates cancellation on extreme coordinate ratios).
    double split_cost(ga::ConstGenes x, Workspace& ws, bool record_pred = false) const {
        validate_ws(ws, "Cvrp::split_cost incompatible Workspace");
        validate_genes(x, "Cvrp::split_cost genome dimension mismatch");
        ++ws.split_calls;
        ws.pref_q[0] = 0;
        ws.pref_d[1] = 0.0;
        ws.pref_d_lo[1] = 0.0;
        for (int i = 1; i <= n_; ++i) {
            const int u = x[i - 1];
            ws.pref_q[i] = ws.pref_q[i - 1] + demands_[u];
            if (i >= 2) {
                const DD s = dd_add({ws.pref_d[i - 1], ws.pref_d_lo[i - 1]}, distance_at(x[i - 2], u));
                ws.pref_d[i] = s.hi;
                ws.pref_d_lo[i] = s.lo;
            }
        }
        ws.pref_d[n_ + 1] = 0.0;
        ws.pref_d_lo[n_ + 1] = 0.0;
        ws.dp_v[0] = 0.0;
        ws.dp_v_lo[0] = 0.0;
        ws.g_cache[0] = distance_at(0, x[0]);
        ws.g_cache_lo[0] = 0.0;

        int qh = 0, qt = 0;
        ws.deque_idx[qt++] = 0;

        for (int i = 1; i <= n_; ++i) {
            while (qh < qt && ws.pref_q[i] - ws.pref_q[ws.deque_idx[qh]] > capacity_) ++qh;
            assert(qh < qt);
            const int best_j = ws.deque_idx[qh];
            const DD span = dd_sub({ws.pref_d[i], ws.pref_d_lo[i]}, {ws.pref_d[best_j + 1], ws.pref_d_lo[best_j + 1]});
            DD dp_i = dd_add({ws.dp_v[best_j], ws.dp_v_lo[best_j]}, distance_at(0, x[best_j]));
            dp_i = dd_add(dp_i, span);
            dp_i = dd_add(dp_i, distance_at(x[i - 1], 0));
            ws.dp_v[i] = dp_i.hi;
            ws.dp_v_lo[i] = dp_i.lo;
            if (record_pred) ws.dp_pred[i] = best_j;

            if (i < n_) {
                const DD gi = dd_sub(dd_add(dp_i, distance_at(0, x[i])), {ws.pref_d[i + 1], ws.pref_d_lo[i + 1]});
                ws.g_cache[i] = gi.hi;
                ws.g_cache_lo[i] = gi.lo;
                while (qh < qt && dd_ge({ws.g_cache[ws.deque_idx[qt - 1]], ws.g_cache_lo[ws.deque_idx[qt - 1]]}, gi)) --qt;
                ws.deque_idx[qt++] = i;
            }
        }
        return ws.dp_v[n_] + ws.dp_v_lo[n_];
    }

    // Materialize explicit routes into ws from dp_pred after split_cost(..., true).
    double decode_routes(ga::ConstGenes x, Workspace& ws) const {
        const double cost = split_cost(x, ws, true);
        int r_cnt = 0;
        int cur = n_;
        while (cur > 0) {
            const int prev = ws.dp_pred[cur];
            ws.temp[r_cnt++] = prev;
            cur = prev;
        }
        ws.num_routes = r_cnt;
        int offset = 0;
        for (int r = 0; r < r_cnt; ++r) {
            const int start_i = ws.temp[r_cnt - 1 - r];
            const int end_i = (r + 1 < r_cnt) ? ws.temp[r_cnt - 2 - r] : n_;
            const int len = end_i - start_i;
            ws.r_start[r] = offset;
            ws.r_len[r] = len;
            std::int64_t load = 0;
            for (int t = 0; t < len; ++t) {
                const int u = x[start_i + t];
                ws.route_nodes[offset + t] = u;
                ws.node_route[u] = r;
                ws.node_pos[u] = t;
                load += demands_[u];
            }
            ws.r_load[r] = load;
            offset += len;
        }
        return cost;
    }

    double evaluate(ga::ConstGenes x, Workspace& ws) const { return split_cost(x, ws, false); }
    double evaluate(ga::ConstGenes x) { return split_cost(x, default_ws_, false); }

    std::uint64_t hash(ga::ConstGenes x, Workspace& ws) const {
        (void)decode_routes(x, ws);
        std::uint64_t h = 0;
        for (int r = 0; r < ws.num_routes; ++r) {
            const int st = ws.r_start[r], len = ws.r_len[r];
            if (len <= 0) continue;
            if (len == 1) {
                // Distinct singleton tag so depot-u and u-depot edges do not XOR-cancel to zero.
                h ^= ga::mix64(static_cast<std::uint64_t>(ws.route_nodes[st]) ^ UINT64_C(0x9e3779b97f4a7c15));
                continue;
            }
            int prev = 0;
            for (int t = 0; t < len; ++t) {
                const int u = ws.route_nodes[st + t];
                h ^= edge_zobrist(prev, u);
                prev = u;
            }
            h ^= edge_zobrist(prev, 0);
        }
        return h ? h : 1;
    }
    std::uint64_t hash(ga::ConstGenes x) { return hash(x, default_ws_); }

    // Sweep + randomized nearest-neighbor initialization around depot.
    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
        validate_ws(ws, "Cvrp::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "Cvrp::initialize genome dimension mismatch");
        sync_ws_owner(ws);
        for (int i = 0; i < n_; ++i) x[i] = i + 1;
        if (n_ <= 2) return;
        if (ordinal % 4 == 0) {
            const double ref = (ordinal == 0) ? 0.0 : (rng.unit() * 6.283185307179586 - 3.141592653589793);
            std::sort(x.begin(), x.end(), [&](int a, int b) {
                double aa = angles_[a] - ref; if (aa < 0.0) aa += 6.283185307179586;
                double ab = angles_[b] - ref; if (ab < 0.0) ab += 6.283185307179586;
                return aa == ab ? a < b : aa < ab;
            });
            return;
        }
        if (ordinal % 4 == 3) {
            rng.shuffle(x.data, n_);
            return;
        }
        const std::uint32_t st = next_stamp(ws);
        int cur = 1 + int(rng.index(n_));
        std::int64_t cur_load = demands_[cur];
        x[0] = cur; ws.seen[cur] = st;
        const int width = (ordinal % 4 == 1) ? 1 : 2;
        for (int i = 1; i < n_; ++i) {
            int choices[2] = {-1, -1};
            double costs[2] = {INFINITY, INFINITY};
            for (int pass = 0; pass < 2 && choices[0] < 0; ++pass) {
                const int from = (pass == 0) ? cur : 0;
                for (int v = 1; v <= n_; ++v) if (ws.seen[v] != st) {
                    if (pass == 0 && cur_load + std::int64_t(demands_[v]) > std::int64_t(capacity_)) continue;
                    const double d = distance_at(from, v);
                    for (int s = 0; s < width; ++s) if (d < costs[s]) {
                        for (int t = width - 1; t > s; --t) { costs[t] = costs[t - 1]; choices[t] = choices[t - 1]; }
                        costs[s] = d; choices[s] = v; break;
                    }
                }
                if (pass == 1) cur_load = 0;
            }
            const int avail = (choices[1] >= 0) ? 2 : 1;
            cur = choices[rng.index(avail)];
            cur_load += demands_[cur];
            x[i] = cur;
            ws.seen[cur] = st;
        }
    }

    // Selective Route Exchange (SREX, Nagata & Bräysy 2009 / Vidal HGS-CVRP) alternating with Giant-Tour OX:
    // Exchanges a spatially contiguous angular sector of k routes between parents A and B minimizing customer mismatch.
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget&) const {
        validate_ws(ws, "Cvrp::recombine incompatible Workspace");
        validate_genes(a, "Cvrp::recombine genome a dimension mismatch");
        validate_genes(b, "Cvrp::recombine genome b dimension mismatch");
        validate_genes(ga::readonly(out), "Cvrp::recombine output genome dimension mismatch");
        if (n_ < 3) { ga::copy(a, out); return; }
        int out_p = 0;

        if ((rng.next() & 1) == 0) {
            decode_routes(a, ws);
            const int Ra = ws.num_routes;
            if (Ra >= 2) {
                for (int i = 0; i < n_; ++i) ws.srex_nodes[i] = ws.route_nodes[i];
                for (int r = 0; r < Ra; ++r) {
                    ws.srex_start[r] = ws.r_start[r];
                    ws.srex_len[r] = ws.r_len[r];
                    ws.srex_angle[r] = route_centroid_angle(ws.srex_nodes.data() + ws.srex_start[r], ws.srex_len[r]);
                    ws.srex_ord[r] = r;
                }
                std::sort(ws.srex_ord.begin(), ws.srex_ord.begin() + Ra, [&](int r1, int r2) {
                    return ws.srex_angle[r1] == ws.srex_angle[r2] ? r1 < r2 : ws.srex_angle[r1] < ws.srex_angle[r2];
                });

                decode_routes(b, ws);
                const int Rb = ws.num_routes;
                if (Rb >= 2) {
                    for (int r = 0; r < Rb; ++r) {
                        ws.r_angle[r] = route_centroid_angle(ws.route_nodes.data() + ws.r_start[r], ws.r_len[r]);
                        ws.r_order[r] = r;
                    }
                    std::sort(ws.r_order.begin(), ws.r_order.begin() + Rb, [&](int r1, int r2) {
                        return ws.r_angle[r1] == ws.r_angle[r2] ? r1 < r2 : ws.r_angle[r1] < ws.r_angle[r2];
                    });

                    const int max_k = std::min(Ra, Rb) - 1;
                    const int k = 1 + int(rng.index(std::size_t(max_k)));
                    const int ia = int(rng.index(std::size_t(Ra)));
                    // Align sector start in B to the closest centroid angle of A's selected sector start.
                    const double ref_ang = ws.srex_angle[ws.srex_ord[ia]];
                    int ib = 0;
                    double best_da = 1e9;
                    for (int j = 0; j < Rb; ++j) {
                        const double da = angular_diff(ws.r_angle[ws.r_order[j]], ref_ang);
                        if (da < best_da) { best_da = da; ib = j; }
                    }
                    // Local refinement over nearby circular shifts of ib minimizing symmetric customer difference.
                    const std::uint32_t st_a = next_stamp(ws);
                    int size_sa = 0;
                    for (int t = 0; t < k; ++t) {
                        const int ra = ws.srex_ord[(ia + t) % Ra];
                        for (int p = 0; p < ws.srex_len[ra]; ++p) {
                            ws.seen[ws.srex_nodes[ws.srex_start[ra] + p]] = st_a;
                            ++size_sa;
                        }
                    }
                    int best_ib = ib, best_symdiff = 2 * n_;
                    for (int shift = -1; shift <= 1; ++shift) {
                        const int cand_ib = (ib + shift + Rb) % Rb;
                        int overlap = 0, size_sb = 0;
                        for (int t = 0; t < k; ++t) {
                            const int rb = ws.r_order[(cand_ib + t) % Rb];
                            for (int p = 0; p < ws.r_len[rb]; ++p) {
                                const int u = ws.route_nodes[ws.r_start[rb] + p];
                                ++size_sb;
                                if (ws.seen[u] == st_a) ++overlap;
                            }
                        }
                        const int symdiff = size_sa + size_sb - 2 * overlap;
                        if (symdiff < best_symdiff) { best_symdiff = symdiff; best_ib = cand_ib; }
                    }

                    // Assemble child giant tour: S_B routes + (A \ S_A) remaining customers + uncovered (S_A \ S_B) in B's order.
                    const std::uint32_t st_out = next_stamp(ws);
                    for (int t = 0; t < k; ++t) {
                        const int rb = ws.r_order[(best_ib + t) % Rb];
                        for (int p = 0; p < ws.r_len[rb]; ++p) {
                            const int u = ws.route_nodes[ws.r_start[rb] + p];
                            out[out_p++] = u;
                            ws.seen[u] = st_out;
                        }
                    }
                    for (int t = k; t < Ra; ++t) {
                        const int ra = ws.srex_ord[(ia + t) % Ra];
                        for (int p = 0; p < ws.srex_len[ra]; ++p) {
                            const int u = ws.srex_nodes[ws.srex_start[ra] + p];
                            if (ws.seen[u] != st_out) { out[out_p++] = u; ws.seen[u] = st_out; }
                        }
                    }
                    for (int i = 0; i < n_; ++i) {
                        const int u = b[i];
                        if (ws.seen[u] != st_out) { out[out_p++] = u; ws.seen[u] = st_out; }
                    }
                }
            }
        }

        if (out_p != n_) {
            int l = int(rng.index(n_)), r = int(rng.index(n_));
            if (l > r) std::swap(l, r);
            const std::uint32_t st2 = next_stamp(ws);
            for (int i = l; i <= r; ++i) { out[i] = a[i]; ws.seen[a[i]] = st2; }
            int p = (r + 1 == n_) ? 0 : r + 1, idx = p;
            for (int j = 0; j < n_; ++j) {
                const int v = b[idx];
                if (++idx == n_) idx = 0;
                if (ws.seen[v] != st2) { out[p] = v; if (++p == n_) p = 0; }
            }
        }

        // Light perturbation if identical to parent A or with small exploration rate
        if (std::equal(out.begin(), out.end(), a.begin()) || rng.unit() < config_.mutation * 0.25) {
            const int moves = 1 + int(rng.index(3));
            for (int m = 0; m < moves; ++m) {
                const int i = int(rng.index(n_)), j = int(rng.index(n_));
                std::swap(out[i], out[j]);
            }
        }
    }

    enum class MoveKind { intra_2opt, intra_relocate, inter_relocate, inter_swap_star, inter_two_opt_star, inter_relocate_pair, inter_swap_21, inter_swap_11 };

    // Production Top-3 cache lookup helper for inserting `u` into `rv \ {v}` (strict O(1)).
    static void lookup_top3_excluding(Workspace const& ws, int key, int v,
                                      double& best_cost, int& best_after) noexcept {
        for (int t = 0; t < 3; ++t) {
            const int a = ws.top3_a[key][t], b = ws.top3_b[key][t];
            if (a < 0) break;
            if (a != v && b != v) {
                if (ws.top3_cost[key][t] < best_cost) {
                    best_cost = ws.top3_cost[key][t];
                    best_after = a;
                }
                break;
            }
        }
    }

    // Production local search with zero-cost compile-time move observer (for direct SWAP* & linked-list qualification).
    // Phase 1 runs strictly feasible intra/inter search (2-opt, relocate, SWAP* Top-3, 2-opt* / route-merge).
    // Phase 2 (when config_.penalty_search) explores temporary capacity-penalized neighborhoods + repair (Vidal HGS).
    template<class MoveObserver>
    void improve_observed(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget,
                          MoveObserver&& on_move) const {
        validate_ws(ws, "Cvrp::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "Cvrp::improve genome dimension mismatch");
        sync_ws_owner(ws);
        if (n_ < 2) return;
        const double initial_cost = decode_routes(ga::readonly(x), ws);
        double best_feasible_cost = initial_cost;

        // Initialize O(1)-splice doubly-linked routes from decoded flat arrays.
        for (int r = 0; r < ws.num_routes; ++r) {
            const int s = ws.r_start[r], l = ws.r_len[r];
            if (l <= 0) { ws.r_head[r] = ws.r_tail[r] = 0; continue; }
            ws.r_head[r] = ws.route_nodes[s];
            ws.r_tail[r] = ws.route_nodes[s + l - 1];
            for (int p = 0; p < l; ++p) {
                const int u = ws.route_nodes[s + p];
                ws.r_prev[u] = (p == 0) ? 0 : ws.route_nodes[s + p - 1];
                ws.r_next[u] = (p + 1 == l) ? 0 : ws.route_nodes[s + p + 1];
                ws.node_route[u] = r;
            }
        }

        auto unlink_node = [&](int u) noexcept {
            const int ru = ws.node_route[u];
            const int pr = ws.r_prev[u], nx = ws.r_next[u];
            if (pr) ws.r_next[pr] = nx; else ws.r_head[ru] = nx;
            if (nx) ws.r_prev[nx] = pr; else ws.r_tail[ru] = pr;
            ws.r_prev[u] = ws.r_next[u] = 0;
            --ws.r_len[ru];
            ws.r_load[ru] -= demands_[u];
            ws.node_route[u] = -1;
        };

        auto insert_after = [&](int r, int after_node, int u) noexcept {
            const int nx = (after_node == 0) ? ws.r_head[r] : ws.r_next[after_node];
            ws.r_prev[u] = after_node;
            ws.r_next[u] = nx;
            if (after_node) ws.r_next[after_node] = u; else ws.r_head[r] = u;
            if (nx) ws.r_prev[nx] = u; else ws.r_tail[r] = u;
            ++ws.r_len[r];
            ws.r_load[r] += demands_[u];
            ws.node_route[u] = r;
        };

        auto write_route = [&](int r, int const* nodes, int len) noexcept {
            ws.r_len[r] = len;
            std::int64_t ld = 0;
            if (len <= 0) {
                ws.r_head[r] = ws.r_tail[r] = 0;
                ws.r_load[r] = 0;
                return;
            }
            ws.r_head[r] = nodes[0];
            ws.r_tail[r] = nodes[len - 1];
            for (int t = 0; t < len; ++t) {
                const int w = nodes[t];
                ws.r_prev[w] = (t == 0) ? 0 : nodes[t - 1];
                ws.r_next[w] = (t + 1 == len) ? 0 : nodes[t + 1];
                ws.node_route[w] = r;
                ld += demands_[w];
            }
            ws.r_load[r] = ld;
        };

        std::uint32_t last_pair_tick = 0, pair_start = 0;
        auto next_ls_tick = [&]() noexcept -> std::uint32_t {
            if (ws.ls_tick == std::numeric_limits<std::uint32_t>::max()) {
                std::fill(ws.route_mod_tick.begin(), ws.route_mod_tick.begin() + ws.num_routes, 1);
                std::fill(ws.route_intra_tick.begin(), ws.route_intra_tick.begin() + ws.num_routes, 0);
                std::fill(ws.node_tested_tick.begin(), ws.node_tested_tick.begin() + n_ + 1, 0);
                last_pair_tick = pair_start = 0;
                ws.ls_tick = 1;
            }
            return ++ws.ls_tick;
        };

        auto refresh_route_meta = [&](int r, std::uint32_t tick) noexcept {
            std::int64_t ld = 0;
            for (int w = ws.r_head[r]; w != 0; w = ws.r_next[w]) {
                ld += demands_[w];
                ws.cum_load[w] = ld;
            }
            ws.route_mod_tick[r] = tick;
        };

        // Compute top-3 cheapest insertion edges of customer `u` into route `r` (O(|r|), keyed by destination for fixed u, or by customer for a fixed route pair).
        auto compute_top3 = [&](int u, int r, int key, std::uint32_t ustamp) noexcept -> bool {
            if (ws.ins_stamp[key] == ustamp) return true;
            auto& tc = ws.top3_cost[key];
            auto& ta = ws.top3_a[key];
            auto& tb = ws.top3_b[key];
            tc = {INFINITY, INFINITY, INFINITY};
            ta = {-1, -1, -1};
            tb = {-1, -1, -1};
            int a = 0;
            int b = ws.r_head[r];
            while (true) {
                if (!budget.tick()) return false;
                const double c_ins = distance_at(a, u) + distance_at(u, b) - distance_at(a, b);
                if (c_ins < tc[2]) {
                    if (c_ins < tc[0]) {
                        tc[2] = tc[1]; ta[2] = ta[1]; tb[2] = tb[1];
                        tc[1] = tc[0]; ta[1] = ta[0]; tb[1] = tb[0];
                        tc[0] = c_ins; ta[0] = a; tb[0] = b;
                    } else if (c_ins < tc[1]) {
                        tc[2] = tc[1]; ta[2] = ta[1]; tb[2] = tb[1];
                        tc[1] = c_ins; ta[1] = a; tb[1] = b;
                    } else {
                        tc[2] = c_ins; ta[2] = a; tb[2] = b;
                    }
                }
                if (b == 0) break;
                a = b;
                b = ws.r_next[b];
            }
            ws.ins_stamp[key] = ustamp;
            return true;
        };

        const std::int64_t Q = std::int64_t(capacity_);
        auto excess = [Q](std::int64_t ld) noexcept -> std::int64_t { return ld > Q ? (ld - Q) : 0; };
        auto total_excess = [&]() noexcept -> std::int64_t {
            std::int64_t s = 0;
            for (int r = 0; r < ws.num_routes; ++r) if (ws.r_len[r] > 0) s += excess(ws.r_load[r]);
            return s;
        };

        const bool pair_search = config_.swap_star && config_.route_pair_swap_star;
        auto centroid_angle = [&](int r) noexcept {
            const int l = ws.r_len[r];
            double dx_sum = 0.0, dy_sum = 0.0;
            for (int cur = ws.r_head[r]; cur != 0; cur = ws.r_next[cur]) {
                dx_sum += (xs_[cur] - xs_[0]) / double(l);
                dy_sum += (ys_[cur] - ys_[0]) / double(l);
            }
            return std::atan2(dy_sum, dx_sum);
        };

        auto commit_best_from_routes = [&]() noexcept {
            int active_r = 0;
            for (int r = 0; r < ws.num_routes; ++r) {
                const int l = ws.r_len[r];
                if (l <= 0) continue;
                ws.r_angle[r] = centroid_angle(r);
                ws.r_order[active_r++] = r;
            }
            std::sort(ws.r_order.begin(), ws.r_order.begin() + active_r, [&](int ra, int rb) {
                return ws.r_angle[ra] == ws.r_angle[rb] ? ra < rb : ws.r_angle[ra] < ws.r_angle[rb];
            });
            int pos = 0;
            for (int k = 0; k < active_r; ++k) {
                const int r = ws.r_order[k];
                for (int cur = ws.r_head[r]; cur != 0; cur = ws.r_next[cur]) ws.temp[pos++] = cur;
            }
            assert(pos == n_);
            const double new_cost = split_cost({ws.temp.data(), std::size_t(n_)}, ws, false);
            if (new_cost < best_feasible_cost - 1e-12 || (best_feasible_cost == initial_cost && new_cost <= initial_cost)) {
                std::copy(ws.temp.begin(), ws.temp.begin() + n_, x.begin());
                best_feasible_cost = new_cost;
            }
        };

        for (int i = 0; i < n_; ++i) ws.order[i] = i + 1;

        auto run_search = [&](int max_passes, double omega, std::int64_t cap_slack, bool observe) -> bool {
            const bool allow_infeas = (omega > 0.0);
            const std::int64_t max_load = Q + (allow_infeas ? cap_slack : 0);
            const double lb_ins_v = int_round_ ? -1.0 : -1e-9;
            auto pen_gain = [&](std::int64_t old_lu, std::int64_t old_lv, std::int64_t new_lu, std::int64_t new_lv) noexcept -> double {
                if (!allow_infeas) return 0.0;
                return omega * double((excess(old_lu) + excess(old_lv)) - (excess(new_lu) + excess(new_lv)));
            };

            auto apply_swap = [&](int u, int v, int ru, int rv, int au, int av, double gain, MoveKind kind) {
                const bool non_inplace = av != ws.r_prev[u] || au != ws.r_prev[v];
                if (observe) on_move(kind, false, gain, u, v, ru, rv, ws);
                unlink_node(u);
                unlink_node(v);
                insert_after(ru, av, v);
                insert_after(rv, au, u);
                const auto tick = next_ls_tick();
                refresh_route_meta(ru, tick);
                refresh_route_meta(rv, tick);
                if (observe) on_move(kind, true, gain, u, v, ru, rv, ws);
                if (non_inplace) ++ws.swap_star_moves;
                ++ws.local_moves;
            };

            last_pair_tick = 0; // Capacity slack and penalties can change between phases.
            const std::uint32_t init_tick = next_ls_tick();
            for (int r = 0; r < ws.num_routes; ++r) {
                refresh_route_meta(r, init_tick);
                ws.route_intra_tick[r] = 0;
            }
            std::fill(ws.node_tested_tick.begin(), ws.node_tested_tick.begin() + n_ + 1, 0);

            bool any_move = false;
            bool improved = true;
            int passes = 0;
            while (improved && passes < max_passes && !budget.stopped()) {
                improved = false;
                ++passes;
                rng.shuffle(ws.order.data(), std::size_t(n_));

                // 1. Intra-route 2-opt, 1-node relocation, and Or-opt(2) on dirty routes only.
                for (int r = 0; r < ws.num_routes && !budget.stopped(); ++r) {
                    const int len = ws.r_len[r];
                    if (len < 2 || ws.route_intra_tick[r] >= ws.route_mod_tick[r]) continue;
                    int p_fill = 0;
                    for (int cur = ws.r_head[r]; cur != 0; cur = ws.r_next[cur]) ws.temp[p_fill++] = cur;
                    assert(p_fill == len);
                    bool r_imp = true, r_mod = false;
                    while (r_imp && !budget.stopped()) {
                        r_imp = false;
                        for (int i = 0; i < len - 1 && !r_imp; ++i) {
                            const int prev_i = (i == 0) ? 0 : ws.temp[i - 1];
                            const int ui = ws.temp[i];
                            const double d_pi_ui = distance_at(prev_i, ui);
                            for (int j = i + 1; j < len; ++j) {
                                if (!budget.tick()) {
                                    if (r_mod) { write_route(r, ws.temp.data(), len); refresh_route_meta(r, next_ls_tick()); }
                                    return any_move;
                                }
                                const int uj = ws.temp[j];
                                const int next_j = (j + 1 == len) ? 0 : ws.temp[j + 1];
                                const double delta = distance_at(prev_i, uj) + distance_at(ui, next_j)
                                                   - d_pi_ui - distance_at(uj, next_j);
                                if (delta < -1e-10) {
                                    std::reverse(ws.temp.begin() + i, ws.temp.begin() + j + 1);
                                    ++ws.local_moves;
                                    r_imp = r_mod = improved = any_move = true;
                                    break;
                                }
                            }
                        }
                        for (int i = 0; i < len && !r_imp && len >= 3; ++i) {
                            const int prev_i = (i == 0) ? 0 : ws.temp[i - 1];
                            const int u = ws.temp[i];
                            const int next_i = (i + 1 == len) ? 0 : ws.temp[i + 1];
                            const double rem_gain = distance_at(prev_i, u) + distance_at(u, next_i) - distance_at(prev_i, next_i);
                            for (int j = 0; j <= len; ++j) {
                                if (j == i || j == i + 1) continue;
                                if (!budget.tick()) {
                                    if (r_mod) { write_route(r, ws.temp.data(), len); refresh_route_meta(r, next_ls_tick()); }
                                    return any_move;
                                }
                                const int a = (j == 0) ? 0 : ws.temp[j - 1];
                                const int b = (j == len) ? 0 : ws.temp[j];
                                const double ins_cost = distance_at(a, u) + distance_at(u, b) - distance_at(a, b);
                                if (rem_gain - ins_cost > 1e-10) {
                                    if (i < j) {
                                        for (int p = i; p < j - 1; ++p) ws.temp[p] = ws.temp[p + 1];
                                        ws.temp[j - 1] = u;
                                    } else {
                                        for (int p = i; p > j; --p) ws.temp[p] = ws.temp[p - 1];
                                        ws.temp[j] = u;
                                    }
                                    ++ws.local_moves;
                                    r_imp = r_mod = improved = any_move = true;
                                    break;
                                }
                            }
                        }
                        for (int i = 0; i + 1 < len && !r_imp && len >= 4; ++i) {
                            const int prev_i = (i == 0) ? 0 : ws.temp[i - 1];
                            const int u1 = ws.temp[i], u2 = ws.temp[i + 1];
                            const int next_i = (i + 2 == len) ? 0 : ws.temp[i + 2];
                            const double rem_gain = distance_at(prev_i, u1) + distance_at(u2, next_i) - distance_at(prev_i, next_i);
                            for (int j = 0; j <= len; ++j) {
                                if (j >= i && j <= i + 2) continue;
                                if (!budget.tick()) {
                                    if (r_mod) { write_route(r, ws.temp.data(), len); refresh_route_meta(r, next_ls_tick()); }
                                    return any_move;
                                }
                                const int a = (j == 0) ? 0 : ws.temp[j - 1];
                                const int b = (j == len) ? 0 : ws.temp[j];
                                const double dab = distance_at(a, b);
                                const double ins_fwd = distance_at(a, u1) + distance_at(u2, b) - dab;
                                const double ins_rev = distance_at(a, u2) + distance_at(u1, b) - dab;
                                const bool rev = (ins_rev < ins_fwd);
                                const double best_ins = rev ? ins_rev : ins_fwd;
                                if (rem_gain - best_ins > 1e-10) {
                                    const int f1 = rev ? u2 : u1, f2 = rev ? u1 : u2;
                                    if (i < j) {
                                        for (int p = i; p < j - 2; ++p) ws.temp[p] = ws.temp[p + 2];
                                        ws.temp[j - 2] = f1;
                                        ws.temp[j - 1] = f2;
                                    } else {
                                        for (int p = i + 1; p > j + 1; --p) ws.temp[p] = ws.temp[p - 2];
                                        ws.temp[j] = f1;
                                        ws.temp[j + 1] = f2;
                                    }
                                    ++ws.local_moves;
                                    r_imp = r_mod = improved = any_move = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (r_mod) {
                        write_route(r, ws.temp.data(), len);
                        const std::uint32_t tk = next_ls_tick();
                        refresh_route_meta(r, tk);
                        ws.route_intra_tick[r] = tk;
                    } else {
                        ws.route_intra_tick[r] = ws.ls_tick;
                    }
                }

                // 2. Inter-route Relocate(1,0), Relocate(2,0), Vidal SWAP* (Top-3 + exact LB pruning), Swap(2,1), and 2-opt*
                for (int idx = 0; idx < n_ && !budget.stopped(); ++idx) {
                    const int u = ws.order[idx];
                    const int ru = ws.node_route[u];
                    if (ru < 0 || ws.r_len[ru] <= 0) continue;

                    const std::uint32_t u_tested = ws.node_tested_tick[u];
                    const bool ru_dirty = (ws.route_mod_tick[ru] > u_tested);
                    const int u_prev = ws.r_prev[u], u_next = ws.r_next[u];
                    const double u_rem_saving = distance_at(u_prev, u) + distance_at(u, u_next) - distance_at(u_prev, u_next);
                    const std::uint32_t u_stamp = next_ins_stamp(ws);

                    const std::int64_t load_up = ws.cum_load[u];
                    const std::int64_t load_us = ws.r_load[ru] - load_up;

                    const Neighbor* nbs = near_.data() + std::size_t(u) * k_;
                    bool moved = false;
                    for (int q = 0; q < k_ && !moved; ++q) {
                        const int v = nbs[q].node;
                        const int rv = ws.node_route[v];
                        if (rv < 0 || rv == ru) continue;
                        if (!ru_dirty && ws.route_mod_tick[rv] <= u_tested) continue;
                        if (!budget.tick()) return any_move;
                        const int v_prev = ws.r_prev[v], v_next = ws.r_next[v];
                        const std::int64_t old_lu = ws.r_load[ru], old_lv = ws.r_load[rv];

                        // 2a. Inter-route Relocate(1,0): O(1) splice of u into rv before or after v
                        {
                            const std::int64_t n_lu = old_lu - demands_[u];
                            const std::int64_t n_lv = old_lv + demands_[u];
                            if (n_lv <= max_load) {
                                const double ins_before = distance_at(v_prev, u) + distance_at(u, v) - distance_at(v_prev, v);
                                const double ins_after = distance_at(v, u) + distance_at(u, v_next) - distance_at(v, v_next);
                                const bool put_before = (ins_before <= ins_after);
                                const double best_ins = put_before ? ins_before : ins_after;
                                const double gain_rel = (u_rem_saving - best_ins) + pen_gain(old_lu, old_lv, n_lu, n_lv);
                                if (gain_rel > 1e-10) {
                                    if (observe) on_move(MoveKind::inter_relocate, false, gain_rel, u, v, ru, rv, ws);
                                    unlink_node(u);
                                    insert_after(rv, put_before ? v_prev : v, u);
                                    const std::uint32_t tk = next_ls_tick();
                                    refresh_route_meta(ru, tk);
                                    refresh_route_meta(rv, tk);
                                    if (observe) on_move(MoveKind::inter_relocate, true, gain_rel, u, v, ru, rv, ws);
                                    ++ws.local_moves;
                                    moved = improved = any_move = true;
                                    break;
                                }
                            }
                        }

                        // 2a'. Inter-route Relocate(2,0): O(1) splice of adjacent pair (u, u_next) into rv (fwd or rev)
                        if (u_next != 0) {
                            const int u2 = u_next;
                            const std::int64_t pair_dem = std::int64_t(demands_[u]) + demands_[u2];
                            const std::int64_t n_lu = old_lu - pair_dem;
                            const std::int64_t n_lv = old_lv + pair_dem;
                            if (n_lv <= max_load) {
                                const int u2_next = ws.r_next[u2];
                                const double rem2 = distance_at(u_prev, u) + distance_at(u2, u2_next) - distance_at(u_prev, u2_next);
                                const double dvp_v = distance_at(v_prev, v);
                                const double dv_vn = distance_at(v, v_next);
                                const double c_bf_fwd = distance_at(v_prev, u) + distance_at(u2, v) - dvp_v;
                                const double c_bf_rev = distance_at(v_prev, u2) + distance_at(u, v) - dvp_v;
                                const double c_af_fwd = distance_at(v, u) + distance_at(u2, v_next) - dv_vn;
                                const double c_af_rev = distance_at(v, u2) + distance_at(u, v_next) - dv_vn;
                                double best_ins = c_bf_fwd;
                                int best_mode = 0;
                                if (c_bf_rev < best_ins) { best_ins = c_bf_rev; best_mode = 1; }
                                if (c_af_fwd < best_ins) { best_ins = c_af_fwd; best_mode = 2; }
                                if (c_af_rev < best_ins) { best_ins = c_af_rev; best_mode = 3; }
                                const double gain_r2 = (rem2 - best_ins) + pen_gain(old_lu, old_lv, n_lu, n_lv);
                                if (gain_r2 > 1e-10) {
                                    if (observe) on_move(MoveKind::inter_relocate_pair, false, gain_r2, u, v, ru, rv, ws);
                                    unlink_node(u);
                                    unlink_node(u2);
                                    const int anchor = (best_mode < 2) ? v_prev : v;
                                    const bool rev = (best_mode & 1) != 0;
                                    const int f1 = rev ? u2 : u, f2 = rev ? u : u2;
                                    insert_after(rv, anchor, f1);
                                    insert_after(rv, f1, f2);
                                    const std::uint32_t tk = next_ls_tick();
                                    refresh_route_meta(ru, tk);
                                    refresh_route_meta(rv, tk);
                                    if (observe) on_move(MoveKind::inter_relocate_pair, true, gain_r2, u, v, ru, rv, ws);
                                    ++ws.local_moves;
                                    moved = improved = any_move = true;
                                    break;
                                }
                            }
                        }

                        // 2b. Inter-route SWAP* (Vidal 2022) with O(1) Top-3 cache & exact triangle-inequality LB pruning
                        {
                            const std::int64_t n_lu = old_lu - demands_[u] + demands_[v];
                            const std::int64_t n_lv = old_lv - demands_[v] + demands_[u];
                            if (n_lu <= max_load && n_lv <= max_load) {
                                const double v_rem_saving = distance_at(v_prev, v) + distance_at(v, v_next) - distance_at(v_prev, v_next);
                                double best_ins_v_in_ru = distance_at(u_prev, v) + distance_at(v, u_next) - distance_at(u_prev, u_next);
                                int best_after_v = u_prev;
                                double best_ins_u_in_rv = distance_at(v_prev, u) + distance_at(u, v_next) - distance_at(v_prev, v_next);
                                int best_after_u = v_prev;
                                const double pg = pen_gain(old_lu, old_lv, n_lu, n_lv);

                                if (config_.swap_star && !pair_search) {
                                    if (!compute_top3(u, rv, rv, u_stamp)) return any_move;
                                    lookup_top3_excluding(ws, rv, v, best_ins_u_in_rv, best_after_u);
                                    if ((u_rem_saving + v_rem_saving) - (lb_ins_v + best_ins_u_in_rv) + pg > 1e-10) {
                                        int a = 0, b = ws.r_head[ru];
                                        while (true) {
                                            if (a != u && b != u) {
                                                if (!budget.tick()) return any_move;
                                                const double c_ins = distance_at(a, v) + distance_at(v, b) - distance_at(a, b);
                                                if (c_ins < best_ins_v_in_ru) { best_ins_v_in_ru = c_ins; best_after_v = a; }
                                            }
                                            if (b == 0) break;
                                            a = b;
                                            b = ws.r_next[b];
                                        }
                                    }
                                }

                                const double net_gain = (u_rem_saving + v_rem_saving) - (best_ins_v_in_ru + best_ins_u_in_rv) + pg;
                                if (net_gain > 1e-10) {
                                    apply_swap(u, v, ru, rv, best_after_u, best_after_v, net_gain,
                                               pair_search ? MoveKind::inter_swap_11 : MoveKind::inter_swap_star);
                                    moved = improved = any_move = true;
                                    break;
                                }
                            }
                        }

                        // 2b'. Inter-route Swap(2,1): O(1) swap of adjacent pair (u, u_next) with v (fwd or rev)
                        if (u_next != 0) {
                            const int u2 = u_next;
                            const std::int64_t pair_dem = std::int64_t(demands_[u]) + demands_[u2];
                            const std::int64_t n_lu = old_lu - pair_dem + demands_[v];
                            const std::int64_t n_lv = old_lv - demands_[v] + pair_dem;
                            if (n_lu <= max_load && n_lv <= max_load) {
                                const int u2_next = ws.r_next[u2];
                                const double old_u = distance_at(u_prev, u) + distance_at(u2, u2_next);
                                const double new_u = distance_at(u_prev, v) + distance_at(v, u2_next);
                                const double old_v = distance_at(v_prev, v) + distance_at(v, v_next);
                                const double new_v_fwd = distance_at(v_prev, u) + distance_at(u2, v_next);
                                const double new_v_rev = distance_at(v_prev, u2) + distance_at(u, v_next);
                                const bool rev = (new_v_rev < new_v_fwd);
                                const double new_v = rev ? new_v_rev : new_v_fwd;
                                const double gain_s21 = (old_u - new_u) + (old_v - new_v) + pen_gain(old_lu, old_lv, n_lu, n_lv);
                                if (gain_s21 > 1e-10) {
                                    if (observe) on_move(MoveKind::inter_swap_21, false, gain_s21, u, v, ru, rv, ws);
                                    unlink_node(u);
                                    unlink_node(u2);
                                    unlink_node(v);
                                    insert_after(ru, u_prev, v);
                                    const int f1 = rev ? u2 : u, f2 = rev ? u : u2;
                                    insert_after(rv, v_prev, f1);
                                    insert_after(rv, f1, f2);
                                    const std::uint32_t tk = next_ls_tick();
                                    refresh_route_meta(ru, tk);
                                    refresh_route_meta(rv, tk);
                                    if (observe) on_move(MoveKind::inter_swap_21, true, gain_s21, u, v, ru, rv, ws);
                                    ++ws.local_moves;
                                    moved = improved = any_move = true;
                                    break;
                                }
                            }
                        }

                        // 2c. Inter-route 2-opt* (direct suffix exchange & inverted cross / route-merge) — O(1) via cum_load
                        {
                            const std::int64_t load_vp = ws.cum_load[v];
                            const std::int64_t load_vs = old_lv - load_vp;
                            const double rem_edges = distance_at(u, u_next) + distance_at(v, v_next);

                            int best_type = 0;
                            double best_2os = 1e-10;
                            if (u_next != 0 || v_next != 0) {
                                const std::int64_t n_lu = load_up + load_vs;
                                const std::int64_t n_lv = load_vp + load_us;
                                if (n_lu <= max_load && n_lv <= max_load) {
                                    const double g = rem_edges - (distance_at(u, v_next) + distance_at(v, u_next))
                                                   + pen_gain(old_lu, old_lv, n_lu, n_lv);
                                    if (g > best_2os) { best_2os = g; best_type = 1; }
                                }
                            }
                            {
                                const std::int64_t n_lu = load_up + load_vp;
                                const std::int64_t n_lv = load_us + load_vs;
                                if (n_lu <= max_load && n_lv <= max_load) {
                                    const double g = rem_edges - (distance_at(u, v) + distance_at(u_next, v_next))
                                                   + pen_gain(old_lu, old_lv, n_lu, n_lv);
                                    if (g > best_2os) { best_2os = g; best_type = 2; }
                                }
                            }
                            if (best_type != 0) {
                                if (observe) on_move(MoveKind::inter_two_opt_star, false, best_2os, u, v, ru, rv, ws);
                                int na = 0, nb = 0;
                                if (best_type == 1) {
                                    for (int w = ws.r_head[ru]; w != 0; w = ws.r_next[w]) { ws.aux_a[na++] = w; if (w == u) break; }
                                    for (int w = v_next; w != 0; w = ws.r_next[w]) ws.aux_a[na++] = w;
                                    for (int w = ws.r_head[rv]; w != 0; w = ws.r_next[w]) { ws.aux_b[nb++] = w; if (w == v) break; }
                                    for (int w = u_next; w != 0; w = ws.r_next[w]) ws.aux_b[nb++] = w;
                                } else {
                                    for (int w = ws.r_head[ru]; w != 0; w = ws.r_next[w]) { ws.aux_a[na++] = w; if (w == u) break; }
                                    for (int w = v; w != 0; w = ws.r_prev[w]) ws.aux_a[na++] = w;
                                    for (int w = ws.r_tail[ru]; w != 0 && w != u; w = ws.r_prev[w]) ws.aux_b[nb++] = w;
                                    for (int w = v_next; w != 0; w = ws.r_next[w]) ws.aux_b[nb++] = w;
                                }
                                write_route(ru, ws.aux_a.data(), na);
                                write_route(rv, ws.aux_b.data(), nb);
                                const std::uint32_t tk = next_ls_tick();
                                refresh_route_meta(ru, tk);
                                refresh_route_meta(rv, tk);
                                if (observe) on_move(MoveKind::inter_two_opt_star, true, best_2os, u, v, ru, rv, ws);
                                ++ws.two_opt_star_moves;
                                ++ws.local_moves;
                                moved = improved = any_move = true;
                                break;
                            }
                        }
                    }
                    if (!moved) ws.node_tested_tick[u] = ws.ls_tick;
                }

                // At a granular local optimum, search beyond the customer candidate lists.
                if (improved || !pair_search || budget.stopped()) continue;
                // A move late in this pass can improve an already visited pair.
                // Save the start tick so both modified routes remain dirty next time.
                pair_start = ws.ls_tick;
                auto sector = [&](int r) {
                    ws.r_angle[r] = centroid_angle(r);
                    double span = 0.0;
                    for (int w = ws.r_head[r]; w; w = ws.r_next[w])
                        span = std::max(span, angular_diff(ws.r_angle[r], angles_[w]));
                    ws.r_span[r] = span;
                };
                for (int r = 0; r < ws.num_routes; ++r)
                    if (ws.r_len[r] && ws.route_mod_tick[r] > last_pair_tick) sector(r);
                for (int ru = 0; ru < ws.num_routes; ++ru) {
                    if (!ws.r_len[ru]) continue;
                    for (int rv = ru + 1; rv < ws.num_routes; ++rv) {
                        if (!budget.tick()) return any_move;
                        if (ws.route_mod_tick[ru] <= last_pair_tick &&
                            ws.route_mod_tick[rv] <= last_pair_tick) continue;
                        if (!ws.r_len[rv] || angular_diff(ws.r_angle[ru], ws.r_angle[rv]) >
                            ws.r_span[ru] + ws.r_span[rv]) continue;

                        // Routes stay fixed for this stamp. Each customer has one target route.
                        const auto stamp = next_ins_stamp(ws);
                        const auto lu = ws.r_load[ru], lv = ws.r_load[rv];
                        double best = 1e-10;
                        int bu = 0, bv = 0, bau = 0, bav = 0;
                        for (int u = ws.r_head[ru]; u; u = ws.r_next[u]) {
                            const int up = ws.r_prev[u], un = ws.r_next[u];
                            const double rem_u = distance_at(up, u) + distance_at(u, un) - distance_at(up, un);
                            for (int v = ws.r_head[rv]; v; v = ws.r_next[v]) {
                                if (!budget.tick()) return any_move;
                                const auto nu = lu - demands_[u] + demands_[v];
                                const auto nv = lv - demands_[v] + demands_[u];
                                if (nu > max_load || nv > max_load) continue;
                                const int vp = ws.r_prev[v], vn = ws.r_next[v];
                                const double rem_v = distance_at(vp, v) + distance_at(v, vn) - distance_at(vp, vn);
                                const double saving = rem_u + rem_v + pen_gain(lu, lv, nu, nv);
                                int au = vp, av = up;
                                double ins_u = distance_at(vp, u) + distance_at(u, vn) - distance_at(vp, vn);
                                if (!compute_top3(u, rv, u, stamp)) return any_move;
                                lookup_top3_excluding(ws, u, v, ins_u, au);
                                if (saving - ins_u - lb_ins_v <= best) continue;
                                double ins_v = distance_at(up, v) + distance_at(v, un) - distance_at(up, un);
                                if (!compute_top3(v, ru, v, stamp)) return any_move;
                                lookup_top3_excluding(ws, v, u, ins_v, av);
                                const double gain = saving - ins_u - ins_v;
                                if (gain > best) {
                                    best = gain;
                                    bu = u; bv = v; bau = au; bav = av;
                                }
                            }
                        }
                        if (bu) {
                            apply_swap(bu, bv, ru, rv, bau, bav, best, MoveKind::inter_swap_star);
                            sector(rv); // rv can participate again later in this pass.
                            improved = any_move = true;
                            break;
                        }
                    }
                }
                last_pair_tick = pair_start;
            }
            return any_move;
        };

        // Phase 1: Strictly feasible local search (directly observable by audit_r2_cvrp)
        run_search(12, 0.0, 0, true);
        commit_best_from_routes();

        // Phase 2: Vidal HGS-style adaptive capacity-penalty exploration + repair (guarantees feasibility & monotonicity)
        if (config_.penalty_search && !budget.stopped() && ws.num_routes >= 2 && capacity_ > 1) {
            if (ws.penalty_cap <= 0.0) ws.penalty_cap = base_penalty_;
            const std::int64_t slack = std::max<std::int64_t>(1, Q / 3);
            const bool moved_pen = run_search(3, ws.penalty_cap, slack, false);
            if (moved_pen && !budget.stopped()) {
                std::int64_t exc = total_excess();
                if (exc > 0) {
                    const double mults[4] = {2.5, 8.0, 25.0, 100.0};
                    for (double m : mults) {
                        if (exc == 0 || budget.stopped()) break;
                        run_search(3, ws.penalty_cap * m, slack, false);
                        exc = total_excess();
                    }
                    if (exc == 0) {
                        ++ws.penalty_repairs;
                        ws.penalty_cap = std::min(25.0 * base_penalty_, ws.penalty_cap * 1.15);
                    } else {
                        ws.penalty_cap = std::min(25.0 * base_penalty_, ws.penalty_cap * 1.35);
                    }
                } else {
                    ws.penalty_cap = std::max(0.15 * base_penalty_, ws.penalty_cap * 0.88);
                }
                if (exc == 0 && !budget.stopped()) {
                    run_search(4, 0.0, 0, true);
                }
                commit_best_from_routes();
            }
        }
        cost = best_feasible_cost;
    }

    // Intra-route (2-opt, relocate) + O(1)-splice Inter-route (relocate, swap, SWAP* with Top-3 cache),
    // followed by centroid-angle route ordering and exact O(n) Split (guaranteed monotonic).
    void improve(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        auto noop = [](MoveKind, bool, double, int, int, int, int, Workspace const&) noexcept {};
        improve_observed(x, cost, ws, rng, budget, noop);
    }

    // Exact normalized broken-pairs distance over all 2*n incident route endpoints (including depot 0).
    // Symmetric, invariant to route ordering/reversal, in [0, 1], and == 0.0 iff decoded route multisets match.
    double distance(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws) const {
        validate_ws(ws, "Cvrp::distance incompatible Workspace");
        validate_genes(a, "Cvrp::distance genome a dimension mismatch");
        validate_genes(b, "Cvrp::distance genome b dimension mismatch");
        if (n_ < 1) return 0.0;
        decode_routes(a, ws);
        for (int u = 1; u <= n_; ++u) ws.edge_adj[u] = {0, 0};
        for (int r = 0; r < ws.num_routes; ++r) {
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) {
                const int u = ws.route_nodes[s + p];
                const int prev = (p == 0) ? 0 : ws.route_nodes[s + p - 1];
                const int next = (p + 1 == l) ? 0 : ws.route_nodes[s + p + 1];
                ws.edge_adj[u] = {prev, next};
            }
        }
        decode_routes(b, ws);
        int shared = 0;
        for (int r = 0; r < ws.num_routes; ++r) {
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) {
                const int u = ws.route_nodes[s + p];
                const int prev = (p == 0) ? 0 : ws.route_nodes[s + p - 1];
                const int next = (p + 1 == l) ? 0 : ws.route_nodes[s + p + 1];
                int a0 = ws.edge_adj[u][0], a1 = ws.edge_adj[u][1];
                int m = 0;
                if (prev == a0) { ++m; a0 = -1; } else if (prev == a1) { ++m; a1 = -1; }
                if (next == a0 || next == a1) ++m;
                shared += m;
            }
        }
        return double(2 * n_ - shared) / double(2 * n_);
    }
};

} // namespace problems
