#pragma once
#include "ga/core.hpp"
#include <array>
#include <cassert>
#include <cmath>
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
};

// Hybrid Genetic Search CVRP adapter (Vidal / Prins giant-tour paradigm):
// - Giant-tour permutation of customers 1..n (genome length n)
// - Exact O(n) monotonic-queue Split decoding into minimum-cost capacity-feasible routes
// - Route-preserving SREX / OX recombination + localized ruin/swap perturbation
// - Intra-route (2-opt, relocate) + Inter-route (relocate, swap, SWAP*) local search
// Zero heap allocations inside run().
class Cvrp {
    struct Neighbor { int node; double dist; };
    int n_; // number of customers (nodes 1..n_; node 0 is depot)
    int k_;
    int capacity_;
    CvrpConfig config_;
    std::vector<double> xs_, ys_, angles_;
    std::vector<int> demands_;
    std::vector<double> dist_; // (n_ + 1) x (n_ + 1)
    std::vector<Neighbor> near_; // n_ x k_ (for customers 1..n_, nearby customers in 1..n_)

public:
    struct Workspace {
        // O(n) Split DP buffers
        std::vector<std::int64_t> pref_q;
        std::vector<double> pref_d, dp_v, g_cache, r_angle;
        std::vector<int> dp_pred, deque_idx;
        // Explicit decoded route representation (max n routes, total nodes <= n)
        std::vector<int> route_nodes;
        std::vector<int> r_start, r_len, r_order;
        std::vector<std::int64_t> r_load;
        std::vector<int> node_route, node_pos;
        std::vector<int> temp, order;
        std::vector<std::uint32_t> seen;
        std::vector<std::array<int, 2>> edge_adj;
        int num_routes = 0;
        std::uint32_t stamp = 1;
        std::uint64_t split_calls = 0, local_moves = 0, swap_star_moves = 0;

        explicit Workspace(int n) :
            pref_q(n + 1, 0), pref_d(n + 2, 0.0), dp_v(n + 1, 0.0), g_cache(n + 1, 0.0), r_angle(n + 1, 0.0),
            dp_pred(n + 1, 0), deque_idx(n + 2, 0),
            route_nodes(std::max(1, n * 3), 0),
            r_start(n + 1, 0), r_len(n + 1, 0), r_order(n + 1, 0), r_load(n + 1, 0),
            node_route(n + 1, -1), node_pos(n + 1, -1),
            temp(n + 1, 0), order(n, 0), seen(n + 1, 0),
            edge_adj(n + 1, {-1, -1}) {}
    };

private:
    Workspace default_ws_;

    static int validate_args(std::size_t sz, int capacity, double depot_x, double depot_y) {
        if (sz < 1 || sz > 3000 || capacity < 1 || !std::isfinite(depot_x) || !std::isfinite(depot_y) ||
            std::abs(depot_x) > 1e100 || std::abs(depot_y) > 1e100)
            throw std::invalid_argument("invalid CVRP size, capacity or depot coordinates");
        return int(sz);
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.seen.begin(), ws.seen.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

    static std::uint64_t edge_zobrist(int u, int v) noexcept {
        if (u > v) std::swap(u, v);
        const std::uint64_t packed = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(u)) << 32)
                                   | static_cast<std::uint32_t>(v);
        return ga::mix64(packed ^ UINT64_C(0x27d4eb2f165667c5));
    }

public:
    Cvrp(double depot_x, double depot_y, std::vector<CvrpCustomer> const& customers,
         int capacity, bool integer_distances = false, CvrpConfig cfg = {}) :
        n_(validate_args(customers.size(), capacity, depot_x, depot_y)),
        k_(std::min(std::max(0, cfg.neighbours), std::max(0, n_ - 1))),
        capacity_(capacity),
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
    }

    Workspace make_workspace() const { return Workspace(std::max(1, n_)); }
    std::size_t size() const noexcept { return n_; }
    int capacity() const noexcept { return capacity_; }
    int demand(int u) const noexcept { return demands_[u]; }
    double distance_at(int a, int b) const noexcept { return dist_[std::size_t(a) * (n_ + 1) + b]; }

    bool valid(ga::ConstGenes x, Workspace& ws) const {
        if (x.size != std::size_t(n_)) return false;
        const std::uint32_t st = next_stamp(ws);
        for (int u : x) {
            if (u < 1 || u > n_ || ws.seen[u] == st) return false;
            ws.seen[u] = st;
        }
        return true;
    }
    bool valid(ga::ConstGenes x) { return valid(x, default_ws_); }

    // Exact O(n) Prins/Vidal Split decoder via monotonic double-ended queue.
    double split_cost(ga::ConstGenes x, Workspace& ws, bool record_pred = false) const noexcept {
        ++ws.split_calls;
        ws.pref_q[0] = 0;
        ws.pref_d[1] = 0.0;
        for (int i = 1; i <= n_; ++i) {
            const int u = x[i - 1];
            ws.pref_q[i] = ws.pref_q[i - 1] + demands_[u];
            if (i >= 2) ws.pref_d[i] = ws.pref_d[i - 1] + distance_at(x[i - 2], u);
        }
        ws.pref_d[n_ + 1] = 0.0;
        ws.dp_v[0] = 0.0;
        ws.g_cache[0] = distance_at(0, x[0]);

        int qh = 0, qt = 0;
        ws.deque_idx[qt++] = 0;

        for (int i = 1; i <= n_; ++i) {
            while (qh < qt && ws.pref_q[i] - ws.pref_q[ws.deque_idx[qh]] > capacity_) ++qh;
            assert(qh < qt);
            const int best_j = ws.deque_idx[qh];
            // Grouped addition avoids large pref_d cancellation errors.
            ws.dp_v[i] = ws.dp_v[best_j] + distance_at(0, x[best_j])
                       + (ws.pref_d[i] - ws.pref_d[best_j + 1]) + distance_at(x[i - 1], 0);
            if (record_pred) ws.dp_pred[i] = best_j;

            if (i < n_) {
                const double gi = ws.dp_v[i] + distance_at(0, x[i]) - ws.pref_d[i + 1];
                ws.g_cache[i] = gi;
                while (qh < qt && ws.g_cache[ws.deque_idx[qt - 1]] >= gi) --qt;
                ws.deque_idx[qt++] = i;
            }
        }
        return ws.dp_v[n_];
    }

    // Materialize explicit routes into ws from dp_pred after split_cost(..., true).
    double decode_routes(ga::ConstGenes x, Workspace& ws) const noexcept {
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

    double evaluate(ga::ConstGenes x, Workspace& ws) const noexcept { return split_cost(x, ws, false); }
    double evaluate(ga::ConstGenes x) noexcept { return split_cost(x, default_ws_, false); }

    std::uint64_t hash(ga::ConstGenes x, Workspace& ws) const noexcept {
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
    std::uint64_t hash(ga::ConstGenes x) noexcept { return hash(x, default_ws_); }

    // Sweep + randomized nearest-neighbor initialization around depot.
    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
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

    // Route-preserving crossover (RBX/SREX style) alternating with Giant-Tour OX.
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget&) const {
        if (n_ < 3) { ga::copy(a, out); return; }
        const std::uint32_t st = next_stamp(ws);
        int out_p = 0;

        if ((rng.next() & 1) == 0) {
            decode_routes(a, ws);
            const int R = ws.num_routes;
            if (R >= 2) {
                for (int r = 0; r < R; ++r) ws.r_order[r] = r;
                rng.shuffle(ws.r_order.data(), std::size_t(R));
                const int keep = 1 + int(rng.index(std::max(1, R - 1)));
                for (int k = 0; k < keep; ++k) {
                    const int r = ws.r_order[k];
                    const int s = ws.r_start[r], len = ws.r_len[r];
                    for (int t = 0; t < len; ++t) {
                        const int u = ws.route_nodes[s + t];
                        out[out_p++] = u;
                        ws.seen[u] = st;
                    }
                }
                for (int i = 0; i < n_; ++i) {
                    const int u = b[i];
                    if (ws.seen[u] != st) { out[out_p++] = u; ws.seen[u] = st; }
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

    // Intra-route (2-opt, relocate) + Inter-route (relocate, swap, SWAP*) local search followed by exact O(n) Split.
    void improve(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        if (n_ < 2) return;
        decode_routes(ga::readonly(x), ws);

        // Unpack routes into fixed-stride working slots inside route_nodes? Use compact mutable segments:
        // Since total nodes == n_, keep flat array and helper lambdas for route node access and local edits.
        auto node_at = [&](int r, int pos) noexcept -> int {
            return (pos < 0 || pos >= ws.r_len[r]) ? 0 : ws.route_nodes[ws.r_start[r] + pos];
        };

        auto rebuild_lookup = [&]() noexcept {
            for (int r = 0; r < ws.num_routes; ++r) {
                const int st = ws.r_start[r], len = ws.r_len[r];
                for (int p = 0; p < len; ++p) {
                    const int u = ws.route_nodes[st + p];
                    ws.node_route[u] = r;
                    ws.node_pos[u] = p;
                }
            }
        };

        for (int i = 0; i < n_; ++i) ws.order[i] = i + 1;

        bool improved = true;
        int passes = 0;
        while (improved && passes < 12 && !budget.stopped()) {
            improved = false;
            ++passes;
            rng.shuffle(ws.order.data(), std::size_t(n_));

            // 1. Intra-route 2-opt & intra-route 1-node relocation
            for (int r = 0; r < ws.num_routes && !budget.stopped(); ++r) {
                const int st = ws.r_start[r];
                const int len = ws.r_len[r];
                if (len < 2) continue;
                bool r_imp = true;
                while (r_imp && !budget.stopped()) {
                    r_imp = false;
                    for (int i = 0; i < len - 1 && !r_imp; ++i) {
                        const int prev_i = (i == 0) ? 0 : ws.route_nodes[st + i - 1];
                        const int ui = ws.route_nodes[st + i];
                        const double d_pi_ui = distance_at(prev_i, ui);
                        for (int j = i + 1; j < len; ++j) {
                            if (!budget.tick()) goto finish_cvrp;
                            const int uj = ws.route_nodes[st + j];
                            const int next_j = (j + 1 == len) ? 0 : ws.route_nodes[st + j + 1];
                            const double delta = distance_at(prev_i, uj) + distance_at(ui, next_j)
                                               - d_pi_ui - distance_at(uj, next_j);
                            if (delta < -1e-10) {
                                std::reverse(ws.route_nodes.begin() + st + i, ws.route_nodes.begin() + st + j + 1);
                                ++ws.local_moves;
                                r_imp = improved = true;
                                break;
                            }
                        }
                    }
                    for (int i = 0; i < len && !r_imp && len >= 3; ++i) {
                        const int prev_i = (i == 0) ? 0 : ws.route_nodes[st + i - 1];
                        const int u = ws.route_nodes[st + i];
                        const int next_i = (i + 1 == len) ? 0 : ws.route_nodes[st + i + 1];
                        const double rem_gain = distance_at(prev_i, u) + distance_at(u, next_i) - distance_at(prev_i, next_i);
                        for (int j = 0; j <= len; ++j) {
                            if (j == i || j == i + 1) continue;
                            if (!budget.tick()) goto finish_cvrp;
                            const int a = (j == 0) ? 0 : ws.route_nodes[st + j - 1];
                            const int b = (j == len) ? 0 : ws.route_nodes[st + j];
                            const double ins_cost = distance_at(a, u) + distance_at(u, b) - distance_at(a, b);
                            if (rem_gain - ins_cost > 1e-10) {
                                if (i < j) {
                                    for (int p = i; p < j - 1; ++p) ws.route_nodes[st + p] = ws.route_nodes[st + p + 1];
                                    ws.route_nodes[st + j - 1] = u;
                                } else {
                                    for (int p = i; p > j; --p) ws.route_nodes[st + p] = ws.route_nodes[st + p - 1];
                                    ws.route_nodes[st + j] = u;
                                }
                                ++ws.local_moves;
                                r_imp = improved = true;
                                break;
                            }
                        }
                    }
                }
            }
            rebuild_lookup();

            // 2. Inter-route Relocate(1,0), Swap(1,1) & Vidal SWAP* over nearest neighbors
            for (int idx = 0; idx < n_ && !budget.stopped(); ++idx) {
                const int u = ws.order[idx];
                const int ru = ws.node_route[u];
                const int pu = ws.node_pos[u];
                if (ru < 0 || ws.r_len[ru] <= 0) continue;

                const int u_prev = node_at(ru, pu - 1), u_next = node_at(ru, pu + 1);
                const double u_rem_saving = distance_at(u_prev, u) + distance_at(u, u_next) - distance_at(u_prev, u_next);

                const Neighbor* nbs = near_.data() + std::size_t(u) * k_;
                bool moved = false;
                for (int q = 0; q < k_ && !moved; ++q) {
                    const int v = nbs[q].node;
                    const int rv = ws.node_route[v];
                    if (rv < 0 || rv == ru) continue;
                    if (!budget.tick()) break;
                    const int pv = ws.node_pos[v];
                    const int v_prev = node_at(rv, pv - 1), v_next = node_at(rv, pv + 1);

                    // 2a. Inter-route Relocate: move u into rv adjacent to v (before or after v)
                    if (ws.r_load[rv] + std::int64_t(demands_[u]) <= std::int64_t(capacity_)) {
                        const double ins_before = distance_at(v_prev, u) + distance_at(u, v) - distance_at(v_prev, v);
                        const double ins_after = distance_at(v, u) + distance_at(u, v_next) - distance_at(v, v_next);
                        const bool put_before = (ins_before <= ins_after);
                        const double best_ins = put_before ? ins_before : ins_after;
                        if (u_rem_saving - best_ins > 1e-10) {
                            // Repack route_nodes cleanly in O(n) via ws.temp
                            const int target_pos = put_before ? pv : (pv + 1);
                            int out_off = 0;
                            for (int r = 0; r < ws.num_routes; ++r) {
                                const int s = ws.r_start[r], l = ws.r_len[r];
                                const int new_s = out_off;
                                if (r == ru) {
                                    for (int p = 0; p < l; ++p) if (p != pu) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    ws.r_len[r] = l - 1;
                                    ws.r_load[r] -= demands_[u];
                                } else if (r == rv) {
                                    for (int p = 0; p < target_pos; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    ws.temp[out_off++] = u;
                                    for (int p = target_pos; p < l; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    ws.r_len[r] = l + 1;
                                    ws.r_load[r] += demands_[u];
                                } else {
                                    for (int p = 0; p < l; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                }
                                ws.r_start[r] = new_s;
                            }
                            std::copy(ws.temp.begin(), ws.temp.begin() + n_, ws.route_nodes.begin());
                            rebuild_lookup();
                            ++ws.local_moves;
                            moved = improved = true;
                            break;
                        }
                    }

                    // 2b. Inter-route SWAP* (Vidal 2022): exchange u in ru and v in rv into their BEST positions!
                    if (ws.r_load[ru] - std::int64_t(demands_[u]) + std::int64_t(demands_[v]) <= std::int64_t(capacity_) &&
                        ws.r_load[rv] - std::int64_t(demands_[v]) + std::int64_t(demands_[u]) <= std::int64_t(capacity_)) {
                        const double v_rem_saving = distance_at(v_prev, v) + distance_at(v, v_next) - distance_at(v_prev, v_next);
                        const double inplace_cost_u = distance_at(v_prev, u) + distance_at(u, v_next) - distance_at(v_prev, v_next);
                        const double inplace_cost_v = distance_at(u_prev, v) + distance_at(v, u_next) - distance_at(u_prev, u_next);

                        double best_ins_v_in_ru = inplace_cost_v;
                        int best_pos_v = pu;
                        double best_ins_u_in_rv = inplace_cost_u;
                        int best_pos_u = pv;

                        if (config_.swap_star) {
                            const int lu = ws.r_len[ru];
                            for (int p = 0, slot = 0; p <= lu; ++p) {
                                if (p == pu || p == pu + 1) continue;
                                if (!budget.tick()) goto finish_cvrp;
                                slot = (p < pu) ? p : (p - 1);
                                const int a = (p == 0) ? 0 : ws.route_nodes[ws.r_start[ru] + p - 1];
                                const int b = (p == lu) ? 0 : ws.route_nodes[ws.r_start[ru] + p];
                                const double c_ins = distance_at(a, v) + distance_at(v, b) - distance_at(a, b);
                                if (c_ins < best_ins_v_in_ru) { best_ins_v_in_ru = c_ins; best_pos_v = slot; }
                            }
                            const int lv = ws.r_len[rv];
                            for (int p = 0, slot = 0; p <= lv; ++p) {
                                if (p == pv || p == pv + 1) continue;
                                if (!budget.tick()) goto finish_cvrp;
                                slot = (p < pv) ? p : (p - 1);
                                const int a = (p == 0) ? 0 : ws.route_nodes[ws.r_start[rv] + p - 1];
                                const int b = (p == lv) ? 0 : ws.route_nodes[ws.r_start[rv] + p];
                                const double c_ins = distance_at(a, u) + distance_at(u, b) - distance_at(a, b);
                                if (c_ins < best_ins_u_in_rv) { best_ins_u_in_rv = c_ins; best_pos_u = slot; }
                            }
                        }

                        const double net_gain = (u_rem_saving + v_rem_saving) - (best_ins_v_in_ru + best_ins_u_in_rv);
                        if (net_gain > 1e-10) {
                            if (best_pos_v == pu && best_pos_u == pv) {
                                ws.route_nodes[ws.r_start[ru] + pu] = v;
                                ws.route_nodes[ws.r_start[rv] + pv] = u;
                            } else {
                                auto rewrite_route = [&](int r, int old_pos, int new_pos, int new_node) noexcept {
                                    const int s = ws.r_start[r], l = ws.r_len[r];
                                    int k = 0;
                                    for (int p = 0; p < l; ++p) if (p != old_pos) ws.temp[k++] = ws.route_nodes[s + p];
                                    for (int p = 0; p < new_pos; ++p) ws.route_nodes[s + p] = ws.temp[p];
                                    ws.route_nodes[s + new_pos] = new_node;
                                    for (int p = new_pos; p < l - 1; ++p) ws.route_nodes[s + p + 1] = ws.temp[p];
                                };
                                rewrite_route(ru, pu, best_pos_v, v);
                                rewrite_route(rv, pv, best_pos_u, u);
                                ++ws.swap_star_moves;
                            }
                            ws.r_load[ru] += std::int64_t(demands_[v]) - std::int64_t(demands_[u]);
                            ws.r_load[rv] += std::int64_t(demands_[u]) - std::int64_t(demands_[v]);
                            rebuild_lookup();
                            ++ws.local_moves;
                            moved = improved = true;
                            break;
                        }
                    }
                }
            }
        }

finish_cvrp:
        // Precompute route centroid angles once in O(n), then sort active routes cleanly.
        int active_r = 0;
        for (int r = 0; r < ws.num_routes; ++r) {
            if (ws.r_len[r] <= 0) continue;
            double dx_sum = 0.0, dy_sum = 0.0;
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) {
                const int u = ws.route_nodes[s + p];
                dx_sum += (xs_[u] - xs_[0]) / double(l);
                dy_sum += (ys_[u] - ys_[0]) / double(l);
            }
            ws.r_angle[r] = std::atan2(dy_sum, dx_sum);
            ws.r_order[active_r++] = r;
        }
        std::sort(ws.r_order.begin(), ws.r_order.begin() + active_r, [&](int ra, int rb) {
            return ws.r_angle[ra] == ws.r_angle[rb] ? ra < rb : ws.r_angle[ra] < ws.r_angle[rb];
        });
        int pos = 0;
        for (int k = 0; k < active_r; ++k) {
            const int r = ws.r_order[k];
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) x[pos++] = ws.route_nodes[s + p];
        }
        assert(pos == n_);
        cost = split_cost(ga::readonly(x), ws, false);
    }

    // Exact normalized broken-pairs distance over all 2*n incident route endpoints (including depot 0).
    // Symmetric, invariant to route ordering/reversal, in [0, 1], and == 0.0 iff route multisets match exactly.
    double distance(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws) const noexcept {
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
