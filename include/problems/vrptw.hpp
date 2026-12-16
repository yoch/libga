#pragma once
#include "ga/core.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace problems {

struct VrptwNode {
    double x, y;
    int demand;
    double ready, due, service;
};

struct VrptwConfig {
    int neighbours = 20;
    double tw_penalty = 500.0;   // Penalty per unit of time-warp violation (enforces 0 TW when feasible)
    double cap_penalty = 500.0;
    bool local_search = true;
    bool srex_crossover = true;
    double mutation = 0.25;
};

// Capacitated Vehicle Routing Problem with Time Windows (VRPTW, Solomon format):
// - Model contract: hard vehicle capacity (`load <= capacity`) + penalized time-warp
//   (`dist + tw_penalty * tw`); Split DP is exact over all 2^(n-1) capacity-feasible partitions
//   for this penalized objective (a finite tw_penalty does not forbid infeasible-TW partitions when
//   cheaper than splitting; feasibility is reported explicitly).
// - Associative O(1) Time-Warp Segment Monoid (Vidal et al., Operations Research 2013) with 64-bit loads
//   and separate depot_start / depot_end (exact even when depot.service > 0 and depot.ready > 0).
// - Bounded numeric domain (|coords|, |ready|, |due|, service, penalties <= 1e100) with internal time-origin
//   normalization anchored at depot.ready (t0 = depot.ready) and cancellation-safe monoid concatenation.
//   Note: exact binary64 feasibility requires relative window span around depot.ready to remain
//   representable alongside travel/service durations; simulate_route_dd() provides an independent 106-bit
//   double-double forward verifier.
// - True O(1) inter-route Relocate(1,0), Swap(1,1) and 2-opt* via per-route cached prefix/suffix monoid tables.
// - Genuine Selective Route Exchange (SREX by angular sector) alternating with OX + directed-arc route-set distance.
// Zero heap allocations inside run(); const-safe with Workspace for concurrent multi-thread sharing.
class Vrptw {
public:
    struct Segment {
        int first = 0, last = 0;
        std::int64_t load = 0;
        double dist = 0.0, dur = 0.0, tw = 0.0, E = 0.0, L = 0.0;
    };

    enum class MoveKind { intra_relocate = 0, inter_relocate = 1, inter_swap = 2, inter_2opt_star = 3 };

    struct DoubleDouble {
        double hi = 0.0, lo = 0.0;
        static DoubleDouble two_sum(double a, double b) noexcept {
            const double s = a + b;
            const double bb = s - a;
            const double e = (a - (s - bb)) + (b - bb);
            return {s, e};
        }
        static DoubleDouble add(DoubleDouble a, double b) noexcept {
            DoubleDouble t = two_sum(a.hi, b);
            t.lo += a.lo;
            return two_sum(t.hi, t.lo);
        }
        static DoubleDouble add(DoubleDouble a, DoubleDouble b) noexcept {
            DoubleDouble s = two_sum(a.hi, b.hi);
            DoubleDouble t = two_sum(a.lo, b.lo);
            s.lo += t.hi;
            s = two_sum(s.hi, s.lo);
            s.lo += t.lo;
            return two_sum(s.hi, s.lo);
        }
        static DoubleDouble sub(DoubleDouble a, DoubleDouble b) noexcept {
            return add(a, DoubleDouble{-b.hi, -b.lo});
        }
        static bool less(DoubleDouble a, DoubleDouble b) noexcept {
            return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
        }
        static bool greater(DoubleDouble a, DoubleDouble b) noexcept {
            return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
        }
        double to_double() const noexcept { return hi + lo; }
    };

private:
    struct Neighbor { int node; double dist; };
    int n_; // number of customers (1..n_; 0 is depot)
    int k_;
    int capacity_;
    VrptwConfig config_;
    double time_origin_ = 0.0;
    std::uint64_t instance_id_ = 0;
    std::vector<VrptwNode> nodes_; // size n_ + 1 (index 0 = depot, original user coordinates/windows)

    static std::uint64_t next_instance_id() noexcept {
        static std::atomic<std::uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }
    std::vector<double> rel_ready_, rel_due_; // time-origin normalized windows [ready - t0, due - t0]
    std::vector<double> dist_;     // (n_ + 1) x (n_ + 1)
    std::vector<Neighbor> near_;   // (n_ + 1) x k_

public:
    struct Workspace {
        std::vector<double> dp_v;
        std::vector<int> dp_pred;
        std::vector<int> route_nodes, r_start, r_len, r_order, r_seg_off;
        std::vector<double> r_angle;
        // Per-route flat prefix/suffix Segment tables (size 2*n + 2) for strict O(1) inter-route move evaluation!
        std::vector<Segment> r_seg, all_pref, all_suff, all_pref_tmp, all_suff_tmp, pref_tmp, suff_tmp;
        // SREX secondary parent snapshot
        std::vector<int> srex_nodes, srex_start, srex_len, srex_ord;
        std::vector<double> srex_angle;
        std::vector<int> node_route, node_pos, temp, order, split_chain;
        std::vector<std::uint32_t> seen;
        std::vector<int> pred_a, succ_a;
        int problem_n = 0;
        int num_routes = 0;
        std::uint32_t stamp = 1;
        // Content-verified 4-way set-associative Split cache (zero heap allocations in hot loop).
        // Bound deterministically to each Vrptw instance via unique monotonic instance_id_ (never a
        // probabilistic hash) and keyed by exact full giant-tour equality.
        static constexpr int CACHE_WAYS = 4;
        struct SplitCacheSlot {
            std::uint64_t tour_hash = 0;
            std::uint64_t route_hash = 0;
            std::uint64_t lru_stamp = 0;
            double cost = 0.0;
            int num_routes = 0;
            bool valid = false;
        };
        bool cache_enabled = true;
        int cache_sets = 0;
        std::vector<SplitCacheSlot> split_cache;
        std::vector<int> cache_keys;     // [CACHE_WAYS * cache_sets * n] exact giant tour keys
        std::vector<int> cache_r_starts; // [CACHE_WAYS * cache_sets * (n + 1)] route start boundaries (ends with n)
        std::uint64_t cache_owner_id = 0;
        std::uint64_t cache_clock = 0;
        std::uint64_t split_calls = 0, split_cache_hits = 0, local_moves = 0;

        void invalidate_cache() noexcept {
            for (auto& sl : split_cache) sl.valid = false;
            cache_owner_id = 0;
        }

        explicit Workspace(int n) :
            dp_v((n >= 1 ? n : throw std::invalid_argument("Vrptw::Workspace requires n >= 1")) + 1, 0.0),
            dp_pred(n + 1, 0),
            route_nodes(std::max(1, n * 2), 0),
            r_start(n + 1, 0), r_len(n + 1, 0), r_order(n + 1, 0), r_seg_off(n + 1, 0), r_angle(n + 1, 0.0),
            r_seg(n + 1), all_pref(2 * n + 3), all_suff(2 * n + 3),
            all_pref_tmp(2 * n + 3), all_suff_tmp(2 * n + 3), pref_tmp(n + 3), suff_tmp(n + 3),
            srex_nodes(std::max(1, n), 0), srex_start(n + 1, 0), srex_len(n + 1, 0), srex_ord(n + 1, 0), srex_angle(n + 1, 0.0),
            node_route(n + 1, -1), node_pos(n + 1, -1), temp(n + 1, 0), order(n, 0), split_chain(n + 1, 0), seen(n + 1, 0),
            pred_a(n + 1, 0), succ_a(n + 1, 0),
            problem_n(n),
            cache_sets(n <= 512 ? 32 : 8),
            split_cache(std::size_t(cache_sets) * CACHE_WAYS),
            cache_keys(std::size_t(cache_sets) * CACHE_WAYS * std::size_t(std::max(1, n)), 0),
            cache_r_starts(std::size_t(cache_sets) * CACHE_WAYS * std::size_t(n + 1), 0) {}
    };

private:
    Workspace default_ws_;

    static constexpr double MAX_DOMAIN_VAL = 1.0e100;

    static int validate_args(std::size_t sz, int capacity, VrptwNode const& depot, VrptwConfig const& cfg) {
        if (sz < 1 || sz > 2000 || capacity < 1 ||
            !std::isfinite(depot.x) || !std::isfinite(depot.y) ||
            std::abs(depot.x) > MAX_DOMAIN_VAL || std::abs(depot.y) > MAX_DOMAIN_VAL ||
            !std::isfinite(depot.ready) || !std::isfinite(depot.due) || !std::isfinite(depot.service) ||
            std::abs(depot.ready) > MAX_DOMAIN_VAL || std::abs(depot.due) > MAX_DOMAIN_VAL ||
            depot.due < depot.ready || depot.service < 0.0 || depot.service > MAX_DOMAIN_VAL ||
            !std::isfinite(cfg.tw_penalty) || cfg.tw_penalty < 0.0 || cfg.tw_penalty > MAX_DOMAIN_VAL ||
            !std::isfinite(cfg.cap_penalty) || cfg.cap_penalty < 0.0 || cfg.cap_penalty > MAX_DOMAIN_VAL ||
            !std::isfinite(cfg.mutation) || cfg.mutation < 0.0 || cfg.mutation > 1.0)
            throw std::invalid_argument("invalid VRPTW depot, dimensions, numeric domain or configuration");
        return int(sz);
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.seen.begin(), ws.seen.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

    static std::uint64_t directed_edge_zobrist(int u, int v) noexcept {
        const std::uint64_t packed = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(u)) << 32)
                                   | static_cast<std::uint32_t>(v);
        return ga::mix64(packed ^ UINT64_C(0x94d049bb133111eb));
    }

    static std::uint64_t giant_tour_hash(ga::ConstGenes x) noexcept {
        std::uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
        for (std::size_t i = 0; i < x.size; ++i) {
            const std::uint64_t packed = (static_cast<std::uint64_t>(i) << 32)
                                       | static_cast<std::uint32_t>(x[i]);
            h ^= ga::mix64(packed);
        }
        return h ? h : 1;
    }

    void validate_ws(Workspace const& ws, const char* ctx) const {
        if (ws.problem_n != n_ ||
            ws.dp_v.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.dp_pred.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.split_chain.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.seen.size() != static_cast<std::size_t>(n_ + 1) ||
            ws.cache_sets <= 0 || (ws.cache_sets & (ws.cache_sets - 1)) != 0 ||
            ws.split_cache.size() != static_cast<std::size_t>(ws.cache_sets) * Workspace::CACHE_WAYS ||
            ws.cache_keys.size() != ws.split_cache.size() * static_cast<std::size_t>(n_) ||
            ws.cache_r_starts.size() != ws.split_cache.size() * static_cast<std::size_t>(n_ + 1))
            throw std::invalid_argument(ctx);
    }

    void validate_genes(ga::ConstGenes x, const char* ctx) const {
        if (x.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument(ctx);
    }

    // Looks up or computes exact Split decomposition for giant tour x in ws's content-verified cache.
    // Preconditions: x.size == n_ and ws belongs to a dimension-n_ Vrptw (validated via validate_ws/validate_genes);
    // x must not alias ws.cache_keys (aliasing ws.temp, ws.order, or ws.route_nodes is safe because predecessor
    // reconstruction uses dedicated ws.split_chain).
    // Returns slot index >= 0 on valid finite Split, or -1 if Split cost is non-finite or chain invalid
    // (invalid results are never cached). Zero heap allocations on valid inputs.
    int lookup_or_split(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Vrptw incompatible Workspace");
        validate_genes(x, "Vrptw genome dimension mismatch");
        if (ws.cache_owner_id != instance_id_) {
            ws.invalidate_cache();
            ws.cache_owner_id = instance_id_;
        }
        const std::size_t n_sz = static_cast<std::size_t>(n_);
        const std::uint64_t th = giant_tour_hash(x);
        const int set_idx = int(th & std::uint64_t(ws.cache_sets - 1));
        const int base_slot = set_idx * Workspace::CACHE_WAYS;

        if (ws.cache_enabled) {
            for (int w = 0; w < Workspace::CACHE_WAYS; ++w) {
                const int s = base_slot + w;
                auto& slot = ws.split_cache[std::size_t(s)];
                if (slot.valid && slot.tour_hash == th) {
                    const int* kptr = ws.cache_keys.data() + std::size_t(s) * n_sz;
                    if (std::equal(x.begin(), x.end(), kptr)) {
                        ++ws.split_cache_hits;
                        slot.lru_stamp = ++ws.cache_clock;
                        return s;
                    }
                }
            }
        }

        const double cost = split_cost(x, ws, true);
        if (!std::isfinite(cost)) return -1;
        int r_cnt = 0, cur = n_;
        while (cur > 0) {
            const int prev = ws.dp_pred[cur];
            if (prev < 0 || prev >= cur || r_cnt >= n_) return -1;
            ws.split_chain[r_cnt++] = prev;
            cur = prev;
        }

        int victim = 0;
        if (ws.cache_enabled) {
            victim = base_slot;
            for (int w = 0; w < Workspace::CACHE_WAYS; ++w) {
                const int s = base_slot + w;
                if (!ws.split_cache[std::size_t(s)].valid) { victim = s; break; }
                if (ws.split_cache[std::size_t(s)].lru_stamp < ws.split_cache[std::size_t(victim)].lru_stamp)
                    victim = s;
            }
        }

        int* kptr = ws.cache_keys.data() + std::size_t(victim) * n_sz;
        std::copy(x.begin(), x.end(), kptr);
        int* rptr = ws.cache_r_starts.data() + std::size_t(victim) * std::size_t(n_ + 1);
        std::uint64_t rh = 0;
        for (int r = 0; r < r_cnt; ++r) {
            const int s_i = ws.split_chain[r_cnt - 1 - r];
            const int e_i = (r + 1 < r_cnt) ? ws.split_chain[r_cnt - 2 - r] : n_;
            rptr[r] = s_i;
            int prev_u = 0;
            for (int p = s_i; p < e_i; ++p) {
                const int u = x[p];
                rh ^= directed_edge_zobrist(prev_u, u);
                prev_u = u;
            }
            rh ^= directed_edge_zobrist(prev_u, 0);
        }
        rptr[r_cnt] = n_;

        auto& slot = ws.split_cache[std::size_t(victim)];
        slot.tour_hash = th;
        slot.route_hash = rh ? rh : 1;
        slot.lru_stamp = ws.cache_enabled ? ++ws.cache_clock : 0;
        slot.cost = cost;
        slot.num_routes = r_cnt;
        slot.valid = ws.cache_enabled;
        return victim;
    }

    double route_centroid_angle(int const* nodes, int len) const noexcept {
        if (len <= 0) return 0.0;
        double dx_sum = 0.0, dy_sum = 0.0;
        for (int p = 0; p < len; ++p) {
            const int u = nodes[p];
            dx_sum += (nodes_[u].x - nodes_[0].x) / double(len);
            dy_sum += (nodes_[u].y - nodes_[0].y) / double(len);
        }
        return std::atan2(dy_sum, dx_sum);
    }

    static double angular_diff(double a, double b) noexcept {
        double d = std::abs(a - b);
        if (d > 3.14159265358979323846) d = 6.28318530717958647692 - d;
        return d;
    }

public:
    Vrptw(VrptwNode const& depot, std::vector<VrptwNode> const& customers,
          int capacity, bool integer_distances = false, VrptwConfig cfg = {}) :
        n_(validate_args(customers.size(), capacity, depot, cfg)),
        k_(std::min(std::max(0, cfg.neighbours), std::max(0, n_ - 1))),
        capacity_(capacity),
        config_(cfg),
        nodes_(n_ + 1),
        rel_ready_(n_ + 1, 0.0),
        rel_due_(n_ + 1, 0.0),
        dist_(std::size_t(n_ + 1) * (n_ + 1), 0.0),
        near_(std::size_t(n_ + 1) * k_),
        default_ws_(n_) {
        nodes_[0] = depot;
        nodes_[0].demand = 0;
        for (int i = 0; i < n_; ++i) {
            const auto& c = customers[i];
            if (!std::isfinite(c.x) || !std::isfinite(c.y) ||
                std::abs(c.x) > MAX_DOMAIN_VAL || std::abs(c.y) > MAX_DOMAIN_VAL ||
                c.demand < 0 || c.demand > capacity_ ||
                !std::isfinite(c.ready) || !std::isfinite(c.due) || !std::isfinite(c.service) ||
                std::abs(c.ready) > MAX_DOMAIN_VAL || std::abs(c.due) > MAX_DOMAIN_VAL ||
                c.due < c.ready || c.service < 0.0 || c.service > MAX_DOMAIN_VAL)
                throw std::invalid_argument("invalid VRPTW customer attributes or numeric domain");
            nodes_[i + 1] = c;
        }
        const int V = n_ + 1;
        // Shift time origin to depot.ready ONLY when shifting genuinely shrinks the maximum window magnitude
        // (preserves exact uniform shift invariance 0..1e100 while never inflating small dates against an outlier -1e100).
        double raw_max = 0.0, shift_max = 0.0;
        for (int u = 0; u < V; ++u) {
            raw_max = std::max(raw_max, std::max(std::abs(nodes_[u].ready), std::abs(nodes_[u].due)));
            shift_max = std::max(shift_max, std::max(std::abs(nodes_[u].ready - depot.ready),
                                                     std::abs(nodes_[u].due - depot.ready)));
        }
        time_origin_ = (shift_max < 0.5 * raw_max) ? depot.ready : 0.0;
        for (int u = 0; u < V; ++u) {
            rel_ready_[u] = nodes_[u].ready - time_origin_;
            rel_due_[u] = nodes_[u].due - time_origin_;
            if (!std::isfinite(rel_ready_[u]) || !std::isfinite(rel_due_[u]) || rel_due_[u] < rel_ready_[u])
                throw std::invalid_argument("invalid VRPTW normalized time window");
        }
        for (int i = 0; i < V; ++i) for (int j = i + 1; j < V; ++j) {
            const double d = std::hypot(nodes_[i].x - nodes_[j].x, nodes_[i].y - nodes_[j].y);
            if (!std::isfinite(d)) throw std::invalid_argument("overflowing VRPTW distance");
            dist_[std::size_t(i) * V + j] = dist_[std::size_t(j) * V + i] = integer_distances ? std::floor(d + 0.5) : d;
        }
        // Deterministic unique instance token binding Split cache entries to this immutable Problem instance.
        // Copies of the same immutable Vrptw preserve instance_id_; every distinct construction (including
        // destruction + reconstruction at the same memory address) receives a strictly fresh monotonic ID.
        instance_id_ = next_instance_id();
        if (k_ > 0) {
            std::vector<int> cand(n_);
            for (int u = 1; u <= n_; ++u) {
                for (int idx = 0; idx < n_; ++idx) cand[idx] = idx + 1;
                const double* row = dist_.data() + std::size_t(u) * V;
                std::partial_sort(cand.begin(), cand.begin() + k_ + 1, cand.end(), [&](int a, int b) {
                    if (a == u || b == u) return a == u && b != u;
                    const double wa = row[a] + 0.25 * std::max(0.0, (rel_ready_[a] - rel_due_[u]) - (nodes_[u].service + row[a]));
                    const double wb = row[b] + 0.25 * std::max(0.0, (rel_ready_[b] - rel_due_[u]) - (nodes_[u].service + row[b]));
                    return wa == wb ? a < b : wa < wb;
                });
                for (int q = 0; q < k_; ++q) near_[std::size_t(u) * k_ + q] = {cand[q + 1], row[cand[q + 1]]};
            }
        }
    }

    Workspace make_workspace() const { return Workspace(n_); }
    std::uint64_t instance_id() const noexcept { return instance_id_; }
    std::size_t size() const noexcept { return n_; }
    int capacity() const noexcept { return capacity_; }
    double time_origin() const noexcept { return time_origin_; }
    const VrptwNode& node(int u) const noexcept { return nodes_[u]; }
    double distance_at(int a, int b) const noexcept { return dist_[std::size_t(a) * (n_ + 1) + b]; }

    Segment singleton(int u) const noexcept {
        const auto& nd = nodes_[u];
        return Segment{u, u, std::int64_t(nd.demand), 0.0, nd.service, 0.0, rel_ready_[u], rel_due_[u]};
    }
    // Depot return sentinel: 0 return service time so depot.service is not double-counted when closing a route.
    Segment depot_end() const noexcept {
        return Segment{0, 0, 0, 0.0, 0.0, 0.0, rel_ready_[0], rel_due_[0]};
    }

    // Vidal O(1) associative concatenation of Segment A followed immediately by Segment B.
    // Uses cancellation-safe window differences and direct B-delta clamping so E_new never undercuts A.E
    // and L_new never cancels small windows against huge A.L.
    Segment concat(Segment const& A, Segment const& B) const noexcept {
        const double tau = distance_at(A.last, B.first);
        const double delta = A.dur - A.tw + tau;
        const double d_wt = std::max(0.0, (B.E - A.L) - delta);
        const double d_tw = std::max(0.0, (A.E - B.L) + delta);
        double E_new, L_new;
        if (d_wt > 0.0) {
            E_new = A.L;
            L_new = A.L;
        } else if (d_tw > 0.0) {
            E_new = A.E;
            L_new = A.E;
        } else {
            const double be_shift = B.E - delta;
            const double bl_shift = B.L - delta;
            E_new = ((B.E - A.E) > delta) ? std::min(A.L, std::max(A.E, be_shift)) : A.E;
            L_new = ((A.L - B.L) + delta > 0.0) ? std::max(A.E, std::min(A.L, bl_shift)) : A.L;
            if (E_new > L_new) L_new = E_new;
        }
        return Segment{
            A.first,
            B.last,
            A.load + B.load,
            A.dist + B.dist + tau,
            A.dur + B.dur + tau + d_wt,
            A.tw + B.tw + d_tw,
            E_new,
            L_new
        };
    }

    double route_penalized_cost(Segment const& full_route) const noexcept {
        const std::int64_t cap_excess = std::max<std::int64_t>(0, full_route.load - std::int64_t(capacity_));
        return full_route.dist + config_.tw_penalty * full_route.tw + config_.cap_penalty * double(cap_excess);
    }

    // Independent 106-bit double-double forward route simulator (does NOT use the monoid).
    // Preserves sub-ULP travel/service durations even across 1e16 absolute or relative time spans.
    Segment simulate_route_dd(const int* custs, int len) const noexcept {
        if (len <= 0) return Segment{0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0};
        DoubleDouble t = DoubleDouble::add(DoubleDouble::two_sum(nodes_[0].ready, -time_origin_), nodes_[0].service);
        DoubleDouble total_d{0.0, 0.0}, total_tw{0.0, 0.0};
        std::int64_t total_q = 0;
        int prev = 0;
        for (int i = 0; i < len; ++i) {
            const int u = custs[i];
            const double d = distance_at(prev, u);
            total_d = DoubleDouble::add(total_d, d);
            total_q += nodes_[u].demand;
            DoubleDouble arr = DoubleDouble::add(t, d);
            const DoubleDouble r_u = DoubleDouble::two_sum(nodes_[u].ready, -time_origin_);
            const DoubleDouble d_u = DoubleDouble::two_sum(nodes_[u].due, -time_origin_);
            if (DoubleDouble::less(arr, r_u)) arr = r_u;
            if (DoubleDouble::greater(arr, d_u)) {
                total_tw = DoubleDouble::add(total_tw, DoubleDouble::sub(arr, d_u));
                arr = d_u;
            }
            t = DoubleDouble::add(arr, nodes_[u].service);
            prev = u;
        }
        const double d_back = distance_at(prev, 0);
        total_d = DoubleDouble::add(total_d, d_back);
        const DoubleDouble arr0 = DoubleDouble::add(t, d_back);
        const DoubleDouble d_0 = DoubleDouble::two_sum(nodes_[0].due, -time_origin_);
        if (DoubleDouble::greater(arr0, d_0)) {
            total_tw = DoubleDouble::add(total_tw, DoubleDouble::sub(arr0, d_0));
        }
        Segment s = singleton(0);
        s.last = 0;
        s.load = total_q;
        s.dist = total_d.to_double();
        s.tw = total_tw.to_double();
        return s;
    }

    // Exact forward simulation oracle for unit-test verification against the O(1) Segment monoid.
    Segment simulate_route_exact(const int* custs, int len) const noexcept {
        return simulate_route_dd(custs, len);
    }

    bool valid(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "Vrptw::valid incompatible Workspace");
        if (x.size != std::size_t(n_)) return false;
        const std::uint32_t st = next_stamp(ws);
        for (int u : x) {
            if (u < 1 || u > n_ || ws.seen[u] == st) return false;
            ws.seen[u] = st;
        }
        return true;
    }
    bool valid(ga::ConstGenes x) { return valid(x, default_ws_); }

    // Exact penalized Split DP over all 2^(n-1) capacity-feasible partitions of giant tour x.
    // Hard vehicle capacity (`load <= capacity_`) is the sole exact monotonic pruning bound.
    double split_cost(ga::ConstGenes x, Workspace& ws, bool record_pred = false) const {
        validate_ws(ws, "Vrptw::split_cost incompatible Workspace");
        validate_genes(x, "Vrptw::split_cost genome dimension mismatch");
        for (int i = 0; i < n_; ++i) {
            if (x[i] < 1 || x[i] > n_)
                throw std::invalid_argument("Vrptw::split_cost customer id out of range");
        }
        ++ws.split_calls;
        const Segment dep_s = singleton(0);
        const Segment dep_e = depot_end();
        std::fill(ws.dp_v.begin(), ws.dp_v.end(), std::numeric_limits<double>::infinity());
        if (record_pred) std::fill(ws.dp_pred.begin(), ws.dp_pred.end(), -1);
        ws.dp_v[0] = 0.0;
        for (int j = 0; j < n_; ++j) {
            const double base = ws.dp_v[j];
            if (!std::isfinite(base)) continue;
            Segment cur = dep_s;
            for (int i = j + 1; i <= n_; ++i) {
                const int u = x[i - 1];
                if (cur.load + std::int64_t(nodes_[u].demand) > std::int64_t(capacity_)) break;
                cur = concat(cur, singleton(u));
                const Segment closed = concat(cur, dep_e);
                const double r_cost = route_penalized_cost(closed);
                if (std::isfinite(r_cost) && base + r_cost < ws.dp_v[i]) {
                    ws.dp_v[i] = base + r_cost;
                    if (record_pred) ws.dp_pred[i] = j;
                }
            }
        }
        return ws.dp_v[n_];
    }

    double decode_routes(ga::ConstGenes x, Workspace& ws) const {
        const int slot_idx = lookup_or_split(x, ws);
        if (slot_idx < 0) {
            ws.num_routes = 0;
            if (!std::isfinite(ws.dp_v[n_]))
                throw std::domain_error("VRPTW Split produced non-finite cost");
            throw std::domain_error("VRPTW Split failed to reconstruct valid route chain");
        }
        const auto& slot = ws.split_cache[std::size_t(slot_idx)];
        const int r_cnt = slot.num_routes;
        const int* rptr = ws.cache_r_starts.data() + std::size_t(slot_idx) * std::size_t(n_ + 1);
        ws.num_routes = r_cnt;
        const Segment dep_s = singleton(0);
        const Segment dep_e = depot_end();
        int offset = 0;
        for (int r = 0; r < r_cnt; ++r) {
            const int s_i = rptr[r];
            const int e_i = rptr[r + 1];
            const int len = e_i - s_i;
            ws.r_start[r] = offset;
            ws.r_len[r] = len;
            Segment seg = dep_s;
            for (int t = 0; t < len; ++t) {
                const int u = x[s_i + t];
                ws.route_nodes[offset + t] = u;
                ws.node_route[u] = r;
                ws.node_pos[u] = t;
                seg = concat(seg, singleton(u));
            }
            ws.r_seg[r] = concat(seg, dep_e);
            offset += len;
        }
        return slot.cost;
    }

    double evaluate(ga::ConstGenes x, Workspace& ws) const {
        const int slot_idx = lookup_or_split(x, ws);
        return (slot_idx >= 0) ? ws.split_cache[std::size_t(slot_idx)].cost : ws.dp_v[n_];
    }
    double evaluate(ga::ConstGenes x) { return evaluate(x, default_ws_); }

    std::uint64_t hash(ga::ConstGenes x, Workspace& ws) const {
        const int slot_idx = lookup_or_split(x, ws);
        if (slot_idx < 0) {
            ws.num_routes = 0;
            if (!std::isfinite(ws.dp_v[n_]))
                throw std::domain_error("VRPTW Split produced non-finite cost");
            throw std::domain_error("VRPTW Split failed to reconstruct valid route chain");
        }
        return ws.split_cache[std::size_t(slot_idx)].route_hash;
    }
    std::uint64_t hash(ga::ConstGenes x) { return hash(x, default_ws_); }

    // Exact directed-arc route-set distance: distance(a, b) == 0 iff a and b decode to the exact same directed routes.
    double distance(ga::ConstGenes a, ga::ConstGenes b, Workspace& ws) const {
        validate_ws(ws, "Vrptw::distance incompatible Workspace");
        validate_genes(a, "Vrptw::distance genome a dimension mismatch");
        validate_genes(b, "Vrptw::distance genome b dimension mismatch");
        if (n_ < 2) return 0.0;
        const int sa = lookup_or_split(a, ws);
        if (sa < 0) {
            ws.num_routes = 0;
            if (!std::isfinite(ws.dp_v[n_]))
                throw std::domain_error("VRPTW Split produced non-finite cost");
            throw std::domain_error("VRPTW Split failed to reconstruct valid route chain");
        }
        const int ra_cnt = ws.split_cache[std::size_t(sa)].num_routes;
        const int* ra_ptr = ws.cache_r_starts.data() + std::size_t(sa) * std::size_t(n_ + 1);
        for (int r = 0; r < ra_cnt; ++r) {
            const int s = ra_ptr[r], e = ra_ptr[r + 1];
            for (int p = s; p < e; ++p) {
                const int u = a[p];
                ws.pred_a[u] = (p == s) ? 0 : a[p - 1];
                ws.succ_a[u] = (p + 1 == e) ? 0 : a[p + 1];
            }
        }
        const int sb = lookup_or_split(b, ws);
        if (sb < 0) {
            ws.num_routes = 0;
            if (!std::isfinite(ws.dp_v[n_]))
                throw std::domain_error("VRPTW Split produced non-finite cost");
            throw std::domain_error("VRPTW Split failed to reconstruct valid route chain");
        }
        const int rb_cnt = ws.split_cache[std::size_t(sb)].num_routes;
        const int* rb_ptr = ws.cache_r_starts.data() + std::size_t(sb) * std::size_t(n_ + 1);
        int matched = 0;
        for (int r = 0; r < rb_cnt; ++r) {
            const int s = rb_ptr[r], e = rb_ptr[r + 1];
            for (int p = s; p < e; ++p) {
                const int u = b[p];
                const int pr = (p == s) ? 0 : b[p - 1];
                const int sc = (p + 1 == e) ? 0 : b[p + 1];
                if (ws.pred_a[u] == pr && ws.succ_a[u] == sc) ++matched;
            }
        }
        return std::max(0.0, double(n_ - matched) / double(n_));
    }

    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
        validate_ws(ws, "Vrptw::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "Vrptw::initialize genome dimension mismatch");
        for (int i = 0; i < n_; ++i) x[i] = i + 1;
        if (n_ <= 2) return;
        if (ordinal == 0) {
            std::sort(x.begin(), x.end(), [&](int a, int b) {
                const double ka = 0.5 * (rel_ready_[a] + rel_due_[a]);
                const double kb = 0.5 * (rel_ready_[b] + rel_due_[b]);
                return ka == kb ? a < b : ka < kb;
            });
            return;
        }
        if (ordinal % 5 == 4) {
            rng.shuffle(x.data, x.size);
            return;
        }
        const std::uint32_t st = next_stamp(ws);
        const Segment dep_s = singleton(0), dep_e = depot_end();
        Segment cur = dep_s;
        int placed = 0;
        while (placed < n_) {
            int best1 = -1, best2 = -1;
            double sc1 = INFINITY, sc2 = INFINITY;
            for (int u = 1; u <= n_; ++u) if (ws.seen[u] != st) {
                if (cur.load + std::int64_t(nodes_[u].demand) > std::int64_t(capacity_)) continue;
                const Segment nxt = concat(cur, singleton(u));
                const Segment closed = concat(nxt, dep_e);
                if (closed.tw > 1e-9) continue;
                const double urgency = rel_due_[u] - (cur.E + cur.dur - cur.tw + distance_at(cur.last, u));
                const double score = distance_at(cur.last, u) + 0.35 * std::max(0.0, urgency);
                if (score < sc1) { sc2 = sc1; best2 = best1; sc1 = score; best1 = u; }
                else if (score < sc2) { sc2 = score; best2 = u; }
            }
            if (best1 < 0) {
                cur = dep_s;
                for (int u = 1; u <= n_; ++u) if (ws.seen[u] != st) {
                    const double score = rel_due_[u] + 0.5 * distance_at(0, u);
                    if (best1 < 0 || score < sc1) { sc2 = sc1; best2 = best1; sc1 = score; best1 = u; }
                    else if (best2 < 0 || score < sc2) { sc2 = score; best2 = u; }
                }
            }
            const int pick = (best2 >= 0 && (ordinal % 2 == 1) && (rng.next() & 1)) ? best2 : best1;
            cur = concat(cur, singleton(pick));
            ws.seen[pick] = st;
            x[placed++] = pick;
        }
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    // Genuine angular-sector SREX (Nagata & Bräysy / Vidal) alternating with Giant-Tour OX.
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget&) const {
        validate_ws(ws, "Vrptw::recombine incompatible Workspace");
        validate_genes(a, "Vrptw::recombine parent a dimension mismatch");
        validate_genes(b, "Vrptw::recombine parent b dimension mismatch");
        validate_genes(ga::readonly(out), "Vrptw::recombine child dimension mismatch");
        if (n_ < 3) { ga::copy(a, out); return; }
        int out_p = 0;

        if (config_.srex_crossover && (rng.next() & 1) == 0) {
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

                    const int k = 1 + int(rng.index(std::size_t(std::min(Ra, Rb) - 1)));
                    const int ia = int(rng.index(std::size_t(Ra)));
                    const double ref_ang = ws.srex_angle[ws.srex_ord[ia]];
                    int ib = 0;
                    double best_da = 1e9;
                    for (int j = 0; j < Rb; ++j) {
                        const double da = angular_diff(ws.r_angle[ws.r_order[j]], ref_ang);
                        if (da < best_da) { best_da = da; ib = j; }
                    }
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
                                ++size_sb;
                                if (ws.seen[ws.route_nodes[ws.r_start[rb] + p]] == st_a) ++overlap;
                            }
                        }
                        const int symdiff = size_sa + size_sb - 2 * overlap;
                        if (symdiff < best_symdiff) { best_symdiff = symdiff; best_ib = cand_ib; }
                    }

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
        if (std::equal(out.begin(), out.end(), a.begin()) || rng.unit() < config_.mutation * 0.3) {
            const int i = int(rng.index(n_)), j = int(rng.index(n_));
            std::swap(out[i], out[j]);
        }
    }

    // Intra-route 1-customer relocation + TRUE O(1) inter-route Relocate(1,0), Swap(1,1) and 2-opt*
    // using per-route cached prefix/suffix monoid tables (rebuilt only when routes change).
    // MoveObserver receives (MoveKind, r1, r2, old_pair_cost, new_pair_cost, ws) after every accepted move.
    template<class MoveObserver>
    void improve_observed(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget,
                          MoveObserver&& on_move) const {
        validate_ws(ws, "Vrptw::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "Vrptw::improve genome dimension mismatch");
        if (!config_.local_search || n_ < 2 || budget.stopped()) {
            cost = evaluate(ga::readonly(x), ws);
            return;
        }
        const double initial_cost = decode_routes(ga::readonly(x), ws);
        const Segment dep_s = singleton(0);
        const Segment dep_e = depot_end();

        auto rebuild_route_monoid = [&](int r) noexcept {
            const int st = ws.r_start[r], l = ws.r_len[r], off = ws.r_seg_off[r];
            Segment* pref = ws.all_pref.data() + off;
            Segment* suff = ws.all_suff.data() + off;
            pref[0] = dep_s;
            for (int p = 0; p < l; ++p) pref[p + 1] = concat(pref[p], singleton(ws.route_nodes[st + p]));
            suff[l] = dep_e;
            for (int p = l - 1; p >= 0; --p) suff[p] = concat(singleton(ws.route_nodes[st + p]), suff[p + 1]);
            ws.r_seg[r] = (l == 0) ? Segment{0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0} : concat(pref[l], dep_e);
        };

        auto rebuild_all_lookup_and_monoids = [&]() noexcept {
            int seg_off = 0;
            for (int r = 0; r < ws.num_routes; ++r) {
                const int st = ws.r_start[r], l = ws.r_len[r];
                ws.r_seg_off[r] = seg_off;
                for (int p = 0; p < l; ++p) {
                    const int u = ws.route_nodes[st + p];
                    ws.node_route[u] = r;
                    ws.node_pos[u] = p;
                }
                rebuild_route_monoid(r);
                seg_off += l + 1;
            }
        };

        // Rebuilds prefix/suffix monoids and node lookup ONLY for the 2 modified routes (ru, rv),
        // copying unchanged routes' precomputed prefix/suffix slices without recomputing concat().
        auto rebuild_changed_pair = [&](int ra, int rb) noexcept {
            int seg_off = 0;
            for (int r = 0; r < ws.num_routes; ++r) {
                const int l = ws.r_len[r];
                const int old_off = ws.r_seg_off[r];
                ws.r_seg_off[r] = seg_off;
                if (r != ra && r != rb) {
                    std::copy_n(ws.all_pref.data() + old_off, l + 1, ws.all_pref_tmp.data() + seg_off);
                    std::copy_n(ws.all_suff.data() + old_off, l + 1, ws.all_suff_tmp.data() + seg_off);
                }
                seg_off += l + 1;
            }
            ws.all_pref.swap(ws.all_pref_tmp);
            ws.all_suff.swap(ws.all_suff_tmp);
            for (int r : {ra, rb}) {
                const int st = ws.r_start[r], l = ws.r_len[r];
                for (int p = 0; p < l; ++p) {
                    const int u = ws.route_nodes[st + p];
                    ws.node_route[u] = r;
                    ws.node_pos[u] = p;
                }
                rebuild_route_monoid(r);
            }
        };

        for (int i = 0; i < n_; ++i) ws.order[i] = i + 1;
        rebuild_all_lookup_and_monoids();
        bool improved = true;
        int passes = 0;

        while (improved && passes < 10 && !budget.stopped()) {
            improved = false;
            ++passes;
            rng.shuffle(ws.order.data(), std::size_t(n_));

            // 1. Intra-route 1-customer relocation using O(1) prefix/suffix Segment monoid
            for (int r = 0; r < ws.num_routes && !budget.stopped(); ++r) {
                const int st = ws.r_start[r], l = ws.r_len[r];
                if (l < 2) continue;
                double base_c = route_penalized_cost(ws.r_seg[r]);
                for (int i = 0; i < l; ++i) {
                    const int u = ws.route_nodes[st + i];
                    int k = 0;
                    for (int p = 0; p < l; ++p) if (p != i) ws.temp[k++] = ws.route_nodes[st + p];
                    ws.pref_tmp[0] = dep_s;
                    for (int p = 0; p < l - 1; ++p) ws.pref_tmp[p + 1] = concat(ws.pref_tmp[p], singleton(ws.temp[p]));
                    ws.suff_tmp[l - 1] = dep_e;
                    for (int p = l - 2; p >= 0; --p) ws.suff_tmp[p] = concat(singleton(ws.temp[p]), ws.suff_tmp[p + 1]);

                    const Segment su = singleton(u);
                    int best_pos = -1;
                    double best_c = base_c - 1e-10;
                    for (int pos = 0; pos <= l - 1; ++pos) {
                        if (pos == i) continue;
                        if (!budget.tick()) goto finish_vrptw;
                        const Segment cand = concat(concat(ws.pref_tmp[pos], su), ws.suff_tmp[pos]);
                        const double cc = route_penalized_cost(cand);
                        if (cc < best_c) { best_c = cc; best_pos = pos; }
                    }
                    if (best_pos >= 0) {
                        const double old_c = base_c;
                        for (int p = 0; p < best_pos; ++p) ws.route_nodes[st + p] = ws.temp[p];
                        ws.route_nodes[st + best_pos] = u;
                        for (int p = best_pos; p < l - 1; ++p) ws.route_nodes[st + p + 1] = ws.temp[p];
                        for (int p = 0; p < l; ++p) {
                            const int w = ws.route_nodes[st + p];
                            ws.node_route[w] = r;
                            ws.node_pos[w] = p;
                        }
                        rebuild_route_monoid(r);
                        base_c = best_c;
                        ++ws.local_moves;
                        improved = true;
                        on_move(MoveKind::intra_relocate, r, -1, old_c, best_c, ws);
                        break;
                    }
                }
            }

            // 2. Inter-route Relocate(1,0), Swap(1,1) and 2-opt* evaluated in strict O(1) per candidate!
            for (int idx = 0; idx < n_ && !budget.stopped(); ++idx) {
                const int u = ws.order[idx];
                const int ru = ws.node_route[u], pu = ws.node_pos[u];
                if (ru < 0 || ws.r_len[ru] <= 0) continue;

                const Segment* pref_u = ws.all_pref.data() + ws.r_seg_off[ru];
                const Segment* suff_u = ws.all_suff.data() + ws.r_seg_off[ru];
                const double old_cu = route_penalized_cost(ws.r_seg[ru]);
                const double new_cu_rem = (ws.r_len[ru] <= 1) ? 0.0
                    : route_penalized_cost(concat(pref_u[pu], suff_u[pu + 1]));

                const Neighbor* nbs = near_.data() + std::size_t(u) * k_;
                bool moved = false;
                for (int q = 0; q < k_ && !moved; ++q) {
                    const int v = nbs[q].node;
                    const int rv = ws.node_route[v];
                    if (rv < 0 || rv == ru || ws.r_len[rv] <= 0) continue;
                    if (!budget.tick()) goto finish_vrptw;
                    const int pv = ws.node_pos[v];
                    const int lv = ws.r_len[rv], sv = ws.r_start[rv];
                    const double old_cv = route_penalized_cost(ws.r_seg[rv]);

                    const Segment* pref_v = ws.all_pref.data() + ws.r_seg_off[rv];
                    const Segment* suff_v = ws.all_suff.data() + ws.r_seg_off[rv];

                    // 2a. Inter-route Relocate u before or after v in strict O(1)
                    if (ws.r_seg[rv].load + std::int64_t(nodes_[u].demand) <= std::int64_t(capacity_)) {
                        const Segment su = singleton(u);
                        const Segment cand_before = concat(concat(pref_v[pv], su), suff_v[pv]);
                        const Segment cand_after = concat(concat(pref_v[pv + 1], su), suff_v[pv + 1]);
                        const double cb = route_penalized_cost(cand_before);
                        const double ca = route_penalized_cost(cand_after);
                        const bool before_win = (cb <= ca);
                        const double best_cv = before_win ? cb : ca;
                        if ((old_cu + old_cv) - (new_cu_rem + best_cv) > 1e-10) {
                            const int target_pos = before_win ? pv : (pv + 1);
                            int out_off = 0;
                            for (int r = 0; r < ws.num_routes; ++r) {
                                const int s = ws.r_start[r], l = ws.r_len[r];
                                const int new_s = out_off;
                                if (r == ru) {
                                    for (int p = 0; p < l; ++p) if (p != pu) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    ws.r_len[r] = l - 1;
                                } else if (r == rv) {
                                    for (int p = 0; p < target_pos; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    ws.temp[out_off++] = u;
                                    for (int p = target_pos; p < l; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    ws.r_len[r] = l + 1;
                                } else {
                                    for (int p = 0; p < l; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                }
                                ws.r_start[r] = new_s;
                            }
                            std::copy(ws.temp.begin(), ws.temp.begin() + n_, ws.route_nodes.begin());
                            rebuild_changed_pair(ru, rv);
                            ++ws.local_moves;
                            moved = improved = true;
                            on_move(MoveKind::inter_relocate, ru, rv, old_cu + old_cv, new_cu_rem + best_cv, ws);
                            break;
                        }
                    }

                    // 2b. Inter-route Swap(u, v) in strict O(1)
                    if (ws.r_seg[ru].load - std::int64_t(nodes_[u].demand) + std::int64_t(nodes_[v].demand) <= std::int64_t(capacity_) &&
                        ws.r_seg[rv].load - std::int64_t(nodes_[v].demand) + std::int64_t(nodes_[u].demand) <= std::int64_t(capacity_)) {
                        const Segment new_ru = concat(concat(pref_u[pu], singleton(v)), suff_u[pu + 1]);
                        const Segment new_rv = concat(concat(pref_v[pv], singleton(u)), suff_v[pv + 1]);
                        const double nc_u = route_penalized_cost(new_ru), nc_v = route_penalized_cost(new_rv);
                        if ((old_cu + old_cv) - (nc_u + nc_v) > 1e-10) {
                            ws.route_nodes[ws.r_start[ru] + pu] = v;
                            ws.route_nodes[sv + pv] = u;
                            ws.node_route[v] = ru; ws.node_pos[v] = pu;
                            ws.node_route[u] = rv; ws.node_pos[u] = pv;
                            rebuild_route_monoid(ru);
                            rebuild_route_monoid(rv);
                            ++ws.local_moves;
                            moved = improved = true;
                            on_move(MoveKind::inter_swap, ru, rv, old_cu + old_cv, nc_u + nc_v, ws);
                            break;
                        }
                    }

                    // 2c. Inter-route 2-opt* (exchange tails after pu and after pv) in strict O(1)
                    {
                        const Segment cand_ru = concat(pref_u[pu + 1], suff_v[pv + 1]);
                        const Segment cand_rv = concat(pref_v[pv + 1], suff_u[pu + 1]);
                        if (cand_ru.load <= std::int64_t(capacity_) && cand_rv.load <= std::int64_t(capacity_)) {
                            const double nc_u = route_penalized_cost(cand_ru), nc_v = route_penalized_cost(cand_rv);
                            if ((old_cu + old_cv) - (nc_u + nc_v) > 1e-10) {
                                int out_off = 0;
                                const int su_st = ws.r_start[ru], lu = ws.r_len[ru];
                                for (int r = 0; r < ws.num_routes; ++r) {
                                    const int s = ws.r_start[r], l = ws.r_len[r];
                                    const int new_s = out_off;
                                    if (r == ru) {
                                        for (int p = 0; p <= pu; ++p) ws.temp[out_off++] = ws.route_nodes[su_st + p];
                                        for (int p = pv + 1; p < lv; ++p) ws.temp[out_off++] = ws.route_nodes[sv + p];
                                    } else if (r == rv) {
                                        for (int p = 0; p <= pv; ++p) ws.temp[out_off++] = ws.route_nodes[sv + p];
                                        for (int p = pu + 1; p < lu; ++p) ws.temp[out_off++] = ws.route_nodes[su_st + p];
                                    } else {
                                        for (int p = 0; p < l; ++p) ws.temp[out_off++] = ws.route_nodes[s + p];
                                    }
                                    ws.r_start[r] = new_s;
                                    ws.r_len[r] = out_off - new_s;
                                }
                                std::copy(ws.temp.begin(), ws.temp.begin() + n_, ws.route_nodes.begin());
                                rebuild_changed_pair(ru, rv);
                                ++ws.local_moves;
                                moved = improved = true;
                                on_move(MoveKind::inter_2opt_star, ru, rv, old_cu + old_cv, nc_u + nc_v, ws);
                                break;
                            }
                        }
                    }
                }
            }
        }

finish_vrptw:
        // Use order[] as temporary giant-tour buffer so lookup_or_split() can safely use ws.temp[]!
        int pos = 0;
        for (int r = 0; r < ws.num_routes; ++r) {
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) ws.order[pos++] = ws.route_nodes[s + p];
        }
        assert(pos == n_);
        const int slot_idx = lookup_or_split({ws.order.data(), std::size_t(n_)}, ws);
        const double new_cost = (slot_idx >= 0) ? ws.split_cache[std::size_t(slot_idx)].cost : ws.dp_v[n_];
        if (new_cost <= initial_cost) {
            std::copy(ws.order.begin(), ws.order.begin() + n_, x.begin());
            cost = new_cost;
        } else {
            cost = initial_cost;
        }
    }

    void improve(ga::Genes x, double& cost, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        improve_observed(x, cost, ws, rng, budget, [](MoveKind, int, int, double, double, Workspace const&) noexcept {});
    }
    void improve(ga::Genes x, double& cost, ga::Random& rng, ga::Budget& budget) {
        improve(x, cost, default_ws_, rng, budget);
    }
};

} // namespace problems
