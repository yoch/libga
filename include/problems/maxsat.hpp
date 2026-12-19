#pragma once
#include "ga/core.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace problems {

struct MaxCutEdge { int u, v; double weight; };

// Supported weight domains:
// - Hard clauses (`hard == true`): satisfied strictly before any soft weight (lexicographic primary objective).
// - Exact integer soft clauses (`use_int_weight == true`, or `double` weights that are exact integers <= 2^53):
//   each weight in [0, INT64_MAX] with total soft weight sum <= INT64_MAX (exact 64-bit integer arithmetic, zero drift).
// - Fractional/floating-point soft clauses: finite double weights >= 0 with finite total sum <= 1e300.
struct WeightedClause {
    double weight = 0.0;
    std::vector<int> lits; // Nonzero 1-based signed literals: +v for x_{v-1}=1, -v for x_{v-1}=0
    bool hard = false;
    std::int64_t int_weight = 0;
    bool use_int_weight = false;

    static WeightedClause make_hard(std::vector<int> literals) {
        WeightedClause c;
        c.weight = 0.0;
        c.lits = std::move(literals);
        c.hard = true;
        return c;
    }
    static WeightedClause make_soft_int(std::int64_t w, std::vector<int> literals) {
        if (w < 0) throw std::invalid_argument("MaxSat integer clause weight must be >= 0");
        WeightedClause c;
        c.weight = static_cast<double>(w);
        c.lits = std::move(literals);
        c.hard = false;
        c.int_weight = w;
        c.use_int_weight = true;
        return c;
    }
    static WeightedClause make_soft(double w, std::vector<int> literals) {
        WeightedClause c;
        c.weight = w;
        c.lits = std::move(literals);
        c.hard = false;
        return c;
    }
};

// Exact lexicographic objective for Partial Weighted MAX-kSAT (minimized by ga::Engine<MaxSat, Objective::minimize>):
// Primary objective: number of unsatisfied hard clauses (`hard_unsat`).
// Secondary objective: total weight of unsatisfied soft clauses (`soft_unsat_int` when exact_int, else `soft_unsat`).
struct MaxSatCost {
    std::uint64_t hard_unsat = 0;
    std::int64_t soft_unsat_int = 0;
    double soft_unsat = 0.0;
    bool exact_int = true;

    bool feasible() const noexcept { return hard_unsat == 0; }
    bool is_finite() const noexcept { return exact_int || std::isfinite(soft_unsat); }
    static MaxSatCost worst_min() noexcept {
        return {std::numeric_limits<std::uint64_t>::max(),
                std::numeric_limits<std::int64_t>::max(),
                std::numeric_limits<double>::infinity(), false};
    }
    static MaxSatCost worst_max() noexcept {
        return {0, 0, -std::numeric_limits<double>::infinity(), false};
    }
    bool operator==(MaxSatCost const& o) const noexcept {
        if (hard_unsat != o.hard_unsat) return false;
        return (exact_int && o.exact_int) ? (soft_unsat_int == o.soft_unsat_int) : (soft_unsat == o.soft_unsat);
    }
    bool operator!=(MaxSatCost const& o) const noexcept { return !(*this == o); }
    bool operator<(MaxSatCost const& o) const noexcept {
        if (hard_unsat != o.hard_unsat) return hard_unsat < o.hard_unsat;
        return (exact_int && o.exact_int) ? (soft_unsat_int < o.soft_unsat_int) : (soft_unsat < o.soft_unsat);
    }
    bool operator>(MaxSatCost const& o) const noexcept { return o < *this; }
};

struct MaxSatPxResult {
    bool completed = false;             // True iff PX finished without budget abort and wrote optimal recombination to out
    bool distinct_from_parents = false; // True iff optimal recombination strictly mixes components from both parents
    int components = 0;
};

struct MaxSatConfig {
    bool partition_crossover = true;
    double walk_noise = 0.30;
    int tabu_tenure = 5;
    int max_flips = 256;
    double mutation = 0.02;
    // V8.2 (appended last to keep positional aggregate initialization of V8.1 fields source-compatible):
    int px_exact_block_limit = 0; // Optional exact 2^k sub-block DP cap inside PX (0 => strict {A, B} component choice, max 12)
};

// Gray-box Partial Weighted MAX-kSAT & Max-Cut adapter (ga::Objective::minimize MaxSatCost):
// - Explicit lexicographic hard/soft separation (hard violations strictly dominate soft weight).
// - Exact 64-bit integer arithmetic whenever all soft weights are exact integers with sum <= INT64_MAX;
//   drift-free floating-point arithmetic otherwise.
// - Partition Crossover (PX) over the residual bipartite variable-clause CSR in O(n + sum |c|),
//   skipping clauses already satisfied by shared variables and finding the exact global lexicographic
//   optimum over all 2^q component combinations.
// - Incremental WalkSAT/Tabu local search maintaining sat_count, per-variable lexicographic flip gains,
//   hard/soft unsatisfied clause lists, and an O(1)-maintained improving-variable list (`good_list`)
//   in O(|good_vars| + sum_{c in inc(v)} |c|) per flip (eliminating O(n) scans).
// Zero heap allocations inside run().
class MaxSat {
    int n_, m_;
    int num_hard_ = 0;
    MaxSatConfig config_;
    bool exact_int_ = true;
    std::uint64_t const_hard_unsat_ = 0;
    std::int64_t total_soft_int_ = 0;
    std::int64_t const_soft_unsat_int_ = 0;
    double total_soft_ = 0.0;
    double const_soft_unsat_ = 0.0;
    double const_soft_sat_ = 0.0;

    // Flat CSR storage of non-tautological, non-empty active clauses
    std::vector<unsigned char> c_hard_;
    std::vector<std::int64_t> c_weight_int_;
    std::vector<double> c_weight_;
    std::vector<int> c_lits_, c_start_;
    // Per-variable positive and negative clause occurrence lists (CSR)
    std::vector<int> pos_clauses_, pos_start_;
    std::vector<int> neg_clauses_, neg_start_;

public:
    struct PxPackedClause {
        std::uint32_t pm = 0, nm = 0;
        std::int64_t wi = 0;
        double wd = 0.0;
        unsigned char hard = 0;
    };

    struct Workspace {
        std::vector<int> sat_count, sat_xor;
        std::vector<int> hard_unsat_list, hard_unsat_pos;
        std::vector<int> soft_unsat_list, soft_unsat_pos;
        std::vector<int> good_list, good_pos;
        std::vector<int> tabu;
        std::vector<std::int64_t> hard_gain, soft_gain_int;
        std::vector<double> soft_gain;
        // Partition crossover & zero-alloc exact sub-block DP buffers
        std::vector<int> comp, bfs_q, px_lidx;
        std::vector<std::int64_t> comp_ha, comp_hb, comp_sa_int, comp_sb_int;
        std::vector<double> comp_sa, comp_sb;
        std::vector<std::uint32_t> seen_clause;
        std::vector<PxPackedClause> px_packed;
        int problem_n = 0, problem_m = 0;
        int hard_unsat_cnt = 0;
        int soft_unsat_cnt = 0;
        int good_cnt = 0;
        MaxSatCost cur_cost{};
        std::uint32_t stamp = 1;
        std::uint64_t px_calls = 0, px_success = 0, px_components = 0, px_block_solves = 0, flips = 0;

        Workspace(int n, int m) :
            sat_count((n >= 1 && m >= 1) ? m : throw std::invalid_argument("MaxSat::Workspace requires n >= 1 and m >= 1"), 0),
            sat_xor(m, 0),
            hard_unsat_list(m, 0), hard_unsat_pos(m, -1),
            soft_unsat_list(m, 0), soft_unsat_pos(m, -1),
            good_list(n, 0), good_pos(n, -1),
            tabu(n, 0),
            hard_gain(n, 0), soft_gain_int(n, 0), soft_gain(n, 0.0),
            comp(n, -1), bfs_q(n, 0), px_lidx(n, -1),
            comp_ha(n, 0), comp_hb(n, 0), comp_sa_int(n, 0), comp_sb_int(n, 0),
            comp_sa(n, 0.0), comp_sb(n, 0.0),
            seen_clause(m, 0), px_packed(m),
            problem_n(n), problem_m(m) {}
    };

private:
    Workspace default_ws_;

    static int validate_vars(int num_vars) {
        if (num_vars < 1) throw std::invalid_argument("MaxSat requires num_vars >= 1");
        return num_vars;
    }
    void validate_ws(Workspace const& ws, const char* ctx) const {
        const int req_m = std::max(1, m_);
        if (ws.problem_n != n_ || ws.problem_m != req_m ||
            ws.good_list.size() != static_cast<std::size_t>(n_) ||
            ws.px_lidx.size() != static_cast<std::size_t>(n_) ||
            ws.sat_count.size() != static_cast<std::size_t>(req_m) ||
            ws.sat_xor.size() != static_cast<std::size_t>(req_m) ||
            ws.seen_clause.size() != static_cast<std::size_t>(req_m) ||
            ws.px_packed.size() != static_cast<std::size_t>(req_m))
            throw std::invalid_argument(ctx);
    }

    static int ctz64(std::uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_ctzll(x);
#else
        int c = 0;
        while ((x & 1ULL) == 0ULL) { x >>= 1; ++c; }
        return c;
#endif
    }
    void validate_genes(ga::ConstGenes x, const char* ctx) const {
        if (x.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument(ctx);
    }

    static int lit_var(int lit) noexcept {
        return (lit > 0 ? lit : -lit) - 1;
    }

    static bool lit_true(int lit, ga::ConstGenes x) noexcept {
        return (lit > 0) ? (x[lit - 1] != 0) : (x[-lit - 1] == 0);
    }

    static bool is_exact_int_double(double w, std::int64_t& out) noexcept {
        // Exact integer representable without rounding in IEEE-754 binary64: [0, 2^53].
        if (!std::isfinite(w) || w < 0.0 || w > 9007199254740992.0) return false;
        const double fl = std::floor(w);
        if (fl != w) return false;
        out = static_cast<std::int64_t>(fl);
        return true;
    }

    std::uint32_t next_stamp(Workspace& ws) const noexcept {
        if (ws.stamp == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws.seen_clause.begin(), ws.seen_clause.end(), 0);
            ws.stamp = 0;
        }
        return ++ws.stamp;
    }

    bool var_improves(Workspace const& ws, int v) const noexcept {
        if (ws.hard_gain[v] < 0) return true;
        if (ws.hard_gain[v] > 0) return false;
        return exact_int_ ? (ws.soft_gain_int[v] < 0) : (ws.soft_gain[v] < 0.0);
    }

    bool gain_better(Workspace const& ws, int u, int best_u) const noexcept {
        if (ws.hard_gain[u] != ws.hard_gain[best_u]) return ws.hard_gain[u] < ws.hard_gain[best_u];
        return exact_int_ ? (ws.soft_gain_int[u] < ws.soft_gain_int[best_u])
                          : (ws.soft_gain[u] < ws.soft_gain[best_u]);
    }

    static void list_push(std::vector<int>& lst, std::vector<int>& pos, int& cnt, int id) noexcept {
        if (pos[id] >= 0) return;
        pos[id] = cnt;
        lst[cnt++] = id;
    }
    static void list_pop(std::vector<int>& lst, std::vector<int>& pos, int& cnt, int id) noexcept {
        const int p = pos[id];
        if (p < 0) return;
        const int last = lst[--cnt];
        lst[p] = last;
        pos[last] = p;
        pos[id] = -1;
    }

    void sync_good(Workspace& ws, int v) const noexcept {
        if (var_improves(ws, v)) list_push(ws.good_list, ws.good_pos, ws.good_cnt, v);
        else list_pop(ws.good_list, ws.good_pos, ws.good_cnt, v);
    }

    static void neumaier_add(double& sum, double& comp, double x) noexcept {
        const double t = sum + x;
        comp += (std::abs(sum) >= std::abs(x)) ? ((sum - t) + x) : ((x - t) + sum);
        sum = t;
    }

    // Recompute variable u's soft_gain directly from its incident clauses with Neumaier-compensated
    // separated make/break sums (drift-free across flips; IEEE-754 binary64 precision in float mode).
    void recompute_float_gain(ga::ConstGenes x, Workspace& ws, int u) const noexcept {
        double brk = 0.0, brk_c = 0.0, mk = 0.0, mk_c = 0.0;
        const bool val = (x[u] != 0);
        const int ts = val ? pos_start_[u] : neg_start_[u];
        const int te = val ? pos_start_[u + 1] : neg_start_[u + 1];
        const auto& tcl = val ? pos_clauses_ : neg_clauses_;
        for (int idx = ts; idx < te; ++idx) {
            const int c = tcl[idx];
            if (!c_hard_[c] && ws.sat_count[c] == 1) neumaier_add(brk, brk_c, c_weight_[c]);
        }
        const int fs = val ? neg_start_[u] : pos_start_[u];
        const int fe = val ? neg_start_[u + 1] : pos_start_[u + 1];
        const auto& fcl = val ? neg_clauses_ : pos_clauses_;
        for (int idx = fs; idx < fe; ++idx) {
            const int c = fcl[idx];
            if (!c_hard_[c] && ws.sat_count[c] == 0) neumaier_add(mk, mk_c, c_weight_[c]);
        }
        ws.soft_gain[u] = (brk + brk_c) - (mk + mk_c);
        sync_good(ws, u);
    }

public:
    MaxSat(int num_vars, std::vector<WeightedClause> const& clauses, MaxSatConfig cfg = {}) :
        n_(validate_vars(num_vars)), m_(0), config_(cfg), default_ws_(1, 1) {
        if (config_.px_exact_block_limit < 0 || config_.px_exact_block_limit > 12)
            throw std::invalid_argument("MaxSat px_exact_block_limit must be in [0, 12]");
        // Pass 1 (order-invariant domain classification & per-clause validation, zero accumulation):
        // Exact 64-bit integer mode is selected iff EVERY soft clause is an exact integer (use_int_weight or <= 2^53).
        bool all_int = true;
        for (auto const& cl : clauses) {
            if (cl.hard) continue;
            if (cl.use_int_weight) {
                if (cl.int_weight < 0) throw std::invalid_argument("MaxSat clause weights must be >= 0");
            } else {
                if (!std::isfinite(cl.weight) || cl.weight < 0.0)
                    throw std::invalid_argument("MaxSat clause weights must be finite and >= 0");
                std::int64_t tmp_i = 0;
                if (!is_exact_int_double(cl.weight, tmp_i)) all_int = false;
            }
        }
        exact_int_ = all_int;

        // Pass 2 (strict domain-separated sum validation, completely invariant to clause permutation):
        if (exact_int_) {
            std::int64_t int_sum = 0;
            for (auto const& cl : clauses) {
                if (cl.hard) continue;
                std::int64_t iw = 0;
                if (cl.use_int_weight) iw = cl.int_weight;
                else (void)is_exact_int_double(cl.weight, iw);
                if (iw > std::numeric_limits<std::int64_t>::max() - int_sum)
                    throw std::overflow_error("MaxSat integer soft weight sum exceeds int64 domain");
                int_sum += iw;
            }
        } else {
            double dbl_sum = 0.0, dbl_comp = 0.0;
            for (auto const& cl : clauses) {
                if (cl.hard) continue;
                const double dw = cl.use_int_weight ? static_cast<double>(cl.int_weight) : cl.weight;
                if (!std::isfinite(dw) || dw > 1e300)
                    throw std::overflow_error("MaxSat soft weight exceeds finite double domain");
                neumaier_add(dbl_sum, dbl_comp, dw);
                if (!std::isfinite(dbl_sum + dbl_comp) || (dbl_sum + dbl_comp) > 1e300)
                    throw std::overflow_error("MaxSat soft weight sum exceeds finite double domain");
            }
        }

        c_start_.push_back(0);
        std::vector<std::vector<int>> pos_tmp(n_), neg_tmp(n_);
        std::vector<int> clean;
        double total_soft_comp = 0.0, const_unsat_comp = 0.0, const_sat_comp = 0.0;

        for (auto const& cl : clauses) {
            const bool hard = cl.hard;
            std::int64_t iw = 0;
            double dw = 0.0;
            if (!hard) {
                if (exact_int_) {
                    if (cl.use_int_weight) iw = cl.int_weight;
                    else (void)is_exact_int_double(cl.weight, iw);
                    if (iw == 0) continue;
                    dw = static_cast<double>(iw);
                    total_soft_int_ += iw;
                    total_soft_ = static_cast<double>(total_soft_int_);
                } else {
                    dw = cl.use_int_weight ? static_cast<double>(cl.int_weight) : cl.weight;
                    if (dw == 0.0) continue;
                    neumaier_add(total_soft_, total_soft_comp, dw);
                }
            } else {
                ++num_hard_;
            }

            if (cl.lits.empty()) {
                if (hard) ++const_hard_unsat_;
                else if (exact_int_) { const_soft_unsat_int_ += iw; const_soft_unsat_ = static_cast<double>(const_soft_unsat_int_); }
                else neumaier_add(const_soft_unsat_, const_unsat_comp, dw);
                continue;
            }
            clean.clear();
            bool tautology = false;
            for (int l : cl.lits) {
                if (l == 0 || l == std::numeric_limits<int>::min() || l < -n_ || l > n_)
                    throw std::invalid_argument("MaxSat literal out of range");
                for (int prev : clean) {
                    if (prev == -l) tautology = true;
                }
                if (std::find(clean.begin(), clean.end(), l) == clean.end()) clean.push_back(l);
            }
            if (tautology) {
                if (!hard && !exact_int_) neumaier_add(const_soft_sat_, const_sat_comp, dw);
                continue;
            }

            const int cid = m_++;
            c_hard_.push_back(hard ? 1 : 0);
            c_weight_int_.push_back(exact_int_ ? iw : 0);
            c_weight_.push_back(dw);
            for (int l : clean) {
                c_lits_.push_back(l);
                const int v = lit_var(l);
                if (l > 0) pos_tmp[v].push_back(cid);
                else neg_tmp[v].push_back(cid);
            }
            c_start_.push_back(int(c_lits_.size()));
        }
        if (!exact_int_) {
            total_soft_ += total_soft_comp;
            const_soft_unsat_ += const_unsat_comp;
            const_soft_sat_ += const_sat_comp;
        }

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

    // Exact reduction of weighted Max-Cut on undirected edges (u, v, w > 0) into Weighted MAX-2SAT:
    // Each edge {u, v} contributes (x_u OR x_v) and (NOT x_u OR NOT x_v) of weight w/2 each:
    // sat_weight = 0.5 * cut_weight + 0.5 * sum(w), unsat_weight = 0.5 * (sum(w) - cut_weight).
    static MaxSat from_maxcut(int num_vertices, std::vector<MaxCutEdge> const& edges, MaxSatConfig cfg = {}) {
        std::vector<WeightedClause> cls;
        cls.reserve(edges.size() * 2);
        for (auto const& e : edges) {
            if (!std::isfinite(e.weight)) throw std::invalid_argument("MaxCut edge weight must be finite");
            if (e.u < 0 || e.u >= num_vertices || e.v < 0 || e.v >= num_vertices || e.u == e.v || e.weight <= 0.0) continue;
            cls.push_back(WeightedClause::make_soft(0.5 * e.weight, {e.u + 1, e.v + 1}));
            cls.push_back(WeightedClause::make_soft(0.5 * e.weight, {-(e.u + 1), -(e.v + 1)}));
        }
        return MaxSat(num_vertices, cls, cfg);
    }

    Workspace make_workspace() const { return Workspace(n_, std::max(1, m_)); }
    std::size_t size() const noexcept { return n_; }
    int num_clauses() const noexcept { return m_; }
    int num_hard_clauses() const noexcept { return num_hard_; }
    bool is_exact_int() const noexcept { return exact_int_; }
    bool has_empty_hard_clause() const noexcept { return const_hard_unsat_ > 0; }
    std::int64_t total_soft_weight_int() const {
        if (!exact_int_) throw std::logic_error("MaxSat::total_soft_weight_int() requires exact integer mode");
        return total_soft_int_;
    }
    double total_soft_weight() const noexcept { return total_soft_; }
    double total_weight() const noexcept { return total_soft_; }

    bool valid(ga::ConstGenes x) const noexcept {
        if (x.size != std::size_t(n_)) return false;
        for (int v : x) if (v != 0 && v != 1) return false;
        return true;
    }

    // Deterministic lexicographic initialization for ordinal 0 (hard polarity first, then soft weight),
    // uniform random assignment for ordinal > 0.
    void initialize(ga::Genes x, Workspace& ws, ga::Random& rng, std::size_t ordinal) const {
        validate_ws(ws, "MaxSat::initialize incompatible Workspace");
        validate_genes(ga::readonly(x), "MaxSat::initialize genome dimension mismatch");
        if (ordinal == 0) {
            for (int v = 0; v < n_; ++v) {
                std::int64_t hp = 0, hn = 0;
                std::int64_t spi = 0, sni = 0;
                double sp = 0.0, sn = 0.0;
                for (int idx = pos_start_[v]; idx < pos_start_[v + 1]; ++idx) {
                    const int c = pos_clauses_[idx];
                    if (c_hard_[c]) ++hp;
                    else if (exact_int_) spi += c_weight_int_[c];
                    else sp += c_weight_[c];
                }
                for (int idx = neg_start_[v]; idx < neg_start_[v + 1]; ++idx) {
                    const int c = neg_clauses_[idx];
                    if (c_hard_[c]) ++hn;
                    else if (exact_int_) sni += c_weight_int_[c];
                    else sn += c_weight_[c];
                }
                if (hp != hn) x[v] = (hp > hn) ? 1 : 0;
                else if (exact_int_) x[v] = (spi >= sni) ? 1 : 0;
                else x[v] = (sp >= sn) ? 1 : 0;
            }
            return;
        }
        for (int v = 0; v < n_; ++v) x[v] = int(rng.next() & 1);
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    // From-scratch lexicographic evaluation: (hard_unsat, soft_unsat).
    // Exact 64-bit integer arithmetic when exact_int() == true; Neumaier-compensated IEEE-754 binary64 otherwise.
    MaxSatCost evaluate(ga::ConstGenes x) const {
        validate_genes(x, "MaxSat::evaluate genome dimension mismatch");
        std::uint64_t h_unsat = const_hard_unsat_;
        std::int64_t s_unsat_i = const_soft_unsat_int_;
        double s_unsat_d = const_soft_unsat_, s_comp = 0.0;
        for (int c = 0; c < m_; ++c) {
            bool sat = false;
            for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                if (lit_true(c_lits_[k], x)) { sat = true; break; }
            }
            if (!sat) {
                if (c_hard_[c]) ++h_unsat;
                else if (exact_int_) s_unsat_i += c_weight_int_[c];
                else neumaier_add(s_unsat_d, s_comp, c_weight_[c]);
            }
        }
        if (exact_int_) s_unsat_d = static_cast<double>(s_unsat_i);
        else s_unsat_d += s_comp;
        return {h_unsat, s_unsat_i, s_unsat_d, exact_int_};
    }
    MaxSatCost evaluate(ga::ConstGenes x, Workspace& ws) const {
        validate_ws(ws, "MaxSat::evaluate incompatible Workspace");
        return evaluate(x);
    }

private:
    void evaluate_batch64_strided(const std::uint64_t* soa, std::size_t stride, MaxSatCost* out) const noexcept {
        std::uint64_t h_arr[64];
        std::int64_t si_arr[64];
        double sd_arr[64], sc_arr[64];
        for (int l = 0; l < 64; ++l) {
            h_arr[l] = const_hard_unsat_;
            si_arr[l] = const_soft_unsat_int_;
            sd_arr[l] = const_soft_unsat_;
            sc_arr[l] = 0.0;
        }
        for (int c = 0; c < m_; ++c) {
            std::uint64_t unsat = ~std::uint64_t(0);
            for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                const int lit = c_lits_[k];
                const std::uint64_t val = soa[static_cast<std::size_t>(lit_var(lit)) * stride];
                unsat &= (lit < 0) ? val : ~val;
                if (!unsat) break;
            }
            if (!unsat) continue;
            if (c_hard_[c]) {
                while (unsat) { ++h_arr[ctz64(unsat)]; unsat &= (unsat - 1); }
            } else if (exact_int_) {
                const std::int64_t w = c_weight_int_[c];
                while (unsat) { si_arr[ctz64(unsat)] += w; unsat &= (unsat - 1); }
            } else {
                const double w = c_weight_[c];
                while (unsat) {
                    const int idx = ctz64(unsat);
                    neumaier_add(sd_arr[idx], sc_arr[idx], w);
                    unsat &= (unsat - 1);
                }
            }
        }
        for (int l = 0; l < 64; ++l) {
            const double d = exact_int_ ? static_cast<double>(si_arr[l]) : (sd_arr[l] + sc_arr[l]);
            out[l] = {h_arr[l], exact_int_ ? si_arr[l] : 0, d, exact_int_};
        }
    }

public:
    // Pack up to 64 0/1 genomes into Structure-of-Arrays bitplanes (`soa_out.size == size()`). Zero allocation.
    void pack_soa64(ga::View<const int> const* individuals, std::size_t count,
                    ga::View<std::uint64_t> soa_out) const {
        if (count > 64 || soa_out.size != static_cast<std::size_t>(n_))
            throw std::invalid_argument("MaxSat::pack_soa64 invalid count or buffer dimension");
        std::fill(soa_out.begin(), soa_out.end(), std::uint64_t(0));
        for (std::size_t i = 0; i < count; ++i) {
            validate_genes(individuals[i], "MaxSat::pack_soa64 genome dimension mismatch");
            const std::uint64_t bit = std::uint64_t(1) << i;
            for (int v = 0; v < n_; ++v) {
                if (individuals[i][v] != 0) soa_out[v] |= bit;
            }
        }
    }

    // Exact 64-way bit-parallel SoA batch evaluation (`soa.size == size()`, `out.size == 64`).
    // Produces MaxSatCost values identical to calling evaluate() on each of the 64 bitplanes. Zero allocation.
    void evaluate_batch64(ga::View<const std::uint64_t> soa, ga::View<MaxSatCost> out) const {
        if (soa.size != static_cast<std::size_t>(n_) || out.size != 64)
            throw std::invalid_argument("MaxSat::evaluate_batch64 requires soa.size == n and out.size == 64");
        evaluate_batch64_strided(soa.data, 1, out.data);
    }

    // Exact 256-way SIMD/AVX2 bit-parallel SoA batch evaluation (`soa256.size == 4 * size()`, `out.size == 256`).
    // Layout: for variable v in [0, n), words soa256[v*4 + w] (w in 0..3) hold individuals [64*w .. 64*w + 63].
    // Zero heap allocation on both AVX2 and non-AVX2 targets.
    void evaluate_batch256(ga::View<const std::uint64_t> soa256, ga::View<MaxSatCost> out) const {
        if (soa256.size != static_cast<std::size_t>(n_) * 4 || out.size != 256)
            throw std::invalid_argument("MaxSat::evaluate_batch256 requires soa256.size == 4*n and out.size == 256");
#if defined(__AVX2__)
        std::uint64_t h_arr[256];
        std::int64_t si_arr[256];
        double sd_arr[256], sc_arr[256];
        for (int l = 0; l < 256; ++l) {
            h_arr[l] = const_hard_unsat_;
            si_arr[l] = const_soft_unsat_int_;
            sd_arr[l] = const_soft_unsat_;
            sc_arr[l] = 0.0;
        }
        const __m256i all_ones = _mm256_set1_epi64x(-1LL);
        std::uint64_t lanes[4];
        for (int c = 0; c < m_; ++c) {
            __m256i unsat = all_ones;
            bool any = true;
            for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                const int lit = c_lits_[k];
                const __m256i val = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(soa256.data + static_cast<std::size_t>(lit_var(lit)) * 4));
                unsat = _mm256_and_si256(unsat, (lit < 0) ? val : _mm256_andnot_si256(val, all_ones));
                if (_mm256_testz_si256(unsat, unsat)) { any = false; break; }
            }
            if (!any) continue;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes), unsat);
            for (int w = 0; w < 4; ++w) {
                std::uint64_t msk = lanes[w];
                const int base = w * 64;
                if (c_hard_[c]) {
                    while (msk) { ++h_arr[base + ctz64(msk)]; msk &= (msk - 1); }
                } else if (exact_int_) {
                    const std::int64_t wt = c_weight_int_[c];
                    while (msk) { si_arr[base + ctz64(msk)] += wt; msk &= (msk - 1); }
                } else {
                    const double wt = c_weight_[c];
                    while (msk) {
                        const int idx = base + ctz64(msk);
                        neumaier_add(sd_arr[idx], sc_arr[idx], wt);
                        msk &= (msk - 1);
                    }
                }
            }
        }
        for (int l = 0; l < 256; ++l) {
            const double d = exact_int_ ? static_cast<double>(si_arr[l]) : (sd_arr[l] + sc_arr[l]);
            out[l] = {h_arr[l], exact_int_ ? si_arr[l] : 0, d, exact_int_};
        }
#else
        for (int w = 0; w < 4; ++w) {
            evaluate_batch64_strided(soa256.data + w, 4, out.data + w * 64);
        }
#endif
    }

    bool is_feasible(ga::ConstGenes x) const { return evaluate(x).feasible(); }
    std::int64_t satisfied_weight_int(ga::ConstGenes x) const {
        if (!exact_int_) throw std::logic_error("MaxSat::satisfied_weight_int() requires exact integer mode");
        return total_soft_int_ - evaluate(x).soft_unsat_int;
    }
    double satisfied_weight(ga::ConstGenes x) const {
        validate_genes(x, "MaxSat::satisfied_weight genome dimension mismatch");
        if (exact_int_) return static_cast<double>(total_soft_int_ - evaluate(x).soft_unsat_int);
        double sat_d = const_soft_sat_, sat_c = 0.0;
        for (int cl = 0; cl < m_; ++cl) {
            if (c_hard_[cl]) continue;
            for (int k = c_start_[cl]; k < c_start_[cl + 1]; ++k) {
                if (lit_true(c_lits_[k], x)) { neumaier_add(sat_d, sat_c, c_weight_[cl]); break; }
            }
        }
        return sat_d + sat_c;
    }

    std::uint64_t hash(ga::ConstGenes x) const {
        validate_genes(x, "MaxSat::hash genome dimension mismatch");
        std::uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
        for (int v = 0; v < n_; ++v) if (x[v]) h ^= ga::mix64(static_cast<std::uint64_t>(v) + 1);
        return h ? h : 1;
    }

    // Exact Gray-Box Partition Crossover (PX) over the residual bipartite variable-clause CSR:
    // O(n + sum |c|) with zero clique materialization; ignores clauses satisfied by shared variables.
    // Compares per-component non-negative unsatisfied sums lexicographically (no global eps_scale_ bias).
    // Always writes the exact optimal recombination to `out` when `completed == true`, even if it matches a parent.
    MaxSatPxResult partition_crossover_exact(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws,
                                             ga::Budget* budget = nullptr) const {
        validate_ws(ws, "MaxSat::partition_crossover incompatible Workspace");
        validate_genes(a, "MaxSat::partition_crossover genome a dimension mismatch");
        validate_genes(b, "MaxSat::partition_crossover genome b dimension mismatch");
        validate_genes(ga::readonly(out), "MaxSat::partition_crossover output genome dimension mismatch");
        ga::copy(a, out);
        ++ws.px_calls;
        int n_diff = 0;
        for (int v = 0; v < n_; ++v) {
            if (a[v] != b[v]) { ws.comp[v] = -2; ++n_diff; }
            else ws.comp[v] = -1;
        }
        if (n_diff == 0 || m_ == 0) return {true, false, 0};

        const std::uint32_t st = next_stamp(ws);
        const int dp_cap = config_.px_exact_block_limit;
        int num_comps = 0;
        std::uint64_t bfs_ops = 0;
        for (int v = 0; v < n_; ++v) if (ws.comp[v] == -2) {
            if (budget && !budget->tick()) {
                ga::copy(a, out);
                return {false, false, 0};
            }
            int qh = 0, qt = 0, px_cl_cnt = 0;
            ws.bfs_q[qt++] = v;
            ws.comp[v] = num_comps;
            ws.comp_ha[num_comps] = ws.comp_hb[num_comps] = 0;
            ws.comp_sa_int[num_comps] = ws.comp_sb_int[num_comps] = 0;
            double sa_sum = 0.0, sa_c = 0.0, sb_sum = 0.0, sb_c = 0.0;
            while (qh < qt) {
                const int u = ws.bfs_q[qh++];
                auto visit_clause = [&](int c) noexcept -> bool {
                    if (ws.seen_clause[c] == st) return true;
                    ws.seen_clause[c] = st;
                    const int cs = c_start_[c], ce = c_start_[c + 1];
                    bfs_ops += static_cast<std::uint64_t>(ce - cs);
                    if (budget && (bfs_ops >= 64)) {
                        bfs_ops &= 63;
                        if (!budget->tick()) return false;
                    }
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
                    if (shared_sat) return true;
                    if (!sa) {
                        if (c_hard_[c]) ++ws.comp_ha[num_comps];
                        else if (exact_int_) ws.comp_sa_int[num_comps] += c_weight_int_[c];
                        else neumaier_add(sa_sum, sa_c, c_weight_[c]);
                    }
                    if (!sb) {
                        if (c_hard_[c]) ++ws.comp_hb[num_comps];
                        else if (exact_int_) ws.comp_sb_int[num_comps] += c_weight_int_[c];
                        else neumaier_add(sb_sum, sb_c, c_weight_[c]);
                    }
                    for (int k = cs; k < ce; ++k) {
                        const int w = lit_var(c_lits_[k]);
                        if (ws.comp[w] == -2) {
                            ws.comp[w] = num_comps;
                            ws.bfs_q[qt++] = w;
                        }
                    }
                    if (dp_cap >= 2 && qt <= dp_cap) {
                        ws.px_packed[px_cl_cnt++].pm = static_cast<std::uint32_t>(c);
                    }
                    return true;
                };
                for (int idx = pos_start_[u]; idx < pos_start_[u + 1]; ++idx)
                    if (!visit_clause(pos_clauses_[idx])) { ga::copy(a, out); return {false, false, 0}; }
                for (int idx = neg_start_[u]; idx < neg_start_[u + 1]; ++idx)
                    if (!visit_clause(neg_clauses_[idx])) { ga::copy(a, out); return {false, false, 0}; }
            }
            ws.comp_sa[num_comps] = sa_sum + sa_c;
            ws.comp_sb[num_comps] = sb_sum + sb_c;

            const bool use_b = (ws.comp_hb[num_comps] != ws.comp_ha[num_comps])
                ? (ws.comp_hb[num_comps] < ws.comp_ha[num_comps])
                : (exact_int_ ? (ws.comp_sb_int[num_comps] < ws.comp_sa_int[num_comps])
                              : (ws.comp_sb[num_comps] < ws.comp_sa[num_comps]));
            for (int qi = 0; qi < qt; ++qi) {
                const int u = ws.bfs_q[qi];
                out[u] = use_b ? b[u] : a[u];
            }

            if (dp_cap >= 2 && qt >= 2 && qt <= dp_cap && px_cl_cnt > 0) {
                for (int qi = 0; qi < qt; ++qi) ws.px_lidx[ws.bfs_q[qi]] = qi;
                for (int ci = 0; ci < px_cl_cnt; ++ci) {
                    const int c = static_cast<int>(ws.px_packed[ci].pm);
                    std::uint32_t pm = 0, nm = 0;
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int l = c_lits_[k];
                        const int li = ws.px_lidx[lit_var(l)];
                        if (li >= 0) {
                            if (l > 0) pm |= (std::uint32_t(1) << li);
                            else nm |= (std::uint32_t(1) << li);
                        }
                    }
                    ws.px_packed[ci] = {pm, nm, c_weight_int_[c], c_weight_[c], c_hard_[c]};
                }
                for (int qi = 0; qi < qt; ++qi) ws.px_lidx[ws.bfs_q[qi]] = -1;

                std::int64_t best_h = use_b ? ws.comp_hb[num_comps] : ws.comp_ha[num_comps];
                std::int64_t best_si = use_b ? ws.comp_sb_int[num_comps] : ws.comp_sa_int[num_comps];
                double best_sd = use_b ? ws.comp_sb[num_comps] : ws.comp_sa[num_comps];
                int best_mask = -1;
                const std::uint32_t n_masks = std::uint32_t(1) << qt;
                for (std::uint32_t msk = 0; msk < n_masks; ++msk) {
                    bfs_ops += static_cast<std::uint64_t>(px_cl_cnt);
                    if (budget && (bfs_ops >= 64)) {
                        bfs_ops &= 63;
                        if (!budget->tick()) { ga::copy(a, out); return {false, false, 0}; }
                    }
                    std::int64_t ch = 0, csi = 0;
                    double csd = 0.0, csc = 0.0;
                    bool pruned = false;
                    for (int ci = 0; ci < px_cl_cnt; ++ci) {
                        const auto& pc = ws.px_packed[ci];
                        if (((msk & pc.pm) == 0U) && (((~msk) & pc.nm) == 0U)) {
                            if (pc.hard) {
                                if (++ch > best_h) { pruned = true; break; }
                            } else if (exact_int_) {
                                csi += pc.wi;
                                if (ch == best_h && csi >= best_si) { pruned = true; break; }
                            } else {
                                neumaier_add(csd, csc, pc.wd);
                            }
                        }
                    }
                    if (pruned) continue;
                    const double tot_d = csd + csc;
                    const bool better = (ch != best_h) ? (ch < best_h)
                                                       : (exact_int_ ? (csi < best_si) : (tot_d < best_sd));
                    if (better) {
                        best_h = ch;
                        best_si = csi;
                        best_sd = tot_d;
                        best_mask = static_cast<int>(msk);
                    }
                }
                ++ws.px_block_solves;
                if (best_mask >= 0) {
                    for (int qi = 0; qi < qt; ++qi) out[ws.bfs_q[qi]] = (best_mask >> qi) & 1;
                }
            }
            ++num_comps;
        }

        ws.px_components += static_cast<std::uint64_t>(num_comps);
        bool eq_a = true, eq_b = true;
        for (int v = 0; v < n_; ++v) {
            if (out[v] != a[v]) eq_a = false;
            if (out[v] != b[v]) eq_b = false;
        }
        const bool distinct = (!eq_a && !eq_b);
        if (distinct) ++ws.px_success;
        return {true, distinct, num_comps};
    }

    // Convenience wrapper returning true iff PX completed AND produced an offspring distinct from both parents.
    // Note: `out` always contains the exact optimal recombination whenever PX completes (even if it equals a or b).
    bool partition_crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws,
                             ga::Budget* budget = nullptr) const {
        return partition_crossover_exact(a, b, out, ws, budget).distinct_from_parents;
    }
    bool partition_crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out) {
        return partition_crossover(a, b, out, default_ws_, nullptr);
    }

    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        validate_ws(ws, "MaxSat::recombine incompatible Workspace");
        validate_genes(a, "MaxSat::recombine genome a dimension mismatch");
        validate_genes(b, "MaxSat::recombine genome b dimension mismatch");
        validate_genes(ga::readonly(out), "MaxSat::recombine output genome dimension mismatch");
        if (config_.partition_crossover && partition_crossover(a, b, out, ws, &budget)) {
            return;
        }
        for (int v = 0; v < n_; ++v) {
            int bit = (rng.next() & 1) ? a[v] : b[v];
            if (rng.unit() < config_.mutation) bit ^= 1;
            out[v] = bit;
        }
    }

    // Initialize incremental local-search state in `ws` for assignment `x` in O(n + sum |c|).
    bool init_local_state(ga::ConstGenes x, Workspace& ws, ga::Budget* budget = nullptr) const {
        validate_ws(ws, "MaxSat::init_local_state incompatible Workspace");
        validate_genes(x, "MaxSat::init_local_state genome dimension mismatch");
        std::fill(ws.hard_gain.begin(), ws.hard_gain.end(), 0);
        std::fill(ws.soft_gain_int.begin(), ws.soft_gain_int.end(), 0);
        std::fill(ws.soft_gain.begin(), ws.soft_gain.end(), 0.0);
        std::fill(ws.good_pos.begin(), ws.good_pos.end(), -1);
        std::fill(ws.tabu.begin(), ws.tabu.end(), 0);
        ws.hard_unsat_cnt = 0;
        ws.soft_unsat_cnt = 0;
        ws.good_cnt = 0;

        std::uint64_t h_unsat = const_hard_unsat_;
        std::int64_t s_unsat_i = const_soft_unsat_int_;
        double s_unsat_d = const_soft_unsat_, s_comp = 0.0;

        for (int c = 0; c < m_; ++c) {
            if (budget && (c & 31) == 0 && !budget->tick()) return false;
            ws.hard_unsat_pos[c] = -1;
            ws.soft_unsat_pos[c] = -1;
            int sc = 0, sx = 0;
            for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                const int l = c_lits_[k];
                if (lit_true(l, x)) { ++sc; sx ^= lit_var(l); }
            }
            ws.sat_count[c] = sc;
            ws.sat_xor[c] = sx;
            if (sc > 0) {
                if (sc == 1) {
                    if (c_hard_[c]) ws.hard_gain[sx] += 1;
                    else if (exact_int_) ws.soft_gain_int[sx] += c_weight_int_[c];
                }
            } else {
                if (c_hard_[c]) {
                    ++h_unsat;
                    list_push(ws.hard_unsat_list, ws.hard_unsat_pos, ws.hard_unsat_cnt, c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) ws.hard_gain[lit_var(c_lits_[k])] -= 1;
                } else {
                    if (exact_int_) s_unsat_i += c_weight_int_[c];
                    else neumaier_add(s_unsat_d, s_comp, c_weight_[c]);
                    list_push(ws.soft_unsat_list, ws.soft_unsat_pos, ws.soft_unsat_cnt, c);
                    if (exact_int_) {
                        for (int k = c_start_[c]; k < c_start_[c + 1]; ++k)
                            ws.soft_gain_int[lit_var(c_lits_[k])] -= c_weight_int_[c];
                    }
                }
            }
        }
        if (exact_int_) s_unsat_d = static_cast<double>(s_unsat_i);
        else s_unsat_d += s_comp;
        ws.cur_cost = {h_unsat, s_unsat_i, s_unsat_d, exact_int_};
        if (!exact_int_) {
            for (int v = 0; v < n_; ++v) recompute_float_gain(x, ws, v);
        } else {
            for (int v = 0; v < n_; ++v) sync_good(ws, v);
        }
        return true;
    }

    // Apply single-variable flip on `x` and update all incremental invariants in `ws`.
    // Cost: O(sum_{c in inc(v)} |c|) in exact_int mode; drift-free per-neighbor recomputation in float mode.
    void apply_flip(ga::Genes x, int v, Workspace& ws) const {
        validate_ws(ws, "MaxSat::apply_flip incompatible Workspace");
        validate_genes(ga::readonly(x), "MaxSat::apply_flip genome dimension mismatch");
        if (v < 0 || v >= n_) throw std::invalid_argument("MaxSat::apply_flip variable out of range");
        const int old_val = x[v];
        x[v] = old_val ^ 1;
        ws.cur_cost.hard_unsat = static_cast<std::uint64_t>(static_cast<std::int64_t>(ws.cur_cost.hard_unsat) + ws.hard_gain[v]);
        ws.hard_gain[v] = -ws.hard_gain[v];
        if (exact_int_) {
            ws.cur_cost.soft_unsat_int += ws.soft_gain_int[v];
            ws.cur_cost.soft_unsat = static_cast<double>(ws.cur_cost.soft_unsat_int);
            ws.soft_gain_int[v] = -ws.soft_gain_int[v];
            sync_good(ws, v);
        }

        const int make_s = (old_val == 0) ? pos_start_[v] : neg_start_[v];
        const int make_e = (old_val == 0) ? pos_start_[v + 1] : neg_start_[v + 1];
        for (int idx = make_s; idx < make_e; ++idx) {
            const int c = (old_val == 0) ? pos_clauses_[idx] : neg_clauses_[idx];
            const int prev_sc = ws.sat_count[c]++;
            const int prev_sole = ws.sat_xor[c];
            ws.sat_xor[c] = prev_sole ^ v;
            if (prev_sc == 0) {
                if (c_hard_[c]) {
                    list_pop(ws.hard_unsat_list, ws.hard_unsat_pos, ws.hard_unsat_cnt, c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (u != v) { ws.hard_gain[u] += 1; sync_good(ws, u); }
                    }
                } else {
                    list_pop(ws.soft_unsat_list, ws.soft_unsat_pos, ws.soft_unsat_cnt, c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (u == v) continue;
                        if (exact_int_) { ws.soft_gain_int[u] += c_weight_int_[c]; sync_good(ws, u); }
                        else recompute_float_gain(ga::readonly(x), ws, u);
                    }
                }
            } else if (prev_sc == 1) {
                const int u = prev_sole;
                if (c_hard_[c]) { ws.hard_gain[u] -= 1; sync_good(ws, u); }
                else if (exact_int_) { ws.soft_gain_int[u] -= c_weight_int_[c]; sync_good(ws, u); }
                else recompute_float_gain(ga::readonly(x), ws, u);
            }
        }

        const int brk_s = (old_val == 1) ? pos_start_[v] : neg_start_[v];
        const int brk_e = (old_val == 1) ? pos_start_[v + 1] : neg_start_[v + 1];
        for (int idx = brk_s; idx < brk_e; ++idx) {
            const int c = (old_val == 1) ? pos_clauses_[idx] : neg_clauses_[idx];
            const int next_sc = --ws.sat_count[c];
            const int next_xor = (ws.sat_xor[c] ^= v);
            if (next_sc == 0) {
                if (c_hard_[c]) {
                    list_push(ws.hard_unsat_list, ws.hard_unsat_pos, ws.hard_unsat_cnt, c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (u != v) { ws.hard_gain[u] -= 1; sync_good(ws, u); }
                    }
                } else {
                    list_push(ws.soft_unsat_list, ws.soft_unsat_pos, ws.soft_unsat_cnt, c);
                    for (int k = c_start_[c]; k < c_start_[c + 1]; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (u == v) continue;
                        if (exact_int_) { ws.soft_gain_int[u] -= c_weight_int_[c]; sync_good(ws, u); }
                        else recompute_float_gain(ga::readonly(x), ws, u);
                    }
                }
            } else if (next_sc == 1) {
                const int u = next_xor;
                if (c_hard_[c]) { ws.hard_gain[u] += 1; sync_good(ws, u); }
                else if (exact_int_) { ws.soft_gain_int[u] += c_weight_int_[c]; sync_good(ws, u); }
                else recompute_float_gain(ga::readonly(x), ws, u);
            }
        }
        if (!exact_int_) {
            recompute_float_gain(ga::readonly(x), ws, v);
            double s_u = const_soft_unsat_, s_c = 0.0;
            for (int i = 0; i < ws.soft_unsat_cnt; ++i) neumaier_add(s_u, s_c, c_weight_[ws.soft_unsat_list[i]]);
            ws.cur_cost.soft_unsat = s_u + s_c;
        }
    }

    // Incremental WalkSAT / Tabu search using O(|good_vars|) improving-variable selection (no O(n) global scan).
    void improve(ga::Genes x, MaxSatCost& score, Workspace& ws, ga::Random& rng, ga::Budget& budget) const {
        validate_ws(ws, "MaxSat::improve incompatible Workspace");
        validate_genes(ga::readonly(x), "MaxSat::improve genome dimension mismatch");
        if (m_ == 0 || budget.stopped()) { score = evaluate(ga::readonly(x)); return; }
        if (!init_local_state(ga::readonly(x), ws, &budget)) { score = evaluate(ga::readonly(x)); return; }

        MaxSatCost best_cost = ws.cur_cost;
        std::copy(x.begin(), x.end(), ws.bfs_q.begin());

        const int max_steps = std::max(16, std::min(config_.max_flips, n_ * 4));
        for (int step = 1; step <= max_steps && (ws.hard_unsat_cnt > 0 || ws.soft_unsat_cnt > 0); ++step) {
            if (!budget.tick()) break;
            int chosen = -1;
            auto consider_good = [&](int v) noexcept {
                bool allowed = (ws.tabu[v] <= step);
                if (!allowed) {
                    const std::uint64_t nh = static_cast<std::uint64_t>(static_cast<std::int64_t>(ws.cur_cost.hard_unsat) + ws.hard_gain[v]);
                    if (nh != best_cost.hard_unsat) allowed = (nh < best_cost.hard_unsat);
                    else allowed = exact_int_ ? (ws.cur_cost.soft_unsat_int + ws.soft_gain_int[v] < best_cost.soft_unsat_int)
                                              : (ws.cur_cost.soft_unsat + ws.soft_gain[v] < best_cost.soft_unsat);
                }
                if (allowed && (chosen < 0 || gain_better(ws, v, chosen))) chosen = v;
            };
            if (ws.good_cnt <= 48) {
                for (int idx = 0; idx < ws.good_cnt; ++idx) consider_good(ws.good_list[idx]);
            } else {
                // Best from Multiple Selection (BMS, Cai 2015): O(1) bounded selection when many improving vars exist.
                for (int s = 0; s < 32; ++s) consider_good(ws.good_list[rng.index(std::size_t(ws.good_cnt))]);
            }
            if (chosen < 0) {
                const int uc = (ws.hard_unsat_cnt > 0)
                    ? ws.hard_unsat_list[rng.index(std::size_t(ws.hard_unsat_cnt))]
                    : ws.soft_unsat_list[rng.index(std::size_t(ws.soft_unsat_cnt))];
                const int cs = c_start_[uc], ce = c_start_[uc + 1];
                if (rng.unit() < config_.walk_noise) {
                    chosen = lit_var(c_lits_[cs + int(rng.index(std::size_t(ce - cs)))]);
                } else {
                    for (int k = cs; k < ce; ++k) {
                        const int u = lit_var(c_lits_[k]);
                        if (ws.tabu[u] <= step && (chosen < 0 || gain_better(ws, u, chosen))) chosen = u;
                    }
                    if (chosen < 0) chosen = lit_var(c_lits_[cs + int(rng.index(std::size_t(ce - cs)))]);
                }
            }
            apply_flip(x, chosen, ws);
            ws.tabu[chosen] = step + config_.tabu_tenure + int(rng.index(3));
            ++ws.flips;
            if (ws.cur_cost < best_cost) {
                best_cost = ws.cur_cost;
                std::copy(x.begin(), x.end(), ws.bfs_q.begin());
            }
        }

        std::copy(ws.bfs_q.begin(), ws.bfs_q.end(), x.begin());
        score = evaluate(ga::readonly(x));
    }
    void improve(ga::Genes x, MaxSatCost& score, ga::Random& rng, ga::Budget& budget) {
        improve(x, score, default_ws_, rng, budget);
    }
};

} // namespace problems
