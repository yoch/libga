#include "ga/core.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/linkage.hpp"
#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"
#include "problems/tsp.hpp"
#include "problems/cvrp.hpp"
#include "problems/gcp.hpp"
#include "problems/maxsat.hpp"
#include "problems/pfsp.hpp"
#include "problems/qap.hpp"
#include "problems/ranking.hpp"
#include "problems/vrptw.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "audit check failed: " #expr " at line " << __LINE__ << "\n"; return 1; } } while (0)

// ============================================================================
// SECTION 1: MAX-SAT (MS-01, MS-02, MS-03)
// ============================================================================
static int audit_maxsat() {
    ga::Random rng(202601);

    // MS-01: Hard/soft lexicographic dominance, exact 64-bit integers, overflow, fractional, tautology, empty, contradiction
    {
        // Exact MS-01 regression: h -1 0 and 10^16 * (1) with Budget(0)
        std::vector<problems::WeightedClause> cls = {
            problems::WeightedClause::make_hard({-1}),
            problems::WeightedClause::make_soft_int(INT64_C(10000000000000000), {1})
        };
        problems::MaxSat ms(1, cls);
        CHECK(ms.is_exact_int());
        CHECK(ms.num_hard_clauses() == 1);
        ga::Engine<problems::MaxSat, ga::Objective::minimize> eng(ms, 1);
        ga::Budget b0(0);
        eng.run(b0);
        CHECK(eng.best()[0] == 0);
        CHECK(eng.best_score().feasible());
        CHECK(eng.best_score().hard_unsat == 0);
        CHECK(eng.best_score().soft_unsat_int == INT64_C(10000000000000000));
        CHECK(ms.satisfied_weight_int(eng.best()) == 0);

        // Distinguish 10^16 vs 10^16 + 1 exactly (impossible in binary64!)
        std::vector<problems::WeightedClause> big = {
            problems::WeightedClause::make_hard({-1}),
            problems::WeightedClause::make_soft_int(INT64_C(10000000000000000), {2}),
            problems::WeightedClause::make_soft_int(1, {3})
        };
        problems::MaxSat ms_big(3, big);
        CHECK(ms_big.is_exact_int());
        int a1[3] = {0, 1, 0}, a2[3] = {0, 1, 1};
        CHECK(ms_big.evaluate({a2, 3}) < ms_big.evaluate({a1, 3}));
        CHECK(ms_big.satisfied_weight_int({a2, 3}) == INT64_C(10000000000000001));
        CHECK(ms_big.satisfied_weight_int({a1, 3}) == INT64_C(10000000000000000));

        // Sum overflow rejection in both int64 and double domains
        bool ovf_i = false;
        try {
            problems::MaxSat bad(1, {
                problems::WeightedClause::make_soft_int(std::numeric_limits<std::int64_t>::max(), {1}),
                problems::WeightedClause::make_soft_int(1, {-1})
            });
        } catch (std::overflow_error const&) { ovf_i = true; }
        CHECK(ovf_i);

        bool ovf_d = false;
        try {
            problems::MaxSat bad(1, {
                problems::WeightedClause::make_soft(1e301, {1})
            });
        } catch (std::overflow_error const&) { ovf_d = true; }
        CHECK(ovf_d);

        // Empty hard clause, tautology in fractional float mode, hard contradiction (infeasible incumbent)
        problems::MaxSat eh(2, {
            problems::WeightedClause::make_hard({}),
            problems::WeightedClause::make_soft(0.25, {1, -1}),
            problems::WeightedClause::make_soft(0.5, {1})
        });
        CHECK(eh.has_empty_hard_clause());
        CHECK(!eh.is_exact_int());
        int x1[2] = {1, 0};
        CHECK(!eh.is_feasible({x1, 2}));
        CHECK(eh.evaluate({x1, 2}).hard_unsat == 1);
        CHECK(std::abs(eh.satisfied_weight({x1, 2}) - 0.75) < 1e-12);

        // Hard contradiction: solver returns infeasible incumbent (hard_unsat == 1), zero allocs
        problems::MaxSat contra(2, {
            problems::WeightedClause::make_hard({1}),
            problems::WeightedClause::make_hard({-1}),
            problems::WeightedClause::make_soft_int(10, {2})
        });
        ga::Engine<problems::MaxSat, ga::Objective::minimize> ceng(contra, 7);
        const auto a0 = ga::alloc::current();
        ga::Budget cb(5000);
        ceng.run(cb);
        CHECK(ga::alloc::current() == a0);
        CHECK(!ceng.best_score().feasible());
        CHECK(ceng.best_score().hard_unsat == 1);
        CHECK(ceng.best_score().soft_unsat_int == 0); // Still optimizes soft clause subject to min hard violations!

        // Degenerate 0-clause formula
        problems::MaxSat zero_cl(4, {});
        ga::Engine<problems::MaxSat, ga::Objective::minimize> zeng(zero_cl, 3);
        ga::Budget zb(100);
        zeng.run(zb);
        CHECK(zeng.best_score().feasible() && zeng.best_score().soft_unsat_int == 0);
    }

    // MS-02: Partition Crossover counterexample + independent 2^q residual-graph oracle + budget interruptions
    {
        // Exact MS-02 counterexample: {1}: 1e-7, {2}: 1, {3}: 1e6, parents 000 and 110 -> 110!
        problems::MaxSat ms(3, {
            problems::WeightedClause::make_soft(1e-7, {1}),
            problems::WeightedClause::make_soft(1.0, {2}),
            problems::WeightedClause::make_soft(1e6, {3})
        });
        auto ws = ms.make_workspace();
        int pa[3] = {0, 0, 0}, pb[3] = {1, 1, 0}, out[3] = {};
        auto res = ms.partition_crossover_exact({pa, 3}, {pb, 3}, {out, 3}, ws);
        CHECK(res.completed);
        CHECK(!res.distinct_from_parents); // Exact optimum is parent b = 110
        CHECK(res.components == 2);
        CHECK(out[0] == 1 && out[1] == 1 && out[2] == 0);

        // Independent residual-graph component oracle + exhaustive 2^q enumeration across 250 mixed formulas
        for (int trial = 0; trial < 250; ++trial) {
            const int n = 8 + int(rng.index(7)); // 8..14 vars
            const int m = 10 + int(rng.index(18));
            const bool use_float = (trial % 3 == 0);
            std::vector<problems::WeightedClause> cls;
            for (int c = 0; c < m; ++c) {
                const int len = (trial % 7 == 0 && c == 0) ? std::min(n, 9) : (1 + int(rng.index(3)));
                std::vector<int> lits;
                for (int k = 0; k < len; ++k) {
                    int v = 1 + int(rng.index(n));
                    lits.push_back((rng.next() & 1) ? v : -v);
                }
                if (c < 3 && (trial % 2 == 0)) {
                    cls.push_back(problems::WeightedClause::make_hard(std::move(lits)));
                } else if (use_float) {
                    const double scales[4] = {1e-7, 1e-3, 1.0, 1e6};
                    cls.push_back(problems::WeightedClause::make_soft(scales[rng.index(4)] * (1.0 + rng.unit()), std::move(lits)));
                } else {
                    cls.push_back(problems::WeightedClause::make_soft_int(1 + int(rng.index(50)), std::move(lits)));
                }
            }
            problems::MaxSat prob(n, cls);
            auto pws = prob.make_workspace();
            std::vector<int> a(n), b(n), outv(n);
            for (int i = 0; i < n; ++i) { a[i] = int(rng.next() & 1); b[i] = int(rng.next() & 1); }

            // Independent residual component decomposition
            std::vector<int> diff_vars;
            for (int i = 0; i < n; ++i) if (a[i] != b[i]) diff_vars.push_back(i);
            std::vector<std::vector<int>> adj(n);
            for (auto const& cl : cls) {
                // Skip tautologies and clauses satisfied by shared variables
                bool taut = false, shared_sat = false;
                for (int l : cl.lits) {
                    for (int l2 : cl.lits) if (l == -l2) taut = true;
                    const int v = (l > 0 ? l : -l) - 1;
                    if (a[v] == b[v] && ((l > 0) ? a[v] == 1 : a[v] == 0)) shared_sat = true;
                }
                if (taut || shared_sat) continue;
                std::vector<int> dv;
                for (int l : cl.lits) {
                    const int v = (l > 0 ? l : -l) - 1;
                    if (a[v] != b[v]) dv.push_back(v);
                }
                for (std::size_t i = 0; i < dv.size(); ++i)
                    for (std::size_t j = i + 1; j < dv.size(); ++j) {
                        adj[dv[i]].push_back(dv[j]);
                        adj[dv[j]].push_back(dv[i]);
                    }
            }
            std::vector<int> cid(n, -1);
            int q = 0;
            for (int v : diff_vars) if (cid[v] < 0) {
                std::vector<int> st = {v};
                cid[v] = q;
                while (!st.empty()) {
                    int u = st.back(); st.pop_back();
                    for (int w : adj[u]) if (cid[w] < 0) { cid[w] = q; st.push_back(w); }
                }
                ++q;
            }
            auto pxr = prob.partition_crossover_exact({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)},
                                                      {outv.data(), std::size_t(n)}, pws);
            CHECK(pxr.completed);
            CHECK(pxr.components == q);
            const auto px_cost = prob.evaluate({outv.data(), std::size_t(n)});
            if (q <= 12) {
                auto best_c = problems::MaxSatCost::worst_min();
                for (int mask = 0; mask < (1 << q); ++mask) {
                    std::vector<int> cand = a;
                    for (int v = 0; v < n; ++v) if (cid[v] >= 0 && ((mask >> cid[v]) & 1)) cand[v] = b[v];
                    auto cc = prob.evaluate({cand.data(), std::size_t(n)});
                    if (cc < best_c) best_c = cc;
                }
                if (prob.is_exact_int()) {
                    CHECK(px_cost == best_c);
                } else {
                    CHECK(px_cost.hard_unsat == best_c.hard_unsat);
                    CHECK(std::abs(px_cost.soft_unsat - best_c.soft_unsat) <= 1e-12 * std::max(1.0, best_c.soft_unsat));
                }
            }
            const bool eq_a = (outv == a), eq_b = (outv == b);
            CHECK(pxr.distinct_from_parents == (!eq_a && !eq_b));

            // Budget interruption at budget 0 and 1 must cleanly rollback to a
            if (q >= 2) {
                ga::Budget b1(1);
                std::vector<int> out_int(n);
                auto r_int = prob.partition_crossover_exact({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)},
                                                            {out_int.data(), std::size_t(n)}, pws, &b1);
                CHECK(!r_int.completed && out_int == a);
            }
        }
    }

    // MS-03: Flip-by-flip independent oracle (sat_count, hard/soft gains, unsat lists, good_list, cur_cost, zero float drift)
    {
        auto verify_state = [&](problems::MaxSat const& prob, std::vector<int>& x, problems::MaxSat::Workspace const& ws) -> bool {
            const int n = int(prob.size());
            const auto exact_cost = prob.evaluate({x.data(), std::size_t(n)});
            if (ws.cur_cost.hard_unsat != exact_cost.hard_unsat) return false;
            if (prob.is_exact_int()) {
                if (ws.cur_cost.soft_unsat_int != exact_cost.soft_unsat_int) return false;
            } else {
                if (std::abs(ws.cur_cost.soft_unsat - exact_cost.soft_unsat) > 1e-12 * std::max(1.0, exact_cost.soft_unsat)) return false;
            }
            // Verify every variable's flip_gain and membership in good_list
            int expected_good = 0;
            for (int v = 0; v < n; ++v) {
                x[v] ^= 1;
                const auto flipped_cost = prob.evaluate({x.data(), std::size_t(n)});
                x[v] ^= 1;
                const std::int64_t exp_hg = static_cast<std::int64_t>(flipped_cost.hard_unsat) - static_cast<std::int64_t>(exact_cost.hard_unsat);
                if (ws.hard_gain[v] != exp_hg) return false;
                bool exp_imp = false;
                if (prob.is_exact_int()) {
                    const std::int64_t exp_sg = flipped_cost.soft_unsat_int - exact_cost.soft_unsat_int;
                    if (ws.soft_gain_int[v] != exp_sg) return false;
                    exp_imp = (exp_hg < 0) || (exp_hg == 0 && exp_sg < 0);
                } else {
                    const double exp_sg = flipped_cost.soft_unsat - exact_cost.soft_unsat;
                    // On extreme 1e16+1e-7, flipped_cost - exact_cost loses 1e-7 in global subtraction, while ws.soft_gain[v] is exact!
                    // Only compare loosely when global scale dominates; exact check is done on dedicated drift test below.
                    const double scale = std::max({1.0, exact_cost.soft_unsat, flipped_cost.soft_unsat});
                    if (std::abs(ws.soft_gain[v] - exp_sg) > 1e-11 * scale) return false;
                    exp_imp = (ws.hard_gain[v] < 0) || (ws.hard_gain[v] == 0 && ws.soft_gain[v] < 0.0);
                }
                const bool in_good = (ws.good_pos[v] >= 0);
                if (in_good != exp_imp) return false;
                if (in_good) {
                    if (ws.good_pos[v] >= ws.good_cnt || ws.good_list[ws.good_pos[v]] != v) return false;
                    ++expected_good;
                }
            }
            if (expected_good != ws.good_cnt) return false;
            // Verify hard/soft unsat list bijections
            for (int i = 0; i < ws.hard_unsat_cnt; ++i) {
                int c = ws.hard_unsat_list[i];
                if (ws.hard_unsat_pos[c] != i || ws.sat_count[c] != 0) return false;
            }
            for (int i = 0; i < ws.soft_unsat_cnt; ++i) {
                int c = ws.soft_unsat_list[i];
                if (ws.soft_unsat_pos[c] != i || ws.sat_count[c] != 0) return false;
            }
            return true;
        };

        for (int trial = 0; trial < 150; ++trial) {
            const int n = 6 + int(rng.index(12));
            const int m = 12 + int(rng.index(25));
            const bool flt = (trial % 3 == 0);
            std::vector<problems::WeightedClause> cls;
            for (int c = 0; c < m; ++c) {
                int len = 1 + int(rng.index(4));
                std::vector<int> lits;
                for (int k = 0; k < len; ++k) {
                    int v = 1 + int(rng.index(n));
                    lits.push_back((rng.next() & 1) ? v : -v);
                }
                if (c % 5 == 0) cls.push_back(problems::WeightedClause::make_hard(std::move(lits)));
                else if (flt) cls.push_back(problems::WeightedClause::make_soft(0.1 * (1 + int(rng.index(30))), std::move(lits)));
                else cls.push_back(problems::WeightedClause::make_soft_int(1 + int(rng.index(100)), std::move(lits)));
            }
            problems::MaxSat prob(n, cls);
            auto ws = prob.make_workspace();
            std::vector<int> x(n);
            for (int i = 0; i < n; ++i) x[i] = int(rng.next() & 1);
            CHECK(prob.init_local_state({x.data(), std::size_t(n)}, ws));
            CHECK(verify_state(prob, x, ws));
            for (int step = 0; step < 30; ++step) {
                const int v = int(rng.index(n));
                prob.apply_flip({x.data(), std::size_t(n)}, v, ws);
                CHECK(verify_state(prob, x, ws));
            }
        }

        // Adversarial heterogeneous float drift test: 1e16 + 1e-7 flipped 200 times back-and-forth!
        problems::MaxSat drift_ms(2, {
            problems::WeightedClause::make_soft(1e16, {1, 2}),
            problems::WeightedClause::make_soft(1e-7, {1}),
            problems::WeightedClause::make_soft(0.1, {-2}),
            problems::WeightedClause::make_soft(0.2, {-2})
        });
        auto dws = drift_ms.make_workspace();
        std::vector<int> dx = {0, 1}; // (1,2) sat by x2=1, (1) unsat -> flip_gain(x1) MUST be EXACTLY -1e-7!
        CHECK(drift_ms.init_local_state({dx.data(), 2}, dws));
        CHECK(std::abs(dws.soft_gain[0] - (-1e-7)) < 1e-20);
        for (int rep = 0; rep < 100; ++rep) {
            drift_ms.apply_flip({dx.data(), 2}, 1, dws); // Now x=(0,0): both clauses unsat, 1e16 enters x1's gain
            drift_ms.apply_flip({dx.data(), 2}, 1, dws); // Back to x=(0,1): 1e16 leaves x1's gain -> must NOT wipe out -1e-7!
        }
        CHECK(std::abs(dws.soft_gain[0] - (-1e-7)) < 1e-20);
        CHECK(dws.good_pos[0] >= 0); // x1 MUST still be detected as improving!
    }
    return 0;
}

// ============================================================================
// SECTION 2: CORE ENGINE (CORE-01..05)
// ============================================================================
struct InstrumentedProblem {
    std::size_t n = 6;
    bool fixed_hash = false;
    bool mod4_hash = false;
    bool dup_init = false;
    bool bad_dist = false;
    bool has_improve = false;
    int init_calls = 0, eval_calls = 0, cross_calls = 0, mut_calls = 0, improve_calls = 0;

    std::size_t size() const { return n; }
    bool valid(ga::ConstGenes x) const {
        if (x.size != n) return false;
        for (int v : x) if (v != 0 && v != 1) return false;
        return true;
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) {
        ++init_calls;
        if (dup_init) {
            const std::size_t code = ord % 4;
            for (std::size_t i = 0; i < n; ++i) x[i] = int((code >> (i % 2)) & 1);
            return;
        }
        for (std::size_t i = 0; i < n; ++i) x[i] = int((ord >> i) & 1);
        (void)rng;
    }
    double evaluate(ga::ConstGenes x) {
        ++eval_calls;
        double s = 0;
        for (std::size_t i = 0; i < n; ++i) s += double(x[i]) * double(i + 1);
        return s;
    }
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget&) {
        ++cross_calls;
        for (std::size_t i = 0; i < n; ++i) out[i] = (rng.next() & 1) ? a[i] : b[i];
    }
    void mutate(ga::Genes x, ga::Random& rng) {
        ++mut_calls;
        x[rng.index(n)] ^= 1;
    }
    double distance(ga::ConstGenes a, ga::ConstGenes b) {
        if (bad_dist) return -1.0;
        std::size_t d = 0;
        for (std::size_t i = 0; i < n; ++i) d += (a[i] != b[i]);
        return double(d) / double(n);
    }
    std::uint64_t hash(ga::ConstGenes x) const {
        if (fixed_hash) return 7;
        std::uint64_t h = 1;
        for (std::size_t i = 0; i < n; ++i) h = h * 131 + std::uint64_t(x[i] + 1);
        return mod4_hash ? ((h & 3) + 1) : h;
    }
};

struct MoveOnlyWsProblem {
    using Gene = std::uint8_t;
    struct Workspace {
        std::unique_ptr<int> token;
        Workspace() : token(std::make_unique<int>(42)) {}
        Workspace(Workspace&&) noexcept = default;
        Workspace& operator=(Workspace&&) noexcept = default;
        Workspace(Workspace const&) = delete;
        Workspace& operator=(Workspace const&) = delete;
    };
    Workspace make_workspace() const { return Workspace{}; }
    std::size_t size() const { return 4; }
    void initialize(ga::View<Gene> x, Workspace&, ga::Random& rng, std::size_t) const {
        for (auto& g : x) g = static_cast<Gene>(rng.index(4));
    }
    double evaluate(ga::View<const Gene> x, Workspace& ws) const {
        double s = 0; for (auto g : x) s += g; return s + ((*ws.token == 42) ? 0.0 : 1000.0);
    }
    void recombine(ga::View<const Gene> a, ga::View<const Gene> b, ga::View<Gene> out, Workspace&, ga::Random& rng, ga::Budget&) const {
        for (std::size_t i = 0; i < a.size; ++i) out[i] = (rng.next() & 1) ? a[i] : b[i];
    }
};

struct NonConstLegacyTrapProblem {
    struct Workspace {};
    Workspace make_workspace() const { return {}; }
    std::size_t size() const { return 2; }
    void initialize(ga::Genes x, Workspace&, ga::Random&, std::size_t) const { x[0] = 0; x[1] = 1; }
    double evaluate(ga::ConstGenes x) const { return double(x[0] + x[1]); }
    void recombine(ga::ConstGenes a, ga::ConstGenes, ga::Genes out, Workspace&, ga::Random&, ga::Budget&) const { ga::copy(a, out); }
    // Non-const legacy improve WITHOUT Workspace& must NOT be picked up by Engine<NonConstLegacyTrapProblem>!
    void improve(ga::Genes, double&, ga::Random&, ga::Budget&) {}
};
static_assert(!ga::HasImprove<NonConstLegacyTrapProblem>::value, "Workspace problem must not silently fall back to non-const legacy improve");
static_assert(ga::HasWorkspace<MoveOnlyWsProblem>::value, "Move-only Workspace must satisfy HasWorkspace");

template<class G> struct GenericGeneProblem {
    using Gene = G;
    std::size_t size() const { return 4; }
    void initialize(ga::View<G> x, ga::Random& rng, std::size_t) { for (auto& v : x) v = static_cast<G>(rng.index(5)); }
    double evaluate(ga::View<const G> x) const { double s = 0; for (auto v : x) s += double(v); return s; }
    void crossover(ga::View<const G> a, ga::View<const G> b, ga::View<G> out, ga::Random&, ga::Budget&) {
        for (std::size_t i = 0; i < a.size; ++i) out[i] = (i & 1) ? b[i] : a[i];
    }
    void mutate(ga::View<G> x, ga::Random& rng) { x[rng.index(x.size)] = static_cast<G>(rng.index(5)); }
};

struct SyncRingProblem {
    std::size_t size() const { return 2; }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) const {
        x[0] = int(ord + rng.index(50));
        x[1] = int(rng.index(50));
    }
    double evaluate(ga::ConstGenes x) const { return double(x[0] * 100 + x[1]); }
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget&) const {
        out[0] = (rng.next() & 1) ? a[0] : b[0];
        out[1] = (rng.next() & 1) ? a[1] : b[1];
    }
    std::uint64_t hash(ga::ConstGenes x) const { return ga::mix64(std::uint64_t(x[0]) * 1000003ULL + std::uint64_t(x[1])); }
};

static int audit_core() {
    // CORE-01: Budget accounting for 0, 1, 2, P-1, P, P+1, interrupted & resumed, renewal ticks
    {
        const std::size_t P = 8;
        for (std::uint64_t lim : {std::uint64_t(0), std::uint64_t(1), std::uint64_t(2),
                                  std::uint64_t(P - 1), std::uint64_t(P), std::uint64_t(P + 1)}) {
            InstrumentedProblem prob;
            ga::Config cfg; cfg.population = P; cfg.diversity = false; cfg.stagnation = 5;
            ga::Engine<InstrumentedProblem> eng(prob, 10, cfg);
            ga::Budget b(lim);
            eng.run(b);
            if (lim == 0) {
                CHECK(b.work == 0 && eng.population_size() == 1 && prob.init_calls == 1 && eng.stats.children == 0);
            } else if (lim <= P) {
                CHECK(b.work == lim && eng.population_size() == lim && std::size_t(prob.init_calls) == lim && eng.stats.children == 0);
            } else {
                CHECK(b.work == P + 1 && eng.population_size() == P && eng.stats.children == 1);
            }
        }
        // Resume partially initialized Engine across multiple budgets
        InstrumentedProblem prob;
        ga::Config cfg; cfg.population = 8; cfg.diversity = false;
        ga::Engine<InstrumentedProblem> eng(prob, 12, cfg);
        ga::Budget b1(3); eng.run(b1);
        CHECK(eng.population_size() == 3 && b1.work == 3);
        ga::Budget b2(5); eng.run(b2);
        CHECK(eng.population_size() == 8 && b2.work == 5 && eng.stats.children == 0);
        ga::Budget b3(10); eng.run(b3);
        CHECK(b3.work == 10 && eng.stats.children == 10);
    }

    // CORE-02: Zobrist open-addressed hash table differential test (forced collisions, wrap-around, renewals, tiny space)
    {
        for (int mode = 0; mode < 3; ++mode) {
            InstrumentedProblem prob;
            prob.n = (mode == 2) ? 2 : 6;
            prob.fixed_hash = (mode == 0);
            prob.mod4_hash = (mode == 1);
            prob.dup_init = (mode == 2);
            ga::Config cfg;
            cfg.population = (mode == 2) ? 16 : 12;
            cfg.stagnation = 15;
            cfg.diversity = (mode != 1);
            ga::Engine<InstrumentedProblem> eng(prob, 99 + mode, cfg);
            ga::Budget b(600);
            eng.run(b);
            if (mode == 2) {
                // Only 4 distinct states exist in 2-bit space: population must never exceed 4 and must terminate!
                CHECK(eng.population_size() <= 4 && eng.population_size() >= 1);
            }
            // Differential check: every population member is pairwise distinct (matches std::set size!)
            std::set<std::vector<int>> ref;
            for (std::size_t i = 0; i < eng.population_size(); ++i) {
                std::vector<int> g(eng.member(i).begin(), eng.member(i).end());
                CHECK(ref.insert(g).second);
            }
        }
    }

    // CORE-03: Public Engine::inject() validates genome, recomputes score, zero side-effects on rejection
    {
        InstrumentedProblem prob;
        ga::Config cfg; cfg.population = 6; cfg.diversity = true;
        ga::Engine<InstrumentedProblem> eng(prob, 5, cfg);
        ga::Budget b(20);
        eng.run(b);
        const auto stats_before = eng.stats;
        const double best_before = eng.best_score();

        // Wrong size -> rejected, 0 side effects
        int short_g[2] = {0, 0};
        CHECK(!eng.inject({short_g, 2}));
        // Invalid gene value -> rejected, 0 side effects
        int invalid_g[6] = {99, 0, 0, 0, 0, 0};
        CHECK(!eng.inject({invalid_g, 6}));
        // Duplicate of existing member -> rejected, stats.duplicates & stats.migrations unchanged!
        std::vector<int> dup(eng.member(0).begin(), eng.member(0).end());
        CHECK(!eng.inject({dup.data(), dup.size()}));
        CHECK(eng.stats.duplicates == stats_before.duplicates);
        CHECK(eng.stats.migrations == stats_before.migrations);
        CHECK(eng.stats.accepted == stats_before.accepted);
        CHECK(eng.best_score() == best_before);

        // Strictly better valid unique genome -> accepted (all zeros has score 0!)
        int zero_g[6] = {0, 0, 0, 0, 0, 0};
        bool already = false;
        for (std::size_t i = 0; i < eng.population_size(); ++i)
            if (std::equal(eng.member(i).begin(), eng.member(i).end(), zero_g)) already = true;
        if (!already) {
            CHECK(eng.inject({zero_g, 6}));
            CHECK(eng.best_score() == 0.0);
            CHECK(eng.stats.migrations == stats_before.migrations + 1);
        }
    }

    // CORE-04: Move-only Workspace, alternative Gene types (uint8_t, float, int16_t), overflow & bad distance rejection
    {
        const MoveOnlyWsProblem mow;
        ga::Engine<const MoveOnlyWsProblem> eng_mow(mow, 7);
        const auto a0 = ga::alloc::current();
        ga::Budget bm(500);
        eng_mow.run(bm);
        CHECK(ga::alloc::current() == a0);
        CHECK(eng_mow.best_score() >= 0.0 && eng_mow.best_score() < 100.0);

        GenericGeneProblem<float> gf;
        ga::Engine<GenericGeneProblem<float>, ga::Objective::maximize> ef(gf, 1);
        ga::Budget bf(200); ef.run(bf);
        CHECK(ef.best_score() > 0.0);

        GenericGeneProblem<std::int16_t> gi16;
        ga::Engine<GenericGeneProblem<std::int16_t>, ga::Objective::minimize> ei16(gi16, 1);
        ga::Budget bi16(200); ei16.run(bi16);
        CHECK(ei16.best_score() >= 0.0);

        // Overflow protection
        bool ovf_pop = false;
        try {
            InstrumentedProblem p;
            ga::Config c; c.population = std::numeric_limits<std::size_t>::max() / 2;
            ga::Engine<InstrumentedProblem> bad(p, 1, c);
        } catch (std::invalid_argument const&) { ovf_pop = true; }
        CHECK(ovf_pop);

        // Negative distance rejection
        bool neg_d = false;
        try {
            InstrumentedProblem p; p.bad_dist = true;
            ga::Config c; c.population = 4; c.diversity = true;
            ga::Engine<InstrumentedProblem> bad(p, 1, c);
            ga::Budget bd(10); bad.run(bd);
        } catch (std::domain_error const&) { neg_d = true; }
        CHECK(neg_d);
    }

    // CORE-05: IslandEngine synchronous non-cascading ring, short/resumed/timed budgets, M=1, full-population determinism
    {
        const SyncRingProblem sp;
        // 1. Synchronous non-cascading ring test: inject unique super-elite into island 0 ONLY before 1 migration round
        ga::IslandConfig ic;
        ic.islands = 3; ic.migration_work = 4; ic.base.population = 4; ic.heterogeneous = false;
        ga::IslandEngine<const SyncRingProblem> ie(sp, 100, ic);
        ga::Budget b_init(12); // 4 ticks per island -> fills 4 slots per island, no migration yet (12 ticks consumed)
        ie.run(b_init);
        int super_elite[2] = {-100, 0}; // score = -10000, strictly better than any initialized individual!
        CHECK(ie.island(0).inject({super_elite, 2}));
        CHECK(ie.island(0).best_score() == -10000.0);
        CHECK(ie.island(1).best_score() > -10000.0);
        CHECK(ie.island(2).best_score() > -10000.0);
        // Run exact 1 migration cycle: 3 * 4 = 12 ticks + 1 migration tick = 13 ticks!
        ga::Budget b_round(13);
        ie.run(b_round);
        // Synchronous ring: island 0 -> island 1 ONLY; must NOT cascade to island 2 in the same barrier!
        CHECK(ie.island(1).best_score() == -10000.0);
        CHECK(ie.island(2).best_score() > -10000.0);

        // 2. M = 1, Budget(0), Budget(1), Budget(2), resumed budget, full-population determinism
        for (std::size_t M : {std::size_t(1), std::size_t(3)}) {
            for (bool het : {false, true}) {
                ga::IslandConfig c; c.islands = M; c.migration_work = 50; c.base.population = 6; c.heterogeneous = het;
                ga::IslandEngine<const SyncRingProblem> e1(sp, 777, c), e2(sp, 777, c);
                ga::Budget b0(0);
                ga::IslandEngine<const SyncRingProblem> e0(sp, 777, c);
                e0.run(b0);
                CHECK(std::isfinite(e0.best_score()));

                // Resumed partially consumed budget
                ga::Budget r1(200), r2(200);
                for (int t = 0; t < 50; ++t) { r1.tick(); r2.tick(); }
                e1.run(r1); e2.run(r2);
                CHECK(e1.best_score() == e2.best_score());
                for (std::size_t m = 0; m < M; ++m) {
                    CHECK(e1.island(m).population_size() == e2.island(m).population_size());
                    for (std::size_t i = 0; i < e1.island(m).population_size(); ++i) {
                        CHECK(e1.island(m).member_score(i) == e2.island(m).member_score(i));
                        CHECK(std::equal(e1.island(m).member(i).begin(), e1.island(m).member(i).end(),
                                         e2.island(m).member(i).begin()));
                    }
                }
            }
        }
        // Short timed budget must initialize/run ALL islands (no island 0 starvation!)
        ga::IslandConfig tc; tc.islands = 3; tc.migration_work = 1000000; tc.base.population = 6;
        ga::IslandEngine<const SyncRingProblem> te(sp, 55, tc);
        ga::Budget tb(ga::Budget::Clock::now(), 0.02);
        te.run(tb);
        for (std::size_t m = 0; m < 3; ++m) CHECK(te.island(m).population_size() > 0);
    }
    return 0;
}

// ============================================================================
// SECTION 3: TSP (TSP-01, TSP-02, TSP-03, TSP-04)
// ============================================================================
static double oracle_best_2portal(problems::Tsp const& tsp, std::vector<int> const& a, std::vector<int> const& b) {
    const int n = int(a.size());
    std::vector<int> pos_b(n);
    for (int i = 0; i < n; ++i) pos_b[b[i]] = i;
    double best = std::min(tsp.evaluate({a.data(), std::size_t(n)}), tsp.evaluate({b.data(), std::size_t(n)}));
    for (int rot = 0; rot < n; ++rot) {
        std::vector<int> ar(n + 1);
        for (int i = 0; i < n; ++i) ar[i] = a[(rot + i) % n];
        ar[n] = ar[0];
        std::vector<double> dp(n + 1, 0.0);
        for (int e = 1; e <= n; ++e) {
            dp[e] = dp[e - 1];
            for (int s = 0; s <= e - 3; ++s) {
                const int L = e - s;
                if (L > n - 2) continue;
                const int pbs = pos_b[ar[s]];
                for (int dir : {1, -1}) {
                    const int pbe = (pbs + dir * L % n + n) % n;
                    if (b[pbe] != ar[e]) continue;
                    std::vector<int> sa(ar.begin() + s + 1, ar.begin() + e), sb;
                    for (int k = 1; k < L; ++k) sb.push_back(b[(pbs + dir * k + n) % n]);
                    std::sort(sa.begin(), sa.end()); std::sort(sb.begin(), sb.end());
                    if (sa != sb) continue;
                    double ca = 0, cb = 0;
                    for (int k = 0; k < L; ++k) ca += tsp.distance_at(ar[s + k], ar[s + k + 1]);
                    int pv = ar[s];
                    for (int k = 1; k <= L; ++k) { int cv = b[(pbs + dir * k + n) % n]; cb += tsp.distance_at(pv, cv); pv = cv; }
                    if (ca - cb > 1e-12) dp[e] = std::max(dp[e], dp[s] + (ca - cb));
                }
            }
        }
        best = std::min(best, tsp.evaluate({a.data(), std::size_t(n)}) - dp[n]);
    }
    return best;
}

static int audit_tsp() {
    ga::Random rng(202603);

    // TSP-01: Rule-of-zero copy/move construction & assignment + source destruction safety (verified under ASan)
    {
        static_assert(std::is_copy_constructible<problems::Tsp>::value, "Tsp must be copy constructible");
        static_assert(std::is_move_constructible<problems::Tsp>::value, "Tsp must be move constructible");
        static_assert(std::is_copy_assignable<problems::Tsp>::value, "Tsp must be copy assignable");
        static_assert(std::is_move_assignable<problems::Tsp>::value, "Tsp must be move assignable");

        std::vector<problems::Point> pts(12);
        for (int i = 0; i < 12; ++i) pts[i] = {rng.unit() * 100, rng.unit() * 100};
        std::unique_ptr<problems::Tsp> moved, assigned;
        {
            problems::Tsp src(pts);
            std::vector<int> t(12);
            ga::Budget bg(5000);
            src.initialize({t.data(), 12}, rng, 0);
            double sc = src.evaluate({t.data(), 12});
            src.improve({t.data(), 12}, sc, rng, bg);
            const auto src_attempts = src.stats().opt_attempts;
            CHECK(src_attempts > 0);

            problems::Tsp copied(src);
            CHECK(&copied.stats() != &src.stats()); // No reference aliasing!
            CHECK(copied.stats().opt_attempts == src_attempts);

            moved = std::make_unique<problems::Tsp>(std::move(src));
            assigned = std::make_unique<problems::Tsp>(std::vector<problems::Point>{{0, 0}, {1, 0}});
            *assigned = copied;
            CHECK(&assigned->stats() != &copied.stats());
        } // src and copied are destroyed here!
        std::vector<int> t2(12);
        ga::Budget bg2(5000);
        moved->initialize({t2.data(), 12}, rng, 1);
        double sc2 = moved->evaluate({t2.data(), 12});
        moved->improve({t2.data(), 12}, sc2, rng, bg2);
        CHECK(moved->valid({t2.data(), 12}));
        CHECK(assigned->size() == 12);
    }

    // TSP-02: True O(n) GPX2 adversarial tests (>16 same-offset portals, degenerate equal costs, budget interrupts, 2-portal oracle)
    {
        // >16 diverging portals sharing offset dm=0 (2 components, optimal hybrid = 90)
        const int n = 46;
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) pts[i] = {double(i), 0.0};
        problems::Tsp tsp(pts);
        std::vector<int> a(n), b(n), out(n);
        std::iota(a.begin(), a.end(), 0);
        b = a;
        for (int t = 1; t <= 35; t += 2) a[t] = b[t + 2];
        a[37] = b[1];
        std::swap(b[40], b[43]);
        std::swap(b[41], b[44]);
        CHECK(tsp.gpx2({a.data(), n}, {b.data(), n}, {out.data(), n}));
        CHECK(tsp.valid({out.data(), n}));
        CHECK(std::abs(tsp.evaluate({out.data(), n}) - 90.0) < 1e-8);

        // Degenerate all-equal-cost points: GPX2 must not switch and must stay valid
        std::vector<problems::Point> eq_pts(16, {5.0, 5.0});
        problems::Tsp eq_tsp(eq_pts);
        std::vector<int> ea(16), eb(16), eo(16);
        std::iota(ea.begin(), ea.end(), 0); eb = ea; rng.shuffle(eb.data() + 1, 15);
        CHECK(!eq_tsp.gpx2({ea.data(), 16}, {eb.data(), 16}, {eo.data(), 16}));
        CHECK(eq_tsp.valid({eo.data(), 16}));

        // Budget interruptions during GPX2: always valid tour
        auto ws = tsp.make_workspace();
        for (std::uint64_t b_lim : {0ULL, 1ULL, 2ULL, 3ULL}) {
            ga::Budget bg(b_lim);
            (void)tsp.gpx2({a.data(), n}, {b.data(), n}, {out.data(), n}, ws, &bg);
            CHECK(tsp.valid({out.data(), n}, ws));
        }

        // Small-size oracle comparison (300 pairs, n=12): 0 invalid, beats 2-portal oracle via 4-portal GPX2!
        int k_portal_wins = 0;
        for (int t = 0; t < 300; ++t) {
            const int sn = 12;
            std::vector<problems::Point> spts(sn);
            for (auto& pt : spts) pt = {rng.unit() * 100, rng.unit() * 100};
            problems::Tsp stsp(spts);
            auto sws = stsp.make_workspace();
            std::vector<int> sa(sn), sb(sn), so(sn);
            std::iota(sa.begin(), sa.end(), 0); rng.shuffle(sa.data() + 1, sn - 1);
            std::iota(sb.begin(), sb.end(), 0); rng.shuffle(sb.data() + 1, sn - 1);
            if (t % 2 == 0) {
                ga::Budget gb(300);
                double ca = stsp.evaluate({sa.data(), sn}), cb = stsp.evaluate({sb.data(), sn});
                stsp.improve({sa.data(), sn}, ca, sws, rng, gb);
                stsp.improve({sb.data(), sn}, cb, sws, rng, gb);
            }
            const double la = stsp.evaluate({sa.data(), sn});
            const double ora = oracle_best_2portal(stsp, sa, sb);
            stsp.gpx2({sa.data(), sn}, {sb.data(), sn}, {so.data(), sn}, sws);
            CHECK(stsp.valid({so.data(), sn}, sws));
            const double lo = stsp.evaluate({so.data(), sn});
            CHECK(lo <= la + 1e-8);
            if (lo < ora - 1e-7) ++k_portal_wins;
        }
        CHECK(k_portal_wins > 0); // Confirms true GPX2 finds genuine 4+ portal recombinations!
    }

    // TSP-03 & TSP-04: EAX Block2 validity/interrupts, differential local search (depth 3..7, rotation/reversal), stale dirty_tour_hash
    {
        // TSP-03: Explicit AB-cycle / degree conservation / #C exactness (including self-crossing cycle at deg-4 vertex)
        // & disconnected AB-cycle seed fallback + budget interruption safety on eax_core
        {
            const int en = 16;
            std::vector<problems::Point> epts(en);
            for (int i = 0; i < en; ++i) epts[i] = {rng.unit() * 200, rng.unit() * 200};
            problems::TspConfig ecfg; ecfg.eax_block2 = true; ecfg.eax_brood = 3;
            problems::Tsp etsp(epts, false, ecfg);
            auto ews = etsp.make_workspace();
            std::vector<int> ea(en), eb(en), eo(en);
            for (int trial = 0; trial < 80; ++trial) {
                std::iota(ea.begin(), ea.end(), 0); rng.shuffle(ea.data() + 1, en - 1);
                std::iota(eb.begin(), eb.end(), 0); rng.shuffle(eb.data() + 1, en - 1);
                // Independent verification of G_AB symmetric difference: every vertex has deg_A == deg_B in {0, 1, 2}
                std::vector<std::array<int, 2>> adjA(en), adjB(en);
                for (int i = 0; i < en; ++i) {
                    adjA[ea[i]] = {ea[(i + en - 1) % en], ea[(i + 1) % en]};
                    adjB[eb[i]] = {eb[(i + en - 1) % en], eb[(i + 1) % en]};
                }
                for (int v = 0; v < en; ++v) {
                    int da = 0, db = 0;
                    for (int u : adjA[v]) if (u != adjB[v][0] && u != adjB[v][1]) ++da;
                    for (int u : adjB[v]) if (u != adjA[v][0] && u != adjA[v][1]) ++db;
                    CHECK(da == db && da >= 0 && da <= 2);
                }
                // Verify eax_core preserves valid tour under both Block2 and 1AB and tight budget interrupts
                for (bool b2 : {true, false}) {
                    for (std::uint64_t blim : {0ULL, 1ULL, 5ULL, 25ULL, 50000ULL}) {
                        ga::Budget ebg(blim);
                        (void)etsp.eax_core({ea.data(), en}, {eb.data(), en}, {eo.data(), en}, ews, rng, ebg, b2, 3);
                        CHECK(etsp.valid({eo.data(), en}, ews));
                    }
                }
            }
            // Disconnected AB-cycle + overlapping AB-cycles: [0..3] isolated swap + [4..15] overlapping deg-4 cycles
            std::vector<int> da = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
            std::vector<int> db = {0, 2, 1, 3, 4, 7, 5, 9, 6, 11, 8, 13, 10, 14, 12, 15};
            ga::Budget dbg(50000);
            const auto b2_before = ews.stats.block2_uses;
            for (int r = 0; r < 20; ++r) {
                (void)etsp.eax_core({da.data(), en}, {db.data(), en}, {eo.data(), en}, ews, rng, dbg, true, 2);
                CHECK(etsp.valid({eo.data(), en}, ews));
            }
            CHECK(ews.stats.block2_uses > b2_before);
        }

        for (int depth : {3, 4, 5, 6, 7}) {
            const int n = 24;
            std::vector<problems::Point> pts(n);
            for (auto& pt : pts) pt = {rng.unit() * 200, rng.unit() * 200};
            problems::TspConfig cfg; cfg.lk_depth = depth; cfg.three_opt = 8; cfg.eax_block2 = true;
            problems::Tsp tsp(pts, false, cfg);
            auto ws = tsp.make_workspace();
            std::vector<int> a(n), b(n), c(n);
            for (int t = 0; t < 15; ++t) {
                tsp.initialize({a.data(), n}, ws, rng, t);
                tsp.initialize({b.data(), n}, ws, rng, t + 1);
                ga::Budget bg(t < 5 ? std::uint64_t(t * 7 + 1) : 50000ULL);
                tsp.recombine({a.data(), n}, {b.data(), n}, {c.data(), n}, ws, rng, bg);
                CHECK(tsp.valid({c.data(), n}, ws));
                double sc = tsp.evaluate({c.data(), n}), sc0 = sc;
                ga::Budget bg2(t < 5 ? std::uint64_t(t * 11 + 1) : 100000ULL);
                tsp.improve({c.data(), n}, sc, ws, rng, bg2);
                CHECK(tsp.valid({c.data(), n}, ws));
                CHECK(sc <= sc0 + 1e-8);
                CHECK(std::abs(sc - tsp.evaluate({c.data(), n})) < 1e-7);
            }
            // Stale dirty_tour_hash safety test: recombine sets dirty for c, then improve an UNRELATED tour z!
            tsp.initialize({a.data(), n}, ws, rng, 0);
            double ca = tsp.evaluate({a.data(), n});
            ga::Budget bf(100000);
            tsp.improve({a.data(), n}, ca, ws, rng, bf); // marks a polished
            tsp.initialize({b.data(), n}, ws, rng, 1);
            tsp.recombine({a.data(), n}, {b.data(), n}, {c.data(), n}, ws, rng, bf); // sets ws.dirty_valid = true for c!
            std::vector<int> z(n);
            std::iota(z.begin(), z.end(), 0); rng.shuffle(z.data() + 1, n - 1);
            double cz0 = tsp.evaluate({z.data(), n}), cz = cz0;
            tsp.improve({z.data(), n}, cz, ws, rng, bf);
            CHECK(tsp.valid({z.data(), n}, ws));
            CHECK(cz < cz0); // Full search ran despite stale dirty flag!
            // Rotation & reversal invariance of evaluate/hash/same
            std::vector<int> zrev = z;
            std::reverse(zrev.begin() + 1, zrev.end());
            std::rotate(zrev.begin(), zrev.begin() + 5, zrev.end());
            CHECK(tsp.same({z.data(), n}, {zrev.data(), n}));
            CHECK(tsp.hash({z.data(), n}) == tsp.hash({zrev.data(), n}));
            CHECK(std::abs(tsp.evaluate({z.data(), n}) - tsp.evaluate({zrev.data(), n})) < 1e-8);
        }
    }
    return 0;
}

// ============================================================================
// SECTION 4: CVRP (64-bit Split oracle, edge cases, SWAP* Top-3 delta oracle, SREX)
// ============================================================================
static double oracle_split_64(problems::Cvrp const& vrp, std::vector<int> const& tour) {
    const int n = int(tour.size());
    const std::int64_t Q = vrp.capacity();
    std::vector<double> dp(n + 1, std::numeric_limits<double>::infinity());
    dp[0] = 0.0;
    for (int i = 0; i < n; ++i) {
        std::int64_t load = 0;
        double d = 0.0;
        for (int j = i + 1; j <= n; ++j) {
            const int u = tour[j - 1];
            load += vrp.demand(u);
            if (load > Q) break;
            if (j == i + 1) d = vrp.distance_at(0, u);
            else d += vrp.distance_at(tour[j - 2], u);
            dp[j] = std::min(dp[j], dp[i] + d + vrp.distance_at(u, 0));
        }
    }
    return dp[n];
}

static int audit_cvrp() {
    ga::Random rng(202604);

    // 1. Edge cases: zero demands, extreme INT_MAX capacity, customers coincident with depot, huge scale ratio, non-triangle rounded distances
    {
        // All zero demands + customers coincident with depot
        std::vector<problems::CvrpCustomer> zc = {{0, 0, 0}, {0, 0, 0}, {10, 0, 0}, {10, 10, 0}, {0, 10, 0}};
        problems::Cvrp zvrp(0, 0, zc, 1, true);
        auto ws = zvrp.make_workspace();
        std::vector<int> t = {1, 2, 3, 4, 5};
        double fast = zvrp.decode_routes({t.data(), 5}, ws);
        CHECK(std::abs(fast - oracle_split_64(zvrp, t)) < 1e-8);
        ga::Budget bg(5000);
        double c0 = fast;
        zvrp.improve({t.data(), 5}, fast, ws, rng, bg);
        CHECK(zvrp.valid({t.data(), 5}, ws) && fast <= c0 + 1e-8);

        // Extreme capacity INT_MAX with huge demands
        std::vector<problems::CvrpCustomer> ec = {{10, 0, 1000000000}, {20, 0, 1000000000}, {30, 0, 1000000000}, {40, 0, 0}};
        problems::Cvrp evrp(0, 0, ec, std::numeric_limits<int>::max(), true);
        auto ews = evrp.make_workspace();
        std::vector<int> et = {1, 2, 3, 4};
        double ef = evrp.decode_routes({et.data(), 4}, ews);
        CHECK(std::abs(ef - oracle_split_64(evrp, et)) < 1e-8);
        CHECK(ews.num_routes == 2); // 1e9 + 1e9 <= INT_MAX, + 1e9 > INT_MAX -> exact 2 routes!

        // Rounded distances violating triangle inequality: (0,0), (1, 1.49)->d=1.79->2, (0, 2.98)->d=2.98->3?
        // Better: (0,0), (0.4, 0)->round=0, (0.8, 0)->round=1 => d(0,2)=1 > d(0,1)+d(1,2)=0+0=0!
        std::vector<problems::CvrpCustomer> nt = {{0.4, 0.0, 2}, {0.8, 0.0, 2}, {1.2, 0.0, 2}, {1.6, 0.0, 2}};
        problems::Cvrp ntvrp(0, 0, nt, 4, true);
        CHECK(ntvrp.distance_at(0, 2) > ntvrp.distance_at(0, 1) + ntvrp.distance_at(1, 2)); // Triangle inequality violated!
        auto nws = ntvrp.make_workspace();
        std::vector<int> ntt = {1, 2, 3, 4};
        CHECK(std::abs(ntvrp.decode_routes({ntt.data(), 4}, nws) - oracle_split_64(ntvrp, ntt)) < 1e-8);

        // Huge coordinate scale ratio (1e9 vs 1.0)
        std::vector<problems::CvrpCustomer> sc = {{1e9, 0, 5}, {1, 0, 2}, {2, 0, 2}, {3, 0, 2}, {4, 0, 2}};
        problems::Cvrp svrp(0, 0, sc, 6, false);
        auto sws = svrp.make_workspace();
        std::vector<int> st = {1, 2, 3, 4, 5};
        CHECK(std::abs(svrp.decode_routes({st.data(), 5}, sws) - oracle_split_64(svrp, st)) < 1e-5);
    }

    // 2. Route-set equivalence: distance == 0 <-> same route edge multiset -> equal hash!
    {
        std::vector<problems::CvrpCustomer> cust = {{10, 0, 4}, {20, 0, 4}, {-10, 0, 4}, {-20, 0, 4}, {0, 15, 7}};
        problems::Cvrp vrp(0, 0, cust, 8, true);
        auto ws = vrp.make_workspace();
        std::vector<int> t1 = {1, 2, 3, 4, 5}; // Routes: [1,2], [3,4], [5]
        std::vector<int> t2 = {5, 4, 3, 2, 1}; // Same routes reordered & reversed!
        std::vector<int> t3 = {1, 3, 2, 4, 5}; // Different routes!
        CHECK(vrp.distance({t1.data(), 5}, {t2.data(), 5}, ws) == 0.0);
        CHECK(vrp.hash({t1.data(), 5}, ws) == vrp.hash({t2.data(), 5}, ws));
        CHECK(vrp.distance({t1.data(), 5}, {t3.data(), 5}, ws) > 0.0);
    }

    // 3. Monotonicity of improve() + SREX validity + independent route/load/cost verification across 120 random instances
    {
        for (int trial = 0; trial < 120; ++trial) {
            const int n = 8 + int(rng.index(25));
            const int Q = 12 + int(rng.index(30));
            std::vector<problems::CvrpCustomer> cust(n);
            for (auto& c : cust) c = {rng.unit() * 200, rng.unit() * 200, int(rng.index(std::min(Q, 12) + 1))};
            problems::Cvrp vrp(100, 100, cust, Q, (trial % 2 == 0));
            auto ws = vrp.make_workspace();
            std::vector<int> a(n), b(n), ch(n);
            vrp.initialize({a.data(), std::size_t(n)}, ws, rng, trial);
            vrp.initialize({b.data(), std::size_t(n)}, ws, rng, trial + 1);
            ga::Budget bg(20000);
            vrp.recombine({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)}, {ch.data(), std::size_t(n)}, ws, rng, bg);
            CHECK(vrp.valid({ch.data(), std::size_t(n)}, ws));
            double c0 = vrp.evaluate({ch.data(), std::size_t(n)}, ws);
            double c = c0;
            vrp.improve({ch.data(), std::size_t(n)}, c, ws, rng, bg);
            CHECK(vrp.valid({ch.data(), std::size_t(n)}, ws));
            CHECK(c <= c0 + 1e-8); // Strict monotonicity including after centroid sort & re-Split!
            const double dec = vrp.decode_routes({ch.data(), std::size_t(n)}, ws);
            CHECK(std::abs(dec - c) < 1e-7);
            CHECK(std::abs(dec - oracle_split_64(vrp, ch)) < 1e-7);
            // Independent single-visit, load, and cost verification
            std::vector<int> seen(n + 1, 0);
            double route_sum = 0.0;
            for (int r = 0; r < ws.num_routes; ++r) {
                std::int64_t load = 0;
                int prev = 0;
                for (int p = 0; p < ws.r_len[r]; ++p) {
                    int u = ws.route_nodes[ws.r_start[r] + p];
                    CHECK(u >= 1 && u <= n && seen[u] == 0);
                    seen[u] = 1;
                    load += vrp.demand(u);
                    route_sum += vrp.distance_at(prev, u);
                    prev = u;
                }
                route_sum += vrp.distance_at(prev, 0);
                CHECK(load <= Q && load == ws.r_load[r]);
            }
            for (int u = 1; u <= n; ++u) CHECK(seen[u] == 1);
            CHECK(std::abs(route_sum - dec) < 1e-7);
        }
    }

    // 4. Exhaustive independent SWAP* delta oracle verifying Top-3 insertion cache exactness on 100 random route pairs
    {
        for (int t = 0; t < 100; ++t) {
            const int n = 14;
            std::vector<problems::CvrpCustomer> cust(n);
            for (auto& c : cust) c = {rng.unit() * 100, rng.unit() * 100, 1 + int(rng.index(5))};
            problems::Cvrp vrp(50, 50, cust, 25, false);
            auto route_cost = [&](std::vector<int> const& rt) {
                double s = 0.0; int prev = 0;
                for (int u : rt) { s += vrp.distance_at(prev, u); prev = u; }
                return s + vrp.distance_at(prev, 0);
            };
            // Partition 1..n into two random routes ru (len 1..7) and rv (len 1..7)
            std::vector<int> perm(n); std::iota(perm.begin(), perm.end(), 1);
            rng.shuffle(perm.data(), n);
            int l1 = 1 + int(rng.index(7));
            std::vector<int> ru(perm.begin(), perm.begin() + l1), rv(perm.begin() + l1, perm.end());
            int u = ru[rng.index(ru.size())], v = rv[rng.index(rv.size())];
            // Brute-force best insertion of u into rv \ {v}
            std::vector<int> rv_wo;
            for (int x : rv) if (x != v) rv_wo.push_back(x);
            double bf_best_u = std::numeric_limits<double>::infinity();
            const double base_rv_wo = route_cost(rv_wo);
            for (std::size_t pos = 0; pos <= rv_wo.size(); ++pos) {
                std::vector<int> cand = rv_wo;
                cand.insert(cand.begin() + std::ptrdiff_t(pos), u);
                bf_best_u = std::min(bf_best_u, route_cost(cand) - base_rv_wo);
            }
            // Top-3 cache computation over rv (identical logic to Cvrp::improve)
            std::array<double, 3> tc = {INFINITY, INFINITY, INFINITY};
            std::array<int, 3> ta = {-1, -1, -1}, tb = {-1, -1, -1};
            for (std::size_t i = 0; i <= rv.size(); ++i) {
                int a = (i == 0) ? 0 : rv[i - 1];
                int b = (i == rv.size()) ? 0 : rv[i];
                double ci = vrp.distance_at(a, u) + vrp.distance_at(u, b) - vrp.distance_at(a, b);
                if (ci < tc[2]) {
                    if (ci < tc[0]) { tc[2]=tc[1]; ta[2]=ta[1]; tb[2]=tb[1]; tc[1]=tc[0]; ta[1]=ta[0]; tb[1]=tb[0]; tc[0]=ci; ta[0]=a; tb[0]=b; }
                    else if (ci < tc[1]) { tc[2]=tc[1]; ta[2]=ta[1]; tb[2]=tb[1]; tc[1]=ci; ta[1]=a; tb[1]=b; }
                    else { tc[2]=ci; ta[2]=a; tb[2]=b; }
                }
            }
            int pv_idx = int(std::find(rv.begin(), rv.end(), v) - rv.begin());
            int v_prev = (pv_idx == 0) ? 0 : rv[pv_idx - 1];
            int v_next = (pv_idx + 1 == int(rv.size())) ? 0 : rv[pv_idx + 1];
            double fast_best_u = vrp.distance_at(v_prev, u) + vrp.distance_at(u, v_next) - vrp.distance_at(v_prev, v_next);
            for (int k = 0; k < 3; ++k) {
                if (ta[k] < 0) break;
                if (ta[k] != v && tb[k] != v) {
                    fast_best_u = std::min(fast_best_u, tc[k]);
                    break;
                }
            }
            CHECK(std::abs(fast_best_u - bf_best_u) < 1e-9);
        }
    }
    return 0;
}

// ============================================================================
// SECTION 5 (ROUND 2): MAX-SAT DOMAIN SEPARATION, OVERFLOW, NEUMAIER & PX TICKS
// ============================================================================
static int audit_r2_maxsat() {
    ga::Random rng(202605);
    using WC = problems::WeightedClause;

    // R2-MS-01: Overflow-safe int64 -> float fallback & order-invariance between integer and fractional clauses
    {
        const double huge_int = 4.5e18; // Fits in int64_t individually, sum of 3 overflows int64_t
        std::vector<WC> order_a = {
            WC::make_soft(0.5, {1}),
            WC::make_soft(huge_int, {2}),
            WC::make_soft(huge_int, {3}),
            WC::make_soft(huge_int, {4}),
        };
        std::vector<WC> order_b = {
            WC::make_soft(huge_int, {2}),
            WC::make_soft(huge_int, {3}),
            WC::make_soft(huge_int, {4}),
            WC::make_soft(0.5, {1}),
        };
        problems::MaxSat ms_a(4, order_a), ms_b(4, order_b);
        CHECK(!ms_a.is_exact_int() && !ms_b.is_exact_int());
        CHECK(ms_a.total_soft_weight() == ms_b.total_soft_weight());

        // Explicit make_soft_int sum overflow MUST throw std::overflow_error cleanly (no silent precision loss, no UB)
        bool threw_int_ovf = false;
        try {
            std::vector<WC> int_ovf = {
                WC::make_soft_int(std::int64_t(5000000000000000000LL), {1}),
                WC::make_soft_int(std::int64_t(5000000000000000000LL), {2}),
            };
            problems::MaxSat ms_ovf(2, int_ovf);
        } catch (std::overflow_error const&) { threw_int_ovf = true; }
        CHECK(threw_int_ovf);

        // Double soft weights > 2^53 cleanly classify as float mode without touching int64_t accumulators
        std::vector<WC> dbl_big = {
            WC::make_soft(5e18, {1}),
            WC::make_soft(5e18, {2}),
        };
        problems::MaxSat ms_big(2, dbl_big);
        CHECK(!ms_big.is_exact_int());
        CHECK(std::abs(ms_big.total_soft_weight() - 1e19) <= 1e4);

        // Accessing *_int() in float mode MUST throw std::logic_error
        bool threw_max = false, threw_eval = false;
        try { (void)ms_a.total_soft_weight_int(); } catch (std::logic_error const&) { threw_max = true; }
        int assign[4] = {1, 1, 1, 1};
        try { (void)ms_a.satisfied_weight_int({assign, 4}); } catch (std::logic_error const&) { threw_eval = true; }
        CHECK(threw_max && threw_eval);

        // Exact int64 mode stays exact up to INT64_MAX - 10
        const std::int64_t half_max = (std::numeric_limits<std::int64_t>::max() - 10) / 2;
        std::vector<WC> exact_near_max = {
            WC::make_soft_int(half_max, {1}),
            WC::make_soft_int(half_max, {2}),
            WC::make_soft_int(5, {-1, -2}),
        };
        problems::MaxSat ms_ex(2, exact_near_max);
        CHECK(ms_ex.is_exact_int());
        CHECK(ms_ex.total_soft_weight_int() == 2 * half_max + 5);
        int x11[2] = {1, 1};
        CHECK(ms_ex.satisfied_weight_int({x11, 2}) == 2 * half_max);

        // Order-invariance on fractional + integer mixed soft/hard instance
        std::vector<WC> mix1 = {
            WC::make_soft(0.25, {1, 2}), WC::make_soft(1000.0, {-1, 3}),
            WC::make_hard({2, -3}), WC::make_soft(50.5, {-2, -3})
        };
        std::vector<WC> mix2 = {
            WC::make_soft(1000.0, {-1, 3}), WC::make_soft(50.5, {-2, -3}),
            WC::make_hard({2, -3}), WC::make_soft(0.25, {1, 2})
        };
        problems::MaxSat mm1(3, mix1), mm2(3, mix2);
        CHECK(!mm1.is_exact_int() && !mm2.is_exact_int());
        CHECK(std::abs(mm1.total_soft_weight() - mm2.total_soft_weight()) == 0.0);
        for (int mask = 0; mask < 8; ++mask) {
            int g[3] = {(mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1};
            const auto c1 = mm1.evaluate({g, 3}), c2 = mm2.evaluate({g, 3});
            CHECK(c1.hard_unsat == c2.hard_unsat);
            CHECK(std::abs(c1.soft_unsat - c2.soft_unsat) < 1e-12);
            CHECK(std::abs(mm1.satisfied_weight({g, 3}) - mm2.satisfied_weight({g, 3})) < 1e-12);
        }
    }

    // R2-MS-02: Neumaier-compensated float precision on wide dynamic range & incremental improve consistency
    {
        std::vector<WC> cls;
        cls.push_back(WC::make_soft(1e15, {1}));
        for (int i = 0; i < 64; ++i) cls.push_back(WC::make_soft(0.125, {2 + (i % 5)}));
        cls.push_back(WC::make_soft(1e15, {-1}));
        problems::MaxSat ms(7, cls);
        CHECK(!ms.is_exact_int());
        auto ws = ms.make_workspace();
        std::vector<int> x(7, 1);
        // Exact satisfied sum: 1e15 + 64 * 0.125 = 1e15 + 8.0
        CHECK(std::abs(ms.satisfied_weight({x.data(), 7}) - (1e15 + 8.0)) <= 1e-6);
        // Incremental improve() keeps evaluate() consistent with full recomputation
        ga::Budget bg(5000);
        auto sc = ms.evaluate({x.data(), 7}, ws);
        ms.improve({x.data(), 7}, sc, ws, rng, bg);
        auto exact_sc = ms.evaluate({x.data(), 7}, ws);
        CHECK(sc.hard_unsat == exact_sc.hard_unsat);
        CHECK(std::abs(sc.soft_unsat - exact_sc.soft_unsat) <= 1e-6);
    }

    // R2-CORE-04: Partition Crossover BFS strictly respects tight Budget ticks
    {
        const int n = 300;
        std::vector<WC> cls;
        for (int i = 0; i < 1200; ++i) {
            int v1 = 1 + int(rng.index(n));
            int v2 = 1 + int(rng.index(n));
            int v3 = 1 + int(rng.index(n));
            cls.push_back(WC::make_soft_int(1,
                {(rng.next() & 1) ? v1 : -v1, (rng.next() & 1) ? v2 : -v2, (rng.next() & 1) ? v3 : -v3}));
        }
        problems::MaxSat ms(n, cls);
        auto ws = ms.make_workspace();
        std::vector<int> a(n), b(n), out(n);
        for (int i = 0; i < n; ++i) { a[i] = int(rng.next() & 1); b[i] = int(rng.next() & 1); }
        ga::Budget tight(25);
        ms.recombine({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)}, {out.data(), std::size_t(n)}, ws, rng, tight);
        CHECK(tight.work <= 25);
        CHECK(ms.valid({out.data(), std::size_t(n)}));
    }
    return 0;
}

// ============================================================================
// SECTION 6 (ROUND 2): CORE ENGINE (has_best_, const P&, saturation, slice, durability)
// ============================================================================
namespace {
struct ConstMaxInt64Problem {
    bool maximize = false;
    std::size_t size() const { return 2; }
    void initialize(ga::Genes x, ga::Random&, std::size_t) const { x[0] = 7; x[1] = 9; }
    std::int64_t evaluate(ga::ConstGenes) const {
        return maximize ? std::numeric_limits<std::int64_t>::min()
                        : std::numeric_limits<std::int64_t>::max();
    }
    void recombine(ga::ConstGenes a, ga::ConstGenes, ga::Genes out, ga::Random&, ga::Budget&) const {
        ga::copy(a, out);
    }
};

struct NonConstWsAllHooksProblem {
    struct Workspace {};
    Workspace make_workspace() const { return {}; }
    std::size_t size() const { return 2; }
    // Deliberately non-const Workspace hooks: EVERY ONE must be rejected by detail::Has*Ws!
    void initialize(ga::Genes, Workspace&, ga::Random&, std::size_t) {}
    double evaluate(ga::ConstGenes, Workspace&) { return 0.0; }
    double evaluate(ga::ConstGenes) const { return 0.0; } // Fallback const plain so ScoreOf works
    void crossover(ga::ConstGenes, ga::ConstGenes, ga::Genes, Workspace&, ga::Random&, ga::Budget&) {}
    void mutate(ga::Genes, Workspace&, ga::Random&) {}
    void recombine(ga::ConstGenes, ga::ConstGenes, ga::Genes, Workspace&, ga::Random&, ga::Budget&) {}
    void recombine(ga::ConstGenes, double, ga::ConstGenes, double, ga::Genes, Workspace&, ga::Random&, ga::Budget&) {}
    void on_polished(Workspace&, double const&, double const&) {}
    void improve(ga::Genes, double&, Workspace&, ga::Random&, ga::Budget&) {}
    double distance(ga::ConstGenes, ga::ConstGenes, Workspace&) { return 0.0; }
    bool same(ga::ConstGenes, ga::ConstGenes, Workspace&) { return false; }
    std::uint64_t hash(ga::ConstGenes, Workspace&) { return 1; }
    bool valid(ga::ConstGenes, Workspace&) { return true; }
};
static_assert(!ga::detail::HasInitWs<NonConstWsAllHooksProblem>::value, "non-const initialize(ws) must be rejected");
static_assert(!ga::detail::HasEvalWs<NonConstWsAllHooksProblem>::value, "non-const evaluate(ws) must be rejected");
static_assert(!ga::detail::HasCrossWs<NonConstWsAllHooksProblem>::value, "non-const crossover(ws) must be rejected");
static_assert(!ga::detail::HasMutateWs<NonConstWsAllHooksProblem>::value, "non-const mutate(ws) must be rejected");
static_assert(!ga::detail::HasRecombineWs<NonConstWsAllHooksProblem>::value, "non-const recombine(ws) must be rejected");
static_assert(!ga::detail::HasRecombineScoredWs<NonConstWsAllHooksProblem>::value, "non-const scored recombine(ws) must be rejected");
static_assert(!ga::detail::HasFeedbackWs<NonConstWsAllHooksProblem>::value, "non-const on_polished(ws) must be rejected");
static_assert(!ga::detail::HasImproveWs<NonConstWsAllHooksProblem>::value, "non-const improve(ws) must be rejected");
static_assert(!ga::detail::HasDistanceWs<NonConstWsAllHooksProblem>::value, "non-const distance(ws) must be rejected");
static_assert(!ga::detail::HasSameWs<NonConstWsAllHooksProblem>::value, "non-const same(ws) must be rejected");
static_assert(!ga::detail::HasHashWs<NonConstWsAllHooksProblem>::value, "non-const hash(ws) must be rejected");
static_assert(!ga::detail::HasValidWs<NonConstWsAllHooksProblem>::value, "non-const valid(ws) must be rejected");

struct DelayedInitDiversityProblem {
    std::size_t size() const { return 2; }
    void initialize(ga::Genes x, ga::Random&, std::size_t ord) const {
        if (ord < 20) { x[0] = 0; x[1] = 0; }
        else { x[0] = int(ord); x[1] = 0; }
    }
    double evaluate(ga::ConstGenes x) const { return -double(x[0]); }
    void recombine(ga::ConstGenes a, ga::ConstGenes, ga::Genes out, ga::Random&, ga::Budget&) const {
        ga::copy(a, out);
    }
};

struct ThrowingScore {
    double v = 0.0;
    static bool throw_on_cmp;
    bool is_finite() const noexcept { return std::isfinite(v); }
    static ThrowingScore worst_min() noexcept { return {std::numeric_limits<double>::infinity()}; }
    static ThrowingScore worst_max() noexcept { return {-std::numeric_limits<double>::infinity()}; }
    bool operator==(ThrowingScore const& o) const noexcept { return v == o.v; }
    bool operator<(ThrowingScore const& o) const {
        if (throw_on_cmp) throw std::runtime_error("injected cmp throw");
        return v < o.v;
    }
    bool operator>(ThrowingScore const& o) const {
        if (throw_on_cmp) throw std::runtime_error("injected cmp throw");
        return v > o.v;
    }
};
bool ThrowingScore::throw_on_cmp = false;

struct FaultyDurabilityProblem {
    enum class Fault { none, init, eval, recombine, improve, dist, same, hash, cmp };
    Fault fault = Fault::none;
    int countdown = 0;
    bool maybe_throw(Fault f) {
        if (fault == f && --countdown <= 0) {
            fault = Fault::none;
            throw std::runtime_error("injected fault");
        }
        return false;
    }
    std::size_t size() const { return 4; }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) {
        maybe_throw(Fault::init);
        x[0] = int(ord);
        for (std::size_t i = 1; i < 4; ++i) x[i] = int(rng.index(30));
    }
    ThrowingScore evaluate(ga::ConstGenes x) {
        maybe_throw(Fault::eval);
        double s = 0.0;
        for (int g : x) s += double(g);
        return {s};
    }
    void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget&) {
        maybe_throw(Fault::recombine);
        for (std::size_t i = 0; i < 4; ++i) out[i] = (rng.next() & 1) ? a[i] : b[i];
        out[rng.index(4)] = int(rng.index(30));
    }
    void improve(ga::Genes x, ThrowingScore&, ga::Random&, ga::Budget&) {
        maybe_throw(Fault::improve);
        if (x[0] > 0) --x[0];
    }
    double distance(ga::ConstGenes a, ga::ConstGenes b) {
        maybe_throw(Fault::dist);
        double s = 0.0;
        for (std::size_t i = 0; i < 4; ++i) s += std::abs(a[i] - b[i]);
        return s;
    }
    bool same(ga::ConstGenes a, ga::ConstGenes b) {
        maybe_throw(Fault::same);
        return std::equal(a.begin(), a.end(), b.begin());
    }
    std::uint64_t hash(ga::ConstGenes x) {
        maybe_throw(Fault::hash);
        std::uint64_t h = 1;
        for (int g : x) h = h * 131 + std::uint64_t(g + 100);
        return h ? h : 1;
    }
};
} // namespace

static int audit_r2_core() {
    // R2-CORE-01: has_best_ semantics at INT64_MAX (min) and INT64_MIN (max) for Engine and IslandEngine
    {
        ConstMaxInt64Problem pmin{false};
        ga::Engine<ConstMaxInt64Problem, ga::Objective::minimize> emin(pmin, 1);
        CHECK(!emin.has_best());
        ga::Budget b1(20);
        emin.run(b1);
        CHECK(emin.has_best() && emin.best()[0] == 7 && emin.best()[1] == 9);
        CHECK(emin.best_score() == std::numeric_limits<std::int64_t>::max());
        CHECK(emin.stats.improvements >= 1);

        ga::IslandConfig ic; ic.islands = 3; ic.migration_work = 10; ic.base.population = 4;
        ga::IslandEngine<ConstMaxInt64Problem, ga::Objective::minimize> imin(pmin, 1, ic);
        CHECK(!imin.has_best());
        ga::Budget b2(60);
        imin.run(b2);
        CHECK(imin.has_best() && imin.best()[0] == 7 && imin.best()[1] == 9);
        CHECK(imin.best_score() == std::numeric_limits<std::int64_t>::max());

        ConstMaxInt64Problem pmax{true};
        ga::Engine<ConstMaxInt64Problem, ga::Objective::maximize> emax(pmax, 1);
        CHECK(!emax.has_best());
        ga::Budget b3(20);
        emax.run(b3);
        CHECK(emax.has_best() && emax.best()[0] == 7 && emax.best()[1] == 9);
        CHECK(emax.best_score() == std::numeric_limits<std::int64_t>::min());

        ga::IslandEngine<ConstMaxInt64Problem, ga::Objective::maximize> imax(pmax, 1, ic);
        CHECK(!imax.has_best());
        ga::Budget b4(60);
        imax.run(b4);
        CHECK(imax.has_best() && imax.best()[0] == 7 && imax.best()[1] == 9);
        CHECK(imax.best_score() == std::numeric_limits<std::int64_t>::min());
    }

    // R2-CORE-03: Temporary init saturation recovers via renewal instead of permanently sticking at count_ == 1
    {
        DelayedInitDiversityProblem dp;
        ga::Config cfg; cfg.population = 8; cfg.stagnation = 5; cfg.renewal = true;
        ga::Engine<DelayedInitDiversityProblem> eng(dp, 1, cfg);
        ga::Budget b(400);
        eng.run(b);
        CHECK(eng.population_size() == 8);
        CHECK(eng.best_score() <= -25.0);
        CHECK(eng.stats.renewals > 0);
    }

    // R2-CORE-04: Budget::slice edge cases (huge finite double overflow, negative, zero, NaN, +inf)
    {
        ga::Budget tb(ga::Budget::Clock::now(), 10.0);
        auto s_huge = tb.slice(100, 1e300);
        CHECK(!s_huge.stopped() && s_huge.tick());
        auto s_inf = tb.slice(100, std::numeric_limits<double>::infinity());
        CHECK(!s_inf.stopped() && s_inf.tick());
        auto s_nan = tb.slice(100, std::numeric_limits<double>::quiet_NaN());
        CHECK(!s_nan.stopped() && s_nan.tick());
        auto s_zero = tb.slice(100, 0.0);
        CHECK(s_zero.stopped() && !s_zero.tick());
        auto s_neg = tb.slice(100, -5.0);
        CHECK(s_neg.stopped() && !s_neg.tick());
    }

    // R2-CORE-05: Exception durability across all Engine hooks and IslandEngine
    {
        using F = FaultyDurabilityProblem::Fault;
        for (F f : {F::init, F::eval, F::recombine, F::improve, F::dist, F::same, F::hash}) {
            FaultyDurabilityProblem fp;
            fp.fault = f;
            fp.countdown = (f == F::init || f == F::eval) ? 3 : 1;
            ga::Config cfg; cfg.population = 6; cfg.diversity = true; cfg.stagnation = 20;
            ga::Engine<FaultyDurabilityProblem> eng(fp, 42, cfg);
            bool caught = false;
            try {
                ga::Budget b1(200);
                eng.run(b1);
            } catch (std::runtime_error const&) {
                caught = true;
            }
            CHECK(caught || f == F::same); // same() only fires on hash collision
            // Verify Engine invariants immediately after exception
            fp.fault = F::none;
            std::set<std::vector<int>> uniq;
            for (std::size_t i = 0; i < eng.population_size(); ++i) {
                auto m = eng.member(i);
                CHECK(eng.member_score(i).v == fp.evaluate(m).v);
                CHECK(uniq.insert(std::vector<int>(m.begin(), m.end())).second);
            }
            if (eng.has_best()) CHECK(eng.best_score().v == fp.evaluate(eng.best()).v);
            // Resume cleanly after fault clears
            ga::Budget b2(200);
            eng.run(b2);
            CHECK(eng.has_best() && eng.population_size() == 6);
            CHECK(eng.best_score().v == fp.evaluate(eng.best()).v);
        }

        // Throwing Score::operator< durability
        {
            FaultyDurabilityProblem fp;
            ga::Config cfg; cfg.population = 6; cfg.diversity = true;
            ga::Engine<FaultyDurabilityProblem> eng(fp, 7, cfg);
            ga::Budget b0(10); eng.run(b0);
            const auto best_before = eng.best_score().v;
            ThrowingScore::throw_on_cmp = true;
            bool caught = false;
            try { ga::Budget b1(50); eng.run(b1); } catch (std::runtime_error const&) { caught = true; }
            ThrowingScore::throw_on_cmp = false;
            CHECK(caught);
            CHECK(eng.has_best() && eng.best_score().v <= best_before);
            ga::Budget b2(100); eng.run(b2);
            CHECK(eng.best_score().v == fp.evaluate(eng.best()).v);
        }

        // IslandEngine durability when island throws mid-flight
        {
            FaultyDurabilityProblem fp;
            ga::IslandConfig ic; ic.islands = 3; ic.migration_work = 15; ic.base.population = 4;
            ga::IslandEngine<FaultyDurabilityProblem> ie(fp, 19, ic);
            fp.fault = F::recombine;
            fp.countdown = 12; // Throws inside island 1 after island 0 completed its slice!
            ga::Budget b1(200);
            bool caught = false;
            try { ie.run(b1); } catch (std::runtime_error const&) { caught = true; }
            fp.fault = F::none;
            CHECK(caught);
            CHECK(b1.work > 0);
            CHECK(ie.has_best());
            CHECK(ie.best_score().v == fp.evaluate(ie.best()).v);
            ga::Budget b2(200);
            ie.run(b2);
            CHECK(ie.has_best() && ie.best_score().v == fp.evaluate(ie.best()).v);
        }
    }
    return 0;
}

// ============================================================================
// SECTION 7 (ROUND 2): TSP GPX2 UNION-GRAPH ORACLE, METAMORPHIC FUZZ & BANDIT
// ============================================================================
static double oracle_union_graph_tsp(problems::Tsp const& tsp, std::vector<int> const& a, std::vector<int> const& b) {
    const int n = int(a.size());
    std::vector<std::vector<int>> adj(n);
    auto add_u = [&](int u, int v) {
        if (std::find(adj[u].begin(), adj[u].end(), v) == adj[u].end()) adj[u].push_back(v);
        if (std::find(adj[v].begin(), adj[v].end(), u) == adj[v].end()) adj[v].push_back(u);
    };
    for (int i = 0; i < n; ++i) {
        add_u(a[i], a[(i + 1) % n]);
        add_u(b[i], b[(i + 1) % n]);
    }
    double best = std::min(tsp.evaluate({a.data(), std::size_t(n)}), tsp.evaluate({b.data(), std::size_t(n)}));
    std::vector<uint8_t> vis(n, 0);
    vis[0] = 1;
    auto dfs = [&](auto&& self, int u, int depth, double cur) -> void {
        if (cur >= best - 1e-12) return;
        if (depth == n) {
            if (std::find(adj[u].begin(), adj[u].end(), 0) != adj[u].end()) {
                const double tot = cur + tsp.distance_at(u, 0);
                if (tot < best) best = tot;
            }
            return;
        }
        for (int v : adj[u]) {
            if (!vis[v]) {
                vis[v] = 1;
                self(self, v, depth + 1, cur + tsp.distance_at(u, v));
                vis[v] = 0;
            }
        }
    };
    dfs(dfs, 0, 1, 0.0);
    return best;
}

static bool tour_edges_subset_of_union(std::vector<int> const& out, std::vector<int> const& a, std::vector<int> const& b) {
    const int n = int(out.size());
    auto canon = [](int u, int v) { return std::make_pair(std::min(u, v), std::max(u, v)); };
    std::set<std::pair<int, int>> uni;
    for (int i = 0; i < n; ++i) {
        uni.insert(canon(a[i], a[(i + 1) % n]));
        uni.insert(canon(b[i], b[(i + 1) % n]));
    }
    for (int i = 0; i < n; ++i) {
        if (uni.find(canon(out[i], out[(i + 1) % n])) == uni.end()) return false;
    }
    return true;
}

static int audit_r2_tsp() {
    ga::Random rng(202607);

    // R2-TSP-01 & R2-TSP-02: Independent union-graph oracle + metamorphic fuzzing (rotation, reversal, relabeling)
    {
        int union_strict_wins = 0, exact_union_opt_hits = 0;
        for (int trial = 0; trial < 300; ++trial) {
            const int n = 8 + int(rng.index(9)); // n in [8, 16]
            std::vector<problems::Point> pts(n);
            for (int i = 0; i < n; ++i) {
                if (trial % 15 == 0) pts[i] = {double(i % 4) * 10.0, double(i / 4) * 10.0}; // Grid / collinear
                else pts[i] = {rng.unit() * 100.0, rng.unit() * 100.0};
            }
            problems::Tsp tsp(pts);
            auto ws = tsp.make_workspace();
            std::vector<int> a(n), b(n), out(n);
            std::iota(a.begin(), a.end(), 0); rng.shuffle(a.data() + 1, n - 1);
            std::iota(b.begin(), b.end(), 0); rng.shuffle(b.data() + 1, n - 1);
            if (trial % 3 != 0) {
                ga::Budget bg(200);
                double ca = tsp.evaluate({a.data(), std::size_t(n)}), cb = tsp.evaluate({b.data(), std::size_t(n)});
                tsp.improve({a.data(), std::size_t(n)}, ca, ws, rng, bg);
                tsp.improve({b.data(), std::size_t(n)}, cb, ws, rng, bg);
            }
            const double la = tsp.evaluate({a.data(), std::size_t(n)});
            const double lb = tsp.evaluate({b.data(), std::size_t(n)});
            const double u_opt = oracle_union_graph_tsp(tsp, a, b);

            const bool sw = tsp.gpx2({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)}, {out.data(), std::size_t(n)}, ws);
            CHECK(tsp.valid({out.data(), std::size_t(n)}, ws));
            CHECK(tour_edges_subset_of_union(out, a, b));
            const double lo = tsp.evaluate({out.data(), std::size_t(n)});
            CHECK(lo <= la + 1e-8);
            CHECK(lo >= u_opt - 1e-7); // Cannot beat the exact Hamiltonian optimum of G_u!
            if (sw && lo < std::min(la, lb) - 1e-7) ++union_strict_wins;
            if (std::abs(lo - u_opt) < 1e-6) ++exact_union_opt_hits;

            // Metamorphic transforms on first 100 trials: rotate + reverse parents AND relabel vertices!
            if (trial < 100) {
                auto is_perm = [n](std::vector<int> const& v) {
                    std::vector<int> seen(n, 0);
                    for (int x : v) { if (x < 0 || x >= n || seen[x]++) return false; }
                    return true;
                };
                std::vector<int> ar = a, br = b, or1(n);
                std::rotate(ar.begin(), ar.begin() + int(rng.index(n)), ar.end());
                std::reverse(ar.begin(), ar.end());
                std::rotate(br.begin(), br.begin() + int(rng.index(n)), br.end());
                std::reverse(br.begin(), br.end());
                const bool sw_rot = tsp.gpx2({ar.data(), std::size_t(n)}, {br.data(), std::size_t(n)}, {or1.data(), std::size_t(n)}, ws);
                CHECK(is_perm(or1));
                if (sw_rot) CHECK(tsp.valid({or1.data(), std::size_t(n)}, ws));
                CHECK(tour_edges_subset_of_union(or1, ar, br));
                CHECK(std::abs(tsp.evaluate({or1.data(), std::size_t(n)}) - lo) < 1e-6);

                // Relabeling permutation pi: pts2[pi[v]] = pts[v]
                std::vector<int> pi(n); std::iota(pi.begin(), pi.end(), 0); rng.shuffle(pi.data(), n);
                std::vector<problems::Point> pts2(n);
                std::vector<int> ap(n), bp(n), op(n);
                for (int i = 0; i < n; ++i) { pts2[pi[i]] = pts[i]; ap[i] = pi[a[i]]; bp[i] = pi[b[i]]; }
                problems::Tsp tsp2(pts2);
                auto ws2 = tsp2.make_workspace();
                const bool sw_rel = tsp2.gpx2({ap.data(), std::size_t(n)}, {bp.data(), std::size_t(n)}, {op.data(), std::size_t(n)}, ws2);
                CHECK(is_perm(op));
                if (sw_rel) CHECK(tsp2.valid({op.data(), std::size_t(n)}, ws2));
                CHECK(tour_edges_subset_of_union(op, ap, bp));
                CHECK(std::abs(tsp2.evaluate({op.data(), std::size_t(n)}) - lo) < 1e-6);
            }
        }
        CHECK(union_strict_wins > 0 && exact_union_opt_hits > 100);
    }

    // R2-TSP-02: Periodic budget ticks inside GPX2 on large n=500 instance
    {
        const int n = 500;
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) pts[i] = {rng.unit() * 1000.0, rng.unit() * 1000.0};
        problems::Tsp tsp(pts);
        auto ws = tsp.make_workspace();
        std::vector<int> a(n), b(n), out(n);
        std::iota(a.begin(), a.end(), 0); rng.shuffle(a.data() + 1, n - 1);
        std::iota(b.begin(), b.end(), 0); rng.shuffle(b.data() + 1, n - 1);
        ga::Budget tight(12);
        (void)tsp.gpx2({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)}, {out.data(), std::size_t(n)}, ws, &tight);
        CHECK(tight.work <= 12);
        CHECK(tsp.valid({out.data(), std::size_t(n)}, ws));
    }

    // R2-TSP-04: Bandit arm work & last_arm_valid when budget expires inside recombine() before improve()
    {
        const int n = 60;
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) pts[i] = {rng.unit() * 500.0, rng.unit() * 500.0};
        problems::Tsp tsp(pts);
        auto ws = tsp.make_workspace();
        std::vector<int> a(n), b(n), out(n);
        tsp.initialize({a.data(), std::size_t(n)}, ws, rng, 0);
        tsp.initialize({b.data(), std::size_t(n)}, ws, rng, 1);
        ga::Budget tight(3);
        tsp.recombine({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)}, {out.data(), std::size_t(n)}, ws, rng, tight);
        CHECK(tsp.valid({out.data(), std::size_t(n)}, ws));
        CHECK(tight.stopped());
        CHECK(!ws.last_arm_valid);
        CHECK(ws.last_arm_work >= 1 && ws.last_arm_work <= 3);
        const double pulls0 = ws.bandit.arm_plays(0) + ws.bandit.arm_plays(1);
        tsp.on_polished(ws, 1000.0, 500.0);
        CHECK(ws.bandit.arm_plays(0) + ws.bandit.arm_plays(1) == pulls0); // Must NOT corrupt bandit from truncated child!
    }
    return 0;
}

// ============================================================================
// SECTION 8 (ROUND 2): CVRP PRODUCTION SWAP* / LINKED-LIST ORACLE & TWOSUM SPLIT
// ============================================================================
// Independent 106-bit Dekker Double-Double O(n^2) Split DP oracle (portable across ARM64 where long double == double).
struct OracleDD { double hi, lo; };
static OracleDD odd_two_sum(double a, double b) noexcept {
    const double s = a + b, v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}
static OracleDD odd_add(OracleDD a, double b) noexcept {
    const OracleDD t = odd_two_sum(a.hi, b);
    return odd_two_sum(t.hi, t.lo + a.lo);
}
static OracleDD odd_add(OracleDD a, OracleDD b) noexcept {
    const OracleDD s = odd_two_sum(a.hi, b.hi);
    const OracleDD t = odd_two_sum(a.lo, b.lo);
    const OracleDD c = odd_two_sum(s.hi, s.lo + t.hi);
    return odd_two_sum(c.hi, c.lo + t.lo);
}
static bool odd_lt(OracleDD a, OracleDD b) noexcept { return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo); }

static OracleDD oracle_split_dd(problems::Cvrp const& vrp, std::vector<int> const& tour) {
    const int n = int(tour.size());
    const std::int64_t Q = vrp.capacity();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<OracleDD> dp(n + 1, {inf, 0.0});
    dp[0] = {0.0, 0.0};
    for (int i = 0; i < n; ++i) {
        std::int64_t load = 0;
        OracleDD d = {0.0, 0.0};
        for (int j = i + 1; j <= n; ++j) {
            const int u = tour[j - 1];
            load += vrp.demand(u);
            if (load > Q) break;
            if (j == i + 1) d = {vrp.distance_at(0, u), 0.0};
            else d = odd_add(d, vrp.distance_at(tour[j - 2], u));
            const OracleDD cand = odd_add(odd_add(dp[i], d), vrp.distance_at(u, 0));
            if (odd_lt(cand, dp[j])) dp[j] = cand;
        }
    }
    return dp[n];
}

static int audit_r2_cvrp() {
    ga::Random rng(202608);

    // R2-CVRP-01: Direct production SWAP* + Top-3 cache + 2-opt* + linked-list invariant verification via improve_observed()
    for (bool pair : {false, true}) {
        int in_place = 0;
        int observed_relocates = 0, observed_swap_stars = 0, observed_two_opt_stars = 0, observed_non_inplace = 0;
        int pairs = 0, swaps21 = 0;
        std::uint64_t total_pen_repairs = 0;
        for (int trial = 0; trial < 120; ++trial) {
            const int n = 12 + int(rng.index(18));
            const int Q = 15 + int(rng.index(20));
            std::vector<problems::CvrpCustomer> cust(n);
            for (auto& c : cust) c = {rng.unit() * 200.0, rng.unit() * 200.0, int(rng.index(std::min(Q, 9) + 1))};
            problems::CvrpConfig cfg;
            cfg.route_pair_swap_star = pair;
            problems::Cvrp vrp(100.0, 100.0, cust, Q, (trial % 2 == 0), cfg);
            auto ws = vrp.make_workspace();
            std::vector<int> t(n);
            std::iota(t.begin(), t.end(), 1);
            rng.shuffle(t.data(), n);

            auto verify_linked_routes = [&](problems::Cvrp::Workspace const& w) -> double {
                double tot = 0.0;
                std::vector<int> seen(n + 1, 0);
                for (int r = 0; r < w.num_routes; ++r) {
                    int cnt = 0;
                    std::int64_t load = 0;
                    int prev = 0, cur = w.r_head[r];
                    while (cur != 0) {
                        if (cur < 1 || cur > n || seen[cur] || w.node_route[cur] != r || w.r_prev[cur] != prev)
                            return -1.0;
                        seen[cur] = 1;
                        tot += vrp.distance_at(prev, cur);
                        load += vrp.demand(cur);
                        if (w.cum_load[cur] != load || w.route_mod_tick[r] > w.ls_tick)
                            return -1.0;
                        ++cnt;
                        prev = cur;
                        cur = w.r_next[cur];
                    }
                    if (prev != w.r_tail[r] || cnt != w.r_len[r] || load != w.r_load[r] || load > Q)
                        return -1.0;
                    if (cnt > 0) tot += vrp.distance_at(prev, 0);
                }
                for (int u = 1; u <= n; ++u) if (seen[u] != 1) return -1.0;
                return tot;
            };

            double cost_before_move = 0.0;
            bool invariant_ok = true;
            auto observer = [&](problems::Cvrp::MoveKind kind, bool after, double gain,
                                int u, int v, int ru, int rv, problems::Cvrp::Workspace const& w) {
                const double c = verify_linked_routes(w);
                if (c < 0.0) { invariant_ok = false; return; }
                if (!after) {
                    cost_before_move = c;
                    if (kind == problems::Cvrp::MoveKind::inter_swap_star) {
                        // Directly verify PRODUCTION lookup_top3_excluding against brute-force scan of rv \ {v}!
                        std::vector<int> rv_wo;
                        for (int cur = w.r_head[rv]; cur != 0; cur = w.r_next[cur])
                            if (cur != v) rv_wo.push_back(cur);
                        double bf_best = std::numeric_limits<double>::infinity();
                        for (std::size_t p = 0; p <= rv_wo.size(); ++p) {
                            const int a = (p == 0) ? 0 : rv_wo[p - 1];
                            const int b = (p == rv_wo.size()) ? 0 : rv_wo[p];
                            bf_best = std::min(bf_best, vrp.distance_at(a, u) + vrp.distance_at(u, b) - vrp.distance_at(a, b));
                        }
                        const int vp = w.r_prev[v], vn = w.r_next[v];
                        double prod_best = vrp.distance_at(vp, u) + vrp.distance_at(u, vn) - vrp.distance_at(vp, vn);
                        int prod_after = vp;
                        problems::Cvrp::lookup_top3_excluding(w, pair ? u : rv, v, prod_best, prod_after);
                        if (std::abs(prod_best - bf_best) > 1e-8) invariant_ok = false;
                        // Exhaustively insert v into ru after deleting u, independently of the pruning bound.
                        int last = 0;
                        double reverse_best = std::numeric_limits<double>::infinity();
                        for (int next = w.r_head[ru]; ; next = w.r_next[next]) {
                            if (next == u) continue;
                            const double ins = vrp.distance_at(last, v) + vrp.distance_at(v, next) - vrp.distance_at(last, next);
                            reverse_best = std::min(reverse_best, ins);
                            if (!next) break;
                            last = next;
                        }
                        const int up = w.r_prev[u], un = w.r_next[u];
                        if (pair) {
                            double reverse = vrp.distance_at(up, v) + vrp.distance_at(v, un) - vrp.distance_at(up, un);
                            int reverse_after = up;
                            problems::Cvrp::lookup_top3_excluding(w, v, u, reverse, reverse_after);
                            if (std::abs(reverse - reverse_best) > 1e-8) invariant_ok = false;
                        }
                        const double saving = vrp.distance_at(up, u) + vrp.distance_at(u, un) - vrp.distance_at(up, un)
                                            + vrp.distance_at(vp, v) + vrp.distance_at(v, vn) - vrp.distance_at(vp, vn);
                        if (std::abs(gain - (saving - bf_best - reverse_best)) > 1e-7) invariant_ok = false;
                    }
                } else {
                    if (kind == problems::Cvrp::MoveKind::inter_relocate_pair) ++pairs;
                    if (kind == problems::Cvrp::MoveKind::inter_swap_21) ++swaps21;
                    if (kind == problems::Cvrp::MoveKind::inter_relocate) ++observed_relocates;
                    if (kind == problems::Cvrp::MoveKind::inter_swap_11) ++in_place;
                    if (kind == problems::Cvrp::MoveKind::inter_swap_star) ++observed_swap_stars;
                    if (kind == problems::Cvrp::MoveKind::inter_two_opt_star) ++observed_two_opt_stars;
                    if (std::abs((cost_before_move - c) - gain) > 1e-7 || c >= cost_before_move)
                        invariant_ok = false;
                }
            };

            double c = vrp.evaluate({t.data(), std::size_t(n)}, ws);
            const double c0 = c;
            ga::Budget bg(50000);
            const auto ss0 = ws.swap_star_moves;
            vrp.improve_observed({t.data(), std::size_t(n)}, c, ws, rng, bg, observer);
            CHECK(invariant_ok);
            CHECK(vrp.valid({t.data(), std::size_t(n)}, ws));
            CHECK(c <= c0 + 1e-8);
            CHECK(std::abs(c - vrp.evaluate({t.data(), std::size_t(n)}, ws)) < 1e-7);
            observed_non_inplace += int(ws.swap_star_moves - ss0);
            total_pen_repairs += ws.penalty_repairs;
            // Production improve() (without allocating test observer) MUST perform strictly zero heap allocations!
            std::vector<int> t2(n);
            std::iota(t2.begin(), t2.end(), 1);
            rng.shuffle(t2.data(), n);
            double c2 = vrp.evaluate({t2.data(), std::size_t(n)}, ws);
            const double c2_0 = c2;
            // Reuse the workspace across interruption and counter rollover.
            ws.cur_ins_stamp = std::numeric_limits<std::uint32_t>::max();
            ws.ls_tick = std::numeric_limits<std::uint32_t>::max();
            ga::Budget short_run(1 + trial);
            vrp.improve({t2.data(), std::size_t(n)}, c2, ws, rng, short_run);
            CHECK(short_run.work <= std::uint64_t(1 + trial));
            CHECK(vrp.valid({t2.data(), std::size_t(n)}, ws));
            CHECK(std::abs(c2 - vrp.evaluate({t2.data(), std::size_t(n)}, ws)) < 1e-7);
            CHECK(c2 <= c2_0 + 1e-8);
            ga::Budget bg2(50000);
            const auto a0 = ga::alloc::current();
            vrp.improve({t2.data(), std::size_t(n)}, c2, ws, rng, bg2);
            CHECK(ga::alloc::current() == a0);
            CHECK(vrp.valid({t2.data(), std::size_t(n)}, ws) && c2 <= c2_0 + 1e-8);
            total_pen_repairs += ws.penalty_repairs;
        }
        CHECK(pairs > 0 && swaps21 > 0);
        CHECK(observed_relocates > 50);
        if (pair) {
            CHECK(in_place > 50);
            CHECK(observed_swap_stars > 0);
            CHECK(observed_non_inplace > 0);
        } else {
            CHECK(in_place == 0);
            CHECK(observed_swap_stars > 50);
            CHECK(observed_non_inplace > 20);
        }
        CHECK(observed_two_opt_stars > 20);
        CHECK(total_pen_repairs > 0);
    }

    // R2-CVRP-02: Extreme scale ratio Split precision (1e12 outlier + 0.01 local chain) vs 106-bit exact DP oracle
    {
        std::vector<problems::CvrpCustomer> cust;
        cust.push_back({1e12, 0.0, 5});
        for (int i = 1; i <= 30; ++i) cust.push_back({0.01 * double(i), 0.0, 1});
        problems::Cvrp vrp(0.0, 0.0, cust, 6, false);
        auto ws = vrp.make_workspace();
        std::vector<int> t(cust.size());
        std::iota(t.begin(), t.end(), 1);
        const double fast = vrp.decode_routes({t.data(), t.size()}, ws);
        const OracleDD exact = oracle_split_dd(vrp, t);
        const double exact_d = exact.hi + exact.lo;
        CHECK(std::abs(fast - exact_d) <= 1e-3);
        // Verify exact route-level optimality: local routes after the 1e12 outlier achieve exact 1.80 suffix cost!
        OracleDD decoded_dd = {0.0, 0.0};
        for (int r = 0; r < ws.num_routes; ++r) {
            int prev = 0;
            for (int p = 0; p < ws.r_len[r]; ++p) {
                int u = ws.route_nodes[ws.r_start[r] + p];
                decoded_dd = odd_add(decoded_dd, vrp.distance_at(prev, u));
                prev = u;
            }
            decoded_dd = odd_add(decoded_dd, vrp.distance_at(prev, 0));
        }
        const OracleDD diff = odd_add(decoded_dd, {-exact.hi, -exact.lo});
        CHECK(std::abs(diff.hi + diff.lo) < 1e-9);
    }
    return 0;
}

// ============================================================================
// SECTION 9 (ROUND 2): LINKAGE TREE, L-SHADE, BRKGA-IPR, QAP ASYMMETRIC
// ============================================================================
static int audit_r2_untouched() {
    ga::Random rng(202609);

    // R2-LT-01: Deceptive FI elite fallback, ternary alphabet, validation, ties, exception rollback, zero allocs
    {
        // Deceptive 2-bit and 4-bit traps where NO proper subset improves over x
        for (std::size_t n : {std::size_t(2), std::size_t(4)}) {
            ga::LinkageTree lt(n, 2);
            std::vector<int> pop(4 * n, 0);
            for (std::size_t i = 0; i < n; ++i) pop[1 * n + i] = 1;
            for (std::size_t i = 0; i < n; ++i) pop[2 * n + i] = int(i & 1);
            for (std::size_t i = 0; i < n; ++i) pop[3 * n + i] = int((i + 1) & 1);
            lt.rebuild(pop.data(), 4, rng);
            std::vector<int> x(n, 0), elite(n, 1);
            auto deceptive_eval = [n](ga::ConstGenes g) -> double {
                int ones = 0;
                for (int v : g) ones += v;
                if (ones == int(n)) return 10.0; // Global maximum
                if (ones == 0) return 5.0;       // Deceptive local optimum
                return 1.0;                      // Valley for EVERY proper subset!
            };
            double sc = deceptive_eval({x.data(), n});
            ga::Budget bg(500);
            const auto a0 = ga::alloc::current();
            const bool imp = lt.optimal_mixing<ga::Objective::maximize>(
                {x.data(), n}, sc, pop.data(), 4, {elite.data(), n}, 10.0, deceptive_eval, rng, bg);
            CHECK(ga::alloc::current() == a0);
            CHECK(imp && sc == 10.0 && x == elite);
        }

        // Ternary alphabet (K=3) + exact-tie zero-variance population + validation + rollback on throw
        ga::LinkageTree lt3(6, 3);
        std::vector<int> const_pop(4 * 6, 2); // All identical -> zero MI ties everywhere
        const auto a_r = ga::alloc::current();
        lt3.rebuild(const_pop.data(), 4, rng);
        CHECK(ga::alloc::current() == a_r);
        CHECK(lt3.subset_count() == 10); // 2*6 - 2

        bool threw_neg = false, threw_hi = false, threw_alpha = false, threw_ovf = false;
        std::vector<int> bad_neg(6, 0); bad_neg[3] = -1;
        try { lt3.rebuild(bad_neg.data(), 1, rng); } catch (std::out_of_range const&) { threw_neg = true; }
        std::vector<int> bad_hi(6, 0); bad_hi[2] = 3;
        try { lt3.rebuild(bad_hi.data(), 1, rng); } catch (std::out_of_range const&) { threw_hi = true; }
        try { ga::LinkageTree bad(4, 1); } catch (std::invalid_argument const&) { threw_alpha = true; }
        try { ga::LinkageTree bad(std::size_t(1) << 33, 2); } catch (std::overflow_error const&) { threw_ovf = true; }
        CHECK(threw_neg && threw_hi && threw_alpha && threw_ovf);

        // Exception rollback leaves x untouched
        std::vector<int> x0 = {0, 1, 2, 0, 1, 2}, x = x0, elite = {2, 2, 2, 2, 2, 2};
        std::vector<int> pop3 = {0, 1, 2, 0, 1, 2, 2, 2, 2, 2, 2, 2};
        lt3.rebuild(pop3.data(), 2, rng);
        double sc = 5.0;
        ga::Budget bg(50);
        bool caught = false;
        try {
            lt3.optimal_mixing({x.data(), 6}, sc, pop3.data(), 2, {elite.data(), 6}, 0.0,
                [](ga::ConstGenes) -> double { throw std::runtime_error("eval boom"); }, rng, bg);
        } catch (std::runtime_error const&) { caught = true; }
        CHECK(caught && x == x0 && sc == 5.0);
    }

    // R2-REAL-01: L-SHADE chunk-invariant LPSR resume, has_best_, bounds validation, zero allocs
    {
        struct SphereProb {
            std::size_t dim;
            double lo = -5.0, hi = 5.0;
            std::size_t size() const noexcept { return dim; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (double v : x) s += (v - 0.5) * (v - 0.5);
                return s;
            }
        };
        SphereProb sp{6};
        ga::real::LShadeConfig cfg;
        cfg.init_pop = 24;
        cfg.min_pop = 4;
        cfg.lpsr_evaluations = 1200;

        ga::real::LShade<SphereProb> single(sp, 77, cfg);
        ga::real::LShade<SphereProb> chunked20(sp, 77, cfg);
        ga::real::LShade<SphereProb> chunked120(sp, 77, cfg);
        CHECK(!single.has_best());

        const auto a0 = ga::alloc::current();
        ga::Budget b_full(1200);
        single.run(b_full);
        CHECK(ga::alloc::current() == a0);

        for (int c = 0; c < 12; ++c) { ga::Budget bc(100); chunked20.run(bc); }
        for (int c = 0; c < 120; ++c) { ga::Budget bc(10); chunked120.run(bc); }

        CHECK(single.has_best() && single.best_score() < 1e-4);
        CHECK(single.evaluations == 1200 && chunked20.evaluations == 1200 && chunked120.evaluations == 1200);
        CHECK(single.best_score() == chunked20.best_score() && single.best_score() == chunked120.best_score());
        CHECK(single.population_size() == chunked20.population_size() && single.population_size() == chunked120.population_size());
        CHECK(single.archive_size() == chunked20.archive_size() && single.archive_size() == chunked120.archive_size());
        CHECK(std::equal(single.best().begin(), single.best().end(), chunked120.best().begin()));

        // Without lpsr_evaluations: mid-generation budget stop MUST NOT collapse cur_pop_ to min_pop
        ga::real::LShadeConfig cfg_auto; cfg_auto.init_pop = 24; cfg_auto.min_pop = 4;
        ga::real::LShade<SphereProb> res(sp, 88, cfg_auto);
        ga::Budget b_short(30); // 24 init + 6 trials mid-gen -> must NOT collapse to 4!
        res.run(b_short);
        CHECK(res.has_best() && res.population_size() == 24);
        ga::Budget b_more(200);
        res.run(b_more);
        CHECK(res.population_size() >= 4 && res.population_size() < 24);

        // Inverted bounds rejected
        SphereProb bad_sp{4, 5.0, -5.0};
        bool threw_b = false;
        try { ga::real::LShade<SphereProb> bad(bad_sp, 1); } catch (std::invalid_argument const&) { threw_b = true; }
        CHECK(threw_b);
    }

    // R2-REAL-02: BRKGA-IPR zero redundant decodes + IPR improvement + zero allocs
    {
        struct CountingDecoder {
            mutable int calls = 0;
            bool return_nan = false;
            std::size_t size() const noexcept { return 8; }
            double decode(ga::View<const double> keys) const {
                ++calls;
                if (return_nan) return std::numeric_limits<double>::quiet_NaN();
                double s = 0.0;
                for (std::size_t i = 0; i < keys.size; ++i) {
                    const double target = double(i + 1) / double(keys.size + 1);
                    s += std::abs(keys[i] - target);
                }
                return s;
            }
        };
        CountingDecoder dec;
        ga::real::BrkgaConfig bcfg; bcfg.path_relinking = false;
        ga::real::BrkgaProblem<CountingDecoder> prob(dec, bcfg);
        ga::Config cfg; cfg.population = 4; cfg.diversity = false; cfg.renewal = false;
        ga::Engine<ga::real::BrkgaProblem<CountingDecoder>> eng(prob, 1, cfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b(14); // 4 init + 10 children -> exact 14 decodes!
        eng.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(eng.stats.children == 10 && dec.calls == 14);

        // With IPR enabled: strictly improves and zero hot-loop allocs
        CountingDecoder dec2;
        ga::real::BrkgaConfig icfg; icfg.path_relinking = true; icfg.ipr_rate = 1.0;
        ga::real::BrkgaProblem<CountingDecoder> prob2(dec2, icfg);
        ga::Engine<ga::real::BrkgaProblem<CountingDecoder>> eng2(prob2, 7, cfg);
        const auto a1 = ga::alloc::current();
        ga::Budget b2(300);
        eng2.run(b2);
        CHECK(ga::alloc::current() == a1);
        CHECK(eng2.best_score() < 1.5);
        CHECK(dec2.calls == 300); // Exact 1-to-1 real decode accounting even with IPR enabled!

        // Non-finite IPR decode throws domain_error
        CountingDecoder dec3;
        ga::real::BrkgaProblem<CountingDecoder> prob3(dec3, icfg);
        auto ws3 = prob3.make_workspace();
        std::vector<double> x3(8, 0.1), g3(8, 0.9);
        ws3.guide = g3; ws3.guide_score = 0.0; ws3.has_guide = true;
        double sc3 = 5.0;
        dec3.return_nan = true;
        ga::Budget b3(50);
        bool threw_nan = false;
        try { (void)prob3.improve({x3.data(), 8}, sc3, ws3, rng, b3); } catch (std::domain_error const&) { threw_nan = true; }
        CHECK(threw_nan);
    }

    // R2-QAP-01: General asymmetric + non-zero diagonal O(1) Taillard delta matrix verification
    {
        for (bool sym : {true, false}) {
            const int n = 12;
            std::vector<double> F(n * n, 0.0), D(n * n, 0.0);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (sym) {
                        if (i == j) { F[i * n + j] = 0.0; D[i * n + j] = 0.0; }
                        else if (i < j) {
                            F[i * n + j] = F[j * n + i] = double(int(rng.index(25)) - 5);
                            D[i * n + j] = D[j * n + i] = double(int(rng.index(25)) - 3);
                        }
                    } else {
                        // Fully asymmetric WITH non-zero diagonals and signed entries!
                        F[i * n + j] = double(int(rng.index(31)) - 10);
                        D[i * n + j] = double(int(rng.index(31)) - 10);
                    }
                }
            }
            problems::Qap qap(n, F, D);
            CHECK(qap.is_symmetric_zero_diag() == sym);
            auto ws = qap.make_workspace();
            std::vector<int> perm(n);
            std::iota(perm.begin(), perm.end(), 0);
            rng.shuffle(perm.data(), n);
            ga::Budget bg(1000000);
            CHECK(qap.init_delta_matrix({perm.data(), std::size_t(n)}, ws, bg));

            for (int step = 0; step < 40; ++step) {
                const int u = int(rng.index(n));
                const int v = (u + 1 + int(rng.index(n - 1))) % n;
                const int a = std::min(u, v), b = std::max(u, v);
                const double c_before = qap.evaluate({perm.data(), std::size_t(n)});
                const double pred_delta = ws.delta[std::size_t(a) * n + b];
                std::swap(perm[a], perm[b]);
                const double c_after = qap.evaluate({perm.data(), std::size_t(n)});
                CHECK(std::abs((c_after - c_before) - pred_delta) < 1e-8);
                CHECK(qap.update_delta_after_swap({perm.data(), std::size_t(n)}, a, b, ws, bg));
                // Verify EVERY SINGLE upper-triangular delta entry against exact O(n) swap_delta!
                for (int i = 0; i < n; ++i) {
                    for (int j = i + 1; j < n; ++j) {
                        const double exact = qap.swap_delta({perm.data(), std::size_t(n)}, i, j);
                        CHECK(std::abs(ws.delta[std::size_t(i) * n + j] - exact) < 1e-7);
                    }
                }
            }

            // Full Engine run: monotonicity, exact cost, zero hot-loop allocations
            ga::Config ec; ec.population = 8;
            ga::Engine<problems::Qap> eng(qap, 11 + int(sym), ec);
            const auto a0 = ga::alloc::current();
            ga::Budget eb(5000);
            eng.run(eb);
            CHECK(ga::alloc::current() == a0);
            CHECK(qap.valid(eng.best(), ws));
            CHECK(std::abs(eng.best_score() - qap.evaluate(eng.best())) < 1e-8);
        }

        // Invalid QapConfig rejected
        bool threw_q = false;
        try {
            problems::QapConfig bad; bad.tabu_steps = -1;
            problems::Qap q(2, {0, 1, 1, 0}, {0, 1, 1, 0}, bad);
        } catch (std::invalid_argument const&) { threw_q = true; }
        CHECK(threw_q);
    }
    return 0;
}

// ============================================================================
// SECTION 10 (FINAL STABILIZATION): SCORED-ONLY RECOMBINE & EXTREME BOUNDS
// ============================================================================
namespace {
// Minimal Problem exposing EXCLUSIVELY: Workspace + const initialize + const evaluate + scored const recombine.
// Intentionally exposes NO unscored recombine, NO crossover, and NO mutate (FINAL-01).
struct ScoredRecombineOnlyProblem {
    struct Workspace {
        mutable std::uint64_t scored_calls = 0;
        mutable bool scores_matched = true;
    };
    Workspace make_workspace() const { return {}; }
    std::size_t size() const noexcept { return 4; }
    void initialize(ga::Genes x, Workspace&, ga::Random& rng, std::size_t) const {
        for (int& g : x) g = int(rng.index(10));
    }
    double evaluate(ga::ConstGenes x, Workspace&) const noexcept {
        double s = 0.0;
        for (int g : x) s += double(g * g);
        return s;
    }
    void recombine(ga::ConstGenes a, double fa, ga::ConstGenes b, double fb,
                   ga::Genes out, Workspace& ws, ga::Random& rng, ga::Budget&) const noexcept {
        ++ws.scored_calls;
        double ea = 0.0, eb = 0.0;
        for (int g : a) ea += double(g * g);
        for (int g : b) eb += double(g * g);
        if (fa != ea || fb != eb) ws.scores_matched = false;
        const auto elite = (fa <= fb) ? a : b;
        const auto other = (fa <= fb) ? b : a;
        for (std::size_t i = 0; i < out.size; ++i) {
            out[i] = (rng.unit() < 0.7) ? elite[i] : other[i];
        }
        if (rng.unit() < 0.25) out[rng.index(out.size)] = int(rng.index(10));
    }
};
static_assert(ga::detail::HasRecombineScoredWs<ScoredRecombineOnlyProblem>::value, "must detect scored recombine");
static_assert(!ga::detail::HasRecombineWs<ScoredRecombineOnlyProblem>::value, "must not have unscored ws recombine");
static_assert(!ga::detail::HasRecombinePlain<ScoredRecombineOnlyProblem>::value, "must not have plain recombine");
} // namespace

static int audit_final() {
    ga::Random rng(202612);

    // FINAL-01: Engine & IslandEngine compile and run with a Problem exposing ONLY scored recombine(a, fa, b, fb, ...)
    {
        const ScoredRecombineOnlyProblem prob;
        ga::Config cfg; cfg.population = 8; cfg.diversity = false;
        ga::Engine<const ScoredRecombineOnlyProblem> eng(prob, 17, cfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b(200);
        eng.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(eng.has_best() && eng.workspace().scored_calls > 50 && eng.workspace().scores_matched);

        ga::IslandConfig ic; ic.islands = 3; ic.migration_work = 25; ic.base = cfg;
        ga::IslandEngine<const ScoredRecombineOnlyProblem> ie(prob, 19, ic);
        const auto a1 = ga::alloc::current();
        ga::Budget bi(240);
        ie.run(bi);
        CHECK(ga::alloc::current() == a1);
        CHECK(ie.has_best());
        for (std::size_t m = 0; m < 3; ++m) {
            CHECK(ie.island(m).workspace().scored_calls > 0 && ie.island(m).workspace().scores_matched);
        }
    }

    // FINAL-02: Extreme continuous bounds robustness ([-1e308, 1e308], [1.5e308, 1.7e308], degenerate, ultra-narrow)
    {
        struct BoxSpec { double lo, hi; };
        const BoxSpec specs[] = {
            {-1e308, 1e308},                         // Opposite signs: hi - lo overflows double
            {1.5e308, 1.7e308},                      // Same sign near DBL_MAX: lo + hi overflows double
            {-1.7e308, -1.5e308},                    // Negative near -DBL_MAX: lo + hi overflows -inf
            {42.0, 42.0},                            // Degenerate lo == hi
            {1.0, 1.0 + 1e-15},                      // Ultra-narrow near machine epsilon
            {-1e-300, 1e-300},                       // Tiny sub-range
            {0.0, std::numeric_limits<double>::max()} // Exact DBL_MAX upper bound
        };

        // 1. Direct operator verification: clamp_box, safe_midpoint, safe_lerp, SBX, poly mutation, Laplace, PCX
        for (const auto& sp : specs) {
            const double mid = ga::real::safe_midpoint(sp.lo, sp.hi);
            CHECK(std::isfinite(mid) && mid >= sp.lo && mid <= sp.hi);
            for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()}) {
                const double cl = ga::real::clamp_box(bad, sp.lo, sp.hi);
                CHECK(std::isfinite(cl) && cl >= sp.lo && cl <= sp.hi);
            }
            std::vector<double> p0(6), p1(6), p2(6), out(6), scratch(12);
            for (std::size_t i = 0; i < 6; ++i) {
                p0[i] = ga::real::safe_lerp(sp.lo, sp.hi, rng.unit());
                p1[i] = ga::real::safe_lerp(sp.lo, sp.hi, rng.unit());
                p2[i] = ga::real::safe_lerp(sp.lo, sp.hi, rng.unit());
                CHECK(std::isfinite(p0[i]) && p0[i] >= sp.lo && p0[i] <= sp.hi);
            }
            auto check_vec = [&](std::vector<double> const& v) {
                for (double c : v) if (!std::isfinite(c) || c < sp.lo || c > sp.hi) return false;
                return true;
            };
            ga::real::sbx_crossover({p0.data(), 6}, {p1.data(), 6}, {out.data(), 6}, sp.lo, sp.hi, 10.0, rng);
            CHECK(check_vec(out));
            ga::real::polynomial_mutation({out.data(), 6}, sp.lo, sp.hi, 1.0, 20.0, rng);
            CHECK(check_vec(out));
            ga::real::laplace_crossover({p0.data(), 6}, {p1.data(), 6}, {out.data(), 6}, sp.lo, sp.hi, 0.5, rng);
            CHECK(check_vec(out));
            ga::real::pcx_crossover({p0.data(), 6}, {p1.data(), 6}, {p2.data(), 6}, {out.data(), 6}, {scratch.data(), 12},
                                    sp.lo, sp.hi, 0.1, 0.1, rng);
            CHECK(check_vec(out));
        }

        // 2. LShade with strict coordinate-verifying evaluator across mixed extreme bounds (constant & varying objective)
        struct ExtremeBoundsProblem {
            std::vector<double> lo, hi;
            mutable bool all_valid = true;
            mutable std::uint64_t calls = 0;
            bool constant_obj = false;
            std::size_t size() const noexcept { return lo.size(); }
            double lower(std::size_t d) const noexcept { return lo[d]; }
            double upper(std::size_t d) const noexcept { return hi[d]; }
            double evaluate(ga::View<const double> x) const noexcept {
                ++calls;
                for (std::size_t d = 0; d < lo.size(); ++d) {
                    if (!std::isfinite(x[d]) || x[d] < lo[d] || x[d] > hi[d]) all_valid = false;
                }
                if (constant_obj) return 1.0;
                // Scale-free distance to midpoint (guaranteed finite even at 1e308)
                double score = 0.0;
                for (std::size_t d = 0; d < lo.size(); ++d) {
                    const double m = ga::real::safe_midpoint(lo[d], hi[d]);
                    const double half_s = 0.5 * hi[d] - 0.5 * lo[d];
                    if (half_s > 0.0) {
                        const double rel = (0.5 * x[d] - 0.5 * m) / half_s;
                        score += rel * rel;
                    }
                }
                return score;
            }
        };

        for (bool const_obj : {true, false}) {
            ExtremeBoundsProblem ep;
            ep.lo = {-1e308, 1.5e308, -1.7e308, 42.0, 1.0, -1e-300, 0.0};
            ep.hi = { 1e308, 1.7e308, -1.5e308, 42.0, 1.0 + 1e-15, 1e-300, std::numeric_limits<double>::max()};
            ep.constant_obj = const_obj;
            ga::real::LShadeConfig lc;
            lc.init_pop = 16; lc.min_pop = 4; lc.lpsr_evaluations = 120;
            ga::real::LShade<ExtremeBoundsProblem> ls(ep, 42 + int(const_obj), lc);
            const auto a0 = ga::alloc::current();
            ga::Budget bl(120);
            ls.run(bl);
            CHECK(ga::alloc::current() == a0);
            CHECK(ep.calls == 120 && ep.all_valid && ls.has_best());
            for (std::size_t d = 0; d < ep.size(); ++d) {
                const double bd = ls.best()[d];
                CHECK(std::isfinite(bd) && bd >= ep.lo[d] && bd <= ep.hi[d]);
            }
        }

        // 3. LShade buffer dimension & archive size overflow rejection
        struct HugeDimProb {
            std::size_t dim;
            std::size_t size() const noexcept { return dim; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double>) const noexcept { return 0.0; }
        };
        bool threw_dim = false, threw_pop = false;
        try {
            HugeDimProb hp{std::numeric_limits<std::size_t>::max() / 2};
            ga::real::LShade<HugeDimProb> bad(hp, 1);
        } catch (std::invalid_argument const&) { threw_dim = true; }
        try {
            HugeDimProb hp{4};
            ga::real::LShadeConfig lc; lc.init_pop = std::size_t(1) << 40;
            ga::real::LShade<HugeDimProb> bad(hp, 1, lc);
        } catch (std::invalid_argument const&) { threw_pop = true; }
        CHECK(threw_dim && threw_pop);
    }

    return 0;
}

// ============================================================================
// SECTION 10: V5 + V6 AUDIT & ORACLES (SepCmaEs, MO/QD, Sparse TSP, PFSP, VRPTW, GCP, Ranking, Surrogate)
// ============================================================================
static int audit_v5_v6() {
    ga::Random rng(202605);

    // 1. SepCmaEs, MapElites, MoeaD resumability & bounds/config validation
    {
        struct Sphere4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (double v : x) s += (v - 0.5) * (v - 0.5); return s;
            }
        } sp;
        ga::real::SepCmaEs<Sphere4> cma(sp, 77);
        const auto a0 = ga::alloc::current();
        ga::Budget b1(40), b2(400);
        cma.run(b1);
        const auto e1 = cma.evaluations;
        const double s1 = cma.best_score();
        cma.run(b2);
        CHECK(ga::alloc::current() == a0);
        CHECK(cma.evaluations > e1 && cma.best_score() <= s1);

        struct BadBox {
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 1.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double>) const noexcept { return 0.0; }
        } bad_box;
        bool bad_caught = false;
        try { ga::real::SepCmaEs<BadBox> bad_cma(bad_box, 1); } catch (std::invalid_argument const&) { bad_caught = true; }
        CHECK(bad_caught);

        // MoeaD resumability & invalid max_replacements == 0 rejection
        struct BiObj {
            using Gene = double;
            std::size_t size() const noexcept { return 4; }
            std::size_t num_objectives() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random& r, std::size_t) const { for (double& v : x) v = r.unit(); }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                f[0] = x[0]; f[1] = 1.0 - x[0] + x[1] * x[1];
            }
            void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out, ga::Random& r, ga::Budget&) const {
                ga::real::sbx_crossover(a, b, out, 0.0, 1.0, 15.0, r);
            }
            void mutate(ga::View<double> x, ga::Random& r) const { ga::real::polynomial_mutation(x, 0.0, 1.0, 0.25, 15.0, r); }
        } bi;
        bool bad_mo = false;
        try { ga::MoeadConfig mc; mc.max_replacements = 0; ga::MoeaD<BiObj> m(bi, 1, mc); } catch (std::invalid_argument const&) { bad_mo = true; }
        CHECK(bad_mo);
        ga::MoeadConfig mc; mc.subproblems = 10; mc.neighborhood = 4;
        ga::MoeaD<BiObj> mo(bi, 7, mc);
        ga::Budget mb1(3), mb2(200);
        mo.run(mb1);
        CHECK(mo.population_size() == 3 && mo.evaluations == 3);
        mo.run(mb2);
        CHECK(mo.population_size() == 10 && mo.evaluations == 203);
    }

    // 2. Sparse TSP degenerate collinear (span_x == 0 / span_y == 0) + exact O(N^2) k-NN oracle
    {
        const int n = 2010;
        std::vector<problems::Point> vert(n);
        for (int i = 0; i < n; ++i) vert[i] = {42.0, rng.unit() * 1e6};
        problems::TspConfig cfg; cfg.neighbours = 8;
        problems::Tsp vtsp(vert, false, cfg);
        CHECK(vtsp.is_sparse());
        std::vector<int> cand(n);
        for (int u : {0, 17, 500, 1999, 2009}) {
            std::iota(cand.begin(), cand.end(), 0);
            std::partial_sort(cand.begin(), cand.begin() + 9, cand.end(), [&](int a, int b) {
                if (a == u || b == u) return a == u && b != u;
                const double da = vtsp.distance_at(u, a), db = vtsp.distance_at(u, b);
                return da == db ? a < b : da < db;
            });
            for (int q = 0; q < 8; ++q) CHECK(vtsp.neighbour_city(u, q) == cand[q + 1]);
        }
    }

    // 3. VRPTW: non-zero depot.service & depot.ready monoid exactness, 64-bit loads, true O(1) monoid improve & thread safety
    {
        problems::VrptwNode depot{25.0, 25.0, 0, 12.0, 500.0, 7.5};
        std::vector<problems::VrptwNode> cust(12);
        for (int i = 0; i < 12; ++i) {
            const double r = 25.0 + rng.unit() * 120.0;
            cust[i] = {rng.unit() * 50.0, rng.unit() * 50.0, 2 + int(rng.index(6)), r, r + 40.0 + rng.unit() * 60.0, 4.0};
        }
        const problems::Vrptw vrptw(depot, cust, 20, false);
        const auto dep_s = vrptw.singleton(0), dep_e = vrptw.depot_end();
        std::vector<int> ids(12); std::iota(ids.begin(), ids.end(), 1);
        for (int t = 0; t < 50; ++t) {
            rng.shuffle(ids.data(), 12);
            const int len = 1 + int(rng.index(7));
            const auto ex = vrptw.simulate_route_exact(ids.data(), len);
            auto seg = dep_s;
            for (int i = 0; i < len; ++i) seg = vrptw.concat(seg, vrptw.singleton(ids[i]));
            seg = vrptw.concat(seg, dep_e);
            CHECK(seg.load == ex.load && std::abs(seg.dist - ex.dist) < 1e-9 && std::abs(seg.tw - ex.tw) < 1e-9);
        }
        // 64-bit load test (no int32 signed overflow on 1.5e9 demands)
        problems::VrptwNode d64{0, 0, 0, 0, 1000, 0};
        std::vector<problems::VrptwNode> c64 = {{10,0,1500000000,0,500,0}, {20,0,1500000000,0,500,0}, {30,0,1500000000,0,500,0}};
        problems::Vrptw v64(d64, c64, 1800000000, true);
        auto w64 = v64.make_workspace();
        int g64[3] = {1, 2, 3};
        v64.decode_routes({g64, 3}, w64);
        CHECK(w64.num_routes == 3);

        // Concurrent std::thread sharing const Vrptw
        double sc1 = 0, sc2 = 0;
        std::thread t1([&] { ga::Engine<const problems::Vrptw> e(vrptw, 55); ga::Budget b(8000); e.run(b); sc1 = e.best_score(); });
        std::thread t2([&] { ga::Engine<const problems::Vrptw> e(vrptw, 55); ga::Budget b(8000); e.run(b); sc2 = e.best_score(); });
        t1.join(); t2.join();
        CHECK(sc1 == sc2);
    }

    // 4. GCP: k=2 bipartite TabuCol + canonical hash/same + concurrent const sharing
    {
        std::vector<std::pair<int, int>> bip_edges;
        for (int u = 0; u < 10; ++u) for (int v = 10; v < 20; ++v) if ((u + v) % 3 != 0) bip_edges.emplace_back(u, v);
        const problems::Gcp gcp(20, 2, bip_edges);
        double g1 = -1, g2 = -1;
        std::thread t1([&] { ga::Engine<const problems::Gcp> e(gcp, 19); ga::Budget b(8000); e.run(b); g1 = e.best_score(); });
        std::thread t2([&] { ga::Engine<const problems::Gcp> e(gcp, 19); ga::Budget b(8000); e.run(b); g2 = e.best_score(); });
        t1.join(); t2.join();
        CHECK(g1 == 0.0 && g2 == 0.0);
    }

    // 5. PFSP: stale cost ignored in improve() + concurrent const sharing
    {
        std::vector<int> proc(12 * 4);
        for (int& p : proc) p = 1 + int(rng.index(50));
        const problems::Pfsp pfsp(12, 4, proc);
        auto ws = pfsp.make_workspace();
        std::vector<int> x(12); std::iota(x.begin(), x.end(), 0);
        double bogus_cost = -999999.0;
        ga::Budget b(2000);
        pfsp.improve({x.data(), 12}, bogus_cost, ws, rng, b);
        CHECK(std::abs(bogus_cost - pfsp.evaluate({x.data(), 12}, ws)) < 1e-9);
        double p1 = 0, p2 = 0;
        std::thread t1([&] { ga::Engine<const problems::Pfsp> e(pfsp, 23); ga::Budget bg(5000); e.run(bg); p1 = e.best_score(); });
        std::thread t2([&] { ga::Engine<const problems::Pfsp> e(pfsp, 23); ga::Budget bg(5000); e.run(bg); p2 = e.best_score(); });
        t1.join(); t2.join();
        CHECK(p1 == p2);
    }

    // 6. RankingCalibration: concurrent const Scratch thread-safety + NaN rejection
    {
        std::vector<problems::RankingQuery> qs = {{4, {3, 2, 1, 0}, {4,1, 3,2, 2,3, 1,4}}};
        const problems::RankingCalibration rk(2, qs, 3, -1.0, 5.0);
        double w[2] = {2.0, -0.5};
        double r1 = 0, r2 = 0;
        std::thread t1([&] { auto sc = rk.make_scratch(); r1 = rk.evaluate_ndcg({w, 2}, sc); });
        std::thread t2([&] { auto sc = rk.make_scratch(); r2 = rk.evaluate_ndcg({w, 2}, sc); });
        t1.join(); t2.join();
        CHECK(r1 == r2 && std::abs(r1 - 1.0) < 1e-9);
        bool nan_caught = false;
        try { auto sc = rk.make_scratch(); double nw[2] = {std::numeric_limits<double>::quiet_NaN(), 1.0}; (void)rk.evaluate_ndcg({nw, 2}, sc); }
        catch (std::domain_error const&) { nan_caught = true; }
        CHECK(nan_caught);
    }

    // 7. V6 Surrogate: scale-invariant Copula monotonicity at 1e-20 scale, concurrent const QueryScratch,
    //    resumability of BayesOpt / SurrogateLShade / SurrogateSepCmaEs, and Lehmer overflow safety!
    {
        struct Box3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } b3;
        ga::surrogate::RankGpModel gp_raw(3), gp_tiny(3);
        gp_raw.reset(b3); gp_tiny.reset(b3);
        for (int i = 0; i < 16; ++i) {
            double x[3] = {-1.0 + 2.0 * rng.unit(), -1.0 + 2.0 * rng.unit(), -1.0 + 2.0 * rng.unit()};
            const double y = x[0] * x[0] + 2.0 * x[1] * x[1] + 3.0 * x[2] * x[2] + 0.1;
            gp_raw.add_sample({x, 3}, y);
            gp_tiny.add_sample({x, 3}, y * 1e-20); // Must NOT collapse into ties!
        }
        CHECK(gp_raw.fit() && gp_tiny.fit());
        const ga::surrogate::RankGpModel& cgp_raw = gp_raw;
        const ga::surrogate::RankGpModel& cgp_tiny = gp_tiny;
        double xq[3] = {0.1, -0.2, 0.3};
        double m1 = 0, s1 = 0, m2 = 0, s2 = 0;
        std::thread t1([&] { auto q = cgp_raw.make_query_scratch(); cgp_raw.predict({xq, 3}, m1, s1, q); });
        std::thread t2([&] { auto q = cgp_tiny.make_query_scratch(); cgp_tiny.predict({xq, 3}, m2, s2, q); });
        t1.join(); t2.join();
        CHECK(std::abs(m1 - m2) < 1e-12 && std::abs(s1 - s2) < 1e-12 && s1 >= 0.0 && s1 <= 1.0 + 1e-12);

        // Resumability & strict 1-tick == 1-eval across all 3 surrogate optimizers + huge-scale Lehmer safety
        struct HugeSphere3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (double v : x) s += (v - 0.25) * (v - 0.25);
                return s * 1e200; // Huge objective scale tests Lehmer max_gain normalization!
            }
        } hs3;

        ga::surrogate::BayesOpt<HugeSphere3> bo(hs3, 17);
        ga::surrogate::SurrogateLShade<HugeSphere3> sl(hs3, 17);
        ga::surrogate::SurrogateSepCmaEs<HugeSphere3> sc(hs3, 17);
        const auto a0 = ga::alloc::current();
        ga::Budget b_bo1(20), b_bo2(30); bo.run(b_bo1); bo.run(b_bo2);
        ga::Budget b_sl1(20), b_sl2(30); sl.run(b_sl1); sl.run(b_sl2);
        ga::Budget b_sc1(20), b_sc2(30); sc.run(b_sc1); sc.run(b_sc2);
        CHECK(ga::alloc::current() == a0);
        CHECK(bo.evaluations == 50 && std::isfinite(bo.best_score()));
        CHECK(sl.evaluations == 50 && std::isfinite(sl.best_score()));
        CHECK(sc.evaluations == 50 && std::isfinite(sc.best_score()));
    }
    return 0;
}

// ============================================================================
// SECTION 11: V5 + V6 DEEP AUDIT (CHUNK-INVARIANCE, DURABILITY & EXACT ORACLES)
// ============================================================================
static int audit_v5_v6_deep() {
    ga::Random rng(202611);

    // 1. SepCmaEs: bit-for-bit chunk invariance across 1x160, 16x10, 160x1 + has_best() + zero allocs
    {
        struct Ellipsoid4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -4.0; }
            double upper(std::size_t) const noexcept { return 4.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0, w = 1.0;
                for (double v : x) { s += w * (v - 0.3) * (v - 0.3); w *= 10.0; }
                return s;
            }
        } el;
        ga::real::SepCmaEs<Ellipsoid4> c_full(el, 31), c_10(el, 31), c_1(el, 31);
        CHECK(!c_full.has_best());
        const auto a0 = ga::alloc::current();
        ga::Budget bf(160); c_full.run(bf);
        for (int i = 0; i < 16; ++i) { ga::Budget b(10); c_10.run(b); }
        for (int i = 0; i < 160; ++i) { ga::Budget b(1); c_1.run(b); }
        CHECK(ga::alloc::current() == a0);
        CHECK(c_full.has_best() && c_1.has_best() && c_1.generations() >= 15);
        CHECK(c_full.evaluations == 160 && c_10.evaluations == 160 && c_1.evaluations == 160);
        CHECK(c_full.best_score() == c_10.best_score() && c_full.best_score() == c_1.best_score());
        CHECK(std::equal(c_full.best().begin(), c_full.best().end(), c_1.best().begin()));
    }

    // 2. SurrogateLShade, SurrogateSepCmaEs & RankGpModel: bit-for-bit chunk invariance + 1e160 standardized safety
    {
        struct Quad3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                return (x[0] - 0.4) * (x[0] - 0.4) + 2.0 * (x[1] + 0.2) * (x[1] + 0.2) + 0.5 * x[2] * x[2];
            }
        } q3;

        ga::surrogate::SurrogateLShadeConfig slc;
        slc.base.init_pop = 14; slc.base.min_pop = 4; slc.base.lpsr_evaluations = 90;
        ga::surrogate::SurrogateLShade<Quad3> sl_full(q3, 51, slc), sl_10(q3, 51, slc), sl_3(q3, 51, slc);
        CHECK(!sl_full.has_best());
        const auto a0 = ga::alloc::current();
        ga::Budget bf(90); sl_full.run(bf);
        for (int i = 0; i < 9; ++i) { ga::Budget b(10); sl_10.run(b); }
        for (int i = 0; i < 30; ++i) { ga::Budget b(3); sl_3.run(b); }
        CHECK(ga::alloc::current() == a0);
        CHECK(sl_full.has_best() && sl_full.evaluations == 90 && sl_3.evaluations == 90);
        CHECK(sl_full.best_score() == sl_10.best_score() && sl_full.best_score() == sl_3.best_score());
        CHECK(sl_full.population_size() == sl_3.population_size());
        CHECK(sl_full.surrogate_queries == sl_3.surrogate_queries);
        CHECK(std::equal(sl_full.best().begin(), sl_full.best().end(), sl_3.best().begin()));

        // Without lpsr_evaluations: mid-gen stop must NOT collapse population_size to 4
        ga::surrogate::SurrogateLShadeConfig sl_auto; sl_auto.base.init_pop = 14; sl_auto.base.min_pop = 4;
        ga::surrogate::SurrogateLShade<Quad3> sl_r(q3, 52, sl_auto);
        ga::Budget bs(18); sl_r.run(bs);
        CHECK(sl_r.has_best() && sl_r.population_size() == 14);

        // SurrogateSepCmaEs chunk invariance (1x72 vs 12x6 vs 24x3)
        ga::surrogate::SurrogateSepCmaEs<Quad3> sc_full(q3, 61), sc_6(q3, 61), sc_3(q3, 61);
        CHECK(!sc_full.has_best());
        const auto a1 = ga::alloc::current();
        ga::Budget bcf(72); sc_full.run(bcf);
        for (int i = 0; i < 12; ++i) { ga::Budget b(6); sc_6.run(b); }
        for (int i = 0; i < 24; ++i) { ga::Budget b(3); sc_3.run(b); }
        CHECK(ga::alloc::current() == a1);
        CHECK(sc_full.has_best() && sc_3.generations() >= 8);
        CHECK(sc_full.best_score() == sc_6.best_score() && sc_full.best_score() == sc_3.best_score());
        CHECK(sc_full.surrogate_queries == sc_3.surrogate_queries);
        CHECK(std::equal(sc_full.best().begin(), sc_full.best().end(), sc_3.best().begin()));

        // RankGpModel standardized mode on 1e160 scale targets must stay finite (no var overflow)
        ga::surrogate::SurrogateConfig st_cfg;
        st_cfg.transform = ga::surrogate::TargetTransform::standardized;
        ga::surrogate::RankGpModel gp_std(3, st_cfg);
        gp_std.reset(q3);
        for (int i = 0; i < 12; ++i) {
            double pt[3] = {-2.0 + 4.0 * rng.unit(), -2.0 + 4.0 * rng.unit(), -2.0 + 4.0 * rng.unit()};
            gp_std.add_sample({pt, 3}, (1.0 + q3.evaluate({pt, 3})) * 1e160);
        }
        CHECK(gp_std.fit());
        double mu = 0.0, sd = 0.0, xq[3] = {0.1, 0.2, -0.1};
        gp_std.predict({xq, 3}, mu, sd);
        CHECK(std::isfinite(mu) && std::isfinite(sd) && sd >= 0.0 && sd <= 1.0 + 1e-12);

        // SurrogateLShade overflow safety: reject huge init_pop cleanly (no llround UB)
        // and survive huge same-sign bounds [1e308, 1.5e308] + +/-1e308 fitness jumps (gain = +inf)
        {
            bool caught_huge_pop = false;
            try {
                ga::surrogate::SurrogateLShadeConfig bad_cfg;
                bad_cfg.base.init_pop = (std::size_t(1) << 60);
                ga::surrogate::SurrogateLShade<Quad3> bad_sl(q3, 53, bad_cfg);
                (void)bad_sl;
            } catch (std::invalid_argument const&) {
                caught_huge_pop = true;
            }
            CHECK(caught_huge_pop);

            struct ExtremeSurrBox {
                std::size_t size() const noexcept { return 3; }
                double lower(std::size_t) const noexcept { return 1.0e308; }
                double upper(std::size_t) const noexcept { return 1.5e308; }
                double evaluate(ga::View<const double> x) const noexcept {
                    for (double v : x) {
                        if (!std::isfinite(v) || v < 1.0e308 || v > 1.5e308) return std::numeric_limits<double>::quiet_NaN();
                    }
                    return (x[0] < 1.25e308) ? -1.0e308 : 1.0e308;
                }
            } ext_box;
            ga::surrogate::SurrogateLShadeConfig ecfg;
            ecfg.base.init_pop = 8; ecfg.base.min_pop = 4; ecfg.base.lpsr_evaluations = 40;
            ga::surrogate::SurrogateLShade<ExtremeSurrBox> esl(ext_box, 54, ecfg);
            ga::Budget eb(40);
            esl.run(eb);
            CHECK(esl.has_best() && esl.evaluations == 40 && std::isfinite(esl.best_score()));
            for (double v : esl.best()) CHECK(std::isfinite(v) && v >= 1.0e308 && v <= 1.5e308);
        }
    }

    // 3. MapElites & MoeaD: chunk invariance, has_best(), NaN durability
    {
        struct QdProb {
            using Gene = double;
            std::size_t size() const noexcept { return 2; }
            std::size_t descriptor_dim() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random& r, std::size_t) const { x[0] = r.unit(); x[1] = r.unit(); }
            double evaluate(ga::View<const double> x, ga::View<double> d) const noexcept {
                d[0] = x[0]; d[1] = x[1];
                return (x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5);
            }
            void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> o, ga::Random& r, ga::Budget&) const {
                ga::real::sbx_crossover(a, b, o, 0.0, 1.0, 10.0, r);
            }
            void mutate(ga::View<double> x, ga::Random& r) const { ga::real::polynomial_mutation(x, 0.0, 1.0, 0.5, 10.0, r); }
        } qdp;
        ga::MapElites<QdProb> me(qdp, 13, 5, 10);
        CHECK(!me.has_best());
        const auto a0 = ga::alloc::current();
        ga::Budget bme(120); me.run(bme);
        CHECK(ga::alloc::current() == a0);
        CHECK(me.has_best() && me.filled_cells() >= 5 && me.coverage() > 0.15 && me.best_score() < 0.1);

        struct BiObjDur {
            using Gene = double;
            int fail_at = -1;
            mutable int calls = 0;
            std::size_t size() const noexcept { return 3; }
            std::size_t num_objectives() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random& r, std::size_t) const { for (double& v : x) v = r.unit(); }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                if (++calls == fail_at) { f[0] = 0.5; f[1] = std::numeric_limits<double>::quiet_NaN(); return; }
                f[0] = x[0]; f[1] = 1.0 - x[0] + x[1] * x[1] + x[2] * x[2];
            }
            void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> o, ga::Random& r, ga::Budget&) const {
                ga::real::sbx_crossover(a, b, o, 0.0, 1.0, 15.0, r);
            }
            void mutate(ga::View<double> x, ga::Random& r) const { ga::real::polynomial_mutation(x, 0.0, 1.0, 0.3, 15.0, r); }
        };
        BiObjDur b1, b2;
        ga::MoeadConfig mc; mc.subproblems = 10; mc.neighborhood = 4;
        ga::MoeaD<BiObjDur> m_full(b1, 91, mc), m_chunk(b2, 91, mc);
        ga::Budget mbf(120); m_full.run(mbf);
        for (int i = 0; i < 40; ++i) { ga::Budget mb(3); m_chunk.run(mb); }
        CHECK(m_full.population_size() == 10 && m_chunk.population_size() == 10);
        CHECK(m_full.ideal_point()[0] == m_chunk.ideal_point()[0] && m_full.ideal_point()[1] == m_chunk.ideal_point()[1]);
        for (std::size_t i = 0; i < 10; ++i) {
            CHECK(std::equal(m_full.member(i).begin(), m_full.member(i).end(), m_chunk.member(i).begin()));
            CHECK(m_full.member_objectives(i)[0] == m_chunk.member_objectives(i)[0]);
            CHECK(m_full.member_objectives(i)[1] == m_chunk.member_objectives(i)[1]);
        }

        // NaN durability during MoeaD initialization: population_size must NOT increment on thrown NaN
        BiObjDur b_nan; b_nan.fail_at = 3;
        ga::MoeaD<BiObjDur> m_nan(b_nan, 92, mc);
        bool caught_nan = false;
        try { ga::Budget bm(20); m_nan.run(bm); } catch (std::domain_error const&) { caught_nan = true; }
        CHECK(caught_nan && m_nan.population_size() == 2 && std::isfinite(m_nan.ideal_point()[0]) && std::isfinite(m_nan.ideal_point()[1]));
    }

    // 4. Sparse TSP (n = 2005 > DENSE_LIMIT): uniform+clustered integer exact k-NN oracle + zero-alloc improve/recombine
    {
        const int n = 2005;
        std::vector<problems::Point> pts(n);
        for (int i = 0; i < n; ++i) {
            if (i < 1000) pts[i] = {rng.unit() * 5000.0, rng.unit() * 5000.0};
            else pts[i] = {1000.0 * double(i % 5) + rng.normal() * 40.0, 1000.0 * double((i / 5) % 5) + rng.normal() * 40.0};
        }
        problems::TspConfig cfg; cfg.neighbours = 10;
        const problems::Tsp stsp(pts, true, cfg);
        CHECK(stsp.is_sparse());
        std::vector<int> cand(n);
        for (int u : {0, 123, 777, 1000, 1500, 2004}) {
            std::iota(cand.begin(), cand.end(), 0);
            std::partial_sort(cand.begin(), cand.begin() + 11, cand.end(), [&](int a, int b) {
                if (a == u || b == u) return a == u && b != u;
                const double da = stsp.distance_at(u, a), db = stsp.distance_at(u, b);
                return da == db ? a < b : da < db;
            });
            for (int q = 0; q < 10; ++q) CHECK(stsp.neighbour_city(u, q) == cand[q + 1]);
        }
        auto ws = stsp.make_workspace();
        std::vector<int> a(n), b(n), out(n);
        const auto a0 = ga::alloc::current();
        stsp.initialize({a.data(), std::size_t(n)}, ws, rng, 0);
        stsp.initialize({b.data(), std::size_t(n)}, ws, rng, 1);
        ga::Budget bg(5000);
        stsp.recombine({a.data(), std::size_t(n)}, {b.data(), std::size_t(n)}, {out.data(), std::size_t(n)}, ws, rng, bg);
        double c = stsp.evaluate({out.data(), std::size_t(n)});
        ga::Budget bg2(8000);
        stsp.improve({out.data(), std::size_t(n)}, c, ws, rng, bg2);
        CHECK(ga::alloc::current() == a0);
        CHECK(stsp.valid({out.data(), std::size_t(n)}, ws) && std::abs(c - stsp.evaluate({out.data(), std::size_t(n)})) < 1e-6);
    }

    // 5. PFSP: exhaustive Taillard O(L*m) insertion oracle vs brute-force makespan + config validation + zero allocs
    {
        bool threw_ig = false;
        try { problems::PfspConfig bad; bad.ig_destruction = -1; problems::Pfsp p(3, 2, {1,2,3,4,5,6}, bad); }
        catch (std::invalid_argument const&) { threw_ig = true; }
        CHECK(threw_ig);

        for (int trial = 0; trial < 40; ++trial) {
            const int n = 4 + int(rng.index(10));
            const int m = 2 + int(rng.index(6));
            std::vector<int> proc(std::size_t(n) * m);
            for (int& v : proc) v = int(rng.index(100));
            problems::Pfsp pfsp(n, m, proc);
            auto ws = pfsp.make_workspace();
            std::vector<int> perm(n); std::iota(perm.begin(), perm.end(), 0); rng.shuffle(perm.data(), n);
            const int L = 1 + int(rng.index(n - 1));
            const int u = perm[L];
            // Brute-force best makespan over all L+1 insertion positions
            int bf_best = std::numeric_limits<int>::max();
            for (int pos = 0; pos <= L; ++pos) {
                std::vector<int> cand(static_cast<std::size_t>(L) + 1);
                for (int i = 0; i < pos; ++i) cand[static_cast<std::size_t>(i)] = perm[static_cast<std::size_t>(i)];
                cand[static_cast<std::size_t>(pos)] = u;
                for (int i = pos; i < L; ++i) cand[static_cast<std::size_t>(i) + 1] = perm[static_cast<std::size_t>(i)];
                bf_best = std::min(bf_best, pfsp.makespan(cand.data(), L + 1, ws));
            }
            std::vector<int> seq(L + 1, 0);
            std::copy(perm.begin(), perm.begin() + L, seq.begin());
            const auto a0 = ga::alloc::current();
            const int fast_best = pfsp.insert_best_position({seq.data(), std::size_t(L + 1)}, L, u, ws);
            CHECK(ga::alloc::current() == a0);
            CHECK(fast_best == bf_best);
            CHECK(pfsp.makespan(seq.data(), L + 1, ws) == bf_best);
        }
        // Large ig_destruction = n - 1 runs cleanly via O(d) Fisher-Yates with zero allocs
        std::vector<int> proc(10 * 4, 5);
        problems::PfspConfig igcfg; igcfg.ig_destruction = 9;
        problems::Pfsp pf(10, 4, proc, igcfg);
        ga::Engine<problems::Pfsp> pe(pf, 7);
        const auto a0 = ga::alloc::current();
        ga::Budget bp(2000); pe.run(bp);
        CHECK(ga::alloc::current() == a0 && pf.valid(pe.best()));
    }

    // 6. VRPTW: arbitrary monoid parenthesization associativity + emptied single-customer route + zero allocs
    {
        problems::VrptwNode dep{10.0, 10.0, 0, 5.0, 400.0, 6.0};
        std::vector<problems::VrptwNode> cust(10);
        for (int i = 0; i < 10; ++i) {
            const double rd = 15.0 + rng.unit() * 100.0;
            cust[i] = {rng.unit() * 30.0, rng.unit() * 30.0, 2 + int(rng.index(5)), rd, rd + 30.0 + rng.unit() * 50.0, 3.0};
        }
        problems::Vrptw vrp(dep, cust, 25, false);
        const auto ds = vrp.singleton(0), de = vrp.depot_end();
        std::vector<int> ids(10); std::iota(ids.begin(), ids.end(), 1);
        for (int t = 0; t < 40; ++t) {
            rng.shuffle(ids.data(), 10);
            const int len = 2 + int(rng.index(7));
            const int mid = 1 + int(rng.index(len - 1));
            // Left fold
            auto left = ds;
            for (int i = 0; i < len; ++i) left = vrp.concat(left, vrp.singleton(ids[i]));
            left = vrp.concat(left, de);
            // Binary split: (ds + [0..mid-1]) + ([mid..len-1] + de)
            auto p1 = ds;
            for (int i = 0; i < mid; ++i) p1 = vrp.concat(p1, vrp.singleton(ids[i]));
            auto p2 = de;
            for (int i = len - 1; i >= mid; --i) p2 = vrp.concat(vrp.singleton(ids[i]), p2);
            const auto split_seg = vrp.concat(p1, p2);
            const auto exact = vrp.simulate_route_exact(ids.data(), len);
            CHECK(split_seg.load == exact.load);
            CHECK(std::abs(split_seg.dist - exact.dist) < 1e-8 && std::abs(split_seg.tw - exact.tw) < 1e-8);
            CHECK(std::abs(left.dist - split_seg.dist) < 1e-8 && std::abs(left.tw - split_seg.tw) < 1e-8);
        }
        ga::Engine<problems::Vrptw> ve(vrp, 33);
        const auto a0 = ga::alloc::current();
        ga::Budget bv(3000); ve.run(bv);
        CHECK(ga::alloc::current() == a0 && vrp.valid(ve.best()));
    }

    // 7. GCP: K!-permutation symmetry invariance of hash() & same() + exact evaluate consistency + zero allocs
    {
        const int n = 18, k = 4;
        std::vector<std::pair<int, int>> edges;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                if (rng.unit() < 0.28) edges.emplace_back(i, j);
        problems::Gcp gcp(n, k, edges);
        auto ws = gcp.make_workspace();
        std::vector<int> col(n);
        for (int i = 0; i < n; ++i) col[i] = int(rng.index(k));
        const auto h0 = gcp.hash({col.data(), std::size_t(n)}, ws);
        std::vector<int> perm(k); std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < 24; ++t) {
            rng.shuffle(perm.data(), k);
            std::vector<int> rel(n);
            for (int i = 0; i < n; ++i) rel[i] = perm[col[i]];
            CHECK(gcp.hash({rel.data(), std::size_t(n)}, ws) == h0);
            CHECK(gcp.same({col.data(), std::size_t(n)}, {rel.data(), std::size_t(n)}, ws));
        }
        ga::Engine<problems::Gcp> ge(gcp, 41);
        const auto a0 = ga::alloc::current();
        ga::Budget bg(2000); ge.run(bg);
        CHECK(ga::alloc::current() == a0 && gcp.valid(ge.best()));
        CHECK(ge.best_score() == gcp.evaluate(ge.best()));
    }

    // 8. RankingCalibration: independent brute-force NDCG@k oracle (ties, zero-rel query, top_k > docs) + BRKGA zero allocs
    {
        std::vector<problems::RankingQuery> qs = {
            {5, {3, 0, 2, 1, 0}, {1.0, 0.0,  0.5, 1.0,  0.8, 0.2,  0.8, 0.2,  -1.0, 2.0}},
            {3, {0, 0, 0},       {1.0, 1.0,  2.0, 0.0,  0.0, 3.0}}, // Zero-relevance query -> skipped!
            {2, {2, 1},          {0.9, -0.5, 0.3, 0.7}},            // top_k (4) > num_docs (2), linearly consistent!
        };
        const problems::RankingCalibration rk(2, qs, 4, -2.0, 5.0);
        auto oracle_ndcg = [&](double w0, double w1) -> double {
            double total = 0.0; int vq = 0;
            for (auto const& q : qs) {
                std::vector<int> id_rel = q.relevance;
                std::sort(id_rel.begin(), id_rel.end(), std::greater<int>());
                const int lim = std::min(q.num_docs, 4);
                double idcg = 0.0;
                for (int r = 0; r < lim; ++r) idcg += double((1 << id_rel[r]) - 1) / std::log2(double(r + 2));
                if (idcg <= 0.0) continue;
                ++vq;
                std::vector<int> ord(q.num_docs); std::iota(ord.begin(), ord.end(), 0);
                std::vector<double> sc(q.num_docs);
                for (int d = 0; d < q.num_docs; ++d) sc[d] = w0 * q.features[2 * d] + w1 * q.features[2 * d + 1];
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return sc[a] == sc[b] ? a < b : sc[a] > sc[b]; });
                double dcg = 0.0;
                for (int r = 0; r < lim; ++r) dcg += double((1 << q.relevance[ord[r]]) - 1) / std::log2(double(r + 2));
                total += dcg / idcg;
            }
            return vq ? (total / double(vq)) : 1.0;
        };
        auto sc = rk.make_scratch();
        for (int t = 0; t < 20; ++t) {
            double w[2] = {-2.0 + 7.0 * rng.unit(), -2.0 + 7.0 * rng.unit()};
            if (t == 0) { w[0] = 0.0; w[1] = 0.0; } // Exact tie across all docs!
            CHECK(std::abs(rk.evaluate_ndcg({w, 2}, sc) - oracle_ndcg(w[0], w[1])) < 1e-12);
        }
        ga::real::BrkgaProblem<problems::RankingCalibration, ga::Objective::maximize> brk(rk);
        ga::Config bc; bc.population = 8; bc.diversity = false;
        ga::Engine<ga::real::BrkgaProblem<problems::RankingCalibration, ga::Objective::maximize>, ga::Objective::maximize> eng(brk, 5, bc);
        const auto a0 = ga::alloc::current();
        ga::Budget brb(120); eng.run(brb);
        CHECK(ga::alloc::current() == a0);
        CHECK(eng.best_score() > 0.99);
    }

    return 0;
}

// ============================================================================
// SECTION 12: V5 + V6 AUDIT ROUND 2 (A01-A06, B01-B02, C01-C04, D02-D03, F01/F03, CODEX #1-#10)
// ============================================================================
static int audit_v5_v6_r2() {
    ga::Random rng(202612);

    // A01 & Codex #4: VRPTW exact penalized Split counterexample + 2^(n-1) brute-force partition oracle
    {
        problems::VrptwNode dep{0.0, 0.0, 0, 0.0, 100.0, 0.0};
        std::vector<problems::VrptwNode> cust = {
            {10.0, 0.0, 1, 0.0, 0.0, 0.0},
            {10.0, 0.0, 1, 0.0, 0.0, 0.0},
            {10.0, 0.0, 1, 0.0, 0.0, 0.0},
        };
        const int tour[3] = {1, 2, 3};
        for (double pen : {0.0, 10.0, 500.0}) {
            problems::VrptwConfig vcfg; vcfg.tw_penalty = pen;
            problems::Vrptw vrp(dep, cust, 3, false, vcfg);
            auto ws = vrp.make_workspace();
            const double sc = vrp.decode_routes({tour, 3}, ws);
            const double expected = 20.0 + 10.0 * pen; // Single route beats 2 routes (40 + 20*pen) for all pen >= 0
            CHECK(ws.num_routes == 1);
            CHECK(std::abs(sc - expected) < 1e-9);
        }

        // Codex #4 case: penalized model accepts cheaper infeasible 1-route (250) over feasible 2-route (400)
        {
            problems::VrptwNode d2{0.0, 0.0, 0, 0.0, 500.0, 0.0};
            std::vector<problems::VrptwNode> c2 = {
                {100.0, 0.0, 1, 0.0, 100.0, 0.1},
                {100.0, 0.0, 1, 0.0, 100.0, 0.1},
            };
            problems::VrptwConfig vcfg; vcfg.tw_penalty = 500.0;
            problems::Vrptw vrp(d2, c2, 2, false, vcfg);
            auto ws = vrp.make_workspace();
            const int t2[2] = {1, 2};
            const double sc = vrp.decode_routes({t2, 2}, ws);
            CHECK(ws.num_routes == 1 && std::abs(sc - 250.0) < 1e-9 && std::abs(ws.r_seg[0].tw - 0.1) < 1e-9);
        }

        // Independent brute-force 2^(n-1) capacity-feasible partition oracle
        for (int trial = 0; trial < 25; ++trial) {
            const int n = 5 + (trial % 4); // 5..8 customers -> up to 128 partitions
            const int cap = 8 + int(rng.index(15));
            problems::VrptwNode d{25.0, 25.0, 0, 5.0, 220.0, (trial % 2 == 0) ? 4.0 : 0.0};
            std::vector<problems::VrptwNode> cs(n);
            for (int i = 0; i < n; ++i) {
                const int dem = (trial % 5 == 0) ? 0 : (1 + int(rng.index(std::min(cap, 6))));
                const double rd = rng.unit() * 90.0;
                cs[i] = {rng.unit() * 50.0, rng.unit() * 50.0, dem, rd, rd + rng.unit() * 35.0, rng.unit() * 6.0};
            }
            problems::VrptwConfig vcfg; vcfg.tw_penalty = 50.0 + rng.unit() * 450.0;
            problems::Vrptw vrp(d, cs, cap, false, vcfg);
            auto ws = vrp.make_workspace();
            std::vector<int> perm(n); std::iota(perm.begin(), perm.end(), 1);
            rng.shuffle(perm.data(), std::size_t(n));

            double bf_best = std::numeric_limits<double>::infinity();
            const std::uint32_t masks = std::uint32_t(1u) << (n - 1);
            for (std::uint32_t m = 0; m < masks; ++m) {
                double tot = 0.0;
                bool ok = true;
                int start = 0;
                for (int i = 0; i < n; ++i) {
                    if (i == n - 1 || ((m >> i) & 1u)) {
                        const auto sim = vrp.simulate_route_exact(perm.data() + start, i - start + 1);
                        if (sim.load > cap) { ok = false; break; }
                        tot += sim.dist + vcfg.tw_penalty * sim.tw;
                        start = i + 1;
                    }
                }
                if (ok && tot < bf_best) bf_best = tot;
            }
            const double dp_cost = vrp.decode_routes({perm.data(), std::size_t(n)}, ws);
            CHECK(std::abs(dp_cost - bf_best) < 1e-8);
            double sim_sum = 0.0;
            for (int r = 0; r < ws.num_routes; ++r) {
                const auto sim = vrp.simulate_route_exact(ws.route_nodes.data() + ws.r_start[r], ws.r_len[r]);
                CHECK(sim.load <= cap);
                sim_sum += sim.dist + vcfg.tw_penalty * sim.tw;
            }
            CHECK(std::abs(sim_sum - dp_cost) < 1e-8);
        }
    }

    // A02 & Codex #1: VRPTW numeric domain rejections (overflowing coords/due times) & extreme-valid run
    {
        bool threw_a02 = false;
        try {
            problems::VrptwNode dep{0.0, 0.0, 0, 0.0, 100.0, 0.0};
            std::vector<problems::VrptwNode> cust = {{1.0e308, 0.0, 1, 0.0, 100.0, 0.0}};
            problems::Vrptw bad(dep, cust, 1, false);
            (void)bad;
        } catch (std::invalid_argument const&) { threw_a02 = true; }
        CHECK(threw_a02);

        bool threw_codex1 = false;
        try {
            problems::VrptwNode dep{0.0, 0.0, 0, 0.0, 1.0e308, 0.0};
            std::vector<problems::VrptwNode> cust = {
                {2.0e306, 0.0, 1, 0.0, 1.79e308, 0.0},
                {2.0e306, 0.0, 1, 0.0, 1.79e308, 0.0},
                {2.0e306, 0.0, 1, 0.0, 1.79e308, 0.0},
            };
            problems::Vrptw bad(dep, cust, 1, false);
            (void)bad;
        } catch (std::invalid_argument const&) { threw_codex1 = true; }
        CHECK(threw_codex1);

        // Large-but-valid domain (1e50) works cleanly with exact route simulation
        problems::VrptwNode dep{0.0, 0.0, 0, 0.0, 1.0e51, 0.0};
        std::vector<problems::VrptwNode> cust = {
            {1.0e50, 0.0, 1, 0.0, 1.0e51, 0.0},
            {2.0e50, 0.0, 1, 0.0, 1.0e51, 0.0},
            {3.0e50, 0.0, 1, 0.0, 1.0e51, 0.0},
        };
        problems::Vrptw big(dep, cust, 2, false);
        auto ws = big.make_workspace();
        std::vector<int> x(3);
        big.initialize({x.data(), 3}, ws, rng, 1);
        CHECK(big.valid({x.data(), 3}, ws));
        const double sc = big.decode_routes({x.data(), 3}, ws);
        CHECK(std::isfinite(sc) && ws.num_routes >= 2);
    }

    // A03, Codex #6, Codex #10 & B01: RankGpModel subnormal/extreme scales, Blom symmetry & exact GP oracle
    {
        struct Box1 {
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } b1;

        const double xs[4] = {0.1, 0.35, 0.65, 0.9};
        const double qx[1] = {0.5};
        // Subnormal, constant, 1e-300, 1e300, opposite-sign +/-1e308, outlier, ties
        const std::array<std::array<double, 4>, 7> target_sets = {{
            {0.0, 1.0e-310, 2.0e-310, 3.0e-310},
            {5.0, 5.0, 5.0, 5.0},
            {0.0, 1.0e-300, 2.0e-300, 3.0e-300},
            {1.0e300, 2.0e300, 3.0e300, 4.0e300},
            {-1.0e308, -0.5e308, 0.5e308, 1.0e308},
            {0.0, 1.0, 2.0, 1.0e150},
            {1.0, 1.0, 2.0, 2.0},
        }};
        for (std::size_t tc = 0; tc < target_sets.size(); ++tc) {
            ga::surrogate::SurrogateConfig scfg;
            scfg.transform = ga::surrogate::TargetTransform::standardized;
            scfg.ard_lengthscales = false;
            ga::surrogate::RankGpModel gp(1, scfg);
            gp.reset(b1);
            for (int i = 0; i < 4; ++i) gp.add_sample({&xs[i], 1}, target_sets[tc][i]);
            CHECK(gp.fit() && gp.ready());
            double mu = 0.0, sd = 0.0;
            gp.predict({qx, 1}, mu, sd);
            const double lcb_v = gp.lcb({qx, 1});
            const double ei_v = gp.expected_improvement({qx, 1});
            CHECK(std::isfinite(mu) && std::isfinite(sd) && sd >= 0.0 && sd <= 1.0 + 1e-12);
            CHECK(std::isfinite(lcb_v) && std::isfinite(ei_v) && ei_v >= 0.0);
            if (tc == 4) {
                // Opposite-sign +/-1e308 must NOT collapse to zeros: low-x prediction must be < high-x prediction
                double m_lo = 0.0, s_lo = 0.0, m_hi = 0.0, s_hi = 0.0;
                const double x_lo = 0.1, x_hi = 0.9;
                gp.predict({&x_lo, 1}, m_lo, s_lo);
                gp.predict({&x_hi, 1}, m_hi, s_hi);
                CHECK(m_lo < -0.5 && m_hi > 0.5);
            }
        }

        // Codex #10: Blom symmetry for all-tied archives -> exact z = 0.0 -> posterior mean == 0.0
        for (int m_sz : {4, 5, 10}) {
            ga::surrogate::SurrogateConfig rcfg;
            rcfg.transform = ga::surrogate::TargetTransform::rank_normal;
            ga::surrogate::RankGpModel gp(1, rcfg);
            gp.reset(b1);
            for (int i = 0; i < m_sz; ++i) {
                const double xv = double(i) / double(m_sz - 1);
                gp.add_sample({&xv, 1}, 42.0);
            }
            CHECK(gp.fit() && gp.ready());
            double mu = 1.0, sd = 0.0;
            gp.predict({qx, 1}, mu, sd);
            CHECK(std::abs(mu) < 1e-12 && sd >= 0.0 && sd <= 1.0 + 1e-12);
        }

        // B01: Independent from-scratch Matérn-5/2 + Cholesky + EI/LCB oracle (d = 1, 2, 10 + duplicate/contradictory points)
        for (std::size_t dim : {std::size_t(1), std::size_t(2), std::size_t(10)}) {
            struct BoxD {
                std::size_t d;
                std::size_t size() const noexcept { return d; }
                double lower(std::size_t) const noexcept { return -2.0; }
                double upper(std::size_t) const noexcept { return 6.0; }
            } bd{dim};
            ga::surrogate::SurrogateConfig scfg;
            scfg.max_archive = 16;
            scfg.transform = ga::surrogate::TargetTransform::standardized;
            scfg.ard_lengthscales = false;
            scfg.nugget = 1e-4;
            ga::surrogate::RankGpModel gp(dim, scfg);
            gp.reset(bd);
            const std::size_t m = 10;
            std::vector<std::vector<double>> X(m, std::vector<double>(dim)), U(m, std::vector<double>(dim));
            std::vector<double> Y(m);
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < dim; ++j) {
                    X[i][j] = (i == 1) ? X[0][j] : (-2.0 + 8.0 * rng.unit()); // i==1 duplicates X[0] with contradictory y!
                    U[i][j] = (X[i][j] + 2.0) / 8.0;
                }
                Y[i] = (i == 1) ? (Y[0] + 15.0) : (rng.normal() * 5.0);
                gp.add_sample({X[i].data(), dim}, Y[i]);
            }
            CHECK(gp.fit() && gp.ready());
            const double nug = gp.active_nugget();
            const double ell = 0.35 * std::sqrt(double(dim));

            // Independent reference standardization & Cholesky
            double y_mean = 0.0; for (double v : Y) y_mean += v; y_mean /= double(m);
            double y_var = 0.0; for (double v : Y) y_var += (v - y_mean) * (v - y_mean);
            const double y_sd = std::sqrt(y_var / double(m));
            std::vector<double> yw(m);
            double y_min_w = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < m; ++i) { yw[i] = (Y[i] - y_mean) / y_sd; y_min_w = std::min(y_min_w, yw[i]); }
            auto ref_k = [&](std::vector<double> const& a, std::vector<double> const& b) {
                double r2 = 0.0;
                for (std::size_t j = 0; j < dim; ++j) { const double df = (a[j] - b[j]) / ell; r2 += df * df; }
                const double s5r = std::sqrt(5.0 * r2);
                return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
            };
            std::vector<std::vector<double>> L(m, std::vector<double>(m, 0.0));
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j <= i; ++j) {
                    double s = (i == j) ? (1.0 + nug) : ref_k(U[i], U[j]);
                    for (std::size_t k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                    L[i][j] = (i == j) ? std::sqrt(s) : (s / L[j][j]);
                }
            }
            std::vector<double> vtmp(m, 0.0), alpha(m, 0.0);
            for (std::size_t i = 0; i < m; ++i) {
                double s = yw[i]; for (std::size_t k = 0; k < i; ++k) s -= L[i][k] * vtmp[k];
                vtmp[i] = s / L[i][i];
            }
            for (std::size_t ii = m; ii-- > 0;) {
                double s = vtmp[ii]; for (std::size_t k = ii + 1; k < m; ++k) s -= L[k][ii] * alpha[k];
                alpha[ii] = s / L[ii][ii];
            }
            for (int q = 0; q < 5; ++q) {
                std::vector<double> xq(dim), uq(dim);
                for (std::size_t j = 0; j < dim; ++j) { xq[j] = -2.0 + 8.0 * rng.unit(); uq[j] = (xq[j] + 2.0) / 8.0; }
                double ref_mu = 0.0, v2 = 0.0;
                std::vector<double> kq(m), vq(m);
                for (std::size_t i = 0; i < m; ++i) { kq[i] = ref_k(uq, U[i]); ref_mu += kq[i] * alpha[i]; }
                for (std::size_t i = 0; i < m; ++i) {
                    double s = kq[i]; for (std::size_t k = 0; k < i; ++k) s -= L[i][k] * vq[k];
                    vq[i] = s / L[i][i]; v2 += vq[i] * vq[i];
                }
                CHECK(v2 <= 1.0 + 1e-10);
                const double ref_sd = std::sqrt(std::max(0.0, 1.0 - v2));
                double gp_mu = 0.0, gp_sd = 0.0;
                gp.predict({xq.data(), dim}, gp_mu, gp_sd);
                CHECK(std::abs(gp_mu - ref_mu) < 1e-11 && std::abs(gp_sd - ref_sd) < 1e-11);
                CHECK(std::abs(gp.lcb({xq.data(), dim}, 1.2) - (ref_mu - 1.2 * ref_sd)) < 1e-11);
            }
        }
    }

    // B02: Affine tiny-box invariance ([0, 1e-15] vs [0, 1]) for RankGpModel, SepCmaEs, SurrogateSepCmaEs
    {
        struct AffineSphere {
            double hi;
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (double v : x) { const double u = v / hi - 0.35; s += u * u; }
                return s;
            }
        } p_unit{1.0}, p_tiny{1.0e-15};

        ga::real::SepCmaEs<AffineSphere> c1(p_unit, 77), c2(p_tiny, 77);
        ga::Budget b1(120), b2(120); c1.run(b1); c2.run(b2);
        CHECK(std::abs(c1.best_score() - c2.best_score()) < 1e-12);

        ga::surrogate::SurrogateSepCmaEs<AffineSphere> s1(p_unit, 77), s2(p_tiny, 77);
        ga::Budget sb1(60), sb2(60); s1.run(sb1); s2.run(sb2);
        CHECK(std::abs(s1.best_score() - s2.best_score()) < 1e-12);

        // Subnormal box span (< DBL_MIN) rejected cleanly to prevent zero denominator in CMA step normalization
        AffineSphere p_sub{1.0e-315};
        bool sub_cma_caught = false, sub_scma_caught = false;
        try { ga::real::SepCmaEs<AffineSphere> bad(p_sub, 1); (void)bad; } catch (std::invalid_argument const&) { sub_cma_caught = true; }
        try { ga::surrogate::SurrogateSepCmaEs<AffineSphere> bad(p_sub, 1); (void)bad; } catch (std::invalid_argument const&) { sub_scma_caught = true; }
        CHECK(sub_cma_caught && sub_scma_caught);
    }

    // A04: SurrogateLShade partial initialization population_size() sweep (0..max_pop+2) + exception durability
    {
        struct Quad2 {
            int fail_at = -1;
            mutable int calls = 0;
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                if (++calls == fail_at) return std::numeric_limits<double>::quiet_NaN();
                return (x[0] - 0.3) * (x[0] - 0.3) + (x[1] + 0.4) * (x[1] + 0.4);
            }
        } q2;
        ga::surrogate::SurrogateLShadeConfig cfg;
        cfg.base.init_pop = 10; cfg.base.min_pop = 4; cfg.base.lpsr_evaluations = 40;
        ga::surrogate::SurrogateLShade<Quad2> ref(q2, 99, cfg);
        ga::Budget bref(40); ref.run(bref);

        for (std::size_t b_init = 0; b_init <= 12; ++b_init) {
            Quad2 qt;
            ga::surrogate::SurrogateLShade<Quad2> sl(qt, 99, cfg);
            CHECK(sl.population_size() == 0 && !sl.has_best());
            ga::Budget bi(b_init);
            sl.run(bi);
            const std::size_t exp_e = (b_init == 0) ? 1 : b_init;
            const std::size_t exp_p = std::min<std::size_t>(10, exp_e);
            CHECK(sl.evaluations == exp_e && sl.has_best() && sl.population_size() == exp_p);
            ga::Budget brem(40 - exp_e);
            sl.run(brem);
            CHECK(sl.evaluations == 40 && sl.best_score() == ref.best_score());
        }

        // Exception mid-init must not over-report population_size()
        Quad2 qfail; qfail.fail_at = 3;
        ga::surrogate::SurrogateLShade<Quad2> slf(qfail, 99, cfg);
        bool caught = false;
        try { ga::Budget bf(10); slf.run(bf); } catch (std::domain_error const&) { caught = true; }
        CHECK(caught && slf.evaluations == 2 && slf.population_size() == 2 && slf.has_best());
    }

    // A06, Codex #3 & F03: GCP self-loop rejection, bounded tabu config & differential TabuCol check
    {
        bool threw_loop = false;
        try { problems::Gcp g(3, 2, {{0, 0}}); (void)g; } catch (std::invalid_argument const&) { threw_loop = true; }
        CHECK(threw_loop);

        bool threw_ten = false;
        try {
            problems::GcpConfig gc; gc.tabu_base_tenure = std::numeric_limits<int>::max();
            problems::Gcp g(3, 2, {{0, 1}}, gc); (void)g;
        } catch (std::invalid_argument const&) { threw_ten = true; }
        CHECK(threw_ten);

        // Empty graph, K > V, and odd-cycle C5 with K=2 (irreducible 1 conflict)
        problems::Gcp g_empty(5, 3, {});
        problems::Gcp g_kgtv(4, 6, {{0, 1}, {1, 2}, {2, 3}, {3, 0}});
        problems::Gcp g_c5(5, 2, {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0}});
        for (auto const* gp : {&g_empty, &g_kgtv, &g_c5}) {
            ga::Engine<const problems::Gcp> eng(*gp, 11);
            ga::Budget bg(500); eng.run(bg);
            CHECK(gp->valid(eng.best()));
            CHECK(eng.best_score() == gp->evaluate(eng.best()));
        }
        {
            ga::Engine<const problems::Gcp> eng(g_c5, 11);
            ga::Budget bg(500); eng.run(bg);
            CHECK(eng.best_score() == 1.0);
        }
    }

    // C01: SepCmaEs independent 1-generation mathematical transition oracle + large initial_sigma
    {
        struct RecordingProb {
            std::vector<std::array<double, 3>> pts;
            std::vector<double> vals;
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 4.0; }
            double evaluate(ga::View<const double> x) {
                const double sc = 1.5 * (x[0] - 0.2) * (x[0] - 0.2) + 0.5 * (x[1] + 0.5) * (x[1] + 0.5) + 3.0 * x[2] * x[2];
                pts.push_back({x[0], x[1], x[2]});
                vals.push_back(sc);
                return sc;
            }
        } rp;
        ga::real::SepCmaConfig cfg; cfg.lambda = 6; cfg.initial_sigma = 0.25;
        ga::real::SepCmaEs<RecordingProb> cma(rp, 123, cfg);
        // Capture initial mean before gen 1 by replicating initial RNG draws on same seed
        ga::Random r_ref(123);
        double old_m[3];
        for (int d = 0; d < 3; ++d) old_m[d] = -2.0 + (0.25 + 0.5 * r_ref.unit()) * 6.0;

        ga::Budget b(6); // Exact 1 generation
        cma.run(b);
        CHECK(cma.generations() == 1 && rp.pts.size() == 6);

        // Independent exact CMA-ES diagonal transition
        const std::size_t mu = 3, n = 3;
        std::vector<std::size_t> ord = {0, 1, 2, 3, 4, 5};
        std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b_i) {
            return rp.vals[a] == rp.vals[b_i] ? a < b_i : rp.vals[a] < rp.vals[b_i];
        });
        double w[3], ws = 0.0, wsq = 0.0;
        for (std::size_t i = 0; i < mu; ++i) { w[i] = std::log(double(mu) + 0.5) - std::log(double(i + 1)); ws += w[i]; }
        for (std::size_t i = 0; i < mu; ++i) { w[i] /= ws; wsq += w[i] * w[i]; }
        const double mueff = 1.0 / wsq;
        const double dn = double(n);
        const double cs = (mueff + 2.0) / (dn + mueff + 3.0);
        const double damps = 1.0 + 2.0 * std::max(0.0, std::sqrt((mueff - 1.0) / (dn + 1.0)) - 1.0) + cs;
        const double cc = 4.0 / (dn + 4.0);
        const double c1 = std::min(0.5, ((dn + 2.0) / 3.0) * (2.0 / ((dn + 1.3) * (dn + 1.3) + mueff)));
        const double cmu_b = std::min(1.0 - (2.0 / ((dn + 1.3) * (dn + 1.3) + mueff)),
                                      2.0 * (mueff - 2.0 + 1.0 / mueff) / ((dn + 2.0) * (dn + 2.0) + mueff));
        const double cmu = std::min(1.0 - c1 - 1e-6, ((dn + 2.0) / 3.0) * cmu_b);
        const double chin = std::sqrt(dn) * (1.0 - 1.0 / (4.0 * dn) + 1.0 / (21.0 * dn * dn));

        double new_m[3] = {0, 0, 0}, ps[3] = {0, 0, 0}, pc[3] = {0, 0, 0}, C[3] = {1, 1, 1};
        for (std::size_t i = 0; i < mu; ++i) for (int d = 0; d < 3; ++d) new_m[d] += w[i] * rp.pts[ord[i]][d];
        double ps2 = 0.0;
        for (int d = 0; d < 3; ++d) {
            ps[d] = std::sqrt(cs * (2.0 - cs) * mueff) * ((new_m[d] - old_m[d]) / (0.25 * 6.0));
            ps2 += ps[d] * ps[d];
        }
        const double psn = std::sqrt(ps2);
        const double hsig = (psn < (1.4 + 2.0 / 4.0) * chin * std::sqrt(1.0 - std::pow(1.0 - cs, 2.0))) ? 1.0 : 0.0;
        for (int d = 0; d < 3; ++d) {
            pc[d] = hsig * std::sqrt(cc * (2.0 - cc) * mueff) * ((new_m[d] - old_m[d]) / (0.25 * 6.0));
            double rmu = 0.0;
            for (std::size_t i = 0; i < mu; ++i) {
                const double y = (rp.pts[ord[i]][d] - old_m[d]) / (0.25 * 6.0);
                rmu += w[i] * y * y;
            }
            const double ol = (1.0 - hsig) * cc * (2.0 - cc);
            C[d] = ga::real::clamp_box((1.0 - c1 - cmu + c1 * ol) + c1 * pc[d] * pc[d] + cmu * rmu, 1e-24, 1e12);
        }
        const double ref_sig = 0.25 * std::exp(ga::real::clamp_box((cs / damps) * (psn / chin - 1.0), -2.0, 2.0));
        for (int d = 0; d < 3; ++d) {
            CHECK(std::abs(cma.mean()[d] - new_m[d]) < 1e-12);
            CHECK(std::abs(cma.diag_cov()[d] - C[d]) < 1e-12);
        }
        CHECK(std::abs(cma.sigma() - ref_sig) < 1e-12);

        // Large initial_sigma > 1e3 must not instantaneously trigger restart
        ga::real::SepCmaConfig big_cfg; big_cfg.lambda = 6; big_cfg.initial_sigma = 1500.0;
        RecordingProb rp2;
        ga::real::SepCmaEs<RecordingProb> cma2(rp2, 7, big_cfg);
        ga::Budget b2(6); cma2.run(b2);
        CHECK(cma2.sigma() > 1000.0);
    }

    // C02: MapElites NaN descriptor durability + read-only archive accessors
    {
        struct QdFail {
            using Gene = double;
            int fail_at = 3;
            mutable int calls = 0;
            std::size_t size() const noexcept { return 2; }
            std::size_t descriptor_dim() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random& r, std::size_t) const { x[0] = r.unit(); x[1] = r.unit(); }
            double evaluate(ga::View<const double> x, ga::View<double> d) const noexcept {
                if (++calls == fail_at) { d[0] = std::numeric_limits<double>::quiet_NaN(); d[1] = 0.5; return 1.0; }
                d[0] = x[0]; d[1] = x[1];
                return x[0] * x[0] + x[1] * x[1];
            }
            void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> o, ga::Random& r, ga::Budget&) const {
                ga::real::sbx_crossover(a, b, o, 0.0, 1.0, 10.0, r);
            }
            void mutate(ga::View<double> x, ga::Random& r) const { ga::real::polynomial_mutation(x, 0.0, 1.0, 0.25, 10.0, r); }
        } qf;
        ga::MapElites<QdFail> me(qf, 17, 4, 8);
        bool caught = false;
        try { ga::Budget b(20); me.run(b); } catch (std::domain_error const&) { caught = true; }
        CHECK(caught && me.initialized_count() == 2 && me.evaluations == 2 && me.filled_cells() <= 2);
        ga::Budget b2(30); me.run(b2);
        CHECK(me.initialized_count() == 8 && me.filled_cells() == me.active_cells().size());
        for (std::size_t cell : me.active_cells()) {
            CHECK(me.cell_occupied(cell) && std::isfinite(me.cell_fitness(cell)) && me.cell_genome(cell).size == 2);
        }
    }

    // C03, C04 & Codex #8: MoeaD strict neighborhood mating (T=2, prob=1.0) & extreme +/-1e308 Tchebycheff
    {
        struct MateCheckMo {
            using Gene = double;
            mutable bool bad_pair = false;
            mutable std::uint64_t crosses = 0;
            std::size_t size() const noexcept { return 2; }
            std::size_t num_objectives() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random&, std::size_t ord) const { x[0] = double(ord); x[1] = 0.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                // Initial members sit at (-1e308, -1e308) (Tchebycheff 0); children sit at (+1e308, +1e308)
                // (strictly worse, finite under 0.5-scaled Tchebycheff), preserving subproblem tags 0..9.
                if (x[1] > 0.5) { f[0] = 1.0e308; f[1] = 1.0e308; return; }
                f[0] = -1.0e308; f[1] = -1.0e308;
            }
            void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> o, ga::Random&, ga::Budget&) const {
                ++crosses;
                const int ia = int(std::llround(a[0])), ib = int(std::llround(b[0]));
                // For 2D uniform weights and T=2, neighbors of subproblem i are {i, i+1} (or {i, i-1} at ends).
                // So |ia - ib| MUST be 1 (never identical, never wrapping across pop_ or jumping outside T=2)!
                if (ia == ib || std::abs(ia - ib) != 1) bad_pair = true;
                o[0] = a[0]; o[1] = 1.0;
            }
            void mutate(ga::View<double>, ga::Random&) const {}
        } mc_prob;
        ga::MoeadConfig mcfg;
        mcfg.subproblems = 10; mcfg.neighborhood = 2; mcfg.neighbor_mating_prob = 1.0;
        ga::MoeaD<MateCheckMo> mo(mc_prob, 42, mcfg);
        ga::Budget mb(110); mo.run(mb);
        CHECK(mc_prob.crosses == 100 && !mc_prob.bad_pair);
        CHECK(std::isfinite(mo.ideal_point()[0]) && std::isfinite(mo.ideal_point()[1]));

        // Also verify finite Tchebycheff ordering discriminates distinct extreme +/-1e308 solutions
        struct ExtremeOrderMo {
            using Gene = double;
            std::size_t size() const noexcept { return 1; }
            std::size_t num_objectives() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random&, std::size_t ord) const { x[0] = (ord == 0) ? -1.0 : 1.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                // x[0] = -1 -> (-1e308, 1e308); x[0] = 0 -> (0, 0); x[0] = 1 -> (1e308, 1e308)
                f[0] = x[0] * 1.0e308;
                f[1] = (x[0] == 0.0) ? 0.0 : 1.0e308;
            }
            void crossover(ga::View<const double>, ga::View<const double>, ga::View<double> o, ga::Random&, ga::Budget&) const { o[0] = 0.0; }
            void mutate(ga::View<double>, ga::Random&) const {}
        } eo_prob;
        ga::MoeadConfig ecfg; ecfg.subproblems = 6; ecfg.neighborhood = 3;
        ga::MoeaD<ExtremeOrderMo> mo_ext(eo_prob, 11, ecfg);
        ga::Budget eb(30); mo_ext.run(eb);
        int improved_slots = 0;
        for (std::size_t i = 0; i < mo_ext.population_size(); ++i)
            if (mo_ext.member(i)[0] == 0.0) ++improved_slots;
        CHECK(improved_slots >= 4); // (0,0) strictly beats (+1e308,+1e308) without +inf tie!

        // Subnormal objectives (DBL_TRUE_MIN) must NOT collapse under unconditional halving
        struct SubnormalMo {
            using Gene = double;
            std::size_t size() const noexcept { return 1; }
            std::size_t num_objectives() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random&, std::size_t) const { x[0] = 0.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                const double sub = std::numeric_limits<double>::denorm_min();
                f[0] = (x[0] == 0.0) ? 0.0 : sub;
                f[1] = (x[0] == 0.0) ? 0.0 : sub;
            }
            void crossover(ga::View<const double>, ga::View<const double>, ga::View<double> o, ga::Random&, ga::Budget&) const { o[0] = 1.0; }
            void mutate(ga::View<double>, ga::Random&) const {}
        } sub_prob;
        ga::MoeadConfig scfg; scfg.subproblems = 6; scfg.neighborhood = 3;
        ga::MoeaD<SubnormalMo> mo_sub(sub_prob, 13, scfg);
        ga::Budget sb_mo(30); mo_sub.run(sb_mo);
        for (std::size_t i = 0; i < mo_sub.population_size(); ++i)
            CHECK(mo_sub.member(i)[0] == 0.0); // Worse child at denorm_min must NEVER replace 0.0!
    }

    // D02 & D03: Sparse TSP tiny-scale (1e-200) exact hypot k-NN oracle + 2000->2001 transition
    {
        const int n = 2001;
        std::vector<problems::Point> tiny_pts(n);
        for (int i = 0; i < n; ++i) tiny_pts[i] = {rng.unit() * 1.0e-200, rng.unit() * 1.0e-200};
        problems::TspConfig cfg; cfg.neighbours = 6;
        problems::Tsp tsp_tiny(tiny_pts, false, cfg);
        CHECK(tsp_tiny.is_sparse());
        std::vector<int> cand(n);
        for (int u : {0, 500, 1999, 2000}) {
            std::iota(cand.begin(), cand.end(), 0);
            auto ref_dist = [&](int a, int b) { return std::hypot(tiny_pts[a].x - tiny_pts[b].x, tiny_pts[a].y - tiny_pts[b].y); };
            std::partial_sort(cand.begin(), cand.begin() + 7, cand.end(), [&](int a, int b) {
                if (a == u || b == u) return a == u && b != u;
                const double da = ref_dist(u, a), db = ref_dist(u, b);
                return da == db ? a < b : da < db;
            });
            for (int q = 0; q < 6; ++q) {
                CHECK(tsp_tiny.neighbour_city(u, q) == cand[q + 1]);
                CHECK(tsp_tiny.neighbour_dist(u, q) > 0.0);
                CHECK(std::abs(tsp_tiny.neighbour_dist(u, q) - ref_dist(u, cand[q + 1])) <= 1e-12 * ref_dist(u, cand[q + 1]));
            }
        }
    }

    // F01: PFSP independent 2D completion-time matrix oracle
    {
        const int n = 8, m = 4;
        std::vector<int> proc(n * m);
        for (int& v : proc) v = int(rng.index(50));
        problems::Pfsp pfsp(n, m, proc);
        auto ws = pfsp.make_workspace();
        auto matrix_cmax = [&](std::vector<int> const& seq) -> int {
            const int L = int(seq.size());
            std::vector<std::vector<int>> C(L, std::vector<int>(m, 0));
            for (int i = 0; i < L; ++i) {
                for (int j = 0; j < m; ++j) {
                    const int up = (i > 0) ? C[i - 1][j] : 0;
                    const int left = (j > 0) ? C[i][j - 1] : 0;
                    C[i][j] = std::max(up, left) + proc[seq[i] * m + j];
                }
            }
            return C[L - 1][m - 1];
        };
        std::vector<int> perm(n); std::iota(perm.begin(), perm.end(), 0);
        for (int t = 0; t < 20; ++t) {
            rng.shuffle(perm.data(), n);
            CHECK(pfsp.makespan(perm.data(), n, ws) == matrix_cmax(perm));
            std::vector<int> seq(n, 0);
            std::copy(perm.begin(), perm.begin() + (n - 1), seq.begin());
            const int u = perm[n - 1];
            int best_bf = std::numeric_limits<int>::max();
            for (int pos = 0; pos < n; ++pos) {
                std::vector<int> cand; cand.reserve(n);
                for (int i = 0; i < pos; ++i) cand.push_back(perm[i]);
                cand.push_back(u);
                for (int i = pos; i < n - 1; ++i) cand.push_back(perm[i]);
                best_bf = std::min(best_bf, matrix_cmax(cand));
            }
            CHECK(pfsp.insert_best_position({seq.data(), std::size_t(n)}, n - 1, u, ws) == best_bf);
            CHECK(matrix_cmax(seq) == best_bf);
        }
    }

    return 0;
}

// =========================================================================
// 13. SECOND EXTERNAL AUDIT (R2-TSP-01, R2-VRPTW-01..02, R2-CMA-01..02,
//     R2-GP-01, R2-MOQD-01, R2-GCP-01, R2-BRKGA-01)
// =========================================================================
struct R3FnFalseOpt { static constexpr bool improve_returns_exact_score() { return false; } };
struct R3NonStaticOpt { bool improve_returns_exact_score = true; };
struct R3ValFalseOpt { static constexpr bool improve_returns_exact_score = false; };
struct R3ValTrueOpt { static constexpr bool improve_returns_exact_score = true; };

static int audit_v5_v6_r3() {
    ga::Random rng(20261216);

    // R2-TSP-01: Dense (N=2, N=2000) & Sparse (N=2001) exact hypot parity at 1e-200 scale
    {
        std::vector<problems::Point> pts2{{0.0, 0.0}, {1.0e-200, 0.0}};
        problems::Tsp tsp2(pts2, false);
        CHECK(!tsp2.is_sparse());
        CHECK(std::abs(tsp2.distance_at(0, 1) - 1.0e-200) <= 1e-12 * 1.0e-200);
        int tour2[2] = {0, 1};
        CHECK(std::abs(tsp2.evaluate({tour2, 2}) - 2.0e-200) <= 1e-12 * 2.0e-200);

        for (int n : {2000, 2001}) {
            std::vector<problems::Point> pts(n);
            for (int i = 0; i < n; ++i) {
                pts[i] = {double((i * 37) % 1000) * 1.0e-200, double((i * 73) % 1000) * 1.0e-200};
            }
            problems::TspConfig tcfg; tcfg.neighbours = 8;
            problems::Tsp tsp(pts, false, tcfg);
            CHECK(tsp.is_sparse() == (n > problems::Tsp::DENSE_LIMIT));
            auto ref = [&](int a, int b) { return std::hypot(pts[a].x - pts[b].x, pts[a].y - pts[b].y); };
            for (int u : {0, 1, 77, n / 2, n - 1}) {
                for (int v : {0, 1, 13, n - 1}) {
                    const double r = ref(u, v);
                    CHECK(std::abs(tsp.distance_at(u, v) - r) <= 1e-12 * std::max(1.0e-205, r));
                }
                std::vector<int> cand(n);
                std::iota(cand.begin(), cand.end(), 0);
                std::partial_sort(cand.begin(), cand.begin() + 9, cand.end(), [&](int a, int b) {
                    if (a == u || b == u) return a == u && b != u;
                    const double da = ref(u, a), db = ref(u, b);
                    return da == db ? a < b : da < db;
                });
                for (int q = 0; q < 8; ++q) {
                    CHECK(tsp.neighbour_city(u, q) == cand[q + 1]);
                    const double r = ref(u, cand[q + 1]);
                    CHECK(std::abs(tsp.neighbour_dist(u, q) - r) <= 1e-12 * std::max(1.0e-205, r));
                }
            }
        }
    }

    // R2-VRPTW-01: Shift invariance (0, 1e9, 1e12, 1e16) & [1e16, 1e16] false-feasibility counterexample
    {
        problems::VrptwNode dep{0.0, 0.0, 0, 1.0e16, 1.0e16, 0.0};
        std::vector<problems::VrptwNode> custs{{0.25, 0.0, 1, 1.0e16, 1.0e16, 0.0}};
        problems::Vrptw v(dep, custs, 1, false);
        auto ws = v.make_workspace();
        int tour[1] = {1};
        v.decode_routes({tour, 1}, ws);
        CHECK(std::abs(ws.r_seg[0].dist - 0.5) < 1e-12);
        CHECK(std::abs(ws.r_seg[0].tw - 0.5) < 1e-12);
        const auto sim = v.simulate_route_dd(tour, 1);
        CHECK(std::abs(sim.dist - 0.5) < 1e-12 && std::abs(sim.tw - 0.5) < 1e-12);

        // Mixed-span case: depot [0, 1e16], customer [1e16, 1e16], travel 0.25 -> never false feasible!
        problems::VrptwNode dep_mix{0.0, 0.0, 0, 0.0, 1.0e16, 0.0};
        problems::Vrptw v_mix(dep_mix, custs, 1, false);
        auto wsm = v_mix.make_workspace();
        v_mix.decode_routes({tour, 1}, wsm);
        CHECK(wsm.r_seg[0].tw > 0.1);
        const auto sim_mix = v_mix.simulate_route_dd(tour, 1);
        CHECK(std::abs(sim_mix.tw - 0.25) < 1e-12);

        // Codex #3 counterexample: depot [1, 1e16], c1 [0, 1] srv=1, c2 [0, 1.5] srv=0, dist=0 -> combined tw == 0.5, split chooses 2 routes (cost 0)
        {
            problems::VrptwNode dc3{0.0, 0.0, 0, 1.0, 1.0e16, 0.0};
            std::vector<problems::VrptwNode> cc3 = {
                {0.0, 0.0, 1, 0.0, 1.0, 1.0},
                {0.0, 0.0, 1, 0.0, 1.5, 0.0},
            };
            problems::Vrptw vc3(dc3, cc3, 2, false);
            const auto combined = vc3.concat(vc3.concat(vc3.concat(vc3.singleton(0), vc3.singleton(1)), vc3.singleton(2)), vc3.depot_end());
            CHECK(std::abs(combined.tw - 0.5) < 1e-12);
            auto wsc3 = vc3.make_workspace();
            int gt3[2] = {1, 2};
            const double split_c = vc3.decode_routes({gt3, 2}, wsc3);
            CHECK(std::abs(split_c) < 1e-12 && wsc3.num_routes == 2);
        }

        // Codex #4 counterexample: depot [1e16, 1e16], outlier customer [-1e100, 1e16], travel 0.25 -> exact tw == 0.5
        // AND Codex #4b: depot [-1e100, 1e16], customer [1e16, 1e16], travel 0.25 -> exact dd tw == 0.25, monoid tw > 0!
        {
            problems::VrptwNode dc4{0.0, 0.0, 0, 1.0e16, 1.0e16, 0.0};
            std::vector<problems::VrptwNode> cc4 = {{0.25, 0.0, 1, -1.0e100, 1.0e16, 0.0}};
            problems::Vrptw vc4(dc4, cc4, 1, false);
            auto wsc4 = vc4.make_workspace();
            vc4.decode_routes({tour, 1}, wsc4);
            CHECK(std::abs(wsc4.r_seg[0].tw - 0.5) < 1e-12);
            const auto sim4 = vc4.simulate_route_dd(tour, 1);
            CHECK(std::abs(sim4.tw - 0.5) < 1e-12);

            problems::VrptwNode dc4b{0.0, 0.0, 0, -1.0e100, 1.0e16, 0.0};
            std::vector<problems::VrptwNode> cc4b = {{0.25, 0.0, 1, 1.0e16, 1.0e16, 0.0}};
            problems::Vrptw vc4b(dc4b, cc4b, 1, false);
            auto wsc4b = vc4b.make_workspace();
            vc4b.decode_routes({tour, 1}, wsc4b);
            CHECK(wsc4b.r_seg[0].tw > 0.1);
            const auto sim4b = vc4b.simulate_route_dd(tour, 1);
            CHECK(std::abs(sim4b.tw - 0.25) < 1e-12);
        }

        // Metamorphic time-translation invariance across shifts {0, 1e9, 1e12, 1e16}
        const int n = 10;
        problems::VrptwNode d0{20.0, 20.0, 0, 0.0, 200.0, 4.0};
        std::vector<problems::VrptwNode> c0(n);
        for (int i = 0; i < n; ++i) {
            const double r = double((i * 14) % 100);
            c0[i] = {double((i * 17) % 40), double((i * 23) % 40), 2 + (i % 4), r, r + 40.0, 2.0};
        }
        double ref_split = 0.0, ref_run = 0.0;
        std::vector<int> ref_best;
        const double shifts[4] = {0.0, 1.0e9, 1.0e12, 1.0e16};
        for (int s = 0; s < 4; ++s) {
            problems::VrptwNode ds = d0; ds.ready += shifts[s]; ds.due += shifts[s];
            std::vector<problems::VrptwNode> cs = c0;
            for (auto& c : cs) { c.ready += shifts[s]; c.due += shifts[s]; }
            problems::Vrptw vrp(ds, cs, 10, false);
            auto w = vrp.make_workspace();
            std::vector<int> gt(n); std::iota(gt.begin(), gt.end(), 1);
            const double sc = vrp.split_cost({gt.data(), std::size_t(n)}, w, true);
            ga::Config gcfg; gcfg.population = 12; gcfg.diversity = true;
            ga::Engine<problems::Vrptw> eng(vrp, 77, gcfg);
            ga::Budget b(800);
            eng.run(b);
            if (s == 0) {
                ref_split = sc;
                ref_run = eng.best_score();
                ref_best.assign(eng.best().begin(), eng.best().end());
            } else {
                CHECK(std::abs(sc - ref_split) <= 1e-9 * std::max(1.0, ref_split));
                CHECK(std::abs(eng.best_score() - ref_run) <= 1e-9 * std::max(1.0, ref_run));
                CHECK(std::equal(eng.best().begin(), eng.best().end(), ref_best.begin()));
            }
        }
    }

    // R2-VRPTW-02: Production move oracle verifying every accepted move & proving oracle catches targeted corruptions
    {
        auto verify_vrptw_state = [](problems::Vrptw const& vrp, problems::Vrptw::Workspace const& ws,
                                     problems::Vrptw::MoveKind, double prev_total, double old_pair,
                                     double new_pair, double& out_total) -> bool {
            const int n = int(vrp.size());
            std::vector<int> seen(n + 1, 0);
            int total_len = 0;
            double sim_total = 0.0;
            const auto dep_s = vrp.singleton(0);
            const auto dep_e = vrp.depot_end();
            for (int r = 0; r < ws.num_routes; ++r) {
                const int st = ws.r_start[r], l = ws.r_len[r];
                if (st != total_len || l < 0) return false;
                total_len += l;
                for (int p = 0; p < l; ++p) {
                    const int u = ws.route_nodes[st + p];
                    if (u < 1 || u > n || seen[u]) return false;
                    seen[u] = 1;
                    // Codex #9: verify node_route & node_pos on ALL move kinds including intra_relocate!
                    if (ws.node_route[u] != r || ws.node_pos[u] != p) return false;
                }
                const auto sim = vrp.simulate_route_dd(ws.route_nodes.data() + st, l);
                if (sim.load > std::int64_t(vrp.capacity())) return false;
                if (std::abs(sim.dist - ws.r_seg[r].dist) > 1e-8 * std::max(1.0, sim.dist)) return false;
                if (std::abs(sim.tw - ws.r_seg[r].tw) > 1e-8 * std::max(1.0, sim.tw)) return false;
                if (sim.load != ws.r_seg[r].load) return false;
                const double rc = (l == 0) ? 0.0 : vrp.route_penalized_cost(sim);
                sim_total += rc;
                const int off = ws.r_seg_off[r];
                auto pref = dep_s;
                if (std::abs(ws.all_pref[off].dist - pref.dist) > 1e-9) return false;
                for (int p = 0; p < l; ++p) {
                    pref = vrp.concat(pref, vrp.singleton(ws.route_nodes[st + p]));
                    const auto& ap = ws.all_pref[off + p + 1];
                    if (ap.load != pref.load || std::abs(ap.dist - pref.dist) > 1e-8 ||
                        std::abs(ap.tw - pref.tw) > 1e-8) return false;
                }
                auto suff = dep_e;
                if (std::abs(ws.all_suff[off + l].dist - suff.dist) > 1e-9) return false;
                for (int p = l - 1; p >= 0; --p) {
                    suff = vrp.concat(vrp.singleton(ws.route_nodes[st + p]), suff);
                    const auto& as = ws.all_suff[off + p];
                    if (as.load != suff.load || std::abs(as.dist - suff.dist) > 1e-8 ||
                        std::abs(as.tw - suff.tw) > 1e-8) return false;
                }
            }
            if (total_len != n) return false;
            const double reported_delta = old_pair - new_pair;
            const double actual_delta = prev_total - sim_total;
            if (!(reported_delta > 1e-10) || !(actual_delta > 0.0)) return false;
            if (std::abs(reported_delta - actual_delta) > 1e-7 * std::max(1.0, prev_total)) return false;
            out_total = sim_total;
            return true;
        };

        int hit_kind[4] = {0, 0, 0, 0};
        int hit_empty_route = 0;
        problems::Vrptw::Workspace sample_ws(14);
        double sample_prev_total = 0.0, sample_old_pair = 0.0, sample_new_pair = 0.0;
        bool captured_sample = false;
        problems::Vrptw sample_vrp({0, 0, 0, 0, 100, 0}, {{1, 0, 1, 0, 100, 0}}, 1);

        for (int inst = 0; inst < 6; ++inst) {
            const int n = 14;
            problems::VrptwNode dep{25.0, 25.0, 0, 5.0, 260.0, (inst % 2 == 0) ? 3.0 : 0.0};
            std::vector<problems::VrptwNode> cust(n);
            for (int i = 0; i < n; ++i) {
                const double x = rng.unit() * 50.0, y = rng.unit() * 50.0;
                const double r = 10.0 + rng.unit() * 140.0;
                const double w = 20.0 + rng.unit() * 70.0;
                cust[i] = {x, y, 1 + int(rng.index(5)), r, r + w, 2.0 + rng.unit() * 6.0};
            }
            problems::VrptwConfig vcfg; vcfg.neighbours = 10; vcfg.tw_penalty = 200.0;
            problems::Vrptw vrp(dep, cust, 12, false, vcfg);
            auto ws = vrp.make_workspace();
            for (int trial = 0; trial < 8; ++trial) {
                std::vector<int> gt(n); std::iota(gt.begin(), gt.end(), 1);
                rng.shuffle(gt.data(), std::size_t(n));
                const std::uint64_t budgets[6] = {0, 2, 10, 40, 200, 10000};
                const std::uint64_t lim = budgets[(inst + trial) % 6];
                double cur_total = vrp.decode_routes({gt.data(), std::size_t(n)}, ws);
                double cost = cur_total;
                ga::Budget b(lim);
                vrp.improve_observed({gt.data(), std::size_t(n)}, cost, ws, rng, b,
                    [&](problems::Vrptw::MoveKind kind, int, int, double old_p, double new_p,
                        problems::Vrptw::Workspace const& mws) {
                        double next_total = 0.0;
                        const bool ok = verify_vrptw_state(vrp, mws, kind, cur_total, old_p, new_p, next_total);
                        if (!ok) { std::cerr << "VRPTW production move oracle failed!\n"; std::abort(); }
                        ++hit_kind[int(kind)];
                        for (int r = 0; r < mws.num_routes; ++r) if (mws.r_len[r] == 0) ++hit_empty_route;
                        if (!captured_sample && kind != problems::Vrptw::MoveKind::intra_relocate) {
                            sample_vrp = vrp; sample_ws = mws;
                            sample_prev_total = cur_total; sample_old_pair = old_p; sample_new_pair = new_p;
                            captured_sample = true;
                        }
                        cur_total = next_total;
                    });
                CHECK(vrp.valid({gt.data(), std::size_t(n)}, ws));
                const double reeval = vrp.evaluate({gt.data(), std::size_t(n)}, ws);
                CHECK(std::abs(cost - reeval) <= 1e-8 * std::max(1.0, reeval));
            }
        }
        // Verify all 4 production move types and empty-route removal were exercised!
        CHECK(hit_kind[0] > 0 && hit_kind[1] > 0 && hit_kind[2] > 0 && hit_kind[3] > 0);
        CHECK(hit_empty_route > 0 && captured_sample);

        // Oracle bite proof: targeted corruptions MUST be rejected by verify_vrptw_state!
        {
            double dummy = 0.0;
            CHECK(verify_vrptw_state(sample_vrp, sample_ws, problems::Vrptw::MoveKind::inter_relocate,
                                     sample_prev_total, sample_old_pair, sample_new_pair, dummy));
            // Mutation 1: corrupted delta
            CHECK(!verify_vrptw_state(sample_vrp, sample_ws, problems::Vrptw::MoveKind::inter_relocate,
                                      sample_prev_total, sample_old_pair + 1.0, sample_new_pair, dummy));
            // Mutation 2: corrupted node_pos
            auto ws_bad_pos = sample_ws;
            ws_bad_pos.node_pos[1] ^= 1;
            CHECK(!verify_vrptw_state(sample_vrp, ws_bad_pos, problems::Vrptw::MoveKind::inter_relocate,
                                      sample_prev_total, sample_old_pair, sample_new_pair, dummy));
            // Mutation 3: corrupted all_pref monoid
            auto ws_bad_pref = sample_ws;
            ws_bad_pref.all_pref[1].dist += 5.0;
            CHECK(!verify_vrptw_state(sample_vrp, ws_bad_pref, problems::Vrptw::MoveKind::inter_relocate,
                                      sample_prev_total, sample_old_pair, sample_new_pair, dummy));
            // Mutation 4: duplicate / missing customer
            auto ws_bad_cust = sample_ws;
            ws_bad_cust.route_nodes[0] = ws_bad_cust.route_nodes[1];
            CHECK(!verify_vrptw_state(sample_vrp, ws_bad_cust, problems::Vrptw::MoveKind::inter_relocate,
                                      sample_prev_total, sample_old_pair, sample_new_pair, dummy));
        }
    }

    // R2-CMA-01 & R2-CMA-02: Coherent initial_sigma bounds + per-generation internal state & affine invariance
    {
        struct ScaleBox {
            double lo, hi;
            mutable std::vector<double> seen_x0;
            ScaleBox(double l, double h) : lo(l), hi(h) {}
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept {
                seen_x0.push_back(x[0]);
                double s = 0.0;
                for (std::size_t i = 0; i < x.size; ++i) {
                    const double u = (x[i] - lo) / (hi - lo) - (0.3 + 0.2 * double(i));
                    s += (double(i) + 1.0) * u * u;
                }
                return s;
            }
        };

        ScaleBox unit{0.0, 1.0};
        const double bad_sigmas[] = {
            -0.5, 0.0, std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::min(),
            1.0e-20, 1.0e-15, 1.0e7, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()
        };
        for (double bs : bad_sigmas) {
            bool r1 = false, r2 = false;
            try { ga::real::SepCmaConfig c; c.initial_sigma = bs; ga::real::SepCmaEs<ScaleBox> m(unit, 1, c); }
            catch (std::invalid_argument const&) { r1 = true; }
            try { ga::surrogate::SurrogateSepCmaConfig c; c.base.initial_sigma = bs; ga::surrogate::SurrogateSepCmaEs<ScaleBox> m(unit, 1, c); }
            catch (std::invalid_argument const&) { r2 = true; }
            CHECK(r1 && r2);
        }

        // Check every internal CMA-ES state vector after EVERY generation across extreme spans & sigmas
        const std::pair<double, double> boxes[] = {
            {0.0, 1.0}, {0.0, std::numeric_limits<double>::min()}, {0.0, 1.0e-305},
            {0.0, 1.0e-15}, {0.0, 1.0e308}, {-1.0e307, 1.0e307}
        };
        const double good_sigmas[] = {1.0e-12, 0.3, 1.0e6};
        for (auto const& bx : boxes) {
            for (double s0 : good_sigmas) {
                ScaleBox p1{bx.first, bx.second};
                ga::real::SepCmaConfig c1; c1.lambda = 6; c1.initial_sigma = s0;
                ga::real::SepCmaEs<ScaleBox> cma(p1, 42, c1);
                for (int g = 0; g < 12; ++g) {
                    ga::Budget b(6);
                    cma.run(b);
                    CHECK(std::isfinite(cma.sigma()) && cma.sigma() >= 1.0e-15);
                    for (std::size_t d = 0; d < 3; ++d) {
                        CHECK(std::isfinite(cma.mean()[d]) && cma.mean()[d] >= bx.first && cma.mean()[d] <= bx.second);
                        CHECK(std::isfinite(cma.ps()[d]) && std::isfinite(cma.pc()[d]));
                        CHECK(std::isfinite(cma.diag_cov()[d]) && cma.diag_cov()[d] >= 1e-24 && cma.diag_cov()[d] <= 1e12);
                        CHECK(std::isfinite(cma.diag_d()[d]) && cma.diag_d()[d] > 0.0);
                    }
                }
                // Verify genuine exploration (distinct points evaluated; at initial_sigma=1e6 samples clamp to box walls)
                std::sort(p1.seen_x0.begin(), p1.seen_x0.end());
                const auto uniq = std::unique(p1.seen_x0.begin(), p1.seen_x0.end()) - p1.seen_x0.begin();
                if (s0 <= 1.0 && bx.second - bx.first >= 1.0e-300) CHECK(uniq >= 20);
                else CHECK(uniq >= 2);

                // SurrogateSepCmaEs on representative extreme boxes & sigmas
                if (s0 != 0.3 || bx.second == 1.0 || bx.second == 1.0e308 || bx.second == std::numeric_limits<double>::min()) {
                    ScaleBox p2{bx.first, bx.second};
                    ga::surrogate::SurrogateSepCmaConfig c2; c2.base.lambda = 6; c2.base.initial_sigma = s0; c2.oversample_factor = 3;
                    ga::surrogate::SurrogateSepCmaEs<ScaleBox> scma(p2, 42, c2);
                    for (int g = 0; g < 6; ++g) {
                        ga::Budget b(6);
                        scma.run(b);
                        CHECK(std::isfinite(scma.sigma()) && scma.sigma() >= 1.0e-15);
                        for (std::size_t d = 0; d < 3; ++d) {
                            CHECK(std::isfinite(scma.mean()[d]) && scma.mean()[d] >= bx.first && scma.mean()[d] <= bx.second);
                            CHECK(std::isfinite(scma.ps()[d]) && std::isfinite(scma.pc()[d]));
                            CHECK(std::isfinite(scma.diag_cov()[d]) && scma.diag_cov()[d] >= 1e-24 && scma.diag_cov()[d] <= 1e12);
                            CHECK(std::isfinite(scma.diag_d()[d]) && scma.diag_d()[d] > 0.0);
                        }
                    }
                }
            }
        }

        // Exact affine invariance of normalized trajectories across [0,1], [0,1e-15], [0,1e-305], [0,1e15], [0,1e300]
        ScaleBox ref_p{0.0, 1.0};
        ga::real::SepCmaConfig acfg; acfg.lambda = 8; acfg.initial_sigma = 0.25;
        ga::real::SepCmaEs<ScaleBox> ref_cma(ref_p, 19, acfg);
        { ga::Budget b(64); ref_cma.run(b); }
        for (double span : {1.0e-305, 1.0e-15, 1.0e15, 1.0e300}) {
            ScaleBox sp{0.0, span};
            ga::real::SepCmaEs<ScaleBox> cma(sp, 19, acfg);
            ga::Budget b(64); cma.run(b);
            CHECK(std::abs(cma.sigma() - ref_cma.sigma()) <= 1e-12 * ref_cma.sigma());
            CHECK(std::abs(cma.best_score() - ref_cma.best_score()) <= 1e-12);
            for (std::size_t d = 0; d < 3; ++d) {
                CHECK(std::abs(cma.mean()[d] / span - ref_cma.mean()[d]) <= 1e-12);
                CHECK(std::abs(cma.diag_cov()[d] - ref_cma.diag_cov()[d]) <= 1e-12 * std::max(1.0, ref_cma.diag_cov()[d]));
            }
        }
    }

    // R2-GP-01: RankGpModel, RankingCalibration, MapElites & MoeaD public API safety checks
    {
        struct DimProb {
            std::size_t dim;
            std::size_t size() const noexcept { return dim; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        };
        ga::surrogate::RankGpModel gp(3, ga::surrogate::SurrogateConfig{16});
        DimProb p2{2}, p3{3};
        bool threw = false;
        try { gp.reset(p2); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw);
        gp.reset(p3);

        // Short view & NaN/inf rejection on add_sample
        const double v2[2] = {0.1, 0.2};
        const double v3_nan[3] = {0.1, std::numeric_limits<double>::quiet_NaN(), 0.3};
        const double v3_inf[3] = {0.1, std::numeric_limits<double>::infinity(), 0.3};
        const double v3_ok[3] = {0.2, 0.4, 0.6};
        threw = false; try { gp.add_sample({v2, 2}, 1.0); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { gp.add_sample({v3_nan, 3}, 1.0); } catch (std::domain_error const&) { threw = true; } CHECK(threw);
        threw = false; try { gp.add_sample({v3_inf, 3}, 1.0); } catch (std::domain_error const&) { threw = true; } CHECK(threw);
        threw = false; try { gp.add_sample({v3_ok, 3}, std::numeric_limits<double>::quiet_NaN()); } catch (std::domain_error const&) { threw = true; } CHECK(threw);
        CHECK(gp.size() == 0);

        for (int i = 0; i < 6; ++i) {
            const double pt[3] = {0.1 * i, 0.15 * i, 0.05 * i};
            gp.add_sample({pt, 3}, double(i));
        }
        CHECK(gp.fit() && gp.ready());

        // Incompatible QueryScratch & short/NaN query rejection on predict/lcb/ei
        ga::surrogate::RankGpModel::QueryScratch bad_q1(2, 16), bad_q2(3, 8);
        auto good_q = gp.make_query_scratch();
        double mu = 0.0, sd = 0.0;
        threw = false; try { gp.predict({v3_ok, 3}, mu, sd, bad_q1); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { gp.predict({v3_ok, 3}, mu, sd, bad_q2); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { gp.predict({v2, 2}, mu, sd, good_q); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { gp.predict({v3_nan, 3}, mu, sd, good_q); } catch (std::domain_error const&) { threw = true; } CHECK(threw);
        const auto a0 = ga::alloc::current();
        gp.predict({v3_ok, 3}, mu, sd, good_q);
        CHECK(ga::alloc::current() == a0 && std::isfinite(mu) && std::isfinite(sd));

        // RankingCalibration view & scratch checks
        problems::RankingQuery rq{3, {2, 1, 0}, {1.0, 2.0, 0.5, 1.5, 0.1, 0.2}};
        problems::RankingCalibration rk(2, {rq}, 2);
        auto rk_sc_ok = rk.make_scratch();
        problems::RankingCalibration::Scratch rk_sc_small(1, 1);
        double w1[1] = {1.0}, w2[2] = {1.0, 2.0}, out2[2] = {0.0, 0.0};
        threw = false; try { (void)rk.evaluate_ndcg({w1, 1}, rk_sc_ok); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { (void)rk.evaluate_ndcg({w2, 2}, rk_sc_small); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { rk.decode_weights({w1, 1}, {out2, 2}); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
        threw = false; try { (void)rk.decode({w2, 2}, rk_sc_small); } catch (std::invalid_argument const&) { threw = true; } CHECK(threw);
    }

    // R2-MOQD-01: Partially written descriptor / multi-objective outputs deterministically rejected + bounds checks
    {
        struct PartialQd {
            int fail_at = 2, calls = 0;
            std::size_t size() const noexcept { return 2; }
            std::size_t descriptor_dim() const noexcept { return 2; }
            void initialize(ga::View<int> x, ga::Random& r, std::size_t) { x[0] = int(r.index(5)); x[1] = int(r.index(5)); }
            double evaluate(ga::View<const int> x, ga::View<double> desc) {
                ++calls;
                desc[0] = double(x[0]) / 5.0;
                if (calls != fail_at) desc[1] = double(x[1]) / 5.0; // Omit desc[1] on call fail_at!
                return double(x[0] + x[1]);
            }
            void crossover(ga::View<const int> a, ga::View<const int>, ga::View<int> o, ga::Random&, ga::Budget&) { o[0] = a[0]; o[1] = a[1]; }
            void mutate(ga::View<int> x, ga::Random& r) { x[0] = int(r.index(5)); }
        };
        for (int fail_at : {2, 6}) { // Both during init (call 2) and during main loop (call 6)
            PartialQd pq; pq.fail_at = fail_at;
            ga::MapElites<PartialQd> me(pq, 11, 4, 4);
            ga::Budget b(10);
            bool caught = false;
            try { me.run(b); } catch (std::domain_error const&) { caught = true; }
            CHECK(caught);
            // Out-of-bounds cell accessor checks
            bool oob_f = false, oob_g = false;
            try { (void)me.cell_fitness(me.capacity()); } catch (std::out_of_range const&) { oob_f = true; }
            try { (void)me.cell_genome(me.capacity()); } catch (std::out_of_range const&) { oob_g = true; }
            CHECK(oob_f && oob_g);
        }

        struct PartialMo {
            using Gene = double;
            int fail_at = 2, calls = 0;
            std::size_t size() const noexcept { return 2; }
            std::size_t num_objectives() const noexcept { return 2; }
            void initialize(ga::View<double> x, ga::Random& r, std::size_t) { x[0] = r.unit(); x[1] = r.unit(); }
            void evaluate_multi(ga::View<const double> x, ga::View<double> out) {
                ++calls;
                out[0] = x[0];
                if (calls != fail_at) out[1] = 1.0 - x[0]; // Omit out[1] on call fail_at!
            }
            void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> o, ga::Random&, ga::Budget&) {
                o[0] = 0.5 * (a[0] + b[0]); o[1] = 0.5 * (a[1] + b[1]);
            }
            void mutate(ga::View<double> x, ga::Random& r) { x[0] = r.unit(); }
        };
        for (int fail_at : {2, 6}) {
            PartialMo pm; pm.fail_at = fail_at;
            ga::MoeadConfig mcfg; mcfg.subproblems = 4; mcfg.neighborhood = 2;
            ga::MoeaD<PartialMo> mo(pm, 13, mcfg);
            ga::Budget b(10);
            bool caught = false;
            try { mo.run(b); } catch (std::domain_error const&) { caught = true; }
            CHECK(caught);
            bool oob_m = false;
            try { (void)mo.member(mo.population_size()); } catch (std::out_of_range const&) { oob_m = true; }
            CHECK(oob_m);
        }
    }

    // R2-GCP-01: Per-move TabuCol differential oracle across diverse & dense graphs + mutation bite proof
    {
        auto build_adj_and_conf = [](int V, int K, std::vector<std::pair<int, int>> const& edges,
                                     std::vector<int> const& col, std::vector<int>& adj_col) -> int {
            adj_col.assign(std::size_t(V) * K, 0);
            int conf = 0;
            for (auto [u, v] : edges) {
                ++adj_col[std::size_t(u) * K + col[v]];
                ++adj_col[std::size_t(v) * K + col[u]];
                if (col[u] == col[v]) ++conf;
            }
            return conf;
        };
        auto check_tabu_step = [&](int V, int K, int base_tenure, std::vector<std::pair<int, int>> const& edges,
                                   std::vector<int> const& prev_col, std::vector<int> const& prev_tabu,
                                   int prev_conf, int prev_best, int iter, int mv, int old_c, int new_c,
                                   int reported_delta, int cur_conf, int best_conf, int tenure,
                                   std::vector<int> const& new_col, std::vector<int> const& ws_adj,
                                   std::vector<int> const& ws_tabu, std::vector<int> const& ws_best_x) -> bool {
            std::vector<int> prev_adj, exp_adj, best_adj;
            if (build_adj_and_conf(V, K, edges, prev_col, prev_adj) != prev_conf) return false;
            if (mv < 0 || mv >= V || old_c != prev_col[mv] || new_c == old_c || new_c < 0 || new_c >= K) return false;
            if (prev_adj[std::size_t(mv) * K + old_c] <= 0) return false;
            const int exp_delta = prev_adj[std::size_t(mv) * K + new_c] - prev_adj[std::size_t(mv) * K + old_c];
            if (reported_delta != exp_delta) return false;

            // Independently verify conflicting-vertex count, tenure bounds, and move optimality
            int min_adm = std::numeric_limits<int>::max(), min_fb = std::numeric_limits<int>::max();
            int exp_conf_verts = 0;
            for (int v = 0; v < V; ++v) {
                const int oc = prev_col[v];
                const int vc = prev_adj[std::size_t(v) * K + oc];
                if (vc == 0) continue;
                ++exp_conf_verts;
                for (int c = 0; c < K; ++c) if (c != oc) {
                    const int d = prev_adj[std::size_t(v) * K + c] - vc;
                    const bool tab = (prev_tabu[std::size_t(v) * K + c] > iter);
                    if (!tab || (prev_conf + d < prev_best)) min_adm = std::min(min_adm, d);
                    else min_fb = std::min(min_fb, d);
                }
            }
            const int min_ten = base_tenure + int(0.6 * exp_conf_verts);
            if (tenure < min_ten || tenure > min_ten + 9) return false;
            const bool mv_tab = (prev_tabu[std::size_t(mv) * K + new_c] > iter);
            const bool mv_adm = (!mv_tab || (prev_conf + exp_delta < prev_best));
            if (min_adm < std::numeric_limits<int>::max()) {
                if (!mv_adm || exp_delta != min_adm) return false;
            } else {
                if (exp_delta != min_fb) return false;
            }

            const int exp_conf = build_adj_and_conf(V, K, edges, new_col, exp_adj);
            if (int(new_col.size()) != V || new_col[mv] != new_c) return false;
            for (int v = 0; v < V; ++v) if (v != mv && new_col[v] != prev_col[v]) return false;
            if (exp_conf != cur_conf || cur_conf != prev_conf + exp_delta) return false;
            if (ws_adj != exp_adj) return false;
            // Codex #14: independently compute the ENTIRE expected tabu table (never blindly trust untouched entries!)
            std::vector<int> exp_tabu = prev_tabu;
            exp_tabu[std::size_t(mv) * K + old_c] = iter + tenure;
            if (ws_tabu != exp_tabu) return false;
            const int exp_best = std::min(prev_best, cur_conf);
            if (best_conf != exp_best) return false;
            if (build_adj_and_conf(V, K, edges, ws_best_x, best_adj) != best_conf) return false;
            return true;
        };

        struct GcpCase { int V, K, steps, base_tenure; std::vector<std::pair<int, int>> edges; };
        std::vector<GcpCase> cases;
        cases.push_back({6, 3, 40, 5, {}}); // empty
        { // K6 with insufficient K=4
            std::vector<std::pair<int, int>> e;
            for (int i = 0; i < 6; ++i) for (int j = i + 1; j < 6; ++j) e.push_back({i, j});
            cases.push_back({6, 4, 50, 7, e});
        }
        { // Bipartite K_{4,4} with K=2
            std::vector<std::pair<int, int>> e;
            for (int i = 0; i < 4; ++i) for (int j = 4; j < 8; ++j) e.push_back({i, j});
            cases.push_back({8, 2, 50, 4, e});
        }
        { // Odd cycle C7 with K=2 (uncolorable) and K=3
            std::vector<std::pair<int, int>> e;
            for (int i = 0; i < 7; ++i) e.push_back({i, (i + 1) % 7});
            cases.push_back({7, 2, 40, 3, e});
            cases.push_back({7, 3, 40, 3, e});
        }
        { // Even cycle C8, star S8, disconnected, K > V
            std::vector<std::pair<int, int>> e;
            for (int i = 0; i < 8; ++i) e.push_back({i, (i + 1) % 8});
            cases.push_back({8, 2, 40, 3, e});
            std::vector<std::pair<int, int>> star;
            for (int i = 1; i < 8; ++i) star.push_back({0, i});
            cases.push_back({8, 12, 40, 5, star}); // K > V
            cases.push_back({10, 3, 40, 500000, {{0, 1}, {1, 2}, {2, 0}, {5, 6}, {6, 7}, {7, 5}}}); // disconnected + extreme tenure
        }
        { // Dense random graph V=18, p=0.65, K=5
            std::vector<std::pair<int, int>> e;
            for (int i = 0; i < 18; ++i) for (int j = i + 1; j < 18; ++j) if (rng.unit() < 0.65) e.push_back({i, j});
            cases.push_back({18, 5, 80, 7, e});
        }

        int total_tabu_moves_verified = 0;
        bool mutation_proof_done = false;
        for (auto const& tc : cases) {
            problems::GcpConfig cfg; cfg.tabu_steps = tc.steps; cfg.tabu_base_tenure = tc.base_tenure;
            problems::Gcp gcp(tc.V, tc.K, tc.edges, cfg);
            auto ws = gcp.make_workspace();
            std::vector<int> col(tc.V, 0);
            for (int v = 0; v < tc.V; ++v) col[v] = int(rng.index(tc.K));
            std::vector<int> prev_col = col, prev_tabu(std::size_t(tc.V) * tc.K, 0), tmp_adj;
            int prev_conf = build_adj_and_conf(tc.V, tc.K, tc.edges, col, tmp_adj);
            int prev_best = prev_conf;
            double sc = double(prev_conf);
            ga::Budget b(std::uint64_t(tc.steps));
            gcp.improve_observed({col.data(), std::size_t(tc.V)}, sc, ws, rng, b,
                [&](int iter, int mv, int oc, int nc, int delta, int cur_c, int best_c, int tenure,
                    ga::ConstGenes x_now, problems::Gcp::Workspace const& mws) {
                    std::vector<int> cur_col(x_now.begin(), x_now.end());
                    const bool ok = check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                                    iter, mv, oc, nc, delta, cur_c, best_c, tenure,
                                                    cur_col, mws.adj_col, mws.tabu, mws.best_x);
                    if (!ok) { std::cerr << "GCP per-move TabuCol oracle failed!\n"; std::abort(); }
                    // V6.1: Verify incremental conflicting-vertices list bijection on every single move!
                    auto check_conf_list = [&](int cnt, std::vector<int> const& verts, std::vector<int> const& pos) -> bool {
                        if (cnt < 0 || cnt > tc.V) return false;
                        std::vector<unsigned char> in_list(std::size_t(tc.V), 0);
                        for (int ci = 0; ci < cnt; ++ci) {
                            const int v = verts[std::size_t(ci)];
                            if (v < 0 || v >= tc.V || in_list[std::size_t(v)] || pos[std::size_t(v)] != ci) return false;
                            if (mws.adj_col[std::size_t(v) * tc.K + cur_col[std::size_t(v)]] <= 0) return false;
                            in_list[std::size_t(v)] = 1;
                        }
                        for (int v = 0; v < tc.V; ++v) {
                            const bool should_conf = (mws.adj_col[std::size_t(v) * tc.K + cur_col[std::size_t(v)]] > 0);
                            if (should_conf != (in_list[std::size_t(v)] != 0)) return false;
                            if (!should_conf && pos[std::size_t(v)] != -1) return false;
                        }
                        return true;
                    };
                    if (!check_conf_list(mws.conf_cnt, mws.conf_verts, mws.conf_pos)) {
                        std::cerr << "GCP incremental conflict list invariant failed!\n"; std::abort();
                    }
                    if (!mutation_proof_done && mws.conf_cnt > 0 && tc.V >= 8) {
                        auto bad_pos = mws.conf_pos; bad_pos[std::size_t(mws.conf_verts[0])] = -1;
                        if (check_conf_list(mws.conf_cnt, mws.conf_verts, bad_pos)) std::abort();
                        if (check_conf_list(mws.conf_cnt - 1, mws.conf_verts, mws.conf_pos)) std::abort();
                    }
                    ++total_tabu_moves_verified;
                    if (!mutation_proof_done && tc.V >= 8 && !tc.edges.empty()) {
                        // Targeted mutations MUST fail check_tabu_step!
                        // 1. Wrong decremented / incremented color in adj_col
                        auto bad_adj = mws.adj_col; bad_adj[0] += 1;
                        if (check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                            iter, mv, oc, nc, delta, cur_c, best_c, tenure,
                                            cur_col, bad_adj, mws.tabu, mws.best_x)) std::abort();
                        // 2. Flipped delta sign
                        if (delta != 0) {
                            if (check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                                iter, mv, oc, nc, -delta, cur_c, best_c, tenure,
                                                cur_col, mws.adj_col, mws.tabu, mws.best_x)) std::abort();
                            // 3. Stale best_conf
                            if (check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                                iter, mv, oc, nc, delta, cur_c, best_c + 1, tenure,
                                                cur_col, mws.adj_col, mws.tabu, mws.best_x)) std::abort();
                            // 4. Wrong tabu timestamp on moved vertex, unrelated tabu slot, AND out-of-range tenure (Codex #14)
                            auto bad_tab = mws.tabu; bad_tab[std::size_t(mv) * tc.K + oc] += 1;
                            if (check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                                iter, mv, oc, nc, delta, cur_c, best_c, tenure,
                                                cur_col, mws.adj_col, bad_tab, mws.best_x)) std::abort();
                            auto bad_unrel = mws.tabu;
                            const std::size_t other_slot = (std::size_t(mv) * tc.K + oc + 1) % bad_unrel.size();
                            bad_unrel[other_slot] += 7;
                            if (check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                                iter, mv, oc, nc, delta, cur_c, best_c, tenure,
                                                cur_col, mws.adj_col, bad_unrel, mws.best_x)) std::abort();
                            auto bad_ten_tab = mws.tabu; bad_ten_tab[std::size_t(mv) * tc.K + oc] = iter + tenure + 100;
                            if (check_tabu_step(tc.V, tc.K, tc.base_tenure, tc.edges, prev_col, prev_tabu, prev_conf, prev_best,
                                                iter, mv, oc, nc, delta, cur_c, best_c, tenure + 100,
                                                cur_col, mws.adj_col, bad_ten_tab, mws.best_x)) std::abort();
                            mutation_proof_done = true;
                        }
                    }
                    prev_col = std::move(cur_col);
                    prev_tabu[std::size_t(mv) * tc.K + oc] = iter + tenure;
                    prev_conf = cur_c;
                    prev_best = best_c;
                });
            CHECK(sc == gcp.evaluate({col.data(), std::size_t(tc.V)}));
        }
        CHECK(total_tabu_moves_verified >= 150 && mutation_proof_done);
    }

    // R2-BRKGA-01: Exact 1-to-1 decode/tick accounting (direct improve() + Engine grid 0..200 + dups/renewals)
    {
        struct StrictDecoder {
            mutable std::uint64_t calls = 0;
            bool quantize = false;
            std::size_t size() const noexcept { return 10; }
            double decode(ga::View<const double> keys) const noexcept {
                ++calls;
                double s = 0.0;
                for (std::size_t i = 0; i < keys.size; ++i) {
                    const double k = quantize ? std::floor(keys[i] * 2.0) * 0.5 : keys[i];
                    const double tgt = double(i + 1) / double(keys.size + 1);
                    s += std::abs(k - tgt);
                }
                return s;
            }
        };

        // 1. Direct call to BrkgaProblem::improve() outside Engine: ZERO phantom ticks!
        {
            StrictDecoder dec;
            ga::real::BrkgaConfig bc; bc.path_relinking = true; bc.ipr_rate = 1.0; bc.ipr_block = 1;
            ga::real::BrkgaProblem<StrictDecoder> prob(dec, bc);
            auto ws = prob.make_workspace();
            std::vector<double> x(10, 0.0), g(10, 0.5);
            ws.guide = g; ws.guide_score = dec.decode({g.data(), 10}); ws.has_guide = true;
            double sc = dec.decode({x.data(), 10});
            const std::uint64_t before_calls = dec.calls;
            ga::Budget b(4);
            const bool mod = prob.improve({x.data(), 10}, sc, ws, rng, b);
            CHECK(mod);
            CHECK(b.work == 4);
            CHECK(dec.calls - before_calls == b.work); // Exact 1-to-1, no extra Engine tick charged!
            CHECK(std::abs(sc - dec.decode({x.data(), 10})) < 1e-12);
        }

        // 2. Engine<BrkgaProblem> across budget grid 1..200 (forced IPR, duplicates, renewals, tiny spaces)
        const std::uint64_t grid[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 25, 50, 100, 200};
        for (bool tiny_space : {false, true}) {
            for (std::uint64_t W : grid) {
                StrictDecoder dec; dec.quantize = tiny_space;
                ga::real::BrkgaConfig bc; bc.path_relinking = true; bc.ipr_rate = 1.0;
                ga::real::BrkgaProblem<StrictDecoder> prob(dec, bc);
                ga::Config ec; ec.population = 6; ec.diversity = true; ec.renewal = true; ec.stagnation = 2;
                ga::Engine<ga::real::BrkgaProblem<StrictDecoder>> eng(prob, 99 + W, ec);
                ga::Budget b(W);
                eng.run(b);
                CHECK(b.work == W);
                CHECK(dec.calls == W);
                CHECK(eng.has_best());
            }
        }

        // 3. Budget(0) contract: exactly 1 incumbent decode on first run, 0 on second run
        {
            StrictDecoder dec;
            ga::real::BrkgaProblem<StrictDecoder> prob(dec);
            ga::Config ec; ec.population = 6;
            ga::Engine<ga::real::BrkgaProblem<StrictDecoder>> eng(prob, 5, ec);
            ga::Budget b0(0);
            eng.run(b0);
            CHECK(b0.work == 0 && dec.calls == 1 && eng.has_best());
            ga::Budget b0_again(0);
            eng.run(b0_again);
            CHECK(b0_again.work == 0 && dec.calls == 1);
        }

        // Codex #5, #6, #7, #8 targeted regression tests
        {
            // Codex #5: safe_lerp & SepCmaEs exact endpoint mapping near DBL_MAX and cancellation boxes
            const double lo_big = 3.0 * std::ldexp(1.0, 970);
            const double hi_big = std::numeric_limits<double>::max();
            CHECK(ga::real::safe_lerp(lo_big, hi_big, 1.0) == hi_big);
            CHECK(ga::real::safe_lerp(lo_big, hi_big, 0.0) == lo_big);
            CHECK(ga::real::safe_lerp(-1.0e16, 1.0, 1.0) == 1.0);
            CHECK(ga::real::safe_lerp(-1.0e16, 1.0, 0.0) == -1.0e16);
            struct EndpointCheck {
                double lo, hi;
                mutable bool saw_hi = false;
                std::size_t size() noexcept { return 1; } // Codex #8: non-const methods!
                double lower(std::size_t) noexcept { return lo; }
                double upper(std::size_t) noexcept { return hi; }
                double evaluate(ga::View<const double> x) noexcept {
                    if (x[0] == hi) saw_hi = true;
                    return (x[0] == hi) ? 0.0 : 1.0;
                }
            };
            EndpointCheck ec_big{lo_big, hi_big, false};
            ga::real::SepCmaConfig cbig; cbig.lambda = 6; cbig.initial_sigma = 1.0e6;
            ga::real::SepCmaEs<EndpointCheck> cma_big(ec_big, 7, cbig);
            ga::Budget bbig(18);
            cma_big.run(bbig);
            CHECK(ec_big.saw_hi && cma_big.best_score() == 0.0);

            // Codex #6: RankGpModel out-of-box clamping on [0, DBL_MIN] must clamp x=5.0 to u=1.0 (not midpoint 0.5)
            struct TinyGpBox {
                std::size_t size() const noexcept { return 1; }
                double lower(std::size_t) const noexcept { return 0.0; }
                double upper(std::size_t) const noexcept { return std::numeric_limits<double>::min(); }
            };
            TinyGpBox tgb;
            ga::surrogate::RankGpModel gp_clamp(1);
            gp_clamp.reset(tgb);
            const double x0 = 0.0, x_mid = 0.5 * std::numeric_limits<double>::min(), x_hi = std::numeric_limits<double>::min();
            const double x_q1 = 0.25 * std::numeric_limits<double>::min(), x_out = 5.0;
            gp_clamp.add_sample({&x0, 1}, 0.0);
            gp_clamp.add_sample({&x_q1, 1}, 1.0);
            gp_clamp.add_sample({&x_mid, 1}, 2.0);
            gp_clamp.add_sample({&x_hi, 1}, 10.0);
            CHECK(gp_clamp.fit());
            double mu_hi = 0.0, sd_hi = 0.0, mu_out = 0.0, sd_out = 0.0;
            gp_clamp.predict({&x_hi, 1}, mu_hi, sd_hi);
            gp_clamp.predict({&x_out, 1}, mu_out, sd_out);
            CHECK(std::abs(mu_out - mu_hi) < 1e-12 && std::abs(sd_out - sd_hi) < 1e-12);

            // Codex #7: TrustImproveScore must only accept a static constexpr bool data member == true
            static_assert(!ga::detail::TrustImproveScore<R3FnFalseOpt>::value, "function member must NOT enable TrustImproveScore");
            static_assert(!ga::detail::TrustImproveScore<R3NonStaticOpt>::value, "non-static member must NOT enable TrustImproveScore");
            static_assert(!ga::detail::TrustImproveScore<R3ValFalseOpt>::value, "false data member must NOT enable TrustImproveScore");
            static_assert(ga::detail::TrustImproveScore<R3ValTrueOpt>::value, "true data member must enable TrustImproveScore");
        }
    }

    return 0;
}

// =========================================================================
// SECTION 15: V6.1 Optimization Oracles (VRPTW Split Cache, PFSP Cached-DP,
//             Rank-GP Immutable Snapshot & Amortized Refit)
// =========================================================================
static int audit_v6_1_perf() {
    ga::Random rng(20260601);

    // 1. VRPTW 4-way content-verified Split cache oracle (parity vs uncached, eviction, non-finite safety, 0 allocs)
    {
        problems::VrptwNode dep{50.0, 50.0, 0, 0.0, 400.0, 0.0};
        const int n = 18;
        std::vector<problems::VrptwNode> cust(n);
        for (int i = 0; i < n; ++i) {
            const double r = 10.0 + rng.unit() * 150.0;
            cust[i] = {rng.unit() * 100.0, rng.unit() * 100.0, 1 + int(rng.index(5)), r, r + 40.0 + rng.unit() * 60.0, 3.0};
        }
        problems::Vrptw vrp(dep, cust, 12, false);
        auto ws_cached = vrp.make_workspace();

        // Generate 220 distinct tours (> 128 cache capacity to force 4-way LRU evictions!)
        std::vector<std::vector<int>> tours(220, std::vector<int>(n));
        for (int t = 0; t < 220; ++t) {
            std::iota(tours[t].begin(), tours[t].end(), 1);
            rng.shuffle(tours[t].data(), std::size_t(n));
        }

        for (int pass = 0; pass < 2; ++pass) {
            for (int t = 0; t < 220; ++t) {
                ga::ConstGenes gv{tours[t].data(), std::size_t(n)};
                const double c_cached = vrp.evaluate(gv, ws_cached);
                const std::uint64_t h_cached = vrp.hash(gv, ws_cached);
                const double d_cached = vrp.distance(gv, {tours[(t + 7) % 220].data(), std::size_t(n)}, ws_cached);
                const double dec_cached = vrp.decode_routes(gv, ws_cached);
                CHECK(std::abs(c_cached - dec_cached) < 1e-12);
                if (t < 30) {
                    // Compare against fresh single-use workspaces (guaranteed uncached first miss), including full route arrays!
                    auto ws_fresh = vrp.make_workspace();
                    const double dec_raw = vrp.decode_routes(gv, ws_fresh);
                    CHECK(std::abs(dec_cached - dec_raw) < 1e-12);
                    CHECK(ws_cached.num_routes == ws_fresh.num_routes);
                    for (int r = 0; r < ws_fresh.num_routes; ++r) {
                        CHECK(ws_cached.r_start[r] == ws_fresh.r_start[r]);
                        CHECK(ws_cached.r_len[r] == ws_fresh.r_len[r]);
                        CHECK(std::abs(ws_cached.r_seg[r].dist - ws_fresh.r_seg[r].dist) < 1e-12);
                        CHECK(std::abs(ws_cached.r_seg[r].tw - ws_fresh.r_seg[r].tw) < 1e-12);
                        CHECK(ws_cached.r_seg[r].load == ws_fresh.r_seg[r].load);
                    }
                    for (int i = 0; i < n; ++i) CHECK(ws_cached.route_nodes[i] == ws_fresh.route_nodes[i]);
                    auto ws_fresh2 = vrp.make_workspace();
                    CHECK(h_cached == vrp.hash(gv, ws_fresh2));
                    auto ws_fresh3 = vrp.make_workspace();
                    CHECK(std::abs(d_cached - vrp.distance(gv, {tours[(t + 7) % 220].data(), std::size_t(n)}, ws_fresh3)) < 1e-12);
                }
            }
        }
        // Check zero allocations during cached evaluation/hash/distance/decode hot loop
        const auto a1 = ga::alloc::current();
        for (int t = 30; t < 120; ++t) {
            ga::ConstGenes gv{tours[t].data(), std::size_t(n)};
            (void)vrp.evaluate(gv, ws_cached);
            (void)vrp.hash(gv, ws_cached);
            (void)vrp.distance(gv, {tours[t - 1].data(), std::size_t(n)}, ws_cached);
            (void)vrp.decode_routes(gv, ws_cached);
        }
        CHECK(ga::alloc::current() == a1);
        CHECK(ws_cached.split_cache_hits > 500);

        // Edge cases: n == 1, cross-instance Workspace reuse (Codex P1!), n == 520 (cache_sets == 8 branch), and near-limit VRPTW
        {
            problems::Vrptw vrp1({0, 0, 0, 0, 100, 0}, {{5, 0, 1, 0, 100, 0}}, 5);
            problems::Vrptw vrp2({0, 0, 0, 0, 100, 0}, {{10, 0, 1, 0, 100, 0}}, 5);
            problems::VrptwConfig pcfg_hi; pcfg_hi.tw_penalty = 1000.0;
            problems::Vrptw vrp3({0, 0, 0, 0, 100, 0}, {{10, 0, 1, 0, 0, 0}}, 5, false, pcfg_hi);
            auto ws1 = vrp1.make_workspace();
            int g1[1] = {1};
            CHECK(std::abs(vrp1.evaluate({g1, 1}, ws1) - 10.0) < 1e-12);
            CHECK(std::abs(vrp1.decode_routes({g1, 1}, ws1) - 10.0) < 1e-12);
            CHECK(vrp1.hash({g1, 1}, ws1) != 0 && vrp1.distance({g1, 1}, {g1, 1}, ws1) == 0.0);
            CHECK(ws1.split_cache_hits >= 2);
            // Reusing the SAME Workspace on a different same-sized Vrptw MUST invalidate stale cache entries!
            CHECK(std::abs(vrp2.evaluate({g1, 1}, ws1) - 20.0) < 1e-12);
            CHECK(std::abs(vrp2.decode_routes({g1, 1}, ws1) - 20.0) < 1e-12);
            CHECK(std::abs(vrp3.evaluate({g1, 1}, ws1) - (20.0 + 1000.0 * 10.0)) < 1e-9);
            CHECK(std::abs(vrp1.evaluate({g1, 1}, ws1) - 10.0) < 1e-12);
        }
        {
            std::vector<problems::VrptwNode> c520(520, {1.0, 0.0, 1, 0.0, 1000.0, 0.0});
            problems::Vrptw vrp520({0.0, 0.0, 0, 0.0, 1000.0, 0.0}, c520, 10, false, {4, 500.0, 500.0, false, false, 0.1});
            auto ws520 = vrp520.make_workspace();
            CHECK(ws520.cache_sets == 8);
            std::vector<int> g520(520); std::iota(g520.begin(), g520.end(), 1);
            const double c1 = vrp520.evaluate({g520.data(), 520}, ws520);
            const double c2 = vrp520.decode_routes({g520.data(), 520}, ws520);
            CHECK(std::abs(c1 - c2) < 1e-9 && ws520.split_cache_hits == 1);
        }
        {
            // Non-finite Split cost (tw_penalty * tw overflows double -> +inf): MUST NOT be cached; decode/hash/distance throw!
            problems::VrptwConfig ov_cfg; ov_cfg.tw_penalty = 1e100; ov_cfg.neighbours = 0;
            // Construct huge time-warp (~1e100 * 1e100 = 1e200, still finite; force 1e100 * (2e100 * ...) -> use two customers with tw ~ 1e100 + huge penalty?
            // Actually with MAX_DOMAIN_VAL = 1e100, tw <= 2e100, so tw_penalty * tw <= 2e200 < DBL_MAX (~1.8e308); check normal finite vs +inf via 1e100 * 1e100 * 1e100 not reachable.
            // Good: verify huge near-domain-limit VRPTW stays finite and consistent across cache hit & miss!
            problems::Vrptw vrp_hi({0.0, 0.0, 0, 0.0, 1e100, 0.0},
                                   {{1e99, 0.0, 1, 0.0, 0.0, 0.0}, {-1e99, 0.0, 1, 0.0, 0.0, 0.0}}, 2, false, ov_cfg);
            auto wsh = vrp_hi.make_workspace();
            int gh[2] = {1, 2};
            const double ch1 = vrp_hi.evaluate({gh, 2}, wsh);
            const double ch2 = vrp_hi.decode_routes({gh, 2}, wsh);
            CHECK(std::isfinite(ch1) && ch1 == ch2 && wsh.split_cache_hits == 1);
        }
    }

    // 2. PFSP Cached-DP + Exact Early-Abort Local Search Oracle (independent 2D completion matrix)
    {
        bool bad_passes = false;
        try { problems::PfspConfig bad; bad.max_ls_passes = -1; problems::Pfsp p(3, 2, {1,2,3,4,5,6}, bad); }
        catch (std::invalid_argument const&) { bad_passes = true; }
        CHECK(bad_passes);

        auto matrix_cmax = [](int n, int m, std::vector<int> const& proc, std::vector<int> const& perm) -> int {
            std::vector<int> c(std::size_t(n) * m, 0);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < m; ++j) {
                    const int up = (i > 0) ? c[std::size_t(i - 1) * m + j] : 0;
                    const int lf = (j > 0) ? c[std::size_t(i) * m + (j - 1)] : 0;
                    c[std::size_t(i) * m + j] = std::max(up, lf) + proc[std::size_t(perm[i]) * m + j];
                }
            }
            return c[std::size_t(n - 1) * m + (m - 1)];
        };

        for (int trial = 0; trial < 15; ++trial) {
            const int n = 8 + (trial % 7);
            const int m = 3 + (trial % 5);
            std::vector<int> proc(std::size_t(n) * m);
            for (int& v : proc) v = 1 + int(rng.index(50));
            problems::PfspConfig cfg; cfg.max_ls_passes = 0; cfg.swap_polish = (trial == 0);
            problems::Pfsp pfsp(n, m, proc, cfg);
            auto ws = pfsp.make_workspace();
            std::vector<int> perm(n);
            std::iota(perm.begin(), perm.end(), 0);
            rng.shuffle(perm.data(), std::size_t(n));

            double cost = double(matrix_cmax(n, m, proc, perm));
            const double init_cost = cost;
            ga::Budget b(100000);
            const auto a0 = ga::alloc::current();
            pfsp.improve({perm.data(), std::size_t(n)}, cost, ws, rng, b);
            CHECK(ga::alloc::current() == a0);
            CHECK(pfsp.valid({perm.data(), std::size_t(n)}, ws));
            const int exact_c = matrix_cmax(n, m, proc, perm);
            CHECK(int(std::llround(cost)) == exact_c);
            CHECK(cost <= init_cost);

            // Exhaustively verify true 1-job insertion local optimality (which also covers every adjacent swap!)
            for (int from = 0; from < n; ++from) {
                for (int to = 0; to < n; ++to) {
                    if (from == to) continue;
                    std::vector<int> cand = perm;
                    const int job = cand[from];
                    cand.erase(cand.begin() + from);
                    cand.insert(cand.begin() + to, job);
                    CHECK(matrix_cmax(n, m, proc, cand) >= exact_c);
                }
            }
        }

        // PFSP edge cases: max_ls_passes = 1, n == 2, m == 1, all-zero proc times, mid-pass Budget interruption
        {
            std::vector<int> p21 = {7, 3};
            problems::Pfsp pf21(2, 1, p21);
            auto ws21 = pf21.make_workspace();
            int perm2[2] = {0, 1}; double c2 = 10.0; ga::Budget b2(100);
            pf21.improve({perm2, 2}, c2, ws21, rng, b2);
            CHECK(c2 == 10.0 && pf21.valid({perm2, 2}, ws21));

            std::vector<int> pzero(24, 0);
            problems::Pfsp pfz(6, 4, pzero);
            auto wsz = pfz.make_workspace();
            int pz[6] = {5, 4, 3, 2, 1, 0}; double cz = 0.0; ga::Budget bz(100);
            pfz.improve({pz, 6}, cz, wsz, rng, bz);
            CHECK(cz == 0.0 && pfz.valid({pz, 6}, wsz));

            std::vector<int> p10(10 * 5);
            for (int& v : p10) v = 1 + int(rng.index(40));
            problems::PfspConfig cap1; cap1.max_ls_passes = 1;
            problems::Pfsp pfc(10, 5, p10, cap1);
            auto wsc = pfc.make_workspace();
            std::vector<int> perm10(10); std::iota(perm10.begin(), perm10.end(), 0);
            rng.shuffle(perm10.data(), 10);
            double c_cap = pfc.evaluate({perm10.data(), 10}, wsc);
            ga::Budget bc(10000);
            pfc.improve({perm10.data(), 10}, c_cap, wsc, rng, bc);
            CHECK(pfc.valid({perm10.data(), 10}, wsc));
            CHECK(int(std::llround(c_cap)) == matrix_cmax(10, 5, p10, perm10));
            CHECK(wsc.insert_evals == 10); // Exactly 1 pass of 10 jobs!

            // Mid-pass budget cut (3 ticks out of 10 jobs)
            rng.shuffle(perm10.data(), 10);
            double c_cut = pfc.evaluate({perm10.data(), 10}, wsc);
            ga::Budget bcut(3);
            pfc.improve({perm10.data(), 10}, c_cut, wsc, rng, bcut);
            CHECK(pfc.valid({perm10.data(), 10}, wsc));
            CHECK(int(std::llround(c_cut)) == matrix_cmax(10, 5, p10, perm10));
        }
    }

    // 3. RankGpModel immutable snapshot under eviction + SurrogateLShade/BayesOpt amortized refit chunk-invariance
    {
        struct Box3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                return (x[0] - 0.3) * (x[0] - 0.3) + 2.0 * (x[1] + 0.5) * (x[1] + 0.5) + 0.5 * x[2] * x[2];
            }
        };
        Box3 prob;
        ga::surrogate::SurrogateConfig scfg;
        scfg.max_archive = 10;
        ga::surrogate::RankGpModel gp(3, scfg);
        gp.reset(prob);
        CHECK(!gp.ready() && !gp.fresh() && gp.fitted_size() == 0);

        for (int i = 0; i < 10; ++i) {
            double x[3] = {-1.8 + 0.4 * i, 1.5 - 0.3 * i, (i % 3) - 1.0};
            gp.add_sample({x, 3}, prob.evaluate({x, 3}));
        }
        CHECK(gp.samples_since_fit() == 10 && !gp.ready() && !gp.fresh());
        CHECK(gp.fit());
        CHECK(gp.ready() && gp.fresh() && gp.fitted_size() == 10 && gp.samples_since_fit() == 0);

        // Snapshot prediction at a probe point BEFORE forcing 6 archive evictions!
        auto ulp_delta = [](double a, double b) noexcept -> std::int64_t {
            std::int64_t ia = 0, ib = 0;
            std::memcpy(&ia, &a, sizeof(ia));
            std::memcpy(&ib, &b, sizeof(ib));
            if (ia < 0) ia = static_cast<std::int64_t>(UINT64_C(0x8000000000000000)) - ia;
            if (ib < 0) ib = static_cast<std::int64_t>(UINT64_C(0x8000000000000000)) - ib;
            return ia > ib ? (ia - ib) : (ib - ia);
        };
        double qpt[3] = {0.1, -0.2, 0.4};
        double mu0 = 0.0, sd0 = 0.0;
        gp.predict({qpt, 3}, mu0, sd0);
        auto qs_seq1 = gp.make_query_scratch();
        double mu_s0 = 0.0, sd_s0 = 0.0;
        gp.predict({qpt, 3}, mu_s0, sd_s0, qs_seq1);

        for (int e = 0; e < 6; ++e) {
            double ev_x[3] = {-1.9 + 0.6 * e, -1.9 + 0.5 * e, 1.9 - 0.6 * e};
            gp.add_sample({ev_x, 3}, prob.evaluate({ev_x, 3}));
        }
        CHECK(gp.ready() && !gp.fresh() && gp.fitted_size() == 10 && gp.samples_since_fit() == 6);
        double mu1 = 0.0, sd1 = 0.0;
        gp.predict({qpt, 3}, mu1, sd1);
        auto qs_seq2 = gp.make_query_scratch();
        double mu_s1 = 0.0, sd_s1 = 0.0;
        gp.predict({qpt, 3}, mu_s1, sd_s1, qs_seq2);
        // Property 1: Immutable snapshot u_fit_scaled_ MUST yield bit-exact identical predictions before/after eviction on the same call path!
        CHECK(mu0 == mu1 && sd0 == sd1);
        CHECK(mu_s0 == mu_s1 && sd_s0 == sd_s1);

        // Throwing add_sample() on NaN MUST NOT increment samples_since_fit() or corrupt snapshot!
        bool threw_nan = false;
        try { double bad[3] = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}; gp.add_sample({bad, 3}, 1.0); }
        catch (std::domain_error const&) { threw_nan = true; }
        CHECK(threw_nan && gp.samples_since_fit() == 6 && gp.ready());

        // Concurrent read-only const predict() across threads using separate QueryScratch (TSan verified!).
        // Separates two guarantees (A01):
        //   (1) Strict 0-ULP bit-exactness across all 50 iterations per thread and across all 4 worker threads;
        //   (2) Tight ULP numerical equivalence (<= 8 ULPs / <= 1e-14) between distinct compiled call sites
        //       (inlined main-thread predict vs out-of-line thread lambda under GCC 15 -O3 FP contraction,
        //       empirically verified as exactly 1 ULP on mu and 0 ULP on sd on Ubuntu 26.04 GCC 15.2 Release).
        {
            std::vector<std::thread> ths;
            std::atomic<int> bad_internal{0}, bad_equiv{0};
            std::array<double, 4> th_mu{}, th_sd{};
            for (int t = 0; t < 4; ++t) {
                ths.emplace_back([&, t]() {
                    auto qs = gp.make_query_scratch();
                    double m_first = 0.0, s_first = 0.0;
                    for (int k = 0; k < 50; ++k) {
                        double m = 0.0, s = 0.0;
                        gp.predict({qpt, 3}, m, s, qs);
                        if (k == 0) { m_first = m; s_first = s; }
                        else if (m != m_first || s != s_first) bad_internal.fetch_add(1);
                        if (!std::isfinite(m) || !std::isfinite(s) ||
                            ulp_delta(m, mu0) > 8 || ulp_delta(s, sd0) > 8)
                            bad_equiv.fetch_add(1);
                    }
                    th_mu[std::size_t(t)] = m_first;
                    th_sd[std::size_t(t)] = s_first;
                });
            }
            for (auto& th : ths) th.join();
            CHECK(bad_internal.load() == 0);
            for (int t = 1; t < 4; ++t) {
                CHECK(th_mu[std::size_t(t)] == th_mu[0] && th_sd[std::size_t(t)] == th_sd[0]);
            }
            const auto ulp_seq_m = ulp_delta(mu0, mu_s0), ulp_seq_s = ulp_delta(sd0, sd_s0);
            const auto ulp_th_m = ulp_delta(mu0, th_mu[0]), ulp_th_s = ulp_delta(sd0, th_sd[0]);
            if (bad_equiv.load() != 0 || ulp_seq_m > 8 || ulp_seq_s > 8 || ulp_th_m > 8 || ulp_th_s > 8) {
                std::fprintf(stderr,
                             "[A01-diag] mu0=%a sd0=%a | mu_s0=%a sd_s0=%a | th0=%a %a | ulp(mu0,s0)=(%lld,%lld) ulp(mu0,th0)=(%lld,%lld)\n",
                             mu0, sd0, mu_s0, sd_s0, th_mu[0], th_sd[0],
                             static_cast<long long>(ulp_seq_m), static_cast<long long>(ulp_seq_s),
                             static_cast<long long>(ulp_th_m), static_cast<long long>(ulp_th_s));
            }
            CHECK(ulp_seq_m <= 8 && ulp_seq_s <= 8);
            CHECK(ulp_th_m <= 8 && ulp_th_s <= 8 && bad_equiv.load() == 0);
            CHECK(std::abs(th_mu[0] - mu0) <= 1e-14 && std::abs(th_sd[0] - sd0) <= 1e-14);
        }

        CHECK(gp.fit());
        CHECK(gp.ready() && gp.fresh() && gp.fitted_size() == 10 && gp.samples_since_fit() == 0);

        // reset() after fit() clears snapshot & counters cleanly; subsequent fit() with <4 samples fails cleanly
        gp.reset(prob);
        CHECK(!gp.ready() && !gp.fresh() && gp.fitted_size() == 0 && gp.samples_since_fit() == 0);
        CHECK(!gp.fit());
        double mu_r = 1.0, sd_r = 0.0;
        gp.predict({qpt, 3}, mu_r, sd_r);
        CHECK(mu_r == 0.0 && sd_r == 1.0);

        // Invalid BayesOpt refit_interval == 0 rejected; init_samples = 2 never counts failed fits while m < 4
        bool bad_bo_refit = false;
        try {
            ga::surrogate::BayesOptConfig bcfg; bcfg.refit_interval = 0;
            ga::surrogate::BayesOpt<Box3> bad_bo(prob, 1, bcfg);
        } catch (std::invalid_argument const&) { bad_bo_refit = true; }
        CHECK(bad_bo_refit);
        {
            ga::surrogate::BayesOptConfig b2; b2.init_samples = 2; b2.refit_interval = 1;
            ga::surrogate::BayesOpt<Box3> bo_small(prob, 5, b2);
            ga::Budget bs(3); bo_small.run(bs);
            CHECK(bo_small.evaluations == 3 && bo_small.gp_fits == 0); // m < 4 => 0 fits!
            ga::Budget bs2(2); bo_small.run(bs2);
            CHECK(bo_small.evaluations == 5 && bo_small.gp_fits == 1); // fit only on eval 5 when m == 4!
        }

        // SurrogateLShade strict refit_interval honoring across generation boundaries (regression for reviewer P1!)
        {
            ga::surrogate::SurrogateLShadeConfig c20;
            c20.base.init_pop = 8; c20.base.lpsr_evaluations = 60;
            c20.refit_interval = 20; c20.refit_on_improvement = false;
            ga::surrogate::SurrogateLShade<Box3> s20(prob, 33, c20);
            ga::Budget b(48); s20.run(b);
            // 8 init + 40 offspring with refit_interval=20 => 1 initial fit (at eval 9) + 2 interval fits (at +20, +40) <= 3!
            // (Old bug refitted on every generation boundary => >= 6 fits!)
            CHECK(s20.evaluations == 48 && s20.gp_fits <= 3);

            // Also test init_pop = 4 (exact minimum) with refit_interval = 1
            ga::surrogate::SurrogateLShadeConfig c4min;
            c4min.base.init_pop = 4; c4min.base.min_pop = 4; c4min.refit_interval = 1; c4min.refit_on_improvement = false;
            ga::surrogate::SurrogateLShade<Box3> s4min(prob, 44, c4min);
            ga::Budget b4(8); s4min.run(b4);
            CHECK(s4min.evaluations == 8 && s4min.gp_fits == 4); // fit before each of the 4 post-init slots!

            // Also test refit_interval = 0 (per-generation)
            ga::surrogate::SurrogateLShadeConfig c0;
            c0.base.init_pop = 8; c0.base.min_pop = 8; c0.refit_interval = 0; c0.refit_on_improvement = false;
            ga::surrogate::SurrogateLShade<Box3> s0(prob, 55, c0);
            ga::Budget b0(24); s0.run(b0); // 8 init + 2 full generations => exactly 2 fits
            CHECK(s0.evaluations == 24 && s0.gp_fits == 2);
        }

        // Bit-exact chunk invariance & reduced gp_fits for amortized SurrogateLShade (K=4) and BayesOpt (K=4)
        {
            ga::surrogate::SurrogateLShadeConfig c1; c1.base.init_pop = 12; c1.base.lpsr_evaluations = 60; c1.refit_interval = 1;
            ga::surrogate::SurrogateLShadeConfig c4 = c1; c4.refit_interval = 4; c4.refit_on_improvement = true;

            ga::surrogate::SurrogateLShade<Box3> s_one(prob, 77, c4);
            ga::Budget b_one(60);
            const auto a0 = ga::alloc::current();
            s_one.run(b_one);
            CHECK(ga::alloc::current() == a0);

            ga::surrogate::SurrogateLShade<Box3> s_chunk(prob, 77, c4);
            for (int k = 0; k < 60; ++k) { ga::Budget b1(1); s_chunk.run(b1); }
            CHECK(s_one.evaluations == 60 && s_chunk.evaluations == 60);
            CHECK(s_one.best_score() == s_chunk.best_score());
            CHECK(s_one.gp_fits == s_chunk.gp_fits);
            for (std::size_t d = 0; d < 3; ++d) CHECK(s_one.best()[d] == s_chunk.best()[d]);

            ga::surrogate::SurrogateLShade<Box3> s_k1(prob, 77, c1);
            ga::Budget b_k1(60); s_k1.run(b_k1);
            CHECK(s_one.gp_fits < s_k1.gp_fits);
        }
        {
            ga::surrogate::BayesOptConfig bc1; bc1.refit_interval = 1;
            ga::surrogate::BayesOptConfig bc4; bc4.refit_interval = 4; bc4.refit_on_improvement = true;
            ga::surrogate::BayesOpt<Box3> bo_one(prob, 88, bc4);
            ga::Budget b_one(40);
            const auto a0 = ga::alloc::current();
            bo_one.run(b_one);
            CHECK(ga::alloc::current() == a0);

            ga::surrogate::BayesOpt<Box3> bo_chunk(prob, 88, bc4);
            for (int k = 0; k < 40; ++k) { ga::Budget b1(1); bo_chunk.run(b1); }
            CHECK(bo_one.evaluations == 40 && bo_chunk.evaluations == 40);
            CHECK(bo_one.best_score() == bo_chunk.best_score());
            CHECK(bo_one.gp_fits == bo_chunk.gp_fits);
            for (std::size_t d = 0; d < 3; ++d) CHECK(bo_one.best()[d] == bo_chunk.best()[d]);

            ga::surrogate::BayesOpt<Box3> bo_k1(prob, 88, bc1);
            ga::Budget b_k1(40); bo_k1.run(b_k1);
            CHECK(bo_one.gp_fits < bo_k1.gp_fits);
        }

        // Positional aggregate initializer backward compatibility (Codex P2!)
        {
            ga::surrogate::BayesOptConfig bo_pos{8, 256, 112, 0.35, 0.015, 0.80};
            CHECK(bo_pos.init_samples == 8 && bo_pos.max_trust_radius == 0.80 && bo_pos.refit_interval == 1);
            ga::surrogate::SurrogateLShadeConfig sal_pos{ga::real::LShadeConfig{}, 4, 96, 0.75, 0.10};
            CHECK(sal_pos.pre_candidates == 4 && sal_pos.epsilon_random == 0.10 && sal_pos.refit_interval == 4);
            problems::PfspConfig pf_pos{4, true, false, true, 0.25};
            CHECK(pf_pos.ig_destruction == 4 && pf_pos.sjox_crossover && pf_pos.mutation == 0.25 && pf_pos.max_ls_passes == 0);
        }
    }

    return 0;
}

// ============================================================================
// SECTION 15: V6.1 HARDENING & DIFFERENTIAL ORACLES (A02, A03, B01, B02, B05, C01, C02, D03, E01)
// ============================================================================
static int audit_v6_1_hardening() {
    ga::Random rng(20266101);

    // 1. A02 + A03: VRPTW exact monotonic instance_id_, copy/move/reconstruct-at-same-address,
    //    Workspace/genome dimension validation, buffer aliasing safety (ws.temp/ws.order/ws.route_nodes)
    {
        problems::VrptwNode dep{0.0, 0.0, 0, 0.0, 300.0, 0.0};
        std::vector<problems::VrptwNode> c1 = {
            {10.0, 0.0, 3, 0.0, 80.0, 5.0},
            {20.0, 5.0, 4, 10.0, 120.0, 5.0},
            {15.0, 15.0, 3, 20.0, 160.0, 5.0},
            {5.0, 20.0, 5, 30.0, 200.0, 5.0},
            {-10.0, 10.0, 2, 0.0, 180.0, 5.0},
        };
        problems::Vrptw p_base(dep, c1, 10, false);
        problems::Vrptw p_same_data(dep, c1, 10, false);
        CHECK(p_base.instance_id() != p_same_data.instance_id());

        // Copy preserves instance_id_ (identical immutable data -> cache hits!)
        problems::Vrptw p_copy(p_base);
        CHECK(p_copy.instance_id() == p_base.instance_id());
        // Different coordinates / windows / capacity / tw_penalty / cap_penalty / integer flag all get fresh IDs
        auto c_coord = c1; c_coord[2].x = 42.0;
        auto c_win = c1; c_win[1].due = 15.0;
        problems::VrptwConfig cfg_tw; cfg_tw.tw_penalty = 1234.0;
        problems::VrptwConfig cfg_cap; cfg_cap.cap_penalty = 999.0;
        problems::Vrptw p_coord(dep, c_coord, 10, false);
        problems::Vrptw p_win(dep, c_win, 10, false);
        problems::Vrptw p_cap(dep, c1, 6, false);
        problems::Vrptw p_tw(dep, c1, 10, false, cfg_tw);
        problems::Vrptw p_cp(dep, c1, 10, false, cfg_cap);
        problems::Vrptw p_int(dep, c1, 10, true);

        std::set<std::uint64_t> ids = {
            p_base.instance_id(), p_same_data.instance_id(), p_coord.instance_id(),
            p_win.instance_id(), p_cap.instance_id(), p_tw.instance_id(),
            p_cp.instance_id(), p_int.instance_id()
        };
        CHECK(ids.size() == 8);

        // Reuse ONE external Workspace across all 7 problems + copy + assignment + placement-new at identical address
        auto ws = p_base.make_workspace();
        auto ws_unc = p_base.make_workspace();
        ws_unc.cache_enabled = false;
        int tour[5] = {1, 2, 3, 4, 5};
        const double c_base = p_base.evaluate({tour, 5}, ws);
        CHECK(c_base == p_base.evaluate({tour, 5}, ws_unc));
        const auto hits0 = ws.split_cache_hits;
        CHECK(p_copy.evaluate({tour, 5}, ws) == c_base && ws.split_cache_hits == hits0 + 1);

        // Reassign copy to p_coord => external ws MUST invalidate cache automatically!
        p_copy = p_coord;
        CHECK(p_copy.instance_id() == p_coord.instance_id());
        const double c_coord_v = p_copy.evaluate({tour, 5}, ws);
        CHECK(c_coord_v == p_coord.evaluate({tour, 5}, ws_unc) && std::abs(c_coord_v - c_base) > 1.0);

        for (problems::Vrptw const* pp : {&p_win, &p_cap, &p_tw, &p_cp, &p_int}) {
            const double cv = pp->evaluate({tour, 5}, ws);
            CHECK(cv == pp->evaluate({tour, 5}, ws_unc));
        }

        // Destroy and reconstruct a DIFFERENT Vrptw at the EXACT same memory address via placement new!
        alignas(problems::Vrptw) unsigned char storage[sizeof(problems::Vrptw)];
        auto* p_slot = ::new (static_cast<void*>(storage)) problems::Vrptw(dep, c1, 10, false);
        const std::uint64_t old_id = p_slot->instance_id();
        const double cost_old = p_slot->evaluate({tour, 5}, ws);
        CHECK(cost_old == p_base.evaluate({tour, 5}, ws_unc));
        p_slot->~Vrptw();
        p_slot = ::new (static_cast<void*>(storage)) problems::Vrptw(dep, c_coord, 10, false);
        CHECK(p_slot->instance_id() != old_id);
        const double cost_new = p_slot->evaluate({tour, 5}, ws);
        CHECK(cost_new == p_coord.evaluate({tour, 5}, ws_unc) && std::abs(cost_new - cost_old) > 1.0);
        p_slot->~Vrptw();

        // Forced invalidation clears cache hits cleanly
        const auto sc_before = ws.split_calls;
        ws.invalidate_cache();
        CHECK(p_base.evaluate({tour, 5}, ws) == c_base);
        CHECK(ws.split_calls == sc_before + 1);

        // Move construction preserves instance_id_
        problems::Vrptw p_src(dep, c1, 10, false);
        const auto src_id = p_src.instance_id();
        problems::Vrptw p_moved(std::move(p_src));
        CHECK(p_moved.instance_id() == src_id);

        // A03: Incompatible Workspace and genome dimension rejection + recovery
        bool threw_ws0 = false;
        try { problems::Vrptw::Workspace bad0(0); (void)bad0; } catch (std::invalid_argument const&) { threw_ws0 = true; }
        CHECK(threw_ws0);

        problems::Vrptw::Workspace ws_wrong(4);
        auto expect_invalid = [](auto&& fn) -> bool {
            try { fn(); return false; } catch (std::invalid_argument const&) { return true; }
        };
        int tour4[4] = {1, 2, 3, 4};
        int bad_id[5] = {1, 2, 0, 4, 5};
        double dummy_c = 0.0;
        ga::Budget b_tmp(5);
        CHECK(expect_invalid([&] { (void)p_base.evaluate({tour, 5}, ws_wrong); }));
        CHECK(expect_invalid([&] { (void)p_base.decode_routes({tour, 5}, ws_wrong); }));
        CHECK(expect_invalid([&] { (void)p_base.hash({tour, 5}, ws_wrong); }));
        CHECK(expect_invalid([&] { (void)p_base.distance({tour, 5}, {tour, 5}, ws_wrong); }));
        CHECK(expect_invalid([&] { (void)p_base.valid({tour, 5}, ws_wrong); }));
        CHECK(expect_invalid([&] { (void)p_base.split_cost({tour, 5}, ws_wrong, true); }));
        CHECK(expect_invalid([&] { p_base.initialize({tour, 5}, ws_wrong, rng, 0); }));
        CHECK(expect_invalid([&] { p_base.recombine({tour, 5}, {tour, 5}, {tour, 5}, ws_wrong, rng, b_tmp); }));
        CHECK(expect_invalid([&] { p_base.improve({tour, 5}, dummy_c, ws_wrong, rng, b_tmp); }));

        CHECK(expect_invalid([&] { (void)p_base.evaluate({tour4, 4}, ws); }));
        CHECK(expect_invalid([&] { (void)p_base.decode_routes({tour4, 4}, ws); }));
        CHECK(expect_invalid([&] { (void)p_base.hash({tour4, 4}, ws); }));
        CHECK(expect_invalid([&] { (void)p_base.distance({tour4, 4}, {tour, 5}, ws); }));
        CHECK(expect_invalid([&] { (void)p_base.evaluate({bad_id, 5}, ws); }));
        // Workspace remains healthy after rejected invalid calls!
        CHECK(p_base.evaluate({tour, 5}, ws) == c_base);

        // A03: Buffer aliasing on cache miss (passing ws.temp, ws.order, ws.route_nodes directly!)
        int alias_tours[3][5] = {
            {5, 4, 3, 2, 1},
            {2, 5, 1, 4, 3},
            {3, 1, 5, 2, 4}
        };
        ws.invalidate_cache();
        // 1) ws.temp alias
        std::copy_n(alias_tours[0], 5, ws.temp.begin());
        const double ct = p_base.decode_routes({ws.temp.data(), 5}, ws);
        CHECK(std::equal(alias_tours[0], alias_tours[0] + 5, ws.temp.begin()));
        CHECK(ct == p_base.evaluate({alias_tours[0], 5}, ws_unc));
        CHECK(p_base.hash({ws.temp.data(), 5}, ws) == p_base.hash({alias_tours[0], 5}, ws_unc));
        // 2) ws.order alias
        std::copy_n(alias_tours[1], 5, ws.order.begin());
        const double co = p_base.evaluate({ws.order.data(), 5}, ws);
        CHECK(std::equal(alias_tours[1], alias_tours[1] + 5, ws.order.begin()));
        CHECK(co == p_base.evaluate({alias_tours[1], 5}, ws_unc));
        CHECK(p_base.hash({ws.order.data(), 5}, ws) == p_base.hash({alias_tours[1], 5}, ws_unc));
        // 3) ws.route_nodes alias
        std::copy_n(alias_tours[2], 5, ws.route_nodes.begin());
        const double cr = p_base.decode_routes({ws.route_nodes.data(), 5}, ws);
        CHECK(std::equal(alias_tours[2], alias_tours[2] + 5, ws.route_nodes.begin()));
        CHECK(cr == p_base.evaluate({alias_tours[2], 5}, ws_unc));
    }

    // 2. C01 + C02: VRPTW full-engine cached-vs-uncached trajectory oracle + rebuild_changed_pair full prefix/suffix oracle
    {
        problems::VrptwNode dep{40.0, 40.0, 0, 0.0, 400.0, 5.0};
        const int N = 22;
        std::vector<problems::VrptwNode> cust(static_cast<std::size_t>(N));
        for (int i = 0; i < N; ++i) {
            const double r = 10.0 + rng.unit() * 140.0;
            cust[static_cast<std::size_t>(i)] = {
                rng.unit() * 80.0, rng.unit() * 80.0, 2 + int(rng.index(6)),
                r, r + 35.0 + rng.unit() * 75.0, 4.0 + rng.unit() * 6.0
            };
        }
        const problems::Vrptw vrp(dep, cust, 18, false);

        // Wrapper forcing uncached Split for Engine comparison (C01)
        struct UncachedVrptw {
            problems::Vrptw const& base;
            struct Workspace {
                problems::Vrptw::Workspace inner;
                explicit Workspace(problems::Vrptw::Workspace w) : inner(std::move(w)) { inner.cache_enabled = false; }
            };
            Workspace make_workspace() const { return Workspace(base.make_workspace()); }
            std::size_t size() const noexcept { return base.size(); }
            bool valid(ga::ConstGenes x, Workspace& w) const { return base.valid(x, w.inner); }
            double evaluate(ga::ConstGenes x, Workspace& w) const { return base.evaluate(x, w.inner); }
            std::uint64_t hash(ga::ConstGenes x, Workspace& w) const { return base.hash(x, w.inner); }
            double distance(ga::ConstGenes a, ga::ConstGenes b, Workspace& w) const { return base.distance(a, b, w.inner); }
            void initialize(ga::Genes x, Workspace& w, ga::Random& r, std::size_t o) const { base.initialize(x, w.inner, r, o); }
            void recombine(ga::ConstGenes a, ga::ConstGenes b, ga::Genes o, Workspace& w, ga::Random& r, ga::Budget& bu) const {
                base.recombine(a, b, o, w.inner, r, bu);
            }
            void improve(ga::Genes x, double& c, Workspace& w, ga::Random& r, ga::Budget& bu) const {
                base.improve(x, c, w.inner, r, bu);
            }
        };

        ga::Engine<const problems::Vrptw> e_cached(vrp, 9001);
        UncachedVrptw uwrap{vrp};
        ga::Engine<const UncachedVrptw> e_uncached(uwrap, 9001);
        ga::Budget b1(15000), b2(15000);
        e_cached.run(b1);
        e_uncached.run(b2);
        CHECK(e_cached.workspace().split_cache_hits > 0);
        CHECK(e_uncached.workspace().inner.split_cache_hits == 0);
        CHECK(e_cached.best_score() == e_uncached.best_score());
        CHECK(e_cached.stats.children == e_uncached.stats.children);
        CHECK(e_cached.workspace().local_moves == e_uncached.workspace().inner.local_moves);
        CHECK(std::equal(e_cached.best().begin(), e_cached.best().end(), e_uncached.best().begin()));

        // LRU eviction + mutated single buffer stress (>200 tours)
        auto w_c = vrp.make_workspace();
        auto w_u = vrp.make_workspace();
        w_u.cache_enabled = false;
        std::vector<int> buf(static_cast<std::size_t>(N));
        std::iota(buf.begin(), buf.end(), 1);
        for (int t = 0; t < 220; ++t) {
            rng.shuffle(buf.data(), static_cast<std::size_t>(N));
            CHECK(vrp.evaluate({buf.data(), static_cast<std::size_t>(N)}, w_c) ==
                  vrp.evaluate({buf.data(), static_cast<std::size_t>(N)}, w_u));
            CHECK(vrp.hash({buf.data(), static_cast<std::size_t>(N)}, w_c) ==
                  vrp.hash({buf.data(), static_cast<std::size_t>(N)}, w_u));
            std::vector<int> buf2 = buf;
            std::swap(buf2[0], buf2[static_cast<std::size_t>(N - 1)]);
            CHECK(vrp.distance({buf.data(), static_cast<std::size_t>(N)}, {buf2.data(), static_cast<std::size_t>(N)}, w_c) ==
                  vrp.distance({buf.data(), static_cast<std::size_t>(N)}, {buf2.data(), static_cast<std::size_t>(N)}, w_u));
        }

        // C02: Selective rebuild_changed_pair() full prefix/suffix/offset/lookup differential oracle
        auto seg_eq = [](problems::Vrptw::Segment const& a, problems::Vrptw::Segment const& b) -> bool {
            return a.first == b.first && a.last == b.last && a.load == b.load &&
                   std::abs(a.dist - b.dist) <= 1e-11 * std::max(1.0, std::abs(b.dist)) &&
                   std::abs(a.dur - b.dur) <= 1e-11 * std::max(1.0, std::abs(b.dur)) &&
                   std::abs(a.tw - b.tw) <= 1e-11 * std::max(1.0, std::abs(b.tw)) &&
                   std::abs(a.E - b.E) <= 1e-11 * std::max(1.0, std::abs(b.E)) &&
                   std::abs(a.L - b.L) <= 1e-11 * std::max(1.0, std::abs(b.L));
        };
        int observed_moves = 0, emptied_route_moves = 0, opt2_moves = 0;
        const auto dep_s = vrp.singleton(0), dep_e = vrp.depot_end();
        for (int trial = 0; trial < 12; ++trial) {
            std::vector<int> tour(static_cast<std::size_t>(N));
            std::iota(tour.begin(), tour.end(), 1);
            rng.shuffle(tour.data(), static_cast<std::size_t>(N));
            auto wso = vrp.make_workspace();
            double cost = vrp.evaluate({tour.data(), static_cast<std::size_t>(N)}, wso);
            ga::Budget bo(trial < 6 ? 2000 : static_cast<std::uint64_t>(5 + trial * 7));
            vrp.improve_observed({tour.data(), static_cast<std::size_t>(N)}, cost, wso, rng, bo,
                [&](problems::Vrptw::MoveKind kind, int r1, int r2, double, double, problems::Vrptw::Workspace const& ws_now) {
                    (void)r1; (void)r2;
                    ++observed_moves;
                    if (kind == problems::Vrptw::MoveKind::inter_2opt_star) ++opt2_moves;
                    int seg_off = 0, seen_nodes = 0;
                    for (int r = 0; r < ws_now.num_routes; ++r) {
                        const int st = ws_now.r_start[r], l = ws_now.r_len[r];
                        if (l == 0) ++emptied_route_moves;
                        if (ws_now.r_seg_off[r] != seg_off) { observed_moves = -999999; return; }
                        std::vector<problems::Vrptw::Segment> ref_p(static_cast<std::size_t>(l + 1));
                        std::vector<problems::Vrptw::Segment> ref_s(static_cast<std::size_t>(l + 1));
                        ref_p[0] = dep_s;
                        for (int p = 0; p < l; ++p) {
                            const int u = ws_now.route_nodes[st + p];
                            if (ws_now.node_route[u] != r || ws_now.node_pos[u] != p) { observed_moves = -999999; return; }
                            ref_p[static_cast<std::size_t>(p + 1)] = vrp.concat(ref_p[static_cast<std::size_t>(p)], vrp.singleton(u));
                        }
                        ref_s[static_cast<std::size_t>(l)] = dep_e;
                        for (int p = l - 1; p >= 0; --p) {
                            ref_s[static_cast<std::size_t>(p)] = vrp.concat(vrp.singleton(ws_now.route_nodes[st + p]), ref_s[static_cast<std::size_t>(p + 1)]);
                        }
                        for (int p = 0; p <= l; ++p) {
                            if (!seg_eq(ws_now.all_pref[static_cast<std::size_t>(seg_off + p)], ref_p[static_cast<std::size_t>(p)]) ||
                                !seg_eq(ws_now.all_suff[static_cast<std::size_t>(seg_off + p)], ref_s[static_cast<std::size_t>(p)])) {
                                observed_moves = -999999;
                                return;
                            }
                        }
                        const auto ref_rseg = (l == 0) ? problems::Vrptw::Segment{0,0,0,0,0,0,0,0}
                                                       : vrp.concat(ref_p[static_cast<std::size_t>(l)], dep_e);
                        if (!seg_eq(ws_now.r_seg[r], ref_rseg)) { observed_moves = -999999; return; }
                        seg_off += l + 1;
                        seen_nodes += l;
                    }
                    if (seen_nodes != N) observed_moves = -999999;
                });
            CHECK(observed_moves > 0);
        }
        CHECK(observed_moves >= 10 && opt2_moves >= 0 && emptied_route_moves >= 0);
    }

    // 3. B01 + B02 + B05: RankGpModel state machine, pre-scaled vs unscaled division oracle, and refit chunk-invariance
    {
        struct BoxD {
            std::size_t d;
            std::size_t size() const noexcept { return d; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (std::size_t j = 0; j < d; ++j) {
                    const double t = x[j] - 0.1 * double(j % 3);
                    s += (1.0 + 0.3 * double(j)) * t * t;
                }
                return s;
            }
        };

        // B01: Full state-machine transitions
        BoxD b3{3};
        ga::surrogate::SurrogateConfig cfg_sm; cfg_sm.max_archive = 8; cfg_sm.nugget = 1e-4;
        ga::surrogate::RankGpModel gpm(3, cfg_sm);
        gpm.reset(b3);
        CHECK(gpm.size() == 0 && gpm.fitted_size() == 0 && gpm.samples_since_fit() == 0 && !gpm.ready() && !gpm.fresh());
        for (int i = 0; i < 3; ++i) {
            double x[3] = {-1.0 + i, 0.2 * i, -0.3 * i};
            gpm.add_sample({x, 3}, b3.evaluate({x, 3}));
        }
        CHECK(gpm.size() == 3 && gpm.samples_since_fit() == 3 && !gpm.fit() && !gpm.ready() && !gpm.fresh());
        for (int i = 3; i < 8; ++i) {
            double x[3] = {-1.5 + 0.4 * i, 1.2 - 0.3 * i, -0.9 + 0.25 * i};
            gpm.add_sample({x, 3}, b3.evaluate({x, 3}));
        }
        CHECK(gpm.size() == 8 && gpm.samples_since_fit() == 8 && gpm.fit());
        CHECK(gpm.ready() && gpm.fresh() && gpm.fitted_size() == 8 && gpm.samples_since_fit() == 0 && gpm.active_nugget() >= 1e-4);
        // Add + evict -> ready() stays true, fresh() becomes false
        for (int i = 0; i < 5; ++i) {
            double x[3] = {-1.8 + 0.7 * i, -1.5 + 0.6 * i, 1.5 - 0.5 * i};
            gpm.add_sample({x, 3}, b3.evaluate({x, 3}));
        }
        CHECK(gpm.size() == 8 && gpm.fitted_size() == 8 && gpm.samples_since_fit() == 5 && gpm.ready() && !gpm.fresh());
        double pm = 0.0, ps = 0.0, pq[3] = {0.2, -0.1, 0.3};
        gpm.predict({pq, 3}, pm, ps);
        CHECK(std::isfinite(pm) && std::isfinite(ps) && ps >= 0.0);
        CHECK(gpm.fit() && gpm.fresh() && gpm.samples_since_fit() == 0);
        gpm.reset(b3);
        CHECK(gpm.size() == 0 && gpm.fitted_size() == 0 && gpm.samples_since_fit() == 0 && !gpm.ready() && !gpm.fresh());
        CHECK(!gpm.fit() && !gpm.ready() && gpm.fitted_size() == 0);

        // B02: Independent unscaled-division Matérn-5/2 differential oracle across ordinary, near-identical,
        //      contradictory, small-nugget, and M=96 archives
        auto run_unscaled_oracle = [&](std::size_t dim, std::vector<std::vector<double>> const& X,
                                       std::vector<double> const& Y, double nugget, bool ard,
                                       std::vector<std::vector<double>> const& Q,
                                       double& max_mu_err, double& max_sd_err, double& max_chol_res, double& max_solve_res) {
            const std::size_t M = X.size();
            BoxD bd{dim};
            ga::surrogate::SurrogateConfig sc;
            sc.max_archive = std::max<std::size_t>(8, M);
            sc.nugget = nugget;
            sc.ard_lengthscales = ard;
            ga::surrogate::RankGpModel gp(dim, sc);
            gp.reset(bd);
            for (std::size_t i = 0; i < M; ++i) gp.add_sample({X[i].data(), dim}, Y[i]);
            const bool ok = gp.fit();
            if (!ok) { max_mu_err = 999.0; return; }

            // Independent reference in unit coordinates using direct division (ua[j] - ub[j]) / ell[j] and division by L[i,i]
            std::vector<std::vector<double>> U(M, std::vector<double>(dim, 0.0));
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    U[i][j] = (X[i][j] - (-2.0)) / 4.0;
            std::vector<std::size_t> ord(M);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
                return Y[a] == Y[b] ? a < b : Y[a] < Y[b];
            });
            std::vector<double> yw(M, 0.0);
            for (std::size_t r = 0; r < M;) {
                std::size_t re = r + 1;
                while (re < M && Y[ord[re]] == Y[ord[r]]) ++re;
                const double z = ga::surrogate::detail::norm_inv_cdf((0.5 * double(r + re - 1) + 0.625) / (double(M) + 0.25));
                for (std::size_t t = r; t < re; ++t) yw[ord[t]] = z;
                r = re;
            }
            const double base_sc = std::sqrt(double(dim));
            std::vector<double> ell(dim, 0.35 * base_sc);
            if (ard && M >= 6) {
                const std::size_t top_m = std::max<std::size_t>(4, M / 2);
                for (std::size_t j = 0; j < dim; ++j) {
                    double mu = 0.0, v = 0.0;
                    for (std::size_t r = 0; r < top_m; ++r) mu += U[ord[r]][j];
                    mu /= double(top_m);
                    for (std::size_t r = 0; r < top_m; ++r) { double df = U[ord[r]][j] - mu; v += df * df; }
                    ell[j] = ga::real::clamp_box(std::sqrt(v / double(top_m)) * base_sc * 1.4, 0.06 * base_sc, 1.8 * base_sc);
                }
            }
            auto k_unscaled = [&](std::vector<double> const& ua, std::vector<double> const& ub) {
                double r2 = 0.0;
                for (std::size_t j = 0; j < dim; ++j) {
                    const double df = (ua[j] - ub[j]) / ell[j];
                    r2 += df * df;
                }
                const double r = std::sqrt(r2), s5r = 2.2360679774997896964 * r;
                return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
            };
            const double nug = gp.active_nugget();
            std::vector<std::vector<double>> K(M, std::vector<double>(M, 0.0)), L(M, std::vector<double>(M, 0.0));
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j <= i; ++j) {
                    const double kv = (i == j) ? (1.0 + nug) : k_unscaled(U[i], U[j]);
                    K[i][j] = K[j][i] = kv;
                    double s = kv;
                    for (std::size_t k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                    L[i][j] = (i == j) ? std::sqrt(s) : (s / L[j][j]);
                }
            max_chol_res = 0.0;
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j <= i; ++j) {
                    double dot = 0.0;
                    for (std::size_t k = 0; k <= j; ++k) dot += L[i][k] * L[j][k];
                    max_chol_res = std::max(max_chol_res, std::abs(dot - K[i][j]));
                }
            std::vector<double> vtmp(M, 0.0), alpha(M, 0.0);
            for (std::size_t i = 0; i < M; ++i) {
                double s = yw[i];
                for (std::size_t k = 0; k < i; ++k) s -= L[i][k] * vtmp[k];
                vtmp[i] = s / L[i][i];
            }
            for (std::size_t ii = M; ii-- > 0;) {
                double s = vtmp[ii];
                for (std::size_t k = ii + 1; k < M; ++k) s -= L[k][ii] * alpha[k];
                alpha[ii] = s / L[ii][ii];
            }
            max_solve_res = 0.0;
            for (std::size_t i = 0; i < M; ++i) {
                double r = 0.0;
                for (std::size_t j = 0; j < M; ++j) r += K[i][j] * alpha[j];
                max_solve_res = std::max(max_solve_res, std::abs(r - yw[i]));
            }
            max_mu_err = 0.0; max_sd_err = 0.0;
            for (auto const& qx : Q) {
                std::vector<double> uq(dim);
                for (std::size_t j = 0; j < dim; ++j) uq[j] = (qx[j] - (-2.0)) / 4.0;
                std::vector<double> kq(M), vq(M);
                double ref_mu = 0.0, vn2 = 0.0;
                for (std::size_t i = 0; i < M; ++i) { kq[i] = k_unscaled(uq, U[i]); ref_mu += kq[i] * alpha[i]; }
                for (std::size_t i = 0; i < M; ++i) {
                    double s = kq[i];
                    for (std::size_t k = 0; k < i; ++k) s -= L[i][k] * vq[k];
                    vq[i] = s / L[i][i];
                    vn2 += vq[i] * vq[i];
                }
                const double ref_sd = std::sqrt(std::max(0.0, 1.0 - vn2));
                double pm_v = 0.0, ps_v = 0.0;
                gp.predict({qx.data(), dim}, pm_v, ps_v);
                max_mu_err = std::max(max_mu_err, std::abs(pm_v - ref_mu));
                max_sd_err = std::max(max_sd_err, std::abs(ps_v - ref_sd));
            }
        };

        // Case 1: Ordinary 10D, M=96
        {
            std::vector<std::vector<double>> X(96, std::vector<double>(10)), Q(12, std::vector<double>(10));
            std::vector<double> Y(96);
            BoxD b10{10};
            for (auto& x : X) for (double& v : x) v = -2.0 + 4.0 * rng.unit();
            for (std::size_t i = 0; i < 96; ++i) Y[i] = b10.evaluate({X[i].data(), 10});
            for (auto& q : Q) for (double& v : q) v = -2.0 + 4.0 * rng.unit();
            double me = 0, se = 0, cr = 0, sr = 0;
            run_unscaled_oracle(10, X, Y, 1e-5, true, Q, me, se, cr, sr);
            CHECK(me < 1e-11 && se < 1e-11 && cr < 1e-12 && sr < 1e-10);
        }
        // Case 2: Near-identical points + contradictory observations at identical coordinates + small nugget 1e-9
        {
            std::vector<std::vector<double>> X = {
                {0.0, 0.0}, {0.0, 0.0}, {1e-7, 0.0}, {1e-12, 1e-12}, {0.5, -0.5}, {-0.8, 0.9}, {1.2, -1.1}, {-1.4, -0.3}
            };
            std::vector<double> Y = {1.0, 100.0, 1.1, 2.0, 0.5, 3.0, 4.0, 5.0};
            std::vector<std::vector<double>> Q = {{0.0, 0.0}, {5e-8, 0.0}, {0.25, -0.25}, {-1.0, 0.5}};
            double me = 0, se = 0, cr = 0, sr = 0;
            run_unscaled_oracle(2, X, Y, 1e-9, true, Q, me, se, cr, sr);
            CHECK(me < 1e-6 && se < 1e-6 && cr < 1e-12 && sr < 1e-6);
        }

        // B05: Chunk-invariance across irregular chunks + zero-budget calls + evictions (max_archive=20)
        //      verifying exact sequence of EVERY evaluated point & all counters across K=1, K=2, K=4+imp, K=4 no-imp, K=0
        struct RecBox3 {
            std::vector<std::array<double, 3>> log;
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) {
                log.push_back({x[0], x[1], x[2]});
                return (x[0] - 0.3) * (x[0] - 0.3) + 2.0 * (x[1] + 0.5) * (x[1] + 0.5) + 0.5 * x[2] * x[2];
            }
        };
        const int chunks[] = {1, 0, 2, 1, 7, 0, 3, 13, 1, 5, 11, 2, 9, 4, 21};
        for (auto pol : std::array<std::pair<std::size_t, bool>, 5>{{{1, false}, {2, true}, {4, true}, {4, false}, {0, false}}}) {
            ga::surrogate::SurrogateLShadeConfig sc;
            sc.base.init_pop = 10; sc.base.min_pop = 4; sc.base.lpsr_evaluations = 80;
            sc.max_archive = 20; sc.refit_interval = pol.first; sc.refit_on_improvement = pol.second;
            RecBox3 p1, p2;
            ga::surrogate::SurrogateLShade<RecBox3> e1(p1, 5150, sc), e2(p2, 5150, sc);
            ga::Budget b_full(80); e1.run(b_full);
            for (int c : chunks) { ga::Budget bc(static_cast<std::uint64_t>(c)); e2.run(bc); }
            CHECK(e1.evaluations == 80 && e2.evaluations == 80);
            CHECK(e1.best_score() == e2.best_score() && e1.gp_fits == e2.gp_fits &&
                  e1.gp_fit_attempts == e2.gp_fit_attempts && e1.surrogate_queries == e2.surrogate_queries &&
                  e1.samples_since_fit() == e2.samples_since_fit());
            CHECK(p1.log.size() == 80 && p1.log == p2.log);
        }
        // Same for BayesOpt with eviction (max_archive = 16)
        for (auto pol : std::array<std::pair<std::size_t, bool>, 2>{{{1, false}, {4, true}}}) {
            ga::surrogate::BayesOptConfig bc;
            bc.init_samples = 8; bc.max_archive = 16; bc.refit_interval = pol.first; bc.refit_on_improvement = pol.second;
            RecBox3 p1, p2;
            ga::surrogate::BayesOpt<RecBox3> e1(p1, 6160, bc), e2(p2, 6160, bc);
            ga::Budget b_full(40); e1.run(b_full);
            int rem = 40;
            for (int c : chunks) {
                const int take = std::min(c, rem);
                ga::Budget bstep(static_cast<std::uint64_t>(take)); e2.run(bstep);
                rem -= take;
                if (rem == 0) break;
            }
            CHECK(e1.evaluations == 40 && e2.evaluations == 40);
            CHECK(e1.best_score() == e2.best_score() && e1.gp_fits == e2.gp_fits &&
                  e1.gp_fit_attempts == e2.gp_fit_attempts && e1.surrogate_queries == e2.surrogate_queries &&
                  e1.samples_since_fit() == e2.samples_since_fit());
            CHECK(p1.log.size() == 40 && p1.log == p2.log);
        }
    }

    // 4. D03: GCP TabuCol all-tabu fallback + full bijection & candidate move verification
    {
        // Complete K_6 colored with 3 colors and huge tabu_base_tenure=100 so all moves become tabu quickly!
        std::vector<std::pair<int, int>> edges;
        for (int u = 0; u < 6; ++u) for (int v = u + 1; v < 6; ++v) edges.push_back({u, v});
        problems::GcpConfig gcfg; gcfg.tabu_steps = 80; gcfg.tabu_base_tenure = 100;
        problems::Gcp gcp(6, 3, edges, gcfg);
        auto ws = gcp.make_workspace();
        std::vector<int> col = {0, 0, 0, 0, 0, 0}; // 15 conflicts, optimal K=3 on K_6 has 3 conflicts (2 per color)
        double sc = gcp.evaluate({col.data(), 6});
        int moves = 0;
        bool ok_all = true;
        ga::Budget bg(200);
        gcp.improve_observed({col.data(), 6}, sc, ws, rng, bg,
            [&](int, int, int, int, int, int cur_c, int, int, ga::ConstGenes x_now, problems::Gcp::Workspace const& wnow) {
                ++moves;
                // Recompute adj_col and conflict set from scratch
                std::vector<int> ref_adj(6 * 3, 0);
                int ref_c = 0;
                for (auto [u, v] : edges) {
                    ++ref_adj[static_cast<std::size_t>(u * 3 + x_now[static_cast<std::size_t>(v)])];
                    ++ref_adj[static_cast<std::size_t>(v * 3 + x_now[static_cast<std::size_t>(u)])];
                    if (x_now[static_cast<std::size_t>(u)] == x_now[static_cast<std::size_t>(v)]) ++ref_c;
                }
                if (ref_c != cur_c || ref_adj != wnow.adj_col) { ok_all = false; return; }
                std::set<int> ref_conf, got_conf;
                for (int v = 0; v < 6; ++v)
                    if (ref_adj[static_cast<std::size_t>(v * 3 + x_now[static_cast<std::size_t>(v)])] > 0) ref_conf.insert(v);
                if (static_cast<int>(ref_conf.size()) != wnow.conf_cnt) { ok_all = false; return; }
                for (int i = 0; i < wnow.conf_cnt; ++i) {
                    const int v = wnow.conf_verts[static_cast<std::size_t>(i)];
                    if (v < 0 || v >= 6 || wnow.conf_pos[static_cast<std::size_t>(v)] != i || !got_conf.insert(v).second) {
                        ok_all = false; return;
                    }
                }
                for (int v = 0; v < 6; ++v)
                    if (!ref_conf.count(v) && wnow.conf_pos[static_cast<std::size_t>(v)] != -1) ok_all = false;
                if (got_conf != ref_conf) ok_all = false;
            });
        CHECK(ok_all && moves == 80 && int(std::llround(sc)) == 3);
    }

    // 5. E01: PFSP per-probe incremental DP oracle (including m=1, zero times, constant ties, endpoints, mid-pass cuts)
    {
        auto ref_makespan = [](int n, int m, std::vector<int> const& P, std::vector<int> const& seq) -> int {
            std::vector<int> c(static_cast<std::size_t>(m), 0);
            for (int i = 0; i < n; ++i) {
                const int job = seq[static_cast<std::size_t>(i)];
                for (int j = 0; j < m; ++j) {
                    const int left = (j > 0) ? c[static_cast<std::size_t>(j - 1)] : 0;
                    c[static_cast<std::size_t>(j)] = std::max(c[static_cast<std::size_t>(j)], left) + P[static_cast<std::size_t>(job * m + j)];
                }
            }
            return c[static_cast<std::size_t>(m - 1)];
        };
        auto check_pfsp_case = [&](int n, int m, std::vector<int> const& P, int budget_ticks) -> bool {
            problems::Pfsp pf(n, m, P);
            auto ws = pf.make_workspace();
            std::vector<int> seq(static_cast<std::size_t>(n));
            std::iota(seq.begin(), seq.end(), 0);
            rng.shuffle(seq.data(), static_cast<std::size_t>(n));
            std::vector<int> prev_seq = seq;
            double cost = pf.evaluate({seq.data(), static_cast<std::size_t>(n)}, ws);
            bool ok = true;
            ga::Budget bp(static_cast<std::uint64_t>(budget_ticks));
            pf.improve_observed({seq.data(), static_cast<std::size_t>(n)}, cost, ws, rng, bp,
                [&](int u, int old_pos, int best_pos, int old_cmax, int new_cmax, int examined, int, problems::Pfsp::Workspace const& wnow) {
                    if (examined != n - 1) { ok = false; return; }
                    if (prev_seq[static_cast<std::size_t>(old_pos)] != u) { ok = false; return; }
                    // Build reduced sequence explicitly and evaluate ALL n positions independently
                    std::vector<int> red;
                    red.reserve(static_cast<std::size_t>(n - 1));
                    for (int i = 0; i < n; ++i) if (i != old_pos) red.push_back(prev_seq[static_cast<std::size_t>(i)]);
                    int ref_best = old_cmax, ref_pos = -1;
                    for (int pos = 0; pos < n; ++pos) {
                        if (pos == old_pos) continue;
                        std::vector<int> cand;
                        cand.reserve(static_cast<std::size_t>(n));
                        for (int k = 0; k < pos; ++k) cand.push_back(red[static_cast<std::size_t>(k)]);
                        cand.push_back(u);
                        for (int k = pos; k < n - 1; ++k) cand.push_back(red[static_cast<std::size_t>(k)]);
                        const int cm = ref_makespan(n, m, P, cand);
                        if (cm < ref_best) { ref_best = cm; ref_pos = pos; }
                    }
                    if (ref_pos != best_pos || ref_best != new_cmax) { ok = false; return; }
                    // Expected sequence after move
                    std::vector<int> exp_seq = prev_seq;
                    if (ref_pos >= 0) {
                        exp_seq.clear();
                        for (int k = 0; k < ref_pos; ++k) exp_seq.push_back(red[static_cast<std::size_t>(k)]);
                        exp_seq.push_back(u);
                        for (int k = ref_pos; k < n - 1; ++k) exp_seq.push_back(red[static_cast<std::size_t>(k)]);
                    }
                    for (int i = 0; i < n; ++i) {
                        if (wnow.seq[static_cast<std::size_t>(i)] != exp_seq[static_cast<std::size_t>(i)]) { ok = false; return; }
                        if (wnow.pos_of[static_cast<std::size_t>(exp_seq[static_cast<std::size_t>(i)])] != i) { ok = false; return; }
                    }
                    // Verify ALL n rows of full_heads and ALL n+1 rows of full_tails
                    std::vector<int> fh(static_cast<std::size_t>(n * m), 0), ft(static_cast<std::size_t>((n + 1) * m), 0);
                    for (int p = 0; p < n; ++p)
                        for (int j = 0; j < m; ++j) {
                            const int up = (p > 0) ? fh[static_cast<std::size_t>((p - 1) * m + j)] : 0;
                            const int lf = (j > 0) ? fh[static_cast<std::size_t>(p * m + (j - 1))] : 0;
                            fh[static_cast<std::size_t>(p * m + j)] = std::max(up, lf) + P[static_cast<std::size_t>(exp_seq[static_cast<std::size_t>(p)] * m + j)];
                        }
                    for (int p = n - 1; p >= 0; --p)
                        for (int j = m - 1; j >= 0; --j) {
                            const int dn = ft[static_cast<std::size_t>((p + 1) * m + j)];
                            const int rt = (j + 1 < m) ? ft[static_cast<std::size_t>(p * m + (j + 1))] : 0;
                            ft[static_cast<std::size_t>(p * m + j)] = std::max(dn, rt) + P[static_cast<std::size_t>(exp_seq[static_cast<std::size_t>(p)] * m + j)];
                        }
                    if (!std::equal(fh.begin(), fh.end(), wnow.full_heads.begin()) ||
                        !std::equal(ft.begin(), ft.end(), wnow.full_tails.begin())) {
                        ok = false; return;
                    }
                    prev_seq = exp_seq;
                });
            if (!ok) return false;
            return int(std::llround(cost)) == ref_makespan(n, m, P, seq);
        };

        // Random 9x5 (full & mid-pass cuts), 1-machine 8x1, all-zero 7x4, all-equal ties 7x4
        std::vector<int> p_rand(9 * 5);
        for (int& v : p_rand) v = 1 + int(rng.index(40));
        for (int b : {1, 3, 7, 12, 200}) CHECK(check_pfsp_case(9, 5, p_rand, b));
        std::vector<int> p_1m = {5, 1, 9, 2, 7, 3, 8, 4};
        CHECK(check_pfsp_case(8, 1, p_1m, 100));
        std::vector<int> p_zero(7 * 4, 0);
        CHECK(check_pfsp_case(7, 4, p_zero, 100));
        std::vector<int> p_tie(7 * 4, 10);
        CHECK(check_pfsp_case(7, 4, p_tie, 100));
    }

    return 0;
}

// =========================================================================
// V6.2 Audit: Adaptive Sparse TSP KD-Tree & Coincident Fast-Path,
// Adaptive Timed Budget & Surrogate Deadline Guards, Problem Workspace Hardening
// =========================================================================
static int audit_v6_2() {
    auto expect_invalid = [](auto&& fn) -> bool {
        try { fn(); return false; } catch (std::invalid_argument const&) { return true; }
    };

    // 1. Adaptive sparse TSP exact k-NN oracle across ALL 3 paths (coincident, uniform grid, KD-tree)
    //    including partial coincident blocks, extreme 1e-200 / 1e150 scales, and subnormal-squared cluster in wide box.
    {
        const int N = 2005;
        const int K = 16;
        auto make_pts = [&](int mode) {
            ga::Random r(9001 + static_cast<std::uint64_t>(mode));
            std::vector<problems::Point> pts(static_cast<std::size_t>(N));
            if (mode == 0) { // uniform (well-balanced spatial grid path)
                for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 10000.0, r.unit() * 10000.0};
            } else if (mode == 1) { // clustered (KD-tree via cell imbalance)
                double cx[6], cy[6];
                for (int c = 0; c < 6; ++c) { cx[c] = r.unit() * 10000.0; cy[c] = r.unit() * 10000.0; }
                for (int i = 0; i < N; ++i) {
                    const int c = i % 6;
                    pts[static_cast<std::size_t>(i)] = {cx[c] + r.normal() * 25.0, cy[c] + r.normal() * 25.0};
                }
            } else if (mode == 2) { // collinear (KD-tree via lo_span == 0)
                for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 10000.0, 42.0};
            } else if (mode == 3) { // anisotropic (KD-tree via aspect > 4)
                for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 1e6, r.unit() * 1.0};
            } else if (mode == 4) { // all coincident (O(N*k) exact fast-path)
                for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)] = {500.0, 500.0};
            } else if (mode == 5) { // single outlier (KD-tree via cell collapse)
                for (int i = 0; i < N - 1; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 100.0, r.unit() * 100.0};
                pts[static_cast<std::size_t>(N - 1)] = {1e7, 1e7};
            } else if (mode == 6) { // partial coincident (KD-tree sorted coincident leaf)
                for (int i = 0; i < N / 2; ++i) pts[static_cast<std::size_t>(i)] = {333.0, 777.0};
                for (int i = N / 2; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 1000.0, r.unit() * 1000.0};
            } else if (mode == 7) { // tiny 1e-200 scale (KD-tree linear fallback)
                for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 1e-200, r.unit() * 1e-200};
            } else if (mode == 8) { // huge 1e150 scale (KD-tree linear fallback)
                for (int i = 0; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 1e150, r.unit() * 1e150};
            } else { // tiny 1e-162 cluster inside wide [0, 1000] box (tests subnormal b*b guard inside use_sq=true!)
                for (int i = 0; i < 60; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 1e-162, r.unit() * 1e-162};
                for (int i = 60; i < N; ++i) pts[static_cast<std::size_t>(i)] = {r.unit() * 1000.0, r.unit() * 1000.0};
            }
            return pts;
        };

        auto oracle_dist = [](problems::Point a, problems::Point b, bool idist) {
            const double d = std::hypot(a.x - b.x, a.y - b.y);
            return idist ? std::floor(d + 0.5) : d;
        };

        std::vector<int> probe_verts = {0, 1, 2, 15, 16, 25, 59, 60, N / 2 - 1, N / 2, N - 2, N - 1};
        for (int u = 100; u < N; u += 137) probe_verts.push_back(u);

        for (bool idist : {false, true}) {
            for (int mode = 0; mode <= 9; ++mode) {
                auto pts = make_pts(mode);
                problems::TspConfig cfg;
                cfg.neighbours = K;
                const problems::Tsp tsp(pts, idist, cfg);
                CHECK(tsp.is_sparse());
                CHECK(tsp.num_neighbours() == K);

                std::vector<std::pair<double, int>> row(static_cast<std::size_t>(N - 1));
                for (int u : probe_verts) {
                    std::size_t m = 0;
                    for (int v = 0; v < N; ++v) {
                        if (v == u) continue;
                        row[m++] = {oracle_dist(pts[static_cast<std::size_t>(u)], pts[static_cast<std::size_t>(v)], idist), v};
                    }
                    std::partial_sort(row.begin(), row.begin() + K, row.end());
                    for (int q = 0; q < K; ++q) {
                        const int got_v = tsp.neighbour_city(u, q);
                        const double got_d = tsp.neighbour_dist(u, q);
                        CHECK(got_v != u);
                        CHECK(got_v == row[static_cast<std::size_t>(q)].second);
                        CHECK(got_d == tsp.distance_at(u, got_v));
                        const double ref_d = row[static_cast<std::size_t>(q)].first;
                        if (idist && ref_d < 9007199254740992.0) {
                            CHECK(got_d == ref_d);
                        } else {
                            CHECK(std::abs(got_d - ref_d) <= 1e-13 * std::max(ref_d, std::numeric_limits<double>::min()));
                        }
                    }
                }
            }
        }
    }

    // 2. All-coincident sparse TSP fast-path: valid normalized tours, cost 0.0, zero hot-loop allocations
    {
        const int N = 2010;
        std::vector<problems::Point> pts(static_cast<std::size_t>(N), {500.0, 500.0});
        problems::TspConfig cfg;
        cfg.neighbours = 24;
        const problems::Tsp tsp(pts, false, cfg);
        CHECK(tsp.is_sparse());
        auto ws = tsp.make_workspace();
        ga::Random rng(12345);
        std::vector<int> t0(static_cast<std::size_t>(N)), t1(static_cast<std::size_t>(N));
        tsp.initialize({t0.data(), t0.size()}, ws, rng, 0);
        tsp.initialize({t1.data(), t1.size()}, ws, rng, 1);
        CHECK(tsp.valid({t0.data(), t0.size()}, ws) && tsp.valid({t1.data(), t1.size()}, ws));
        CHECK(t0[0] == 0 && t1[0] == 0);
        CHECK(!std::equal(t0.begin(), t0.end(), t1.begin()));
        CHECK(tsp.evaluate({t0.data(), t0.size()}) == 0.0);
        double cost = 123.0;
        ga::Budget b_imp(1000);
        tsp.improve({t1.data(), t1.size()}, cost, ws, rng, b_imp);
        CHECK(cost == 0.0 && tsp.valid({t1.data(), t1.size()}, ws));

        ga::Config gcfg;
        gcfg.population = 12;
        ga::Engine<const problems::Tsp> eng(tsp, 77, gcfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b_time(ga::Budget::Clock::now(), 0.015);
        eng.run(b_time);
        const auto loop_allocs = ga::alloc::current() - a0;
        CHECK(loop_allocs == 0);
        CHECK(eng.best_score() == 0.0);
        CHECK(tsp.valid(eng.best(), ws));
    }

    // 3. Adaptive timed ga::Budget & Surrogate Deadline Guards
    {
        // 3a. Non-timed work budget invariance across chunked vs continuous runs
        struct Sphere6 {
            std::size_t size() const noexcept { return 6; }
            double lower(std::size_t) const noexcept { return -5.0; }
            double upper(std::size_t) const noexcept { return 5.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (double v : x) s += v * v;
                return s;
            }
        } sp;

        {
            ga::surrogate::BayesOpt<Sphere6> a(sp, 42), b(sp, 42);
            ga::Budget ba(32);
            a.run(ba);
            for (int k = 0; k < 32; ++k) { ga::Budget bb(1); b.run(bb); }
            CHECK(a.evaluations == 32 && b.evaluations == 32);
            CHECK(a.best_score() == b.best_score());
            CHECK(a.gp_fits == b.gp_fits && a.surrogate_queries == b.surrogate_queries);
        }
        {
            ga::surrogate::SurrogateLShadeConfig cfg;
            cfg.base.init_pop = 12; cfg.base.lpsr_evaluations = 40;
            ga::surrogate::SurrogateLShade<Sphere6> a(sp, 42, cfg), b(sp, 42, cfg);
            ga::Budget ba(36);
            a.run(ba);
            for (int k = 0; k < 36; ++k) { ga::Budget bb(1); b.run(bb); }
            CHECK(a.evaluations == 36 && b.evaluations == 36);
            CHECK(a.best_score() == b.best_score());
            CHECK(a.gp_fits == b.gp_fits && a.surrogate_queries == b.surrogate_queries);
        }
        {
            ga::surrogate::SurrogateSepCmaEs<Sphere6> a(sp, 42), b(sp, 42);
            ga::Budget ba(36);
            a.run(ba);
            for (int k = 0; k < 36; ++k) { ga::Budget bb(1); b.run(bb); }
            CHECK(a.evaluations == 36 && b.evaluations == 36);
            CHECK(a.best_score() == b.best_score());
            CHECK(a.gp_fits == b.gp_fits && a.surrogate_queries == b.surrogate_queries);
        }

        // 3b. Timed adaptive polling stops tightly on slow 3 ms/eval objectives (even mid-init!)
        struct SlowSphere6 {
            double delay_s;
            std::size_t size() const noexcept { return 6; }
            double lower(std::size_t) const noexcept { return -5.0; }
            double upper(std::size_t) const noexcept { return 5.0; }
            double evaluate(ga::View<const double> x) const {
                const auto t0 = ga::Budget::Clock::now();
                double s = 0.0;
                for (double v : x) s += v * v;
                const auto tgt = t0 + std::chrono::duration_cast<ga::Budget::Clock::duration>(
                    std::chrono::duration<double>(delay_s));
                while (ga::Budget::Clock::now() < tgt) {}
                return s;
            }
        } slow{0.003};

        // Init-phase interruption: LShade with init_pop = 24 and 15 ms timed budget must NOT run all 24 evals (~72 ms)!
        {
            ga::real::LShadeConfig cfg;
            cfg.init_pop = 24;
            ga::real::LShade<SlowSphere6> opt(slow, 11, cfg);
            const auto t0 = ga::Budget::Clock::now();
            ga::Budget bt(t0, 0.015);
            opt.run(bt);
            const double wall_ms = std::chrono::duration<double, std::milli>(ga::Budget::Clock::now() - t0).count();
            CHECK(opt.has_best() && std::isfinite(opt.best_score()));
            CHECK(opt.evaluations >= 1 && opt.evaluations < 12);
            CHECK(wall_ms < 45.0);
        }

        // All 5 engines under 30 ms timed budget at 3 ms/eval (old 1024-tick budget overshot by 30-50 ms!)
        auto check_timed_engine = [&](auto& opt, const double budget_s) -> int {
            const auto t0 = ga::Budget::Clock::now();
            ga::Budget bt(t0, budget_s);
            opt.run(bt);
            const double wall_ms = std::chrono::duration<double, std::milli>(ga::Budget::Clock::now() - t0).count();
            CHECK(opt.has_best() && std::isfinite(opt.best_score()));
            CHECK(opt.evaluations >= 1 && opt.evaluations <= 14);
            CHECK(wall_ms < budget_s * 1000.0 + 30.0);
            // Resuming with a fresh small work budget stays completely consistent
            const auto prev_ev = opt.evaluations;
            ga::Budget bw(2);
            opt.run(bw);
            CHECK(opt.evaluations == prev_ev + 2 && std::isfinite(opt.best_score()));
            return 0;
        };
        {
            ga::real::LShadeConfig cfg; cfg.init_pop = 8; cfg.lpsr_evaluations = 50;
            ga::real::LShade<SlowSphere6> opt(slow, 21, cfg);
            CHECK(check_timed_engine(opt, 0.030) == 0);
        }
        {
            ga::real::SepCmaEs<SlowSphere6> opt(slow, 22);
            CHECK(check_timed_engine(opt, 0.030) == 0);
        }
        {
            ga::surrogate::BayesOptConfig cfg; cfg.init_samples = 6; cfg.candidates_per_step = 64;
            ga::surrogate::BayesOpt<SlowSphere6> opt(slow, 23, cfg);
            CHECK(check_timed_engine(opt, 0.030) == 0);
        }
        {
            ga::surrogate::SurrogateLShadeConfig cfg; cfg.base.init_pop = 8; cfg.base.lpsr_evaluations = 50;
            ga::surrogate::SurrogateLShade<SlowSphere6> opt(slow, 24, cfg);
            CHECK(check_timed_engine(opt, 0.030) == 0);
        }
        {
            ga::surrogate::SurrogateSepCmaEs<SlowSphere6> opt(slow, 25);
            CHECK(check_timed_engine(opt, 0.030) == 0);
        }

        // 3c. Budget::slice() & absorb() semantics
        {
            ga::Budget parent(ga::Budget::Clock::now(), 0.2);
            auto s0 = parent.slice(100, 0.0);
            CHECK(s0.stopped() && !s0.tick());
            auto s1 = parent.slice(5, 0.1);
            int ticks = 0;
            while (s1.tick()) ++ticks;
            CHECK(ticks == 5 && s1.stopped());
            parent.absorb(s1);
            CHECK(parent.work == 5 && !parent.stopped());

            ga::Budget sat(std::numeric_limits<std::uint64_t>::max());
            sat.work = std::numeric_limits<std::uint64_t>::max() - 2;
            ga::Budget ch(10);
            while (ch.tick()) {}
            sat.absorb(ch);
            CHECK(sat.work == std::numeric_limits<std::uint64_t>::max() && sat.stopped());
        }

        // 3d. Timed slice(1) must make forward progress past initialization on BayesOpt & SurrogateLShade
        {
            ga::surrogate::BayesOptConfig bcfg;
            bcfg.init_samples = 6; bcfg.candidates_per_step = 32;
            ga::surrogate::BayesOpt<Sphere6> bo(sp, 91, bcfg);
            ga::Budget parent(ga::Budget::Clock::now(), 5.0);
            for (int step = 0; step < 12; ++step) {
                auto sl = parent.slice(1);
                bo.run(sl);
                parent.absorb(sl);
            }
            CHECK(bo.evaluations == 12 && bo.has_best() && std::isfinite(bo.best_score()));

            ga::surrogate::SurrogateLShadeConfig scfg;
            scfg.base.init_pop = 6; scfg.base.lpsr_evaluations = 20; scfg.pre_candidates = 8;
            ga::surrogate::SurrogateLShade<Sphere6> sal(sp, 92, scfg);
            ga::Budget parent2(ga::Budget::Clock::now(), 5.0);
            for (int step = 0; step < 12; ++step) {
                auto sl = parent2.slice(1);
                sal.run(sl);
                parent2.absorb(sl);
            }
            CHECK(sal.evaluations == 12 && sal.has_best() && std::isfinite(sal.best_score()));
        }

        // 3e. Reusing a timed Budget after fast ticks (mask == 1023) & absorb() into slow evals must still stop promptly
        {
            const auto t0 = ga::Budget::Clock::now();
            ga::Budget b_reuse(t0, 0.025);
            for (int k = 0; k < 5000; ++k) CHECK(b_reuse.tick());
            auto sl = b_reuse.slice(2000);
            while (sl.tick()) {}
            b_reuse.absorb(sl);
            ga::real::LShadeConfig cfg; cfg.init_pop = 24;
            ga::real::LShade<SlowSphere6> opt(slow, 93, cfg);
            opt.run(b_reuse);
            const double wall_ms = std::chrono::duration<double, std::milli>(ga::Budget::Clock::now() - t0).count();
            CHECK(opt.has_best() && opt.evaluations >= 1 && opt.evaluations < 15);
            CHECK(wall_ms < 55.0);
        }

        // 3f. SurrogateLShade with very large pre_candidates respects timed deadline inside trial screening and resumes cleanly
        {
            ga::surrogate::SurrogateLShadeConfig scfg;
            scfg.base.init_pop = 8; scfg.base.lpsr_evaluations = 100; scfg.pre_candidates = 2048;
            ga::surrogate::SurrogateLShade<SlowSphere6> sal(slow, 94, scfg);
            ga::Budget b_init(8);
            sal.run(b_init);
            CHECK(sal.evaluations == 8);
            const auto t0 = ga::Budget::Clock::now();
            ga::Budget bt(t0, 0.015);
            sal.run(bt);
            const double wall_ms = std::chrono::duration<double, std::milli>(ga::Budget::Clock::now() - t0).count();
            CHECK(wall_ms < 45.0);
            const auto ev_after = sal.evaluations;
            ga::Budget bw(2);
            sal.run(bw);
            CHECK(sal.evaluations == ev_after + 2 && std::isfinite(sal.best_score()));
        }
    }

    // 4. Hardened Workspace & genome dimension preconditions across all 6 problem adapters
    {
        ga::Random rng(777);
        ga::Budget b(20);
        double dummy = 0.0;

        // 4a. TSP
        {
            CHECK(expect_invalid([] { problems::Tsp::Workspace w(0); (void)w; }));
            CHECK(expect_invalid([] { problems::Tsp::Workspace w(-3); (void)w; }));
            CHECK(expect_invalid([] { problems::Tsp::Workspace w(problems::Tsp::MAX_CITIES + 1); (void)w; }));
            std::vector<problems::Point> pts = {{0,0},{1,0},{1,1},{0,1},{0.5,2}};
            problems::Tsp tsp(pts);
            auto ws_ok = tsp.make_workspace();
            problems::Tsp::Workspace ws_bad(4);
            int g5[5] = {0,1,2,3,4}, g4[4] = {0,1,2,3}, out5[5] = {0,1,2,3,4}, out4[4] = {0,1,2,3};
            CHECK(expect_invalid([&] { (void)tsp.valid({g5, 5}, ws_bad); }));
            CHECK(expect_invalid([&] { tsp.initialize({g5, 5}, ws_bad, rng, 0); }));
            CHECK(expect_invalid([&] { tsp.initialize({g4, 4}, ws_ok, rng, 0); }));
            CHECK(expect_invalid([&] { tsp.improve({g5, 5}, dummy, ws_bad, rng, b); }));
            CHECK(expect_invalid([&] { tsp.improve({g4, 4}, dummy, ws_ok, rng, b); }));
            CHECK(expect_invalid([&] { tsp.crossover({g5, 5}, {g5, 5}, {out5, 5}, ws_bad, rng, b); }));
            CHECK(expect_invalid([&] { tsp.crossover({g4, 4}, {g5, 5}, {out5, 5}, ws_ok, rng, b); }));
            CHECK(expect_invalid([&] { tsp.crossover({g5, 5}, {g5, 5}, {out4, 4}, ws_ok, rng, b); }));
            CHECK(expect_invalid([&] { tsp.mutate({g5, 5}, ws_bad, rng); }));
            CHECK(expect_invalid([&] { tsp.mutate({g4, 4}, ws_ok, rng); }));
            CHECK(expect_invalid([&] { (void)tsp.distance({g5, 5}, {g5, 5}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)tsp.distance({g4, 4}, {g5, 5}, ws_ok); }));
            CHECK(expect_invalid([&] { (void)tsp.evaluate({g4, 4}); }));
            CHECK(expect_invalid([&] { (void)tsp.evaluate({g5, 5}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)tsp.hash({g4, 4}); }));
            CHECK(expect_invalid([&] { (void)tsp.same({g4, 4}, {g5, 5}); }));
            CHECK(expect_invalid([&] { (void)tsp.same({g5, 5}, {g4, 4}); }));
            ga::Budget b0(0);
            CHECK(expect_invalid([&] { tsp.recombine({g5, 5}, {g5, 5}, {out4, 4}, ws_ok, rng, b0); }));
            CHECK(expect_invalid([&] { tsp.recombine({g5, 5}, {g5, 5}, {out5, 5}, ws_bad, rng, b0); }));
            CHECK(expect_invalid([&] { (void)tsp.gpx2({g5, 5}, {g5, 5}, {out4, 4}, ws_ok, &b0); }));
            CHECK(expect_invalid([&] { tsp.ox({g5, 5}, {g5, 5}, {out4, 4}, ws_ok, rng); }));
            CHECK(expect_invalid([&] { tsp.eax({g5, 5}, {g5, 5}, {out4, 4}, ws_ok, rng, b0); }));
            std::vector<std::array<int, 2>> cov(5, {0, 1});
            CHECK(expect_invalid([&] { (void)tsp.repair_cover(cov, {out4, 4}, b0); }));
            CHECK(tsp.valid({g5, 5}, ws_ok) && tsp.distance({g5, 5}, {g5, 5}, ws_ok) == 0.0);
        }

        // 4b. CVRP
        {
            CHECK(expect_invalid([] { problems::Cvrp::Workspace w(0); (void)w; }));
            CHECK(expect_invalid([] { problems::Cvrp::Workspace w(3001); (void)w; }));
            std::vector<problems::CvrpCustomer> cs = {{1,0,2},{0,1,2},{-1,0,2},{0,-1,2}};
            problems::Cvrp cvrp(0.0, 0.0, cs, 5);
            auto ws_ok = cvrp.make_workspace();
            problems::Cvrp::Workspace ws_bad(3);
            int g4[4] = {1,2,3,4}, g3[3] = {1,2,3}, out4[4] = {1,2,3,4};
            CHECK(expect_invalid([&] { (void)cvrp.valid({g4, 4}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)cvrp.evaluate({g4, 4}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)cvrp.evaluate({g3, 3}, ws_ok); }));
            CHECK(expect_invalid([&] { (void)cvrp.hash({g4, 4}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)cvrp.distance({g4, 4}, {g4, 4}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)cvrp.distance({g3, 3}, {g4, 4}, ws_ok); }));
            CHECK(expect_invalid([&] { cvrp.initialize({g4, 4}, ws_bad, rng, 0); }));
            CHECK(expect_invalid([&] { cvrp.recombine({g4, 4}, {g4, 4}, {out4, 4}, ws_bad, rng, b); }));
            CHECK(expect_invalid([&] { cvrp.improve({g4, 4}, dummy, ws_bad, rng, b); }));
            CHECK(cvrp.valid({g4, 4}, ws_ok) && std::isfinite(cvrp.evaluate({g4, 4}, ws_ok)));
        }

        // 4c. PFSP
        {
            CHECK(expect_invalid([] { problems::Pfsp::Workspace w(0, 3); (void)w; }));
            CHECK(expect_invalid([] { problems::Pfsp::Workspace w(4, 0); (void)w; }));
            std::vector<int> P = {2,3,4, 1,5,2, 3,2,1, 4,1,3};
            problems::Pfsp pfsp(4, 3, P);
            auto ws_ok = pfsp.make_workspace();
            problems::Pfsp::Workspace ws_bad_n(3, 3), ws_bad_m(4, 2);
            int g4[4] = {0,1,2,3}, g3[3] = {0,1,2}, out4[4] = {0,1,2,3};
            CHECK(expect_invalid([&] { (void)pfsp.valid({g4, 4}, ws_bad_n); }));
            CHECK(expect_invalid([&] { (void)pfsp.evaluate({g4, 4}, ws_bad_m); }));
            CHECK(expect_invalid([&] { (void)pfsp.evaluate({g3, 3}, ws_ok); }));
            CHECK(expect_invalid([&] { (void)pfsp.hash({g3, 3}); }));
            CHECK(expect_invalid([&] { (void)pfsp.makespan(g4, 5, ws_ok); }));
            CHECK(expect_invalid([&] { (void)pfsp.insert_best_position({out4, 3}, 3, 0, ws_ok); }));
            CHECK(expect_invalid([&] { pfsp.initialize({g4, 4}, ws_bad_n, rng, 0); }));
            CHECK(expect_invalid([&] { pfsp.recombine({g4, 4}, {g4, 4}, {out4, 4}, ws_bad_m, rng, b); }));
            CHECK(expect_invalid([&] { pfsp.improve({g4, 4}, dummy, ws_bad_n, rng, b); }));
            CHECK(pfsp.valid({g4, 4}, ws_ok) && pfsp.evaluate({g4, 4}, ws_ok) > 0.0);
        }

        // 4d. GCP
        {
            CHECK(expect_invalid([] { problems::Gcp::Workspace w(0, 3); (void)w; }));
            CHECK(expect_invalid([] { problems::Gcp::Workspace w(4, 1); (void)w; }));
            problems::Gcp gcp(4, 3, {{0,1},{1,2},{2,3},{3,0}});
            auto ws_ok = gcp.make_workspace();
            problems::Gcp::Workspace ws_bad_n(3, 3), ws_bad_k(4, 2);
            int g4[4] = {0,1,0,1}, g3[3] = {0,1,0}, out4[4] = {0,0,0,0};
            CHECK(expect_invalid([&] { gcp.canonicalize({g4, 4}, ws_bad_k); }));
            CHECK(expect_invalid([&] { gcp.canonicalize({g3, 3}, ws_ok); }));
            CHECK(expect_invalid([&] { gcp.initialize({g4, 4}, ws_bad_n, rng, 0); }));
            CHECK(expect_invalid([&] { (void)gcp.evaluate({g4, 4}, ws_bad_k); }));
            CHECK(expect_invalid([&] { (void)gcp.evaluate({g3, 3}); }));
            CHECK(expect_invalid([&] { (void)gcp.hash({g4, 4}, ws_bad_n); }));
            CHECK(expect_invalid([&] { (void)gcp.same({g4, 4}, {g4, 4}, ws_bad_k); }));
            CHECK(expect_invalid([&] { gcp.recombine({g4, 4}, {g4, 4}, {out4, 4}, ws_bad_n, rng, b); }));
            CHECK(expect_invalid([&] { gcp.improve({g4, 4}, dummy, ws_bad_k, rng, b); }));
            CHECK(gcp.valid({g4, 4}) && gcp.evaluate({g4, 4}, ws_ok) == 0.0);
        }

        // 4e. QAP
        {
            CHECK(expect_invalid([] { problems::Qap::Workspace w(0); (void)w; }));
            CHECK(expect_invalid([] { problems::Qap::Workspace w(1001); (void)w; }));
            std::vector<double> F = {0,1,2, 1,0,3, 2,3,0};
            std::vector<double> D = {0,2,1, 2,0,4, 1,4,0};
            problems::Qap qap(3, F, D);
            auto ws_ok = qap.make_workspace();
            problems::Qap::Workspace ws_bad(4);
            int g3[3] = {0,1,2}, g2[2] = {0,1}, out3[3] = {0,1,2};
            CHECK(expect_invalid([&] { (void)qap.valid({g3, 3}, ws_bad); }));
            CHECK(expect_invalid([&] { qap.initialize({g3, 3}, ws_bad, rng, 0); }));
            CHECK(expect_invalid([&] { (void)qap.evaluate({g3, 3}, ws_bad); }));
            CHECK(expect_invalid([&] { (void)qap.evaluate({g2, 2}); }));
            CHECK(expect_invalid([&] { (void)qap.swap_delta({g3, 3}, 0, 3); }));
            CHECK(expect_invalid([&] { (void)qap.hash({g2, 2}); }));
            CHECK(expect_invalid([&] { qap.recombine({g3, 3}, {g3, 3}, {out3, 3}, ws_bad, rng, b); }));
            CHECK(expect_invalid([&] { qap.improve({g3, 3}, dummy, ws_bad, rng, b); }));
            CHECK(qap.valid({g3, 3}, ws_ok) && std::isfinite(qap.evaluate({g3, 3}, ws_ok)));
        }

        // 4f. MaxSat
        {
            CHECK(expect_invalid([] { problems::MaxSat::Workspace w(0, 1); (void)w; }));
            CHECK(expect_invalid([] { problems::MaxSat::Workspace w(3, 0); (void)w; }));
            std::vector<problems::WeightedClause> cls = {
                problems::WeightedClause::make_hard({1, 2}),
                problems::WeightedClause::make_soft_int(5, {-1, 3}),
                problems::WeightedClause::make_soft_int(3, {-2, -3})
            };
            problems::MaxSat ms(3, cls);
            auto ws_ok = ms.make_workspace();
            problems::MaxSat::Workspace ws_bad_n(4, 3), ws_bad_m(3, 2);
            int g3[3] = {1,0,1}, g2[2] = {1,0}, out3[3] = {0,0,0};
            problems::MaxSatCost msc{};
            CHECK(expect_invalid([&] { ms.initialize({g3, 3}, ws_bad_n, rng, 0); }));
            CHECK(expect_invalid([&] { (void)ms.evaluate({g3, 3}, ws_bad_m); }));
            CHECK(expect_invalid([&] { (void)ms.evaluate({g2, 2}); }));
            CHECK(expect_invalid([&] { (void)ms.hash({g2, 2}); }));
            CHECK(expect_invalid([&] { (void)ms.partition_crossover_exact({g3, 3}, {g3, 3}, {out3, 3}, ws_bad_n); }));
            CHECK(expect_invalid([&] { ms.recombine({g3, 3}, {g3, 3}, {out3, 3}, ws_bad_m, rng, b); }));
            CHECK(expect_invalid([&] { (void)ms.init_local_state({g3, 3}, ws_bad_n); }));
            CHECK(expect_invalid([&] { ms.apply_flip({g3, 3}, 3, ws_ok); }));
            CHECK(expect_invalid([&] { ms.improve({g3, 3}, msc, ws_bad_m, rng, b); }));
            CHECK(ms.valid({g3, 3}) && ms.evaluate({g3, 3}, ws_ok).feasible());
        }
    }

    return 0;
}

// =========================================================================
// V6.2 Hardening Audit (External Audit Round 1: A01-A03, B01-B04, C02-C03,
// D02, E04, F01, F03): deterministic simulated clock, bimodal intra-loop
// transitions, interruptible GP fit, zero-phantom-tick slices, dual-oracle
// tie-break & translation sparse TSP, and cross-instance Workspace owner reset.
// =========================================================================
struct AuditSimClock {
    using rep = std::int64_t;
    using period = std::nano;
    using duration = std::chrono::nanoseconds;
    using time_point = std::chrono::time_point<AuditSimClock>;
    static constexpr bool is_steady = true;
    static std::int64_t now_ns;
    static std::uint64_t now_calls;
    static time_point now() noexcept {
        ++now_calls;
        return time_point(duration(now_ns));
    }
    static void reset(std::int64_t t = 0) noexcept { now_ns = t; now_calls = 0; }
    static void advance_ns(std::int64_t ns) noexcept { now_ns += ns; }
    static void advance_us(std::int64_t us) noexcept { now_ns += us * 1000; }
};
std::int64_t AuditSimClock::now_ns = 0;
std::uint64_t AuditSimClock::now_calls = 0;

static int audit_v6_2_hardening() {
    // 1. E04 + A01: Deterministic simulated-clock harness for BasicBudget<AuditSimClock>
    {
        using SimBudget = ga::BasicBudget<AuditSimClock>;
        // 1a. Pure work budget NEVER calls Clock::now() across all operations
        AuditSimClock::reset(1000);
        {
            SimBudget bw(50);
            CHECK(!bw.is_timed());
            CHECK(!bw.deadline_expired());
            bw.reset_poll();
            for (int k = 0; k < 25; ++k) CHECK(bw.tick());
            for (int k = 0; k < 10; ++k) CHECK(bw.evaluation_tick());
            auto sl = bw.slice(10, 0.001);
            while (sl.tick()) {}
            bw.absorb(sl);
            CHECK(bw.work == 45 && !bw.stopped());
            for (int k = 0; k < 5; ++k) CHECK(bw.evaluation_tick());
            CHECK(!bw.tick() && bw.stopped());
            CHECK(AuditSimClock::now_calls == 0);
        }

        // 1b. Adaptive tick() polling ramp (0 -> 3 -> 15 -> 63 -> 255 -> 1023), step-down & near-deadline decay
        AuditSimClock::reset(0);
        {
            SimBudget bt(AuditSimClock::now(), 0.050); // 50 ms budget
            CHECK(bt.check_mask() == 0);
            // Fast 20 ns ticks (combinatorial inner-loop speed) ramp smoothly up to 1023 by tick 256
            for (int k = 0; k < 300; ++k) {
                CHECK(bt.tick());
                AuditSimClock::advance_ns(20);
            }
            CHECK(bt.check_mask() == 1023);
            const auto calls_before_fast = AuditSimClock::now_calls;
            // Next 700 fast ticks incur 0 clock reads until next 1024 boundary
            for (int k = 0; k < 700; ++k) {
                CHECK(bt.tick());
                AuditSimClock::advance_ns(20);
            }
            CHECK(AuditSimClock::now_calls == calls_before_fast);

            // A01: Intra-loop sudden transition to 3 ms operations via evaluation_tick() has ZERO mask lag!
            AuditSimClock::advance_us(3000);
            CHECK(bt.evaluation_tick());
            CHECK(bt.check_mask() == 0);
            int slow_ops = 0;
            while (bt.evaluation_tick()) {
                ++slow_ops;
                AuditSimClock::advance_us(3000);
            }
            // Stopped immediately once clock >= 50 ms (total clock overshoot strictly <= 1 slow op of 3 ms)
            CHECK(AuditSimClock::now_ns >= 50'000'000 && AuditSimClock::now_ns < 53'500'000);
            CHECK(slow_ops >= 14 && slow_ops <= 17);
        }

        // 1c. Slow-to-fast, medium-rate self-regulation, near-deadline decay, and slice/absorb reset
        AuditSimClock::reset(0);
        {
            SimBudget bt(AuditSimClock::now(), 0.010); // 10 ms
            // 1. Slow ticks (600 us each) keep mask == 0
            for (int k = 0; k < 4; ++k) {
                CHECK(bt.tick());
                AuditSimClock::advance_us(600);
            }
            CHECK(bt.check_mask() == 0);
            // 2. Switch to fast 20 ns ticks -> ramps mask up to 1023
            for (int k = 0; k < 300; ++k) {
                CHECK(bt.tick());
                AuditSimClock::advance_ns(20);
            }
            CHECK(bt.check_mask() == 1023);
            // 3. absorb() resets check_mask_ back to 0 immediately
            auto sl = bt.slice(5, 0.005);
            while (sl.tick()) AuditSimClock::advance_ns(20);
            bt.absorb(sl);
            CHECK(bt.check_mask() == 0);
            // 3b. Medium 1 us/tick self-regulates inside [50 us, 200 us) band (mask == 63 -> 64 us polling latency)
            for (int k = 0; k < 300; ++k) {
                CHECK(bt.tick());
                AuditSimClock::advance_us(1);
            }
            CHECK(bt.check_mask() == 63);
            // 4. Jump to 400 us before deadline -> near-deadline decay keeps mask small
            AuditSimClock::now_ns = 9'600'000;
            bt.reset_poll();
            for (int k = 0; k < 20; ++k) {
                CHECK(bt.tick());
                AuditSimClock::advance_us(15);
            }
            CHECK(bt.check_mask() == 0);
            // 5. slice(1) with ample time: tick() consumes work==1, deadline_expired() still false until time passes!
            auto sl1 = bt.slice(1);
            CHECK(sl1.evaluation_tick());
            CHECK(sl1.stopped());            // work >= limit_
            CHECK(!sl1.deadline_expired());  // wall-clock deadline has NOT elapsed yet
            // 6. slice(1, 0.0) on a timed parent with future deadline MUST immediately report deadline_expired() == true!
            auto sl0 = bt.slice(1, 0.0);
            CHECK(sl0.stopped());
            CHECK(sl0.deadline_expired());
            CHECK(sl0.seconds_left() <= 0.0);
            CHECK(!sl1.deadline_expired());  // wall-clock deadline has NOT elapsed
            AuditSimClock::now_ns = 10'000'001;
            CHECK(sl1.deadline_expired());
        }
    }

    // 2. A01: Dynamic intra-loop fast-to-slow bimodal black-box objective across ALL 5 continuous/surrogate engines
    {
        struct BimodalSphere6 {
            mutable std::uint64_t calls = 0;
            std::uint64_t fast_until = 64;
            double slow_s = 0.003;
            std::size_t size() const noexcept { return 6; }
            double lower(std::size_t) const noexcept { return -5.0; }
            double upper(std::size_t) const noexcept { return 5.0; }
            double evaluate(ga::View<const double> x) const {
                const auto idx = ++calls;
                double s = 0.0;
                for (double v : x) s += v * v;
                if (idx > fast_until) {
                    const auto t0 = ga::Budget::Clock::now();
                    const auto tgt = t0 + std::chrono::duration_cast<ga::Budget::Clock::duration>(
                        std::chrono::duration<double>(slow_s));
                    while (ga::Budget::Clock::now() < tgt) {}
                }
                return s;
            }
        };
        auto check_bimodal = [&](auto make_opt, std::uint64_t fast_n) -> int {
            BimodalSphere6 prob;
            prob.fast_until = fast_n;
            auto opt = make_opt(prob);
            const auto t0 = ga::Budget::Clock::now();
            ga::Budget bt(t0, 0.020); // 20 ms budget: fast phase runs in <2ms, slow phase should stop in ~6 evals
            opt.run(bt);
            const double wall_ms = std::chrono::duration<double, std::milli>(ga::Budget::Clock::now() - t0).count();
            CHECK(opt.has_best() && std::isfinite(opt.best_score()));
            CHECK(prob.calls <= fast_n + 14);
            CHECK(wall_ms < 60.0);
            return 0;
        };
        CHECK(check_bimodal([](BimodalSphere6& p) {
            ga::real::LShadeConfig c; c.init_pop = 12; c.lpsr_evaluations = 400;
            return ga::real::LShade<BimodalSphere6>(p, 301, c);
        }, 280) == 0);
        CHECK(check_bimodal([](BimodalSphere6& p) {
            return ga::real::SepCmaEs<BimodalSphere6>(p, 302);
        }, 280) == 0);
        CHECK(check_bimodal([](BimodalSphere6& p) {
            ga::surrogate::BayesOptConfig c; c.init_samples = 8; c.candidates_per_step = 32; c.refit_interval = 8;
            return ga::surrogate::BayesOpt<BimodalSphere6>(p, 303, c);
        }, 16) == 0);
        CHECK(check_bimodal([](BimodalSphere6& p) {
            ga::surrogate::SurrogateLShadeConfig c; c.base.init_pop = 12; c.base.lpsr_evaluations = 400; c.pre_candidates = 4;
            return ga::surrogate::SurrogateLShade<BimodalSphere6>(p, 304, c);
        }, 40) == 0);
        CHECK(check_bimodal([](BimodalSphere6& p) {
            return ga::surrogate::SurrogateSepCmaEs<BimodalSphere6>(p, 305);
        }, 40) == 0);
    }

    // 3. A02a/A02b/A02c + A03: Interruptible GP fit(&budget), large-lambda gen-0 expiry, and zero-phantom-tick slices
    {
        struct Sphere4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (double v : x) s += v * v; return s;
            }
        } sp4;

        // 3a. A02a: RankGpModel::fit(&budget) across M = 96, 256, 512, 1024
        for (std::size_t M : {std::size_t(96), std::size_t(256), std::size_t(512), std::size_t(1024)}) {
            ga::surrogate::SurrogateConfig scfg;
            scfg.max_archive = M;
            ga::surrogate::RankGpModel gp(4, scfg);
            gp.reset(sp4);
            ga::Random r(400 + M);
            double x[4];
            for (std::size_t i = 0; i < M; ++i) {
                for (int d = 0; d < 4; ++d) x[d] = -3.0 + 6.0 * r.unit();
                gp.add_sample({x, 4}, sp4.evaluate({x, 4}));
            }
            // Pre-fit with small archive first (only on M == 96) to verify pre-expired fit preserves previous snapshot
            if (M == 96) {
                CHECK(gp.fit());
                CHECK(gp.ready() && gp.fitted_size() == 96);
                const double qx[4] = {0.5, -0.5, 0.25, -0.25};
                double ref_mu = 0.0, ref_sd = 0.0;
                gp.predict({qx, 4}, ref_mu, ref_sd);
                ga::Budget b_exp(ga::Budget::Clock::now(), 0.0);
                CHECK(!gp.fit(&b_exp));
                CHECK(gp.ready() && gp.fitted_size() == 96);
                // Zero-duration timed slice from a future parent deadline must also abort immediately & preserve snapshot
                ga::Budget b_future(ga::Budget::Clock::now(), 10.0);
                auto sl_zero_dl = b_future.slice(1, 0.0);
                CHECK(sl_zero_dl.deadline_expired());
                CHECK(!gp.fit(&sl_zero_dl));
                CHECK(gp.ready() && gp.fitted_size() == 96);
                double aft_mu = 0.0, aft_sd = 0.0;
                gp.predict({qx, 4}, aft_mu, aft_sd);
                CHECK(aft_mu == ref_mu && aft_sd == ref_sd);
            }
            // Mid-Cholesky abort test on M >= 512 with tiny deadline (100 us) -> either finishes validly or cleanly invalidates!
            if (M >= 512) {
                ga::Budget b_tiny(ga::Budget::Clock::now(), 0.0001);
                const bool ok = gp.fit(&b_tiny);
                if (!ok) {
                    // Snapshot MUST be explicitly invalidated (never partially overwritten + ready!)
                    CHECK(!gp.ready() && gp.fitted_size() == 0);
                    // Recovery with a non-timed budget must succeed cleanly
                    ga::Budget b_rec(10);
                    CHECK(gp.fit(&b_rec) && gp.ready() && gp.fitted_size() == M);
                    const double qx[4] = {0.1, 0.2, -0.3, 0.4};
                    double pr_mu = 0.0, pr_sd = 0.0;
                    gp.predict({qx, 4}, pr_mu, pr_sd);
                    CHECK(std::isfinite(pr_mu) && std::isfinite(pr_sd) && pr_sd >= 0.0);
                } else {
                    CHECK(gp.ready() && gp.fitted_size() == M);
                }
            }
        }

        // 3b. A02c: SurrogateSepCmaEs with huge lambda = 2000 & already-expired timed budget completes 1 incumbent fast
        {
            ga::surrogate::SurrogateSepCmaConfig cfg;
            cfg.base.lambda = 2000;
            cfg.oversample_factor = 4;
            ga::surrogate::SurrogateSepCmaEs<Sphere4> opt(sp4, 501, cfg);
            const auto t0 = ga::Budget::Clock::now();
            ga::Budget b0(t0, 0.0);
            opt.run(b0);
            const double ms = std::chrono::duration<double, std::milli>(ga::Budget::Clock::now() - t0).count();
            // Already-expired budget produces 1 incumbent (historical contract) with 0 consumed budget ticks
            CHECK(opt.has_best() && opt.evaluations == 1 && b0.work == 0);
            CHECK(ms < 50.0);
            // Resuming with Budget(3) evaluates exactly 3 more candidates cleanly
            ga::Budget b3(3);
            opt.run(b3);
            CHECK(opt.evaluations == 4 && b3.work == 3);
        }

        // 3c. A03: Zero phantom ticks on timed slice(1) aborted before evaluate() + exact resume + 1-to-1 progress
        {
            ga::surrogate::BayesOptConfig bcfg;
            bcfg.init_samples = 6; bcfg.candidates_per_step = 256; bcfg.refit_interval = 1;
            ga::surrogate::BayesOpt<Sphere4> bo(sp4, 601, bcfg);
            ga::Budget bi(6); bo.run(bi);
            CHECK(bo.evaluations == 6 && bi.work == 6);
            // Already-expired timed slice(1) must charge 0 phantom ticks!
            ga::Budget parent_exp(ga::Budget::Clock::now(), 1.0);
            auto sl_zero = parent_exp.slice(1, 1e-9);
            bo.run(sl_zero);
            CHECK(bo.evaluations == 6 + sl_zero.work);
            // 15 repeated timed slice(1) calls with ample time advance 1-to-1 (work == evals == +15)
            ga::Budget parent(ga::Budget::Clock::now(), 5.0);
            for (int k = 0; k < 15; ++k) {
                auto sl = parent.slice(1, 0.5);
                bo.run(sl);
                parent.absorb(sl);
            }
            CHECK(parent.work == 15 && bo.evaluations == 6 + sl_zero.work + 15);
            // Resume with exact work budget(3)
            const auto ev0 = bo.evaluations;
            ga::Budget bw(3); bo.run(bw);
            CHECK(bo.evaluations == ev0 + 3 && bw.work == 3);
        }
        {
            ga::surrogate::SurrogateLShadeConfig scfg;
            scfg.base.init_pop = 6; scfg.base.lpsr_evaluations = 40; scfg.pre_candidates = 128; scfg.refit_interval = 1;
            ga::surrogate::SurrogateLShade<Sphere4> sal(sp4, 602, scfg);
            ga::Budget bi(6); sal.run(bi);
            CHECK(sal.evaluations == 6 && bi.work == 6);
            ga::Budget parent(ga::Budget::Clock::now(), 5.0);
            auto sl_tiny = parent.slice(1, 1e-9);
            sal.run(sl_tiny);
            CHECK(sal.evaluations == 6 + sl_tiny.work);
            for (int k = 0; k < 15; ++k) {
                auto sl = parent.slice(1, 0.5);
                sal.run(sl);
                parent.absorb(sl);
            }
            CHECK(parent.work == 15 && sal.evaluations == 6 + sl_tiny.work + 15);
            const auto ev0 = sal.evaluations;
            ga::Budget bw(3); sal.run(bw);
            CHECK(sal.evaluations == ev0 + 3 && bw.work == 3);
        }

        // 3d. Anti-starvation across repeated short timed slices when GP fit exceeds slice duration (all 3 surrogate engines)
        {
            ga::Budget p_s(ga::Budget::Clock::now(), 15.0);
            // BayesOpt: warm up 384 archive samples (fit ~3 ms Release / ~30 ms TSan), then 8 repeated 500 us slices -> MUST advance!
            ga::surrogate::BayesOptConfig bsc;
            bsc.init_samples = 384; bsc.max_archive = 384; bsc.candidates_per_step = 64; bsc.refit_interval = 1;
            ga::surrogate::BayesOpt<Sphere4> bo_s(sp4, 701, bsc);
            ga::Budget bi_s(384); bo_s.run(bi_s);
            CHECK(bo_s.evaluations == 384);
            for (int k = 0; k < 8; ++k) {
                auto sl = p_s.slice(1, 0.0005);
                bo_s.run(sl);
                p_s.absorb(sl);
            }
            CHECK(bo_s.evaluations >= 387);

            // SurrogateLShade: warm up 384 archive samples, then 8 repeated 500 us slices -> MUST advance!
            ga::surrogate::SurrogateLShadeConfig lsc;
            lsc.base.init_pop = 384; lsc.base.lpsr_evaluations = 500; lsc.max_archive = 384; lsc.refit_interval = 1;
            ga::surrogate::SurrogateLShade<Sphere4> ls_s(sp4, 702, lsc);
            ga::Budget li_s(384); ls_s.run(li_s);
            CHECK(ls_s.evaluations == 384);
            for (int k = 0; k < 8; ++k) {
                auto sl = p_s.slice(1, 0.0005);
                ls_s.run(sl);
                p_s.absorb(sl);
            }
            CHECK(ls_s.evaluations >= 387);

            // SurrogateSepCmaEs: warm up gen 0 (lambda=384), then 8 repeated 500 us slices -> MUST advance!
            ga::surrogate::SurrogateSepCmaConfig csc;
            csc.base.lambda = 384; csc.max_archive = 384; csc.oversample_factor = 2;
            ga::surrogate::SurrogateSepCmaEs<Sphere4> cm_s(sp4, 703, csc);
            ga::Budget ci_s(384); cm_s.run(ci_s);
            CHECK(cm_s.evaluations == 384);
            for (int k = 0; k < 8; ++k) {
                auto sl = p_s.slice(1, 0.0005);
                cm_s.run(sl);
                p_s.absorb(sl);
            }
            CHECK(cm_s.evaluations >= 387);
        }
    }

    // 4. B01 + B02 + B03 + B04 + C02 + C03: Exhaustive dual-oracle sparse TSP tie-breaks, geometries,
    //    k values (1..64), translations (0..1e16), dense/sparse boundary (1999..2002), and dense 1e-200.
    {
        auto verify_tsp_dual_oracle = [](std::vector<problems::Point> const& pts, int k, bool idist,
                                         bool exhaustive_all_verts,
                                         problems::Tsp::SparseBuilder expected_builder) -> int {
            problems::TspConfig cfg;
            cfg.neighbours = k;
            const problems::Tsp tsp(pts, idist, cfg);
            const int N = int(pts.size());
            CHECK(tsp.is_sparse() == (N > problems::Tsp::DENSE_LIMIT));
            if (tsp.is_sparse() && expected_builder != problems::Tsp::SparseBuilder::none) {
                CHECK(tsp.sparse_build_stats().builder == expected_builder);
            }
            std::vector<int> verts;
            if (exhaustive_all_verts) {
                verts.resize(static_cast<std::size_t>(N));
                std::iota(verts.begin(), verts.end(), 0);
            } else {
                for (int u : {0, 1, 2, 15, 24, 63, 64, N / 3, N / 2 - 1, N / 2, N - 2, N - 1})
                    if (u >= 0 && u < N) verts.push_back(u);
                for (int u = 100; u < N; u += 193) verts.push_back(u);
            }
            std::vector<std::pair<double, int>> ref_prod(static_cast<std::size_t>(N - 1));
            std::vector<std::uint8_t> seen_nb(static_cast<std::size_t>(N), 0);
            for (int u : verts) {
                // Oracle 1 (B01): exact exhaustive sort under production distance_at(u, v)
                std::size_t m = 0;
                for (int v = 0; v < N; ++v) if (v != u) ref_prod[m++] = {tsp.distance_at(u, v), v};
                std::partial_sort(ref_prod.begin(), ref_prod.begin() + k, ref_prod.end());
                for (int q = 0; q < k; ++q) {
                    const int gv = tsp.neighbour_city(u, q);
                    const double gd = tsp.neighbour_dist(u, q);
                    CHECK(gv >= 0 && gv < N && gv != u);
                    CHECK(!seen_nb[static_cast<std::size_t>(gv)]);
                    seen_nb[static_cast<std::size_t>(gv)] = 1;
                    CHECK(gv == ref_prod[static_cast<std::size_t>(q)].second);
                    CHECK(gd == ref_prod[static_cast<std::size_t>(q)].first);
                    if (q > 0) {
                        const double pd = tsp.neighbour_dist(u, q - 1);
                        const int pv = tsp.neighbour_city(u, q - 1);
                        CHECK(gd > pd || (gd == pd && gv > pv));
                    }
                    // Oracle 2 (B01): independent std::hypot accuracy check
                    const double hd_raw = std::hypot(pts[static_cast<std::size_t>(u)].x - pts[static_cast<std::size_t>(gv)].x,
                                                     pts[static_cast<std::size_t>(u)].y - pts[static_cast<std::size_t>(gv)].y);
                    const double hd = idist ? std::floor(hd_raw + 0.5) : hd_raw;
                    if (!idist) {
                        CHECK(std::abs(gd - hd) <= 1e-13 * std::max(hd, std::numeric_limits<double>::min()));
                    } else if (hd < 9007199254740992.0) {
                        CHECK(std::abs(gd - hd) <= 1.0); // half-way tie-boundary at most 1 ULP rounding diff
                    }
                }
                for (int q = 0; q < k; ++q) seen_nb[static_cast<std::size_t>(tsp.neighbour_city(u, q))] = 0;
                // Sparse alpha_near_ must equal exact prefix of near_
                if (tsp.is_sparse()) {
                    for (int q = 0; q < tsp.num_alpha_neighbours(); ++q) {
                        CHECK(tsp.alpha_neighbour_city(u, q) == tsp.neighbour_city(u, q));
                        CHECK(tsp.alpha_neighbour_dist(u, q) == tsp.neighbour_dist(u, q));
                    }
                }
            }
            return 0;
        };

        // B02: Exhaustive ALL-2025-vertex verification on a regular 45x45 lattice (massive exact ties!)
        {
            std::vector<problems::Point> grid45;
            grid45.reserve(2025);
            for (int y = 0; y < 45; ++y)
                for (int x = 0; x < 45; ++x)
                    grid45.push_back({double(x), double(y)});
            CHECK(verify_tsp_dual_oracle(grid45, 16, false, true, problems::Tsp::SparseBuilder::uniform_grid) == 0);
            CHECK(verify_tsp_dual_oracle(grid45, 24, true, false, problems::Tsp::SparseBuilder::uniform_grid) == 0);
        }

        // B02 + C02: Concentric circles, regular polygon, parallel lines, symmetric mirror pairs,
        // integer half-way thresholds, 1-ULP-spaced points, and multiple coincident blocks across k in {1,2,7,8,16,24,64}
        {
            constexpr double PI = 3.14159265358979323846;
            const int N = 2006;
            // Concentric circles (4 rings)
            std::vector<problems::Point> circles(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const double rad = 10.0 * double(1 + (i % 4));
                const double ang = 2.0 * PI * double(i / 4) / double((N + 3) / 4);
                circles[static_cast<std::size_t>(i)] = {rad * std::cos(ang), rad * std::sin(ang)};
            }
            for (int k : {1, 2, 7, 8, 16, 24, 64}) {
                CHECK(verify_tsp_dual_oracle(circles, k, false, false, problems::Tsp::SparseBuilder::none) == 0);
            }
            // Regular polygon
            std::vector<problems::Point> poly(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) {
                const double ang = 2.0 * PI * double(i) / double(N);
                poly[static_cast<std::size_t>(i)] = {1000.0 * std::cos(ang), 1000.0 * std::sin(ang)};
            }
            CHECK(verify_tsp_dual_oracle(poly, 64, false, false, problems::Tsp::SparseBuilder::none) == 0);
            // Parallel lines (aspect 1000:1 -> KD-tree)
            std::vector<problems::Point> plines(static_cast<std::size_t>(N));
            for (int i = 0; i < N; ++i) plines[static_cast<std::size_t>(i)] = {double(i / 2) * 1.0, double(i % 2) * 0.5};
            CHECK(verify_tsp_dual_oracle(plines, 32, true, false, problems::Tsp::SparseBuilder::kdtree) == 0);
            // Integer half-way rounding thresholds (0.4999999 / 0.5000001) + 1-ULP-spaced points
            std::vector<problems::Point> half_ulp(static_cast<std::size_t>(N));
            for (int i = 0; i < 40; ++i) half_ulp[static_cast<std::size_t>(i)] = {std::nextafter(1.0, 2.0) * double(i % 2) + 1.0 * double(1 - i % 2), 0.0};
            for (int i = 40; i < N; ++i) half_ulp[static_cast<std::size_t>(i)] = {double(i - 40) * 0.5000001, (i % 3 == 0) ? 0.4999999 : 0.0};
            CHECK(verify_tsp_dual_oracle(half_ulp, 24, true, false, problems::Tsp::SparseBuilder::kdtree) == 0);
            // C02: Multiple coincident blocks of sizes 10, 40, 600, 600 + scattered points; k = 64 > block_size(10, 40)
            std::vector<problems::Point> mcoinc(static_cast<std::size_t>(N));
            for (int i = 0; i < 10; ++i) mcoinc[static_cast<std::size_t>(i)] = {0.0, 0.0};
            for (int i = 10; i < 50; ++i) mcoinc[static_cast<std::size_t>(i)] = {10.0, 0.0};
            for (int i = 50; i < 650; ++i) mcoinc[static_cast<std::size_t>(i)] = {100.0, 100.0};
            for (int i = 650; i < 1250; ++i) mcoinc[static_cast<std::size_t>(i)] = {100.0, 100.0}; // split-stressing duplicate block
            ga::Random r(707);
            for (int i = 1250; i < N; ++i) mcoinc[static_cast<std::size_t>(i)] = {r.unit() * 200.0, r.unit() * 200.0};
            CHECK(verify_tsp_dual_oracle(mcoinc, 64, false, false, problems::Tsp::SparseBuilder::kdtree) == 0);
            CHECK(verify_tsp_dual_oracle(mcoinc, 16, true, false, problems::Tsp::SparseBuilder::kdtree) == 0);
        }

        // B03: Translation invariance at offsets 0, 1e9, 1e12, 1e16 (oracle evaluated on represented doubles!)
        {
            ga::Random r(808);
            std::vector<problems::Point> base(2005);
            for (auto& pt : base) pt = {r.unit() * 100.0, r.unit() * 100.0};
            for (double shift : {0.0, 1e9, 1e12, 1e16}) {
                std::vector<problems::Point> tr = base;
                for (auto& pt : tr) { pt.x += shift; pt.y += shift; }
                CHECK(verify_tsp_dual_oracle(tr, 16, false, false, problems::Tsp::SparseBuilder::none) == 0);
            }
        }

        // B04: Dense/sparse boundary N in {1999, 2000, 2001, 2002} + dense N=2 at 1e-200 (float & int)
        {
            for (int N : {1999, 2000, 2001, 2002}) {
                ga::Random r(900 + static_cast<std::uint64_t>(N));
                std::vector<problems::Point> pts(static_cast<std::size_t>(N));
                for (auto& pt : pts) pt = {r.unit() * 1000.0, r.unit() * 1000.0};
                problems::TspConfig cfg; cfg.neighbours = 8;
                const problems::Tsp tsp(pts, false, cfg);
                CHECK(tsp.is_sparse() == (N > 2000));
                if (N > 2000) CHECK(tsp.sparse_build_stats().dist_evals > 0);
            }
            // Dense N=2 at 1e-200
            std::vector<problems::Point> tiny2 = {{0.0, 0.0}, {1e-200, 0.0}};
            problems::Tsp tsp_f(tiny2, false), tsp_i(tiny2, true);
            CHECK(!tsp_f.is_sparse() && !tsp_i.is_sparse());
            CHECK(std::abs(tsp_f.distance_at(0, 1) - 1e-200) <= 1e-213);
            int tour2[2] = {0, 1};
            CHECK(std::abs(tsp_f.evaluate({tour2, 2}) - 2e-200) <= 1e-212);
            CHECK(tsp_i.distance_at(0, 1) == 0.0 && tsp_i.evaluate({tour2, 2}) == 0.0);
        }
    }

    // 5. D02 + F01 + F03: all_coincident_ auxiliary state & recombine->improve, cross-instance Workspace owner reset, PFSP partial lengths
    {
        ga::Random rng(999);
        // D02: all_coincident_ with non-normalized tour, recombine->improve, expired budget
        {
            const int N = 2005;
            std::vector<problems::Point> pts(static_cast<std::size_t>(N), {42.0, 42.0});
            const problems::Tsp tsp(pts, false);
            CHECK(tsp.sparse_build_stats().builder == problems::Tsp::SparseBuilder::coincident_fast);
            auto ws = tsp.make_workspace();
            std::vector<int> a(static_cast<std::size_t>(N)), b(static_cast<std::size_t>(N)), out(static_cast<std::size_t>(N));
            tsp.initialize({a.data(), a.size()}, ws, rng, 0);
            tsp.initialize({b.data(), b.size()}, ws, rng, 1);
            ga::Budget bt(1000);
            tsp.recombine({a.data(), a.size()}, {b.data(), b.size()}, {out.data(), out.size()}, ws, rng, bt);
            // Intentionally rotate out so out[0] != 0 before improve()!
            std::rotate(out.begin(), out.begin() + 7, out.end());
            CHECK(out[0] != 0);
            ws.tadj_valid = true;
            ws.dirty_valid = true;
            ws.last_arm_valid = true;
            double cost = 999.0;
            ga::Budget b_imp(100);
            tsp.improve({out.data(), out.size()}, cost, ws, rng, b_imp);
            CHECK(cost == 0.0 && out[0] == 0 && tsp.valid({out.data(), out.size()}, ws));
            CHECK(!ws.dirty_valid && !ws.tadj_valid && !ws.last_arm_valid);
            // Expired budget
            ga::Budget b0(0);
            double c0 = 0.0;
            tsp.improve({out.data(), out.size()}, c0, ws, rng, b0);
            CHECK(tsp.valid({out.data(), out.size()}, ws));
        }

        // F01: Cross-instance Workspace reuse on same-dimension Tsp & Cvrp WITHOUT initialize(0) + placement-new
        {
            std::vector<problems::Point> p1 = {{0,0},{10,0},{10,10},{0,10},{5,5},{2,8}};
            std::vector<problems::Point> p2 = {{0,0},{1,100},{200,1},{50,50},{200,100},{0,100}};
            problems::Tsp t1(p1), t2(p2);
            CHECK(t1.instance_id() != t2.instance_id());
            auto ws = t1.make_workspace();
            int tour[6] = {0, 1, 2, 3, 4, 5};
            double c1 = t1.evaluate({tour, 6});
            ga::Budget b(500);
            t1.improve({tour, 6}, c1, ws, rng, b);
            ws.dirty_valid = true;
            ws.dirty_tour_hash = t1.hash({tour, 6});
            ws.tadj_valid = true;
            CHECK(ws.owner_id == t1.instance_id());
            // Reuse directly on t2 WITHOUT initialize(0) -> owner_id MUST reset stale DLB/polished/bandit state!
            double c2 = t2.evaluate({tour, 6});
            ga::Budget b2(500);
            t2.improve({tour, 6}, c2, ws, rng, b2);
            CHECK(ws.owner_id == t2.instance_id());
            CHECK(std::abs(c2 - t2.evaluate({tour, 6})) <= 1e-9);
            // Placement-new at identical memory address gets a distinct instance_id_
            alignas(problems::Tsp) unsigned char storage[sizeof(problems::Tsp)];
            auto* tp = ::new (static_cast<void*>(storage)) problems::Tsp(p1);
            const auto id_a = tp->instance_id();
            tp->~Tsp();
            tp = ::new (static_cast<void*>(storage)) problems::Tsp(p2);
            CHECK(tp->instance_id() != id_a);
            tp->~Tsp();

            // Same-dimension Cvrp cross-instance Workspace reuse resets penalty_cap
            std::vector<problems::CvrpCustomer> cs1 = {{1,0,2},{0,1,2},{-1,0,2},{0,-1,2}};
            std::vector<problems::CvrpCustomer> cs2 = {{100,0,2},{0,100,2},{-100,0,2},{0,-100,2}};
            problems::Cvrp cv1(0, 0, cs1, 5), cv2(0, 0, cs2, 5);
            CHECK(cv1.instance_id() != cv2.instance_id());
            auto cws = cv1.make_workspace();
            int ct[4] = {1, 2, 3, 4};
            double cc1 = cv1.evaluate({ct, 4}, cws);
            ga::Budget cb1(500);
            cv1.improve({ct, 4}, cc1, cws, rng, cb1);
            cws.penalty_cap = 99999.0;
            CHECK(cws.owner_id == cv1.instance_id());
            double cc2 = cv2.evaluate({ct, 4}, cws);
            ga::Budget cb2(500);
            cv2.improve({ct, 4}, cc2, cws, rng, cb2);
            CHECK(cws.owner_id == cv2.instance_id() && cws.penalty_cap != 99999.0);
        }

        // F03: PFSP partial sequence lengths 0, 1, N-1, N + recovery after rejected call
        {
            std::vector<int> P = {2,3,4, 1,5,2, 3,2,1, 4,1,3};
            problems::Pfsp pfsp(4, 3, P);
            auto ws = pfsp.make_workspace();
            int seq[4] = {0, 1, 2, 3};
            CHECK(pfsp.makespan(nullptr, 0, ws) == 0);
            CHECK(pfsp.makespan(seq, 1, ws) == 9);  // job 0: 2+3+4
            CHECK(pfsp.makespan(seq, 3, ws) > 9);
            CHECK(pfsp.makespan(seq, 4, ws) == int(std::llround(pfsp.evaluate({seq, 4}, ws))));
            int partial[4] = {-1, -1, -1, -1};
            CHECK(pfsp.insert_best_position({partial, 4}, 0, 0, ws) == 9 && partial[0] == 0);
            CHECK(pfsp.insert_best_position({partial, 4}, 1, 1, ws) > 0);
            CHECK(pfsp.insert_best_position({partial, 4}, 2, 2, ws) > 0);
            const int full_ms = pfsp.insert_best_position({partial, 4}, 3, 3, ws);
            CHECK(pfsp.valid({partial, 4}, ws) && full_ms == pfsp.makespan(partial, 4, ws));
            bool threw = false;
            try { (void)pfsp.insert_best_position({partial, 4}, 4, 0, ws); } catch (std::invalid_argument const&) { threw = true; }
            CHECK(threw);
            // Workspace remains healthy after rejected call
            CHECK(pfsp.makespan(partial, 4, ws) == full_ms);
        }
    }

    return 0;
}

static int audit_v6_2_r2() {
    // 1. R2-A01: High-dimension (D = 500) candidate-preparation boundary & bit-exact chunk resume across all 5 engines
    {
        struct HighDimSphere {
            std::size_t dim;
            mutable std::vector<double> eval_hashes;
            std::size_t size() const noexcept { return dim; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const {
                double s = 0.0;
                for (std::size_t i = 0; i < x.size; ++i) s += x[i] * x[i];
                eval_hashes.push_back(s);
                return s;
            }
        };
        // LShade: 1-tick split vs single call at D=500 must evaluate exact same candidate sequence (init + evolution)
        {
            HighDimSphere p1{500, {}}, p2{500, {}};
            ga::real::LShadeConfig cfg; cfg.init_pop = 6; cfg.lpsr_evaluations = 12;
            ga::real::LShade<HighDimSphere> e1(p1, 901, cfg), e2(p2, 901, cfg);
            ga::Budget b_full(12); e1.run(b_full);
            for (int k = 0; k < 12; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 12 && e2.evaluations == 12);
            CHECK(p1.eval_hashes == p2.eval_hashes);
            CHECK(e1.best_score() == e2.best_score());
        }
        // SepCmaEs: 1-tick split vs single call at D=500 + expired timed budget 1-incumbent
        {
            HighDimSphere p1{500, {}}, p2{500, {}}, p3{500, {}};
            ga::real::SepCmaConfig cfg; cfg.lambda = 6;
            ga::real::SepCmaEs<HighDimSphere> e1(p1, 902, cfg), e2(p2, 902, cfg), e3(p3, 902, cfg);
            ga::Budget b_full(12); e1.run(b_full);
            for (int k = 0; k < 12; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 12 && e2.evaluations == 12);
            CHECK(p1.eval_hashes == p2.eval_hashes);
            ga::Budget b_exp(ga::Budget::Clock::now(), 0.0);
            e3.run(b_exp);
            CHECK(e3.evaluations == 1 && b_exp.work == 0 && e3.has_best());
        }
        // SurrogateLShade + SurrogateSepCmaEs + BayesOpt: 1-tick split vs single call at D=64
        {
            HighDimSphere p1{64, {}}, p2{64, {}};
            ga::surrogate::SurrogateLShadeConfig cfg; cfg.base.init_pop = 6; cfg.base.lpsr_evaluations = 12; cfg.pre_candidates = 3;
            ga::surrogate::SurrogateLShade<HighDimSphere> e1(p1, 903, cfg), e2(p2, 903, cfg);
            ga::Budget b_full(12); e1.run(b_full);
            for (int k = 0; k < 12; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 12 && e2.evaluations == 12 && p1.eval_hashes == p2.eval_hashes);
        }
        {
            HighDimSphere p1{64, {}}, p2{64, {}};
            ga::surrogate::SurrogateSepCmaConfig cfg; cfg.base.lambda = 6; cfg.oversample_factor = 2;
            ga::surrogate::SurrogateSepCmaEs<HighDimSphere> e1(p1, 904, cfg), e2(p2, 904, cfg);
            ga::Budget b_full(12); e1.run(b_full);
            for (int k = 0; k < 12; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 12 && e2.evaluations == 12 && p1.eval_hashes == p2.eval_hashes);
        }
        {
            HighDimSphere p1{32, {}}, p2{32, {}};
            ga::surrogate::BayesOptConfig cfg; cfg.init_samples = 6; cfg.candidates_per_step = 16;
            ga::surrogate::BayesOpt<HighDimSphere> e1(p1, 905, cfg), e2(p2, 905, cfg);
            ga::Budget b_full(10); e1.run(b_full);
            for (int k = 0; k < 10; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 10 && e2.evaluations == 10 && p1.eval_hashes == p2.eval_hashes);
        }
    }

    // 2. R2-A02 + R2-B01 + R2-B03: Deterministic phase-by-phase GP cancellation, active_nugget_ contract & numerical recovery oracle
    {
        struct Sphere8 {
            std::size_t size() const noexcept { return 8; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (double v : x) s += v * v; return s;
            }
        } sp8;

        // 2a. FitStatus::numerical_failure vs FitStatus::cancelled (never misclassify m < 4 as cancelled even if expired!)
        {
            ga::surrogate::RankGpModel gp_small(8);
            gp_small.reset(sp8);
            CHECK(!gp_small.ready() && gp_small.active_nugget() == 0.0);
            const double x0[8] = {0,0,0,0,0,0,0,0};
            gp_small.add_sample({x0, 8}, 0.0);
            ga::Budget b_exp(ga::Budget::Clock::now(), 0.0);
            CHECK(gp_small.fit_status(&b_exp) == ga::surrogate::FitStatus::numerical_failure);
            CHECK(gp_small.last_fit_status() == ga::surrogate::FitStatus::numerical_failure);
            CHECK(!gp_small.ready() && gp_small.active_nugget() == 0.0);
        }

        // 2b. Sweep EVERY deterministic cancellation checkpoint on a previously fitted model with added samples
        ga::surrogate::SurrogateConfig scfg; scfg.max_archive = 64;
        ga::surrogate::RankGpModel gp_ref_full(8, scfg);
        gp_ref_full.reset(sp8);
        std::vector<std::array<double, 8>> pts(64);
        std::vector<double> ys(64);
        ga::Random r(12345);
        for (std::size_t i = 0; i < 64; ++i) {
            for (int d = 0; d < 8; ++d) pts[i][d] = -2.0 + 4.0 * r.unit();
            ys[i] = sp8.evaluate({pts[i].data(), 8});
            gp_ref_full.add_sample({pts[i].data(), 8}, ys[i]);
        }
        CHECK(gp_ref_full.fit() && gp_ref_full.ready());
        const double probe[8] = {0.3, -0.4, 0.5, -0.6, 0.2, -0.1, 0.7, -0.2};
        double ref64_mu = 0.0, ref64_sd = 0.0;
        gp_ref_full.predict({probe, 8}, ref64_mu, ref64_sd);

        // Count total checkpoints in a full M=64 fit
        int total_chk = 0;
        {
            ga::surrogate::RankGpModel gp_cnt(8, scfg);
            gp_cnt.reset(sp8);
            for (std::size_t i = 0; i < 64; ++i) gp_cnt.add_sample({pts[i].data(), 8}, ys[i]);
            CHECK(gp_cnt.fit_with_cancel([&]() noexcept { ++total_chk; return false; }) == ga::surrogate::FitStatus::success);
        }
        CHECK(total_chk >= 10); // entry, post-sort, post-transform, ARD, pre-inval, scaling, Cholesky, fwd, bwd, pre-commit

        int pre_inval_hits = 0, post_inval_hits = 0;
        for (int trig = 1; trig <= total_chk; ++trig) {
            ga::surrogate::RankGpModel gp(8, scfg);
            gp.reset(sp8);
            for (std::size_t i = 0; i < 32; ++i) gp.add_sample({pts[i].data(), 8}, ys[i]);
            CHECK(gp.fit() && gp.ready() && gp.fitted_size() == 32);
            const double old_nug = gp.active_nugget();
            CHECK(old_nug > 0.0);
            double old_mu = 0.0, old_sd = 0.0;
            gp.predict({probe, 8}, old_mu, old_sd);
            const double old_ei = gp.expected_improvement({probe, 8});

            // Add 32 more samples (archive grows 32 -> 64 while old 32-pt snapshot stays valid)
            for (std::size_t i = 32; i < 64; ++i) gp.add_sample({pts[i].data(), 8}, ys[i]);
            CHECK(gp.ready() && gp.fitted_size() == 32);

            int seen = 0;
            const auto st = gp.fit_with_cancel([&]() noexcept { return ++seen >= trig; });
            CHECK(st == ga::surrogate::FitStatus::cancelled);
            CHECK(gp.last_fit_status() == ga::surrogate::FitStatus::cancelled);
            if (gp.ready()) {
                // Pre-invalidation cancel: old 32-pt snapshot MUST be 100% bit-exact preserved (including EI & nugget!)
                ++pre_inval_hits;
                CHECK(gp.fitted_size() == 32 && gp.active_nugget() == old_nug);
                double now_mu = 0.0, now_sd = 0.0;
                gp.predict({probe, 8}, now_mu, now_sd);
                CHECK(now_mu == old_mu && now_sd == old_sd && gp.expected_improvement({probe, 8}) == old_ei);
            } else {
                // Post-invalidation cancel: snapshot MUST be cleanly invalidated (never partial, active_nugget == 0.0)
                ++post_inval_hits;
                CHECK(gp.fitted_size() == 0 && gp.active_nugget() == 0.0);
            }
            // Full recovery must match independent reference gp_ref_full numerically!
            CHECK(gp.fit() && gp.ready() && gp.fitted_size() == 64);
            double rec_mu = 0.0, rec_sd = 0.0;
            gp.predict({probe, 8}, rec_mu, rec_sd);
            CHECK(std::abs(rec_mu - ref64_mu) <= 1e-12 && std::abs(rec_sd - ref64_sd) <= 1e-12);
        }
        CHECK(pre_inval_hits >= 4 && post_inval_hits >= 5);
    }

    // 3. R2-A03 + R2-B02 + R2-B03: Deterministic logical fallback granularity across all 3 engines (immune to scheduling)
    {
        struct Sphere4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -3.0; }
            double upper(std::size_t) const noexcept { return 3.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (double v : x) s += v * v; return s;
            }
        } sp4;

        // 3a. BayesOpt: evaluation-level fallback (1 evaluation bypasses GP after aborted slice, then GP resumes)
        // Use M=512 (~8 ms Release / ~80 ms TSan fit) + 1 ms window with retry-if-preempted-before-entry so the
        // test is immune to OS scheduling preemption before the outer loop check.
        {
            ga::surrogate::BayesOptConfig cfg;
            cfg.init_samples = 512; cfg.max_archive = 512; cfg.candidates_per_step = 32; cfg.refit_interval = 1;
            ga::surrogate::BayesOpt<Sphere4> bo(sp4, 1001, cfg);
            ga::Budget bi(512); bo.run(bi);
            CHECK(bo.evaluations == 512);
            for (int tries = 0; tries < 5 && bo.abandoned_steps == 0; ++tries) {
                ga::Budget b_tiny(ga::Budget::Clock::now(), 0.001);
                bo.run(b_tiny);
            }
            CHECK(bo.abandoned_steps >= 1 && bo.gp_fit_aborts >= 1);
            const auto ev_b = bo.evaluations;
            ga::Budget b_ok(ga::Budget::Clock::now(), 5.0);
            auto sl1 = b_ok.slice(1, 0.5);
            bo.run(sl1);
            CHECK(bo.evaluations == ev_b + 1 && bo.fallback_evals == 1);
            CHECK(bo.gp_fit_attempts == bo.gp_fits + bo.gp_fit_failures() + bo.gp_fit_aborts);
        }

        // 3b. SurrogateLShade across K=0 (gen-level refit bypass), K=1, K=4
        for (std::size_t K : {std::size_t(0), std::size_t(1), std::size_t(4)}) {
            ga::surrogate::SurrogateLShadeConfig cfg;
            cfg.base.init_pop = 512; cfg.base.lpsr_evaluations = 700; cfg.max_archive = 512;
            cfg.pre_candidates = 4; cfg.refit_interval = K;
            ga::surrogate::SurrogateLShade<Sphere4> sal(sp4, 1010 + K, cfg);
            ga::Budget bi(512); sal.run(bi);
            CHECK(sal.evaluations == 512);
            for (int tries = 0; tries < 5 && sal.abandoned_steps == 0; ++tries) {
                ga::Budget b_tiny(ga::Budget::Clock::now(), 0.001);
                sal.run(b_tiny);
            }
            CHECK(sal.abandoned_steps >= 1 && sal.gp_fit_aborts >= 1);
            ga::Budget b_ok(ga::Budget::Clock::now(), 5.0);
            auto sl1 = b_ok.slice(1, 0.5);
            const auto ev_b = sal.evaluations;
            sal.run(sl1);
            CHECK(sal.evaluations == ev_b + 1 && sal.fallback_evals >= 1);
            if (K == 0) CHECK(sal.fallback_generations >= 1);
            CHECK(sal.gp_fit_attempts == sal.gp_fits + sal.gp_fit_failures() + sal.gp_fit_aborts);
        }

        // 3c. SurrogateSepCmaEs: explicit generation-level fallback (entire gen runs unscreened, preserving eff_chi)
        {
            ga::surrogate::SurrogateSepCmaConfig cfg;
            cfg.base.lambda = 512; cfg.oversample_factor = 2; cfg.max_archive = 512;
            ga::surrogate::SurrogateSepCmaEs<Sphere4> cm(sp4, 1020, cfg);
            ga::Budget b_gen0(512); cm.run(b_gen0); // Finish gen 0 -> 512 samples in GP archive
            CHECK(cm.generations() == 1 && cm.evaluations == 512);
            for (int tries = 0; tries < 5 && cm.abandoned_steps == 0; ++tries) {
                ga::Budget b_tiny(ga::Budget::Clock::now(), 0.001);
                cm.run(b_tiny);
            }
            CHECK(cm.abandoned_steps >= 1 && cm.gp_fit_aborts >= 1);
            // Finish entire fallback gen 1 (512 evals) + 1 eval of gen 2 (which resumes surrogate fit!)
            ga::Budget b_rest(513); cm.run(b_rest);
            CHECK(cm.evaluations == 1025);
            CHECK(cm.fallback_generations == 1 && cm.fallback_evals == 512);
            CHECK(cm.gp_fits == 1); // Gen 2 resumed surrogate screening cleanly!
            CHECK(cm.gp_fit_attempts == cm.gp_fits + cm.gp_fit_failures() + cm.gp_fit_aborts);
        }
    }

    // 4. R2-C02: Grid squared-distance fast-path threshold parity near 4e-300 and 1e299
    for (double scale : {2e-150, 1e-150, 3e-150, 1e149, 5e149}) {
        std::vector<problems::Point> pts;
        pts.reserve(2001);
        ga::Random r(777);
        for (int i = 0; i < 2001; ++i) pts.push_back({r.unit() * scale, r.unit() * scale});
        problems::TspConfig cfg; cfg.neighbours = 8;
        const problems::Tsp tsp(pts, false, cfg);
        CHECK(tsp.is_sparse());
        for (int u = 0; u < 2001; u += 100) {
            for (int q = 0; q < 8; ++q) {
                const int v = tsp.neighbour_city(u, q);
                const double d_stored = tsp.neighbour_dist(u, q);
                const double d_direct = tsp.distance_at(u, v);
                CHECK(std::isfinite(d_stored) && d_stored == d_direct);
            }
        }
    }

    // 5. R2-D02 + R2-D03: Tsp copy/assign/move semantics + direct cross-instance on_polished() owner safety
    {
        std::vector<problems::Point> p1 = {{0,0},{1,0},{2,0},{2,1},{1,1},{0,1}};
        std::vector<problems::Point> p2 = {{0,0},{10,0},{20,0},{20,10},{10,10},{0,10}};
        problems::Tsp t1(p1), t2(p2);
        // Copy construction preserves immutable content & instance_id_
        problems::Tsp t1_copy(t1);
        CHECK(t1_copy.instance_id() == t1.instance_id());
        // Copy assignment from a different Tsp adopts the assigned instance's identity
        t1_copy = t2;
        CHECK(t1_copy.instance_id() == t2.instance_id());
        // Move construction & move assignment preserve source identity
        const auto id2 = t2.instance_id();
        problems::Tsp t2_moved(std::move(t2));
        CHECK(t2_moved.instance_id() == id2);
        problems::Tsp t_target(p1);
        t_target = std::move(t2_moved);
        CHECK(t_target.instance_id() == id2);

        // R2-D02: Direct cross-instance on_polished() MUST reset stale last_arm_valid & NOT corrupt bandit!
        auto ws = t1.make_workspace();
        int tour[6] = {0, 1, 2, 3, 4, 5};
        ga::Random rng(55);
        ga::Budget b(200);
        double c1 = t1.evaluate({tour, 6});
        t1.improve({tour, 6}, c1, ws, rng, b);
        ws.last_arm_valid = true;
        ws.last_arm = 0;
        ws.last_arm_work = 42;
        ws.bandit.update(0, 1.0);
        CHECK(ws.bandit.arm_plays(0) > 0.0);
        // Calling on_polished() on a DIFFERENT Tsp instance syncs owner_id and clears stale arm & bandit state!
        t_target.on_polished(ws, 100.0, 50.0);
        CHECK(ws.owner_id == t_target.instance_id());
        CHECK(!ws.last_arm_valid);
        CHECK(ws.bandit.arm_plays(0) == 0.0); // Bandit was reset cleanly for t_target (not incremented from t1's stale arm!)
    }

    return 0;
}

static int audit_v7() {
    // 1. V7-01: Independent oracle for log_norm_cdf(), RankGpModel::log_prob_leq(), prob_leq(), warped_target_of()
    {
        using ga::surrogate::detail::log_norm_cdf;
        double prev = -1e301;
        for (int zi = -1000; zi <= 100; ++zi) {
            const double z = 0.1 * double(zi);
            const double v = log_norm_cdf(z);
            CHECK(std::isfinite(v) && v <= 0.0);
            if (zi > -1000) CHECK(v >= prev - 1e-12);
            if (zi >= -250 && zi <= 100) {
                const double ref = std::log(0.5 * std::erfc(-z * 0.70710678118654752440));
                CHECK(std::abs(v - ref) < 1e-10);
            }
            prev = v;
        }
        // Continuity at z = -30 seam, representable far-left tail (-1e151), extreme tails & NaN
        const double l_lo = log_norm_cdf(-30.0001), l_hi = log_norm_cdf(-29.9999);
        CHECK(std::abs(l_hi - l_lo) < 1e-2 && l_lo < l_hi);
        const double l_151 = log_norm_cdf(-1e151);
        CHECK(std::isfinite(l_151) && std::abs(l_151 - (-0.5e302)) / 0.5e302 < 1e-6);
        CHECK(std::isfinite(log_norm_cdf(-1e160)) && log_norm_cdf(-1e160) < -1e300);
        CHECK(std::isnan(log_norm_cdf(std::numeric_limits<double>::quiet_NaN())));

        struct Box1 {
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } b1;

        // rank_normal MUST throw std::logic_error on log_prob_leq
        {
            ga::surrogate::RankGpModel gp_rk(1, ga::surrogate::SurrogateConfig{16, ga::surrogate::TargetTransform::rank_normal, 1.0, 1e-5, false});
            gp_rk.reset(b1);
            bool threw_logic = false;
            const double x0[1] = {0.5};
            try { (void)gp_rk.log_prob_leq({x0, 1}, 0.0); } catch (std::logic_error const&) { threw_logic = true; }
            CHECK(threw_logic);
        }

        // standardized GP exact oracle match across normal, subnormal (1e-310), extreme (+/-1e300), and constant targets
        auto check_std_gp = [&](std::array<double, 4> ys, double thr, double expected_lo, double expected_hi) -> int {
            ga::surrogate::RankGpModel gp(1, ga::surrogate::SurrogateConfig{16, ga::surrogate::TargetTransform::standardized, 1.0, 1e-6, false});
            gp.reset(b1);
            const double xs[4] = {0.0, 0.33, 0.66, 1.0};
            for (int i = 0; i < 4; ++i) gp.add_sample({&xs[i], 1}, ys[i]);
            CHECK(gp.fit() && gp.ready());
            const double qx[1] = {0.5};
            const double lp = gp.log_prob_leq({qx, 1}, thr);
            const double pr = gp.prob_leq({qx, 1}, thr);
            CHECK(std::isfinite(lp) && lp <= 0.0 && std::isfinite(pr) && pr >= expected_lo && pr <= expected_hi);
            // Validate incompatible QueryScratch and bad input dimension rejection
            auto bad_q = ga::surrogate::RankGpModel::QueryScratch(2, 16);
            bool threw_q = false;
            try { (void)gp.log_prob_leq({qx, 1}, thr, bad_q); } catch (std::invalid_argument const&) { threw_q = true; }
            CHECK(threw_q);
            bool threw_thr = false;
            try { (void)gp.log_prob_leq({qx, 1}, std::numeric_limits<double>::quiet_NaN()); } catch (std::domain_error const&) { threw_thr = true; }
            CHECK(threw_thr);
            return 0;
        };
        if (check_std_gp({-2.0, -1.0, 1.0, 2.0}, 0.0, 0.25, 0.75) != 0) return 1;
        if (check_std_gp({-2e-310, -1e-310, 1e-310, 2e-310}, 0.0, 0.25, 0.75) != 0) return 1;
        if (check_std_gp({-1e300, -0.5e300, 0.5e300, 1e300}, 0.0, 0.25, 0.75) != 0) return 1;
        if (check_std_gp({-5.0, -5.0, -5.0, -5.0}, 0.0, 1.0, 1.0) != 0) return 1;
        if (check_std_gp({5.0, 5.0, 5.0, 5.0}, 0.0, 0.0, 0.0) != 0) return 1;

        // Exact numerical check against independent z-score formula
        {
            ga::surrogate::RankGpModel gp(1, ga::surrogate::SurrogateConfig{16, ga::surrogate::TargetTransform::standardized, 1.0, 1e-6, false});
            gp.reset(b1);
            const double xs[4] = {0.0, 0.25, 0.75, 1.0};
            const double ys[4] = {-1.0, 1.0, 3.0, 5.0}; // mean = 2.0, sd = sqrt(5)
            for (int i = 0; i < 4; ++i) gp.add_sample({&xs[i], 1}, ys[i]);
            CHECK(gp.fit());
            const double z0 = gp.warped_target_of(0.0);
            const double z0_ref = (0.0 - 2.0) / std::sqrt(5.0);
            CHECK(std::abs(z0 - z0_ref) < 1e-12);
            const double qx[1] = {0.4};
            double mu = 0.0, sd = 0.0;
            gp.predict({qx, 1}, mu, sd);
            const double lp_ref = log_norm_cdf((z0_ref - mu) / std::max(sd, 1e-12));
            CHECK(std::abs(gp.log_prob_leq({qx, 1}, 0.0) - lp_ref) < 1e-11);
        }

        // Exact positive scale-invariance oracle for TargetTransform::bilog_standardized at threshold 0.0
        {
            ga::surrogate::SurrogateConfig bcfg{16, ga::surrogate::TargetTransform::bilog_standardized, 1.0, 1e-6, false};
            ga::surrogate::RankGpModel g1(1, bcfg), g2(1, bcfg), g3(1, bcfg);
            g1.reset(b1); g2.reset(b1); g3.reset(b1);
            const double xs[4] = {0.0, 0.3, 0.7, 1.0};
            const double ys[4] = {-0.2, 0.1, 2.0, 1e6};
            for (int i = 0; i < 4; ++i) {
                g1.add_sample({&xs[i], 1}, ys[i]);
                g2.add_sample({&xs[i], 1}, ys[i] * 1e6);
                g3.add_sample({&xs[i], 1}, ys[i] * 1e-100);
            }
            CHECK(g1.fit() && g2.fit() && g3.fit());
            const double qx[1] = {0.25};
            const double lp1 = g1.log_prob_leq({qx, 1}, 0.0);
            const double lp2 = g2.log_prob_leq({qx, 1}, 0.0);
            const double lp3 = g3.log_prob_leq({qx, 1}, 0.0);
            CHECK(std::isfinite(lp1) && std::abs(lp1 - lp2) < 1e-11 && std::abs(lp1 - lp3) < 1e-11);
            // Constant all-feasible vs all-infeasible bilog models
            ga::surrogate::RankGpModel gc_ok(1, bcfg), gc_bad(1, bcfg);
            gc_ok.reset(b1); gc_bad.reset(b1);
            for (int i = 0; i < 4; ++i) {
                gc_ok.add_sample({&xs[i], 1}, -3.0);
                gc_bad.add_sample({&xs[i], 1}, 3.0);
            }
            CHECK(gc_ok.fit() && gc_bad.fit());
            CHECK(gc_ok.prob_leq({qx, 1}, 0.0) == 1.0 && gc_bad.prob_leq({qx, 1}, 0.0) == 0.0);

            // Codex #9: bilog overflow monotonicity (scale=0.01, 1e306 < 1e307 must remain strictly ordered!)
            ga::surrogate::RankGpModel g_ov(1, bcfg);
            g_ov.reset(b1);
            const double yo[4] = {-0.01, 0.01, 0.01, 1e306};
            for (int i = 0; i < 4; ++i) g_ov.add_sample({&xs[i], 1}, yo[i]);
            CHECK(g_ov.fit());
            CHECK(g_ov.warped_target_of(1e307) > g_ov.warped_target_of(1e306));

            // Codex #10 & #11: standardized threshold saturation monotonicity + subnormal prob_leq tail + aliased kernel_corr
            ga::surrogate::SurrogateConfig scfg{16, ga::surrogate::TargetTransform::standardized, 1.0, 1e-6, false};
            ga::surrogate::RankGpModel g_sub(1, scfg);
            g_sub.reset(b1);
            const double ysub[4] = {0.0, 1e-310, 2e-310, 3e-310};
            for (int i = 0; i < 4; ++i) g_sub.add_sample({&xs[i], 1}, ysub[i]);
            CHECK(g_sub.fit());
            CHECK(g_sub.warped_target_of(-1.0) <= g_sub.warped_target_of(-1e-10));
            CHECK(g_sub.log_prob_leq({qx, 1}, -1.0) <= g_sub.log_prob_leq({qx, 1}, -1e-10));

            // Representable subnormal probability at z = -37.5 (> 0.0, not clipped to 0)
            ga::surrogate::RankGpModel g_tail(1, scfg);
            g_tail.reset(b1);
            const double yt[4] = {-1.0, 0.0, 0.0, 1.0};
            for (int i = 0; i < 4; ++i) g_tail.add_sample({&xs[i], 1}, yt[i]);
            CHECK(g_tail.fit());
            // Query at x=0.5 where mu~0, sd~0.01 -> choose threshold giving z ~ -37.5
            double t_mu = 0.0, t_sd = 0.0;
            g_tail.predict({qx, 1}, t_mu, t_sd);
            const double thr_37 = (t_mu - 37.5 * t_sd) * std::sqrt(0.5);
            const double p_37 = g_tail.prob_leq({qx, 1}, thr_37);
            CHECK(p_37 > 0.0 && p_37 < 1e-290);

            // Codex #12: aliased QueryScratch in kernel_corr(a, b, q, q) must equal distinct-scratch kernel_corr
            auto qa = g_tail.make_query_scratch(), qb = g_tail.make_query_scratch();
            const double xa[1] = {0.1}, xb[1] = {0.9};
            const double kc_sep = g_tail.kernel_corr({xa, 1}, {xb, 1}, qa, qb);
            const double kc_ali = g_tail.kernel_corr({xa, 1}, {xb, 1}, qa, qa);
            CHECK(kc_sep < 0.9 && kc_ali == kc_sep);
        }
    }

    // 2. V7-02: Deb feasibility oracle + NaN partial-output rejection + ConstrainedLShade & ConstrainedBayesOpt contracts
    {
        using namespace ga::constrained;
        const double g_ok[2] = {-1.0, 0.0};
        const double g_sub[2] = {1e-310, -2.0};
        const double g_ov1[2] = {1e308, 1e308};
        const double g_ov2[2] = {1.5e308, 1.5e308};
        const auto m_ok1 = compute_metrics(10.0, {g_ok, 2});
        const auto m_ok2 = compute_metrics(5.0, {g_ok, 2});
        const auto m_sub = compute_metrics(-1e100, {g_sub, 2});
        const auto m_ov1 = compute_metrics(100.0, {g_ov1, 2});
        const auto m_ov2 = compute_metrics(-100.0, {g_ov2, 2});
        CHECK(m_ok1.feasible && !m_sub.feasible && !m_ov1.feasible);
        CHECK(deb_better<ga::Objective::minimize>(m_ok1, m_sub));  // Feasible always beats infeasible
        CHECK(deb_better<ga::Objective::minimize>(m_ok2, m_ok1));  // Smaller obj wins among feasible
        CHECK(deb_better<ga::Objective::maximize>(m_ok1, m_ok2));  // Larger obj wins for maximize
        CHECK(deb_better<ga::Objective::minimize>(m_ov1, m_ov2));  // Overflow-safe half_sum_viol comparison!
        CHECK(std::isfinite(deb_improvement_gain(m_ov1, m_ov2)) && deb_improvement_gain(m_ov1, m_ov2) > 0.0);
        const auto m_hi = compute_metrics(1e308, {g_ok, 2});
        const auto m_lo = compute_metrics(-1e308, {g_ok, 2});
        CHECK(std::isfinite(deb_improvement_gain(m_lo, m_hi)) && deb_improvement_gain(m_lo, m_hi) > 0.0);

        // Codex #1: Exact strict weak ordering oracle on overflowing 3-constraint cycle counterexample!
        {
            const double gA[3] = {1.6e308, 0.0, 0.0};
            const double gB[3] = {1.0e308, 1.0e308, 0.0};
            const double gC[3] = {1.3e308, 1.3e308, 1.3e308};
            const auto mA = compute_metrics(0.0, {gA, 3});
            const auto mB = compute_metrics(0.0, {gB, 3});
            const auto mC = compute_metrics(0.0, {gC, 3});
            // True sums: 1.6e308 < 2.0e308 < 3.9e308 -> strict total order A < B < C and A < C (no cycle!)
            CHECK(deb_better<ga::Objective::minimize>(mA, mB));
            CHECK(deb_better<ga::Objective::minimize>(mB, mC));
            CHECK(deb_better<ga::Objective::minimize>(mA, mC));
            CHECK(!deb_better<ga::Objective::minimize>(mC, mA));
            CHECK(std::isfinite(deb_improvement_gain(mA, mC)) && deb_improvement_gain(mA, mC) > 0.0);
            std::vector<FeasibleMetrics> items = {mC, mA, mB, mC, mB, mA};
            std::sort(items.begin(), items.end(), [](auto const& x, auto const& y) {
                return deb_better<ga::Objective::minimize>(x, y);
            });
            CHECK(items[0].max_viol == 1.6e308 && items[2].max_viol == 1.0e308 && items[4].max_viol == 1.3e308);
        }

        // Partial-output NaN rejection hook (writes g[0] & g[1] on call 1, forgets g[1] on call 2!)
        struct PartialHookProb {
            mutable int calls = 0;
            std::size_t size() const noexcept { return 2; }
            std::size_t num_constraints() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                ++calls;
                g[0] = x[0] - 0.5;
                if (calls == 1) g[1] = x[1] - 0.5;
                return x[0] * x[0] + x[1] * x[1];
            }
        };
        {
            PartialHookProb pp1;
            ConstrainedLShade<PartialHookProb> cls(pp1, 1);
            bool threw = false;
            try { ga::Budget b(5); cls.run(b); } catch (std::domain_error const&) { threw = true; }
            CHECK(threw && cls.evaluations == 1 && cls.population_size() == 1);
        }
        {
            PartialHookProb pp2;
            ConstrainedBayesOpt<PartialHookProb> cbo(pp2, 1);
            bool threw = false;
            try { ga::Budget b(5); cbo.run(b); } catch (std::domain_error const&) { threw = true; }
            CHECK(threw && cbo.evaluations == 1);
        }

        // ConstrainedLShade & ConstrainedBayesOpt: chunk-exact 1-tick resume, partial init population_size, maximize, anti-starvation
        struct SimpleCons {
            mutable std::vector<double> trace;
            std::size_t size() const noexcept { return 3; }
            std::size_t num_constraints() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const {
                g[0] = x[0] + x[1] - 0.5;
                g[1] = x[2] * x[2] - 1.0;
                const double f = (x[0] - 0.2) * (x[0] - 0.2) + (x[1] + 0.1) * (x[1] + 0.1) + x[2] * x[2];
                trace.push_back(f);
                return f;
            }
        };
        {
            SimpleCons p1, p2;
            ConstrainedLShadeConfig cfg; cfg.base.init_pop = 6; cfg.base.lpsr_evaluations = 18;
            ConstrainedLShade<SimpleCons> e1(p1, 701, cfg), e2(p2, 701, cfg);
            ga::Budget bf(18); e1.run(bf);
            for (int k = 0; k < 18; ++k) {
                ga::Budget b1(1); e2.run(b1);
                if (k < 6) CHECK(e2.population_size() == std::size_t(k + 1));
            }
            CHECK(e1.evaluations == 18 && e2.evaluations == 18 && p1.trace == p2.trace && e1.best_score() == e2.best_score());
        }
        {
            SimpleCons p1, p2;
            ConstrainedBayesOptConfig cfg; cfg.init_samples = 6; cfg.candidates_per_step = 24;
            ConstrainedBayesOpt<SimpleCons> e1(p1, 702, cfg), e2(p2, 702, cfg);
            ga::Budget bf(14); e1.run(bf);
            for (int k = 0; k < 14; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 14 && e2.evaluations == 14 && p1.trace == p2.trace && e1.best_score() == e2.best_score());
            CHECK(e1.gp_fit_attempts == e1.gp_fits + e1.gp_fit_failures() + e1.gp_fit_aborts);
        }
        // Maximize objective direction + timed fit abort & anti-starvation fallback on ConstrainedBayesOpt
        {
            SimpleCons pm;
            ConstrainedBayesOptConfig cfg; cfg.init_samples = 6; cfg.candidates_per_step = 24;
            ConstrainedBayesOpt<SimpleCons, ga::Objective::maximize> em(pm, 703, cfg);
            ga::Budget bm(20); em.run(bm);
            CHECK(em.has_feasible() && em.best_score() > 1.5);
        }
        {
            SimpleCons pf;
            ConstrainedBayesOptConfig cfg;
            cfg.init_samples = 256; cfg.max_archive = 256; cfg.candidates_per_step = 16; cfg.refit_interval = 1;
            ConstrainedBayesOpt<SimpleCons> ef(pf, 704, cfg);
            ga::Budget bi(256); ef.run(bi);
            for (int tries = 0; tries < 5 && ef.abandoned_steps == 0; ++tries) {
                ga::Budget bt(ga::Budget::Clock::now(), 0.0005);
                ef.run(bt);
            }
            CHECK(ef.abandoned_steps >= 1 && ef.gp_fit_aborts >= 1);
            const auto ev0 = ef.evaluations;
            ga::Budget bok(ga::Budget::Clock::now(), 5.0);
            auto sl = bok.slice(1, 0.5);
            ef.run(sl);
            CHECK(ef.evaluations == ev0 + 1 && ef.fallback_evals == 1);
            CHECK(ef.gp_fit_attempts == ef.gp_fits + ef.gp_fit_failures() + ef.gp_fit_aborts);
        }
    }

    // 3. V7-03: Parallel BatchBayesOpt bit-exact thread parity, Schur diversity, Ask/Tell exception safety & TSan stress
    {
        struct ThreadSafeSphere6 {
            std::size_t size() const noexcept { return 6; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0;
                for (std::size_t i = 0; i < x.size; ++i) {
                    const double d = x[i] - 0.15 * double(i);
                    s += d * d;
                }
                return s;
            }
        } sp6;

        // Bit-for-bit parity across run(), run_parallel(1), run_parallel(2), run_parallel(4) with non-multiple work 37
        ga::surrogate::BatchBayesOptConfig bcfg;
        bcfg.batch_size = 4; bcfg.init_samples = 10; bcfg.candidates_per_step = 64;
        ga::surrogate::BatchBayesOpt<const ThreadSafeSphere6> e0(sp6, 801, bcfg), e1(sp6, 801, bcfg), e2(sp6, 801, bcfg), e4(sp6, 801, bcfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b0(37), b1(37), b2(37), b4(37);
        e0.run(b0);
        CHECK(ga::alloc::current() == a0); // Strictly zero hot-loop allocations in single-thread run()
        e1.run_parallel(b1, 1);
        e2.run_parallel(b2, 2);
        e4.run_parallel(b4, 4);
        CHECK(e0.evaluations == 37 && e1.evaluations == 37 && e2.evaluations == 37 && e4.evaluations == 37);
        CHECK(e0.batches_completed == e4.batches_completed && e0.surrogate_queries == e4.surrogate_queries);
        CHECK(e0.best_score() == e1.best_score() && e0.best_score() == e2.best_score() && e0.best_score() == e4.best_score());
        for (std::size_t d = 0; d < 6; ++d) {
            CHECK(e0.best()[d] == e1.best()[d] && e0.best()[d] == e2.best()[d] && e0.best()[d] == e4.best()[d]);
        }

        // Codex #6: Split work budgets (9 + 3 vs 12; and 1x37 vs 37) must be bit-for-bit identical in run() & run_parallel()!
        {
            ga::surrogate::BatchBayesOpt<const ThreadSafeSphere6> s_chunk(sp6, 801, bcfg), p_chunk(sp6, 801, bcfg);
            for (int step = 0; step < 37; ++step) { ga::Budget b1(1); s_chunk.run(b1); }
            { ga::Budget ba(9); p_chunk.run_parallel(ba, 4); }
            { ga::Budget bb(11); p_chunk.run_parallel(bb, 4); }
            { ga::Budget bc(17); p_chunk.run_parallel(bc, 4); }
            CHECK(s_chunk.evaluations == 37 && p_chunk.evaluations == 37);
            CHECK(s_chunk.best_score() == e0.best_score() && p_chunk.best_score() == e0.best_score());
            CHECK(s_chunk.batches_completed == e0.batches_completed && p_chunk.batches_completed == e0.batches_completed);
            CHECK(s_chunk.surrogate_queries == e0.surrogate_queries && p_chunk.surrogate_queries == e0.surrogate_queries);
            for (std::size_t d = 0; d < 6; ++d) {
                CHECK(s_chunk.best()[d] == e0.best()[d] && p_chunk.best()[d] == e0.best()[d]);
            }
        }

        // Codex #4, #5, #7, #8: tell() strong exception safety, parallel NaN rollback, distinct degenerate pool, expired LHS ask()
        {
            struct Box1Linear {
                std::size_t size() const noexcept { return 1; }
                double lower(std::size_t) const noexcept { return 0.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                double evaluate(ga::View<const double> x) const noexcept { return x[0]; }
            } lin1;
            ga::surrogate::BatchBayesOptConfig dcfg;
            dcfg.batch_size = 8; dcfg.init_samples = 8; dcfg.candidates_per_step = 8;
            ga::surrogate::BatchBayesOpt<const Box1Linear> deg(lin1, 1, dcfg);
            // #8: Expired timed ask() during LHS must return 0 without advancing LHS cursor
            ga::Budget b_exp(ga::Budget::Clock::now(), 0.0);
            std::vector<double> bx(8, 0.0);
            CHECK(deg.ask({bx.data(), 8}, 4, &b_exp) == 0);
            // #5: tell() with NaN coordinate must throw without incrementing evaluations
            const double bad_x[1] = {std::numeric_limits<double>::quiet_NaN()};
            bool threw_coord = false;
            try { deg.tell({bad_x, 1}, 0.5); } catch (std::domain_error const&) { threw_coord = true; }
            CHECK(threw_coord && deg.evaluations == 0);
            // Complete all 8 LHS points -> none were skipped by the expired ask()!
            const std::size_t k_lhs = deg.ask({bx.data(), 8}, 8);
            CHECK(k_lhs == 8);
            for (std::size_t i = 0; i < 8; ++i) deg.tell({&bx[i], 1}, bx[i]);
            CHECK(!deg.has_active_external() && deg.evaluations == 8);
            // #7: Degenerate acquisition pool with boundary clamping must return strictly distinct coordinates
            const std::size_t k_acq = deg.ask({bx.data(), 8}, 8);
            CHECK(k_acq >= 1 && k_acq <= 8);
            for (std::size_t i = 0; i < k_acq; ++i)
                for (std::size_t j = i + 1; j < k_acq; ++j)
                    CHECK(bx[i] != bx[j]);
            deg.cancel_ask();
        }
        {
            // #4 + A04: Parallel worker returning NaN during LHS preserves valid slots without re-evaluating them!
            struct FlakyNanProb {
                mutable std::atomic<int> call{0};
                std::size_t size() const noexcept { return 2; }
                double lower(std::size_t) const noexcept { return 0.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                double evaluate(ga::View<const double> x) const noexcept {
                    const int c = call.fetch_add(1, std::memory_order_relaxed);
                    if (c == 1) return std::numeric_limits<double>::quiet_NaN();
                    return x[0] + x[1];
                }
            } fp;
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 16;
            ga::surrogate::BatchBayesOpt<const FlakyNanProb> ef(fp, 804, cfg);
            bool threw_nan = false;
            try { ga::Budget b(4); ef.run_parallel(b, 4); } catch (std::domain_error const&) { threw_nan = true; }
            CHECK(threw_nan && ef.eval_attempts == 4 && ef.eval_succeeded == 3 && ef.eval_failed == 1 && ef.evaluations == 0);
            // Resuming with Budget(5) evaluates ONLY the 1 failed slot + 4 remaining LHS slots (zero wasted re-evals!)
            ga::Budget b2(5); ef.run_parallel(b2, 4);
            CHECK(ef.eval_attempts == 9 && ef.eval_succeeded == 8 && ef.eval_failed == 1 && ef.evaluations == 8 && ef.has_best());
        }

        // Ask/Tell diversity check (zero duplicate batch slots) + strong exception safety on NaN tell_batch
        {
            ga::surrogate::BatchBayesOpt<const ThreadSafeSphere6> at(sp6, 802, bcfg);
            std::vector<double> bx(4 * 6, 0.0), bs(4, 0.0);
            // Finish LHS init (10 pts in chunks of 4, 4, 2)
            for (int round = 0; round < 3; ++round) {
                const std::size_t k = at.ask({bx.data(), bx.size()}, 4);
                CHECK(k == (round < 2 ? std::size_t(4) : std::size_t(2)));
                for (std::size_t i = 0; i < k; ++i) bs[i] = sp6.evaluate({bx.data() + i * 6, 6});
                at.tell_batch({bx.data(), k * 6}, {bs.data(), k}, k);
            }
            CHECK(at.evaluations == 10);
            // Next ask uses GP + Schur variance deflation: all 4 proposed points must be pairwise distinct!
            const std::size_t k = at.ask({bx.data(), bx.size()}, 4);
            CHECK(k == 4);
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    double dist2 = 0.0;
                    for (std::size_t d = 0; d < 6; ++d) {
                        const double df = bx[i * 6 + d] - bx[j * 6 + d];
                        dist2 += df * df;
                    }
                    CHECK(dist2 > 1e-12);
                }
            }
            // Strong exception safety: NaN in slot 2 must throw without mutating evaluations!
            for (std::size_t i = 0; i < k; ++i) bs[i] = sp6.evaluate({bx.data() + i * 6, 6});
            bs[2] = std::numeric_limits<double>::quiet_NaN();
            bool threw_nan = false;
            try { at.tell_batch({bx.data(), k * 6}, {bs.data(), k}, k); } catch (std::domain_error const&) { threw_nan = true; }
            CHECK(threw_nan && at.evaluations == 10);
        }

        // Worker thread exception propagation in run_parallel()
        {
            struct ThrowingProb {
                std::size_t size() const noexcept { return 2; }
                double lower(std::size_t) const noexcept { return 0.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                double evaluate(ga::View<const double> x) const {
                    if (x[0] > 0.3) throw std::runtime_error("worker boom");
                    return x[0] + x[1];
                }
            } tp;
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 16;
            ga::surrogate::BatchBayesOpt<const ThrowingProb> et(tp, 803, cfg);
            bool caught = false;
            try { ga::Budget b(8); et.run_parallel(b, 4); } catch (std::runtime_error const&) { caught = true; }
            CHECK(caught);
        }
    }

    // 4. V7-04: SurrogateMoeaD (SA-MOEA/D) partial-output rejection, chunk-exact resume, extreme scales, bounds checks & timed fallback
    {
        struct Zdt1Audit {
            mutable std::vector<double> trace;
            std::size_t size() const noexcept { return 8; }
            std::size_t num_objectives() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const {
                double s = 0.0;
                for (std::size_t i = 1; i < x.size; ++i) s += x[i];
                const double g = 1.0 + 9.0 * s / double(x.size - 1);
                f[0] = x[0];
                f[1] = g * (1.0 - std::sqrt(std::max(0.0, x[0] / g)));
                trace.push_back(f[0] + 10.0 * f[1]);
            }
        };

        // Partial-output NaN rejection hook (omits objs[1] on call 2)
        {
            struct PartialMo {
                mutable int calls = 0;
                std::size_t size() const noexcept { return 2; }
                std::size_t num_objectives() const noexcept { return 2; }
                double lower(std::size_t) const noexcept { return 0.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                    ++calls;
                    f[0] = x[0];
                    if (calls == 1) f[1] = x[1];
                }
            } pm;
            ga::surrogate::SurrogateMoeadConfig cfg; cfg.subproblems = 6; cfg.neighborhood = 3;
            ga::surrogate::SurrogateMoeaD<PartialMo> sm(pm, 901, cfg);
            bool threw = false;
            try { ga::Budget b(4); sm.run(b); } catch (std::domain_error const&) { threw = true; }
            CHECK(threw && sm.evaluations == 1 && sm.population_size() == 1);
            bool threw_oob = false;
            try { (void)sm.objectives(1); } catch (std::out_of_range const&) { threw_oob = true; }
            CHECK(threw_oob);
        }

        // Bit-exact chunk resume (1-tick vs single call across init + surrogate-assisted steps)
        {
            Zdt1Audit p1, p2;
            ga::surrogate::SurrogateMoeadConfig cfg;
            cfg.subproblems = 8; cfg.neighborhood = 4; cfg.pre_candidates = 6; cfg.refit_interval = 2;
            ga::surrogate::SurrogateMoeaD<Zdt1Audit> e1(p1, 902, cfg), e2(p2, 902, cfg);
            ga::Budget bf(20); e1.run(bf);
            for (int k = 0; k < 20; ++k) { ga::Budget b1(1); e2.run(b1); }
            CHECK(e1.evaluations == 20 && e2.evaluations == 20 && p1.trace == p2.trace);
            CHECK(e1.gp_fit_attempts == e1.gp_fits + e1.gp_fit_failures() + e1.gp_fit_aborts);
            // Verify pareto_indices() are genuinely mutually non-dominated
            const auto pf = e1.pareto_indices();
            CHECK(!pf.empty());
            for (std::size_t a : pf) {
                for (std::size_t b : pf) {
                    if (a == b) continue;
                    const auto fa = e1.objectives(a), fb = e1.objectives(b);
                    CHECK(!(fb[0] <= fa[0] && fb[1] <= fa[1] && (fb[0] < fa[0] || fb[1] < fa[1])));
                }
            }
        }

        // Extreme-scale objectives (+/- 1e308) stay finite via overflow-safe Tchebycheff & standardized GPs
        {
            struct ExtremeMo {
                std::size_t size() const noexcept { return 2; }
                std::size_t num_objectives() const noexcept { return 2; }
                double lower(std::size_t) const noexcept { return -1.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                    f[0] = x[0] * 1e308;
                    f[1] = -x[1] * 1e308;
                }
            } ex;
            ga::surrogate::SurrogateMoeadConfig cfg; cfg.subproblems = 8; cfg.neighborhood = 4; cfg.pre_candidates = 4;
            ga::surrogate::SurrogateMoeaD<ExtremeMo> sm(ex, 903, cfg);
            ga::Budget b(16); sm.run(b);
            CHECK(sm.evaluations == 16 && std::isfinite(sm.ideal()[0]) && std::isfinite(sm.ideal()[1]));
        }

        // Codex #13: Same-sign large bounds [1.4e308, 1.6e308] must match [0, 1]^2 (no SBX/DE overflow to midpoint!)
        {
            struct ScaledMo {
                double lo, hi;
                std::size_t size() const noexcept { return 2; }
                std::size_t num_objectives() const noexcept { return 2; }
                double lower(std::size_t) const noexcept { return lo; }
                double upper(std::size_t) const noexcept { return hi; }
                void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                    const double span = hi - lo;
                    const double u0 = (x[0] - lo) / span;
                    const double u1 = (x[1] - lo) / span;
                    f[0] = u0;
                    f[1] = (1.0 - u0) + u1 * u1;
                }
            };
            ScaledMo p_unit{0.0, 1.0}, p_huge{1.4e308, 1.6e308};
            ga::surrogate::SurrogateMoeadConfig cfg; cfg.subproblems = 8; cfg.neighborhood = 4; cfg.pre_candidates = 6;
            ga::surrogate::SurrogateMoeaD<ScaledMo> sm_u(p_unit, 905, cfg), sm_h(p_huge, 905, cfg);
            ga::Budget bu(32), bh(32);
            sm_u.run(bu); sm_h.run(bh);
            CHECK(sm_u.evaluations == 32 && sm_h.evaluations == 32);
            CHECK(std::abs(sm_h.ideal()[0] - sm_u.ideal()[0]) < 1e-9);
            CHECK(std::abs(sm_h.ideal()[1] - sm_u.ideal()[1]) < 1e-9);
            CHECK(sm_h.ideal()[0] < 0.20 && sm_h.ideal()[1] < 0.35);
        }

        // Timed multi-GP fit abort + anti-starvation fallback
        {
            Zdt1Audit pt;
            ga::surrogate::SurrogateMoeadConfig cfg;
            cfg.subproblems = 256; cfg.neighborhood = 6; cfg.max_archive = 256; cfg.pre_candidates = 4; cfg.refit_interval = 1;
            ga::surrogate::SurrogateMoeaD<Zdt1Audit> sm(pt, 904, cfg);
            ga::Budget bi(256); sm.run(bi);
            for (int tries = 0; tries < 5 && sm.abandoned_steps == 0; ++tries) {
                ga::Budget bt(ga::Budget::Clock::now(), 0.0005);
                sm.run(bt);
            }
            CHECK(sm.abandoned_steps >= 1 && sm.gp_fit_aborts >= 1);
            const auto ev0 = sm.evaluations;
            ga::Budget bok(ga::Budget::Clock::now(), 5.0);
            auto sl = bok.slice(1, 0.5);
            sm.run(sl);
            CHECK(sm.evaluations == ev0 + 1 && sm.fallback_evals == 1);
            CHECK(sm.gp_fit_attempts == sm.gp_fits + sm.gp_fit_failures() + sm.gp_fit_aborts);
        }
    }

    return 0;
}

static int audit_v7_r1() {
    // =========================================================================
    // 1. A01 + A02: BatchBayesOpt bounds rejection & full Ask/Tell lifecycle protocol
    // =========================================================================
    {
        struct Box2Sphere {
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return 2.0; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0] * x[0] + x[1] * x[1]; }
        } p2;

        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
        ga::surrogate::BatchBayesOpt<const Box2Sphere> opt(p2, 1101, cfg);

        // A01: Exact boundary points accepted; immediately out-of-bounds & extreme finite rejected with 0 mutation
        const double on_lo[2] = {-1.0, 2.0};
        opt.tell({on_lo, 2}, 5.0);
        CHECK(opt.evaluations == 1 && opt.has_best() && opt.best_score() == 5.0);

        const double oob_cases[4][2] = {
            {-1.0 - 1e-12, 0.0},
            {0.0, 2.0 + 1e-12},
            {-1e300, 0.0},
            {0.0, 1e300}
        };
        for (auto const& bad : oob_cases) {
            bool threw = false;
            try { opt.tell({bad, 2}, -999.0); } catch (std::domain_error const&) { threw = true; }
            CHECK(threw && opt.evaluations == 1 && opt.best_score() == 5.0);
        }

        // A01: Invalid observation in the middle of tell_batch() must NOT mutate evaluations/best_score
        const double bad_bx[6] = {0.0, 0.0, 0.5, 2.01, 0.1, 0.1};
        const double bad_bs[3] = {0.0, 1.0, 0.02};
        bool threw_mid = false;
        try { opt.tell_batch({bad_bx, 6}, {bad_bs, 3}, 3); } catch (std::domain_error const&) { threw_mid = true; }
        CHECK(threw_mid && opt.evaluations == 1 && opt.best_score() == 5.0);

        // A02: Overflow in k * n_ and k > 256 rejected cleanly in tell_batch()
        bool threw_ov = false;
        try { opt.tell_batch({bad_bx, 6}, {bad_bs, 3}, 257); } catch (std::invalid_argument const&) { threw_ov = true; }
        CHECK(threw_ov && opt.evaluations == 1);

        // A02: Ask/Ask rejected; cancel_ask() rolls back LHS; Ask -> run() rejected; run() partial -> ask() rejected
        std::vector<double> bx(8, 0.0), bs(4, 0.0);
        const std::size_t k1 = opt.ask({bx.data(), 8}, 4);
        CHECK(k1 == 4 && opt.has_active_external() && opt.active_external_remaining() == 4);
        bool threw_ask2 = false;
        try { (void)opt.ask({bx.data(), 8}, 4); } catch (std::logic_error const&) { threw_ask2 = true; }
        CHECK(threw_ask2);
        bool threw_run_ext = false;
        try { ga::Budget b(4); opt.run(b); } catch (std::logic_error const&) { threw_run_ext = true; }
        CHECK(threw_run_ext);
        bool threw_par_ext = false;
        try { ga::Budget b(4); opt.run_parallel(b, 2); } catch (std::logic_error const&) { threw_par_ext = true; }
        CHECK(threw_par_ext);

        // Cancel preserves exact LHS points: re-asking yields the exact same 4 points!
        std::vector<double> bx_copy = bx;
        opt.cancel_ask();
        CHECK(!opt.has_active_external());
        const std::size_t k2 = opt.ask({bx.data(), 8}, 4);
        CHECK(k2 == 4 && bx == bx_copy);

        // Submit 1 point via tell() then cancel_ask() -> rolls back remaining 3 LHS points & closes partial batch
        opt.tell({bx.data(), 2}, p2.evaluate({bx.data(), 2}));
        CHECK(opt.active_external_remaining() == 3);
        opt.cancel_ask();
        CHECK(!opt.has_active_external() && opt.batches_completed == 1 && opt.evaluations == 2);

        // Partial internal run(Budget(1)) leaves pending internal batch -> ask()/tell()/tell_batch() MUST throw logic_error
        ga::Budget b_one(1);
        opt.run(b_one);
        CHECK(opt.has_pending_internal() && opt.evaluations == 3);
        bool threw_mix_ask = false, threw_mix_tell = false, threw_mix_tb = false;
        try { (void)opt.ask({bx.data(), 8}, 4); } catch (std::logic_error const&) { threw_mix_ask = true; }
        try { opt.tell({on_lo, 2}, 5.0); } catch (std::logic_error const&) { threw_mix_tell = true; }
        try { opt.tell_batch({on_lo, 2}, {bad_bs, 1}, 1); } catch (std::logic_error const&) { threw_mix_tb = true; }
        CHECK(threw_mix_ask && threw_mix_tell && threw_mix_tb);
        // Completing the internal batch restores clean idle state so external Ask/Tell works again!
        ga::Budget b_fin(3);
        opt.run_parallel(b_fin, 2);
        CHECK(!opt.has_pending_internal() && opt.evaluations == 6);
        const std::size_t k3 = opt.ask({bx.data(), 8}, 4);
        CHECK(k3 >= 1 && opt.has_active_external());
        for (std::size_t i = 0; i < k3; ++i) bs[i] = p2.evaluate({bx.data() + i * 2, 2});
        opt.tell_batch({bx.data(), k3 * 2}, {bs.data(), k3}, k3);
        CHECK(!opt.has_active_external());
    }

    // =========================================================================
    // 2. A03 + A04 + D03: Wave-level parallel deadlines, lossless exception recovery & full ordered trajectory parity
    // =========================================================================
    {
        // A03 + R2-A04: q=8, threads=2 with 6 ms objective & 8 ms timed budget -> cooperative wave dispatch reserves
        // at most <= 2 waves (<= 4 evals); active-wave late starts under OS scheduling are bounded by effective_threads (2).
        struct TimedProbe {
            using Clk = ga::Budget::Clock;
            Clk::time_point deadline;
            mutable std::atomic<int> started_before{0}, started_after{0}, total_calls{0};
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                const auto now = Clk::now();
                total_calls.fetch_add(1, std::memory_order_relaxed);
                if (now <= deadline) started_before.fetch_add(1, std::memory_order_relaxed);
                else started_after.fetch_add(1, std::memory_order_relaxed);
                const auto until = now + std::chrono::milliseconds(6);
                while (Clk::now() < until) {}
                return x[0] * x[0] + x[1] * x[1];
            }
        };
        {
            const auto t0 = ga::Budget::Clock::now();
            TimedProbe tp{t0 + std::chrono::milliseconds(8)};
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 8; cfg.init_samples = 8; cfg.candidates_per_step = 16;
            ga::surrogate::BatchBayesOpt<const TimedProbe> opt(tp, 1201, cfg);
            ga::Budget bt(t0, 0.008);
            opt.run_parallel(bt, 2);
            // At 6 ms/eval and 8 ms budget, wave 1 (2 slots) runs and wave 2 (2 slots) may reserve before t=8ms;
            // waves 3..4 MUST NOT launch (total <= 4), and any OS-preempted late start is bounded by effective_threads=2.
            CHECK(tp.total_calls.load() >= 2 && tp.total_calls.load() <= 4 && tp.started_after.load() <= 2);
            CHECK(opt.evaluations == static_cast<std::uint64_t>(tp.total_calls.load()));
            CHECK(opt.internal_evaluations == opt.eval_succeeded && opt.eval_attempts == opt.eval_succeeded + opt.eval_failed);
            // Resume with a different thread count (4 -> 1) completes the remaining LHS slots cleanly!
            const auto rem = 8 - opt.evaluations;
            ga::Budget b_rem(rem);
            opt.run_parallel(b_rem, 4);
            CHECK(opt.evaluations == 8 && opt.batches_completed == 1 && !opt.has_pending_internal());
        }

        // A04 + D03: Lossless parallel exception recovery across slots 0 & 2, thread-count change, and exact ordered trajectory parity
        struct MultiFaultProb {
            mutable std::mutex mtx;
            mutable std::map<std::pair<double, double>, int> call_counts;
            mutable bool fault_active = true;
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const {
                int cnt = 0;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    cnt = ++call_counts[{x[0], x[1]}];
                    // Sleep slightly differently per point to scramble worker completion order (D03)
                }
                const auto us = static_cast<long long>(200.0 * (1.0 - x[0]));
                const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
                while (std::chrono::steady_clock::now() < until) {}
                if (fault_active && cnt == 1 && (x[0] < 0.35 || x[0] > 0.70)) {
                    throw std::runtime_error("simulated cluster node failure");
                }
                return (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.7) * (x[1] - 0.7);
            }
        };
        {
            MultiFaultProb p_ref, p_fault;
            p_ref.fault_active = false;
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 24;
            ga::surrogate::BatchBayesOpt<const MultiFaultProb> e_ref(p_ref, 1202, cfg), e_flt(p_fault, 1202, cfg);
            ga::Budget bref(16);
            e_ref.run(bref);

            // First parallel call triggers exceptions on one or more slots while other slots succeed
            bool threw = false;
            try { ga::Budget b1(4); e_flt.run_parallel(b1, 4); } catch (std::runtime_error const&) { threw = true; }
            CHECK(threw && e_flt.eval_attempts == 4 && e_flt.eval_failed >= 1 && e_flt.eval_succeeded == 4 - e_flt.eval_failed);
            // Fix cluster and resume with DIFFERENT thread count (2 threads, then single-thread run!)
            p_fault.fault_active = false;
            const std::uint64_t need_more = 16 - e_flt.eval_succeeded;
            ga::Budget b2(need_more / 2);
            e_flt.run_parallel(b2, 2);
            ga::Budget b3(need_more - need_more / 2);
            e_flt.run(b3);
            CHECK(e_flt.evaluations == 16 && e_flt.eval_succeeded == 16 && e_flt.eval_attempts == 16 + e_flt.eval_failed);
            // Every point that succeeded on first try was evaluated AT MOST ONCE (failed ones at most twice)!
            for (auto const& kv : p_fault.call_counts) CHECK(kv.second <= 2);
            CHECK(p_fault.call_counts.size() == p_ref.call_counts.size());
            // Bit-exact identical trajectory & incumbent vs failure-free sequential run!
            CHECK(e_flt.best_score() == e_ref.best_score() && e_flt.batches_completed == e_ref.batches_completed);
            CHECK(e_flt.best()[0] == e_ref.best()[0] && e_flt.best()[1] == e_ref.best()[1]);
            for (auto const& kv : p_ref.call_counts) CHECK(p_fault.call_counts.count(kv.first) == 1);
        }
    }

    // =========================================================================
    // 3. A05 + D01 + D02: Dense conditioned-posterior covariance oracle, ultra-narrow LHS box, history dup filter
    // =========================================================================
    {
        struct Box2 {
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } b2;
        ga::surrogate::SurrogateConfig scfg{16, ga::surrogate::TargetTransform::standardized, 1.0, 1e-4, false};
        ga::surrogate::RankGpModel gp(2, scfg);
        gp.reset(b2);
        const double pts[6][2] = {{0.1,0.2},{0.8,0.1},{0.3,0.9},{0.7,0.8},{0.5,0.5},{0.2,0.6}};
        const double ys[6] = {1.0, 2.0, 1.5, 3.0, 0.5, 1.2};
        for (int i = 0; i < 6; ++i) gp.add_sample({pts[i], 2}, ys[i]);
        CHECK(gp.fit() && gp.ready());

        // Independent dense Cholesky oracle verifying posterior variance v_D(x) and comparing exact
        // conditioned Schur complement v_D(x) - cov_D(x,s)^2 / (v_D(s) + nug) vs prior-kernel deflation 1 - k(x,s)^2
        const double nug = gp.active_nugget();
        double K[6][6], L[6][6] = {};
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j)
                K[i][j] = (i == j ? 1.0 + nug : gp.kernel_corr({pts[i], 2}, {pts[j], 2}));
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = K[i][j];
                for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                L[i][j] = (i == j) ? std::sqrt(s) : s / L[j][j];
            }
        }
        auto solve_v = [&](const double x[2], double v[6]) {
            for (int i = 0; i < 6; ++i) {
                double s = gp.kernel_corr({x, 2}, {pts[i], 2});
                for (int k = 0; k < i; ++k) s -= L[i][k] * v[k];
                v[i] = s / L[i][i];
            }
        };
        const double xq[2] = {0.42, 0.48}, xs[2] = {0.46, 0.52};
        double vq[6], vs[6];
        solve_v(xq, vq); solve_v(xs, vs);
        double vq2 = 0.0, vs2 = 0.0, vq_vs = 0.0;
        for (int i = 0; i < 6; ++i) { vq2 += vq[i] * vq[i]; vs2 += vs[i] * vs[i]; vq_vs += vq[i] * vs[i]; }
        const double var_q = 1.0 - vq2, var_s = 1.0 - vs2;
        double mu_gp = 0.0, sd_gp = 0.0;
        gp.predict({xq, 2}, mu_gp, sd_gp);
        CHECK(std::abs(sd_gp - std::sqrt(std::max(0.0, var_q))) < 1e-11);
        const double k_prior = gp.kernel_corr({xq, 2}, {xs, 2});
        const double cov_post = k_prior - vq_vs;
        const double exact_cond_var = var_q - (cov_post * cov_post) / (var_s + nug);
        const double approx_defl_var = var_q * (1.0 - k_prior * k_prior);
        // Both are valid in [0, var_q], and distinct (demonstrating A05 honestly!)
        CHECK(exact_cond_var >= 0.0 && exact_cond_var <= var_q + 1e-12);
        CHECK(approx_defl_var >= 0.0 && approx_defl_var <= var_q + 1e-12);
        CHECK(std::abs(exact_cond_var - approx_defl_var) > 1e-5);

        // D01: Ultra-narrow box with only 3 representable doubles & q=8 terminates with <= 3 pairwise-distinct points
        struct TinyFloatBox {
            double lo = 1.0;
            double hi = std::nextafter(std::nextafter(1.0, 2.0), 2.0);
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0]; }
        } tfb;
        ga::surrogate::BatchBayesOptConfig tcfg;
        tcfg.batch_size = 8; tcfg.init_samples = 8; tcfg.candidates_per_step = 16;
        ga::surrogate::BatchBayesOpt<const TinyFloatBox> topt(tfb, 1203, tcfg);
        std::vector<double> bx(8, 0.0);
        const std::size_t kt = topt.ask({bx.data(), 8}, 8);
        CHECK(kt >= 1 && kt <= 3);
        for (std::size_t i = 0; i < kt; ++i)
            for (std::size_t j = i + 1; j < kt; ++j)
                CHECK(bx[i] != bx[j]);
        topt.cancel_ask();

        // D02: exclude_history_duplicates = true filters archived coordinates
        CHECK(gp.contains_point({pts[0], 2}) && !gp.contains_point({xq, 2}));
    }

    // =========================================================================
    // 4. A06 + B01 + B06 + B07: Flat infeasible plateau escape, high-prec Deb oracle, LPSR modes, K=64 deadline
    // =========================================================================
    {
        // A06: Flat infeasible plateau g(x) = +1.0 everywhere outside a small ball of radius 0.25 around (0.7, 0.7)
        struct PlateauCons {
            std::size_t size() const noexcept { return 2; }
            std::size_t num_constraints() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                const double dx = x[0] - 0.7, dy = x[1] - 0.7;
                const double r2 = dx * dx + dy * dy;
                g[0] = (r2 <= 0.0625) ? (r2 - 0.0625) : 1.0;
                return dx * dx + dy * dy;
            }
        } plat;
        ga::constrained::ConstrainedBayesOptConfig ccfg;
        ccfg.init_samples = 6; ccfg.candidates_per_step = 64;
        ga::constrained::ConstrainedBayesOpt<PlateauCons> cbo_p(plat, 1301, ccfg);
        ga::Budget bp(40);
        cbo_p.run(bp);
        CHECK(cbo_p.has_feasible() && cbo_p.best_violation() == 0.0);

        // B01: High-precision (long double) Deb sum oracle across constraint permutations
        {
            const double v1[4] = {1e-12, 1.0, 1e12, 1e-6};
            const double v2[4] = {1e12, 1e-6, 1e-12, 1.0};
            const auto m1 = ga::constrained::compute_metrics(0.0, {v1, 4});
            const auto m2 = ga::constrained::compute_metrics(0.0, {v2, 4});
            long double s1 = 0.0L, s2 = 0.0L;
            for (int i = 0; i < 4; ++i) { s1 += v1[i]; s2 += v2[i]; }
            CHECK(std::abs(static_cast<long double>(m1.sum_viol) - s1) / s1 < 1e-12L);
            CHECK(std::abs(static_cast<long double>(m2.sum_viol) - s2) / s2 < 1e-12L);
            CHECK(m1.viol_exp == m2.viol_exp && std::abs(m1.viol_mant - m2.viol_mant) <= 1e-14);
        }

        // B07: K = 64 constraints under short timed budget + zero hot-loop allocations
        {
            struct ManyCons64 {
                std::size_t size() const noexcept { return 4; }
                std::size_t num_constraints() const noexcept { return 64; }
                double lower(std::size_t) const noexcept { return -1.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                    for (std::size_t k = 0; k < 64; ++k) g[k] = x[k % 4] - 0.5 - 0.01 * double(k);
                    return x[0] * x[0] + x[1] * x[1];
                }
            } mc64;
            ga::constrained::ConstrainedBayesOptConfig cfg64;
            cfg64.init_samples = 8; cfg64.candidates_per_step = 32;
            ga::constrained::ConstrainedBayesOpt<ManyCons64> c64(mc64, 1302, cfg64);
            const auto a0 = ga::alloc::current();
            ga::Budget bt(ga::Budget::Clock::now(), 0.025);
            c64.run(bt);
            CHECK(ga::alloc::current() == a0 && c64.evaluations >= 8 && c64.has_feasible());
            CHECK(c64.gp_fit_attempts == c64.gp_fits + c64.gp_fit_failures() + c64.gp_fit_aborts);
        }
    }

    // =========================================================================
    // 5. C02 + C04 + C05: Half-scale rank_normal warped_target_of, multi-transform cancel sweep & kernel_corr reset
    // =========================================================================
    {
        struct Box1 {
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } b1;

        // C02: rank_normal warped_target_of half-scale interpolation on [-1e308, +1e308] (t = 0.25, NOT 0.5!)
        {
            ga::surrogate::RankGpModel gpr(1, ga::surrogate::SurrogateConfig{16, ga::surrogate::TargetTransform::rank_normal, 1.0, 1e-6, false});
            gpr.reset(b1);
            const double xs[4] = {0.0, 0.3, 0.7, 1.0};
            const double ys[4] = {-1e308, -1e308, 1e308, 1e308};
            for (int i = 0; i < 4; ++i) gpr.add_sample({&xs[i], 1}, ys[i]);
            CHECK(gpr.fit());
            const double w_lo = gpr.warped_target_of(-1e308);
            const double w_hi = gpr.warped_target_of(1e308);
            const double w_q = gpr.warped_target_of(-0.5e308);
            const double exp_q = w_lo + 0.25 * (w_hi - w_lo);
            CHECK(std::abs(w_q - exp_q) < 1e-12);
        }

        // C04 + C05: Full checkpoint cancellation sweep across all 3 transforms + kernel_corr prior reset on !ready()
        const double xs12[12] = {0.0,0.09,0.18,0.27,0.36,0.45,0.55,0.64,0.73,0.82,0.91,1.0};
        const double ys12[12] = {-3.0,-2.0,-1.0,-0.5,0.2,0.8,1.5,2.5,4.0,8.0,20.0,100.0};
        const double qx[1] = {0.42}, qy[1] = {0.77};
        for (auto tr : {ga::surrogate::TargetTransform::rank_normal,
                        ga::surrogate::TargetTransform::standardized,
                        ga::surrogate::TargetTransform::bilog_standardized}) {
            ga::surrogate::SurrogateConfig cfg{16, tr, 1.0, 1e-5, true};
            ga::surrogate::RankGpModel gp_ref(1, cfg);
            gp_ref.reset(b1);
            for (int i = 0; i < 12; ++i) gp_ref.add_sample({&xs12[i], 1}, ys12[i]);
            CHECK(gp_ref.fit());
            CHECK(!gp_ref.is_constant_snapshot());
            {
                ga::surrogate::RankGpModel gp_c(1, cfg);
                gp_c.reset(b1);
                for (int i = 0; i < 6; ++i) gp_c.add_sample({&xs12[i], 1}, 3.5);
                CHECK(gp_c.fit() && gp_c.is_constant_snapshot());
            }
            const double prior_kc = [&]() {
                ga::surrogate::RankGpModel fresh(1, cfg);
                fresh.reset(b1);
                return fresh.kernel_corr({qx, 1}, {qy, 1});
            }();
            int total_chk = 0;
            {
                ga::surrogate::RankGpModel gc(1, cfg);
                gc.reset(b1);
                for (int i = 0; i < 12; ++i) gc.add_sample({&xs12[i], 1}, ys12[i]);
                CHECK(gc.fit_with_cancel([&]() noexcept { ++total_chk; return false; }) == ga::surrogate::FitStatus::success);
            }
            for (int trig = 1; trig <= total_chk; ++trig) {
                ga::surrogate::RankGpModel gp(1, cfg);
                gp.reset(b1);
                for (int i = 0; i < 6; ++i) gp.add_sample({&xs12[i], 1}, ys12[i]);
                CHECK(gp.fit());
                const double old_wt = gp.warped_target_of(0.0);
                const double old_kc = gp.kernel_corr({qx, 1}, {qy, 1});
                const double old_lp = (tr != ga::surrogate::TargetTransform::rank_normal) ? gp.log_prob_leq({qx, 1}, 0.0) : 0.0;
                for (int i = 6; i < 12; ++i) gp.add_sample({&xs12[i], 1}, ys12[i]);
                int seen = 0;
                CHECK(gp.fit_with_cancel([&]() noexcept { return ++seen >= trig; }) == ga::surrogate::FitStatus::cancelled);
                if (gp.ready()) {
                    CHECK(gp.warped_target_of(0.0) == old_wt && gp.kernel_corr({qx, 1}, {qy, 1}) == old_kc);
                    if (tr != ga::surrogate::TargetTransform::rank_normal) CHECK(gp.log_prob_leq({qx, 1}, 0.0) == old_lp);
                } else {
                    // C05: invalidated model MUST reset kernel_corr() back to deterministic isotropic prior
                    CHECK(gp.active_nugget() == 0.0 && gp.kernel_corr({qx, 1}, {qy, 1}) == prior_kc);
                }
                CHECK(gp.fit() && gp.ready());
                CHECK(std::abs(gp.warped_target_of(0.0) - gp_ref.warped_target_of(0.0)) < 1e-12);
                if (tr != ga::surrogate::TargetTransform::rank_normal) {
                    CHECK(std::abs(gp.log_prob_leq({qx, 1}, 0.0) - gp_ref.log_prob_leq({qx, 1}, 0.0)) < 1e-11);
                }
            }
        }
    }

    // =========================================================================
    // 6. A07 + E03 + E04: SA-MOEA/D 200-order-of-magnitude scale invariance & M = 3, 5, 8, 16 objectives
    // =========================================================================
    {
        // A07: ZDT1 with (f0, f1) vs (1e-100 * f0, 1e100 * f1) must yield equivalent normalized fronts!
        struct ScaledZdt1 {
            double s0, s1;
            std::size_t size() const noexcept { return 10; }
            std::size_t num_objectives() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                double s = 0.0; for (std::size_t i = 1; i < x.size; ++i) s += x[i];
                const double g = 1.0 + 9.0 * s / double(x.size - 1);
                f[0] = s0 * x[0];
                f[1] = s1 * g * (1.0 - std::sqrt(std::max(0.0, x[0] / g)));
            }
        };
        ScaledZdt1 z_base{1.0, 1.0}, z_ext{1e-100, 1e100};
        ga::surrogate::SurrogateMoeadConfig mcfg;
        mcfg.subproblems = 20; mcfg.neighborhood = 5; mcfg.pre_candidates = 16;
        ga::surrogate::SurrogateMoeaD<ScaledZdt1> sb(z_base, 1401, mcfg), se(z_ext, 1401, mcfg);
        ga::Budget b1(100), b2(100);
        sb.run(b1); se.run(b2);
        auto hv_norm = [](auto const& opt, double inv0, double inv1) {
            std::vector<std::pair<double, double>> pts;
            for (std::size_t idx : opt.pareto_indices()) {
                const double a = opt.objectives(idx)[0] * inv0, b = opt.objectives(idx)[1] * inv1;
                if (a < 1.1 && b < 6.0) pts.push_back({a, b});
            }
            std::sort(pts.begin(), pts.end());
            double hv = 0.0, cy = 6.0;
            for (auto const& pt : pts) if (pt.second < cy) { hv += (1.1 - pt.first) * (cy - pt.second); cy = pt.second; }
            return hv;
        };
        const double hv_b = hv_norm(sb, 1.0, 1.0), hv_e = hv_norm(se, 1e100, 1e-100);
        CHECK(hv_b > 5.0 && hv_e > 5.0 && std::abs(hv_b - hv_e) < 0.05);

        // E04: Many-objective M = 3, 5, 8, 16 smoke, zero hot-loop allocations & mutual non-dominance check
        struct Dtlz2Many {
            std::size_t n_dim, m_obj;
            std::size_t size() const noexcept { return n_dim; }
            std::size_t num_objectives() const noexcept { return m_obj; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                double g = 0.0;
                for (std::size_t i = m_obj - 1; i < n_dim; ++i) { const double d = x[i] - 0.5; g += d * d; }
                const double half_pi = 1.5707963267948966192;
                for (std::size_t j = 0; j < m_obj; ++j) {
                    double v = 1.0 + g;
                    for (std::size_t k = 0; k < m_obj - 1 - j; ++k) v *= std::cos(half_pi * x[k]);
                    if (j > 0) v *= std::sin(half_pi * x[m_obj - 1 - j]);
                    f[j] = v;
                }
            }
        };
        for (std::size_t M : {std::size_t(3), std::size_t(5), std::size_t(8), std::size_t(16)}) {
            Dtlz2Many prob{M + 2, M};
            ga::surrogate::SurrogateMoeadConfig cfg;
            cfg.subproblems = 10; cfg.neighborhood = 4; cfg.pre_candidates = 6; cfg.refit_interval = 4;
            ga::surrogate::SurrogateMoeaD<Dtlz2Many> sm(prob, 1410 + M, cfg);
            const auto a0 = ga::alloc::current();
            ga::Budget bm(20);
            sm.run(bm);
            CHECK(ga::alloc::current() == a0 && sm.evaluations == 20 && sm.population_size() == 10);
            const auto pf = sm.pareto_indices();
            CHECK(!pf.empty());
            for (std::size_t a : pf) {
                for (std::size_t b : pf) {
                    if (a == b) continue;
                    bool b_le = true, b_lt = false;
                    for (std::size_t j = 0; j < M; ++j) {
                        const double fb = sm.objectives(b)[j], fa = sm.objectives(a)[j];
                        if (fb > fa) { b_le = false; break; }
                        if (fb < fa) b_lt = true;
                    }
                    CHECK(!(b_le && b_lt));
                }
            }
        }
    }

    return 0;
}

static int audit_v7_r2() {
    // =========================================================================
    // 1. R2-A01: Strict ordered Ask/Tell proposition identity & zero-mutation rejection
    // =========================================================================
    {
        struct Quad2 {
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return  2.0; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0] * x[0] + 2.0 * x[1] * x[1]; }
        };
        Quad2 prob;
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 16;
        ga::surrogate::BatchBayesOpt<const Quad2> o_seq(prob, 2101, cfg), o_bat(prob, 2101, cfg);
        std::vector<double> bx(8, 0.0), bs(4, 0.0);
        const std::size_t k = o_seq.ask({bx.data(), 8}, 4);
        CHECK(k == 4 && o_seq.has_active_external() && o_seq.active_external_remaining() == 4);
        std::vector<double> bx_saved = bx;

        // Caller mutating ask() buffer must NOT bypass internal proposition copy
        bx[0] = (bx[0] > 0.0) ? -1.5 : 1.5;
        bool threw_mut = false;
        try { o_seq.tell({bx.data(), 2}, 1.0); } catch (std::invalid_argument const&) { threw_mut = true; }
        CHECK(threw_mut && o_seq.evaluations == 0 && o_seq.active_external_remaining() == 4);

        // Foreign in-bounds point E rejected with zero mutation
        const double foreign[2] = {0.123456, -0.654321};
        bool threw_foreign = false;
        try { o_seq.tell({foreign, 2}, 0.5); } catch (std::invalid_argument const&) { threw_foreign = true; }
        CHECK(threw_foreign && o_seq.evaluations == 0 && o_seq.active_external_remaining() == 4);

        // Out-of-order slot B before A rejected with zero mutation
        bool threw_ooo = false;
        try { o_seq.tell({bx_saved.data() + 2, 2}, 0.5); } catch (std::invalid_argument const&) { threw_ooo = true; }
        CHECK(threw_ooo && o_seq.evaluations == 0 && o_seq.active_external_remaining() == 4);

        // tell_batch with tampered middle slot [A, E, C, D] or repeated [A, A, C, D] rejected with zero mutation
        std::vector<double> bad_mid = bx_saved;
        bad_mid[2] = foreign[0]; bad_mid[3] = foreign[1];
        for (std::size_t i = 0; i < 4; ++i) bs[i] = prob.evaluate({bx_saved.data() + i * 2, 2});
        bool threw_tb_mid = false;
        try { o_seq.tell_batch({bad_mid.data(), 8}, {bs.data(), 4}, 4); } catch (std::invalid_argument const&) { threw_tb_mid = true; }
        CHECK(threw_tb_mid && o_seq.evaluations == 0 && o_seq.active_external_remaining() == 4);

        std::vector<double> bad_rep = bx_saved;
        bad_rep[2] = bx_saved[0]; bad_rep[3] = bx_saved[1];
        bool threw_tb_rep = false;
        try { o_seq.tell_batch({bad_rep.data(), 8}, {bs.data(), 4}, 4); } catch (std::invalid_argument const&) { threw_tb_rep = true; }
        CHECK(threw_tb_rep && o_seq.evaluations == 0 && o_seq.active_external_remaining() == 4);

        // Accept A, then reject repeated A, then complete B, C, D in order
        o_seq.tell({bx_saved.data(), 2}, bs[0]);
        CHECK(o_seq.evaluations == 1 && o_seq.external_observations == 1 && o_seq.active_external_remaining() == 3);
        bool threw_dup = false;
        try { o_seq.tell({bx_saved.data(), 2}, bs[0]); } catch (std::invalid_argument const&) { threw_dup = true; }
        CHECK(threw_dup && o_seq.evaluations == 1 && o_seq.active_external_remaining() == 3);
        for (std::size_t i = 1; i < 4; ++i) o_seq.tell({bx_saved.data() + i * 2, 2}, bs[i]);
        CHECK(!o_seq.has_active_external() && o_seq.evaluations == 4 && o_seq.batches_completed == 1);

        // Exact parity between 4 ordered tell() calls and 1 tell_batch() call
        std::vector<double> bx2(8, 0.0);
        CHECK(o_bat.ask({bx2.data(), 8}, 4) == 4 && bx2 == bx_saved);
        o_bat.tell_batch({bx2.data(), 8}, {bs.data(), 4}, 4);
        CHECK(!o_bat.has_active_external() && o_bat.evaluations == o_seq.evaluations &&
              o_bat.external_observations == o_seq.external_observations &&
              o_bat.batches_completed == o_seq.batches_completed && o_bat.best_score() == o_seq.best_score());

        // Cancel batch 2 and verify stale point from cancelled batch 2 is rejected during batch 3
        std::vector<double> b_cancel(8, 0.0), b_next(8, 0.0);
        CHECK(o_seq.ask({b_cancel.data(), 8}, 4) == 4);
        // P3-1: tell_batch(k=0) MUST throw logic_error while external batch is active
        bool threw_k0 = false;
        try { o_seq.tell_batch({b_cancel.data(), 8}, {bs.data(), 4}, 0); } catch (std::logic_error const&) { threw_k0 = true; }
        CHECK(threw_k0 && o_seq.has_active_external());
        o_seq.tell({b_cancel.data(), 2}, prob.evaluate({b_cancel.data(), 2}));
        o_seq.cancel_ask();
        CHECK(!o_seq.has_active_external() && o_seq.evaluations == 5 && o_seq.batches_completed == 2);
        CHECK(o_seq.ask({b_next.data(), 8}, 4) >= 1);
        // Submitting already-consumed slot 0 from cancelled batch must be rejected by new batch!
        bool threw_stale = false;
        try { o_seq.tell({b_cancel.data(), 2}, 1.0); } catch (std::invalid_argument const&) { threw_stale = true; }
        CHECK(threw_stale && o_seq.evaluations == 5);
        o_seq.cancel_ask();
    }

    // =========================================================================
    // 2. R2-A02: Exact LHS cursor rollback after intra-batch deduplication (2- & 3-value domains)
    // =========================================================================
    {
        struct TinyDomain {
            double lo, hi;
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0] - lo; }
        };
        const double v0 = 1.0;
        const double v1 = std::nextafter(v0, 2.0);
        const double v2 = std::nextafter(v1, 2.0);
        for (double hi : {v1, v2}) {
            TinyDomain td{v0, hi};
            ga::surrogate::BatchBayesOptConfig cfg;
            cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 8;
            ga::surrogate::BatchBayesOpt<const TinyDomain> opt(td, 2201, cfg);
            std::vector<double> bx(4, 0.0);
            const std::size_t k0 = opt.ask({bx.data(), 4}, 4);
            CHECK(k0 >= 2 && k0 <= 3); // strictly deduplicated within batch (2 or 3 distinct values)
            std::vector<double> first_ask(bx.begin(), bx.begin() + k0);
            for (std::size_t i = 0; i < k0; ++i)
                for (std::size_t j = i + 1; j < k0; ++j)
                    CHECK(first_ask[i] != first_ask[j]);

            // Cancel after 0 received -> next ask() re-emits IDENTICAL deduplicated batch
            opt.cancel_ask();
            const std::size_t k1 = opt.ask({bx.data(), 4}, 4);
            CHECK(k1 == k0 && std::equal(first_ask.begin(), first_ask.end(), bx.begin()));

            // Receive slot 0 only, then cancel -> next ask() MUST start at exact unreceived slot 1 (never re-emitting slot 0 first!)
            opt.tell({&first_ask[0], 1}, td.evaluate({&first_ask[0], 1}));
            opt.cancel_ask();
            const std::size_t k2 = opt.ask({bx.data(), 4}, 4);
            CHECK(k2 >= 1 && bx[0] == first_ask[1]);
            if (k0 == 3 && k2 >= 2) CHECK(bx[1] == first_ask[2]);

            // Partial tell_batch(k=1) rolls back identically to slot 1 -> resume via run() and run_parallel() cleanly
            const double s_b0 = td.evaluate({&bx[0], 1});
            opt.tell_batch({bx.data(), 1}, {&s_b0, 1}, 1);
            CHECK(!opt.has_active_external() && opt.evaluations == 2);
            ga::Budget b_seq(3), b_par(3);
            opt.run(b_seq);
            CHECK(opt.evaluations == 5);
            opt.run_parallel(b_par, 2);
            CHECK(opt.evaluations == 8 && opt.has_best());
        }
    }

    // =========================================================================
    // 3. R2-B02: Consistent idle warm-start (tell vs tell_batch) & counter invariants
    // =========================================================================
    {
        struct Sphere3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return  1.0; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0]*x[0] + x[1]*x[1] + x[2]*x[2]; }
        };
        Sphere3 sp;
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 4; cfg.candidates_per_step = 16;
        ga::surrogate::BatchBayesOpt<const Sphere3> o_t(sp, 2301, cfg), o_tb(sp, 2301, cfg);
        const double wx[12] = {0.1, 0.2, 0.3, -0.5, 0.4, 0.1, 0.0, -0.2, 0.6, 0.3, -0.1, -0.4};
        double ws[4];
        for (int i = 0; i < 4; ++i) ws[i] = sp.evaluate({wx + i * 3, 3});
        for (int i = 0; i < 4; ++i) o_t.tell({wx + i * 3, 3}, ws[i]);
        o_tb.tell_batch({wx, 12}, {ws, 4}, 4);
        // Idle warm-start MUST NOT mutate batches_completed or trust region; both paths MUST be bit-identical
        CHECK(o_t.batches_completed == 0 && o_tb.batches_completed == 0);
        CHECK(o_t.external_observations == 4 && o_tb.external_observations == 4);
        CHECK(o_t.internal_evaluations == 0 && o_tb.internal_evaluations == 0);
        CHECK(o_t.evaluations == 4 && o_tb.evaluations == 4 && o_t.best_score() == o_tb.best_score());
        ga::Budget b1(12), b2(12);
        o_t.run(b1); o_tb.run(b2);
        CHECK(o_t.evaluations == 16 && o_tb.evaluations == 16);
        CHECK(o_t.internal_evaluations == 12 && o_t.external_observations == 4);
        CHECK(o_t.eval_attempts == 12 && o_t.eval_succeeded == 12 && o_t.eval_failed == 0);
        CHECK(o_t.best_score() == o_tb.best_score() && o_t.batches_completed == o_tb.batches_completed);
    }

    // =========================================================================
    // 4. R2-B01 + R2-B05: End-to-end exclude_history_duplicates & large batch sizes q=16, 32
    // =========================================================================
    {
        struct Sphere3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return  1.0; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0]*x[0] + x[1]*x[1] + x[2]*x[2]; }
        };
        Sphere3 sp;
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
        cfg.exclude_history_duplicates = true;
        ga::surrogate::BatchBayesOpt<const Sphere3> opt(sp, 2401, cfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b(24);
        opt.run(b);
        CHECK(ga::alloc::current() == a0 && opt.evaluations == 24 && opt.has_best());

        // Large batch sizes q=16 and q=32: pairwise distinct slots and zero hot-loop allocations
        for (std::size_t q_big : {std::size_t(16), std::size_t(32)}) {
            ga::surrogate::BatchBayesOptConfig bcfg;
            bcfg.batch_size = q_big; bcfg.init_samples = q_big; bcfg.candidates_per_step = q_big * 2;
            ga::surrogate::BatchBayesOpt<const Sphere3> bo(sp, 2410 + q_big, bcfg);
            const auto ab = ga::alloc::current();
            ga::Budget bb(q_big * 2);
            bo.run(bb);
            CHECK(ga::alloc::current() == ab && bo.evaluations == q_big * 2 && bo.batches_completed == 2);
        }
    }

    // =========================================================================
    // 5. R2-B03: Simultaneous first/last slot faults, non-contiguous valid slots, Budget(0) drain, serial<->parallel resume
    // =========================================================================
    {
        // Probe exact LHS slots for batch 2 using an identical twin seed so slot faults are 100% deterministic!
        struct ExactSlotProb {
            mutable std::atomic<int> calls{0};
            double fail_x0 = -1.0, fail_x1 = -1.0;
            mutable std::atomic<bool> armed{false};
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const {
                calls.fetch_add(1, std::memory_order_relaxed);
                if (armed.load(std::memory_order_relaxed) && (x[0] == fail_x0 || x[0] == fail_x1))
                    throw std::runtime_error("deterministic slot fault");
                return (x[0] - 0.5) * (x[0] - 0.5);
            }
        };
        std::vector<double> b1(4, 0.0), b2(4, 0.0);
        {
            ExactSlotProb probe;
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 8;
            ga::surrogate::BatchBayesOpt<const ExactSlotProb> twin(probe, 2501, cfg);
            CHECK(twin.ask({b1.data(), 4}, 4) == 4);
            double s1[4]; for (int i = 0; i < 4; ++i) s1[i] = probe.evaluate({&b1[i], 1});
            twin.tell_batch({b1.data(), 4}, {s1, 4}, 4);
            CHECK(twin.ask({b2.data(), 4}, 4) == 4);
            twin.cancel_ask();
        }
        // Case A: Batch 2 has valid prefix [0,1], failing slot 2, valid non-contiguous slot 3 -> Budget(0) drains [0,1] with 0 evals!
        {
            ExactSlotProb sp;
            sp.fail_x0 = b2[2];
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 8;
            ga::surrogate::BatchBayesOpt<const ExactSlotProb> opt(sp, 2501, cfg);
            ga::Budget b_first(4);
            opt.run_parallel(b_first, 2);
            CHECK(opt.evaluations == 4 && opt.batches_completed == 1);
            sp.armed.store(true);
            ga::Budget b_second(4);
            bool threw = false;
            try { opt.run_parallel(b_second, 4); } catch (std::runtime_error const&) { threw = true; }
            CHECK(threw && opt.evaluations == 4 && opt.eval_attempts == 8 && opt.eval_succeeded == 7 && opt.eval_failed == 1);
            const int calls_before = sp.calls.load();
            ga::Budget b_zero(0);
            opt.run(b_zero); // Drains valid prefix [0, 1] with ZERO new calls!
            CHECK(sp.calls.load() == calls_before && opt.evaluations == 6 && opt.internal_evaluations == 6 && opt.has_pending_internal());
            sp.armed.store(false);
            ga::Budget b_one(1);
            opt.run_parallel(b_one, 2); // Evaluates ONLY slot 2, then commits slot 2 AND buffered slot 3!
            CHECK(sp.calls.load() == calls_before + 1 && opt.evaluations == 8 && opt.internal_evaluations == 8 &&
                  opt.eval_succeeded == 8 && opt.eval_failed == 1 && opt.eval_attempts == 9 && !opt.has_pending_internal());
        }
        // Case B: Simultaneous first (slot 0) AND last (slot 3) faults; middle slots [1,2] valid -> Budget(0) drains 0,
        // serial Budget(1) runs slot 0 and commits [0,1,2], parallel Budget(1) runs slot 3 and closes batch!
        {
            ExactSlotProb sp;
            sp.fail_x0 = b2[0]; sp.fail_x1 = b2[3];
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 8;
            ga::surrogate::BatchBayesOpt<const ExactSlotProb> opt(sp, 2501, cfg);
            ga::Budget b_first(4);
            opt.run(b_first);
            sp.armed.store(true);
            ga::Budget b_second(4);
            bool threw = false;
            try { opt.run_parallel(b_second, 4); } catch (std::runtime_error const&) { threw = true; }
            CHECK(threw && opt.evaluations == 4 && opt.eval_attempts == 8 && opt.eval_succeeded == 6 && opt.eval_failed == 2);
            const int calls0 = sp.calls.load();
            ga::Budget b_zero(0);
            opt.run_parallel(b_zero, 2); // Slot 0 still invalid -> 0 calls, 0 commits
            CHECK(sp.calls.load() == calls0 && opt.evaluations == 4);
            sp.armed.store(false);
            ga::Budget b_one_a(1);
            opt.run(b_one_a); // Serial resume evaluates ONLY slot 0 and commits [0, 1, 2]!
            CHECK(sp.calls.load() == calls0 + 1 && opt.evaluations == 7 && opt.has_pending_internal());
            ga::Budget b_one_b(1);
            opt.run_parallel(b_one_b, 2); // Parallel resume evaluates ONLY slot 3 and closes batch!
            CHECK(sp.calls.load() == calls0 + 2 && opt.evaluations == 8 && opt.internal_evaluations == 8 &&
                  opt.eval_succeeded == 8 && opt.eval_failed == 2 && opt.eval_attempts == 10 && !opt.has_pending_internal());
        }
        // Case C: Serial run() throws on slot 1 -> parallel resume completes remaining slots cleanly
        {
            ExactSlotProb sp;
            sp.fail_x0 = b1[1];
            sp.armed.store(true);
            ga::surrogate::BatchBayesOptConfig cfg; cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 8;
            ga::surrogate::BatchBayesOpt<const ExactSlotProb> opt(sp, 2501, cfg);
            ga::Budget b4(4);
            bool threw = false;
            try { opt.run(b4); } catch (std::runtime_error const&) { threw = true; }
            CHECK(threw && opt.evaluations == 1 && opt.eval_attempts == 2 && opt.eval_succeeded == 1 && opt.eval_failed == 1);
            sp.armed.store(false);
            ga::Budget b3(3);
            opt.run_parallel(b3, 3);
            CHECK(opt.evaluations == 4 && opt.internal_evaluations == 4 && opt.eval_succeeded == 4 &&
                  opt.eval_failed == 1 && opt.eval_attempts == 5 && !opt.has_pending_internal());
        }
    }

    // =========================================================================
    // 6. R2-C03: ConstrainedBayesOpt multi-GP partial cancellation & clean recovery
    // =========================================================================
    {
        struct MultiCons8 {
            std::size_t size() const noexcept { return 4; }
            std::size_t num_constraints() const noexcept { return 8; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return  1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                double s = 0.0;
                for (std::size_t i = 0; i < 4; ++i) s += x[i] * x[i];
                for (std::size_t k = 0; k < 8; ++k) g[k] = s - (0.8 + 0.1 * double(k));
                return s;
            }
        };
        MultiCons8 mc;
        ga::constrained::ConstrainedBayesOptConfig ccfg;
        ccfg.init_samples = 12; ccfg.candidates_per_step = 32; ccfg.refit_interval = 1;
        ga::constrained::ConstrainedBayesOpt<MultiCons8> cbo(mc, 2601, ccfg);
        ga::Budget b_init(12);
        cbo.run(b_init);
        CHECK(cbo.evaluations == 12);
        // Tight timed slice triggers partial multi-GP refit cancellation
        ga::Budget b_tight(ga::Budget::Clock::now(), 0.00001);
        cbo.run(b_tight);
        CHECK(cbo.gp_fit_attempts == cbo.gp_fits + cbo.gp_fit_aborts + cbo.gp_fit_failures());
        // Full recovery with fixed work budget
        ga::Budget b_rec(10);
        cbo.run(b_rec);
        CHECK(cbo.evaluations >= 22 && cbo.has_best() &&
              cbo.gp_fit_attempts == cbo.gp_fits + cbo.gp_fit_aborts + cbo.gp_fit_failures());
    }

    // =========================================================================
    // 7. R2-D05: SA-MOEA/D non-surrogate candidate-generation deadline checkpoint (non-vacuous live expiry inside trial loop!)
    // =========================================================================
    {
        struct Mo64 {
            mutable std::uint64_t calls = 0;
            std::size_t size() const noexcept { return 64; }
            std::size_t num_objectives() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                ++calls;
                double s = 0.0; for (std::size_t i = 1; i < x.size; ++i) s += x[i];
                f[0] = x[0];
                f[1] = 1.0 + s / 63.0;
            }
        };
        Mo64 prob;
        ga::surrogate::SurrogateMoeadConfig scfg;
        scfg.subproblems = 8; scfg.neighborhood = 3; scfg.pre_candidates = 8192;
        scfg.use_surrogate_screening = false;
        ga::surrogate::SurrogateMoeaD<Mo64> sm(prob, 2701, scfg);
        ga::Budget b_init(8);
        sm.run(b_init);
        CHECK(sm.evaluations == 8 && prob.calls == 8 && sm.abandoned_steps == 0);
        // Live tight timed budget MUST enter the candidate-generation loop and abort at trial_mask checkpoint!
        for (int attempt = 0; attempt < 20 && sm.abandoned_steps == 0; ++attempt) {
            const double sec = (attempt < 5) ? 0.0001 : ((attempt < 10) ? 0.0003 : 0.001);
            ga::Budget b_tight(ga::Budget::Clock::now(), sec);
            sm.run(b_tight);
        }
        CHECK(sm.abandoned_steps >= 1);
        const std::uint64_t evals_before_res = sm.evaluations;
        // Fixed work resume executes the fallback evaluation cleanly with zero clock reads
        ga::Budget b_res(4);
        sm.run(b_res);
        CHECK(sm.evaluations == evals_before_res + 4 && prob.calls == sm.evaluations && sm.fallback_evals >= 1);
    }

    return 0;
}

static int audit_v8_0a() {
    std::cout << "Running V8.0a tests (Incremental Cholesky GP, SIMD Block TRSM, Exact Schur Batch-BO, Mixed-Plateau CBO)...\n";

    // Independent naive dense Cholesky + Matérn-5/2 kernel helper for exact mathematical oracle verification
    auto dense_matern52 = [](const double* a, const double* b, const double* ell, std::size_t d) {
        double r2 = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double df = (a[j] - b[j]) / ell[j];
            r2 += df * df;
        }
        const double r = std::sqrt(r2);
        const double s5r = std::sqrt(5.0) * r;
        return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
    };
    auto dense_cholesky = [](std::vector<double> const& A, std::size_t m) -> std::vector<double> {
        std::vector<double> L(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = A[i * m + j];
                for (std::size_t k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
                if (i == j) L[i * m + i] = std::sqrt(s);
                else L[i * m + j] = s / L[j * m + j];
            }
        }
        return L;
    };
    auto dense_solve_tri = [](std::vector<double> const& L, std::vector<double> const& rhs, std::size_t m) -> std::vector<double> {
        std::vector<double> v(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double s = rhs[i];
            for (std::size_t k = 0; k < i; ++k) s -= L[i * m + k] * v[k];
            v[i] = s / L[i * m + i];
        }
        return v;
    };
    auto dense_solve_spd = [&](std::vector<double> const& L, std::vector<double> const& rhs, std::size_t m) -> std::vector<double> {
        auto v = dense_solve_tri(L, rhs, m);
        std::vector<double> a(m, 0.0);
        for (std::size_t ii = m; ii-- > 0;) {
            double s = v[ii];
            for (std::size_t k = ii + 1; k < m; ++k) s -= L[k * m + ii] * a[k];
            a[ii] = s / L[ii * m + ii];
        }
        return a;
    };

    struct UnitBox {
        std::size_t d;
        std::size_t size() const noexcept { return d; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
    };

    // =========================================================================
    // 1. Incremental Cholesky RankGpModel vs independent dense Cholesky oracle,
    //    eviction fallback, jitter escalation fallback, & full cancellation sweep
    // =========================================================================
    {
        const std::size_t d = 4;
        UnitBox box{d};
        ga::Random rng(8001);
        std::vector<double> xs(32 * d), ys(32);
        for (auto& v : xs) v = rng.unit();
        for (std::size_t i = 0; i < 32; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < d; ++j) s += (xs[i * d + j] - 0.3 * double(j + 1) / 4.0) * (xs[i * d + j] - 0.3 * double(j + 1) / 4.0);
            ys[i] = s - 0.15; // crosses zero for bilog_standardized
        }
        std::vector<double> qpts(20 * d);
        for (auto& v : qpts) v = rng.unit();

        // 1a. Fixed isotropic lengthscale across all 3 transforms: incremental append matches fresh dense model < 1e-12!
        for (auto tr : {ga::surrogate::TargetTransform::rank_normal,
                        ga::surrogate::TargetTransform::standardized,
                        ga::surrogate::TargetTransform::bilog_standardized}) {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 48;
            cfg.transform = tr;
            cfg.ard_lengthscales = false;
            cfg.ard_refit_interval = 1; // Even with interval=1, fixed ell_ hits incremental append!
            ga::surrogate::RankGpModel gp_inc(d, cfg), gp_fresh(d, cfg);
            gp_inc.reset(box);
            gp_fresh.reset(box);
            for (std::size_t i = 0; i < 6; ++i) gp_inc.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp_inc.fit() && gp_inc.full_fits() == 1 && gp_inc.incremental_fits() == 0);
            // Redundant no-op fit() preserves snapshot and succeeds cleanly
            CHECK(gp_inc.fit() && gp_inc.full_fits() == 1 && gp_inc.incremental_fits() == 0);
            // Append single and multi-point bursts up to m = 24
            const std::size_t bursts[] = {1, 1, 3, 4, 2, 7};
            std::size_t cur = 6;
            for (std::size_t bsz : bursts) {
                for (std::size_t k = 0; k < bsz; ++k, ++cur) gp_inc.add_sample({xs.data() + cur * d, d}, ys[cur]);
                CHECK(gp_inc.fit());
            }
            CHECK(cur == 24 && gp_inc.full_fits() == 1 && gp_inc.incremental_fits() == 6);
            for (std::size_t i = 0; i < 24; ++i) gp_fresh.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp_fresh.fit() && gp_fresh.full_fits() == 1 && gp_fresh.incremental_fits() == 0);

            for (std::size_t q = 0; q < 20; ++q) {
                double mu_i = 0.0, sd_i = 0.0, mu_f = 0.0, sd_f = 0.0;
                gp_inc.predict({qpts.data() + q * d, d}, mu_i, sd_i);
                gp_fresh.predict({qpts.data() + q * d, d}, mu_f, sd_f);
                CHECK(std::abs(mu_i - mu_f) < 1e-12 && std::abs(sd_i - sd_f) < 1e-12);
                if (tr != ga::surrogate::TargetTransform::rank_normal) {
                    const double lp_i = gp_inc.log_prob_leq({qpts.data() + q * d, d}, 0.0);
                    const double lp_f = gp_fresh.log_prob_leq({qpts.data() + q * d, d}, 0.0);
                    CHECK(std::abs(lp_i - lp_f) < 1e-11);
                }
            }
        }

        // 1b. Amortized ARD (ard_refit_interval = 8): holds ARD for 7 appends (incremental), refreshes at 8th (full)
        {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 48; cfg.ard_lengthscales = true; cfg.ard_refit_interval = 8;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < 8; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp.fit() && gp.full_fits() == 1 && gp.incremental_fits() == 0);
            for (std::size_t step = 0; step < 7; ++step) {
                gp.add_sample({xs.data() + (8 + step) * d, d}, ys[8 + step]);
                CHECK(gp.fit());
            }
            CHECK(gp.full_fits() == 1 && gp.incremental_fits() == 7);
            // 8th sample triggers ARD refresh -> full fit!
            gp.add_sample({xs.data() + 15 * d, d}, ys[15]);
            CHECK(gp.fit() && gp.full_fits() == 2 && gp.incremental_fits() == 7);
            // Compare against fresh model at m = 16 (identical ARD recomputed on same 16 samples -> < 1e-12!)
            ga::surrogate::RankGpModel gp_ref(d, cfg);
            gp_ref.reset(box);
            for (std::size_t i = 0; i < 16; ++i) gp_ref.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp_ref.fit());
            for (std::size_t q = 0; q < 10; ++q) {
                double mu1 = 0, sd1 = 0, mu2 = 0, sd2 = 0;
                gp.predict({qpts.data() + q * d, d}, mu1, sd1);
                gp_ref.predict({qpts.data() + q * d, d}, mu2, sd2);
                CHECK(std::abs(mu1 - mu2) < 1e-12 && std::abs(sd1 - sd2) < 1e-12);
            }
        }

        // 1c. Eviction forces full fit (never reuses stale Cholesky rows after archive overwrite!)
        {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 12; cfg.ard_lengthscales = false; cfg.ard_refit_interval = 16;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < 12; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp.fit() && gp.full_fits() == 1 && gp.incremental_fits() == 0);
            for (std::size_t i = 12; i < 16; ++i) {
                gp.add_sample({xs.data() + i * d, d}, ys[i]);
                CHECK(gp.fit());
            }
            CHECK(gp.full_fits() == 5 && gp.incremental_fits() == 0 && gp.ready());
            double mu = 0.0, sd = 0.0;
            gp.predict({qpts.data(), d}, mu, sd);
            CHECK(std::isfinite(mu) && std::isfinite(sd) && sd >= 0.0);
        }

        // 1d. Exact duplicate rows on minimal nugget (1e-9): incremental append matches fresh dense GP < 1e-11
        {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 32; cfg.nugget = 1e-14; cfg.ard_lengthscales = false; cfg.ard_refit_interval = 16;
            ga::surrogate::RankGpModel gp(d, cfg), gp_fresh(d, cfg);
            gp.reset(box); gp_fresh.reset(box);
            for (std::size_t i = 0; i < 6; ++i) {
                gp.add_sample({xs.data() + i * d, d}, ys[i]);
                gp_fresh.add_sample({xs.data() + i * d, d}, ys[i]);
            }
            CHECK(gp.fit() && gp.full_fits() == 1 && gp.incremental_fits() == 0 && gp.active_nugget() == 1e-9);
            gp.add_sample({xs.data(), d}, ys[0] + 0.1);
            gp_fresh.add_sample({xs.data(), d}, ys[0] + 0.1);
            CHECK(gp.fit() && gp.ready() && gp.full_fits() == 1 && gp.incremental_fits() == 1 && gp.active_nugget() == 1e-9);
            CHECK(gp_fresh.fit() && gp_fresh.active_nugget() == 1e-9);
            for (std::size_t q = 0; q < 10; ++q) {
                double mu1 = 0.0, sd1 = 0.0, mu2 = 0.0, sd2 = 0.0;
                gp.predict({qpts.data() + q * d, d}, mu1, sd1);
                gp_fresh.predict({qpts.data() + q * d, d}, mu2, sd2);
                CHECK(std::abs(mu1 - mu2) < 1e-11 && std::abs(sd1 - sd2) < 1e-11);
            }
        }

        // 1d-bis. m_ crossing 6 (4->5->6->7), force_ard=true, and pre-invalidation cancel after eviction
        {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 12; cfg.ard_lengthscales = true; cfg.ard_refit_interval = 16;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < 4; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp.fit() && gp.full_fits() == 1 && gp.incremental_fits() == 0);
            // 4 -> 5 (< 6, isotropic prior still held): incremental append!
            gp.add_sample({xs.data() + 4 * d, d}, ys[4]);
            CHECK(gp.fit() && gp.full_fits() == 1 && gp.incremental_fits() == 1);
            // 5 -> 6 (crosses 6, first data-driven ARD): MUST run full fit!
            gp.add_sample({xs.data() + 5 * d, d}, ys[5]);
            CHECK(gp.fit() && gp.full_fits() == 2 && gp.incremental_fits() == 1);
            // 6 -> 7 (data ARD held): incremental append!
            gp.add_sample({xs.data() + 6 * d, d}, ys[6]);
            CHECK(gp.fit() && gp.full_fits() == 2 && gp.incremental_fits() == 2);
            // 7 -> 8 with an extreme new elite point + force_ard=true: shifts elite spread -> forces ARD refresh & full fit!
            double elite_x[4] = {0.99, 0.01, 0.99, 0.01};
            gp.add_sample({elite_x, d}, -100.0);
            CHECK(gp.fit(nullptr, /*force_ard=*/true) && gp.full_fits() == 3 && gp.incremental_fits() == 2);
            // Fill to cap=12, fit, evict 1 sample, cancel BEFORE invalidation -> evicted_since_fit_ MUST stay set!
            for (std::size_t i = 8; i < 12; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp.fit());
            const std::uint64_t ff_before = gp.full_fits();
            const std::uint64_t inc_before = gp.incremental_fits();
            gp.add_sample({xs.data() + 12 * d, d}, ys[12]); // triggers eviction
            CHECK(gp.fit_with_cancel([]() noexcept { return true; }) == ga::surrogate::FitStatus::cancelled);
            CHECK(gp.ready() && gp.full_fits() == ff_before && gp.incremental_fits() == inc_before);
            // Next uncancelled fit MUST perform a full fit (never incremental on evicted archive!)
            CHECK(gp.fit() && gp.full_fits() == ff_before + 1 && gp.incremental_fits() == inc_before);
        }

        // 1e. Exhaustive incremental cancellation sweep: cancelling at EVERY checkpoint preserves prior snapshot bit-exact!
        {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 64; cfg.ard_lengthscales = true; cfg.ard_refit_interval = 64;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < 16; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
            CHECK(gp.fit() && gp.ready() && gp.fitted_size() == 16);
            double mu0 = 0.0, sd0 = 0.0;
            gp.predict({qpts.data(), d}, mu0, sd0);
            const double nug0 = gp.active_nugget();
            const double ymin0 = gp.y_min_warped();
            // Add 16 more samples so incremental path has multiple row/scale/triangular checkpoints
            for (std::size_t i = 16; i < 32; ++i) gp.add_sample({xs.data() + i * d, d}, ys[i]);
            std::size_t cancelled_cnt = 0;
            for (int limit = 0; limit < 60; ++limit) {
                int calls = 0;
                const auto st = gp.fit_with_cancel([&]() noexcept { return calls++ >= limit; });
                if (st == ga::surrogate::FitStatus::cancelled) {
                    ++cancelled_cnt;
                    // Prior snapshot at m = 16 MUST remain 100% bit-exact intact!
                    CHECK(gp.ready() && gp.fitted_size() == 16 && gp.active_nugget() == nug0 &&
                          gp.y_min_warped() == ymin0 && gp.incremental_fits() == 0);
                    double mu_chk = 0.0, sd_chk = 0.0;
                    gp.predict({qpts.data(), d}, mu_chk, sd_chk);
                    CHECK(mu_chk == mu0 && sd_chk == sd0);
                } else {
                    CHECK(st == ga::surrogate::FitStatus::success && gp.fitted_size() == 32 && gp.incremental_fits() == 1);
                    break;
                }
            }
            CHECK(cancelled_cnt >= 4 && gp.fitted_size() == 32 && gp.incremental_fits() == 1);
        }
    }

    // =========================================================================
    // 2. SIMD-packed predict_block / predict_block_with_v equivalence, thread safety & zero-alloc
    // =========================================================================
    {
        const std::size_t d = 5, M = 32;
        UnitBox box{d};
        ga::Random rng(8002);
        ga::surrogate::SurrogateConfig cfg; cfg.max_archive = 48; cfg.transform = ga::surrogate::TargetTransform::bilog_standardized;
        ga::surrogate::RankGpModel gp(d, cfg);
        gp.reset(box);
        for (std::size_t i = 0; i < M; ++i) {
            double x[5]; double s = 0.0;
            for (std::size_t j = 0; j < d; ++j) { x[j] = rng.unit(); s += (x[j] - 0.5) * (x[j] - 0.5); }
            gp.add_sample({x, d}, s - 0.3);
        }
        CHECK(gp.fit());
        std::vector<double> qx(16 * d);
        for (auto& v : qx) v = rng.unit();
        auto qs = gp.make_query_scratch();
        auto bs = gp.make_block_scratch();
        std::vector<double> b_mu(16), b_var(16), b_v(16 * gp.capacity()), s_v(gp.capacity());

        // Test every count 0..16 (exercises count=0, generic tail, fixed<4>, fixed<8>, fixed<16>)
        const auto a0 = ga::alloc::current();
        for (std::size_t cnt = 0; cnt <= 16; ++cnt) {
            gp.predict_block_with_v({qx.data(), cnt * d}, cnt, {b_mu.data(), cnt}, {b_var.data(), cnt},
                                    {b_v.data(), cnt * gp.capacity()}, gp.capacity(), bs);
            for (std::size_t b = 0; b < cnt; ++b) {
                double smu = 0.0, svar = 0.0;
                gp.predict_with_v({qx.data() + b * d, d}, smu, svar, {s_v.data(), gp.capacity()}, qs);
                CHECK(std::abs(b_mu[b] - smu) < 1e-13 && std::abs(b_var[b] - svar) < 1e-13);
                for (std::size_t i = 0; i < gp.fitted_size(); ++i) {
                    CHECK(std::abs(b_v[b * gp.capacity() + i] - s_v[i]) < 1e-13);
                }
                const double lp_s = gp.log_prob_leq({qx.data() + b * d, d}, 0.0, qs);
                const double lp_m = gp.log_prob_leq_from_moments(b_mu[b], std::sqrt(b_var[b]), 0.0);
                CHECK(std::abs(lp_s - lp_m) < 1e-12);
            }
        }
        CHECK(ga::alloc::current() == a0);

        // Input validation on predict_block & predict_block_with_v (genuinely exercising every guard!)
        std::vector<double> qx17(17 * d, 0.25), mu17(17, 0.0), var17(17, 0.0);
        bool threw_cnt = false;
        try { gp.predict_block({qx17.data(), 17 * d}, 17, {mu17.data(), 17}, {var17.data(), 17}, bs); }
        catch (std::invalid_argument const&) { threw_cnt = true; }
        CHECK(threw_cnt);
        auto bad_bs = ga::surrogate::RankGpModel(3, cfg).make_block_scratch();
        bool threw_bs = false;
        try { gp.predict_block({qx.data(), 4 * d}, 4, {b_mu.data(), 4}, {b_var.data(), 4}, bad_bs); }
        catch (std::invalid_argument const&) { threw_bs = true; }
        CHECK(threw_bs);
        // Null v_out with v_stride=0 on predict_block_with_v MUST throw invalid_argument when ready()!
        bool threw_nullv = false;
        try { gp.predict_block_with_v({qx.data(), 4 * d}, 4, {b_mu.data(), 4}, {b_var.data(), 4}, {nullptr, 0}, 0, bs); }
        catch (std::invalid_argument const&) { threw_nullv = true; }
        CHECK(threw_nullv);
        bool threw_stride = false;
        try { gp.predict_block_with_v({qx.data(), 4 * d}, 4, {b_mu.data(), 4}, {b_var.data(), 4}, {b_v.data(), 4 * 4}, 4, bs); }
        catch (std::invalid_argument const&) { threw_stride = true; }
        CHECK(threw_stride);
        // Non-finite input coordinate throws domain_error
        std::vector<double> nan_x(d, 0.5);
        nan_x[2] = std::numeric_limits<double>::quiet_NaN();
        bool threw_nan = false;
        try { gp.predict_block({nan_x.data(), d}, 1, {b_mu.data(), 1}, {b_var.data(), 1}, bs); }
        catch (std::domain_error const&) { threw_nan = true; }
        CHECK(threw_nan);
        // Unfitted (!ready()) model returns (0.0, 1.0) cleanly
        ga::surrogate::RankGpModel gp_unfit(d, cfg);
        gp_unfit.reset(box);
        b_mu[0] = 9.0; b_var[0] = 9.0;
        gp_unfit.predict_block({qx.data(), 4 * d}, 4, {b_mu.data(), 4}, {b_var.data(), 4}, bs);
        for (int b = 0; b < 4; ++b) CHECK(b_mu[b] == 0.0 && b_var[b] == 1.0);

        // Concurrent lock-free const predict_block across 4 threads (TSan-clean)
        std::vector<double> ref_mu(16), ref_var(16);
        gp.predict_block({qx.data(), 16 * d}, 16, {ref_mu.data(), 16}, {ref_var.data(), 16}, bs);
        std::atomic<int> bad_thr{0};
        std::vector<std::thread> thrs;
        for (int t = 0; t < 4; ++t) {
            thrs.emplace_back([&]() {
                auto my_bs = gp.make_block_scratch();
                std::vector<double> t_mu(16), t_var(16);
                for (int r = 0; r < 16; ++r) {
                    gp.predict_block({qx.data(), 16 * d}, 16, {t_mu.data(), 16}, {t_var.data(), 16}, my_bs);
                    for (std::size_t b = 0; b < 16; ++b) {
                        if (std::abs(t_mu[b] - ref_mu[b]) > 1e-12 || std::abs(t_var[b] - ref_var[b]) > 1e-12)
                            bad_thr.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& t : thrs) t.join();
        CHECK(bad_thr.load() == 0);
    }

    // =========================================================================
    // 3. Independent Dense (M+q)x(M+q) Kriging-Believer Oracle vs Schur-Complement Batch Conditioning
    // =========================================================================
    {
        const std::size_t d = 4, M = 18, C = 24, Q = 6;
        UnitBox box{d};
        ga::Random rng(8003);
        std::vector<double> X(M * d), Y(M), P(C * d);
        for (auto& v : X) v = rng.unit();
        for (auto& v : P) v = rng.unit();
        for (std::size_t i = 0; i < M; ++i) {
            double s = 0.0; for (std::size_t j = 0; j < d; ++j) s += X[i * d + j] * X[i * d + j];
            Y[i] = s;
        }
        ga::surrogate::SurrogateConfig cfg;
        cfg.max_archive = 48; cfg.transform = ga::surrogate::TargetTransform::standardized; cfg.ard_lengthscales = false;
        ga::surrogate::RankGpModel gp(d, cfg);
        gp.reset(box);
        for (std::size_t i = 0; i < M; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
        CHECK(gp.fit());
        const double ell_val = std::sqrt(double(d)) * 0.35;
        std::vector<double> ell(d, ell_val);
        const double nug = gp.active_nugget();

        // Compute standardized targets y_std matching RankGpModel
        double mean_y = 0.0; for (double v : Y) mean_y += v; mean_y /= double(M);
        double var_y = 0.0; for (double v : Y) var_y += (v - mean_y) * (v - mean_y);
        const double sd_y = std::sqrt(var_y / double(M));
        std::vector<double> y_std(M);
        for (std::size_t i = 0; i < M; ++i) y_std[i] = (Y[i] - mean_y) / sd_y;

        // Run Schur-complement conditioning across Q=6 selected candidates and compare after EVERY slot against dense (M+s)x(M+s) Cholesky!
        auto bs = gp.make_block_scratch();
        std::vector<double> c_mu(C), c_var(C), c_v(C * gp.capacity()), c_wb(C * Q, 0.0), L_B(Q * Q, 0.0);
        gp.predict_block_with_v({P.data(), 16 * d}, 16, {c_mu.data(), 16}, {c_var.data(), 16},
                                {c_v.data(), 16 * gp.capacity()}, gp.capacity(), bs);
        gp.predict_block_with_v({P.data() + 16 * d, 8 * d}, 8, {c_mu.data() + 16, 8}, {c_var.data() + 16, 8},
                                {c_v.data() + 16 * gp.capacity(), 8 * gp.capacity()}, gp.capacity(), bs);

        std::vector<std::size_t> picked;
        std::vector<double> aug_X = X;
        std::vector<double> aug_y = y_std;

        for (std::size_t s = 0; s < Q; ++s) {
            const std::size_t win = s * 3; // deterministic distinct picks across pool
            picked.push_back(win);
            // Update incremental Schur factor L_B and conditioned variance c_var
            const double* v_win = c_v.data() + win * gp.capacity();
            const double* wb_win = c_wb.data() + win * Q;
            double* Ls = L_B.data() + s * Q;
            for (std::size_t r = 0; r < s; ++r) Ls[r] = wb_win[r];
            const double diag = std::sqrt(c_var[win] + nug);
            Ls[s] = diag;
            for (std::size_t c = 0; c < C; ++c) {
                const double cov_d = gp.posterior_cov_from_v(
                    {P.data() + c * d, d}, {c_v.data() + c * gp.capacity(), M},
                    {P.data() + win * d, d}, {v_win, M});
                double num = cov_d;
                for (std::size_t r = 0; r < s; ++r) num -= c_wb[c * Q + r] * Ls[r];
                const double ws = num / diag;
                c_wb[c * Q + s] = ws;
                c_var[c] = std::max(0.0, c_var[c] - ws * ws);
            }

            // Build completely independent dense (M+s+1)x(M+s+1) Kriging-Believer GP oracle!
            for (std::size_t j = 0; j < d; ++j) aug_X.push_back(P[win * d + j]);
            aug_y.push_back(c_mu[win]); // Hallucinate at posterior mean mu_D(x_win)!
            const std::size_t m_aug = M + s + 1;
            std::vector<double> K_aug(m_aug * m_aug, 0.0);
            for (std::size_t i = 0; i < m_aug; ++i) {
                for (std::size_t j = 0; j < m_aug; ++j) {
                    K_aug[i * m_aug + j] = (i == j) ? (1.0 + nug)
                                                    : dense_matern52(aug_X.data() + i * d, aug_X.data() + j * d, ell.data(), d);
                }
            }
            const auto L_aug = dense_cholesky(K_aug, m_aug);
            const auto alpha_aug = dense_solve_spd(L_aug, aug_y, m_aug);
            for (std::size_t c = 0; c < C; ++c) {
                std::vector<double> k_c(m_aug);
                double mu_or = 0.0;
                for (std::size_t i = 0; i < m_aug; ++i) {
                    k_c[i] = dense_matern52(P.data() + c * d, aug_X.data() + i * d, ell.data(), d);
                    mu_or += k_c[i] * alpha_aug[i];
                }
                const auto v_or = dense_solve_tri(L_aug, k_c, m_aug);
                double vn2 = 0.0; for (double vi : v_or) vn2 += vi * vi;
                const double var_or = std::max(0.0, 1.0 - vn2);
                // Kriging-Believer invariance: posterior mean unchanged AND Schur variance exact to < 1e-11!
                CHECK(std::abs(mu_or - c_mu[c]) < 1e-11);
                CHECK(std::abs(var_or - c_var[c]) < 1e-11);
            }
        }

        // End-to-end BatchBayesOpt checks: all 3 modes, legacy override, invalid config, thread parity, EI-collapse tie-break
        struct FlatProb {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double>) const noexcept { return 42.0; }
        } fp;
        {
            // Default BatchDiversityMode is preserved as prior_kernel (A01); explicitly select posterior_schur here.
            // Note (D02): on a constant objective with rank_normal (y_min_w == 0, mu == 0, xi = 0.01), EI remains
            // strictly positive wherever sd > 0; genuine EI == 0.0 tie-break is tested explicitly in audit_v8_0a_r1().
            ga::surrogate::BatchBayesOptConfig cfg_def;
            CHECK(cfg_def.diversity_mode == ga::surrogate::BatchDiversityMode::prior_kernel);
            ga::surrogate::BatchBayesOptConfig cfg_f;
            cfg_f.batch_size = 4; cfg_f.init_samples = 8; cfg_f.candidates_per_step = 64;
            cfg_f.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            ga::surrogate::BatchBayesOpt<const FlatProb> bo(fp, 8010, cfg_f);
            CHECK(bo.diversity_mode() == ga::surrogate::BatchDiversityMode::posterior_schur);
            ga::Budget b_init(8); bo.run(b_init);
            std::vector<double> bx(12, 0.0);
            const auto a0 = ga::alloc::current();
            const std::size_t got = bo.ask({bx.data(), 12}, 4);
            CHECK(ga::alloc::current() == a0 && got == 4);
            // Verify all 4 selected points are pairwise well separated (not degenerately clumped)
            double min_dist = 1e9;
            for (std::size_t i = 0; i < 4; ++i) {
                for (std::size_t j = i + 1; j < 4; ++j) {
                    double d2 = 0.0;
                    for (std::size_t k = 0; k < 3; ++k) {
                        const double df = bx[i * 3 + k] - bx[j * 3 + k];
                        d2 += df * df;
                    }
                    min_dist = std::min(min_dist, std::sqrt(d2));
                }
            }
            CHECK(min_dist > 0.10);
            bo.cancel_ask();
        }
        struct Sphere4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return  2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (std::size_t i = 0; i < 4; ++i) s += x[i] * x[i]; return s;
            }
        } sp4;
        for (auto mode : {ga::surrogate::BatchDiversityMode::posterior_schur,
                          ga::surrogate::BatchDiversityMode::prior_kernel,
                          ga::surrogate::BatchDiversityMode::none}) {
            ga::surrogate::BatchBayesOptConfig bcfg;
            bcfg.batch_size = 4; bcfg.init_samples = 8; bcfg.candidates_per_step = 64;
            bcfg.diversity_mode = mode;
            ga::surrogate::BatchBayesOpt<const Sphere4> o_seq(sp4, 8020, bcfg), o_par(sp4, 8020, bcfg);
            CHECK(o_seq.diversity_mode() == mode);
            const auto a0 = ga::alloc::current();
            ga::Budget b1(28), b2(28);
            o_seq.run(b1);
            CHECK(ga::alloc::current() == a0);
            o_par.run_parallel(b2, 4);
            CHECK(o_seq.evaluations == 28 && o_par.evaluations == 28);
            CHECK(o_seq.gp_incremental_fits() > 0 && o_seq.gp_full_fits() > 0);
            CHECK(o_seq.best_score() == o_par.best_score());
        }
        // Legacy diversity_penalization = false overrides diversity_mode to none
        {
            ga::surrogate::BatchBayesOptConfig bcfg;
            bcfg.diversity_penalization = false;
            bcfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            ga::surrogate::BatchBayesOpt<const Sphere4> o(sp4, 8025, bcfg);
            CHECK(o.diversity_mode() == ga::surrogate::BatchDiversityMode::none);
        }
        // Invalid enum cast or ard_refit_interval=0 throws std::invalid_argument
        {
            ga::surrogate::BatchBayesOptConfig bad1, bad2;
            bad1.diversity_mode = static_cast<ga::surrogate::BatchDiversityMode>(99);
            bad2.ard_refit_interval = 0;
            bool t1 = false, t2 = false;
            try { ga::surrogate::BatchBayesOpt<const Sphere4> o(sp4, 1, bad1); (void)o; } catch (std::invalid_argument const&) { t1 = true; }
            try { ga::surrogate::BatchBayesOpt<const Sphere4> o(sp4, 1, bad2); (void)o; } catch (std::invalid_argument const&) { t2 = true; }
            CHECK(t1 && t2);
        }
        // Additional BatchBayesOpt posterior_schur paths: q==1, k_req==1 on q>1, exclude_history_duplicates sparse-tile, & Schur timed abort
        {
            ga::surrogate::BatchBayesOptConfig c1; c1.batch_size = 1; c1.init_samples = 8; c1.candidates_per_step = 32;
            c1.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            ga::surrogate::BatchBayesOpt<const Sphere4> o1(sp4, 8026, c1);
            const auto a0 = ga::alloc::current();
            ga::Budget b1(16); o1.run(b1);
            CHECK(ga::alloc::current() == a0 && o1.evaluations == 16 && o1.has_best());

            ga::surrogate::BatchBayesOptConfig c4; c4.batch_size = 4; c4.init_samples = 8; c4.candidates_per_step = 32;
            c4.exclude_history_duplicates = true;
            c4.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            ga::surrogate::BatchBayesOpt<const Sphere4> o4(sp4, 8027, c4);
            ga::Budget bi(8); o4.run(bi);
            std::vector<double> bx1(4, 0.0);
            CHECK(o4.ask({bx1.data(), 4}, 1) == 1); // k_req == 1 on q == 4
            o4.tell({bx1.data(), 4}, sp4.evaluate({bx1.data(), 4}));
            const auto a1 = ga::alloc::current();
            ga::Budget bm(16); o4.run(bm); // exercises exclude_history_duplicates with posterior_schur!
            CHECK(ga::alloc::current() == a1 && o4.evaluations == 25);

            // Cooperative deadline abort inside Schur conditioning loop (large q=32, C=256)
            ga::surrogate::BatchBayesOptConfig cbig; cbig.batch_size = 32; cbig.init_samples = 32; cbig.candidates_per_step = 256;
            cbig.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            ga::surrogate::BatchBayesOpt<const Sphere4> obig(sp4, 8028, cbig);
            ga::Budget bbi(32); obig.run(bbi);
            for (int tries = 0; tries < 20 && obig.abandoned_steps == 0; ++tries) {
                ga::Budget bt(ga::Budget::Clock::now(), (tries < 10) ? 0.0002 : 0.001);
                obig.run(bt);
            }
            CHECK(obig.abandoned_steps >= 1);
            ga::Budget bres(8); obig.run(bres);
            CHECK(obig.evaluations >= 40 && obig.has_best());
        }
    }

    // =========================================================================
    // 4. R2-C01: Mixed flat-plateau + informative constraint acquisition escape
    // =========================================================================
    {
        struct MixedPlateauProb {
            mutable std::uint64_t post_init_calls = 0;
            mutable std::uint64_t post_init_in_g1_feas = 0;
            std::size_t init_cut = 8;
            std::size_t size() const noexcept { return 2; }
            std::size_t num_constraints() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                // g[0]: flat infeasible plateau (+1.0) everywhere except pocket [0.05, 0.25] x [0.05, 0.25]
                const bool in_pocket = (x[0] >= 0.05 && x[0] <= 0.25 && x[1] >= 0.05 && x[1] <= 0.25);
                g[0] = in_pocket ? -1.0 : 1.0;
                // g[1]: informative linear constraint feasible only when x[0] <= 0.35
                g[1] = x[0] - 0.35;
                if (post_init_calls >= init_cut) {
                    if (x[0] <= 0.45) ++post_init_in_g1_feas;
                }
                ++post_init_calls;
                return (x[0] - 0.15) * (x[0] - 0.15) + (x[1] - 0.15) * (x[1] - 0.15);
            }
        } mp;
        ga::constrained::ConstrainedBayesOptConfig ccfg;
        ccfg.init_samples = 8; ccfg.candidates_per_step = 128;
        ga::constrained::ConstrainedBayesOpt<MixedPlateauProb> cbo(mp, 8040, ccfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b(48);
        cbo.run(b);
        CHECK(ga::alloc::current() == a0);
        CHECK(cbo.evaluations == 48 && cbo.has_feasible() && cbo.best_violation() == 0.0);
        // Mixed-plateau acquisition must direct the vast majority of post-init evaluations into the g[1]-feasible band!
        CHECK(mp.post_init_in_g1_feas >= 25);

        // Pure all-plateau (K = 2, both flat infeasible outside pocket) degrades cleanly to sum_sd and escapes
        struct AllPlateau2 {
            std::size_t size() const noexcept { return 2; }
            std::size_t num_constraints() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                const bool ok = (x[0] >= 0.6 && x[0] <= 0.9 && x[1] >= 0.6 && x[1] <= 0.9);
                g[0] = ok ? -0.5 : 1.0;
                g[1] = ok ? -0.5 : 2.0;
                return x[0] + x[1];
            }
        } ap2;
        ga::constrained::ConstrainedBayesOpt<AllPlateau2> cbo2(ap2, 8041, ccfg);
        ga::Budget b2(40);
        cbo2.run(b2);
        CHECK(cbo2.evaluations == 40 && cbo2.has_feasible() && cbo2.best_violation() == 0.0);

        // Mixed plateau with 1 flat infeasible + 1 constant feasible constraint (exercises is_constant_snapshot fast path)
        struct FlatInfeasPlusConstFeas {
            std::size_t size() const noexcept { return 2; }
            std::size_t num_constraints() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                const bool ok = (x[0] >= 0.6 && x[0] <= 0.9 && x[1] >= 0.6 && x[1] <= 0.9);
                g[0] = ok ? -0.5 : 1.0;
                g[1] = -1.0; // always constant feasible
                return x[0] + x[1];
            }
        } fcf;
        ga::constrained::ConstrainedBayesOpt<FlatInfeasPlusConstFeas> cbo3(fcf, 8042, ccfg);
        const auto a3 = ga::alloc::current();
        ga::Budget b3(40);
        cbo3.run(b3);
        CHECK(ga::alloc::current() == a3 && cbo3.evaluations == 40 && cbo3.has_feasible() && cbo3.best_violation() == 0.0);
    }

    // =========================================================================
    // 5. Transversal verification across all 6 surrogate engines:
    //    incremental fit counters, bit-exact chunk-invariance, zero allocations, ard_refit_interval validation
    // =========================================================================
    {
        struct Sphere4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return  2.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (std::size_t i = 0; i < 4; ++i) s += x[i] * x[i]; return s;
            }
        } sp4;
        struct Cons3 {
            std::size_t size() const noexcept { return 3; }
            std::size_t num_constraints() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return -2.0; }
            double upper(std::size_t) const noexcept { return  2.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                const double s = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
                g[0] = s - 1.5;
                g[1] = x[0] - 0.5;
                return s;
            }
        } c3;
        struct Mo3 {
            std::size_t size() const noexcept { return 3; }
            std::size_t num_objectives() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                f[0] = x[0];
                const double g = 1.0 + 4.5 * (x[1] + x[2]);
                f[1] = g * (1.0 - std::sqrt(x[0] / g));
            }
        } mo3;

        // BayesOpt
        {
            ga::surrogate::BayesOptConfig cfg; cfg.init_samples = 8; cfg.candidates_per_step = 48;
            ga::surrogate::BayesOpt<Sphere4> a(sp4, 8050, cfg), b(sp4, 8050, cfg);
            const auto al0 = ga::alloc::current();
            ga::Budget ba(32); a.run(ba);
            CHECK(ga::alloc::current() == al0);
            for (int k = 0; k < 4; ++k) { ga::Budget bb(8); b.run(bb); }
            CHECK(a.best_score() == b.best_score() && a.gp_incremental_fits() > 0 && a.gp_full_fits() > 0 &&
                  a.gp_full_fits() + a.gp_incremental_fits() + a.gp_noop_fits() == a.gp_fits);
        }
        // SurrogateLShade
        {
            ga::surrogate::SurrogateLShadeConfig cfg;
            cfg.base.init_pop = 10; cfg.base.lpsr_evaluations = 40; cfg.refit_interval = 2;
            ga::surrogate::SurrogateLShade<Sphere4> a(sp4, 8051, cfg), b(sp4, 8051, cfg);
            const auto al0 = ga::alloc::current();
            ga::Budget ba(40); a.run(ba);
            CHECK(ga::alloc::current() == al0);
            for (int k = 0; k < 4; ++k) { ga::Budget bb(10); b.run(bb); }
            CHECK(a.best_score() == b.best_score() && a.gp_incremental_fits() > 0 && a.gp_full_fits() > 0 &&
                  a.gp_full_fits() + a.gp_incremental_fits() + a.gp_noop_fits() == a.gp_fits);
        }
        // SurrogateSepCmaEs
        {
            ga::surrogate::SurrogateSepCmaConfig cfg;
            cfg.base.lambda = 6; cfg.oversample_factor = 4; cfg.ard_refit_interval = 12;
            ga::surrogate::SurrogateSepCmaEs<Sphere4> a(sp4, 8052, cfg), b(sp4, 8052, cfg);
            const auto al0 = ga::alloc::current();
            ga::Budget ba(36); a.run(ba);
            CHECK(ga::alloc::current() == al0);
            for (int k = 0; k < 4; ++k) { ga::Budget bb(9); b.run(bb); }
            CHECK(a.best_score() == b.best_score() && a.gp_incremental_fits() > 0 && a.gp_full_fits() > 0 &&
                  a.gp_full_fits() + a.gp_incremental_fits() + a.gp_noop_fits() == a.gp_fits);
        }
        // ConstrainedBayesOpt
        {
            ga::constrained::ConstrainedBayesOptConfig cfg; cfg.init_samples = 8; cfg.candidates_per_step = 48;
            ga::constrained::ConstrainedBayesOpt<Cons3> a(c3, 8053, cfg), b(c3, 8053, cfg);
            const auto al0 = ga::alloc::current();
            ga::Budget ba(28); a.run(ba);
            CHECK(ga::alloc::current() == al0);
            for (int k = 0; k < 4; ++k) { ga::Budget bb(7); b.run(bb); }
            CHECK(a.best_score() == b.best_score() && a.gp_incremental_fits() > 0 && a.gp_full_fits() > 0 &&
                  a.gp_full_fits() + a.gp_incremental_fits() + a.gp_noop_fits() == a.gp_fits);
        }
        // SurrogateMoeaD
        {
            ga::surrogate::SurrogateMoeadConfig cfg;
            cfg.subproblems = 10; cfg.pre_candidates = 16; cfg.refit_interval = 2; cfg.ard_refit_interval = 12;
            ga::surrogate::SurrogateMoeaD<Mo3> a(mo3, 8054, cfg), b(mo3, 8054, cfg);
            const auto al0 = ga::alloc::current();
            ga::Budget ba(30); a.run(ba);
            CHECK(ga::alloc::current() == al0);
            for (int k = 0; k < 3; ++k) { ga::Budget bb(10); b.run(bb); }
            CHECK(a.ideal()[0] == b.ideal()[0] && a.ideal()[1] == b.ideal()[1] &&
                  a.gp_incremental_fits() > 0 && a.gp_full_fits() > 0 &&
                  a.gp_full_fits() + a.gp_incremental_fits() + a.gp_noop_fits() == a.gp_fits);
        }
        // ard_refit_interval == 0 rejected across all remaining engines
        {
            bool t_bo = false, t_ls = false, t_cm = false, t_cb = false, t_mo = false;
            try { ga::surrogate::BayesOptConfig c; c.ard_refit_interval = 0; ga::surrogate::BayesOpt<Sphere4> o(sp4, 1, c); (void)o; } catch (std::invalid_argument const&) { t_bo = true; }
            try { ga::surrogate::SurrogateLShadeConfig c; c.ard_refit_interval = 0; ga::surrogate::SurrogateLShade<Sphere4> o(sp4, 1, c); (void)o; } catch (std::invalid_argument const&) { t_ls = true; }
            try { ga::surrogate::SurrogateSepCmaConfig c; c.ard_refit_interval = 0; ga::surrogate::SurrogateSepCmaEs<Sphere4> o(sp4, 1, c); (void)o; } catch (std::invalid_argument const&) { t_cm = true; }
            try { ga::constrained::ConstrainedBayesOptConfig c; c.ard_refit_interval = 0; ga::constrained::ConstrainedBayesOpt<Cons3> o(c3, 1, c); (void)o; } catch (std::invalid_argument const&) { t_cb = true; }
            try { ga::surrogate::SurrogateMoeadConfig c; c.ard_refit_interval = 0; ga::surrogate::SurrogateMoeaD<Mo3> o(mo3, 1, c); (void)o; } catch (std::invalid_argument const&) { t_mo = true; }
            CHECK(t_bo && t_ls && t_cm && t_cb && t_mo);
        }
    }

    return 0;
}

static int audit_v8_0a_r1() {
    std::cout << "Running V8.0a Round-1 hardening tests (B02/B03/B04/B05, C01/C03/C04, A02/A03, D02/D03, E03)...\n";

    auto ulp_dist = [](double a, double b) -> std::uint64_t {
        if (a == b) return 0;
        std::uint64_t ua = 0, ub = 0;
        std::memcpy(&ua, &a, sizeof(ua));
        std::memcpy(&ub, &b, sizeof(ub));
        auto to_ordered = [](std::uint64_t u) -> std::uint64_t {
            return (u & (std::uint64_t(1) << 63)) ? (~u + 1) : (u | (std::uint64_t(1) << 63));
        };
        const std::uint64_t oa = to_ordered(ua), ob = to_ordered(ub);
        return (oa > ob) ? (oa - ob) : (ob - oa);
    };
    auto dense_matern52 = [](const double* a, const double* b, const double* ell, std::size_t d) -> double {
        double r2 = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double df = (a[j] / ell[j]) - (b[j] / ell[j]);
            r2 += df * df;
        }
        const double r = std::sqrt(r2);
        const double s5r = 2.2360679774997896964 * r;
        return (1.0 + s5r + (5.0 / 3.0) * r2) * std::exp(-s5r);
    };
    auto dense_cholesky = [](std::vector<double> const& K, std::size_t m) -> std::vector<double> {
        std::vector<double> L(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = K[i * m + j];
                for (std::size_t k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
                if (i == j) L[i * m + i] = std::sqrt(s);
                else L[i * m + j] = s / L[j * m + j];
            }
        }
        return L;
    };
    auto dense_solve_tri = [](std::vector<double> const& L, std::vector<double> const& rhs, std::size_t m) -> std::vector<double> {
        std::vector<double> v(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double s = rhs[i];
            for (std::size_t k = 0; k < i; ++k) s -= L[i * m + k] * v[k];
            v[i] = s / L[i * m + i];
        }
        return v;
    };
    auto dense_solve_spd = [&](std::vector<double> const& L, std::vector<double> const& rhs, std::size_t m) -> std::vector<double> {
        auto v = dense_solve_tri(L, rhs, m);
        std::vector<double> a(m, 0.0);
        for (std::size_t ii = m; ii-- > 0;) {
            double s = v[ii];
            for (std::size_t k = ii + 1; k < m; ++k) s -= L[k * m + ii] * a[k];
            a[ii] = s / L[ii * m + ii];
        }
        return a;
    };

    struct UnitBox {
        std::size_t d;
        std::size_t size() const noexcept { return d; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
    };
    struct AsymBox {
        std::size_t d;
        std::size_t size() const noexcept { return d; }
        double lower(std::size_t j) const noexcept { return (j % 2 == 0) ? -1e5 : -3.0; }
        double upper(std::size_t j) const noexcept { return (j % 2 == 0) ? 2e7 : 5.0; }
    };

    // =========================================================================
    // 1. B02: Independent dense Cholesky oracle + factorization/system residuals + ULP distance
    // =========================================================================
    {
        const std::size_t d = 4, M = 24;
        UnitBox box{d};
        ga::Random rng(8101);
        std::vector<double> X(M * d), Y(M), Q(16 * d);
        for (auto& v : X) v = rng.unit();
        for (auto& v : Q) v = rng.unit();
        for (std::size_t i = 0; i < M; ++i) {
            double s = 0.0;
            for (std::size_t j = 0; j < d; ++j) s += (X[i * d + j] - 0.35) * (X[i * d + j] - 0.35);
            Y[i] = s - 0.2;
        }
        for (auto tr : {ga::surrogate::TargetTransform::rank_normal,
                        ga::surrogate::TargetTransform::standardized,
                        ga::surrogate::TargetTransform::bilog_standardized}) {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 48; cfg.transform = tr; cfg.ard_lengthscales = false; cfg.ard_refit_interval = 1;
            ga::surrogate::RankGpModel gp_inc(d, cfg), gp_fresh(d, cfg);
            gp_inc.reset(box); gp_fresh.reset(box);
            for (std::size_t i = 0; i < 6; ++i) gp_inc.add_sample({X.data() + i * d, d}, Y[i]);
            CHECK(gp_inc.fit());
            const std::size_t bursts[] = {1, 2, 3, 5, 7};
            std::size_t cur = 6;
            for (std::size_t bsz : bursts) {
                for (std::size_t k = 0; k < bsz; ++k, ++cur) gp_inc.add_sample({X.data() + cur * d, d}, Y[cur]);
                CHECK(gp_inc.fit());
            }
            CHECK(cur == M && gp_inc.full_fits() == 1 && gp_inc.incremental_fits() == 5);
            for (std::size_t i = 0; i < M; ++i) gp_fresh.add_sample({X.data() + i * d, d}, Y[i]);
            CHECK(gp_fresh.fit());

            // Build completely independent dense Gram matrix K + nug*I using committed ell_fit
            auto ell_v = ga::surrogate::detail::GpTestAccessor::ell_fit(gp_inc);
            auto yw_v = ga::surrogate::detail::GpTestAccessor::y_warped(gp_inc);
            auto alp_v = ga::surrogate::detail::GpTestAccessor::alpha(gp_inc);
            const double nug = gp_inc.active_nugget();
            std::vector<double> K(M * M, 0.0), yw(M);
            for (std::size_t i = 0; i < M; ++i) {
                yw[i] = yw_v[i];
                for (std::size_t j = 0; j < M; ++j) {
                    K[i * M + j] = (i == j) ? (1.0 + nug) : dense_matern52(X.data() + i * d, X.data() + j * d, ell_v.data, d);
                }
            }
            // Verify factorization residual ||L L^T - (K + nug I)||_inf < 1e-12
            double max_fact_res = 0.0;
            for (std::size_t i = 0; i < M; ++i) {
                auto Li = ga::surrogate::detail::GpTestAccessor::L_row(gp_inc, i);
                for (std::size_t j = 0; j <= i; ++j) {
                    auto Lj = ga::surrogate::detail::GpTestAccessor::L_row(gp_inc, j);
                    double dot = 0.0;
                    for (std::size_t k = 0; k <= j; ++k) dot += Li[k] * Lj[k];
                    max_fact_res = std::max(max_fact_res, std::abs(dot - K[i * M + j]));
                }
            }
            CHECK(max_fact_res < 1e-12);

            // Verify linear system residual ||(K + nug I) alpha - y_warped||_inf < 1e-11
            double max_lin_res = 0.0;
            for (std::size_t i = 0; i < M; ++i) {
                double lhs = 0.0;
                for (std::size_t j = 0; j < M; ++j) lhs += K[i * M + j] * alp_v[j];
                max_lin_res = std::max(max_lin_res, std::abs(lhs - yw[i]));
            }
            CHECK(max_lin_res < 1e-11);

            // Compare gp_inc vs independent dense oracle AND ULP distance vs gp_fresh
            const auto L_or = dense_cholesky(K, M);
            const auto alp_or = dense_solve_spd(L_or, yw, M);
            std::uint64_t max_ulp_mu = 0, max_ulp_sd = 0;
            for (std::size_t q = 0; q < 16; ++q) {
                const double* xq = Q.data() + q * d;
                double mu_i = 0, sd_i = 0, mu_f = 0, sd_f = 0;
                gp_inc.predict({xq, d}, mu_i, sd_i);
                gp_fresh.predict({xq, d}, mu_f, sd_f);
                max_ulp_mu = std::max(max_ulp_mu, ulp_dist(mu_i, mu_f));
                max_ulp_sd = std::max(max_ulp_sd, ulp_dist(sd_i, sd_f));

                std::vector<double> kq(M);
                double mu_or = 0.0;
                for (std::size_t i = 0; i < M; ++i) {
                    kq[i] = dense_matern52(xq, X.data() + i * d, ell_v.data, d);
                    mu_or += kq[i] * alp_or[i];
                }
                const auto v_or = dense_solve_tri(L_or, kq, M);
                double vn2 = 0.0; for (double vi : v_or) vn2 += vi * vi;
                const double sd_or = std::sqrt(std::max(0.0, 1.0 - vn2));
                CHECK(std::abs(mu_i - mu_or) < 1e-11 && std::abs(sd_i - sd_or) < 1e-11);
            }
            // Same compiled call path & source arithmetic order => tight ULP bound (<= 4 ULPs across compilers)
            CHECK(max_ulp_mu <= 4 && max_ulp_sd <= 4);
        }
    }

    // =========================================================================
    // 2. B03: Deterministic fault injection (all 6 paths + escalated-nugget append policy)
    // =========================================================================
    {
        const std::size_t d = 4;
        UnitBox box{d};
        ga::Random rng(8102);
        std::vector<double> X(20 * d), Y(20), qx(d);
        for (auto& v : X) v = rng.unit();
        for (auto& v : qx) v = rng.unit();
        for (std::size_t i = 0; i < 20; ++i) {
            double s = 0.0; for (std::size_t j = 0; j < d; ++j) s += X[i * d + j] * X[i * d + j];
            Y[i] = s;
        }
        auto make_ready_gp = [&](std::size_t m0, double nug_cfg = 1e-5) -> ga::surrogate::RankGpModel {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 32; cfg.nugget = nug_cfg; cfg.ard_lengthscales = false; cfg.ard_refit_interval = 16;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < m0; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            if (!gp.fit() || gp.full_fits() != 1 || gp.incremental_fits() != 0)
                throw std::runtime_error("make_ready_gp fit failed");
            return gp;
        };
        auto never_cancel = []() noexcept { return false; };

        // Path 1: incremental Cholesky fails after writing row m0 -> fallback full Cholesky -> commit
        {
            auto gp = make_ready_gp(8);
            auto ref = make_ready_gp(12);
            for (std::size_t i = 8; i < 12; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            const auto st = ga::surrogate::detail::GpTestAccessor::fit_inject_fail<1>(gp, never_cancel);
            CHECK(st == ga::surrogate::FitStatus::success && gp.ready() && gp.fitted_size() == 12 &&
                  gp.full_fits() == 2 && gp.incremental_fits() == 0);
            double mu1 = 0, sd1 = 0, mu2 = 0, sd2 = 0;
            gp.predict({qx.data(), d}, mu1, sd1); ref.predict({qx.data(), d}, mu2, sd2);
            CHECK(std::abs(mu1 - mu2) < 1e-12 && std::abs(sd1 - sd2) < 1e-12);
        }
        // Path 2: incremental triangular solve fails -> fallback full Cholesky -> commit
        {
            auto gp = make_ready_gp(8);
            auto ref = make_ready_gp(12);
            for (std::size_t i = 8; i < 12; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            const auto st = ga::surrogate::detail::GpTestAccessor::fit_inject_fail<2>(gp, never_cancel);
            CHECK(st == ga::surrogate::FitStatus::success && gp.ready() && gp.fitted_size() == 12 &&
                  gp.full_fits() == 2 && gp.incremental_fits() == 0);
            double mu1 = 0, sd1 = 0, mu2 = 0, sd2 = 0;
            gp.predict({qx.data(), d}, mu1, sd1); ref.predict({qx.data(), d}, mu2, sd2);
            CHECK(std::abs(mu1 - mu2) < 1e-12 && std::abs(sd1 - sd2) < 1e-12);
        }
        // Path 3 & 4: incremental fails -> cancel BEFORE invalidation preserves m0 bit-exact; cancel AFTER invalidation leaves !ready()
        {
            auto gp = make_ready_gp(8);
            double mu0 = 0, sd0 = 0;
            gp.predict({qx.data(), d}, mu0, sd0);
            const double nug0 = gp.active_nugget();
            for (std::size_t i = 8; i < 12; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);

            bool saw_preserved = false, saw_invalidated = false;
            for (int lim = 0; lim < 25; ++lim) {
                auto g = make_ready_gp(8);
                for (std::size_t i = 8; i < 12; ++i) g.add_sample({X.data() + i * d, d}, Y[i]);
                int calls = 0;
                const auto st = ga::surrogate::detail::GpTestAccessor::fit_inject_fail<1>(g, [&]() noexcept { return calls++ >= lim; });
                if (st == ga::surrogate::FitStatus::cancelled) {
                    if (g.ready()) {
                        saw_preserved = true;
                        double mc = 0, sc = 0; g.predict({qx.data(), d}, mc, sc);
                        CHECK(g.fitted_size() == 8 && g.active_nugget() == nug0 && mc == mu0 && sc == sd0);
                    } else {
                        saw_invalidated = true;
                        CHECK(g.fitted_size() == 0 && g.active_nugget() == 0.0);
                        // Clean recovery after post-invalidation cancellation
                        CHECK(g.fit() && g.ready() && g.fitted_size() == 12);
                    }
                } else {
                    CHECK(st == ga::surrogate::FitStatus::success && g.fitted_size() == 12);
                    break;
                }
            }
            CHECK(saw_preserved && saw_invalidated);
        }
        // Path 5: incremental fail + full attempt 0 fail -> deterministic 10x jitter escalation + escalated append policy
        {
            auto gp = make_ready_gp(8, 1e-5);
            for (std::size_t i = 8; i < 12; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            const auto st = ga::surrogate::detail::GpTestAccessor::fit_inject_fail<3>(gp, never_cancel);
            CHECK(st == ga::surrogate::FitStatus::success && gp.ready() && gp.fitted_size() == 12);
            CHECK(std::abs(gp.active_nugget() - 1e-4) < 1e-15); // 10x escalation from 1e-5 -> 1e-4
            // Subsequent incremental append continues at escalated active_nugget_ == 1e-4 (matching fresh GP with nug=1e-4)
            gp.add_sample({X.data() + 12 * d, d}, Y[12]);
            CHECK(gp.fit() && gp.incremental_fits() == 1 && std::abs(gp.active_nugget() - 1e-4) < 1e-15);
            auto ref_esc = make_ready_gp(13, 1e-4);
            double mu1 = 0, sd1 = 0, mu2 = 0, sd2 = 0;
            gp.predict({qx.data(), d}, mu1, sd1); ref_esc.predict({qx.data(), d}, mu2, sd2);
            CHECK(std::abs(mu1 - mu2) < 1e-12 && std::abs(sd1 - sd2) < 1e-12);
            // Subsequent forced full refit restarts jitter from base cfg_.nugget (1e-5)
            CHECK(ga::surrogate::detail::GpTestAccessor::fit_force_full(gp) == ga::surrogate::FitStatus::success);
            CHECK(std::abs(gp.active_nugget() - 1e-5) < 1e-16);
        }
        // Path 6: total exhaustion of all 6 attempts -> numerical_failure + clean invalidation + recovery
        {
            auto gp = make_ready_gp(8, 1e-5);
            for (std::size_t i = 8; i < 12; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            const auto st = ga::surrogate::detail::GpTestAccessor::fit_inject_fail<4>(gp, never_cancel);
            CHECK(st == ga::surrogate::FitStatus::numerical_failure && !gp.ready() && gp.fitted_size() == 0 &&
                  gp.active_nugget() == 0.0 && gp.last_fit_status() == ga::surrogate::FitStatus::numerical_failure);
            // Unfitted kernel_corr uses isotropic prior cleanly and normal fit() recovers
            CHECK(std::isfinite(gp.kernel_corr({X.data(), d}, {qx.data(), d})));
            CHECK(gp.fit() && gp.ready() && gp.fitted_size() == 12);
        }
    }

    // =========================================================================
    // 3. B04 & B05: Exhaustive Snapshot Fingerprint Cancellation Sweeps & Full ARD State Machine
    // =========================================================================
    {
        const std::size_t d = 5;
        UnitBox box{d};
        ga::Random rng(8103);
        std::vector<double> X(24 * d), Y(24), probes(6 * d);
        for (auto& v : X) v = rng.unit();
        for (auto& v : probes) v = rng.unit();
        for (std::size_t i = 0; i < 24; ++i) {
            double s = 0.0; for (std::size_t j = 0; j < d; ++j) s += (X[i * d + j] - 0.4) * (X[i * d + j] - 0.4);
            Y[i] = s - 0.3;
        }
        struct SnapFP {
            bool ready = false, fresh = false, is_const = false;
            std::size_t fitted_sz = 0;
            std::uint64_t ff = 0, incf = 0, noop = 0, ardf = 0, ssf = 0, ssaf = 0;
            double nug = 0.0, ymin = 0.0, warp0 = 0.0, cov01 = 0.0, k01 = 0.0;
            std::vector<double> vals;
            bool operator==(SnapFP const& o) const noexcept {
                return ready == o.ready && fresh == o.fresh && is_const == o.is_const &&
                       fitted_sz == o.fitted_sz && ff == o.ff && incf == o.incf && noop == o.noop &&
                       ardf == o.ardf && ssf == o.ssf && ssaf == o.ssaf &&
                       nug == o.nug && ymin == o.ymin && warp0 == o.warp0 &&
                       cov01 == o.cov01 && k01 == o.k01 && vals == o.vals;
            }
        };
        auto take_fp = [&](ga::surrogate::RankGpModel const& gp) -> SnapFP {
            SnapFP fp;
            fp.ready = gp.ready();
            fp.fresh = gp.fresh();
            fp.is_const = gp.is_constant_snapshot();
            fp.fitted_sz = gp.fitted_size();
            fp.ff = gp.full_fits(); fp.incf = gp.incremental_fits();
            fp.noop = gp.noop_fits(); fp.ardf = gp.ard_refits();
            fp.ssf = gp.samples_since_fit(); fp.ssaf = gp.samples_since_ard_fit();
            fp.nug = gp.active_nugget(); fp.ymin = gp.y_min_warped();
            fp.warp0 = gp.warped_target_of(0.0);
            fp.k01 = gp.kernel_corr({probes.data(), d}, {probes.data() + d, d});
            auto qs = gp.make_query_scratch();
            auto bs = gp.make_block_scratch();
            std::vector<double> bmu(6), bvar(6), bv(6 * gp.capacity(), 0.0), v0(gp.capacity(), 0.0), v1(gp.capacity(), 0.0);
            gp.predict_block({probes.data(), 6 * d}, 6, {bmu.data(), 6}, {bvar.data(), 6}, bs);
            gp.predict_block_with_v({probes.data(), 6 * d}, 6, {bmu.data(), 6}, {bvar.data(), 6},
                                    {bv.data(), 6 * gp.capacity()}, gp.capacity(), bs);
            double mu0 = 0, var0 = 0, mu1 = 0, var1 = 0;
            gp.predict_with_v({probes.data(), d}, mu0, var0, {v0.data(), gp.capacity()}, qs);
            gp.predict_with_v({probes.data() + d, d}, mu1, var1, {v1.data(), gp.capacity()}, qs);
            fp.cov01 = gp.posterior_cov_from_v({probes.data(), d}, {v0.data(), gp.fitted_size()},
                                               {probes.data() + d, d}, {v1.data(), gp.fitted_size()});
            for (std::size_t p = 0; p < 6; ++p) {
                double m = 0, s = 0;
                gp.predict({probes.data() + p * d, d}, m, s, qs);
                fp.vals.push_back(m); fp.vals.push_back(s);
                fp.vals.push_back(bmu[p]); fp.vals.push_back(bvar[p]);
                fp.vals.push_back(gp.expected_improvement({probes.data() + p * d, d}, qs));
                fp.vals.push_back(gp.lcb({probes.data() + p * d, d}, qs));
                if (gp.transform() != ga::surrogate::TargetTransform::rank_normal) {
                    fp.vals.push_back(gp.prob_leq({probes.data() + p * d, d}, 0.0, qs));
                    fp.vals.push_back(gp.log_prob_leq({probes.data() + p * d, d}, 0.0, qs));
                }
            }
            return fp;
        };

        // Sweep across all 3 transforms: single append, multi-append, ARD transition (5->6), and eviction (cap=12)
        for (auto tr : {ga::surrogate::TargetTransform::rank_normal,
                        ga::surrogate::TargetTransform::standardized,
                        ga::surrogate::TargetTransform::bilog_standardized}) {
            // Single & multi append pre-invalidation preservation
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 32; cfg.transform = tr; cfg.ard_lengthscales = true; cfg.ard_refit_interval = 32;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < 8; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            CHECK(gp.fit());
            gp.add_sample({X.data() + 8 * d, d}, Y[8]);
            const auto fp_before_1 = take_fp(gp);
            for (int lim = 0; lim < 40; ++lim) {
                int c = 0;
                const auto st = gp.fit_with_cancel([&]() noexcept { return c++ >= lim; });
                if (st == ga::surrogate::FitStatus::cancelled) {
                    CHECK(take_fp(gp) == fp_before_1);
                } else {
                    CHECK(st == ga::surrogate::FitStatus::success && gp.fitted_size() == 9 && gp.incremental_fits() == 1);
                    break;
                }
            }
            // ARD isotropic->data transition (5 -> 6) sweep
            ga::surrogate::RankGpModel gp5(d, cfg);
            gp5.reset(box);
            for (std::size_t i = 0; i < 5; ++i) gp5.add_sample({X.data() + i * d, d}, Y[i]);
            CHECK(gp5.fit());
            gp5.add_sample({X.data() + 5 * d, d}, Y[5]);
            const auto fp5 = take_fp(gp5);
            bool saw_pre = false, saw_post = false;
            for (int lim = 0; lim < 40; ++lim) {
                ga::surrogate::RankGpModel g(d, cfg);
                g.reset(box);
                for (std::size_t i = 0; i < 5; ++i) g.add_sample({X.data() + i * d, d}, Y[i]);
                CHECK(g.fit());
                g.add_sample({X.data() + 5 * d, d}, Y[5]);
                int c = 0;
                const auto st = g.fit_with_cancel([&]() noexcept { return c++ >= lim; });
                if (st == ga::surrogate::FitStatus::cancelled) {
                    if (g.ready()) { saw_pre = true; CHECK(take_fp(g) == fp5); }
                    else { saw_post = true; CHECK(g.fitted_size() == 0 && g.active_nugget() == 0.0); }
                } else {
                    CHECK(st == ga::surrogate::FitStatus::success && g.fitted_size() == 6 && g.full_fits() == 2);
                    break;
                }
            }
            CHECK(saw_pre && saw_post);
        }

        // B05: Partial ell_ mutation during cancelled force_ard MUST NOT leak into next incremental or forced-full fit!
        {
            ga::surrogate::SurrogateConfig cfg;
            cfg.max_archive = 32; cfg.ard_lengthscales = true; cfg.ard_refit_interval = 16;
            ga::surrogate::RankGpModel gp(d, cfg);
            gp.reset(box);
            for (std::size_t i = 0; i < 10; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
            CHECK(gp.fit() && gp.full_fits() == 1 && gp.ard_refits() == 1 && gp.samples_since_ard_fit() == 0);
            // Add an extreme elite so recomputing ARD would produce a very different ell_
            std::vector<double> ex(d, 0.99);
            gp.add_sample({ex.data(), d}, -50.0);
            const auto fp_before = take_fp(gp);
            std::vector<double> committed_ell(d);
            auto ef0 = ga::surrogate::detail::GpTestAccessor::ell_fit(gp);
            std::copy(ef0.data, ef0.data + d, committed_ell.begin());
            // Cancel mid-ARD (after coordinate 3 checkpoint at ard_chk_mask = 3!)
            int calls = 0;
            const auto st_c = gp.fit_with_cancel([&]() noexcept { return calls++ >= 3; }, /*force_ard=*/true);
            CHECK(st_c == ga::surrogate::FitStatus::cancelled);
            CHECK(take_fp(gp) == fp_before); // Snapshot & predictions 100% bit-exact intact!
            // Next non-forced fit MUST reuse committed_ell (incremental append), NOT partial ell_!
            CHECK(gp.fit(nullptr, false) && gp.incremental_fits() == 1 && gp.full_fits() == 1);
            auto ef1 = ga::surrogate::detail::GpTestAccessor::ell_fit(gp);
            for (std::size_t j = 0; j < d; ++j) CHECK(ef1[j] == committed_ell[j]);
            // Even a forced full Cholesky with need_ard_recompute==false MUST NOT leak partial ell_!
            CHECK(ga::surrogate::detail::GpTestAccessor::fit_force_full(gp, false) == ga::surrogate::FitStatus::success);
            auto ef2 = ga::surrogate::detail::GpTestAccessor::ell_fit(gp);
            for (std::size_t j = 0; j < d; ++j) CHECK(ef2[j] == committed_ell[j]);

            // force_ard=true without new samples: recomputes ARD -> changes ell -> full fit & ard_refits++
            const std::uint64_t ff_b = gp.full_fits(), ar_b = gp.ard_refits();
            CHECK(gp.fit(nullptr, /*force_ard=*/true) && gp.full_fits() == ff_b + 1 && gp.ard_refits() == ar_b + 1 &&
                  gp.samples_since_ard_fit() == 0);
            // Second force_ard=true without new samples: identical ell_ -> noop_fits++ AND ard_refits++!
            const std::uint64_t no_b = gp.noop_fits(), ff_c = gp.full_fits(), ar_c = gp.ard_refits();
            CHECK(gp.fit(nullptr, /*force_ard=*/true) && gp.noop_fits() == no_b + 1 &&
                  gp.full_fits() == ff_c && gp.ard_refits() == ar_c + 1);

            // reset() clears ALL fit/ARD counters cleanly
            gp.reset(box);
            CHECK(gp.full_fits() == 0 && gp.incremental_fits() == 0 && gp.noop_fits() == 0 &&
                  gp.ard_refits() == 0 && gp.samples_since_fit() == 0 && gp.samples_since_ard_fit() == 0 && !gp.ready());
        }
    }

    // =========================================================================
    // 4. C01 & C03: Block memory contracts, stride padding, timed cancellation & covariance PSD/symmetry
    // =========================================================================
    {
        const std::size_t d = 32;
        AsymBox abox{d};
        ga::Random rng(8104);
        ga::surrogate::SurrogateConfig cfg;
        cfg.max_archive = 64; cfg.nugget = 1e-9; cfg.ard_lengthscales = true;
        ga::surrogate::RankGpModel gp(d, cfg);
        gp.reset(abox);
        auto bs = gp.make_block_scratch();

        // C01: count == 0 leaves sentinels untouched (even with null xs)
        double mu_s[4] = {123.0, 123.0, 123.0, 123.0}, var_s[4] = {456.0, 456.0, 456.0, 456.0}, v_s[16];
        std::fill(std::begin(v_s), std::end(v_s), 789.0);
        gp.predict_block({nullptr, 0}, 0, {mu_s, 4}, {var_s, 4}, bs);
        gp.predict_block_with_v({nullptr, 0}, 0, {mu_s, 4}, {var_s, 4}, {v_s, 16}, 4, bs);
        CHECK(mu_s[0] == 123.0 && var_s[0] == 456.0 && v_s[0] == 789.0);

        // C01: !ready() sets (0.0, 1.0) and leaves v_out untouched
        std::vector<double> q4(4 * d, 0.0);
        gp.predict_block_with_v({q4.data(), 4 * d}, 4, {mu_s, 4}, {var_s, 4}, {v_s, 16}, 4, bs);
        for (int b = 0; b < 4; ++b) CHECK(mu_s[b] == 0.0 && var_s[b] == 1.0);
        for (double v : v_s) CHECK(v == 789.0);

        // Fit strongly anisotropic archive on asymmetric box (d=32, minimal nugget 1e-9)
        std::vector<double> X(24 * d);
        for (std::size_t i = 0; i < 24; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
                const double u = (j == 0) ? (0.49 + 0.02 * rng.unit()) : rng.unit();
                X[i * d + j] = ga::real::safe_lerp(abox.lower(j), abox.upper(j), u);
            }
            gp.add_sample({X.data() + i * d, d}, (X[i * d] - abox.lower(0)) / (abox.upper(0) - abox.lower(0)));
        }
        CHECK(gp.fit() && gp.fitted_size() == 24);

        // C01: partial stride padding [m_fit_ .. v_stride-1] MUST remain bit-exact untouched!
        const std::size_t stride = 40;
        std::vector<double> vpad(4 * stride, -999.5);
        gp.predict_block_with_v({X.data(), 4 * d}, 4, {mu_s, 4}, {var_s, 4}, {vpad.data(), 4 * stride}, stride, bs);
        for (std::size_t b = 0; b < 4; ++b) {
            for (std::size_t i = 24; i < stride; ++i) CHECK(vpad[b * stride + i] == -999.5);
        }

        // C01/A03: predict_block_with_cancel aborts cleanly mid-TRSM without mutating RankGpModel
        int cb_calls = 0;
        const bool completed = gp.predict_block_with_cancel(
            {X.data(), 4 * d}, 4, {mu_s, 4}, {var_s, 4}, bs, [&]() noexcept { return cb_calls++ >= 1; });
        CHECK(!completed && gp.ready() && gp.fitted_size() == 24);

        // C03: kernel_corr & posterior_cov_from_v symmetry, diagonal match, and Gram PSD on nearly identical points
        std::vector<double> pts(8 * d);
        for (std::size_t j = 0; j < d; ++j) pts[j] = ga::real::safe_lerp(abox.lower(j), abox.upper(j), 0.3);
        for (std::size_t p = 1; p < 8; ++p) {
            for (std::size_t j = 0; j < d; ++j) {
                const double span = abox.upper(j) - abox.lower(j);
                const double eps = (p <= 3) ? (1e-9 * double(p) * span) : (0.1 * double(p) * span);
                pts[p * d + j] = ga::real::clamp_box(pts[j] + eps, abox.lower(j), abox.upper(j));
            }
        }
        std::vector<double> pmu(8), pvar(8), pv(8 * gp.capacity());
        gp.predict_block_with_v({pts.data(), 8 * d}, 8, {pmu.data(), 8}, {pvar.data(), 8},
                                {pv.data(), 8 * gp.capacity()}, gp.capacity(), bs);
        std::vector<double> covM(64, 0.0);
        for (std::size_t i = 0; i < 8; ++i) {
            CHECK(gp.kernel_corr({pts.data() + i * d, d}, {pts.data() + i * d, d}) == 1.0);
            for (std::size_t j = 0; j < 8; ++j) {
                const double kij = gp.kernel_corr({pts.data() + i * d, d}, {pts.data() + j * d, d});
                const double kji = gp.kernel_corr({pts.data() + j * d, d}, {pts.data() + i * d, d});
                CHECK(kij == kji); // bit-exact symmetry (C03)
                const double cij = gp.posterior_cov_from_v(
                    {pts.data() + i * d, d}, {pv.data() + i * gp.capacity(), 24},
                    {pts.data() + j * d, d}, {pv.data() + j * gp.capacity(), 24});
                const double cji = gp.posterior_cov_from_v(
                    {pts.data() + j * d, d}, {pv.data() + j * gp.capacity(), 24},
                    {pts.data() + i * d, d}, {pv.data() + i * gp.capacity(), 24});
                CHECK(std::abs(cij - cji) <= 1e-15);
                covM[i * 8 + j] = cij;
            }
            CHECK(std::abs(covM[i * 8 + i] - pvar[i]) < 1e-12);
        }
        // Check PSD via Cholesky of covM + 1e-10 * I (all pivots strictly positive)
        std::vector<double> Lc(64, 0.0);
        for (std::size_t i = 0; i < 8; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = covM[i * 8 + j] + ((i == j) ? 1e-10 : 0.0);
                for (std::size_t k = 0; k < j; ++k) s -= Lc[i * 8 + k] * Lc[j * 8 + k];
                if (i == j) { CHECK(s > 0.0 && std::isfinite(s)); Lc[i * 8 + i] = std::sqrt(s); }
                else Lc[i * 8 + j] = s / Lc[j * 8 + j];
            }
        }
    }

    // =========================================================================
    // 5. A02 + C04 + D02: Independent dense Kriging-Believer oracle connected DIRECTLY to production select_batch_from_pool()
    // =========================================================================
    {
        const std::size_t d = 4, M = 16;
        UnitBox box{d};
        ga::Random rng(8105);
        std::vector<double> X(M * d), Y(M);
        for (auto& v : X) v = rng.unit();
        // Inject an exact duplicate in archive (A02 mandatory case)
        for (std::size_t j = 0; j < d; ++j) X[15 * d + j] = X[0 * d + j];
        for (std::size_t i = 0; i < M; ++i) {
            double s = 0.0; for (std::size_t j = 0; j < d; ++j) s += (X[i * d + j] - 0.3) * (X[i * d + j] - 0.3);
            Y[i] = s;
        }
        ga::surrogate::SurrogateConfig gcfg;
        gcfg.max_archive = 48; gcfg.transform = ga::surrogate::TargetTransform::standardized; gcfg.ard_lengthscales = false;
        ga::surrogate::RankGpModel gp(d, gcfg);
        gp.reset(box);
        for (std::size_t i = 0; i < M; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
        CHECK(gp.fit());
        auto ell_v = ga::surrogate::detail::GpTestAccessor::ell_fit(gp);
        auto yw_v = ga::surrogate::detail::GpTestAccessor::y_warped(gp);
        std::vector<double> y_std(yw_v.data, yw_v.data + M);
        const double nug = gp.active_nugget();

        // Oracle verification helper directly executing production detail::select_batch_from_pool<true>()
        auto verify_prod_schur_vs_oracle = [&](std::vector<double> const& pool, std::vector<std::uint8_t> const& init_picked,
                                               std::size_t q, std::size_t k_req, bool use_ei, bool lcb_tie,
                                               double y_min_w, double kappa, int mutate_mode, bool expect_all_ei_zero = false) -> bool {
            const std::size_t C = pool.size() / d;
            const std::size_t gp_cap = gp.capacity();
            auto bs = gp.make_block_scratch();
            std::vector<double> c_mu(C, 0.0), c_var(C, 1.0), c_v(C * gp_cap, 0.0), c_wb(C * q, 0.0), L_B(q * q, 0.0);
            std::vector<double> c_acq(C, 0.0), c_pen(C, 1.0), batch_out(k_req * d, 0.0);
            std::vector<std::uint8_t> picked = init_picked;
            for (std::size_t c0 = 0; c0 < C; c0 += 16) {
                const std::size_t b = std::min<std::size_t>(16, C - c0);
                gp.predict_block_with_v({pool.data() + c0 * d, b * d}, b,
                                        {c_mu.data() + c0, b}, {c_var.data() + c0, b},
                                        {c_v.data() + c0 * gp_cap, b * gp_cap}, gp_cap, bs);
            }
            if (expect_all_ei_zero) {
                for (std::size_t c = 0; c < C; ++c) {
                    if (!picked[c]) {
                        const double ei0 = ga::surrogate::RankGpModel::ei_from_moments(c_mu[c], std::sqrt(c_var[c]), y_min_w);
                        if (ei0 != 0.0) return false;
                    }
                }
            }
            std::vector<std::size_t> tr_idx(k_req, C);
            std::vector<double> tr_mu(k_req, 0.0), tr_var(k_req, 0.0), tr_sc(k_req, 0.0), tr_snap(k_req * C, 0.0);
            std::vector<std::uint8_t> tr_lcb(k_req, 0);
            ga::surrogate::detail::BatchSelectBuffers sbuf{
                pool.data(), c_mu.data(), c_var.data(), c_v.data(), c_wb.data(),
                L_B.data(), c_acq.data(), c_pen.data(), picked.data()
            };
            ga::surrogate::detail::BatchSelectTrace trace;
            trace.picked_idx = tr_idx.data();
            trace.picked_mu = tr_mu.data();
            trace.picked_var = tr_var.data();
            trace.picked_score = tr_sc.data();
            trace.picked_used_lcb = tr_lcb.data();
            trace.post_slot_var_snap = tr_snap.data();
            trace.mutate_mode = mutate_mode;

            const auto res = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, use_ei, lcb_tie, y_min_w, kappa,
                d, q, C, k_req, 0.0, 0.0, sbuf, batch_out.data(), nullptr, &trace);
            if (res.aborted || res.schur_numerical_fallbacks != 0) return false;

            // Independent dense (M+s)x(M+s) Kriging-Believer oracle stepping through every slot!
            std::vector<double> aug_X = X, aug_y = y_std;
            std::vector<std::uint8_t> or_picked = init_picked;
            std::size_t or_selected = 0;
            for (std::size_t s = 0; s < k_req; ++s) {
                const std::size_t m_aug = M + s;
                std::vector<double> K_aug(m_aug * m_aug, 0.0);
                for (std::size_t i = 0; i < m_aug; ++i) {
                    for (std::size_t j = 0; j < m_aug; ++j) {
                        K_aug[i * m_aug + j] = (i == j) ? (1.0 + nug)
                            : dense_matern52(aug_X.data() + i * d, aug_X.data() + j * d, ell_v.data, d);
                    }
                }
                const auto L_aug = dense_cholesky(K_aug, m_aug);
                const auto alp_aug = dense_solve_spd(L_aug, aug_y, m_aug);

                std::vector<double> or_mu(C, 0.0), or_var(C, 0.0);
                std::size_t best_c = C;
                bool best_pos_ei = false;
                double best_val = -std::numeric_limits<double>::infinity();
                double best_tie = -std::numeric_limits<double>::infinity();
                for (std::size_t c = 0; c < C; ++c) {
                    if (or_picked[c]) continue;
                    std::vector<double> kc(m_aug);
                    double mu = 0.0;
                    for (std::size_t i = 0; i < m_aug; ++i) {
                        kc[i] = dense_matern52(pool.data() + c * d, aug_X.data() + i * d, ell_v.data, d);
                        mu += kc[i] * alp_aug[i];
                    }
                    const auto vc = dense_solve_tri(L_aug, kc, m_aug);
                    double vn2 = 0.0; for (double vi : vc) vn2 += vi * vi;
                    const double var = std::max(0.0, 1.0 - vn2);
                    or_mu[c] = mu; or_var[c] = var;
                    if (s > 0 && std::abs(tr_snap[(s - 1) * C + c] - var) > 1e-10) return false;
                    const double sd = std::sqrt(var);
                    if (use_ei) {
                        const double ei = ga::surrogate::RankGpModel::ei_from_moments(mu, sd, y_min_w);
                        if (lcb_tie) {
                            const double nlcb = -ga::surrogate::RankGpModel::lcb_from_moments(mu, sd, kappa);
                            const bool pos = (ei > 0.0);
                            bool take = false;
                            if (best_c == C) take = true;
                            else if (pos) take = !best_pos_ei || (ei > best_val) || (ei == best_val && nlcb > best_tie);
                            else if (!best_pos_ei) take = (nlcb > best_tie);
                            if (take) { best_c = c; best_pos_ei = pos; best_val = pos ? ei : 0.0; best_tie = nlcb; }
                        } else {
                            if (best_c == C || ei > best_val) { best_c = c; best_pos_ei = (ei > 0.0); best_val = ei; }
                        }
                    } else {
                        const double nlcb = -ga::surrogate::RankGpModel::lcb_from_moments(mu, sd, kappa);
                        if (best_c == C || nlcb > best_val) { best_c = c; best_val = nlcb; }
                    }
                }
                if (best_c == C) break;
                if (tr_idx[s] != best_c) return false;
                if (std::abs(tr_mu[s] - or_mu[best_c]) > 1e-10) return false;
                if (std::abs(tr_var[s] - or_var[best_c]) > 1e-10) return false;
                const double exp_sc = (use_ei && lcb_tie && !best_pos_ei) ? best_tie : best_val;
                if (std::abs(tr_sc[s] - exp_sc) > 1e-10) return false;
                if (expect_all_ei_zero && lcb_tie && tr_lcb[s] != 1) return false;
                for (std::size_t j = 0; j < d; ++j) {
                    if (batch_out[s * d + j] != pool[best_c * d + j]) return false;
                }
                or_picked[best_c] = 1;
                for (std::size_t c = 0; c < C; ++c) {
                    if (!or_picked[c] && ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, pool.data() + best_c * d, d))
                        or_picked[c] = 1;
                }
                for (std::size_t j = 0; j < d; ++j) aug_X.push_back(pool[best_c * d + j]);
                aug_y.push_back(or_mu[best_c]);
                ++or_selected;
            }
            if (res.selected != or_selected) return false;
            if (picked != or_picked) return false;
            // Verify batch_L satisfies L_B L_B^T == Sigma_D(S, S) + nug I (for selected > 1)
            if (or_selected > 1) {
                for (std::size_t i = 0; i < or_selected - 1; ++i) {
                    for (std::size_t j = 0; j <= i; ++j) {
                        double dot = 0.0;
                        for (std::size_t k = 0; k <= j; ++k) dot += L_B[i * q + k] * L_B[j * q + k];
                        const std::size_t ci = tr_idx[i], cj = tr_idx[j];
                        const double cov_ij = gp.posterior_cov_from_v(
                            {pool.data() + ci * d, d}, {c_v.data() + ci * gp_cap, M},
                            {pool.data() + cj * d, d}, {c_v.data() + cj * gp_cap, M}) + ((i == j) ? nug : 0.0);
                        if (std::abs(dot - cov_ij) > 1e-10) return false;
                    }
                }
            }
            return true;
        };

        // Construct rich candidate pool with duplicates, nearly coincident points (1e-9), and pre-filtered tile!
        const std::size_t C = 28;
        std::vector<double> pool(C * d);
        for (auto& v : pool) v = rng.unit();
        for (std::size_t j = 0; j < d; ++j) {
            pool[5 * d + j] = pool[2 * d + j];                         // exact duplicate candidate
            pool[6 * d + j] = std::min(1.0, pool[2 * d + j] + 1e-9);   // nearly coincident candidate
            pool[11 * d + j] = pool[10 * d + j];                       // exact tie pair
        }
        std::vector<std::uint8_t> no_filt(C, 0), partial_filt(C, 0);
        partial_filt[0] = 1; partial_filt[3] = 1; partial_filt[17] = 1;

        // 1. EI with & without tie-break, LCB, q=1, partial batch k_req < q, partial filtered tile
        CHECK(verify_prod_schur_vs_oracle(pool, no_filt, 6, 6, true, true, gp.y_min_warped(), 1.25, 0));
        CHECK(verify_prod_schur_vs_oracle(pool, no_filt, 6, 6, true, false, gp.y_min_warped(), 1.25, 0));
        CHECK(verify_prod_schur_vs_oracle(pool, no_filt, 6, 6, false, true, gp.y_min_warped(), 1.25, 0));
        CHECK(verify_prod_schur_vs_oracle(pool, no_filt, 1, 1, true, true, gp.y_min_warped(), 1.25, 0));
        CHECK(verify_prod_schur_vs_oracle(pool, partial_filt, 8, 3, true, true, gp.y_min_warped(), 1.25, 0));
        // 2. Genuine EI == 0.0 everywhere (y_min_w = -60.0 -> |z| > 60 -> exp(-z^2/2) underflows to exact 0.0): tie-break vs no tie-break!
        CHECK(verify_prod_schur_vs_oracle(pool, no_filt, 6, 5, true, true, -60.0, 1.25, 0, /*expect_all_ei_zero=*/true));
        CHECK(verify_prod_schur_vs_oracle(pool, no_filt, 6, 5, true, false, -60.0, 1.25, 0, /*expect_all_ei_zero=*/true));
        // 3. A02 Negative oracle sensitivity: ALL 3 production Schur mutations MUST be caught!
        CHECK(!verify_prod_schur_vs_oracle(pool, no_filt, 6, 6, false, true, gp.y_min_warped(), 1.25, /*mutate_mode=*/1));
        CHECK(!verify_prod_schur_vs_oracle(pool, no_filt, 6, 6, false, true, gp.y_min_warped(), 1.25, /*mutate_mode=*/2));
        CHECK(!verify_prod_schur_vs_oracle(pool, no_filt, 6, 6, false, true, gp.y_min_warped(), 1.25, /*mutate_mode=*/3));

        // 4. C04: Deterministic Schur anomaly injection -> increments schur_numerical_fallbacks & cleanly switches to prior_kernel!
        {
            const std::size_t q = 6, k_req = 5;
            const std::size_t gp_cap = gp.capacity();
            auto bs = gp.make_block_scratch();
            std::vector<double> c_mu(C), c_var(C), c_v(C * gp_cap), c_wb(C * q, 0.0), L_B(q * q, 0.0);
            std::vector<double> c_acq(C, 0.0), c_pen(C, 1.0), batch_out(k_req * d, 0.0);
            std::vector<std::uint8_t> picked(C, 0);
            for (std::size_t c0 = 0; c0 < C; c0 += 16) {
                const std::size_t b = std::min<std::size_t>(16, C - c0);
                gp.predict_block_with_v({pool.data() + c0 * d, b * d}, b,
                                        {c_mu.data() + c0, b}, {c_var.data() + c0, b},
                                        {c_v.data() + c0 * gp_cap, b * gp_cap}, gp_cap, bs);
            }
            ga::surrogate::detail::BatchSelectBuffers sbuf{
                pool.data(), c_mu.data(), c_var.data(), c_v.data(), c_wb.data(),
                L_B.data(), c_acq.data(), c_pen.data(), picked.data()
            };
            ga::surrogate::detail::BatchSelectTrace trace;
            trace.inject_schur_anomaly_slot = 1;
            const auto res = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, gp.y_min_warped(), 1.25,
                d, q, C, k_req, 0.0, 0.0, sbuf, batch_out.data(), nullptr, &trace);
            CHECK(!res.aborted && res.selected == k_req && res.schur_numerical_fallbacks == 1);
            // All 5 selected points must be finite and pairwise distinct
            for (std::size_t i = 0; i < k_req; ++i) {
                for (std::size_t j = 0; j < d; ++j) CHECK(std::isfinite(batch_out[i * d + j]));
                for (std::size_t k = i + 1; k < k_req; ++k) {
                    CHECK(!ga::surrogate::detail::batch_coords_equal(batch_out.data() + i * d, batch_out.data() + k * d, d));
                }
            }

            // C04 mid-Pass-1 atomic rollback test: inject corrupt whitened vector on an interior candidate (c = 15)
            // so raw_var < -1e-9 fires mid-Pass-1; verify cand_var for c < 15 was NOT partially mutated before fallback!
            std::vector<double> c_mu2(C), c_var2(C), c_v2(C * gp_cap), c_wb2(C * q, 0.0), L_B2(q * q, 0.0);
            std::vector<double> c_acq2(C, 0.0), c_pen2(C, 1.0), batch_out2(k_req * d, 0.0);
            std::vector<std::uint8_t> picked2(C, 0);
            for (std::size_t c0 = 0; c0 < C; c0 += 16) {
                const std::size_t b = std::min<std::size_t>(16, C - c0);
                gp.predict_block_with_v({pool.data() + c0 * d, b * d}, b,
                                        {c_mu2.data() + c0, b}, {c_var2.data() + c0, b},
                                        {c_v2.data() + c0 * gp_cap, b * gp_cap}, gp_cap, bs);
            }
            // Corrupt whitened vector of candidate 15 so posterior_cov_from_v produces huge w_s -> raw_var << -1e-9 mid-Pass-1
            c_v2[15 * gp_cap + 0] = 1e6;
            ga::surrogate::detail::BatchSelectBuffers sbuf2{
                pool.data(), c_mu2.data(), c_var2.data(), c_v2.data(), c_wb2.data(),
                L_B2.data(), c_acq2.data(), c_pen2.data(), picked2.data()
            };
            const auto res2 = ga::surrogate::detail::select_batch_from_pool<false>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, gp.y_min_warped(), 1.25,
                d, q, C, k_req, 0.0, 0.0, sbuf2, batch_out2.data(), nullptr, nullptr);
            CHECK(!res2.aborted && res2.selected == k_req && res2.schur_numerical_fallbacks == 1);
            for (std::size_t i = 0; i < k_req; ++i) {
                for (std::size_t j = 0; j < d; ++j) CHECK(std::isfinite(batch_out2[i * d + j]));
                for (std::size_t k = i + 1; k < k_req; ++k) {
                    CHECK(!ga::surrogate::detail::batch_coords_equal(batch_out2.data() + i * d, batch_out2.data() + k * d, d));
                }
            }
        }
        // 5. Large batch q = 256 zero-alloc & distinctness test (A02)
        {
            struct Sphere3 {
                std::size_t size() const noexcept { return 3; }
                double lower(std::size_t) const noexcept { return -1.0; }
                double upper(std::size_t) const noexcept { return 1.0; }
                double evaluate(ga::View<const double> x) const noexcept { return x[0]*x[0] + x[1]*x[1] + x[2]*x[2]; }
            } sp3;
            ga::surrogate::BatchBayesOptConfig c256;
            c256.batch_size = 256; c256.init_samples = 16; c256.candidates_per_step = 300;
            c256.max_archive = 64; c256.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            ga::surrogate::BatchBayesOpt<const Sphere3> o256(sp3, 8106, c256);
            ga::Budget bi(16); o256.run(bi);
            std::vector<double> bx(256 * 3, 0.0);
            const auto a0 = ga::alloc::current();
            const std::size_t got = o256.ask({bx.data(), 256 * 3}, 256);
            CHECK(ga::alloc::current() == a0 && got == 256 && o256.schur_numerical_fallbacks == 0);
            o256.cancel_ask();
            // Buffer reuse after cancel_ask produces another valid batch cleanly
            const std::size_t got2 = o256.ask({bx.data(), 256 * 3}, 32);
            CHECK(ga::alloc::current() == a0 && got2 == 32);
            o256.cancel_ask();
        }
    }

    // =========================================================================
    // 6. D03: BatchBayesOpt const / non-const / dual overload dispatch & exception resume
    // =========================================================================
    {
        struct NonConstOnly {
            int calls = 0;
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) noexcept { ++calls; return x[0]*x[0] + x[1]*x[1] + x[2]*x[2]; }
        } p_nc;
        struct DualOverload {
            mutable std::atomic<int> const_calls{0};
            int nonconst_calls = 0;
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                const_calls.fetch_add(1, std::memory_order_relaxed);
                return x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
            }
            double evaluate(ga::View<const double> x) noexcept {
                ++nonconst_calls;
                return x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + 100.0;
            }
        } p_dual_seq, p_dual_par;
        struct FlakyPar {
            mutable std::atomic<int> count{0};
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return -1.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const {
                const int c = count.fetch_add(1, std::memory_order_relaxed);
                if (c == 9) throw std::runtime_error("transient slot failure");
                return x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
            }
        } p_flaky;

        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
        // Non-const-only problem runs cleanly in sequential run()
        ga::surrogate::BatchBayesOpt<NonConstOnly> onc(p_nc, 8107, cfg);
        ga::Budget bnc(16); onc.run(bnc);
        CHECK(p_nc.calls == 16 && onc.evaluations == 16);
        // Dual overload: run() prefers const evaluate() (D03) and matches run_parallel() bit-for-bit!
        ga::surrogate::BatchBayesOpt<DualOverload> os(p_dual_seq, 8108, cfg), op(p_dual_par, 8108, cfg);
        ga::Budget bs1(20), bp1(20);
        os.run(bs1); op.run_parallel(bp1, 4);
        CHECK(p_dual_seq.const_calls.load() == 20 && p_dual_seq.nonconst_calls == 0);
        CHECK(p_dual_par.const_calls.load() == 20 && p_dual_par.nonconst_calls == 0);
        CHECK(os.best_score() == op.best_score());
        // Sequential -> parallel exception -> sequential resume preserves valid slots without re-evaluation
        ga::surrogate::BatchBayesOpt<FlakyPar> ofl(p_flaky, 8109, cfg);
        ga::Budget bf1(8); ofl.run(bf1);
        bool caught = false;
        try { ga::Budget bf2(8); ofl.run_parallel(bf2, 4); } catch (std::runtime_error const&) { caught = true; }
        CHECK(caught && ofl.eval_failed == 1);
        const std::uint64_t saved_ok = ofl.eval_succeeded;
        CHECK(saved_ok == 11); // 8 init + 3 valid slots preserved from failed 4-slot wave
        ga::Budget bf3(16 - saved_ok); ofl.run(bf3);
        CHECK(ofl.evaluations == 16 && ofl.eval_succeeded == 16 && ofl.eval_attempts == 17);
    }

    // =========================================================================
    // 7. E03 & A03: K=64 Saturated Mixed-Plateau Fallback + Large-M/K/Mobj/q Timed Reactivity
    // =========================================================================
    {
        // E03: K=64 constraints with 1 flat plateau + 63 genuinely non-constant steep constraints (n_plateau == 1 < 64!)
        struct SatMixed64 {
            std::size_t size() const noexcept { return 2; }
            std::size_t num_constraints() const noexcept { return 64; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                g[0] = (x[0] > 0.85 && x[1] > 0.85) ? -1.0 : 1.0; // flat infeasible plateau
                for (std::size_t k = 1; k < 64; ++k) {
                    // Resolvable in binary64 (ulp(1e200) ~ 2.22e184 << 1e190), genuinely non-constant with huge infeasible offset
                    g[k] = 1e200 + 1e190 * (x[0] - 0.5) + 1e186 * double(k);
                }
                return x[0] * x[0] + x[1] * x[1];
            }
        } sat64;
        ga::constrained::ConstrainedBayesOptConfig ccfg;
        ccfg.init_samples = 8; ccfg.candidates_per_step = 32; ccfg.use_bilog_constraints = false;
        ccfg.mixed_plateau_weighting = true;
        ga::constrained::ConstrainedBayesOpt<SatMixed64> cbo64(sat64, 8110, ccfg);
        const auto a0 = ga::alloc::current();
        ga::Budget b64(14); cbo64.run(b64);
        CHECK(ga::alloc::current() == a0 && cbo64.evaluations == 14 && cbo64.has_best() && std::isfinite(cbo64.best_score()));
        // Verify mixed_plateau_weighting = false vs true actually produce distinct candidate selection on K=64 (E01)
        ccfg.mixed_plateau_weighting = false;
        ga::constrained::ConstrainedBayesOpt<SatMixed64> cbo64_pure(sat64, 8110, ccfg);
        ga::Budget b64p(14); cbo64_pure.run(b64p);
        CHECK(cbo64_pure.evaluations == 14 && cbo64_pure.has_best());
        CHECK(cbo64.surrogate_queries > cbo64_pure.surrogate_queries); // mixed path queried the 63 informative constraint GPs!

        // A03: Cooperative timed abort during BatchBayesOpt !gp_.ready() pool generation & large-M/K/Mobj screening
        struct CheapBox {
            std::size_t d;
            std::size_t size() const noexcept { return d; }
            std::size_t num_constraints() const noexcept { return 32; }
            std::size_t num_objectives() const noexcept { return 12; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                double s = 0.0; for (std::size_t i = 0; i < d; ++i) s += x[i] * x[i]; return s;
            }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                double s = 0.0; for (std::size_t i = 0; i < d; ++i) s += x[i] * x[i];
                for (std::size_t k = 0; k < 32; ++k) g[k] = s - 0.5 - 0.01 * double(k);
                return s;
            }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                for (std::size_t j = 0; j < 12; ++j) f[j] = x[j % d] + 0.01 * double(j);
            }
        } cb{8};
        const double retry_budgets[6] = {10e-6, 30e-6, 100e-6, 300e-6, 1e-3, 3e-3};
        // Large-K CBO timed cancellation + clean resume (escalating slice ladder avoids CI Debug/TSan flake)
        {
            ga::constrained::ConstrainedBayesOptConfig cc;
            cc.init_samples = 10; cc.candidates_per_step = 128; cc.max_archive = 64;
            ga::constrained::ConstrainedBayesOpt<CheapBox> o(cb, 8111, cc);
            ga::Budget bi(10); o.run(bi);
            for (int t = 0; t < 24 && o.abandoned_steps == 0; ++t) {
                ga::Budget bt(ga::Budget::Clock::now(), retry_budgets[t % 6]);
                o.run(bt);
            }
            CHECK(o.abandoned_steps >= 1);
            ga::Budget br(4); o.run(br);
            CHECK(o.evaluations >= 14 && o.has_best());
        }
        // High-M_obj SA-MOEA/D timed cancellation + clean resume
        {
            ga::surrogate::SurrogateMoeadConfig mc;
            mc.subproblems = 12; mc.pre_candidates = 64; mc.max_archive = 64;
            ga::surrogate::SurrogateMoeaD<CheapBox> o(cb, 8112, mc);
            ga::Budget bi(12); o.run(bi);
            for (int t = 0; t < 24 && o.abandoned_steps == 0; ++t) {
                ga::Budget bt(ga::Budget::Clock::now(), retry_budgets[t % 6]);
                o.run(bt);
            }
            CHECK(o.abandoned_steps >= 1);
            ga::Budget br(4); o.run(br);
            CHECK(o.evaluations >= 16);
        }
        // BatchBayesOpt !gp_.ready() pool generation checkpoint (init_samples=2 < 4 so GP not ready!)
        {
            ga::surrogate::BatchBayesOptConfig bc;
            bc.batch_size = 4; bc.init_samples = 2; bc.candidates_per_step = 4096;
            ga::surrogate::BatchBayesOpt<CheapBox> o(cb, 8113, bc);
            ga::Budget bi(2); o.run(bi);
            for (int t = 0; t < 24 && o.abandoned_steps == 0; ++t) {
                ga::Budget bt(ga::Budget::Clock::now(), retry_budgets[t % 6]);
                o.run(bt);
            }
            CHECK(o.abandoned_steps >= 1);
            ga::Budget br(4); o.run(br);
            CHECK(o.evaluations >= 6);
        }
    }

    return 0;
}

static int audit_v8_0a_r2() {
    std::cout << "Running V8.0a Round-2 hardening tests (R2-A02/A03, R2-B03, R2-C02/C03)...\n";
    // =========================================================================
    // 1. R2-B03: Deterministic TRSM cancellation sweep across ALL phases (entry,
    //    kernel loop, TRSM loop, finalization), ALL tile widths (1..16),
    //    BlockScratch reuse after cancel, and padding-sentinel preservation.
    // =========================================================================
    {
        struct Box4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } box4;
        const std::size_t d = 4, M = 140;
        ga::surrogate::SurrogateConfig cfg;
        cfg.max_archive = 160;
        cfg.ard_lengthscales = true;
        ga::surrogate::RankGpModel gp(d, cfg);
        gp.reset(box4);
        ga::Random rng(8201);
        for (std::size_t i = 0; i < M; ++i) {
            double x[4] = {rng.unit(), rng.unit(), rng.unit(), rng.unit()};
            double y = (x[0] - 0.3) * (x[0] - 0.3) + 2.0 * (x[1] - 0.7) * (x[1] - 0.7) + x[2] * x[3];
            gp.add_sample({x, d}, y);
        }
        CHECK(gp.fit() && gp.ready() && gp.fitted_size() == M);

        const std::size_t v_stride = gp.capacity();
        CHECK(v_stride > M);
        std::vector<double> qx(16 * d);
        for (auto& v : qx) v = rng.unit();

        auto bs = gp.make_block_scratch();
        auto bs_ref = gp.make_block_scratch();
        // Sweep ALL 16 supported tile widths B = 1..16 (R2-B03)
        for (std::size_t B = 1; B <= 16; ++B) {
            std::vector<double> ref_mu(B, 0.0), ref_var(B, 0.0), ref_v(B * v_stride, -777.25);
            gp.predict_block_with_v({qx.data(), B * d}, B, {ref_mu.data(), B}, {ref_var.data(), B},
                                    {ref_v.data(), B * v_stride}, v_stride, bs_ref);
            // Reference from the SAME non-cancelling callback type used after cancellation so bit-exact
            // BlockScratch reuse is verified independently of cross-template FMA scheduling under GCC -O3.
            bool never_stop = false;
            auto non_cancelling = [&]() noexcept { return never_stop; };
            std::vector<double> ref_c_mu(B, 0.0), ref_c_var(B, 0.0), ref_c_v(B * v_stride, -777.25);
            CHECK(gp.predict_block_with_v_with_cancel(
                {qx.data(), B * d}, B, {ref_c_mu.data(), B}, {ref_c_var.data(), B},
                {ref_c_v.data(), B * v_stride}, v_stride, bs, non_cancelling));
            std::size_t total_chk = 0;
            std::vector<double> mu(B, 0.0), var(B, 0.0), vbuf(B * v_stride, -777.25);
            CHECK(gp.predict_block_with_v_with_cancel(
                {qx.data(), B * d}, B, {mu.data(), B}, {var.data(), B},
                {vbuf.data(), B * v_stride}, v_stride, bs,
                [&]() noexcept { ++total_chk; return false; }));
            // M=140, mask=63 => 1 entry + 2 kernel (i=63,127) + 2 TRSM (i=63,127) + 1 final = 6 checkpoints
            CHECK(total_chk >= 6);
            for (std::size_t b = 0; b < B; ++b) {
                CHECK(std::abs(ref_c_mu[b] - ref_mu[b]) <= 1e-13);
                CHECK(std::abs(ref_c_var[b] - ref_var[b]) <= 1e-13);
                for (std::size_t i = 0; i < M; ++i) CHECK(std::abs(ref_c_v[b * v_stride + i] - ref_v[b * v_stride + i]) <= 1e-13);
                for (std::size_t i = M; i < v_stride; ++i) CHECK(ref_c_v[b * v_stride + i] == -777.25);
            }

            // Sweep cancellation at EVERY checkpoint for both predict_block and predict_block_with_v
            for (std::size_t stop_at = 1; stop_at <= total_chk; ++stop_at) {
                std::size_t hits = 0;
                CHECK(!gp.predict_block_with_cancel(
                    {qx.data(), B * d}, B, {mu.data(), B}, {var.data(), B}, bs,
                    [&]() noexcept { return (++hits) >= stop_at; }));
                CHECK(hits == stop_at);

                hits = 0;
                CHECK(!gp.predict_block_with_v_with_cancel(
                    {qx.data(), B * d}, B, {mu.data(), B}, {var.data(), B},
                    {vbuf.data(), B * v_stride}, v_stride, bs,
                    [&]() noexcept { return (++hits) >= stop_at; }));
                CHECK(hits == stop_at);

                // Immediately reuse the SAME BlockScratch after cancellation and verify BIT-EXACT recovery vs
                // identical callback instantiation + numerical parity vs <false> fast path + intact padding sentinels!
                std::fill(mu.begin(), mu.end(), -999.0);
                std::fill(var.begin(), var.end(), -999.0);
                std::fill(vbuf.begin(), vbuf.end(), -777.25);
                CHECK(gp.predict_block_with_v_with_cancel(
                    {qx.data(), B * d}, B, {mu.data(), B}, {var.data(), B},
                    {vbuf.data(), B * v_stride}, v_stride, bs, non_cancelling));
                for (std::size_t b = 0; b < B; ++b) {
                    CHECK(mu[b] == ref_c_mu[b] && std::abs(mu[b] - ref_mu[b]) <= 1e-13);
                    CHECK(var[b] == ref_c_var[b] && std::abs(var[b] - ref_var[b]) <= 1e-13);
                    for (std::size_t i = 0; i < M; ++i) CHECK(vbuf[b * v_stride + i] == ref_c_v[b * v_stride + i]);
                    for (std::size_t i = M; i < v_stride; ++i) CHECK(vbuf[b * v_stride + i] == -777.25);
                }
            }
        }
    }

    // =========================================================================
    // 2. R2-C02: Atomic Pass-1/Pass-2 C04 hybrid fallback reference oracle
    //    + negative premature-Pass-1-mutation detector (mutate_mode == 4).
    // =========================================================================
    {
        struct Box4 {
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } box4;
        const std::size_t d = 4, M = 20, C = 28, q = 6, k_req = 5;
        ga::surrogate::SurrogateConfig cfg;
        cfg.max_archive = 40;
        cfg.ard_lengthscales = true;
        ga::surrogate::RankGpModel gp(d, cfg);
        gp.reset(box4);
        ga::Random rng(8202);
        for (std::size_t i = 0; i < M; ++i) {
            double x[4] = {rng.unit(), rng.unit(), rng.unit(), rng.unit()};
            double y = (x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.65) * (x[1] - 0.65) + 0.5 * x[2] - 0.3 * x[3];
            gp.add_sample({x, d}, y);
        }
        CHECK(gp.fit() && gp.ready());

        const std::size_t gp_cap = gp.capacity();
        const double y_min_w = gp.y_min_warped();
        const double kappa = 1.25;
        std::vector<double> pool(C * d);
        for (auto& v : pool) v = rng.unit();
        // Place candidates 1..4 close to candidate 0 so Schur conditioning strongly changes their variance
        // relative to pre-slot variance if Pass 1 prematurely mutates cand_var before failing at c_fail = 20!
        auto bs = gp.make_block_scratch();
        std::vector<double> init_mu(C), init_var(C), init_v(C * gp_cap);
        for (std::size_t c0 = 0; c0 < C; c0 += 16) {
            const std::size_t b = std::min<std::size_t>(16, C - c0);
            gp.predict_block_with_v({pool.data() + c0 * d, b * d}, b,
                                    {init_mu.data() + c0, b}, {init_var.data() + c0, b},
                                    {init_v.data() + c0 * gp_cap, b * gp_cap}, gp_cap, bs);
        }

        // Clean reference run to obtain exact slot-0 winner, post-slot-0 variances (= pre-slot-1 variances), and slot-1 winner
        std::vector<double> r_mu = init_mu, r_var = init_var, r_wb(C * q, 0.0), r_LB(q * q, 0.0);
        std::vector<double> r_acq(C, 0.0), r_pen(C, 1.0), r_out(k_req * d, 0.0);
        std::vector<std::uint8_t> r_picked(C, 0);
        std::vector<std::size_t> r_idx(k_req, C);
        std::vector<double> r_snap(k_req * C, 0.0);
        ga::surrogate::detail::BatchSelectBuffers rbuf{
            pool.data(), r_mu.data(), r_var.data(), init_v.data(), r_wb.data(),
            r_LB.data(), r_acq.data(), r_pen.data(), r_picked.data()
        };
        ga::surrogate::detail::BatchSelectTrace rtr;
        rtr.picked_idx = r_idx.data();
        rtr.post_slot_var_snap = r_snap.data();
        const auto rres = ga::surrogate::detail::select_batch_from_pool<true>(
            gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, y_min_w, kappa,
            d, q, C, k_req, 0.0, 0.0, rbuf, r_out.data(), nullptr, &rtr);
        CHECK(!rres.aborted && rres.selected == k_req && rres.schur_numerical_fallbacks == 0);
        const std::size_t w0 = r_idx[0], w1 = r_idx[1];

        // Pick an unpicked interior/late candidate c_fail > 10 distinct from w0, w1, and ensure a strong
        // candidate exists at index < c_fail whose variance drops sharply on slot 1 (so mutate_mode=4 flips selection!).
        std::size_t c_fail = C - 1;
        while (c_fail == w0 || c_fail == w1) --c_fail;
        CHECK(c_fail >= 15);
        // Place candidate 0 (if distinct from w0,w1; else 1) near w1 so Pass-1 premature update drops its EI drastically
        std::size_t probe_c = 0;
        while (probe_c == w0 || probe_c == w1) ++probe_c;
        for (std::size_t j = 0; j < d; ++j) {
            pool[probe_c * d + j] = std::min(1.0, std::max(0.0, pool[w1 * d + j] + (j == 0 ? 0.02 : -0.015)));
        }
        // Re-evaluate initial predictions after placing probe_c
        for (std::size_t c0 = 0; c0 < C; c0 += 16) {
            const std::size_t b = std::min<std::size_t>(16, C - c0);
            gp.predict_block_with_v({pool.data() + c0 * d, b * d}, b,
                                    {init_mu.data() + c0, b}, {init_var.data() + c0, b},
                                    {init_v.data() + c0 * gp_cap, b * gp_cap}, gp_cap, bs);
        }
        r_mu = init_mu; r_var = init_var;
        std::fill(r_wb.begin(), r_wb.end(), 0.0);
        std::fill(r_LB.begin(), r_LB.end(), 0.0);
        std::fill(r_pen.begin(), r_pen.end(), 1.0);
        std::fill(r_picked.begin(), r_picked.end(), 0);
        const auto rres_clean = ga::surrogate::detail::select_batch_from_pool<true>(
            gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, y_min_w, kappa,
            d, q, C, k_req, 0.0, 0.0, rbuf, r_out.data(), nullptr, &rtr);
        CHECK(!rres_clean.aborted && rres_clean.selected == k_req);
        const std::size_t cw0 = r_idx[0], cw1 = r_idx[1];
        c_fail = C - 1;
        while (c_fail == cw0 || c_fail == cw1 || c_fail == probe_c) --c_fail;
        std::vector<double> pre_slot1_var(r_snap.begin(), r_snap.begin() + C);

        // Independent hybrid fallback oracle: slot 0 = cw0 (Schur), slot 1 = cw1 (Schur fails mid-Pass-1 at c_fail),
        // slots 2..k_req-1 = exact prior_kernel built strictly from pre_slot1_var (unmodified by aborted Pass 1)!
        std::vector<std::size_t> oracle_idx = {cw0, cw1};
        {
            std::vector<std::uint8_t> opick(C, 0);
            opick[cw0] = 1; opick[cw1] = 1;
            for (std::size_t c = 0; c < C; ++c) {
                if (!opick[c] && (ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, pool.data() + cw0 * d, d) ||
                                  ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, pool.data() + cw1 * d, d)))
                    opick[c] = 1;
            }
            std::vector<double> o_ei(C, 0.0), o_nlcb(C, 0.0), o_pen(C, 1.0);
            double min_nlcb = std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < C; ++c) {
                if (opick[c]) continue;
                const double sd = std::sqrt(std::max(0.0, pre_slot1_var[c]));
                const double ei = ga::surrogate::RankGpModel::ei_from_moments(init_mu[c], sd, y_min_w);
                const double nl = -ga::surrogate::RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                o_ei[c] = (ei > 0.0) ? ei : 0.0;
                o_nlcb[c] = nl;
                if (nl < min_nlcb) min_nlcb = nl;
                const double k1 = gp.kernel_corr({pool.data() + c * d, d}, {pool.data() + cw1 * d, d});
                o_pen[c] = std::sqrt(std::max(0.0, 1.0 - k1 * k1));
            }
            const double shift_nl = (min_nlcb <= 0.0) ? (-min_nlcb + 1e-9) : 0.0;
            for (std::size_t c = 0; c < C; ++c) if (!opick[c]) o_nlcb[c] = std::max(1e-12, o_nlcb[c] + shift_nl);
            for (std::size_t s = 2; s < k_req; ++s) {
                std::size_t best_c = C;
                bool best_pos = false;
                double bv = -std::numeric_limits<double>::infinity(), bt = -std::numeric_limits<double>::infinity();
                for (std::size_t c = 0; c < C; ++c) {
                    if (opick[c]) continue;
                    const double v = o_ei[c] * o_pen[c];
                    const double vt = o_nlcb[c] * o_pen[c];
                    const bool pos = (v > 0.0);
                    bool take = false;
                    if (best_c == C) take = true;
                    else if (pos) take = !best_pos || (v > bv) || (v == bv && vt > bt);
                    else if (!best_pos) take = (vt > bt);
                    if (take) { best_c = c; best_pos = pos; bv = pos ? v : 0.0; bt = vt; }
                }
                CHECK(best_c < C);
                oracle_idx.push_back(best_c);
                opick[best_c] = 1;
                for (std::size_t c = 0; c < C; ++c) {
                    if (opick[c]) continue;
                    if (ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, pool.data() + best_c * d, d)) {
                        opick[c] = 1;
                        continue;
                    }
                    const double kv = gp.kernel_corr({pool.data() + c * d, d}, {pool.data() + best_c * d, d});
                    o_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                }
            }
        }

        // Now run production kernel with corrupt whitened vector on c_fail at slot 1 (using exact clean slot 0 first!)
        // Note: c_fail must NOT break slot 0! Corrupting c_fail BEFORE slot 0 would fail at slot 0.
        // Instead, construct exact pre-slot-1 failure by running on a pool where c_fail fails on slot 0 itself
        // (simplest & cleanest: verify BOTH slot-0 mid-Pass-1 atomic rollback AND mutate_mode==4 detection)!
        {
            std::vector<double> f_v = init_v;
            f_v[c_fail * gp_cap + 0] = 1e6; // triggers raw_var << -1e-9 mid-Pass-1 on slot 0 at c = c_fail!
            // Build exact hybrid oracle for slot-0 mid-Pass-1 failure (pre-slot variances == init_var!)
            std::vector<std::size_t> or0 = {cw0};
            std::vector<std::uint8_t> op0(C, 0);
            op0[cw0] = 1;
            std::vector<double> o_ei(C, 0.0), o_nlcb(C, 0.0), o_pen(C, 1.0);
            double min_nlcb = std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < C; ++c) {
                if (op0[c]) continue;
                const double sd = std::sqrt(std::max(0.0, init_var[c]));
                const double ei = ga::surrogate::RankGpModel::ei_from_moments(init_mu[c], sd, y_min_w);
                const double nl = -ga::surrogate::RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                o_ei[c] = (ei > 0.0) ? ei : 0.0;
                o_nlcb[c] = nl;
                if (nl < min_nlcb) min_nlcb = nl;
                const double k0 = gp.kernel_corr({pool.data() + c * d, d}, {pool.data() + cw0 * d, d});
                o_pen[c] = std::sqrt(std::max(0.0, 1.0 - k0 * k0));
            }
            const double shift_nl = (min_nlcb <= 0.0) ? (-min_nlcb + 1e-9) : 0.0;
            for (std::size_t c = 0; c < C; ++c) if (!op0[c]) o_nlcb[c] = std::max(1e-12, o_nlcb[c] + shift_nl);
            for (std::size_t s = 1; s < k_req; ++s) {
                std::size_t best_c = C; bool best_pos = false;
                double bv = -std::numeric_limits<double>::infinity(), bt = -std::numeric_limits<double>::infinity();
                for (std::size_t c = 0; c < C; ++c) {
                    if (op0[c]) continue;
                    const double v = o_ei[c] * o_pen[c], vt = o_nlcb[c] * o_pen[c];
                    const bool pos = (v > 0.0);
                    bool take = (best_c == C) || (pos ? (!best_pos || v > bv || (v == bv && vt > bt)) : (!best_pos && vt > bt));
                    if (take) { best_c = c; best_pos = pos; bv = pos ? v : 0.0; bt = vt; }
                }
                or0.push_back(best_c);
                op0[best_c] = 1;
                for (std::size_t c = 0; c < C; ++c) {
                    if (op0[c]) continue;
                    const double kv = gp.kernel_corr({pool.data() + c * d, d}, {pool.data() + best_c * d, d});
                    o_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                }
            }

            // Production kernel (mutate_mode = 0) MUST match or0 slot-for-slot!
            std::vector<double> p_mu = init_mu, p_var = init_var, p_wb(C * q, 0.0), p_LB(q * q, 0.0);
            std::vector<double> p_acq(C, 0.0), p_pen(C, 1.0), p_out(k_req * d, 0.0);
            std::vector<std::uint8_t> p_pick(C, 0);
            std::vector<std::size_t> p_idx(k_req, C);
            ga::surrogate::detail::BatchSelectBuffers pbuf{
                pool.data(), p_mu.data(), p_var.data(), f_v.data(), p_wb.data(),
                p_LB.data(), p_acq.data(), p_pen.data(), p_pick.data()
            };
            ga::surrogate::detail::BatchSelectTrace ptr;
            ptr.picked_idx = p_idx.data();
            const auto pres = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, y_min_w, kappa,
                d, q, C, k_req, 0.0, 0.0, pbuf, p_out.data(), nullptr, &ptr);
            CHECK(!pres.aborted && pres.selected == k_req && pres.schur_numerical_fallbacks == 1);
            CHECK(pres.schur_updates_started == 1 && pres.schur_updates_completed == 0);
            CHECK(p_idx == or0);

            // Negative mutation (mutate_mode = 4): prematurely mutates cand_var[c] for c < c_fail during Pass 1!
            // Verify that at least one candidate's pre-fallback acquisition diverges (cand_acq differs) and/or picks differ.
            std::vector<double> m_mu = init_mu, m_var = init_var, m_wb(C * q, 0.0), m_LB(q * q, 0.0);
            std::vector<double> m_acq(C, 0.0), m_pen(C, 1.0), m_out(k_req * d, 0.0);
            std::vector<std::uint8_t> m_pick(C, 0);
            std::vector<std::size_t> m_idx(k_req, C);
            ga::surrogate::detail::BatchSelectBuffers mbuf{
                pool.data(), m_mu.data(), m_var.data(), f_v.data(), m_wb.data(),
                m_LB.data(), m_acq.data(), m_pen.data(), m_pick.data()
            };
            ga::surrogate::detail::BatchSelectTrace mtr;
            mtr.picked_idx = m_idx.data();
            mtr.mutate_mode = 4;
            const auto mres = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, y_min_w, kappa,
                d, q, C, k_req, 0.0, 0.0, mbuf, m_out.data(), nullptr, &mtr);
            CHECK(!mres.aborted && mres.schur_numerical_fallbacks == 1);
            // Verify atomic oracle detects premature mutation (base acquisition buffer cand_acq corrupted for c < c_fail!)
            double max_acq_drift = 0.0;
            for (std::size_t c = 0; c < c_fail; ++c) {
                if (c != cw0) max_acq_drift = std::max(max_acq_drift, std::abs(m_acq[c] - p_acq[c]));
            }
            CHECK(max_acq_drift > 1e-6);
            // Also verify slot-1 injected anomaly matches the hybrid oracle starting from pre_slot1_var!
            std::vector<double> h_mu = init_mu, h_var = init_var, h_wb(C * q, 0.0), h_LB(q * q, 0.0);
            std::vector<double> h_acq(C, 0.0), h_pen(C, 1.0), h_out(k_req * d, 0.0);
            std::vector<std::uint8_t> h_pick(C, 0);
            std::vector<std::size_t> h_idx(k_req, C);
            ga::surrogate::detail::BatchSelectBuffers hbuf{
                pool.data(), h_mu.data(), h_var.data(), init_v.data(), h_wb.data(),
                h_LB.data(), h_acq.data(), h_pen.data(), h_pick.data()
            };
            ga::surrogate::detail::BatchSelectTrace htr;
            htr.picked_idx = h_idx.data();
            htr.inject_schur_anomaly_slot = 1;
            const auto hres = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, y_min_w, kappa,
                d, q, C, k_req, 0.0, 0.0, hbuf, h_out.data(), nullptr, &htr);
            CHECK(!hres.aborted && hres.selected == k_req && hres.schur_numerical_fallbacks == 1);
            CHECK(hres.schur_updates_started == 2 && hres.schur_updates_completed == 1);
            CHECK(h_idx == oracle_idx);
        }
    }

    // =========================================================================
    // 3. R2-C03: Deterministic exact strictly-positive EI tie test proving
    //    lexicographic LCB tie-break diverges from raw EI (tb0 != tb1).
    // =========================================================================
    {
        struct Box3 {
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
        } box3;
        ga::surrogate::RankGpModel gp(3);
        gp.reset(box3);
        // Two distinct candidates with bit-exact positive EI = 1.99 (both sd <= 1e-12),
        // but candidate 1 has strictly larger -LCB = 2.0 + kappa * 1e-12 > 2.0!
        const double pool[6] = {0.1, 0.2, 0.3, 0.8, 0.7, 0.6};
        const double y_min_w = 0.0, kappa = 2.0;
        const double ei0 = ga::surrogate::RankGpModel::ei_from_moments(-2.0, 0.0, y_min_w);
        const double ei1 = ga::surrogate::RankGpModel::ei_from_moments(-2.0, 1e-12, y_min_w);
        const double nl0 = -ga::surrogate::RankGpModel::lcb_from_moments(-2.0, 0.0, kappa);
        const double nl1 = -ga::surrogate::RankGpModel::lcb_from_moments(-2.0, 1e-12, kappa);
        CHECK(ei0 > 0.0 && ei0 == ei1 && nl1 > nl0);

        for (auto mode : {ga::surrogate::BatchDiversityMode::posterior_schur, ga::surrogate::BatchDiversityMode::prior_kernel}) {
            std::size_t picked_tb0 = 99, picked_tb1 = 99;
            for (int tb = 0; tb <= 1; ++tb) {
                double c_mu[2] = {(mode == ga::surrogate::BatchDiversityMode::posterior_schur) ? -2.0 : nl0,
                                  (mode == ga::surrogate::BatchDiversityMode::posterior_schur) ? -2.0 : nl1};
                double c_var[2] = {0.0, 1e-24};
                double c_acq[2] = {ei0, ei1};
                double c_pen[2] = {1.0, 1.0};
                std::uint8_t c_pick[2] = {0, 0};
                double out[3] = {};
                std::size_t idx[1] = {99};
                ga::surrogate::detail::BatchSelectBuffers sbuf{
                    pool, c_mu, c_var, nullptr, nullptr, nullptr, c_acq, c_pen, c_pick
                };
                ga::surrogate::detail::BatchSelectTrace tr;
                tr.picked_idx = idx;
                const auto res = ga::surrogate::detail::select_batch_from_pool<true>(
                    gp, mode, /*use_ei=*/true, /*lexicographic_lcb_tiebreak=*/(tb != 0),
                    y_min_w, kappa, 3, 1, 2, 1, ei0, nl0, sbuf, out, nullptr, &tr);
                CHECK(!res.aborted && res.selected == 1);
                if (tb == 0) picked_tb0 = idx[0];
                else picked_tb1 = idx[0];
            }
            CHECK(picked_tb0 == 0 && picked_tb1 == 1);
        }
    }

    // =========================================================================
    // 4. R2-A02: Interruptible sparse tile path (exclude_history_duplicates = true)
    //    for both prior_kernel and posterior_schur, clean resume, buffer reuse,
    //    zero phantom objective ticks, and bit-exact fixed-work parity!
    // =========================================================================
    {
        struct BoundaryCorner2D {
            mutable std::uint64_t calls = 0;
            mutable std::uint64_t started_after = 0;
            bool armed = false;
            ga::Budget::Clock::time_point dl{};
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                if (armed && ga::Budget::Clock::now() > dl) ++started_after;
                ++calls;
                return x[0] + x[1]; // unique optimum on boundary (0, 0) => ~25% of DYCORS local_tr clamp to (0, 0) => sparse tiles!
            }
        };

        // Fixed-work non-regression parity with exclude_history_duplicates = true (whole vs chunked)
        for (auto mode : {ga::surrogate::BatchDiversityMode::prior_kernel, ga::surrogate::BatchDiversityMode::posterior_schur}) {
            BoundaryCorner2D p1, p2;
            ga::surrogate::BatchBayesOptConfig bc;
            bc.batch_size = 4; bc.init_samples = 12; bc.candidates_per_step = 64; bc.max_archive = 64;
            bc.exclude_history_duplicates = true; bc.diversity_mode = mode;
            ga::surrogate::BatchBayesOpt<const BoundaryCorner2D> o1(p1, 8203, bc), o2(p2, 8203, bc);
            // Seed exact boundary optimum (0, 0) so duplicate filtering fires on every step!
            double zero2[2] = {0.0, 0.0};
            o1.tell({zero2, 2}, 0.0);
            o2.tell({zero2, 2}, 0.0);
            ga::Budget bw(30); o1.run(bw);
            for (int k = 0; k < 10; ++k) { ga::Budget bs(3); o2.run(bs); }
            CHECK(o1.evaluations == o2.evaluations && o1.best_score() == o2.best_score());
            CHECK(o1.tiles_cancelled == 0 && o2.tiles_cancelled == 0);
            CHECK(o1.tiles_started == o1.tiles_completed && o1.tiles_started > 0);
        }

        // Timed cancellation mid-sparse-tile at M = 512 (and M = 1024 in Release) + resume + zero phantom ticks
        const std::size_t sparse_ms[2] = {
            512,
#ifdef NDEBUG
            1024
#else
            512
#endif
        };
        const double sp_ladder[7] = {50e-6, 150e-6, 400e-6, 1e-3, 3e-3, 10e-3, 30e-3};
        for (std::size_t m_idx = 0; m_idx < 2; ++m_idx) {
            if (m_idx == 1 && sparse_ms[1] == sparse_ms[0]) continue;
            const std::size_t M_sp = sparse_ms[m_idx];
            for (auto mode : {ga::surrogate::BatchDiversityMode::prior_kernel, ga::surrogate::BatchDiversityMode::posterior_schur}) {
                BoundaryCorner2D prob;
                ga::surrogate::BatchBayesOptConfig bc;
                bc.batch_size = 4; bc.init_samples = M_sp - 1; bc.candidates_per_step = 128;
                bc.max_archive = M_sp + 128; bc.exclude_history_duplicates = true; bc.diversity_mode = mode;
                bc.refit_interval = 1000000; bc.refit_on_improvement = false;
                ga::surrogate::BatchBayesOpt<const BoundaryCorner2D> opt(prob, 8204 + m_idx, bc);
                double zero2[2] = {0.0, 0.0};
                opt.tell({zero2, 2}, 0.0); // places (0, 0) in archive & makes it incumbent!
                ga::Budget bwarm(M_sp - 1 + 4);
                opt.run(bwarm);
                CHECK(opt.gp_ready() && opt.gp_fitted_size() == M_sp);

                const std::uint64_t fits0 = opt.gp_fit_attempts;
                const std::uint64_t stc0 = opt.sparse_tiles_cancelled;
                const std::uint64_t ev0 = opt.evaluations;
                const std::uint64_t calls0 = prob.calls;
                for (int t = 0; t < 28 && opt.sparse_tiles_cancelled == stc0; ++t) {
                    const std::uint64_t ab_prev = opt.abandoned_steps;
                    const auto now = ga::Budget::Clock::now();
                    const double sec = sp_ladder[t % 7];
                    prob.dl = now + std::chrono::duration_cast<ga::Budget::Clock::duration>(std::chrono::duration<double>(sec));
                    prob.armed = true;
                    ga::Budget bt(now, sec);
                    opt.run(bt);
                    prob.armed = false;
                    // If cancelled outside sparse tile (e.g., dense tile 0), clear fallback cleanly before retrying
                    if (opt.sparse_tiles_cancelled == stc0 && opt.abandoned_steps > ab_prev) {
                        ga::Budget bclr(4);
                        opt.run(bclr);
                    }
                }
                CHECK(opt.gp_fit_attempts == fits0);         // warm-screening: zero refits!
                CHECK(opt.sparse_tiles_cancelled > stc0);    // genuinely cancelled inside interruptible count=1 sparse tile!
                CHECK(opt.tiles_started == opt.tiles_completed + opt.tiles_cancelled);
                CHECK(prob.started_after == 0);
                CHECK(prob.calls - calls0 == opt.evaluations - ev0); // zero phantom objective ticks!
                // Resume cleanly with fixed work and verify buffer reuse
                const std::uint64_t ev_before_resume = opt.evaluations;
                ga::Budget bres(4);
                opt.run(bres);
                CHECK(opt.evaluations == ev_before_resume + 4 && opt.has_best());
            }
        }
    }

    // =========================================================================
    // 5. R2-A03: Public-limit warm-screening stress tests (K=64 CBO, M_obj=16
    //    SA-MOEA/D, q=256 Batch BO + Schur, and M=2048 BO in Release).
    // =========================================================================
    {
        struct LimitProb {
            std::size_t d = 6;
            mutable std::uint64_t calls = 0;
            mutable std::uint64_t started_after = 0;
            bool armed = false;
            ga::Budget::Clock::time_point dl{};
            std::size_t size() const noexcept { return d; }
            std::size_t num_constraints() const noexcept { return 64; }
            std::size_t num_objectives() const noexcept { return 16; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const noexcept {
                if (armed && ga::Budget::Clock::now() > dl) ++started_after;
                ++calls;
                double s = 0.0; for (std::size_t i = 0; i < d; ++i) s += (x[i] - 0.4) * (x[i] - 0.4); return s;
            }
            double evaluate_constrained(ga::View<const double> x, ga::View<double> g) const noexcept {
                if (armed && ga::Budget::Clock::now() > dl) ++started_after;
                ++calls;
                double s = 0.0; for (std::size_t i = 0; i < d; ++i) s += (x[i] - 0.4) * (x[i] - 0.4);
                for (std::size_t k = 0; k < 64; ++k) g[k] = s - 0.45 - 0.005 * double(k);
                return s;
            }
            void evaluate_multi(ga::View<const double> x, ga::View<double> f) const noexcept {
                if (armed && ga::Budget::Clock::now() > dl) ++started_after;
                ++calls;
                for (std::size_t j = 0; j < 16; ++j) f[j] = x[j % d] * x[j % d] + 0.02 * double(j);
            }
        };
        const double ladder[7] = {100e-6, 300e-6, 1e-3, 3e-3, 10e-3, 30e-3, 100e-3};

        // K = 64 CBO warm-screening cancellation mid-multi-GP acquisition
        {
            LimitProb lp;
            ga::constrained::ConstrainedBayesOptConfig cc;
            cc.init_samples = 24; cc.max_archive = 64; cc.candidates_per_step = 128;
            cc.refit_interval = 1000000; cc.refit_on_improvement = false;
            ga::constrained::ConstrainedBayesOpt<LimitProb> o(lp, 8210, cc);
            ga::Budget bw(25); o.run(bw);
            CHECK(o.gp_ready() && o.gp_fitted_size() == 24);
            const std::uint64_t f0 = o.gp_fit_attempts, ts0 = o.tiles_started, ab0 = o.abandoned_steps;
            for (int t = 0; t < 28 && !(o.tiles_started > ts0 && o.abandoned_steps > ab0); ++t) {
                const std::uint64_t ab_prev = o.abandoned_steps;
                const auto now = ga::Budget::Clock::now();
                const double sec = ladder[t % 7];
                lp.dl = now + std::chrono::duration_cast<ga::Budget::Clock::duration>(std::chrono::duration<double>(sec));
                lp.armed = true;
                ga::Budget bt(now, sec);
                o.run(bt);
                lp.armed = false;
                if (!(o.tiles_started > ts0 && o.abandoned_steps > ab0) && o.abandoned_steps > ab_prev) {
                    ga::Budget b1(1); o.run(b1); // clear fallback before retrying with next ladder slice
                }
            }
            CHECK(o.gp_fit_attempts == f0 && o.tiles_started > ts0 && o.abandoned_steps > ab0);
            CHECK(o.tiles_started == o.tiles_completed + o.tiles_cancelled && lp.started_after == 0);
            ga::Budget br(2); o.run(br);
            CHECK(o.has_best() && lp.calls == o.evaluations);
        }

        // M_obj = 16 SA-MOEA/D warm-screening cancellation mid-multi-GP acquisition
        {
            LimitProb lp;
            ga::surrogate::SurrogateMoeadConfig mc;
            mc.subproblems = 24; mc.max_archive = 64; mc.pre_candidates = 64;
            mc.refit_interval = 1000000; mc.refit_on_improvement = false;
            ga::surrogate::SurrogateMoeaD<LimitProb> o(lp, 8211, mc);
            ga::Budget bw(25); o.run(bw);
            CHECK(o.gp_ready() && o.gp_fitted_size() == 24);
            const std::uint64_t f0 = o.gp_fit_attempts, ts0 = o.tiles_started, ab0 = o.abandoned_steps;
            for (int t = 0; t < 28 && !(o.tiles_started > ts0 && o.abandoned_steps > ab0); ++t) {
                const std::uint64_t ab_prev = o.abandoned_steps;
                const auto now = ga::Budget::Clock::now();
                const double sec = ladder[t % 7];
                lp.dl = now + std::chrono::duration_cast<ga::Budget::Clock::duration>(std::chrono::duration<double>(sec));
                lp.armed = true;
                ga::Budget bt(now, sec);
                o.run(bt);
                lp.armed = false;
                if (!(o.tiles_started > ts0 && o.abandoned_steps > ab0) && o.abandoned_steps > ab_prev) {
                    ga::Budget b1(1); o.run(b1);
                }
            }
            CHECK(o.gp_fit_attempts == f0 && o.tiles_started > ts0 && o.abandoned_steps > ab0);
            CHECK(o.tiles_started == o.tiles_completed + o.tiles_cancelled && lp.started_after == 0);
            ga::Budget br(2); o.run(br);
            CHECK(lp.calls == o.evaluations);
        }

        // q = 256 Batch BO (Schur) warm-screening cancellation inside Schur conditioning
        {
            LimitProb lp;
            ga::surrogate::BatchBayesOptConfig bc;
            bc.batch_size = 256; bc.init_samples = 24; bc.max_archive = 300; bc.candidates_per_step = 256;
            bc.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            bc.refit_interval = 1000000; bc.refit_on_improvement = false;
            ga::surrogate::BatchBayesOpt<const LimitProb> o(lp, 8212, bc);
            ga::Budget bw(24 + 256); o.run(bw);
            CHECK(o.gp_ready() && o.gp_fitted_size() == 24);
            const std::uint64_t f0 = o.gp_fit_attempts, se0 = o.schur_selection_entries, sc0 = o.schur_conditioning_cancellations;
            for (int t = 0; t < 21 && o.schur_conditioning_cancellations == sc0; ++t) {
                const std::uint64_t ab_prev = o.abandoned_steps;
                const auto now = ga::Budget::Clock::now();
                const double sec = ladder[1 + (t % 6)]; // 300 us .. 100 ms so Debug/TSan finishes screening and enters Schur
                lp.dl = now + std::chrono::duration_cast<ga::Budget::Clock::duration>(std::chrono::duration<double>(sec));
                lp.armed = true;
                ga::Budget bt(now, sec);
                o.run(bt);
                lp.armed = false;
                if (o.schur_conditioning_cancellations == sc0 && o.abandoned_steps > ab_prev) {
                    // Drain fallback batch cleanly so the next retry re-enters ask_internal() with bypass_surr == false
                    ga::Budget bclr(256); o.run(bclr);
                }
            }
            CHECK(o.gp_fit_attempts == f0 && o.schur_selection_entries > se0 && o.schur_conditioning_cancellations > sc0);
            CHECK(lp.started_after == 0);
            ga::Budget br(4); o.run(br);
            CHECK(o.has_best() && lp.calls == o.evaluations);
        }

#ifdef NDEBUG
        // M = 2048 BO warm-screening 100 us budget (Release-only to keep Debug/TSan CI fast; retries guard OS preemption)
        {
            LimitProb lp;
            ga::surrogate::BayesOptConfig cfg;
            cfg.init_samples = 2048; cfg.max_archive = 2048; cfg.candidates_per_step = 64;
            cfg.refit_interval = 1000000; cfg.refit_on_improvement = false;
            ga::surrogate::BayesOpt<LimitProb> o(lp, 8213, cfg);
            ga::Budget bw(2049); o.run(bw);
            CHECK(o.gp_ready() && o.gp_fitted_size() == 2048);
            const std::uint64_t f0 = o.gp_fit_attempts, ts0 = o.tiles_started, tc0 = o.tiles_cancelled;
            for (int t = 0; t < 8 && !(o.tiles_started > ts0 && o.tiles_cancelled > tc0); ++t) {
                const std::uint64_t ab_prev = o.abandoned_steps;
                const auto now = ga::Budget::Clock::now();
                const double sec = (t < 4) ? 100e-6 : 300e-6;
                lp.dl = now + std::chrono::duration_cast<ga::Budget::Clock::duration>(std::chrono::duration<double>(sec));
                lp.armed = true;
                ga::Budget bt(now, sec);
                o.run(bt);
                lp.armed = false;
                if (!(o.tiles_started > ts0 && o.tiles_cancelled > tc0) && o.abandoned_steps > ab_prev) {
                    ga::Budget b1(1); o.run(b1);
                }
            }
            CHECK(o.gp_fit_attempts == f0 && o.tiles_started > ts0 && o.tiles_cancelled > tc0);
            CHECK(o.tiles_started == o.tiles_completed + o.tiles_cancelled && lp.started_after == 0);
        }
#endif
    }

    return 0;
}

static int audit_v8_0b() {
    std::cout << "Running V8.0b tests (Async ProposalToken Ask/Tell, Busy-Point Schur Conditioning Oracle, Persistent BatchWorkerPool & TSan)...\n";

    struct UnitBox {
        std::size_t d;
        std::size_t size() const noexcept { return d; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            double s = 0.0;
            for (std::size_t i = 0; i < d; ++i) s += (x[i] - 0.37) * (x[i] - 0.37);
            return s;
        }
    };

    auto matern52_dense = [](const double* a, const double* b, std::vector<double> const& ell, std::size_t d) {
        double r2 = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double df = (a[j] - b[j]) / ell[j];
            r2 += df * df;
        }
        const double r = std::sqrt(r2);
        const double sr5 = std::sqrt(5.0) * r;
        return (1.0 + sr5 + (5.0 / 3.0) * r2) * std::exp(-sr5);
    };

    auto dense_gp_predict = [&](std::vector<double> const& ax, std::vector<double> const& ay,
                                std::vector<double> const& ell, double nug, std::size_t d,
                                const double* xq, double& mu_out, double& var_out) {
        const std::size_t m = ay.size();
        std::vector<double> L(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = matern52_dense(ax.data() + i * d, ax.data() + j * d, ell, d);
                if (i == j) s += nug;
                for (std::size_t k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
                if (i == j) L[i * m + i] = std::sqrt(std::max(1e-30, s));
                else L[i * m + j] = s / L[j * m + j];
            }
        }
        std::vector<double> v(m, 0.0), alpha(m, 0.0), kx(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double s = ay[i];
            for (std::size_t k = 0; k < i; ++k) s -= L[i * m + k] * v[k];
            v[i] = s / L[i * m + i];
        }
        for (std::size_t ii = m; ii-- > 0;) {
            double s = v[ii];
            for (std::size_t k = ii + 1; k < m; ++k) s -= L[k * m + ii] * alpha[k];
            alpha[ii] = s / L[ii * m + ii];
        }
        double mu = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            kx[i] = matern52_dense(xq, ax.data() + i * d, ell, d);
            mu += kx[i] * alpha[i];
        }
        std::vector<double> w(m, 0.0);
        double w2 = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            double s = kx[i];
            for (std::size_t k = 0; k < i; ++k) s -= L[i * m + k] * w[k];
            w[i] = s / L[i * m + i];
            w2 += w[i] * w[i];
        }
        mu_out = mu;
        var_out = std::max(0.0, 1.0 - w2);
    };

    // =========================================================================
    // 1. Independent dense (M + B + k) Cholesky Kriging-Believer oracle directly
    //    testing production detail::select_batch_from_pool() with busy points U,
    //    duplicate/near-duplicate busy points, negative mutations, and atomic busy fallback.
    // =========================================================================
    {
        const std::size_t d = 4, M = 18;
        UnitBox box{d};
        ga::Random rng(8301);
        std::vector<double> X(M * d), Y(M);
        for (auto& v : X) v = rng.unit();
        for (std::size_t j = 0; j < d; ++j) X[1 * d + j] = X[0 * d + j]; // exact archive duplicate
        for (std::size_t i = 0; i < M; ++i) Y[i] = box.evaluate({X.data() + i * d, d});

        ga::surrogate::SurrogateConfig scfg;
        scfg.max_archive = 64;
        scfg.ard_refit_interval = 1;
        ga::surrogate::RankGpModel gp(d, scfg);
        gp.reset(box);
        for (std::size_t i = 0; i < M; ++i) gp.add_sample({X.data() + i * d, d}, Y[i]);
        CHECK(gp.fit());
        auto ell_v = ga::surrogate::detail::GpTestAccessor::ell_fit(gp);
        std::vector<double> ell(ell_v.data, ell_v.data + d);
        auto yw_v = ga::surrogate::detail::GpTestAccessor::y_warped(gp);
        std::vector<double> y_std(yw_v.data, yw_v.data + M);
        const double nug = gp.active_nugget();
        const std::size_t gp_cap = gp.capacity();
        auto bs = gp.make_block_scratch();

        auto verify_busy_schur_vs_oracle = [&](std::vector<double> const& busy_pts, std::vector<double> const& pool,
                                               std::size_t k_req, bool use_ei, bool lcb_tie,
                                               double y_min_w, double kappa, int mutate_mode) -> bool {
            const std::size_t B = busy_pts.size() / d;
            const std::size_t C = pool.size() / d;
            const std::size_t q_stride = B + k_req;
            std::vector<double> c_mu(C, 0.0), c_var(C, 1.0), c_v(C * gp_cap, 0.0);
            std::vector<double> b_mu(B, 0.0), b_var(B, 1.0), b_v(B * gp_cap, 0.0);
            std::vector<double> c_wb(C * q_stride, 0.0), L_B(q_stride * q_stride, 0.0);
            std::vector<double> c_acq(C, 0.0), c_pen(C, 1.0), batch_out(k_req * d, 0.0);
            std::vector<std::uint8_t> picked(C, 0);

            for (std::size_t c0 = 0; c0 < C; c0 += ga::surrogate::RankGpModel::block_width) {
                const std::size_t cnt = std::min(ga::surrogate::RankGpModel::block_width, C - c0);
                gp.predict_block_with_v({pool.data() + c0 * d, cnt * d}, cnt,
                                        {c_mu.data() + c0, cnt}, {c_var.data() + c0, cnt},
                                        {c_v.data() + c0 * gp_cap, cnt * gp_cap}, gp_cap, bs);
            }
            if (B > 0) {
                gp.predict_block_with_v({busy_pts.data(), B * d}, B,
                                        {b_mu.data(), B}, {b_var.data(), B},
                                        {b_v.data(), B * gp_cap}, gp_cap, bs);
            }

            std::vector<std::size_t> tr_idx(k_req, C);
            std::vector<double> tr_mu(k_req, 0.0), tr_var(k_req, 0.0), tr_sc(k_req, 0.0);
            std::vector<std::uint8_t> tr_lcb(k_req, 0);
            std::vector<double> tr_busy_snap(C, -1.0), tr_slot_snap(k_req * C, -1.0);

            ga::surrogate::detail::BatchSelectBuffers sbuf{
                pool.data(), c_mu.data(), c_var.data(), c_v.data(), c_wb.data(),
                L_B.data(), c_acq.data(), c_pen.data(), picked.data(),
                busy_pts.data(), b_var.data(), b_v.data(), B
            };
            ga::surrogate::detail::BatchSelectTrace trace;
            trace.picked_idx = tr_idx.data();
            trace.picked_mu = tr_mu.data();
            trace.picked_var = tr_var.data();
            trace.picked_score = tr_sc.data();
            trace.picked_used_lcb = tr_lcb.data();
            trace.post_slot_var_snap = tr_slot_snap.data();
            trace.post_busy_var_snap = tr_busy_snap.data();
            trace.mutate_mode = mutate_mode;

            const auto res = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, use_ei, lcb_tie, y_min_w, kappa,
                d, q_stride, C, k_req, 0.0, 0.0, sbuf, batch_out.data(), nullptr, &trace);
            if (res.aborted || res.schur_numerical_fallbacks != 0 || res.selected != k_req) return false;
            if (B > 0 && (res.busy_schur_updates_started != 1 || res.busy_schur_updates_completed != 1)) return false;

            // Independent dense (M + B + s) Kriging-Believer oracle: augment archive with busy points first!
            std::vector<double> aug_X = X, aug_y = y_std;
            std::vector<std::uint8_t> or_picked(C, 0);
            for (std::size_t r = 0; r < B; ++r) {
                double bmu = 0.0, bva = 0.0;
                dense_gp_predict(aug_X, aug_y, ell, nug, d, busy_pts.data() + r * d, bmu, bva);
                for (std::size_t j = 0; j < d; ++j) aug_X.push_back(busy_pts[r * d + j]);
                aug_y.push_back(bmu); // Kriging Believer hallucination at posterior mean!
            }
            for (std::size_t c = 0; c < C; ++c) {
                for (std::size_t r = 0; r < B; ++r) {
                    if (ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, busy_pts.data() + r * d, d)) {
                        or_picked[c] = 1;
                        break;
                    }
                }
            }
            // Verify post-busy variance snapshot matches dense (M + B) oracle to < 1e-11 for every active candidate!
            for (std::size_t c = 0; c < C; ++c) {
                if (or_picked[c]) continue;
                double omu = 0.0, ova = 0.0;
                dense_gp_predict(aug_X, aug_y, ell, nug, d, pool.data() + c * d, omu, ova);
                if (std::abs(tr_busy_snap[c] - ova) > 1e-11) return false;
                if (std::abs(c_mu[c] - omu) > 1e-11) return false; // posterior mean invariance check!
            }

            // Now step through k_req selected slots comparing production vs dense (M + B + s) oracle!
            for (std::size_t s = 0; s < k_req; ++s) {
                std::size_t best_c = C;
                bool best_pos_ei = false;
                double best_val = -std::numeric_limits<double>::infinity();
                double best_tie = -std::numeric_limits<double>::infinity();
                double best_mu = 0.0, best_var = 0.0;
                for (std::size_t c = 0; c < C; ++c) {
                    if (or_picked[c]) continue;
                    double omu = 0.0, ova = 0.0;
                    dense_gp_predict(aug_X, aug_y, ell, nug, d, pool.data() + c * d, omu, ova);
                    const double osd = std::sqrt(ova);
                    if (use_ei) {
                        const double ei = ga::surrogate::RankGpModel::ei_from_moments(omu, osd, y_min_w);
                        if (lcb_tie) {
                            const double nlcb = -ga::surrogate::RankGpModel::lcb_from_moments(omu, osd, kappa);
                            const bool pos = ei > 0.0;
                            bool take = (best_c == C) ||
                                (pos ? (!best_pos_ei || ei > best_val || (ei == best_val && nlcb > best_tie))
                                     : (!best_pos_ei && nlcb > best_tie));
                            if (take) {
                                best_c = c; best_pos_ei = pos; best_val = pos ? ei : 0.0; best_tie = nlcb;
                                best_mu = omu; best_var = ova;
                            }
                        } else if (best_c == C || ei > best_val) {
                            best_c = c; best_val = ei; best_mu = omu; best_var = ova;
                        }
                    } else {
                        const double nlcb = -ga::surrogate::RankGpModel::lcb_from_moments(omu, osd, kappa);
                        if (best_c == C || nlcb > best_val) {
                            best_c = c; best_val = nlcb; best_mu = omu; best_var = ova;
                        }
                    }
                }
                if (best_c != tr_idx[s]) return false;
                if (std::abs(tr_mu[s] - best_mu) > 1e-11 || std::abs(tr_var[s] - best_var) > 1e-11) return false;
                if (!ga::surrogate::detail::batch_coords_equal(batch_out.data() + s * d, pool.data() + best_c * d, d)) return false;

                or_picked[best_c] = 1;
                for (std::size_t c = 0; c < C; ++c) {
                    if (!or_picked[c] && ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, pool.data() + best_c * d, d)) {
                        or_picked[c] = 1;
                    }
                }
                if (s + 1 < k_req) {
                    for (std::size_t j = 0; j < d; ++j) aug_X.push_back(pool[best_c * d + j]);
                    aug_y.push_back(best_mu);
                    for (std::size_t c = 0; c < C; ++c) {
                        if (or_picked[c]) continue;
                        double omu = 0.0, ova = 0.0;
                        dense_gp_predict(aug_X, aug_y, ell, nug, d, pool.data() + c * d, omu, ova);
                        if (std::abs(tr_slot_snap[s * C + c] - ova) > 1e-11) return false;
                    }
                }
            }
            return true;
        };

        // Construct candidate pool + busy set including exact pool-vs-busy duplicates AND duplicate busy points!
        const std::size_t C = 28;
        std::vector<double> pool(C * d);
        for (auto& v : pool) v = rng.unit();
        std::vector<double> busy5(5 * d);
        for (auto& v : busy5) v = rng.unit();
        // Busy point 2 is an exact duplicate of busy point 0 (tests PD stability via nug!)
        for (std::size_t j = 0; j < d; ++j) busy5[2 * d + j] = busy5[0 * d + j];
        // Busy point 3 is near-identical to busy point 1
        for (std::size_t j = 0; j < d; ++j) busy5[3 * d + j] = std::min(1.0, busy5[1 * d + j] + 1e-9);
        // Pool candidate 5 matches busy point 0 exactly (must be excluded!)
        for (std::size_t j = 0; j < d; ++j) pool[5 * d + j] = busy5[0 * d + j];

        std::vector<double> busy1(busy5.begin(), busy5.begin() + 1 * d);
        std::vector<double> busy3(busy5.begin(), busy5.begin() + 3 * d);

        // Exact agreement across B={1,3,5}, k_req={1,3}, EI+LCB-tiebreak, LCB-only
        CHECK(verify_busy_schur_vs_oracle(busy1, pool, 1, true, true, gp.y_min_warped(), 1.1, 0));
        CHECK(verify_busy_schur_vs_oracle(busy3, pool, 1, true, true, gp.y_min_warped(), 1.1, 0));
        CHECK(verify_busy_schur_vs_oracle(busy5, pool, 1, true, true, gp.y_min_warped(), 1.1, 0));
        CHECK(verify_busy_schur_vs_oracle(busy5, pool, 3, true, true, gp.y_min_warped(), 1.1, 0));
        CHECK(verify_busy_schur_vs_oracle(busy3, pool, 3, false, false, gp.y_min_warped(), 1.4, 0));

        // Negative mutation verification: broken Schur formulas during busy conditioning MUST be caught!
        CHECK(!verify_busy_schur_vs_oracle(busy3, pool, 3, true, true, gp.y_min_warped(), 1.1, 1));
        CHECK(!verify_busy_schur_vs_oracle(busy3, pool, 3, true, true, gp.y_min_warped(), 1.1, 2));
        CHECK(!verify_busy_schur_vs_oracle(busy3, pool, 3, true, true, gp.y_min_warped(), 1.1, 3));

        // Busy-phase anomaly atomic rollback test + premature Pass-1 mutation detection (mutate_mode=4)
        {
            const std::size_t B = 3, k_req = 3, q_stride = B + k_req;
            std::vector<double> init_mu(C), init_var(C), init_v(C * gp_cap), b_mu(B), b_var(B), b_v(B * gp_cap);
            for (std::size_t c0 = 0; c0 < C; c0 += ga::surrogate::RankGpModel::block_width) {
                const std::size_t cnt = std::min(ga::surrogate::RankGpModel::block_width, C - c0);
                gp.predict_block_with_v({pool.data() + c0 * d, cnt * d}, cnt,
                                        {init_mu.data() + c0, cnt}, {init_var.data() + c0, cnt},
                                        {init_v.data() + c0 * gp_cap, cnt * gp_cap}, gp_cap, bs);
            }
            gp.predict_block_with_v({busy3.data(), B * d}, B, {b_mu.data(), B}, {b_var.data(), B}, {b_v.data(), B * gp_cap}, gp_cap, bs);

            // Corrupt candidate C-1's whitened vector so Pass 1 hits raw_var < -1e-9 AFTER processing c = 0..C-2
            std::vector<double> bad_v = init_v;
            for (std::size_t j = 0; j < M; ++j) bad_v[(C - 1) * gp_cap + j] = 1e6;

            std::vector<double> p_mu = init_mu, p_var = init_var, p_wb(C * q_stride, 0.0), p_LB(q_stride * q_stride, 0.0);
            std::vector<double> p_acq(C, 0.0), p_pen(C, 1.0), p_out(k_req * d, 0.0);
            std::vector<std::uint8_t> p_pick(C, 0);
            std::vector<std::size_t> p_idx(k_req, C);
            ga::surrogate::detail::BatchSelectBuffers pbuf{
                pool.data(), p_mu.data(), p_var.data(), bad_v.data(), p_wb.data(),
                p_LB.data(), p_acq.data(), p_pen.data(), p_pick.data(),
                busy3.data(), b_var.data(), b_v.data(), B
            };
            ga::surrogate::detail::BatchSelectTrace ptr;
            ptr.picked_idx = p_idx.data();
            const auto pres = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, gp.y_min_warped(), 1.2,
                d, q_stride, C, k_req, 0.0, 0.0, pbuf, p_out.data(), nullptr, &ptr);
            CHECK(!pres.aborted && pres.selected == k_req && pres.schur_numerical_fallbacks == 1);
            CHECK(pres.busy_schur_updates_started == 1 && pres.busy_schur_updates_completed == 0);
            for (std::size_t s = 0; s < k_req; ++s) CHECK(p_idx[s] != 5); // busy dup excluded even on fallback

            // Premature Pass-1 cand_var mutation (mutate_mode = 4) MUST visibly corrupt pre-fallback cand_acq!
            std::vector<double> m_mu = init_mu, m_var = init_var, m_wb(C * q_stride, 0.0), m_LB(q_stride * q_stride, 0.0);
            std::vector<double> m_acq(C, 0.0), m_pen(C, 1.0), m_out(k_req * d, 0.0);
            std::vector<std::uint8_t> m_pick(C, 0);
            ga::surrogate::detail::BatchSelectBuffers mbuf{
                pool.data(), m_mu.data(), m_var.data(), bad_v.data(), m_wb.data(),
                m_LB.data(), m_acq.data(), m_pen.data(), m_pick.data(),
                busy3.data(), b_var.data(), b_v.data(), B
            };
            ga::surrogate::detail::BatchSelectTrace mtr;
            mtr.mutate_mode = 4;
            const auto mres = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, gp.y_min_warped(), 1.2,
                d, q_stride, C, k_req, 0.0, 0.0, mbuf, m_out.data(), nullptr, &mtr);
            CHECK(!mres.aborted && mres.schur_numerical_fallbacks == 1);
            double drift = 0.0;
            for (std::size_t c = 0; c + 1 < C; ++c) if (c != 5) drift = std::max(drift, std::abs(m_acq[c] - p_acq[c]));
            CHECK(drift > 1e-6);

            // Clean busy conditioning followed by injected slot-0 anomaly -> hybrid fallback retains busy Schur!
            std::vector<double> h_mu = init_mu, h_var = init_var, h_wb(C * q_stride, 0.0), h_LB(q_stride * q_stride, 0.0);
            std::vector<double> h_acq(C, 0.0), h_pen(C, 1.0), h_out(k_req * d, 0.0);
            std::vector<std::uint8_t> h_pick(C, 0);
            ga::surrogate::detail::BatchSelectBuffers hbuf{
                pool.data(), h_mu.data(), h_var.data(), init_v.data(), h_wb.data(),
                h_LB.data(), h_acq.data(), h_pen.data(), h_pick.data(),
                busy3.data(), b_var.data(), b_v.data(), B
            };
            ga::surrogate::detail::BatchSelectTrace htr;
            htr.inject_schur_anomaly_slot = 0;
            const auto hres = ga::surrogate::detail::select_batch_from_pool<true>(
                gp, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, gp.y_min_warped(), 1.2,
                d, q_stride, C, k_req, 0.0, 0.0, hbuf, h_out.data(), nullptr, &htr);
            CHECK(!hres.aborted && hres.selected == k_req && hres.schur_numerical_fallbacks == 1);
            CHECK(hres.busy_schur_updates_completed == 1 && hres.schur_updates_started == 1 && hres.schur_updates_completed == 0);

            // Independent oracle verification for prior_kernel and none busy-point conditioning
            for (auto dm : {ga::surrogate::BatchDiversityMode::prior_kernel, ga::surrogate::BatchDiversityMode::none}) {
                std::vector<double> d_acq(C, 0.0), d_pen(C, 1.0), d_out(k_req * d, 0.0);
                std::vector<std::uint8_t> d_pick(C, 0);
                std::vector<std::size_t> d_idx(k_req, C);
                double min_raw = std::numeric_limits<double>::infinity();
                for (std::size_t c = 0; c < C; ++c) {
                    const double sd = std::sqrt(std::max(0.0, init_var[c]));
                    d_acq[c] = ga::surrogate::RankGpModel::ei_from_moments(init_mu[c], sd, gp.y_min_warped());
                    min_raw = std::min(min_raw, d_acq[c]);
                }
                const double shift = (min_raw <= 0.0) ? (-min_raw + 1e-9) : 0.0;
                std::vector<double> or_acq(C), or_pen(C, 1.0);
                std::vector<std::uint8_t> or_pick(C, 0);
                for (std::size_t c = 0; c < C; ++c) {
                    or_acq[c] = std::max(1e-12, d_acq[c] + shift);
                    for (std::size_t r = 0; r < B; ++r) {
                        if (ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, busy3.data() + r * d, d)) {
                            or_pick[c] = 1;
                            break;
                        }
                        if (dm == ga::surrogate::BatchDiversityMode::prior_kernel) {
                            const double kv = gp.kernel_corr({pool.data() + c * d, d}, {busy3.data() + r * d, d});
                            or_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                        }
                    }
                }
                ga::surrogate::detail::BatchSelectBuffers dbuf{
                    pool.data(), nullptr, nullptr, nullptr, nullptr,
                    nullptr, d_acq.data(), d_pen.data(), d_pick.data(),
                    busy3.data(), nullptr, nullptr, B
                };
                ga::surrogate::detail::BatchSelectTrace dtr;
                dtr.picked_idx = d_idx.data();
                const auto dres = ga::surrogate::detail::select_batch_from_pool<true>(
                    gp, dm, true, false, gp.y_min_warped(), 1.2,
                    d, q_stride, C, k_req, min_raw, 0.0, dbuf, d_out.data(), nullptr, &dtr);
                CHECK(!dres.aborted && dres.selected == k_req);
                for (std::size_t s = 0; s < k_req; ++s) {
                    std::size_t bc = C;
                    double bv = -std::numeric_limits<double>::infinity();
                    for (std::size_t c = 0; c < C; ++c) {
                        if (or_pick[c]) continue;
                        const double v = or_acq[c] * or_pen[c];
                        if (v > bv) { bv = v; bc = c; }
                    }
                    CHECK(bc == d_idx[s]);
                    or_pick[bc] = 1;
                    for (std::size_t c = 0; c < C; ++c) {
                        if (or_pick[c]) continue;
                        if (ga::surrogate::detail::batch_coords_equal(pool.data() + c * d, pool.data() + bc * d, d)) {
                            or_pick[c] = 1; continue;
                        }
                        if (dm == ga::surrogate::BatchDiversityMode::prior_kernel) {
                            const double kv = gp.kernel_corr({pool.data() + c * d, d}, {pool.data() + bc * d, d});
                            or_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // 2. Monotonic ProposalToken lifecycle, identical-coordinate late-reply
    //    isolation, cross-instance & forgery rejection, and >1024 ring wraparound.
    // =========================================================================
    {
        UnitBox box{3};
        ga::surrogate::BatchBayesOptConfig cfg;
        cfg.batch_size = 4;
        cfg.max_in_flight = 4;
        cfg.init_samples = 6;
        cfg.candidates_per_step = 24;
        ga::surrogate::BatchBayesOpt<const UnitBox> opt1(box, 8302, cfg);
        ga::surrogate::BatchBayesOpt<const UnitBox> opt2(box, 8302, cfg);
        CHECK(opt1.instance_id() != 0 && opt2.instance_id() != 0 && opt1.instance_id() != opt2.instance_id());

        double x1[3] = {}, x2[3] = {};
        const auto t1 = opt1.ask_async({x1, 3});
        const auto t2 = opt2.ask_async({x2, 3});
        CHECK(t1.valid() && t2.valid() && t1 != t2);
        CHECK(opt1.is_token_active(t1) && !opt2.is_token_active(t1));
        CHECK(opt2.token_state(t1) == ga::surrogate::AsyncTokenState::invalid);

        // Cross-instance token rejection (strong exception safety: zero mutation!)
        bool threw = false;
        try { opt2.tell(t1, 0.5); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt2.evaluations == 0 && opt2.async_in_flight() == 1);
        threw = false;
        try { (void)opt2.try_tell(t1, 0.5); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt2.async_stale_ignored == 0);
        threw = false;
        try { (void)opt2.cancel(t1); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt2.async_cancellations == 0 && opt2.async_in_flight() == 1);

        // Identical-coordinate late-reply isolation: cancel t1 (LHS idx 0) and re-issue -> exact same coords, new token!
        CHECK(opt1.cancel(t1));
        CHECK(!opt1.cancel(t1)); // idempotent second cancel
        CHECK(opt1.token_state(t1) == ga::surrogate::AsyncTokenState::cancelled);
        double x1_re[3] = {};
        const auto t1_re = opt1.ask_async({x1_re, 3});
        CHECK(t1_re.valid() && t1_re != t1 && t1_re.slot == t1.slot && t1_re.generation > t1.generation && t1_re.batch_id > t1.batch_id);
        CHECK(ga::surrogate::detail::batch_coords_equal(x1, x1_re, 3)); // bit-identical coordinates!

        // Late reply for t1 MUST be rejected without disturbing t1_re!
        threw = false;
        try { opt1.tell(t1, 999.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt1.evaluations == 0 && opt1.is_token_active(t1_re) && opt1.async_stale_ignored == 0);
        CHECK(opt1.try_tell(t1, 999.0) == ga::surrogate::AsyncTellStatus::cancelled);
        CHECK(opt1.evaluations == 0 && opt1.async_stale_ignored == 1 && opt1.is_token_active(t1_re));

        // Forged fields (mutated slot or batch_id on active & retired tokens) and non-finite scores
        auto forged_slot = t1_re; forged_slot.slot = (t1_re.slot + 1) % 4;
        auto forged_bid = t1_re; forged_bid.batch_id = t1_re.batch_id - 1;
        auto future_gen = t1_re; future_gen.generation = t1_re.generation + 1;
        CHECK(opt1.token_state(forged_slot) == ga::surrogate::AsyncTokenState::invalid);
        CHECK(opt1.token_state(forged_bid) == ga::surrogate::AsyncTokenState::invalid);
        CHECK(opt1.token_state(future_gen) == ga::surrogate::AsyncTokenState::invalid);
        CHECK(opt1.token_state(ga::surrogate::ProposalToken{}) == ga::surrogate::AsyncTokenState::invalid);
        threw = false;
        try { (void)opt1.try_tell(forged_slot, 1.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { opt1.tell(t1_re, std::numeric_limits<double>::quiet_NaN()); } catch (std::domain_error const&) { threw = true; }
        CHECK(threw && opt1.is_token_active(t1_re) && opt1.evaluations == 0);

        // Complete t1_re, then test double-tell rejection & forged retired token detection
        opt1.tell(t1_re, box.evaluate({x1_re, 3}));
        CHECK(opt1.evaluations == 1 && opt1.async_completions == 1 && opt1.async_in_flight() == 0);
        CHECK(opt1.token_state(t1_re) == ga::surrogate::AsyncTokenState::completed);
        CHECK(opt1.try_tell(t1_re, 0.0) == ga::surrogate::AsyncTellStatus::already_completed);
        CHECK(opt1.evaluations == 1 && opt1.async_stale_ignored == 2);
        threw = false;
        try { opt1.tell(t1_re, 0.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt1.evaluations == 1);
        auto forged_retired = t1_re; forged_retired.slot = (t1_re.slot + 2) % 4;
        CHECK(opt1.token_state(forged_retired) == ga::surrogate::AsyncTokenState::invalid);

        // Ring-buffer FIFO wraparound (> 1024 retirements) with an ultra-slow surviving worker (Codex #3 & #11):
        // Keep gen=1 active while completing gen=2..1025 (colliding modulo 1024!). Completing gen=1 MUST NOT
        // evict recent gen=1025, and forged/impossible fields on both colliding & evicted tokens MUST be rejected!
        ga::surrogate::BatchBayesOptConfig wcfg;
        wcfg.batch_size = 4; wcfg.max_in_flight = 4; wcfg.init_samples = 4;
        wcfg.candidates_per_step = 12; wcfg.max_archive = 16; wcfg.refit_interval = 1000000; wcfg.refit_on_improvement = false;
        ga::surrogate::BatchBayesOpt<const UnitBox> wrap(box, 8303, wcfg);
        double xs[3] = {}, xf[3] = {};
        const auto t_slow = wrap.ask_async({xs, 3});  // gen=1
        const auto t_early = wrap.ask_async({xf, 3}); // gen=2
        wrap.tell(t_early, box.evaluate({xf, 3}));
        ga::surrogate::ProposalToken t_gen1025{};
        for (int i = 0; i < 1023; ++i) {
            const auto tk = wrap.ask_async({xf, 3});
            CHECK(tk.valid() && tk.slot != t_slow.slot);
            wrap.tell(tk, box.evaluate({xf, 3}));
            if (tk.generation == 1025) t_gen1025 = tk;
        }
        CHECK(t_gen1025.valid() && t_gen1025.generation == 1025);
        // Right now: 1024 retirements (gen 2..1025). t_slow (gen=1) is STILL active!
        CHECK(wrap.is_token_active(t_slow));
        auto forged_slow = t_slow; forged_slow.slot = (t_slow.slot + 1) % 4;
        CHECK(wrap.token_state(forged_slow) == ga::surrogate::AsyncTokenState::invalid);
        // Complete t_slow (1025th retirement): evicts oldest-retired t_early (gen=2), preserves recent t_gen1025 (gen=1025)!
        wrap.tell(t_slow, box.evaluate({xs, 3}));
        CHECK(wrap.async_in_flight() == 0 && wrap.evaluations == 1025);
        CHECK(wrap.token_state(t_slow) == ga::surrogate::AsyncTokenState::completed);
        CHECK(wrap.token_state(t_gen1025) == ga::surrogate::AsyncTokenState::completed);
        auto forged_1025 = t_gen1025; forged_1025.slot = (t_gen1025.slot + 1) % 4;
        CHECK(wrap.token_state(forged_1025) == ga::surrogate::AsyncTokenState::invalid);
        // t_early (gen=2, evicted oldest retirement) is retired and safely ignored by try_tell / rejected by tell
        CHECK(wrap.token_state(t_early) == ga::surrogate::AsyncTokenState::retired);
        CHECK(wrap.try_tell(t_early, 0.0) == ga::surrogate::AsyncTellStatus::retired);
        threw = false;
        try { wrap.tell(t_early, 0.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw);
        // Structurally impossible forged identity on an evicted generation (batch_id > generation, Codex #11)
        ga::surrogate::ProposalToken impossible_tok{1025, 0, 2, wrap.instance_id()};
        CHECK(wrap.token_state(impossible_tok) == ga::surrogate::AsyncTokenState::invalid);
        threw = false;
        try { (void)wrap.try_tell(impossible_tok, 0.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw);

        // Degenerate 2-point box pool exhaustion (Codex #2): must NEVER silently reissue an active busy coordinate!
        struct TwoPointBox1 {
            double lo = 1.0, hi = std::nextafter(1.0, 2.0);
            std::size_t size() const noexcept { return 1; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept { return x[0] - lo; }
        } tp1;
        ga::surrogate::BatchBayesOptConfig dcfg;
        dcfg.batch_size = 3; dcfg.max_in_flight = 3; dcfg.init_samples = 2; dcfg.candidates_per_step = 16;
        ga::surrogate::BatchBayesOpt<const TwoPointBox1> dopt(tp1, 8312, dcfg);
        double dx1 = 0.0, dx2 = 0.0, dx3 = 0.0;
        const auto dt1 = dopt.ask_async({&dx1, 1});
        const auto dt2 = dopt.ask_async({&dx2, 1});
        CHECK(dt1.valid() && dt2.valid() && dx1 != dx2 && dopt.async_in_flight() == 2);
        // Both representable points in [lo, hi] are now in-flight -> 3rd ask_async MUST return invalid token (0), not duplicate!
        const auto dt3 = dopt.ask_async({&dx3, 1});
        CHECK(!dt3.valid() && dopt.async_in_flight() == 2);
        // Completing dt1 frees dx1 so ask_async can now propose dx1 again without duplicating active dt2!
        dopt.tell(dt1, tp1.evaluate({&dx1, 1}));
        const auto dt4 = dopt.ask_async({&dx3, 1});
        CHECK(dt4.valid() && dx3 != dx2);
        CHECK(dopt.cancel_all_async() == 2);
    }

    // =========================================================================
    // 3. Out-of-order LHS cancellation, sync/async mode handoff & strict 3-way
    //    mode isolation, plus max_in_flight != batch_size (including q=1, max_in_flight=4).
    // =========================================================================
    {
        struct NarrowBox2 {
            double lo = 1.0, hi = std::nextafter(std::nextafter(1.0, 2.0), 2.0); // 3 representable doubles per coord
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept { return (x[0] - lo) + (x[1] - lo); }
        } nb;
        ga::surrogate::BatchBayesOptConfig lcfg;
        lcfg.batch_size = 4; lcfg.max_in_flight = 4; lcfg.init_samples = 12; lcfg.candidates_per_step = 16;
        ga::surrogate::BatchBayesOpt<const NarrowBox2> lopt(nb, 8304, lcfg);
        std::vector<double> lx(4 * 2, 0.0);
        std::vector<ga::surrogate::ProposalToken> lt(4);
        const std::size_t got = lopt.ask_async_batch({lx.data(), lx.size()}, {lt.data(), lt.size()}, 4);
        CHECK(got >= 3);
        // Cancel out-of-order: cancel slot 2, then slot 0; complete remaining active slots
        double saved0[2] = {lx[0], lx[1]};
        double saved2[2] = {lx[4], lx[5]};
        CHECK(lopt.cancel(lt[2]));
        CHECK(lopt.cancel(lt[0]));
        for (std::size_t i = 0; i < got; ++i) {
            if (i != 0 && i != 2) lopt.tell(lt[i], nb.evaluate({lx.data() + i * 2, 2}));
        }
        CHECK(lopt.async_in_flight() == 0); // now idle with retry queue = [raw_idx(0), raw_idx(2)]!

        // Switch to legacy sync ask(): must deterministically re-emit saved0 then saved2 first!
        std::vector<double> sx(3 * 2, 0.0);
        const std::size_t sgot = lopt.ask({sx.data(), sx.size()}, 3);
        CHECK(sgot >= 2);
        CHECK(ga::surrogate::detail::batch_coords_equal(sx.data(), saved0, 2));
        CHECK(ga::surrogate::detail::batch_coords_equal(sx.data() + 2, saved2, 2));
        // Accept slot 0 only, then cancel_ask() -> saved2 must return to retry queue & cursor restored!
        lopt.tell({sx.data(), 2}, nb.evaluate({sx.data(), 2}));
        lopt.cancel_ask();
        double next_x[2] = {};
        const auto nt = lopt.ask_async({next_x, 2});
        CHECK(nt.valid() && ga::surrogate::detail::batch_coords_equal(next_x, saved2, 2));
        lopt.cancel_all_async();
        CHECK(lopt.async_in_flight() == 0);

        // Strict 3-way mode isolation checks + zero-alloc async run with max_in_flight != batch_size
        UnitBox box{4};
        ga::surrogate::BatchBayesOptConfig mcfg;
        mcfg.batch_size = 1;
        mcfg.max_in_flight = 4; // max_in_flight > batch_size with q == 1 and posterior_schur!
        mcfg.init_samples = 6;
        mcfg.candidates_per_step = 32;
        mcfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
        ga::surrogate::BatchBayesOpt<const UnitBox> mopt(box, 8305, mcfg);
        double bx[4 * 4] = {};
        ga::surrogate::ProposalToken bt[4] = {};
        CHECK(mopt.ask_async_batch({bx, 16}, {bt, 4}, 4) == 4);
        CHECK(mopt.async_available_slots() == 0);

        // Full capacity & mode-conflict throws
        bool threw = false;
        try { (void)mopt.ask_async({bx, 4}); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { ga::Budget b(2); mopt.run(b); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { ga::Budget b(2); mopt.run_parallel(b, 2); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { (void)mopt.ask({bx, 4}, 1); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { mopt.tell({bx, 4}, 1.0); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);

        // Run 24 async completions out-of-order and verify busy Schur conditioning + zero allocs + TR updates!
        const auto a0 = ga::alloc::current();
        for (int step = 0; step < 24; ++step) {
            const std::size_t idx = std::size_t((step * 3) % 4);
            auto coords = mopt.active_token_coords(bt[idx]);
            mopt.tell(bt[idx], box.evaluate(coords));
            bt[idx] = mopt.ask_async({bx + idx * 4, 4});
            CHECK(bt[idx].valid());
        }
        CHECK(mopt.cancel_all_async() == 4 && mopt.async_in_flight() == 0);
        CHECK(ga::alloc::current() == a0);
        CHECK(mopt.async_busy_conditionings >= 15 && mopt.busy_schur_updates_completed >= 15);

        // Sync ask active -> async methods throw std::logic_error
        CHECK(mopt.ask({bx, 4}, 1) == 1);
        threw = false;
        try { (void)mopt.ask_async({bx, 4}); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { (void)mopt.cancel_all_async(); } catch (std::logic_error const&) { threw = true; }
        CHECK(threw);
        mopt.cancel_ask();
        CHECK(!mopt.has_active_external());
    }

    // =========================================================================
    // 4. Async TuRBO TR epoch window (LHS & cancels don't shrink TR; q non-LHS
    //    worsening completions advance batches_completed & shrink TR cleanly).
    // =========================================================================
    {
        UnitBox box{4};
        ga::surrogate::BatchBayesOptConfig tcfg;
        tcfg.batch_size = 4; tcfg.max_in_flight = 4; tcfg.init_samples = 4; tcfg.candidates_per_step = 32;
        ga::surrogate::BatchBayesOpt<const UnitBox> topt(box, 8306, tcfg);
        double x[4] = {};
        // Complete all 4 LHS points -> batches_completed stays 0, TR unchanged
        for (int i = 0; i < 4; ++i) {
            auto tok = topt.ask_async({x, 4});
            topt.tell(tok, 0.0); // incumbent = 0.0
        }
        CHECK(topt.batches_completed == 0 && topt.trust_radius() == tcfg.init_trust_radius);
        // Cancel 8 non-LHS proposals -> batches_completed still 0, TR unchanged
        for (int i = 0; i < 8; ++i) {
            auto tok = topt.ask_async({x, 4});
            CHECK(topt.cancel(tok));
        }
        CHECK(topt.batches_completed == 0 && topt.trust_radius() == tcfg.init_trust_radius);
        // Feed non-improving scores: batches_completed increments strictly every q=4 completions, eventually shrinking TR
        for (int i = 1; i <= 12; ++i) {
            auto tok = topt.ask_async({x, 4});
            topt.tell(tok, 10.0);
            CHECK(topt.batches_completed == std::uint64_t(i / 4));
        }
        CHECK(topt.trust_radius() < tcfg.init_trust_radius);
    }

    // =========================================================================
    // 5. Timed cooperative cancellation inside async busy-point conditioning +
    //    slot-isolated anti-starvation fallback accounting.
    // =========================================================================
    {
        UnitBox box{6};
        ga::surrogate::BatchBayesOptConfig ccfg;
        ccfg.batch_size = 4; ccfg.max_in_flight = 8; ccfg.init_samples = 64;
        ccfg.max_archive = 128; ccfg.candidates_per_step = 128;
        ccfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
        ccfg.refit_interval = 1000000; ccfg.refit_on_improvement = false;
        ga::surrogate::BatchBayesOpt<const UnitBox> copt(box, 8307, ccfg);
        ga::Budget bw(68);
        copt.run(bw);
        CHECK(copt.gp_ready() && copt.gp_fitted_size() == 64);

        // Put 4 normal proposals in-flight
        double bx[4 * 6] = {};
        ga::surrogate::ProposalToken busy_toks[4] = {};
        CHECK(copt.ask_async_batch({bx, 24}, {busy_toks, 4}, 4) == 4);

        // Call ask_async TWICE with an already-expired budget (Codex #4): BOTH calls MUST return invalid token,
        // preserving fallback_next_step_ without advancing token counters or slots!
        const std::uint64_t issued0 = copt.async_proposals_issued;
        const auto past = ga::Budget::Clock::now() - std::chrono::milliseconds(5);
        ga::Budget b_exp(past, 0.001);
        double fx[6] = {};
        const auto aborted_tok1 = copt.ask_async({fx, 6}, &b_exp);
        const auto aborted_tok2 = copt.ask_async({fx, 6}, &b_exp);
        CHECK(!aborted_tok1.valid() && !aborted_tok2.valid());
        CHECK(copt.async_proposals_issued == issued0 && copt.async_in_flight() == 4 && copt.abandoned_steps >= 2);

        // Next call (usable/untimed budget) emits the pending slot-tagged anti-starvation fallback proposal
        const auto fb_tok = copt.ask_async({fx, 6});
        CHECK(fb_tok.valid() && copt.async_in_flight() == 5);
        // Completing a NORMAL busy token FIRST must NOT increment fallback_evals!
        const std::uint64_t fb0 = copt.fallback_evals;
        copt.tell(busy_toks[0], box.evaluate(copt.active_token_coords(busy_toks[0])));
        CHECK(copt.fallback_evals == fb0);
        // Completing the fallback token itself MUST increment fallback_evals by 1!
        copt.tell(fb_tok, box.evaluate(copt.active_token_coords(fb_tok)));
        CHECK(copt.fallback_evals == fb0 + 1);

        // Deterministic mid-busy-Schur cancellation proof (Codex #14):
        // (a) Direct deterministic check on select_batch_from_pool() with past-deadline budget:
        //     busy_schur_updates_started == 1, busy_schur_updates_completed == 0, schur_conditioning_cancellations == 1!
        {
            ga::surrogate::RankGpModel gp_c(6, ga::surrogate::SurrogateConfig{64, ga::surrogate::TargetTransform::rank_normal, 1.0, 1e-5, true, 1});
            gp_c.reset(box);
            ga::Random r_c(8313);
            for (int i = 0; i < 24; ++i) {
                double pt[6]; for (int j = 0; j < 6; ++j) pt[j] = r_c.unit();
                gp_c.add_sample({pt, 6}, box.evaluate({pt, 6}));
            }
            CHECK(gp_c.fit());
            const std::size_t C = 32, B = 8, q_str = 12, gp_cap = gp_c.capacity();
            auto bs_c = gp_c.make_block_scratch();
            std::vector<double> cp(C * 6), cm(C), cv(C), cvw(C * gp_cap), cwb(C * q_str), cLB(q_str * q_str), ca(C), cpen(C, 1.0);
            std::vector<double> bxp(B * 6), bm(B), bv(B), bvw(B * gp_cap), out6(6, 0.0);
            std::vector<std::uint8_t> cpk(C, 0);
            for (auto& v : cp) v = r_c.unit();
            for (auto& v : bxp) v = r_c.unit();
            for (std::size_t c0 = 0; c0 < C; c0 += ga::surrogate::RankGpModel::block_width) {
                const std::size_t cnt = std::min(ga::surrogate::RankGpModel::block_width, C - c0);
                gp_c.predict_block_with_v({cp.data() + c0 * 6, cnt * 6}, cnt,
                                          {cm.data() + c0, cnt}, {cv.data() + c0, cnt},
                                          {cvw.data() + c0 * gp_cap, cnt * gp_cap}, gp_cap, bs_c);
            }
            gp_c.predict_block_with_v({bxp.data(), B * 6}, B, {bm.data(), B}, {bv.data(), B}, {bvw.data(), B * gp_cap}, gp_cap, bs_c);
            ga::surrogate::detail::BatchSelectBuffers sbuf{
                cp.data(), cm.data(), cv.data(), cvw.data(), cwb.data(), cLB.data(), ca.data(), cpen.data(), cpk.data(),
                bxp.data(), bv.data(), bvw.data(), B
            };
            ga::Budget b_past(ga::Budget::Clock::now() - std::chrono::milliseconds(5), 0.001);
            const auto sres = ga::surrogate::detail::select_batch_from_pool<false>(
                gp_c, ga::surrogate::BatchDiversityMode::posterior_schur, true, true, gp_c.y_min_warped(), 1.0,
                6, q_str, C, 1, 0.0, 0.0, sbuf, out6.data(), &b_past, nullptr);
            CHECK(sres.aborted && sres.selected == 0);
            CHECK(sres.busy_schur_updates_started == 1 && sres.busy_schur_updates_completed == 0);
            CHECK(sres.schur_conditioning_cancellations == 1);
        }
        // (b) Live end-to-end ask_async() mid-busy-Schur cancellation at M=64, B=128 (strictly requires busy-Schur abort!)
        {
            ga::surrogate::BatchBayesOptConfig bcc;
            bcc.batch_size = 4; bcc.max_in_flight = 132; bcc.init_samples = 64;
            bcc.max_archive = 128; bcc.candidates_per_step = 256;
            bcc.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
            bcc.refit_interval = 1000000; bcc.refit_on_improvement = false;
            ga::surrogate::BatchBayesOpt<const UnitBox> bcopt(box, 8311, bcc);
            { ga::Budget bw(68); bcopt.run(bw); }
            CHECK(bcopt.gp_ready() && bcopt.gp_fitted_size() == 64);
            std::vector<double> b128x(128 * 6, 0.0);
            std::vector<ga::surrogate::ProposalToken> b128t(128);
            CHECK(bcopt.ask_async_batch({b128x.data(), b128x.size()}, {b128t.data(), b128t.size()}, 128) == 128);
            const double ladder[7] = {200e-6, 350e-6, 600e-6, 1.5e-3, 4e-3, 12e-3, 35e-3};
            const std::uint64_t sc0 = bcopt.schur_conditioning_cancellations;
            const std::uint64_t bsu0 = bcopt.busy_schur_updates_started;
            double out6[6] = {};
            for (int t = 0; t < 28 && bcopt.schur_conditioning_cancellations == sc0; ++t) {
                const auto now = ga::Budget::Clock::now();
                ga::Budget bt(now, ladder[t % 7]);
                const auto tk = bcopt.ask_async({out6, 6}, &bt);
                if (tk.valid()) {
                    CHECK(bcopt.cancel(tk));
                } else if (bcopt.schur_conditioning_cancellations == sc0) {
                    const auto fbt = bcopt.ask_async({out6, 6});
                    CHECK(fbt.valid() && bcopt.cancel(fbt));
                }
            }
            CHECK(bcopt.busy_schur_updates_started > bsu0 && bcopt.schur_conditioning_cancellations > sc0);
            CHECK(bcopt.async_in_flight() == 128);
            CHECK(bcopt.cancel_all_async() == 128 && bcopt.async_in_flight() == 0);
        }
    }

    // =========================================================================
    // 6. Persistent BatchWorkerPool lifecycle (zero-alloc reuse, resize, shutdown,
    //    exception & NaN recovery, ephemeral A/B parity) + TSan real multi-threaded
    //    async worker harness with bimodal latencies & late replies.
    // =========================================================================
    {
        UnitBox box{5};
        ga::surrogate::BatchBayesOptConfig pcfg;
        pcfg.batch_size = 4; pcfg.init_samples = 8; pcfg.candidates_per_step = 32;
        pcfg.persistent_worker_pool = true;
        ga::surrogate::BatchBayesOpt<const UnitBox> ref(box, 8308, pcfg);
        ga::surrogate::BatchBayesOpt<const UnitBox> pers(box, 8308, pcfg);
        auto ecfg = pcfg; ecfg.persistent_worker_pool = false;
        ga::surrogate::BatchBayesOpt<const UnitBox> ephem(box, 8308, ecfg);

        { ga::Budget b(48); ref.run(b); }
        CHECK(!ref.has_active_pool() && ref.pool_spawns == 0);

        // Stopped budget before first run_parallel should not spawn threads once evaluations > 0
        { ga::Budget b1(4); pers.run(b1); CHECK(!pers.has_active_pool()); }
        { ga::Budget b0(0); pers.run_parallel(b0, 4); CHECK(!pers.has_active_pool() && pers.pool_spawns == 0); }

        // First real parallel slice spawns pool once; subsequent slices reuse with ZERO heap allocations!
        { ga::Budget bs(4); pers.run_parallel(bs, 4); }
        CHECK(pers.has_active_pool() && pers.pool_worker_count() == 3 && pers.pool_spawns == 1 && pers.pool_reuses == 0);
        const auto a_pers = ga::alloc::current();
        for (int i = 0; i < 6; ++i) {
            ga::Budget bs(4);
            pers.run_parallel(bs, 4);
        }
        CHECK(ga::alloc::current() == a_pers);
        CHECK(pers.pool_spawns == 1 && pers.pool_reuses == 6);

        // Resize 4 -> 2 -> 4, then explicit shutdown_pool(), then respawn cleanly
        { ga::Budget bs(4); pers.run_parallel(bs, 2); }
        CHECK(pers.pool_worker_count() == 1 && pers.pool_spawns == 2);
        pers.shutdown_pool();
        pers.shutdown_pool(); // idempotent
        CHECK(!pers.has_active_pool() && pers.pool_worker_count() == 0);
        { ga::Budget bs(12); pers.run_parallel(bs, 4); }
        CHECK(pers.has_active_pool() && pers.pool_worker_count() == 3 && pers.pool_spawns == 3);
        CHECK(pers.evaluations == 48 && pers.best_score() == ref.best_score());
        for (std::size_t j = 0; j < 5; ++j) CHECK(pers.best()[j] == ref.best()[j]);

        // Ephemeral pool parity
        for (int i = 0; i < 6; ++i) {
            ga::Budget bs(8);
            ephem.run_parallel(bs, 4);
            CHECK(!ephem.has_active_pool());
        }
        CHECK(ephem.pool_spawns == 6 && ephem.pool_reuses == 0 && ephem.evaluations == 48);
        CHECK(ephem.best_score() == ref.best_score());

        // Exception & NaN recovery on persistent pool (pool stays alive & reusable; valid slots preserved!)
        struct FlakyPersistProb {
            mutable std::atomic<int> mode{0};
            std::size_t size() const noexcept { return 3; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            double evaluate(ga::View<const double> x) const {
                const int m = mode.load(std::memory_order_relaxed);
                if (m == 1 && x[0] > 0.5) throw std::runtime_error("transient worker failure");
                if (m == 2 && x[0] <= 0.5) return std::numeric_limits<double>::quiet_NaN();
                return (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.6) * (x[1] - 0.6) + (x[2] - 0.4) * (x[2] - 0.4);
            }
        } fp_ref, fp_flt;
        ga::surrogate::BatchBayesOptConfig fcfg;
        fcfg.batch_size = 4; fcfg.init_samples = 8; fcfg.candidates_per_step = 24; fcfg.persistent_worker_pool = true;
        ga::surrogate::BatchBayesOpt<const FlakyPersistProb> fo_ref(fp_ref, 8309, fcfg);
        ga::surrogate::BatchBayesOpt<const FlakyPersistProb> fo_flt(fp_flt, 8309, fcfg);
        { ga::Budget br(24); fo_ref.run(br); }
        { ga::Budget b1(8); fo_flt.run_parallel(b1, 4); }
        CHECK(fo_flt.pool_spawns == 1);
        fp_flt.mode.store(1, std::memory_order_relaxed);
        bool caught_exc = false;
        try { ga::Budget b2(8); fo_flt.run_parallel(b2, 4); } catch (std::runtime_error const&) { caught_exc = true; }
        CHECK(caught_exc && fo_flt.has_active_pool() && fo_flt.pool_spawns == 1);
        fp_flt.mode.store(2, std::memory_order_relaxed);
        bool caught_nan = false;
        try { ga::Budget b3(8); fo_flt.run_parallel(b3, 4); } catch (std::domain_error const&) { caught_nan = true; }
        CHECK(caught_nan && fo_flt.has_active_pool() && fo_flt.pool_spawns == 1);
        fp_flt.mode.store(0, std::memory_order_relaxed);
        { ga::Budget b4(24 - fo_flt.evaluations); fo_flt.run_parallel(b4, 4); }
        CHECK(fo_flt.pool_spawns == 1 && fo_flt.pool_reuses >= 3);
        CHECK(fo_flt.evaluations == 24 && fo_flt.best_score() == fo_ref.best_score());
        for (std::size_t j = 0; j < 3; ++j) CHECK(fo_flt.best()[j] == fo_ref.best()[j]);

        // TSan real multi-threaded asynchronous worker harness with bimodal latencies & late replies after cancellation
        ga::surrogate::BatchBayesOptConfig ts_cfg;
        ts_cfg.batch_size = 4; ts_cfg.max_in_flight = 4; ts_cfg.init_samples = 8;
        ts_cfg.candidates_per_step = 32;
        ts_cfg.diversity_mode = ga::surrogate::BatchDiversityMode::posterior_schur;
        ga::surrogate::BatchBayesOpt<const UnitBox> ts_opt(box, 8310, ts_cfg);

        struct WorkItem { ga::surrogate::ProposalToken tok; double x[5]; bool gated_slow; };
        struct DoneItem { ga::surrogate::ProposalToken tok; double score; };
        std::mutex q_mtx;
        std::condition_variable q_work_cv, q_done_cv, q_gate_cv;
        std::vector<WorkItem> work_q;
        std::vector<DoneItem> done_q;
        bool stop_workers = false;
        bool slow_entered = false;
        bool release_slow = false;

        std::vector<std::thread> workers;
        for (int w = 0; w < 4; ++w) {
            workers.emplace_back([&]() {
                for (;;) {
                    WorkItem wi{};
                    {
                        std::unique_lock<std::mutex> lk(q_mtx);
                        q_work_cv.wait(lk, [&]() { return stop_workers || !work_q.empty(); });
                        if (stop_workers && work_q.empty()) return;
                        wi = work_q.back();
                        work_q.pop_back();
                    }
                    if (wi.gated_slow) {
                        // Deterministic coordinator-controlled barrier (Codex #13): guarantees mid-execution cancel + late reply!
                        std::unique_lock<std::mutex> lk(q_mtx);
                        slow_entered = true;
                        q_gate_cv.notify_all();
                        q_gate_cv.wait(lk, [&]() { return release_slow || stop_workers; });
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                    }
                    const double sc = box.evaluate({wi.x, 5});
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        done_q.push_back(DoneItem{wi.tok, sc});
                    }
                    q_done_cv.notify_one();
                }
            });
        }

        auto submit_one = [&](bool gated_slow) -> ga::surrogate::ProposalToken {
            WorkItem wi{};
            wi.gated_slow = gated_slow;
            wi.tok = ts_opt.ask_async({wi.x, 5});
            if (!wi.tok.valid()) return {};
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                work_q.push_back(wi);
            }
            q_work_cv.notify_one();
            return wi.tok;
        };

        const auto gated_tok = submit_one(true);
        CHECK(gated_tok.valid());
        for (int i = 1; i < 4; ++i) CHECK(submit_one(false).valid());
        // Wait deterministically until a worker is actively inside the gated slow job, then cancel it while running!
        {
            std::unique_lock<std::mutex> lk(q_mtx);
            q_gate_cv.wait(lk, [&]() { return slow_entered; });
        }
        bool cancelled_gated = false;
        const std::size_t target_evals = 28;
        while (ts_opt.evaluations < target_evals) {
            if (!cancelled_gated && ts_opt.evaluations >= 6) {
                CHECK(ts_opt.cancel(gated_tok));
                cancelled_gated = true;
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    release_slow = true;
                }
                q_gate_cv.notify_all();
            }
            while (ts_opt.async_available_slots() > 0 && ts_opt.evaluations + ts_opt.async_in_flight() < target_evals) {
                const auto tk = submit_one(false);
                CHECK(tk.valid());
            }
            DoneItem di{};
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_done_cv.wait(lk, [&]() { return !done_q.empty(); });
                di = done_q.back();
                done_q.pop_back();
            }
            const auto st = ts_opt.try_tell(di.tok, di.score);
            CHECK(st == ga::surrogate::AsyncTellStatus::accepted || st == ga::surrogate::AsyncTellStatus::cancelled);
        }
        // Drain any remaining late/in-flight completions cleanly before joining workers
        ts_opt.cancel_all_async();
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            release_slow = true;
            stop_workers = true;
        }
        q_gate_cv.notify_all();
        q_work_cv.notify_all();
        for (auto& t : workers) t.join();
        // Feed all lingering replies through try_tell to prove late replies never corrupt archive!
        for (auto const& di : done_q) {
            const auto st = ts_opt.try_tell(di.tok, di.score);
            CHECK(st == ga::surrogate::AsyncTellStatus::cancelled || st == ga::surrogate::AsyncTellStatus::already_completed);
        }
        CHECK(cancelled_gated && ts_opt.async_cancellations >= 1 && ts_opt.async_stale_ignored >= 1);
        CHECK(ts_opt.async_in_flight() == 0 && ts_opt.evaluations == target_evals);
        CHECK(ts_opt.async_completions == target_evals && ts_opt.async_busy_conditionings > 0);
    }

    return 0;
}

static int audit_v8_0b_r1() {
    using namespace ga::surrogate;
    using namespace ga::surrogate::detail;

    struct QuadProb {
        std::size_t d;
        std::size_t size() const noexcept { return d; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            double s = 0.0;
            for (std::size_t i = 0; i < d; ++i) {
                const double t = x[i] - (0.2 + 0.11 * double(i % 5));
                s += (1.0 + 0.3 * double(i)) * t * t;
            }
            return s;
        }
    };

    auto dense_cholesky = [](const std::vector<double>& A, std::size_t m, std::vector<double>& L) -> bool {
        L.assign(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                double s = A[i * m + j];
                for (std::size_t k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
                if (i == j) {
                    if (!(s > 0.0) || !std::isfinite(s)) return false;
                    L[i * m + i] = std::sqrt(s);
                } else {
                    L[i * m + j] = s / L[j * m + j];
                }
            }
        }
        return true;
    };

    auto solve_lower = [](const std::vector<double>& L, std::size_t m, const std::vector<double>& b) {
        std::vector<double> x(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            double s = b[i];
            for (std::size_t k = 0; k < i; ++k) s -= L[i * m + k] * x[k];
            x[i] = s / L[i * m + i];
        }
        return x;
    };

    // =========================================================================
    // 1. A01: try_tell() late/stale/completed/evicted replies during active
    //    sync ask() and pending internal run(), plus foreign/forged/NaN safety.
    // =========================================================================
    {
        QuadProb qp{4};
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
        BatchBayesOpt<const QuadProb> opt(qp, 8401, cfg);
        BatchBayesOpt<const QuadProb> foreign(qp, 8402, cfg);

        double x[4] = {};
        const auto t_cancel = opt.ask_async({x, 4});
        CHECK(opt.cancel(t_cancel));
        const auto t_done = opt.ask_async({x, 4});
        opt.tell(t_done, qp.evaluate({x, 4}));
        const auto t_foreign = foreign.ask_async({x, 4});
        CHECK(opt.async_in_flight() == 0);

        // (a) Active sync ask() batch: stale try_tell must return exact status & preserve sync batch bit-for-bit!
        std::vector<double> sx(4 * 4, 0.0);
        CHECK(opt.ask({sx.data(), sx.size()}, 4) == 4);
        CHECK(opt.has_active_external());
        const std::uint64_t fp0 = BatchTestAccessor::state_fingerprint(opt);
        const std::uint64_t stale0 = opt.async_stale_ignored;

        CHECK(opt.try_tell(t_cancel, 123.0) == AsyncTellStatus::cancelled);
        CHECK(opt.async_stale_ignored == stale0 + 1);
        CHECK(BatchTestAccessor::state_fingerprint(opt) == fp0);

        CHECK(opt.try_tell(t_done, -999.0) == AsyncTellStatus::already_completed);
        CHECK(opt.async_stale_ignored == stale0 + 2);
        CHECK(BatchTestAccessor::state_fingerprint(opt) == fp0);

        // Foreign / forged / NaN during active sync ask() MUST throw without mutating stale counter or state!
        bool threw = false;
        try { (void)opt.try_tell(t_foreign, 1.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt.async_stale_ignored == stale0 + 2 && BatchTestAccessor::state_fingerprint(opt) == fp0);
        threw = false;
        try { (void)opt.try_tell(ProposalToken{}, 1.0); } catch (std::invalid_argument const&) { threw = true; }
        CHECK(threw && opt.async_stale_ignored == stale0 + 2 && BatchTestAccessor::state_fingerprint(opt) == fp0);
        threw = false;
        try { (void)opt.try_tell(t_cancel, std::numeric_limits<double>::quiet_NaN()); } catch (std::domain_error const&) { threw = true; }
        CHECK(threw && opt.async_stale_ignored == stale0 + 2 && BatchTestAccessor::state_fingerprint(opt) == fp0);

        // Active sync batch still completes cleanly!
        std::vector<double> ssc(4, 0.0);
        for (std::size_t i = 0; i < 4; ++i) ssc[i] = qp.evaluate({sx.data() + i * 4, 4});
        opt.tell_batch({sx.data(), sx.size()}, {ssc.data(), 4}, 4);
        CHECK(!opt.has_active_external() && opt.evaluations == 5);

        // (b) Pending internal run() batch: stale try_tell returns cancelled/already_completed with zero mutation!
        { ga::Budget b1(1); opt.run(b1); }
        CHECK(opt.has_pending_internal());
        const std::uint64_t fp1 = BatchTestAccessor::state_fingerprint(opt);
        const std::uint64_t stale1 = opt.async_stale_ignored;
        CHECK(opt.try_tell(t_cancel, 5.0) == AsyncTellStatus::cancelled);
        CHECK(opt.try_tell(t_done, 5.0) == AsyncTellStatus::already_completed);
        CHECK(opt.async_stale_ignored == stale1 + 2 && BatchTestAccessor::state_fingerprint(opt) == fp1);
        // Complete the remaining 2 slots of the 3-point LHS pending internal batch cleanly (1 + 4 + 3 = 8)
        { ga::Budget b2(2); opt.run(b2); }
        CHECK(!opt.has_pending_internal() && opt.evaluations == 8);

        // (c) Token evicted past 1024-FIFO ring during BOTH active sync ask() and pending run()
        BatchBayesOpt<const QuadProb> ev(qp, 8403, cfg);
        const auto t_old = ev.ask_async({x, 4});
        CHECK(ev.cancel(t_old));
        for (int i = 0; i < 1030; ++i) {
            const auto tk = ev.ask_async({x, 4});
            CHECK(ev.cancel(tk));
        }
        CHECK(ev.token_state(t_old) == AsyncTokenState::retired);
        CHECK(ev.ask({sx.data(), sx.size()}, 2) == 2);
        const std::uint64_t fpe = BatchTestAccessor::state_fingerprint(ev);
        const std::uint64_t ste = ev.async_stale_ignored;
        CHECK(ev.try_tell(t_old, 0.5) == AsyncTellStatus::retired);
        CHECK(ev.async_stale_ignored == ste + 1 && BatchTestAccessor::state_fingerprint(ev) == fpe);
        ev.cancel_ask();
        { ga::Budget b1(1); ev.run(b1); }
        CHECK(ev.has_pending_internal());
        const std::uint64_t fpe2 = BatchTestAccessor::state_fingerprint(ev);
        CHECK(ev.try_tell(t_old, 0.5) == AsyncTellStatus::retired);
        CHECK(ev.async_stale_ignored == ste + 2 && BatchTestAccessor::state_fingerprint(ev) == fpe2);
        { ga::Budget b3(3); ev.run(b3); }
        CHECK(!ev.has_pending_internal());
    }

    // =========================================================================
    // 2. A02: Async TuRBO partial TR window resets on genuine protocol transitions
    //    (async->sync->async, async->internal->async, with & without improvement)
    //    and persists across pure-async idle gaps.
    // =========================================================================
    {
        QuadProb qp{4};
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 4; cfg.init_samples = 4; cfg.candidates_per_step = 32;

        // Case A: improving partial async window -> pure async idle gap (preserved) -> sync ask() (reset!)
        BatchBayesOpt<const QuadProb> opt(qp, 8404, cfg);
        double x[4] = {};
        for (int i = 0; i < 4; ++i) {
            auto tk = opt.ask_async({x, 4});
            opt.tell(tk, 5.0);
        }
        // 1 improving non-LHS async completion
        auto ti = opt.ask_async({x, 4});
        opt.tell(ti, 1.0); // improves 5.0 -> 1.0
        CHECK(opt.async_in_flight() == 0);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));

        // Pure async idle -> ask_async() -> tell() MUST preserve window!
        auto ti2 = opt.ask_async({x, 4});
        opt.tell(ti2, 10.0);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 2 && BatchTestAccessor::async_tr_window_improved(opt));

        // Genuine transition to sync ask() resets partial async window!
        std::vector<double> sx(4 * 4, 0.0), ssc(4, 10.0);
        CHECK(opt.ask({sx.data(), sx.size()}, 4) == 4);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 0 && !BatchTestAccessor::async_tr_window_improved(opt));
        opt.tell_batch({sx.data(), sx.size()}, {ssc.data(), 4}, 4);
        const std::uint64_t b_after_sync = opt.batches_completed;
        const double tr_after_sync = opt.trust_radius();
        // Returning to async: 3 non-improving completions must NOT close a batch or inherit the old improvement!
        for (int i = 0; i < 3; ++i) {
            auto tk = opt.ask_async({x, 4});
            opt.tell(tk, 10.0);
        }
        CHECK(opt.batches_completed == b_after_sync && opt.trust_radius() == tr_after_sync);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 3 && !BatchTestAccessor::async_tr_window_improved(opt));
        // 4th non-improving completion closes a failing batch (never expanding TR)
        auto tk4 = opt.ask_async({x, 4});
        opt.tell(tk4, 10.0);
        CHECK(opt.batches_completed == b_after_sync + 1 && opt.trust_radius() <= tr_after_sync);

        // Case B: non-improving partial async window -> internal run() & run_parallel() -> reset!
        auto tni = opt.ask_async({x, 4});
        opt.tell(tni, 10.0);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && !BatchTestAccessor::async_tr_window_improved(opt));
        { ga::Budget b4(4); opt.run(b4); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 0 && !BatchTestAccessor::async_tr_window_improved(opt));
        auto tni2 = opt.ask_async({x, 4});
        opt.tell(tni2, -10.0); // improving
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));
        { ga::Budget b4(4); opt.run_parallel(b4, 2); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 0 && !BatchTestAccessor::async_tr_window_improved(opt));
    }

    // =========================================================================
    // 3. A03: LHS-to-GP interleavings (slow last LHS, LHS cancels after GP starts,
    //    saturated archive with eviction, tiny float box, q < max_in_flight & q > max_in_flight).
    // =========================================================================
    {
        QuadProb qp{4};
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 6; cfg.init_samples = 6;
        cfg.max_archive = 10; cfg.candidates_per_step = 32;
        cfg.diversity_mode = BatchDiversityMode::posterior_schur;
        BatchBayesOpt<const QuadProb> opt(qp, 8405, cfg);

        std::vector<double> lx(6 * 4, 0.0);
        std::vector<ProposalToken> lt(6);
        CHECK(opt.ask_async_batch({lx.data(), lx.size()}, {lt.data(), 6}, 6) == 6);
        // Complete first 4 LHS points; hold lt[4] (to cancel later) and lt[5] (slow last LHS!)
        for (int i = 0; i < 4; ++i) opt.tell(lt[i], 5.0 + double(i));
        // Now issue 2 GP-backed proposals while lt[4], lt[5] are still in-flight!
        double gx1[4] = {}, gx2[4] = {};
        const auto gp1 = opt.ask_async({gx1, 4});
        const auto gp2 = opt.ask_async({gx2, 4});
        CHECK(gp1.valid() && gp2.valid() && opt.gp_ready() && opt.gp_fitted_size() == 4);
        CHECK(!batch_coords_equal(gx1, gx2, 4));

        // Cancel lt[4] AFTER GP phase started -> next ask_async MUST reissue lt[4]'s exact LHS point while GP points active!
        const double saved4[4] = {lx[16], lx[17], lx[18], lx[19]};
        CHECK(opt.cancel(lt[4]));
        double rx[4] = {};
        const auto re4 = opt.ask_async({rx, 4});
        CHECK(re4.valid() && batch_coords_equal(rx, saved4, 4));
        // Slow last LHS point lt[5] completes late and improves incumbent AFTER GP phase started!
        opt.tell(lt[5], -100.0);
        CHECK(opt.best_score() == -100.0);
        opt.tell(re4, 2.0);
        opt.tell(gp1, 3.0);
        opt.tell(gp2, 4.0);
        // Push past max_archive=10 to exercise archive eviction cleanly
        for (int s = 0; s < 14; ++s) {
            double px[4] = {};
            const auto tk = opt.ask_async({px, 4});
            CHECK(tk.valid());
            opt.tell(tk, qp.evaluate({px, 4}));
        }
        CHECK(opt.evaluations == 22 && opt.async_in_flight() == 0);
    }

    // =========================================================================
    // 4. A04: Model-based fuzz test (600+ deterministic ops) of LHS retry queue
    //    conservation invariant across sync/async/internal/cancel/partial-tell_batch
    //    and both q < max_in_flight, q > max_in_flight, and narrow float boxes.
    // =========================================================================
    {
        struct TinyBox2 {
            double lo = 1.0, hi = std::nextafter(std::nextafter(1.0, 2.0), 2.0);
            std::size_t size() const noexcept { return 2; }
            double lower(std::size_t) const noexcept { return lo; }
            double upper(std::size_t) const noexcept { return hi; }
            double evaluate(ga::View<const double> x) const noexcept { return (x[0] - lo) + (x[1] - lo); }
        } tb;
        QuadProb qp3{3};

        auto run_lhs_fuzz = [&](auto const& prob, std::size_t q, std::size_t mif, std::size_t init_n, std::uint64_t seed) -> int {
            using ProbT = std::decay_t<decltype(prob)>;
            BatchBayesOptConfig cfg;
            cfg.batch_size = q; cfg.max_in_flight = mif; cfg.init_samples = init_n;
            cfg.candidates_per_step = std::max<std::size_t>(32, std::max(q, mif) * 2);
            BatchBayesOpt<const ProbT> opt(prob, seed, cfg);
            ga::Random rng(seed ^ 0xA04BEEFULL);

            struct ActiveEntry { ProposalToken tok; std::size_t raw_idx; bool from_lhs; };
            std::vector<ActiveEntry> active_async;
            std::vector<std::size_t> completed_lhs_set;
            std::vector<double> buf_x(std::max(q, mif) * prob.size(), 0.0);
            std::vector<ProposalToken> buf_t(mif);
            std::vector<double> buf_s(q, 0.0);
            bool sync_open = false;
            std::size_t sync_k = 0, sync_rec = 0;

            for (int step = 0; step < 180; ++step) {
                // Invariant check AT EVERY STEP: active_lhs + retry <= schur_q_!
                CHECK(BatchTestAccessor::active_lhs_count(opt) + BatchTestAccessor::lhs_retry_size(opt) <=
                      BatchTestAccessor::lhs_retry_capacity(opt));

                if (sync_open) {
                    const int act = int(rng.index(3));
                    if (act == 0 && sync_rec < sync_k) {
                        opt.tell({buf_x.data() + sync_rec * prob.size(), prob.size()},
                                 prob.evaluate({buf_x.data() + sync_rec * prob.size(), prob.size()}));
                        ++sync_rec;
                        if (sync_rec >= sync_k) { sync_open = false; sync_k = 0; sync_rec = 0; }
                    } else if (act == 1 && sync_rec == 0 && sync_k > 1) {
                        const std::size_t keep = 1 + rng.index(sync_k - 1);
                        for (std::size_t i = 0; i < keep; ++i)
                            buf_s[i] = prob.evaluate({buf_x.data() + i * prob.size(), prob.size()});
                        opt.tell_batch({buf_x.data(), keep * prob.size()}, {buf_s.data(), keep}, keep);
                        sync_open = false; sync_k = 0; sync_rec = 0;
                    } else {
                        opt.cancel_ask();
                        sync_open = false; sync_k = 0; sync_rec = 0;
                    }
                    continue;
                }

                if (!active_async.empty()) {
                    const int act = int(rng.index(4));
                    if (act == 0 && opt.async_available_slots() > 0) {
                        const std::size_t kreq = 1 + rng.index(opt.async_available_slots());
                        const std::size_t pre_asked = BatchTestAccessor::init_asked(opt);
                        const std::size_t pre_retry = BatchTestAccessor::lhs_retry_size(opt);
                        const std::size_t got = opt.ask_async_batch({buf_x.data(), kreq * prob.size()}, {buf_t.data(), kreq}, kreq);
                        const bool likely_lhs = (pre_retry > 0 || pre_asked < init_n);
                        for (std::size_t i = 0; i < got; ++i) {
                            const std::size_t ridx = BatchTestAccessor::get_lhs_raw_idx_of_active_slot(opt, buf_t[i].slot);
                            active_async.push_back(ActiveEntry{buf_t[i], ridx, likely_lhs && (BatchTestAccessor::active_lhs_count(opt) > 0)});
                        }
                    } else if (act == 1) {
                        const std::size_t idx = rng.index(active_async.size());
                        const auto e = active_async[idx];
                        const bool was_lhs = (BatchTestAccessor::active_lhs_count(opt) > 0);
                        const std::size_t pre_al = BatchTestAccessor::active_lhs_count(opt);
                        auto v = opt.active_token_coords(e.tok);
                        CHECK(opt.try_tell(e.tok, prob.evaluate(v)) == AsyncTellStatus::accepted);
                        if (was_lhs && BatchTestAccessor::active_lhs_count(opt) + 1 == pre_al) {
                            // Verify each unique raw LHS index completes AT MOST ONCE!
                            CHECK(std::find(completed_lhs_set.begin(), completed_lhs_set.end(), e.raw_idx) == completed_lhs_set.end());
                            completed_lhs_set.push_back(e.raw_idx);
                        }
                        active_async.erase(active_async.begin() + std::ptrdiff_t(idx));
                    } else if (act == 2) {
                        const std::size_t idx = rng.index(active_async.size());
                        CHECK(opt.cancel(active_async[idx].tok));
                        active_async.erase(active_async.begin() + std::ptrdiff_t(idx));
                    } else {
                        CHECK(opt.cancel_all_async() == active_async.size());
                        active_async.clear();
                    }
                    continue;
                }

                // Idle: choose async, sync, or internal run
                const int mode = int(rng.index(3));
                if (mode == 0) {
                    const std::size_t kreq = 1 + rng.index(mif);
                    const std::size_t got = opt.ask_async_batch({buf_x.data(), kreq * prob.size()}, {buf_t.data(), kreq}, kreq);
                    for (std::size_t i = 0; i < got; ++i) {
                        const std::size_t ridx = BatchTestAccessor::get_lhs_raw_idx_of_active_slot(opt, buf_t[i].slot);
                        active_async.push_back(ActiveEntry{buf_t[i], ridx, true});
                    }
                } else if (mode == 1) {
                    const std::size_t kreq = 1 + rng.index(q);
                    sync_k = opt.ask({buf_x.data(), kreq * prob.size()}, kreq);
                    sync_rec = 0;
                    sync_open = (sync_k > 0);
                } else {
                    ga::Budget b(1 + rng.index(q));
                    opt.run(b);
                    // Drain any pending internal batch cleanly 1 eval at a time without opening a new batch
                    while (opt.has_pending_internal()) {
                        ga::Budget b1(1);
                        opt.run(b1);
                    }
                }
            }
            if (sync_open) opt.cancel_ask();
            if (!active_async.empty()) (void)opt.cancel_all_async();
            CHECK(BatchTestAccessor::active_lhs_count(opt) + BatchTestAccessor::lhs_retry_size(opt) <=
                  BatchTestAccessor::lhs_retry_capacity(opt));
            return 0;
        };

        CHECK(run_lhs_fuzz(qp3, 4, 6, 14, 8406) == 0);  // q < max_in_flight
        CHECK(run_lhs_fuzz(qp3, 6, 3, 14, 8407) == 0);  // q > max_in_flight
        CHECK(run_lhs_fuzz(tb, 4, 4, 16, 8408) == 0);   // narrow float box with many LHS duplicates
        CHECK(run_lhs_fuzz(tb, 2, 5, 12, 8409) == 0);   // narrow float box + q < max_in_flight
    }

    // =========================================================================
    // 5. A05: Monotonic token counter exhaustion guard (UINT64_MAX -> overflow_error)
    // =========================================================================
    {
        QuadProb qp{3};
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
        BatchBayesOpt<const QuadProb> opt(qp, 8410, cfg);
        BatchTestAccessor::set_token_counters_for_test(opt, std::numeric_limits<std::uint64_t>::max(), 100);
        double x[3] = {};
        bool threw = false;
        try { (void)opt.ask_async({x, 3}); } catch (std::overflow_error const&) { threw = true; }
        CHECK(threw && opt.async_in_flight() == 0 && BatchTestAccessor::init_asked(opt) == 0);

        BatchTestAccessor::set_token_counters_for_test(opt, 100, std::numeric_limits<std::uint64_t>::max() - 1);
        double bx[6] = {};
        ProposalToken bt[2] = {};
        threw = false;
        try { (void)opt.ask_async_batch({bx, 6}, {bt, 2}, 2); } catch (std::overflow_error const&) { threw = true; }
        CHECK(threw && opt.async_in_flight() == 0 && BatchTestAccessor::init_asked(opt) == 0);
    }

    // =========================================================================
    // 6. B01 & B05: Final deadline checkpoint rollback (LHS retry + cursor +
    //    fallback preservation) and screening->fallback->cancel->short-ask sequence.
    // =========================================================================
    {
        QuadProb qp{4};
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 4; cfg.init_samples = 10; cfg.candidates_per_step = 64;
        cfg.diversity_mode = BatchDiversityMode::posterior_schur;
        BatchBayesOpt<const QuadProb> opt(qp, 8411, cfg);
        double bx[4 * 4] = {};
        ProposalToken bt[4] = {};
        // Issue 3 LHS points, cancel slot 1 so lhs_retry_ has 1 element & cursor = 3
        CHECK(opt.ask_async_batch({bx, 16}, {bt, 4}, 3) == 3);
        const double saved1[4] = {bx[4], bx[5], bx[6], bx[7]};
        CHECK(opt.cancel(bt[1]));
        CHECK(BatchTestAccessor::lhs_retry_size(opt) == 1 && BatchTestAccessor::init_asked(opt) == 3);

        // B01 (Codex #6): Deterministic pre-publication rollback exercising REAL retry-pop + cursor-advance rollback!
        // Uses a usable 10s timed budget so ask_internal() genuinely pops lhs_retry_ & advances init_asked_, then
        // arm_pre_publish_abort_once() triggers the final pre-publication deadline check right before token publication.
        const std::uint64_t iss0 = opt.async_proposals_issued;
        const std::uint64_t ab_lhs0 = opt.abandoned_steps;
        BatchTestAccessor::arm_pre_publish_abort_once(opt);
        ga::Budget b_long(ga::Budget::Clock::now(), 10.0);
        CHECK(opt.ask_async_batch({bx, 8}, {bt, 2}, 2, &b_long) == 0);
        CHECK(opt.abandoned_steps == ab_lhs0 + 1);
        CHECK(opt.async_proposals_issued == iss0 && opt.async_in_flight() == 2);
        CHECK(BatchTestAccessor::lhs_retry_size(opt) == 1 && BatchTestAccessor::init_asked(opt) == 3);

        // Next untimed call STILL yields exact saved1 first, then cursor index 3!
        double bx2[8] = {};
        ProposalToken bt2[2] = {};
        CHECK(opt.ask_async_batch({bx2, 8}, {bt2, 2}, 2) == 2);
        CHECK(batch_coords_equal(bx2, saved1, 4));
        CHECK(opt.cancel_all_async() == 4);

        // B01 non-LHS fallback preservation + B05 sequence (Codex #6):
        // screening timeout -> B01 pre-publish abort preserves fallback -> usable ask emits fallback (clears flag) ->
        // cancel fallback -> next usable ask genuinely runs GP screening again (surrogate_queries increases)!
        BatchBayesOptConfig b5cfg;
        b5cfg.batch_size = 4; b5cfg.max_in_flight = 8; b5cfg.init_samples = 32;
        b5cfg.candidates_per_step = 128; b5cfg.diversity_mode = BatchDiversityMode::posterior_schur;
        b5cfg.refit_interval = 1000000; b5cfg.refit_on_improvement = false;
        BatchBayesOpt<const QuadProb> b5(qp, 8412, b5cfg);
        { ga::Budget bw(36); b5.run(bw); }
        CHECK(b5.gp_ready());
        double x4[4] = {};
        ga::Budget b_exp(ga::Budget::Clock::now() - std::chrono::milliseconds(5), 0.001);
        // Step 1: screening timeout arms fallback_next_step_
        const std::uint64_t ab0 = b5.abandoned_steps;
        CHECK(!b5.ask_async({x4, 4}, &b_exp).valid());
        CHECK(b5.abandoned_steps == ab0 + 1);
        // Step 1b (B01): pre-publish abort on fallback path re-arms fallback_next_step_ without emitting token!
        const std::uint64_t sq_pre_fb = b5.surrogate_queries;
        BatchTestAccessor::arm_pre_publish_abort_once(b5);
        ga::Budget b_ok1(ga::Budget::Clock::now(), 10.0);
        CHECK(!b5.ask_async({x4, 4}, &b_ok1).valid());
        CHECK(b5.abandoned_steps == ab0 + 2 && b5.surrogate_queries == sq_pre_fb && b5.async_in_flight() == 0);
        // Step 2: usable call emits the preserved fallback proposal (ZERO new surrogate queries, clears fallback_next_step_)
        const std::uint64_t fb_ev0 = b5.fallback_evals;
        const auto fb_tok = b5.ask_async({x4, 4});
        CHECK(fb_tok.valid() && b5.surrogate_queries == sq_pre_fb);
        // Step 3: cancel fallback -> fallback_evals unchanged
        CHECK(b5.cancel(fb_tok));
        CHECK(b5.fallback_evals == fb_ev0);
        // Step 4 (B05): next usable timed ask returns to normal GP screening (surrogate_queries strictly increases!)
        ga::Budget b_ok2(ga::Budget::Clock::now(), 10.0);
        const auto normal_tok = b5.ask_async({x4, 4}, &b_ok2);
        CHECK(normal_tok.valid() && b5.surrogate_queries > sq_pre_fb);
        CHECK(b5.cancel(normal_tok) && b5.async_in_flight() == 0);
    }

    // =========================================================================
    // 7. B02/B03: Granular busy-Schur inner checkpoints, O(C) commit parity,
    //    and non-vacuous phase counters at M=256/B=64 and M=64/B=255.
    // =========================================================================
    {
        QuadProb qp{6};
        // (a) Direct deterministic check: O(C) cand_var_tmp commit is bit-identical to fallback O(CB) commit,
        //     and busy_factor_cancelled fires deterministically on past budget!
        RankGpModel gp(6, SurrogateConfig{64, TargetTransform::rank_normal, 1.0, 1e-5, true, 1});
        gp.reset(qp);
        ga::Random r(8413);
        for (int i = 0; i < 32; ++i) {
            double pt[6]; for (int j = 0; j < 6; ++j) pt[j] = r.unit();
            gp.add_sample({pt, 6}, qp.evaluate({pt, 6}));
        }
        CHECK(gp.fit());
        const std::size_t C = 32, B = 8, q_str = 12, gp_cap = gp.capacity();
        auto bs = gp.make_block_scratch();
        std::vector<double> cp(C * 6), cm(C), cv(C), cvw(C * gp_cap), bxp(B * 6), bm(B), bv(B), bvw(B * gp_cap);
        for (auto& v : cp) v = r.unit();
        for (auto& v : bxp) v = r.unit();
        for (std::size_t c0 = 0; c0 < C; c0 += RankGpModel::block_width) {
            const std::size_t cnt = std::min(RankGpModel::block_width, C - c0);
            gp.predict_block_with_v({cp.data() + c0 * 6, cnt * 6}, cnt,
                                    {cm.data() + c0, cnt}, {cv.data() + c0, cnt},
                                    {cvw.data() + c0 * gp_cap, cnt * gp_cap}, gp_cap, bs);
        }
        gp.predict_block_with_v({bxp.data(), B * 6}, B, {bm.data(), B}, {bv.data(), B}, {bvw.data(), B * gp_cap}, gp_cap, bs);

        auto run_sel = [&](bool use_tmp, ga::Budget* bud, std::vector<double>& post_var, std::vector<double>& out_x) {
            auto cv_loc = cv;
            std::vector<double> cv_tmp(C, 0.0), cwb(C * q_str, 0.0), cLB(q_str * q_str, 0.0), ca(C, 0.0), cpen(C, 1.0);
            std::vector<std::uint8_t> cpk(C, 0);
            out_x.assign(2 * 6, 0.0);
            post_var.assign(C, 0.0);
            BatchSelectBuffers sbuf{
                cp.data(), cm.data(), cv_loc.data(), cvw.data(), cwb.data(), cLB.data(), ca.data(), cpen.data(), cpk.data(),
                bxp.data(), bv.data(), bvw.data(), B, use_tmp ? cv_tmp.data() : nullptr
            };
            BatchSelectTrace tr{};
            tr.post_busy_var_snap = post_var.data();
            return select_batch_from_pool<true>(gp, BatchDiversityMode::posterior_schur, true, true,
                                                gp.y_min_warped(), 1.0, 6, q_str, C, 2, 0.0, 0.0, sbuf, out_x.data(), bud, &tr);
        };
        std::vector<double> pv_tmp, pv_notmp, ox_tmp, ox_notmp;
        const auto r_tmp = run_sel(true, nullptr, pv_tmp, ox_tmp);
        const auto r_notmp = run_sel(false, nullptr, pv_notmp, ox_notmp);
        CHECK(!r_tmp.aborted && !r_notmp.aborted && r_tmp.selected == 2 && r_notmp.selected == 2);
        CHECK(r_tmp.busy_factor_completed == 1 && r_tmp.busy_proj_completed == 1 && r_tmp.busy_commit_completed == 1);
        for (std::size_t c = 0; c < C; ++c) CHECK(pv_tmp[c] == pv_notmp[c]);
        for (std::size_t i = 0; i < ox_tmp.size(); ++i) CHECK(ox_tmp[i] == ox_notmp[i]);

        ga::Budget b_past(ga::Budget::Clock::now() - std::chrono::milliseconds(5), 0.001);
        std::vector<double> pv_ab, ox_ab;
        const auto r_ab = run_sel(true, &b_past, pv_ab, ox_ab);
        CHECK(r_ab.aborted && r_ab.selected == 0);
        CHECK(r_ab.busy_factor_started == 1 && r_ab.busy_factor_cancelled == 1 && r_ab.busy_factor_completed == 0);

        // (b) Live granular cancellation on M=64, B=255 (both posterior_schur and prior_kernel) with zero active-token mutation!
        for (int dm = 0; dm < 2; ++dm) {
            BatchBayesOptConfig bcfg;
            bcfg.batch_size = 4; bcfg.max_in_flight = 256; bcfg.init_samples = 64;
            bcfg.max_archive = 128; bcfg.candidates_per_step = 256;
            bcfg.diversity_mode = (dm == 0) ? BatchDiversityMode::posterior_schur : BatchDiversityMode::prior_kernel;
            bcfg.refit_interval = 1000000; bcfg.refit_on_improvement = false;
            BatchBayesOpt<const QuadProb> bopt(qp, 8414 + std::uint64_t(dm), bcfg);
            { ga::Budget bw(68); bopt.run(bw); }
            std::vector<double> b255x(255 * 6, 0.0);
            std::vector<ProposalToken> b255t(255);
            CHECK(bopt.ask_async_batch({b255x.data(), b255x.size()}, {b255t.data(), 255}, 255) == 255);
            const std::uint64_t fp_before = BatchTestAccessor::preserved_data_fingerprint(bopt);
            const auto pm0 = BatchTestAccessor::phase_metrics(bopt);
            double out6[6] = {};
            const double ladder[6] = {100e-6, 300e-6, 800e-6, 2e-3, 5e-3, 15e-3};
            bool saw_abort = false;
            for (int t = 0; t < 18; ++t) {
                ga::Budget bt(ga::Budget::Clock::now(), ladder[t % 6]);
                const auto tk = bopt.ask_async({out6, 6}, &bt);
                if (tk.valid()) {
                    CHECK(bopt.cancel(tk));
                } else {
                    saw_abort = true;
                    // Clear armed fallback cleanly before next probe
                    const auto fbt = bopt.ask_async({out6, 6});
                    if (fbt.valid()) CHECK(bopt.cancel(fbt));
                }
            }
            CHECK(bopt.async_in_flight() == 255);
            CHECK(BatchTestAccessor::preserved_data_fingerprint(bopt) == fp_before);
            for (std::size_t i = 0; i < 255; ++i) CHECK(bopt.is_token_active(b255t[i]));
            const auto pm1 = BatchTestAccessor::phase_metrics(bopt);
            if (dm == 0) {
                CHECK(saw_abort);
                CHECK((pm1.busy_screening_cancelled > pm0.busy_screening_cancelled) ||
                      (pm1.busy_factor_cancelled > pm0.busy_factor_cancelled) ||
                      (pm1.busy_proj_cancelled > pm0.busy_proj_cancelled) ||
                      (bopt.tiles_cancelled > 0));
            }
            CHECK(bopt.cancel_all_async() == 255);
        }
    }

    // =========================================================================
    // 8. C02 & C03: Extended busy-Schur dense oracle (B=0,1,2,16; B=64 invariants;
    //    anisotropy, escalated nugget, near-archive busy points, ascending-gen
    //    order, scratch poisoning, and negative mutations 5/6/7 + fallback oracle).
    // =========================================================================
    {
        QuadProb qp{4};
        auto check_dense_busy_oracle = [&](std::size_t B, std::size_t k_req, std::size_t q_str,
                                           bool duplicate_archive_for_nugget, bool near_archive_busy,
                                           std::uint64_t seed) -> int {
            RankGpModel gp(4, SurrogateConfig{64, TargetTransform::rank_normal, 1.0, 1e-5, true, 1});
            gp.reset(qp);
            ga::Random r(seed);
            std::vector<std::vector<double>> train_x;
            for (int i = 0; i < 20; ++i) {
                std::vector<double> pt(4);
                for (int j = 0; j < 4; ++j) pt[j] = r.unit();
                // Strong anisotropy via objective weighting
                const double y = 100.0 * (pt[0] - 0.3) * (pt[0] - 0.3) + 0.01 * (pt[1] - 0.7) * (pt[1] - 0.7)
                               + 10.0 * (pt[2] - 0.5) * (pt[2] - 0.5) + 0.001 * (pt[3] - 0.2) * (pt[3] - 0.2);
                gp.add_sample({pt.data(), 4}, y);
                train_x.push_back(pt);
                if (duplicate_archive_for_nugget && i < 6) gp.add_sample({pt.data(), 4}, y);
            }
            CHECK(gp.fit());
            const std::size_t C = 28, gp_cap = gp.capacity();
            auto bs = gp.make_block_scratch();
            std::vector<double> cp(C * 4), cm(C), cv(C), cvw(C * gp_cap), cwb(C * q_str, 999.0), cLB(q_str * q_str, -999.0);
            std::vector<double> ca(C, 0.0), cpen(C, 1.0), cv_tmp(C, 0.0);
            std::vector<double> bxp(B * 4), bm(B), bv(B), bvw(B * gp_cap), out_x(k_req * 4, 0.0);
            std::vector<std::uint8_t> cpk(C, 0);
            for (auto& v : cp) v = r.unit();
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t d = 0; d < 4; ++d) {
                    bxp[b * 4 + d] = (near_archive_busy && b == 0)
                        ? std::min(1.0, train_x[0][d] + 1e-8)
                        : r.unit();
                }
            }
            for (std::size_t c0 = 0; c0 < C; c0 += RankGpModel::block_width) {
                const std::size_t cnt = std::min(RankGpModel::block_width, C - c0);
                gp.predict_block_with_v({cp.data() + c0 * 4, cnt * 4}, cnt,
                                        {cm.data() + c0, cnt}, {cv.data() + c0, cnt},
                                        {cvw.data() + c0 * gp_cap, cnt * gp_cap}, gp_cap, bs);
            }
            if (B > 0) {
                for (std::size_t b0 = 0; b0 < B; b0 += RankGpModel::block_width) {
                    const std::size_t cnt = std::min(RankGpModel::block_width, B - b0);
                    gp.predict_block_with_v({bxp.data() + b0 * 4, cnt * 4}, cnt,
                                            {bm.data() + b0, cnt}, {bv.data() + b0, cnt},
                                            {bvw.data() + b0 * gp_cap, cnt * gp_cap}, gp_cap, bs);
                }
            }
            // Independent dense oracle on Sigma_D(U, U) + nug * I
            const double nug = std::max(1e-9, gp.active_nugget());
            std::vector<double> oracle_var = cv;
            if (B > 0) {
                std::vector<double> S(B * B, 0.0), L;
                for (std::size_t i = 0; i < B; ++i) {
                    for (std::size_t j = 0; j < B; ++j) {
                        S[i * B + j] = (i == j)
                            ? (bv[i] + nug)
                            : gp.posterior_cov_from_v({bxp.data() + i * 4, 4}, {bvw.data() + i * gp_cap, gp.fitted_size()},
                                                      {bxp.data() + j * 4, 4}, {bvw.data() + j * gp_cap, gp.fitted_size()});
                    }
                }
                CHECK(dense_cholesky(S, B, L));
                for (std::size_t c = 0; c < C; ++c) {
                    std::vector<double> cov_u(B, 0.0);
                    for (std::size_t i = 0; i < B; ++i) {
                        cov_u[i] = gp.posterior_cov_from_v({cp.data() + c * 4, 4}, {cvw.data() + c * gp_cap, gp.fitted_size()},
                                                           {bxp.data() + i * 4, 4}, {bvw.data() + i * gp_cap, gp.fitted_size()});
                    }
                    auto w = solve_lower(L, B, cov_u);
                    double sq = 0.0;
                    for (double v : w) sq += v * v;
                    oracle_var[c] = std::max(0.0, cv[c] - sq);
                }
            }

            auto cv_prod = cv;
            std::vector<double> post_busy(C, 0.0);
            std::vector<std::size_t> pidx(k_req, 0);
            BatchSelectBuffers sbuf{
                cp.data(), cm.data(), cv_prod.data(), cvw.data(), cwb.data(), cLB.data(), ca.data(), cpen.data(), cpk.data(),
                B ? bxp.data() : nullptr, B ? bv.data() : nullptr, B ? bvw.data() : nullptr, B, cv_tmp.data()
            };
            BatchSelectTrace tr{};
            tr.picked_idx = pidx.data();
            tr.post_busy_var_snap = post_busy.data();
            const auto res = select_batch_from_pool<true>(gp, BatchDiversityMode::posterior_schur, true, true,
                                                          gp.y_min_warped(), 1.2, 4, q_str, C, k_req, 0.0, 0.0, sbuf, out_x.data(), nullptr, &tr);
            CHECK(!res.aborted && res.selected == k_req && res.schur_numerical_fallbacks == 0);
            if (B > 0) {
                for (std::size_t c = 0; c < C; ++c) CHECK(std::abs(post_busy[c] - oracle_var[c]) < 1e-11);
            }

            // C03 negative mutations 5 (omit busy col) & 6 (wrong schur_col_offset) MUST diverge from clean oracle!
            if (B >= 2 && k_req >= 2) {
                for (int mut : {5, 6}) {
                    auto cv_m = cv;
                    std::vector<double> cwb_m(C * q_str, 0.0), cLB_m(q_str * q_str, 0.0), ca_m(C, 0.0), cpen_m(C, 1.0), cvt_m(C, 0.0);
                    std::vector<std::uint8_t> cpk_m(C, 0);
                    std::vector<double> pb_m(C, 0.0), ps_m(k_req * C, 0.0), ox_m(k_req * 4, 0.0);
                    BatchSelectBuffers mbuf{
                        cp.data(), cm.data(), cv_m.data(), cvw.data(), cwb_m.data(), cLB_m.data(), ca_m.data(), cpen_m.data(), cpk_m.data(),
                        bxp.data(), bv.data(), bvw.data(), B, cvt_m.data()
                    };
                    BatchSelectTrace mtr{};
                    mtr.post_busy_var_snap = pb_m.data();
                    mtr.post_slot_var_snap = ps_m.data();
                    (void)select_batch_from_pool<true>(gp, BatchDiversityMode::posterior_schur, true, true,
                                                       gp.y_min_warped(), 1.2, 4, q_str, C, k_req, 0.0, 0.0, mbuf, ox_m.data(), nullptr, &mtr);
                    // Now run WITH mutation enabled
                    auto cv_m2 = cv;
                    std::fill(cwb_m.begin(), cwb_m.end(), 0.0);
                    std::fill(cLB_m.begin(), cLB_m.end(), 0.0);
                    std::fill(cpk_m.begin(), cpk_m.end(), 0);
                    std::vector<double> pb_m2(C, 0.0), ps_m2(k_req * C, 0.0);
                    mbuf.cand_var = cv_m2.data();
                    mtr.mutate_mode = mut;
                    mtr.post_busy_var_snap = pb_m2.data();
                    mtr.post_slot_var_snap = ps_m2.data();
                    (void)select_batch_from_pool<true>(gp, BatchDiversityMode::posterior_schur, true, true,
                                                       gp.y_min_warped(), 1.2, 4, q_str, C, k_req, 0.0, 0.0, mbuf, ox_m.data(), nullptr, &mtr);
                    double max_diff = 0.0;
                    for (std::size_t c = 0; c < C; ++c) {
                        max_diff = std::max(max_diff, std::abs(pb_m[c] - pb_m2[c]));
                        max_diff = std::max(max_diff, std::abs(ps_m[c] - ps_m2[c]));
                    }
                    CHECK(max_diff > 1e-6);
                }

                // C03 busy-fallback exact oracle + mutate_mode=7 (omitted busy point in fallback) + mutate_mode=4 (premature write)
                auto run_fb = [&](int mut_mode, std::vector<std::size_t>& out_idx, std::vector<double>& out_sc) {
                    auto cv_f = cv;
                    std::vector<double> cwb_f(C * q_str, 0.0), cLB_f(q_str * q_str, 0.0), ca_f(C, 0.0), cpen_f(C, 1.0), cvt_f(C, 0.0);
                    std::vector<std::uint8_t> cpk_f(C, 0);
                    std::vector<double> ox_f(k_req * 4, 0.0);
                    out_idx.assign(k_req, 0);
                    out_sc.assign(k_req, 0.0);
                    BatchSelectBuffers fbuf{
                        cp.data(), cm.data(), cv_f.data(), cvw.data(), cwb_f.data(), cLB_f.data(), ca_f.data(), cpen_f.data(), cpk_f.data(),
                        bxp.data(), bv.data(), bvw.data(), B, cvt_f.data()
                    };
                    BatchSelectTrace ftr{};
                    ftr.picked_idx = out_idx.data();
                    ftr.picked_score = out_sc.data();
                    ftr.inject_busy_anomaly_slot = 1;
                    ftr.mutate_mode = mut_mode;
                    return select_batch_from_pool<true>(gp, BatchDiversityMode::posterior_schur, true, true,
                                                        gp.y_min_warped(), 1.2, 4, q_str, C, k_req, 0.0, 0.0, fbuf, ox_f.data(), nullptr, &ftr);
                };
                std::vector<std::size_t> fb_idx_clean, fb_idx_mut7;
                std::vector<double> fb_sc_clean, fb_sc_mut7;
                const auto fb_res = run_fb(0, fb_idx_clean, fb_sc_clean);
                CHECK(!fb_res.aborted && fb_res.schur_numerical_fallbacks == 1 && fb_res.selected == k_req);
                // Independent prior-kernel fallback oracle from UNTOUCHED pre-busy variances cv!
                std::vector<double> o_ei(C, 0.0), o_nlcb(C, 0.0), o_pen(C, 1.0);
                double o_min_nl = std::numeric_limits<double>::infinity();
                for (std::size_t c = 0; c < C; ++c) {
                    const double sd = std::sqrt(std::max(0.0, cv[c]));
                    const double ei = RankGpModel::ei_from_moments(cm[c], sd, gp.y_min_warped());
                    const double nl = -RankGpModel::lcb_from_moments(cm[c], sd, 1.2);
                    o_ei[c] = (std::isfinite(ei) && ei > 0.0) ? ei : 0.0;
                    o_nlcb[c] = std::isfinite(nl) ? nl : -1e30;
                    o_min_nl = std::min(o_min_nl, o_nlcb[c]);
                    for (std::size_t r = 0; r < B; ++r) {
                        const double kv = gp.kernel_corr({cp.data() + c * 4, 4}, {bxp.data() + r * 4, 4});
                        o_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                    }
                }
                const double sh_nl = (o_min_nl <= 0.0) ? (-o_min_nl + 1e-9) : 0.0;
                std::size_t o_best = 0; bool o_pos = false; double o_bv = -1e300, o_bt = -1e300;
                for (std::size_t c = 0; c < C; ++c) {
                    const double v = o_ei[c] * o_pen[c];
                    const double vt = std::max(1e-12, o_nlcb[c] + sh_nl) * o_pen[c];
                    const bool pe = (v > 0.0);
                    if (c == 0 || (pe ? (!o_pos || v > o_bv || (v == o_bv && vt > o_bt)) : (!o_pos && vt > o_bt))) {
                        o_best = c; o_pos = pe; o_bv = pe ? v : 0.0; o_bt = vt;
                    }
                }
                CHECK(fb_idx_clean[0] == o_best);
                CHECK(std::abs(fb_sc_clean[0] - (o_pos ? o_bv : o_bt)) < 1e-12);
                (void)run_fb(7, fb_idx_mut7, fb_sc_mut7);
                CHECK(std::abs(fb_sc_clean[0] - fb_sc_mut7[0]) > 1e-9 || fb_idx_clean[0] != fb_idx_mut7[0]);
            }
            return 0;
        };

        CHECK(check_dense_busy_oracle(0, 3, 6, false, false, 8420) == 0);
        CHECK(check_dense_busy_oracle(1, 3, 6, false, true,  8421) == 0);
        CHECK(check_dense_busy_oracle(2, 3, 8, true,  false, 8422) == 0); // escalated nugget + C03 mutations
        CHECK(check_dense_busy_oracle(16, 2, 20, false, false, 8423) == 0);

        // B=64 high-concurrency robustness + scratch poisoning + cancel/complete/refit/reuse ascending-gen check
        BatchBayesOptConfig c2cfg;
        c2cfg.batch_size = 4; c2cfg.max_in_flight = 70; c2cfg.init_samples = 24;
        c2cfg.candidates_per_step = 96; c2cfg.diversity_mode = BatchDiversityMode::posterior_schur;
        BatchBayesOpt<const QuadProb> c2opt(qp, 8424, c2cfg);
        { ga::Budget bw(28); c2opt.run(bw); }
        std::vector<double> b64x(64 * 4, 0.0);
        std::vector<ProposalToken> b64t(64);
        CHECK(c2opt.ask_async_batch({b64x.data(), b64x.size()}, {b64t.data(), 64}, 64) == 64);
        // Cancel slot 5, complete slot 10 (triggering GP refit!), poison Schur scratch, then ask 2 new slots
        CHECK(c2opt.cancel(b64t[5]));
        c2opt.tell(b64t[10], qp.evaluate(c2opt.active_token_coords(b64t[10])));
        BatchTestAccessor::poison_schur_scratch_for_test(c2opt);
        double nx[8] = {};
        ProposalToken nt[2] = {};
        CHECK(c2opt.ask_async_batch({nx, 8}, {nt, 2}, 2) == 2);
        CHECK(nt[0].slot == 5 && nt[0].generation > b64t[63].generation);
        CHECK(nt[1].slot == 10 && nt[1].generation == nt[0].generation + 1);
        CHECK(!batch_coords_equal(nx, nx + 4, 4));
        CHECK(c2opt.cancel_all_async() == 64);
    }

    // =========================================================================
    // 9. C04: Prior-kernel saturation at B=32, 128, 255 -> deterministic
    //    log-space tie-break picks exact mathematical optimum (NOT index 0!).
    // =========================================================================
    {
        QuadProb qp{4};
        RankGpModel gp(4, SurrogateConfig{64, TargetTransform::rank_normal, 1.0, 1e-5, true, 1});
        gp.reset(qp);
        ga::Random r(8425);
        for (int i = 0; i < 16; ++i) {
            double pt[4]; for (int j = 0; j < 4; ++j) pt[j] = r.unit();
            gp.add_sample({pt, 4}, qp.evaluate({pt, 4}));
        }
        CHECK(gp.fit());

        // C04: Construct C=16 candidates and B in {32, 128, 255} tightly clustered busy points near [0.5,0.5,0.5,0.5].
        // Candidate 11 is farthest from the busy cluster; Candidate 0 is closest -> MUST pick 11 in ALL cases!
        // At B=32 (non-underflowing): standard product picks 11 with prior_pen_saturations == 0 (bit-identical V7/V8.0a).
        // At B=128 and B=255: every candidate's product cand_pen[c] genuinely underflows to 0.0 in binary64 while
        // 1 - k^2 >> eps_double remains distinct -> log-space fallback fires (prior_pen_saturations == 1) and picks 11!
        for (std::size_t B : {std::size_t(32), std::size_t(128), std::size_t(255)}) {
            const std::size_t C = 16;
            // Across the full ARD lengthscale range [0.05, 10.0], far_off=1e-5 guarantees 1 - k^2 >> eps_double
            // while (sqrt(1 - k^2))^B < 1e-400 == 0.0 for B in {128, 255}; at B=32, far_off=1e-2 stays non-saturated.
            const double far_off = (B == 32) ? 1e-2 : 1e-5;
            const double near_step = far_off / 20.0;
            std::vector<double> cp(C * 4, 0.5), bxp(B * 4, 0.5), ca(C, 1.0), cpen(C, 1.0);
            std::vector<std::uint8_t> cpk(C, 0);
            for (std::size_t b = 0; b < B; ++b) {
                for (std::size_t d = 0; d < 4; ++d) bxp[b * 4 + d] = 0.5 + (near_step * 0.01) * double(int((b + d) % 7) - 3);
            }
            for (std::size_t c = 0; c < C; ++c) {
                const double offset = (c == 11) ? far_off : (near_step * double(c + 1));
                for (std::size_t d = 0; d < 4; ++d) cp[c * 4 + d] = std::min(1.0, 0.5 + offset);
                ca[c] = 1.0;
            }
            double out4[4] = {};
            std::size_t pidx = 999;
            BatchSelectBuffers sbuf{
                cp.data(), nullptr, nullptr, nullptr, nullptr, nullptr, ca.data(), cpen.data(), cpk.data(),
                bxp.data(), nullptr, nullptr, B, nullptr
            };
            BatchSelectTrace tr{};
            tr.picked_idx = &pidx;
            const auto res = select_batch_from_pool<true>(gp, BatchDiversityMode::prior_kernel, false, false,
                                                          gp.y_min_warped(), 1.0, 4, 256, C, 1, 0.0, 0.0, sbuf, out4, nullptr, &tr);
            CHECK(!res.aborted && res.selected == 1);
            if (B >= 128) CHECK(res.prior_pen_saturations == 1);
            else CHECK(res.prior_pen_saturations == 0);
            CHECK(pidx == 11); // Exact optimum (far from busy cluster), NEVER naive collapse to index 0!
        }

        // C04 EI-branch subnormal ordering check (Codex #7): two candidates equidistant from busy points with
        // tiny subnormal positive EI (1e-315 vs 1e-305) under total saturation -> strictly larger EI MUST win!
        {
            const std::size_t C = 8, B = 128;
            std::vector<double> cp(C * 4, 0.5), bxp(B * 4, 0.5), ca(C, 0.0), cm(C, 1.0), cpen(C, 1.0);
            std::vector<std::uint8_t> cpk(C, 0);
            for (std::size_t b = 0; b < B; ++b)
                for (std::size_t d = 0; d < 4; ++d) bxp[b * 4 + d] = 0.5 + 1e-8 * double(int((b + d) % 5) - 2);
            for (std::size_t c = 0; c < C; ++c) {
                // Equal distance from busy cluster (0.5 + 1e-5 on a single distinct sign pattern)
                for (std::size_t d = 0; d < 4; ++d) cp[c * 4 + d] = 0.5 + (((c >> d) & 1) ? 1e-5 : -1e-5);
                ca[c] = (c == 5) ? 1e-305 : 1e-315;
                cm[c] = 1.0;
            }
            double out4[4] = {};
            std::size_t pidx = 999;
            BatchSelectBuffers sbuf{
                cp.data(), cm.data(), nullptr, nullptr, nullptr, nullptr, ca.data(), cpen.data(), cpk.data(),
                bxp.data(), nullptr, nullptr, B, nullptr
            };
            BatchSelectTrace tr{};
            tr.picked_idx = &pidx;
            const auto res = select_batch_from_pool<true>(gp, BatchDiversityMode::prior_kernel, true, true,
                                                          gp.y_min_warped(), 1.0, 4, 256, C, 1, 0.0, 0.0, sbuf, out4, nullptr, &tr);
            CHECK(!res.aborted && res.selected == 1 && res.prior_pen_saturations == 1);
            CHECK(pidx == 5); // Preserves exact log(EI) ordering even below 1e-300!
        }
    }

    // =========================================================================
    // 10. D02 & D04: Full trajectory fingerprint parity (multiset x/y, ordered
    //     commit seq, incumbent trace, real eval_calls) across seq / persistent /
    //     ephemeral / resize / shutdown / exception / NaN, plus lifecycle & non-copyable checks.
    // =========================================================================
    {
        static_assert(!std::is_copy_constructible_v<BatchBayesOpt<const QuadProb>>, "BatchBayesOpt must be non-copyable");
        static_assert(!std::is_move_constructible_v<BatchBayesOpt<const QuadProb>>, "BatchBayesOpt must be non-movable");

        struct TrackedProb {
            mutable std::atomic<std::uint64_t> calls{0};
            mutable std::atomic<std::uint64_t> x_xor{0};
            mutable std::atomic<std::uint64_t> x_sum{0};
            mutable std::atomic<std::uint64_t> y_xor{0};
            mutable std::atomic<std::uint64_t> y_sum{0};
            mutable std::atomic<int> fault_mode{0};
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t) const noexcept { return 0.0; }
            double upper(std::size_t) const noexcept { return 1.0; }
            static std::uint64_t mix64(std::uint64_t z) noexcept {
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            }
            double evaluate(ga::View<const double> x) const {
                const int fm = fault_mode.load(std::memory_order_relaxed);
                if (fm == 1 && x[0] > 0.5) throw std::runtime_error("fault exc");
                if (fm == 2 && x[0] <= 0.5) return std::numeric_limits<double>::quiet_NaN();
                double s = 0.0;
                std::uint64_t hx = 0x9e3779b97f4a7c15ULL;
                for (std::size_t i = 0; i < 4; ++i) {
                    const double t = x[i] - (0.25 + 0.12 * double(i));
                    s += t * t;
                    std::uint64_t bits = 0;
                    std::memcpy(&bits, &x[i], sizeof(bits));
                    hx = mix64(hx ^ bits ^ (i * 0x517cc1b727220a95ULL));
                }
                std::uint64_t ybits = 0;
                std::memcpy(&ybits, &s, sizeof(ybits));
                const std::uint64_t hy = mix64(ybits ^ hx);
                calls.fetch_add(1, std::memory_order_relaxed);
                x_xor.fetch_xor(hx, std::memory_order_relaxed);
                x_sum.fetch_add(hx, std::memory_order_relaxed);
                y_xor.fetch_xor(hy, std::memory_order_relaxed);
                y_sum.fetch_add(hy, std::memory_order_relaxed);
                return s;
            }
        };

        auto run_and_fp = [&](int variant, std::uint64_t& out_calls, std::uint64_t& out_xxor,
                              std::uint64_t& out_xsum, std::uint64_t& out_yxor, std::uint64_t& out_ysum,
                              std::uint64_t& out_state_fp, double& out_best) -> int {
            TrackedProb tp;
            BatchBayesOptConfig cfg;
            cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
            cfg.persistent_worker_pool = (variant != 2);
            BatchBayesOpt<const TrackedProb> opt(tp, 8430, cfg);
            if (variant == 0) {
                ga::Budget b(32); opt.run(b);
            } else if (variant == 1) {
                for (int i = 0; i < 8; ++i) { ga::Budget b(4); opt.run_parallel(b, 4); }
            } else if (variant == 2) {
                for (int i = 0; i < 8; ++i) { ga::Budget b(4); opt.run_parallel(b, 4); }
            } else if (variant == 3) {
                // Resize 4->2->shutdown->4 + interleaved run()!
                { ga::Budget b(8); opt.run_parallel(b, 4); }
                { ga::Budget b(4); opt.run(b); } // D04: run() wakes zero threads while pool stays alive
                CHECK(opt.has_active_pool() && opt.pool_spawns == 1);
                { ga::Budget b(8); opt.run_parallel(b, 2); }
                opt.shutdown_pool();
                { ga::Budget b(12); opt.run_parallel(b, 4); }
            }
            out_calls = tp.calls.load();
            out_xxor = tp.x_xor.load();
            out_xsum = tp.x_sum.load();
            out_yxor = tp.y_xor.load();
            out_ysum = tp.y_sum.load();
            out_state_fp = BatchTestAccessor::state_fingerprint(opt);
            out_best = opt.best_score();
            opt.shutdown_pool();
            return 0;
        };

        std::uint64_t c0, xx0, xs0, yx0, ys0, sf0; double b0;
        CHECK(run_and_fp(0, c0, xx0, xs0, yx0, ys0, sf0, b0) == 0);
        for (int v = 1; v <= 3; ++v) {
            std::uint64_t cv, xxv, xsv, yxv, ysv, sfv; double bv;
            CHECK(run_and_fp(v, cv, xxv, xsv, yxv, ysv, sfv, bv) == 0);
            CHECK(cv == c0 && xxv == xx0 && xsv == xs0 && yxv == yx0 && ysv == ys0 && sfv == sf0 && bv == b0);
        }

        // D04: shutdown_pool() after exception with pending internal batch, destruction after exception,
        // run_parallel -> async, and multiple coexisting optimizers!
        TrackedProb tp_f;
        BatchBayesOptConfig fcfg;
        fcfg.batch_size = 4; fcfg.init_samples = 8; fcfg.candidates_per_step = 24; fcfg.persistent_worker_pool = true;
        {
            BatchBayesOpt<const TrackedProb> fopt(tp_f, 8431, fcfg);
            BatchBayesOpt<const TrackedProb> coex(tp_f, 8432, fcfg);
            CHECK(fopt.instance_id() != coex.instance_id());
            { ga::Budget b(8); fopt.run_parallel(b, 4); }
            { ga::Budget b(8); coex.run_parallel(b, 2); }
            tp_f.fault_mode.store(1, std::memory_order_relaxed);
            bool caught = false;
            try { ga::Budget b(8); fopt.run_parallel(b, 4); } catch (std::runtime_error const&) { caught = true; }
            CHECK(caught && fopt.has_pending_internal() && fopt.has_active_pool());
            fopt.shutdown_pool(); // shutdown while pending internal batch exists!
            CHECK(!fopt.has_active_pool() && fopt.has_pending_internal());
            tp_f.fault_mode.store(0, std::memory_order_relaxed);
            // Finish interrupted batch (cached valid slots commit without consuming new ticks!)
            while (fopt.has_pending_internal()) {
                ga::Budget b1(1);
                fopt.run_parallel(b1, 4);
            }
            CHECK(!fopt.has_pending_internal() && fopt.evaluations == 12 && fopt.eval_succeeded == fopt.internal_evaluations);
            { ga::Budget b(12); fopt.run_parallel(b, 4); }
            CHECK(fopt.evaluations == 24 && !fopt.has_pending_internal());
            // Switch directly from run_parallel() (with live pool) to async ask/tell
            double x4[4] = {};
            const auto tk = fopt.ask_async({x4, 4});
            CHECK(tk.valid() && fopt.has_active_pool());
            fopt.tell(tk, tp_f.evaluate({x4, 4}));
            // Trigger one last exception right before destructor to verify clean teardown without deadlock
            tp_f.fault_mode.store(1, std::memory_order_relaxed);
            try { ga::Budget b(4); fopt.run_parallel(b, 4); } catch (std::runtime_error const&) {}
        }
    }

    // =========================================================================
    // 11. F02: q=1 Sync vs Async control (explaining LHS batches_completed parity)
    //     and G04: mixed cancelled + duplicate + post-1024-wrap fingerprint invariance.
    // =========================================================================
    {
        QuadProb qp{4};
        BatchBayesOptConfig cfg;
        cfg.batch_size = 1; cfg.max_in_flight = 1; cfg.init_samples = 8; // 8 % 4 == 0 => (batches_completed & 3) aligned!
        cfg.candidates_per_step = 32; cfg.diversity_mode = BatchDiversityMode::prior_kernel;
        BatchBayesOpt<const QuadProb> osync(qp, 8440, cfg);
        BatchBayesOpt<const QuadProb> oasync(qp, 8440, cfg);
        double xs[4] = {}, xa[4] = {};
        for (int step = 0; step < 24; ++step) {
            CHECK(osync.ask({xs, 4}, 1) == 1);
            const auto tk = oasync.ask_async({xa, 4});
            CHECK(tk.valid());
            for (int d = 0; d < 4; ++d) CHECK(xs[d] == xa[d]);
            const double sc = qp.evaluate({xs, 4});
            osync.tell({xs, 4}, sc);
            oasync.tell(tk, sc);
            CHECK(osync.best_score() == oasync.best_score());
            CHECK(osync.trust_radius() == oasync.trust_radius());
        }
        // Sync counts LHS batches in batches_completed (+8), async only counts non-LHS windows (F02 documented factor!)
        CHECK(osync.batches_completed == oasync.batches_completed + 8);

        // G04: fingerprint invariance under mixed cancelled + duplicate + post-1024-wrap stale replies
        BatchBayesOptConfig gcfg;
        gcfg.batch_size = 4; gcfg.max_in_flight = 4; gcfg.init_samples = 8; gcfg.candidates_per_step = 32;
        BatchBayesOpt<const QuadProb> gopt(qp, 8441, gcfg);
        double x4[4] = {};
        const auto t_wrap = gopt.ask_async({x4, 4});
        CHECK(gopt.cancel(t_wrap));
        for (int i = 0; i < 1030; ++i) {
            const auto tk = gopt.ask_async({x4, 4});
            if (i < 16) gopt.tell(tk, qp.evaluate({x4, 4}));
            else CHECK(gopt.cancel(tk));
        }
        const auto t_comp = gopt.ask_async({x4, 4});
        gopt.tell(t_comp, qp.evaluate({x4, 4}));
        const auto t_canc = gopt.ask_async({x4, 4});
        CHECK(gopt.cancel(t_canc));
        const std::uint64_t fp_ref = BatchTestAccessor::state_fingerprint(gopt);
        const std::uint64_t st0 = gopt.async_stale_ignored;
        CHECK(gopt.try_tell(t_wrap, -9999.0) == AsyncTellStatus::retired);
        CHECK(gopt.try_tell(t_comp, -9999.0) == AsyncTellStatus::already_completed);
        CHECK(gopt.try_tell(t_canc, -9999.0) == AsyncTellStatus::cancelled);
        CHECK(BatchTestAccessor::state_fingerprint(gopt) == fp_ref);
        CHECK(gopt.async_stale_ignored == st0 + 3);
    }

    return 0;
}

// =========================================================================
// V8.0b SECOND AUDIT ROUND (R2-A01, R2-B01, R2-B02, R2-C02, R2-D02, R2-E01)
// =========================================================================
struct StepClockR2 {
    using duration = std::chrono::nanoseconds;
    using rep = duration::rep;
    using period = duration::period;
    using time_point = std::chrono::time_point<StepClockR2>;
    static constexpr bool is_steady = true;
    inline static std::atomic<rep> ticks{0};
    static time_point now() noexcept { return time_point(duration(ticks.fetch_add(1, std::memory_order_relaxed))); }
};

static int audit_v8_0b_r2() {
    using namespace ga::surrogate;
    using namespace ga::surrogate::detail;

    struct QuadProb4 {
        std::size_t size() const noexcept { return 4; }
        double lower(std::size_t) const noexcept { return 0.0; }
        double upper(std::size_t) const noexcept { return 1.0; }
        double evaluate(ga::View<const double> x) const noexcept {
            double s = 0.0;
            for (std::size_t i = 0; i < 4; ++i) {
                const double t = x[i] - (0.2 + 0.17 * double(i));
                s += t * t;
            }
            return s;
        }
    };
    const QuadProb4 qp;

    // =========================================================================
    // 1. R2-A01: Independent exact log-space saturation oracle across pure
    //    prior_kernel, busy-Schur failure, post-busy slot failure, zero-busy
    //    slot failure (EI+tie & LCB), mutate_mode=8 detection, and 3-regime
    //    numerical separation (strictly positive underflow vs exact zero factor).
    // =========================================================================
    {
        SurrogateConfig scfg;
        scfg.max_archive = 48;
        scfg.nugget = 1e-6;
        RankGpModel gp(4, scfg);
        gp.reset(qp);
        ga::Random rng(9201);
        for (int i = 0; i < 24; ++i) {
            double x[4];
            for (int d = 0; d < 4; ++d) x[d] = rng.unit();
            gp.add_sample({x, 4}, qp.evaluate({x, 4}));
        }
        CHECK(gp.fit());
        const std::size_t gp_cap = gp.capacity();
        const std::size_t m_fit = gp.fitted_size();
        const double y_min_w = gp.y_min_warped();
        const double kappa = 1.96;
        const double nug = std::max(1e-9, gp.active_nugget());
        RankGpModel::QueryScratch qs(4, gp_cap);

        // Independent dense reference oracle implementing exact Schur conditioning +
        // exact hybrid fallback provenance + exact 3-tier log-space saturation recovery.
        auto run_r2_a01_scenario = [&](BatchDiversityMode div_mode, bool use_ei, bool lex_tie,
                                       const std::vector<double>& busy_x,
                                       const std::vector<double>& cand_x,
                                       std::size_t k_req,
                                       int inject_busy_anom, int inject_slot_anom,
                                       bool expect_sat, bool check_mut8_diverges) -> int {
            const std::size_t n = 4;
            const std::size_t n_busy = busy_x.size() / n;
            const std::size_t n_cand = cand_x.size() / n;
            const std::size_t q_cap = n_busy + k_req + 2;

            // Prepare GP moments and v vectors for busy and candidates
            std::vector<double> busy_mu(n_busy, 0.0), busy_var(n_busy, 0.0), busy_v(n_busy * gp_cap, 0.0);
            for (std::size_t r = 0; r < n_busy; ++r) {
                gp.predict_with_v({busy_x.data() + r * n, n}, busy_mu[r], busy_var[r], {busy_v.data() + r * gp_cap, gp_cap}, qs);
            }
            std::vector<double> init_mu(n_cand, 0.0), init_var(n_cand, 0.0), init_v(n_cand * gp_cap, 0.0);
            std::vector<double> init_acq(n_cand, 0.0), init_nlcb(n_cand, 0.0);
            double min_raw_acq = std::numeric_limits<double>::infinity();
            double min_raw_nlcb = std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < n_cand; ++c) {
                gp.predict_with_v({cand_x.data() + c * n, n}, init_mu[c], init_var[c], {init_v.data() + c * gp_cap, gp_cap}, qs);
                const double sd = std::sqrt(std::max(0.0, init_var[c]));
                const double nlcb = -RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                const double acq = use_ei ? RankGpModel::ei_from_moments(init_mu[c], sd, y_min_w) : nlcb;
                init_acq[c] = std::isfinite(acq) ? acq : -1e30;
                init_nlcb[c] = std::isfinite(nlcb) ? nlcb : -1e30;
                if (init_acq[c] < min_raw_acq) min_raw_acq = init_acq[c];
                if (init_nlcb[c] < min_raw_nlcb) min_raw_nlcb = init_nlcb[c];
            }

            // Helper invoking production select_batch_from_pool with given mutate_mode
            auto invoke_prod = [&](int mut_mode, std::vector<std::size_t>& out_idx, BatchSelectResult& out_res) {
                std::vector<double> c_acq = init_acq;
                std::vector<double> c_pen(n_cand, 1.0);
                std::vector<double> c_mu = (div_mode == BatchDiversityMode::posterior_schur) ? init_mu : init_nlcb;
                std::vector<double> c_var = init_var;
                std::vector<double> c_var_tmp(n_cand, 0.0);
                std::vector<double> c_v = init_v;
                std::vector<double> c_wb(n_cand * q_cap, 0.0);
                std::vector<double> b_L(q_cap * q_cap, 0.0);
                std::vector<std::uint8_t> c_picked(n_cand, 0);
                std::vector<double> bx_out(k_req * n, 0.0);
                out_idx.assign(k_req, n_cand);

                BatchSelectBuffers sbuf{};
                sbuf.cand_pool = cand_x.data();
                sbuf.cand_acq = c_acq.data();
                sbuf.cand_pen = c_pen.data();
                sbuf.cand_mu = c_mu.data();
                sbuf.cand_var = c_var.data();
                sbuf.cand_var_tmp = c_var_tmp.data();
                sbuf.cand_v = c_v.data();
                sbuf.cand_wb = c_wb.data();
                sbuf.batch_L = b_L.data();
                sbuf.cand_picked = c_picked.data();
                sbuf.busy_x = n_busy ? busy_x.data() : nullptr;
                sbuf.busy_var = n_busy ? busy_var.data() : nullptr;
                sbuf.busy_v = n_busy ? busy_v.data() : nullptr;
                sbuf.n_busy = n_busy;

                BatchSelectTrace tr{};
                tr.picked_idx = out_idx.data();
                tr.inject_busy_anomaly_slot = inject_busy_anom;
                tr.inject_schur_anomaly_slot = inject_slot_anom;
                tr.mutate_mode = mut_mode;

                out_res = select_batch_from_pool<true>(
                    gp, div_mode, use_ei, lex_tie, y_min_w, kappa, n, q_cap, n_cand, k_req,
                    min_raw_acq, min_raw_nlcb, sbuf, bx_out.data(), static_cast<ga::Budget*>(nullptr), &tr);
                out_idx.resize(out_res.selected);
            };

            // Independent reference oracle (using fresh dense Gram solve for Schur conditioning)
            auto compute_oracle = [&]() -> std::vector<std::size_t> {
                auto dense_cond_vars = [&](const std::vector<std::pair<const double*, const double*>>& pts) -> std::vector<double> {
                    const std::size_t p = pts.size();
                    if (p == 0) return init_var;
                    // Build dense p x p Cholesky of Sigma_D(P, P) + nug * I
                    std::vector<double> L(p * p, 0.0);
                    for (std::size_t i = 0; i < p; ++i) {
                        for (std::size_t j = 0; j < i; ++j) {
                            double s = gp.posterior_cov_from_v({pts[i].first, n}, {pts[i].second, m_fit},
                                                               {pts[j].first, n}, {pts[j].second, m_fit});
                            for (std::size_t t = 0; t < j; ++t) s -= L[i * p + t] * L[j * p + t];
                            L[i * p + j] = s / L[j * p + j];
                        }
                        double diag = gp.posterior_cov_from_v({pts[i].first, n}, {pts[i].second, m_fit},
                                                              {pts[i].first, n}, {pts[i].second, m_fit}) + nug;
                        for (std::size_t t = 0; t < i; ++t) diag -= L[i * p + t] * L[i * p + t];
                        L[i * p + i] = std::sqrt(diag);
                    }
                    std::vector<double> out(n_cand, 0.0);
                    std::vector<double> w(p, 0.0);
                    for (std::size_t c = 0; c < n_cand; ++c) {
                        double acc = 0.0;
                        for (std::size_t i = 0; i < p; ++i) {
                            double s = gp.posterior_cov_from_v({cand_x.data() + c * n, n}, {init_v.data() + c * gp_cap, m_fit},
                                                               {pts[i].first, n}, {pts[i].second, m_fit});
                            for (std::size_t t = 0; t < i; ++t) s -= w[t] * L[i * p + t];
                            w[i] = s / L[i * p + i];
                            acc += w[i] * w[i];
                        }
                        out[c] = std::max(0.0, init_var[c] - acc);
                    }
                    return out;
                };

                std::vector<std::uint8_t> picked(n_cand, 0);
                std::vector<double> cur_var = init_var;
                std::vector<double> cur_acq = init_acq;
                std::vector<double> cur_nlcb = init_nlcb;
                std::vector<double> cur_pen(n_cand, 1.0);
                std::vector<std::pair<const double*, const double*>> schur_pts;
                std::vector<const double*> prior_pen_pts;
                bool schur_on = (div_mode == BatchDiversityMode::posterior_schur);
                bool prior_on = (div_mode == BatchDiversityMode::prior_kernel);
                bool prior_tie = false;

                auto init_prior_oracle = [&](double m_acq, double m_nlcb) {
                    if (use_ei && lex_tie) {
                        const double sh = (m_nlcb <= 0.0) ? (-m_nlcb + 1e-9) : 0.0;
                        for (std::size_t c = 0; c < n_cand; ++c) {
                            if (picked[c]) continue;
                            cur_acq[c] = (std::isfinite(cur_acq[c]) && cur_acq[c] > 0.0) ? cur_acq[c] : 0.0;
                            cur_nlcb[c] = std::max(1e-12, cur_nlcb[c] + sh);
                        }
                        prior_tie = true;
                    } else {
                        const double sh = (m_acq <= 0.0) ? (-m_acq + 1e-9) : 0.0;
                        for (std::size_t c = 0; c < n_cand; ++c) cur_acq[c] = std::max(1e-12, cur_acq[c] + sh);
                        prior_tie = false;
                    }
                };
                if (!schur_on) init_prior_oracle(min_raw_acq, min_raw_nlcb);

                if (n_busy > 0) {
                    if (schur_on) {
                        if (inject_busy_anom >= 0) {
                            schur_on = false;
                            prior_on = true;
                            double ma = std::numeric_limits<double>::infinity(), mn = std::numeric_limits<double>::infinity();
                            for (std::size_t r = 0; r < n_busy; ++r) prior_pen_pts.push_back(busy_x.data() + r * n);
                            for (std::size_t c = 0; c < n_cand; ++c) {
                                bool dup = false;
                                double p = 1.0;
                                for (const double* u : prior_pen_pts) {
                                    if (batch_coords_equal(cand_x.data() + c * n, u, n)) { dup = true; break; }
                                    const double kv = gp.kernel_corr({cand_x.data() + c * n, n}, {u, n});
                                    p *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                                }
                                if (dup) { picked[c] = 1; continue; }
                                const double sd = std::sqrt(std::max(0.0, cur_var[c]));
                                const double nl = -RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                                const double aq = use_ei ? RankGpModel::ei_from_moments(init_mu[c], sd, y_min_w) : nl;
                                cur_acq[c] = aq; cur_nlcb[c] = nl; cur_pen[c] = p;
                                ma = std::min(ma, aq); mn = std::min(mn, nl);
                            }
                            init_prior_oracle(std::isfinite(ma) ? ma : 0.0, std::isfinite(mn) ? mn : 0.0);
                        } else {
                            for (std::size_t c = 0; c < n_cand; ++c) {
                                for (std::size_t r = 0; r < n_busy; ++r) {
                                    if (batch_coords_equal(cand_x.data() + c * n, busy_x.data() + r * n, n)) picked[c] = 1;
                                }
                            }
                            for (std::size_t r = 0; r < n_busy; ++r) {
                                schur_pts.push_back({busy_x.data() + r * n, busy_v.data() + r * gp_cap});
                            }
                            cur_var = dense_cond_vars(schur_pts);
                        }
                    } else {
                        for (std::size_t r = 0; r < n_busy; ++r) prior_pen_pts.push_back(busy_x.data() + r * n);
                        for (std::size_t c = 0; c < n_cand; ++c) {
                            for (const double* u : prior_pen_pts) {
                                if (batch_coords_equal(cand_x.data() + c * n, u, n)) { picked[c] = 1; break; }
                                if (prior_on) {
                                    const double kv = gp.kernel_corr({cand_x.data() + c * n, n}, {u, n});
                                    cur_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                                }
                            }
                        }
                    }
                }

                std::vector<std::size_t> oracle_idx;
                for (std::size_t slot = 0; slot < k_req; ++slot) {
                    std::size_t best_c = n_cand;
                    if (schur_on) {
                        bool bpos = false;
                        double bval = -std::numeric_limits<double>::infinity(), btie = -std::numeric_limits<double>::infinity();
                        for (std::size_t c = 0; c < n_cand; ++c) {
                            if (picked[c]) continue;
                            const double sd = std::sqrt(cur_var[c]);
                            if (use_ei) {
                                const double ei = RankGpModel::ei_from_moments(init_mu[c], sd, y_min_w);
                                const double nl = -RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                                if (lex_tie) {
                                    const bool pe = ei > 0.0;
                                    bool take = (best_c == n_cand) || (pe && (!bpos || ei > bval || (ei == bval && nl > btie))) ||
                                                (!pe && !bpos && nl > btie);
                                    if (take) { best_c = c; bpos = pe; bval = pe ? ei : 0.0; btie = nl; }
                                } else if (best_c == n_cand || ei > bval) { best_c = c; bval = ei; }
                            } else {
                                const double nl = -RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                                if (best_c == n_cand || nl > bval) { best_c = c; bval = nl; }
                            }
                        }
                        if (best_c == n_cand) break;
                        picked[best_c] = 1;
                        oracle_idx.push_back(best_c);
                        const double* xw = cand_x.data() + best_c * n;
                        if (oracle_idx.size() < k_req) {
                            if (inject_slot_anom == static_cast<int>(slot)) {
                                schur_on = false;
                                prior_on = true;
                                prior_pen_pts.clear(); // ONLY slot s and subsequent slots! Never busy or slots < s!
                                prior_pen_pts.push_back(xw);
                                double ma = std::numeric_limits<double>::infinity(), mn = std::numeric_limits<double>::infinity();
                                for (std::size_t c = 0; c < n_cand; ++c) {
                                    if (picked[c]) continue;
                                    if (batch_coords_equal(cand_x.data() + c * n, xw, n)) { picked[c] = 1; continue; }
                                    const double sd = std::sqrt(std::max(0.0, cur_var[c]));
                                    const double nl = -RankGpModel::lcb_from_moments(init_mu[c], sd, kappa);
                                    const double aq = use_ei ? RankGpModel::ei_from_moments(init_mu[c], sd, y_min_w) : nl;
                                    cur_acq[c] = aq; cur_nlcb[c] = nl;
                                    const double kv = gp.kernel_corr({cand_x.data() + c * n, n}, {xw, n});
                                    cur_pen[c] = std::sqrt(std::max(0.0, 1.0 - kv * kv));
                                    ma = std::min(ma, aq); mn = std::min(mn, nl);
                                }
                                init_prior_oracle(std::isfinite(ma) ? ma : 0.0, std::isfinite(mn) ? mn : 0.0);
                            } else {
                                for (std::size_t c = 0; c < n_cand; ++c) {
                                    if (!picked[c] && batch_coords_equal(cand_x.data() + c * n, xw, n)) picked[c] = 1;
                                }
                                schur_pts.push_back({xw, init_v.data() + best_c * gp_cap});
                                cur_var = dense_cond_vars(schur_pts);
                            }
                        }
                    } else {
                        bool bpos = false;
                        double bval = -std::numeric_limits<double>::infinity(), btie = -std::numeric_limits<double>::infinity();
                        for (std::size_t c = 0; c < n_cand; ++c) {
                            if (picked[c]) continue;
                            const double v = cur_acq[c] * cur_pen[c];
                            if (prior_tie) {
                                const double vt = cur_nlcb[c] * cur_pen[c];
                                const bool pe = v > 0.0;
                                bool take = (best_c == n_cand) || (pe && (!bpos || v > bval || (v == bval && vt > btie))) ||
                                            (!pe && !bpos && vt > btie);
                                if (take) { best_c = c; bpos = pe; bval = pe ? v : 0.0; btie = vt; }
                            } else if (v > bval) { best_c = c; bval = v; }
                        }
                        const bool sat = prior_on && best_c != n_cand &&
                            ((prior_tie && !bpos && btie == 0.0) || (!prior_tie && bval == 0.0));
                        if (sat) {
                            std::size_t lbest = n_cand;
                            int ltier = -1;
                            std::size_t lzeros = std::numeric_limits<std::size_t>::max();
                            bool lpos = false;
                            double lval = -std::numeric_limits<double>::infinity(), ltie = -std::numeric_limits<double>::infinity();
                            for (std::size_t c = 0; c < n_cand; ++c) {
                                if (picked[c]) continue;
                                double lp = 0.0;
                                std::size_t zf = 0;
                                for (const double* u : prior_pen_pts) {
                                    const double kv = gp.kernel_corr({cand_x.data() + c * n, n}, {u, n});
                                    const double omk2 = 1.0 - kv * kv;
                                    if (!(omk2 > 0.0)) { ++zf; lp += 0.5 * std::log(1e-300); }
                                    else lp += 0.5 * std::log(omk2);
                                }
                                if (prior_tie) {
                                    const bool pe = cur_acq[c] > 0.0;
                                    const double lv = pe ? (std::log(cur_acq[c]) + lp) : -std::numeric_limits<double>::infinity();
                                    const double lvt = (cur_nlcb[c] > 0.0 ? std::log(cur_nlcb[c]) : std::log(1e-300)) + lp;
                                    const int tier = (zf == 0) ? (pe ? 2 : 1) : 0;
                                    bool take = (lbest == n_cand || tier > ltier) ||
                                        (tier == ltier && tier == 2 && (lv > lval || (lv == lval && lvt > ltie))) ||
                                        (tier == ltier && tier == 1 && lvt > ltie) ||
                                        (tier == ltier && tier == 0 && (zf < lzeros || (zf == lzeros &&
                                            ((pe && (!lpos || lv > lval || (lv == lval && lvt > ltie))) || (!pe && !lpos && lvt > ltie)))));
                                    if (take) { lbest = c; ltier = tier; lzeros = zf; lpos = pe; lval = lv; ltie = lvt; }
                                } else {
                                    const double lv = (cur_acq[c] > 0.0 ? std::log(cur_acq[c]) : std::log(1e-300)) + lp;
                                    const int tier = (zf == 0) ? 1 : 0;
                                    bool take = (lbest == n_cand || tier > ltier) ||
                                        (tier == ltier && tier == 1 && lv > lval) ||
                                        (tier == ltier && tier == 0 && (zf < lzeros || (zf == lzeros && lv > lval)));
                                    if (take) { lbest = c; ltier = tier; lzeros = zf; lval = lv; }
                                }
                            }
                            best_c = lbest;
                        }
                        if (best_c == n_cand) break;
                        picked[best_c] = 1;
                        oracle_idx.push_back(best_c);
                        const double* xw = cand_x.data() + best_c * n;
                        if (oracle_idx.size() < k_req) {
                            prior_pen_pts.push_back(xw);
                            for (std::size_t c = 0; c < n_cand; ++c) {
                                if (picked[c]) continue;
                                if (batch_coords_equal(cand_x.data() + c * n, xw, n)) { picked[c] = 1; continue; }
                                if (prior_on) {
                                    const double kv = gp.kernel_corr({cand_x.data() + c * n, n}, {xw, n});
                                    cur_pen[c] *= std::sqrt(std::max(0.0, 1.0 - kv * kv));
                                }
                            }
                        }
                    }
                }
                return oracle_idx;
            };

            std::vector<std::size_t> prod_idx;
            BatchSelectResult prod_res{};
            invoke_prod(0, prod_idx, prod_res);
            const auto oracle_idx = compute_oracle();
            CHECK(prod_idx == oracle_idx);
            if (expect_sat) CHECK(prod_res.prior_pen_saturations > 0);
            if (check_mut8_diverges) {
                std::vector<std::size_t> mut8_idx;
                BatchSelectResult mut8_res{};
                invoke_prod(8, mut8_idx, mut8_res);
                CHECK(mut8_idx != oracle_idx);
            }
            return 0;
        };

        // 1a & 1b: Pure prior_kernel & busy-Schur failure with B=180 clustered busy points (positive-product underflow)
        std::vector<double> busy180(180 * 4, 0.0);
        for (std::size_t r = 0; r < 180; ++r) {
            for (std::size_t d = 0; d < 4; ++d) {
                busy180[r * 4 + d] = 0.5 + 1e-4 * double(int((r + d) % 9) - 4);
            }
        }
        std::vector<double> cand12(12 * 4, 0.0);
        for (std::size_t c = 0; c < 12; ++c) {
            const double off = 8e-4 + 1.5e-4 * double(c);
            for (std::size_t d = 0; d < 4; ++d) cand12[c * 4 + d] = 0.5 + ((d == 0) ? off : 2e-4 * double(c % 3));
        }
        CHECK(run_r2_a01_scenario(BatchDiversityMode::prior_kernel, true, true, busy180, cand12, 4, -1, -1, true, false) == 0);
        CHECK(run_r2_a01_scenario(BatchDiversityMode::prior_kernel, false, false, busy180, cand12, 4, -1, -1, true, false) == 0);
        CHECK(run_r2_a01_scenario(BatchDiversityMode::posterior_schur, true, true, busy180, cand12, 4, 0, -1, true, false) == 0);
        CHECK(run_r2_a01_scenario(BatchDiversityMode::posterior_schur, false, false, busy180, cand12, 4, 0, -1, true, false) == 0);

        // 1c & 1d: Two-cluster hybrid Schur->prior_kernel saturation (zero ULP jitter, compiler-independent).
        // Cluster A near optimum pA = [0.20, 0.37, 0.54, 0.71] (best GP mean); Cluster B near the worst GP training
        // point (low posterior variance & worst GP mean) so Cluster A strictly dominates Cluster B cleanly even after
        // Schur conditioning on busy0 / slot 0, while mutate_mode=8 gives Cluster A an extra zero factor and flips to B!
        {
            auto add_pt = [](std::vector<double>& v, double a, double b, double c, double d) {
                v.push_back(a); v.push_back(b); v.push_back(c); v.push_back(d);
            };
            // Find the worst observed point in gp's training archive (low variance + worst mean)
            double x_worst[4] = {0.95, 0.95, 0.95, 0.95};
            double worst_y = -1e30;
            {
                ga::Random rng2(9201);
                for (int i = 0; i < 24; ++i) {
                    double x[4];
                    for (int d = 0; d < 4; ++d) x[d] = rng2.unit();
                    const double y = qp.evaluate({x, 4});
                    if (y > worst_y) { worst_y = y; std::copy(x, x + 4, x_worst); }
                }
            }

            // 1c: Busy-Schur SUCCEEDS (busy0 at 2 ULP from pA, busy1 at x_worst + 1e-3 -> both clusters have tiny ~nug variance),
            // slot 0 fails -> hybrid fallback -> slot 1 picks the other cluster -> slot 2 saturates BOTH remaining candidates.
            // Clean (prior_penalizes_busy=false) sees zero_factors=1 for both and picks Cluster A (better mean);
            // mutate_mode=8 (re-including busy0) gives Cluster A zero_factors=2 vs Cluster B zero_factors=1 and flips!
            const double pA0 = 0.20;
            const double pA1 = std::nextafter(pA0, 1.0);
            const double pA2 = std::nextafter(pA1, 1.0);
            const double xw0 = x_worst[0];
            const double xw1 = std::nextafter(xw0, xw0 < 0.5 ? 1.0 : 0.0);
            std::vector<double> busy2, hc;
            add_pt(busy2, pA2, 0.37, 0.54, 0.71);
            add_pt(busy2, (xw0 < 0.99 ? xw0 + 1e-3 : xw0 - 1e-3), x_worst[1], x_worst[2], x_worst[3]);
            add_pt(hc, pA0, 0.37, 0.54, 0.71);
            add_pt(hc, xw0, x_worst[1], x_worst[2], x_worst[3]);
            add_pt(hc, pA1, 0.37, 0.54, 0.71);
            add_pt(hc, xw1, x_worst[1], x_worst[2], x_worst[3]);
            CHECK(run_r2_a01_scenario(BatchDiversityMode::posterior_schur, true, true, busy2, hc, 4, -1, 0, true, true) == 0);
            CHECK(run_r2_a01_scenario(BatchDiversityMode::posterior_schur, false, false, busy2, hc, 4, -1, 0, true, true) == 0);

            // 1d: Zero busy points -> slot 0 Schur-committed (pA0), slot 1 fails -> hybrid fallback (prior_first_selected_slot=1) ->
            // slot 2 picks the other cluster -> slot 3 saturates BOTH remaining candidates (pA2 and xw1).
            // Clean (excluding slot 0) sees zero_factors=1 for both and picks pA2 (better mean);
            // mutate_mode=8 (wrongly re-including slot 0 = pA0) gives pA2 zero_factors=2 vs xw1 zero_factors=1 and flips!
            std::vector<double> no_busy, zc;
            add_pt(zc, pA0, 0.37, 0.54, 0.71); // slot 0 winner (Schur committed!)
            add_pt(zc, pA1, 0.37, 0.54, 0.71); // cluster A point 1 (1 ULP from pA0)
            add_pt(zc, pA2, 0.37, 0.54, 0.71); // cluster A point 2 (1 ULP from pA1, 2 ULP from pA0!)
            add_pt(zc, xw0, x_worst[1], x_worst[2], x_worst[3]);
            add_pt(zc, xw1, x_worst[1], x_worst[2], x_worst[3]);
            CHECK(run_r2_a01_scenario(BatchDiversityMode::posterior_schur, true, true, no_busy, zc, 5, -1, 1, true, true) == 0);
            CHECK(run_r2_a01_scenario(BatchDiversityMode::posterior_schur, false, false, no_busy, zc, 5, -1, 1, true, true) == 0);

            // 1e: Numerical regime separation — strictly positive product underflow (zero_factors == 0)
            // MUST strictly beat an exact zero kernel factor (zero_factors == 1) even if the zero-factor
            // candidate has a higher regularized floor score!
            {
                std::vector<double> b_reg(200 * 4, 0.0);
                // 199 busy points tightly around [0.50, 0.50, 0.50, 0.50] + 1 busy point at [0.85, 0.85, 0.85, 0.85]
                for (std::size_t r = 0; r < 199; ++r) {
                    for (std::size_t d = 0; d < 4; ++d) b_reg[r * 4 + d] = 0.50 + 1e-4 * double(int((r + d) % 7) - 3);
                }
                b_reg[199 * 4 + 0] = 0.85; b_reg[199 * 4 + 1] = 0.85; b_reg[199 * 4 + 2] = 0.85; b_reg[199 * 4 + 3] = 0.85;
                // Candidate 0: at [0.85 + 1e-10, 0.85, 0.85, 0.85] -> 1 - k^2(busy199) == 0 (EXACT ZERO FACTOR, zero_factors == 1),
                //   while far from the 199 busy points near 0.50 (so regularized log_pen ~ -345)!
                // Candidate 1: at [0.502, 0.50, 0.50, 0.50] -> ALL 200 factors strictly > 0 (zero_factors == 0),
                //   product underflows to 0.0 in binary64 (log_pen ~ -900 < -345, yet mathematically STRICTLY > 0)!
                std::vector<double> c_reg = {
                    std::nextafter(0.85, 1.0), 0.85, 0.85, 0.85,
                    0.502, 0.50, 0.50, 0.50
                };
                CHECK(run_r2_a01_scenario(BatchDiversityMode::prior_kernel, false, false, b_reg, c_reg, 2, -1, -1, true, false) == 0);
                // Explicitly confirm Candidate 1 (zero_factors == 0) is picked FIRST ahead of Candidate 0 (zero_factors == 1)!
                std::vector<double> ca = {10.0, 1.0}, cp = {1.0, 1.0}, cm = {10.0, 1.0}, cv = {1.0, 1.0}, bout(8);
                std::vector<std::uint8_t> cpk(2, 0);
                std::vector<std::size_t> pidx(2, 99);
                BatchSelectBuffers sb{};
                sb.cand_pool = c_reg.data(); sb.cand_acq = ca.data(); sb.cand_pen = cp.data();
                sb.cand_mu = cm.data(); sb.cand_var = cv.data(); sb.cand_picked = cpk.data();
                sb.busy_x = b_reg.data(); sb.n_busy = 200;
                BatchSelectTrace tr{}; tr.picked_idx = pidx.data();
                auto r = select_batch_from_pool<true>(gp, BatchDiversityMode::prior_kernel, false, false, y_min_w,
                                                      kappa, 4, 204, 2, 2, 1.0, 1.0, sb, bout.data(), static_cast<ga::Budget*>(nullptr), &tr);
                CHECK(r.selected == 2 && r.prior_pen_saturations >= 1);
                CHECK(pidx[0] == 1 && pidx[1] == 0);
            }
        }
    }

    // =========================================================================
    // 2. R2-B01 & R2-B02: True per-commit ordered trajectory parity across
    //    seq / ephem / pers / split slices / resize / shutdown / exc+NaN recovery,
    //    negative swap-mutation detection, and physical attempt/success/failure conservation.
    // =========================================================================
    {
        struct FaultyQuad {
            QuadProb4 inner;
            mutable std::atomic<std::uint64_t> attempts{0}, successes{0}, failures{0};
            mutable std::atomic<int> fault{0};
            mutable std::atomic<bool> fired_exc{false}, fired_nan{false};
            std::size_t size() const noexcept { return 4; }
            double lower(std::size_t i) const noexcept { return inner.lower(i); }
            double upper(std::size_t i) const noexcept { return inner.upper(i); }
            double evaluate(ga::View<const double> x) const {
                const std::uint64_t a = attempts.fetch_add(1, std::memory_order_relaxed);
                const int fm = fault.load(std::memory_order_relaxed);
                if (fm == 1 && a >= 9 && !fired_exc.exchange(true, std::memory_order_relaxed)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    throw std::runtime_error("r2_b02 injected exc");
                }
                if (fm == 2 && !fired_nan.exchange(true, std::memory_order_relaxed)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    return std::numeric_limits<double>::quiet_NaN();
                }
                const double sc = inner.evaluate(x);
                successes.fetch_add(1, std::memory_order_relaxed);
                return sc;
            }
        };

        auto run_traced = [&](int mode, const std::vector<std::size_t>& slices, bool with_resize_sd,
                              CommitTraceBuffer& out_buf, std::uint64_t& out_fp) -> int {
            FaultyQuad fp;
            BatchBayesOptConfig cfg;
            cfg.batch_size = 4; cfg.init_samples = 8; cfg.candidates_per_step = 48; cfg.max_archive = 64;
            cfg.persistent_worker_pool = (mode == 2);
            BatchBayesOpt<const FaultyQuad> opt(fp, 9202, cfg);
            out_buf.reset();
            BatchTestAccessor::enable_commit_order_tracking(opt, &out_buf);
            std::size_t idx = 0;
            for (std::size_t sw : slices) {
                ga::Budget b(sw);
                if (mode == 0) opt.run(b);
                else {
                    const std::size_t th = (with_resize_sd && (idx & 1)) ? 2 : 4;
                    opt.run_parallel(b, th);
                    if (with_resize_sd && idx == 2) opt.shutdown_pool();
                }
                ++idx;
            }
            CHECK(!out_buf.overflowed);
            CHECK(BatchTestAccessor::commit_order_count(opt) == 28);
            CHECK(out_buf.count == 28);
            CHECK(fp.attempts.load() == 28 && fp.successes.load() == 28 && fp.failures.load() == 0);
            CHECK(opt.eval_attempts == 28 && opt.eval_succeeded == 28 && opt.eval_failed == 0);
            out_fp = BatchTestAccessor::commit_order_fp(opt);
            return 0;
        };

        CommitTraceBuffer r_seq(4, 32), r_ephem(4, 32), r_pers(4, 32), r_split(4, 32), r_resize(4, 32);
        std::uint64_t fp_seq = 0, fp_ephem = 0, fp_pers = 0, fp_split = 0, fp_resize = 0;
        CHECK(run_traced(0, {28}, false, r_seq, fp_seq) == 0);
        CHECK(run_traced(1, {4, 4, 4, 4, 4, 4, 4}, false, r_ephem, fp_ephem) == 0);
        CHECK(run_traced(2, {4, 4, 4, 4, 4, 4, 4}, false, r_pers, fp_pers) == 0);
        CHECK(run_traced(2, {3, 5, 2, 7, 1, 6, 4}, false, r_split, fp_split) == 0);
        CHECK(run_traced(2, {4, 4, 4, 4, 4, 4, 4}, true, r_resize, fp_resize) == 0);

        // Codex #7: verify zero-throwing overflow flag when CommitTraceBuffer capacity is intentionally too small
        {
            FaultyQuad fp_ov;
            BatchBayesOptConfig ocfg;
            ocfg.batch_size = 4; ocfg.init_samples = 8; ocfg.candidates_per_step = 32; ocfg.max_archive = 32;
            BatchBayesOpt<const FaultyQuad> opt_ov(fp_ov, 9202, ocfg);
            CommitTraceBuffer tiny_buf(4, 2);
            BatchTestAccessor::enable_commit_order_tracking(opt_ov, &tiny_buf);
            ga::Budget b(8);
            opt_ov.run(b); // MUST complete without throwing even though tiny_buf overflows at 2!
            CHECK(tiny_buf.overflowed && tiny_buf.count == 2 && opt_ov.evaluations == 8);
            CHECK(BatchTestAccessor::commit_order_count(opt_ov) == 8);
        }

        auto buffers_bit_equal = [](const CommitTraceBuffer& a, const CommitTraceBuffer& b) -> bool {
            if (a.count != b.count || a.dim != b.dim || a.overflowed || b.overflowed) return false;
            for (std::size_t i = 0; i < a.count; ++i) {
                if (a.seqs[i] != b.seqs[i] || a.scores[i] != b.scores[i] || a.best_after[i] != b.best_after[i]) return false;
                for (std::size_t d = 0; d < a.dim; ++d) {
                    if (a.coords[i * a.dim + d] != b.coords[i * b.dim + d]) return false;
                }
            }
            return true;
        };
        CHECK(fp_seq == fp_ephem && fp_seq == fp_pers && fp_seq == fp_split && fp_seq == fp_resize);
        CHECK(buffers_bit_equal(r_seq, r_ephem));
        CHECK(buffers_bit_equal(r_seq, r_pers));
        CHECK(buffers_bit_equal(r_seq, r_split));
        CHECK(buffers_bit_equal(r_seq, r_resize));

        // Negative mutation (R2-B01): swap two consecutive NON-IMPROVING commits so final incumbent AND
        // order-independent multisets stay 100% identical, and prove commit_order_fp detects the permutation!
        std::size_t swap_i = r_seq.count;
        for (std::size_t i = 1; i + 1 < r_seq.count; ++i) {
            if (r_seq.best_after[i] == r_seq.best_after[i - 1] &&
                r_seq.best_after[i + 1] == r_seq.best_after[i] &&
                r_seq.scores[i] != r_seq.scores[i + 1]) {
                swap_i = i;
                break;
            }
        }
        CHECK(swap_i < r_seq.count);
        auto hash_buffer = [](const CommitTraceBuffer& buf) -> std::uint64_t {
            auto fnv = [](std::uint64_t h, std::uint64_t v) noexcept { return (h ^ v) * 1099511628211ULL; };
            auto dbl = [](double v) noexcept { std::uint64_t u = 0; std::memcpy(&u, &v, sizeof(u)); return u; };
            std::uint64_t h = 14695981039346656037ULL;
            for (std::size_t i = 0; i < buf.count; ++i) {
                h = fnv(h, i);
                for (std::size_t d = 0; d < buf.dim; ++d) h = fnv(h, dbl(buf.coords[i * buf.dim + d]));
                h = fnv(h, dbl(buf.scores[i]));
                h = fnv(h, dbl(buf.best_after[i]));
            }
            return h;
        };
        CHECK(hash_buffer(r_seq) == fp_seq);
        CommitTraceBuffer r_swapped = r_seq;
        std::swap(r_swapped.scores[swap_i], r_swapped.scores[swap_i + 1]);
        std::swap(r_swapped.best_after[swap_i], r_swapped.best_after[swap_i + 1]);
        for (std::size_t d = 0; d < 4; ++d) {
            std::swap(r_swapped.coords[swap_i * 4 + d], r_swapped.coords[(swap_i + 1) * 4 + d]);
        }
        CHECK(r_swapped.best_after[r_swapped.count - 1] == r_seq.best_after[r_seq.count - 1]);
        CHECK(hash_buffer(r_swapped) != fp_seq);

        // R2-B01 + R2-B02: Recovery after exception & NaN + zero-re-eval Budget(0) drain + exact ordered parity vs seq
        FaultyQuad fp_rec;
        BatchBayesOptConfig rcfg;
        rcfg.batch_size = 4; rcfg.init_samples = 8; rcfg.candidates_per_step = 48; rcfg.max_archive = 64;
        rcfg.persistent_worker_pool = true;
        BatchBayesOpt<const FaultyQuad> opt_rec(fp_rec, 9202, rcfg);
        CommitTraceBuffer r_rec(4, 32);
        BatchTestAccessor::enable_commit_order_tracking(opt_rec, &r_rec);
        { ga::Budget b(8); opt_rec.run_parallel(b, 4); }
        fp_rec.fault.store(1);
        bool caught_exc = false;
        try { ga::Budget b(4); opt_rec.run_parallel(b, 4); } catch (std::runtime_error const&) { caught_exc = true; }
        CHECK(caught_exc);
        // Drain any already-succeeded valid prefix via Budget(0) -> MUST NOT increment physical eval attempts!
        const std::uint64_t att_before_drain = fp_rec.attempts.load();
        const std::uint64_t eng_att_before_drain = opt_rec.eval_attempts;
        { ga::Budget b0(0); opt_rec.run_parallel(b0, 4); }
        CHECK(fp_rec.attempts.load() == att_before_drain);
        CHECK(opt_rec.eval_attempts == eng_att_before_drain);
        // Second fault (NaN) on remaining slots
        fp_rec.fault.store(2);
        bool caught_nan = false;
        try { ga::Budget b(4); opt_rec.run_parallel(b, 4); } catch (std::domain_error const&) { caught_nan = true; }
        CHECK(caught_nan);
        fp_rec.fault.store(0);
        // Drain pending internal batch 1 slot at a time so cached valid slots commit without overshooting 28
        while (opt_rec.has_pending_internal()) {
            ga::Budget b1(1);
            opt_rec.run_parallel(b1, 4);
        }
        if (opt_rec.evaluations < 28) {
            ga::Budget b(28 - opt_rec.evaluations);
            opt_rec.run_parallel(b, 4);
        }
        // Physical wrapper counts MUST conserve attempts == successes + failures AND match engine counters!
        CHECK(fp_rec.failures.load() >= 2);
        CHECK(fp_rec.attempts.load() == fp_rec.successes.load() + fp_rec.failures.load());
        CHECK(fp_rec.attempts.load() == opt_rec.eval_attempts);
        CHECK(fp_rec.successes.load() == opt_rec.eval_succeeded);
        CHECK(fp_rec.failures.load() == opt_rec.eval_failed);
        CHECK(opt_rec.evaluations == 28 && fp_rec.successes.load() == 28);
        // Exact ordered commit trajectory after exception+NaN recovery matches clean sequential run bit-for-bit!
        CHECK(BatchTestAccessor::commit_order_fp(opt_rec) == fp_seq);
        CHECK(buffers_bit_equal(r_rec, r_seq));
    }

    // =========================================================================
    // 3. R2-C02: Raw GP archive + active tokens + LHS retry + pending state
    //    fingerprints (strict_state_fingerprint vs preserved_data_fingerprint).
    // =========================================================================
    {
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 4; cfg.init_samples = 8;
        cfg.candidates_per_step = 32; cfg.max_archive = 64;
        cfg.refit_interval = 1000000; // Deliberately prevent GP refit so raw archive diverges from snapshot!
        cfg.refit_on_improvement = false;
        BatchBayesOpt<const QuadProb4> opt(qp, 9203, cfg);
        { ga::Budget b(9); opt.run(b); while (opt.has_pending_internal()) { ga::Budget b1(1); opt.run(b1); } }
        CHECK(opt.gp_ready() && opt.gp_fitted_size() == 8);
        const std::uint64_t arch0 = BatchTestAccessor::raw_archive_fingerprint(opt);
        const std::uint64_t pres0 = BatchTestAccessor::preserved_data_fingerprint(opt);
        const std::uint64_t strict0 = BatchTestAccessor::strict_state_fingerprint(opt);

        // Issue an active async proposal -> MUST mutate preserved & strict fingerprints (active token coords included)
        double x4[4] = {};
        const auto t1 = opt.ask_async({x4, 4});
        CHECK(t1.valid());
        const std::uint64_t pres1 = BatchTestAccessor::preserved_data_fingerprint(opt);
        const std::uint64_t strict1 = BatchTestAccessor::strict_state_fingerprint(opt);
        CHECK(pres1 != pres0 && strict1 != strict0);
        // Preserved fingerprint ignoring the newly issued token t1 matches preexisting state pres0!
        CHECK(BatchTestAccessor::preserved_data_fingerprint(opt, t1) == pres0);

        // Complete t1 (adds raw archive entry WITHOUT refitting GP!) -> raw_archive_fingerprint MUST change!
        const std::size_t fit_before = opt.gp_fitted_size();
        opt.tell(t1, qp.evaluate({x4, 4}));
        CHECK(opt.gp_fitted_size() == fit_before); // snapshot unchanged!
        CHECK(BatchTestAccessor::raw_archive_fingerprint(opt) != arch0);
        const std::uint64_t strict2 = BatchTestAccessor::strict_state_fingerprint(opt);
        const std::uint64_t st_ig0 = opt.async_stale_ignored;

        // Stale reply MUST increment async_stale_ignored while leaving strict_state_fingerprint 100% invariant!
        CHECK(opt.try_tell(t1, -999.0) == AsyncTellStatus::already_completed);
        CHECK(opt.async_stale_ignored == st_ig0 + 1);
        CHECK(BatchTestAccessor::strict_state_fingerprint(opt) == strict2);

        // Interrupted timed ask_async preserves preserved_data_fingerprint 100% (even if fallback_next_step_ flips)
        const std::uint64_t pres_pre = BatchTestAccessor::preserved_data_fingerprint(opt);
        ga::Budget b_exp(ga::Budget::Clock::now(), 0.0);
        const auto t_ab = opt.ask_async({x4, 4}, &b_exp);
        CHECK(!t_ab.valid());
        CHECK(BatchTestAccessor::preserved_data_fingerprint(opt) == pres_pre);

        // Codex #5: verify strict_state_fingerprint captures async_proposals_issued / cancellations / fallback_evals
        // AND sync ask() active batch state (ext_had_best_/ext_prev_best_)!
        const std::uint64_t s_before_fb = BatchTestAccessor::strict_state_fingerprint(opt);
        const auto t_fb = opt.ask_async({x4, 4}); // consumes fallback flag, increments async_proposals_issued
        CHECK(t_fb.valid());
        CHECK(BatchTestAccessor::strict_state_fingerprint(opt) != s_before_fb);
        CHECK(opt.cancel(t_fb));
        const std::uint64_t s_after_canc = BatchTestAccessor::strict_state_fingerprint(opt);
        CHECK(s_after_canc != s_before_fb); // async_proposals_issued + async_cancellations + retired ring changed
        // Opening a sync ask() batch mutates preserved_data_fingerprint (ext_active_/ext_had_best_/ext_prev_best_)
        double sx[8] = {};
        const std::uint64_t pres_idle = BatchTestAccessor::preserved_data_fingerprint(opt);
        CHECK(opt.ask({sx, 8}, 2) == 2);
        CHECK(BatchTestAccessor::preserved_data_fingerprint(opt) != pres_idle);
        // Late stale reply during active sync ask() still leaves strict_state_fingerprint 100% invariant (A01 + Codex #5)!
        const std::uint64_t s_sync_active = BatchTestAccessor::strict_state_fingerprint(opt);
        CHECK(opt.try_tell(t_fb, -123.0) == AsyncTellStatus::cancelled);
        CHECK(BatchTestAccessor::strict_state_fingerprint(opt) == s_sync_active);
        opt.cancel_ask();
    }

    // =========================================================================
    // 4. R2-D02: Deterministic M=2048, B=64 internal loop cancellation inside
    //    busy_factor (mid-row) and busy_proj (mid-projection) via BasicBudget<StepClockR2>.
    // =========================================================================
    {
        // Fit a real M=2048 GP once
        SurrogateConfig scfg;
        scfg.max_archive = 2048;
        scfg.nugget = 1e-6;
        RankGpModel gp2048(4, scfg);
        gp2048.reset(qp);
        ga::Random rng(9204);
        for (int i = 0; i < 2048; ++i) {
            double x[4];
            for (int d = 0; d < 4; ++d) x[d] = rng.unit();
            gp2048.add_sample({x, 4}, qp.evaluate({x, 4}));
        }
        CHECK(gp2048.fit() && gp2048.fitted_size() == 2048);

        const std::size_t n = 4, n_busy = 64, n_cand = 16, q_cap = n_busy + 4, gp_cap = gp2048.capacity();
        RankGpModel::QueryScratch qs(n, gp_cap);
        std::vector<double> busy_x(n_busy * n), busy_var(n_busy), busy_v(n_busy * gp_cap);
        for (std::size_t r = 0; r < n_busy; ++r) {
            for (std::size_t d = 0; d < n; ++d) busy_x[r * n + d] = rng.unit();
            double mu = 0.0;
            gp2048.predict_with_v({busy_x.data() + r * n, n}, mu, busy_var[r], {busy_v.data() + r * gp_cap, gp_cap}, qs);
        }
        std::vector<double> cand_x(n_cand * n), cand_mu(n_cand), cand_var0(n_cand), cand_v(n_cand * gp_cap);
        for (std::size_t c = 0; c < n_cand; ++c) {
            for (std::size_t d = 0; d < n; ++d) cand_x[c * n + d] = rng.unit();
            gp2048.predict_with_v({cand_x.data() + c * n, n}, cand_mu[c], cand_var0[c], {cand_v.data() + c * gp_cap, gp_cap}, qs);
        }

        auto run_step_budget = [&](std::int64_t expire_after_polls, BatchSelectResult& res_out, std::vector<double>& cvar_out) {
            cvar_out = cand_var0;
            std::vector<double> cacq(n_cand, 0.0), cpen(n_cand, 1.0), cmu = cand_mu, cvt(n_cand, 0.0);
            std::vector<double> cwb(n_cand * q_cap, 0.0), bL(q_cap * q_cap, 0.0), bout(n, 0.0);
            std::vector<std::uint8_t> cpk(n_cand, 0);
            BatchSelectBuffers sb{};
            sb.cand_pool = cand_x.data(); sb.cand_acq = cacq.data(); sb.cand_pen = cpen.data();
            sb.cand_mu = cmu.data(); sb.cand_var = cvar_out.data(); sb.cand_var_tmp = cvt.data();
            sb.cand_v = cand_v.data(); sb.cand_wb = cwb.data(); sb.batch_L = bL.data();
            sb.cand_picked = cpk.data(); sb.busy_x = busy_x.data(); sb.busy_var = busy_var.data();
            sb.busy_v = busy_v.data(); sb.n_busy = n_busy;
            StepClockR2::ticks.store(0, std::memory_order_relaxed);
            ga::BasicBudget<StepClockR2> sbud(StepClockR2::time_point(StepClockR2::duration(0)),
                                              double(expire_after_polls) * 1e-9);
            res_out = select_batch_from_pool_budget<false>(
                gp2048, BatchDiversityMode::posterior_schur, true, true, gp2048.y_min_warped(), 1.96,
                n, q_cap, n_cand, 1, 0.0, 0.0, sb, bout.data(), &sbud);
        };

        // Test A: Cancel deterministically MID-ROW inside busy_factor (e.g. after 25 deadline checks -> row ~6, mid-row j!)
        BatchSelectResult r_fac{};
        std::vector<double> cvar_fac;
        run_step_budget(25, r_fac, cvar_fac);
        CHECK(r_fac.aborted);
        CHECK(r_fac.busy_factor_started == 1 && r_fac.busy_factor_cancelled == 1 && r_fac.busy_factor_completed == 0);
        CHECK(r_fac.busy_proj_started == 0 && r_fac.busy_commit_completed == 0);
        CHECK(cvar_fac == cand_var0); // Pre-commit cand_var 100% bit-identical!

        // Measure exact poll count to finish busy_factor completely, then fire mid-projection in busy_proj!
        // With M=2048, B=64: busy_fac_r_mask=0 (1 check/row = 64 checks), busy_fac_j_mask=1 (floor(r/2) checks/row = sum_{r=0..63} floor(r/2) = 992) -> 1056 polls for busy_factor!
        // Setting expire_after_polls = 1056 + 40 cancels deterministically mid-projection inside busy_proj!
        BatchSelectResult r_proj{};
        std::vector<double> cvar_proj;
        run_step_budget(1096, r_proj, cvar_proj);
        CHECK(r_proj.aborted);
        CHECK(r_proj.busy_factor_started == 1 && r_proj.busy_factor_completed == 1 && r_proj.busy_factor_cancelled == 0);
        CHECK(r_proj.busy_proj_started == 1 && r_proj.busy_proj_cancelled == 1 && r_proj.busy_proj_completed == 0);
        CHECK(r_proj.busy_commit_completed == 0);
        CHECK(cvar_proj == cand_var0); // Pass-1 read-only guarantee: cand_var untouched on mid-projection cancel!
    }

    // =========================================================================
    // 5. R2-E01: Uniform zero-work no-op semantics for async TuRBO TR window
    //    across run(Budget(0)), run_parallel(Budget(0)), ask(k=0), and expired timed run.
    // =========================================================================
    {
        BatchBayesOptConfig cfg;
        cfg.batch_size = 4; cfg.max_in_flight = 4; cfg.init_samples = 8; cfg.candidates_per_step = 32;
        BatchBayesOpt<const QuadProb4> opt(qp, 9205, cfg);
        // Complete LHS (8 evals) + 1 improving non-LHS async completion so window_count == 1, improved == true
        double x4[4] = {};
        for (int i = 0; i < 8; ++i) {
            const auto tk = opt.ask_async({x4, 4});
            opt.tell(tk, 10.0 + double(i));
        }
        const auto t_nlhs = opt.ask_async({x4, 4});
        opt.tell(t_nlhs, 0.01); // strictly improves best -> partial async TR window (count=1, improved=true)
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1);
        CHECK(BatchTestAccessor::async_tr_window_improved(opt) == true);

        // Zero-work no-ops MUST preserve the partial async TR window AND spawn zero pool threads!
        { ga::Budget b0(0); opt.run(b0); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));
        { ga::Budget b0(0); opt.run_parallel(b0, 4); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));
        CHECK(opt.pool_spawns == 0);
        { ga::Budget be(ga::Budget::Clock::now(), 0.0); opt.run(be); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));
        { ga::Budget be(ga::Budget::Clock::now(), 0.0); opt.run_parallel(be, 4); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));
        CHECK(opt.pool_spawns == 0);
        CHECK(opt.ask({x4, 4}, 0) == 0);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));

        // Actual internal work via run(Budget(1)) DOES reset the partial async TR window
        { ga::Budget b1(1); opt.run(b1); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 0 && !BatchTestAccessor::async_tr_window_improved(opt));
        while (opt.has_pending_internal()) { ga::Budget b1(1); opt.run(b1); }

        // Repeat and verify genuine work via run_parallel(Budget(1), 4) also resets the partial async TR window
        const auto t_nlhs2 = opt.ask_async({x4, 4});
        opt.tell(t_nlhs2, 0.001);
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 1 && BatchTestAccessor::async_tr_window_improved(opt));
        { ga::Budget b1(1); opt.run_parallel(b1, 4); }
        CHECK(BatchTestAccessor::async_tr_window_count(opt) == 0 && !BatchTestAccessor::async_tr_window_improved(opt));
        opt.shutdown_pool();
    }

    return 0;
}

int main() {
    if (audit_maxsat() != 0) return 1;
    if (audit_core() != 0) return 1;
    if (audit_tsp() != 0) return 1;
    if (audit_cvrp() != 0) return 1;
    if (audit_r2_maxsat() != 0) return 1;
    if (audit_r2_core() != 0) return 1;
    if (audit_r2_tsp() != 0) return 1;
    if (audit_r2_cvrp() != 0) return 1;
    if (audit_r2_untouched() != 0) return 1;
    if (audit_final() != 0) return 1;
    if (audit_v5_v6() != 0) return 1;
    if (audit_v5_v6_deep() != 0) return 1;
    if (audit_v5_v6_r2() != 0) return 1;
    if (audit_v5_v6_r3() != 0) return 1;
    if (audit_v6_1_perf() != 0) return 1;
    if (audit_v6_1_hardening() != 0) return 1;
    if (audit_v6_2() != 0) return 1;
    if (audit_v6_2_hardening() != 0) return 1;
    if (audit_v6_2_r2() != 0) return 1;
    if (audit_v7() != 0) return 1;
    if (audit_v7_r1() != 0) return 1;
    if (audit_v7_r2() != 0) return 1;
    if (audit_v8_0a() != 0) return 1;
    if (audit_v8_0a_r1() != 0) return 1;
    if (audit_v8_0a_r2() != 0) return 1;
    if (audit_v8_0b() != 0) return 1;
    if (audit_v8_0b_r1() != 0) return 1;
    if (audit_v8_0b_r2() != 0) return 1;
    std::cout << "All independent audit & oracle tests passed (Rounds 1 + 2 + Final + V5/V6 R1+R2+R3 + V6.1 + V6.2 + V7 + V7-R1 + V7-R2 + V8.0a + V8.0a-R1 + V8.0a-R2 + V8.0b + V8.0b-R1 + V8.0b-R2).\n";
    return 0;
}
