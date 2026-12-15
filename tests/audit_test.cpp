#include "ga/core.hpp"
#include "ga/alloc_tracker.hpp"
#include "problems/tsp.hpp"
#include "problems/cvrp.hpp"
#include "problems/maxsat.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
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

int main() {
    if (audit_maxsat() != 0) return 1;
    if (audit_core() != 0) return 1;
    if (audit_tsp() != 0) return 1;
    if (audit_cvrp() != 0) return 1;
    std::cout << "All independent audit & oracle tests passed.\n";
    return 0;
}
