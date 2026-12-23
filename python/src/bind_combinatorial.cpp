#include "py_common.hpp"

#include "ga/core.hpp"
#include "problems/cvrp.hpp"
#include "problems/gcp.hpp"
#include "problems/maxsat.hpp"
#include "problems/pfsp.hpp"
#include "problems/qap.hpp"
#include "problems/tsp.hpp"
#include "problems/vrptw.hpp"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libga_py {

namespace {

static constexpr const char* kCombBusyMsg =
    "solver is currently busy in another active call or thread";
static constexpr const char* kCombBudgetBusyMsg =
    "Budget is currently in use by another active solver call";

// Reusable pure-C++ Engine / IslandEngine / ParallelIslandEngine holder (releases GIL during construction & run(),
// snapshots mutable Config objects by value strictly under the GIL before any GIL release [R1-A02],
// fail-fast concurrent-use guard, and 50 ms cooperative signal-check slicing on timed budgets).
// Exactly one engine pointer is set. Member declaration order guarantees engines are destroyed before `problem`.
template<class ProblemT>
struct CombEngineHolder {
    std::unique_ptr<ProblemT> problem;
    mutable std::atomic<bool> busy{false};
    std::unique_ptr<ga::Engine<const ProblemT, ga::Objective::minimize>> eng;
    std::unique_ptr<ga::IslandEngine<const ProblemT, ga::Objective::minimize>> ieng;
    std::unique_ptr<ga::ParallelIslandEngine<const ProblemT, ga::Objective::minimize>> peng;

    CombEngineHolder(std::unique_ptr<ProblemT> p, std::uint64_t seed,
                     ga::Config engine_cfg_copy,
                     std::size_t islands,
                     std::uint64_t migration_work,
                     bool heterogeneous,
                     bool parallel) :
        problem(std::move(p)) {
        if (islands == 0) throw std::invalid_argument("islands must be >= 1");
        // Only private stack-local value copies are touched without the GIL!
        nb::gil_scoped_release rel;
        if (islands == 1) {
            eng = std::make_unique<ga::Engine<const ProblemT, ga::Objective::minimize>>(
                *problem, seed, std::move(engine_cfg_copy));
        } else if (parallel) {
            ga::ParallelIslandConfig cfg;
            cfg.islands = islands;
            cfg.migration_work = migration_work;
            cfg.base = engine_cfg_copy;
            cfg.heterogeneous = heterogeneous;
            peng = std::make_unique<ga::ParallelIslandEngine<const ProblemT, ga::Objective::minimize>>(
                *problem, seed, std::move(cfg));
        } else {
            ga::IslandConfig cfg;
            cfg.islands = islands;
            cfg.migration_work = migration_work;
            cfg.base = engine_cfg_copy;
            cfg.heterogeneous = heterogeneous;
            ieng = std::make_unique<ga::IslandEngine<const ProblemT, ga::Objective::minimize>>(
                *problem, seed, std::move(cfg));
        }
    }

    template<class Fn>
    auto visit(Fn&& fn) const {
        if (peng) return fn(*peng);
        if (ieng) return fn(*ieng);
        return fn(*eng);
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kCombBudgetBusyMsg);
        if (!budget.inner.is_timed()) {
            // Fixed-work budgets run in one call with GIL released (bit-exact determinism unless parallel=True).
            nb::gil_scoped_release rel;
            visit([&](auto& e) { e.run(budget.inner); });
            return;
        }
        // Timed budgets execute in 50 ms cooperative slices so main-thread KeyboardInterrupt is serviced promptly.
        bool ran_once = false;
        while (!ran_once || !budget.inner.stopped()) {
            if (PyErr_CheckSignals() != 0) throw nb::python_error();
            ran_once = true;
            ga::Budget sl = budget.inner.slice(budget.inner.remaining(), 0.05);
            {
                nb::gil_scoped_release rel;
                visit([&](auto& e) { e.run(sl); });
            }
            budget.inner.absorb(sl);
            if (budget.inner.stopped()) break;
        }
    }

    bool has_best() const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        return visit([](auto& e) { return e.has_best(); });
    }

    void require_best_unlocked() const {
        if (!visit([](auto& e) { return e.has_best(); }))
            throw std::logic_error("solver has not produced a solution yet (call run() first)");
    }

    auto best_score() const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        require_best_unlocked();
        return visit([](auto& e) { return e.best_score(); });
    }

    ga::ConstGenes best_genes_unlocked() const {
        require_best_unlocked();
        return visit([](auto& e) { return e.best(); });
    }

    Arr1dI32 best_array() const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        auto g = best_genes_unlocked();
        return make_1d_i32(g.data, g.size);
    }

    ga::Stats stats() const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        return visit([](auto& e) { return e.stats; });
    }
};

// --- TSP ---
struct PyTspSolver : CombEngineHolder<problems::Tsp> {
    PyTspSolver(nb::handle coords_obj, bool integer_distances, std::uint64_t seed,
                problems::TspConfig problem_cfg, ga::Config engine_cfg,
                std::size_t islands, std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::Tsp>(
            make_problem(coords_obj, integer_distances, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static std::unique_ptr<problems::Tsp> make_problem(nb::handle coords_obj, bool integer_distances,
                                                       problems::TspConfig cfg_copy) {
        std::size_t rows = 0, cols = 0;
        std::vector<double> raw = read_2d_f64(coords_obj, "coords", rows, cols, true);
        if (cols != 2 || rows < 2) {
            throw std::invalid_argument("TSP coords must have shape (n, 2) with n >= 2");
        }
        std::vector<problems::Point> pts(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            pts[i] = {raw[2 * i], raw[2 * i + 1]};
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::Tsp>(pts, integer_distances, std::move(cfg_copy));
    }

    double evaluate(nb::handle tour_obj) const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        std::vector<int> tour = read_1d_i32(tour_obj, "tour");
        if (tour.size() != problem->size()) {
            throw std::invalid_argument("TSP tour length mismatch");
        }
        std::vector<unsigned char> seen(tour.size(), 0);
        for (int c : tour) {
            if (c < 0 || std::size_t(c) >= tour.size() || seen[std::size_t(c)]) {
                throw std::invalid_argument("TSP tour must be a valid permutation of 0..n-1");
            }
            seen[std::size_t(c)] = 1;
        }
        return problem->evaluate(ga::ConstGenes{tour.data(), tour.size()});
    }
};

// --- VRPTW ---
struct PyVrpTwSolver : CombEngineHolder<problems::Vrptw> {
    PyVrpTwSolver(nb::handle depot_obj, nb::handle customers_obj, int capacity,
                  bool integer_distances, std::uint64_t seed, problems::VrptwConfig problem_cfg,
                  ga::Config engine_cfg, std::size_t islands,
                  std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::Vrptw>(
            make_problem(depot_obj, customers_obj, capacity, integer_distances, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static problems::VrptwNode parse_node(const double* row, const char* label) {
        const double d_raw = row[2];
        const double d_rnd = std::round(d_raw);
        if (!std::isfinite(d_raw) || std::abs(d_raw - d_rnd) > 1e-9 ||
            d_rnd < 0.0 || d_rnd > double(std::numeric_limits<int>::max())) {
            throw std::invalid_argument(std::string(label) + " demand must be a non-negative integer");
        }
        return problems::VrptwNode{row[0], row[1], static_cast<int>(d_rnd), row[3], row[4], row[5]};
    }

    static std::unique_ptr<problems::Vrptw> make_problem(nb::handle depot_obj, nb::handle customers_obj,
                                                         int capacity, bool integer_distances,
                                                         problems::VrptwConfig cfg_copy) {
        std::vector<double> d_row = read_1d_f64(depot_obj, "depot", true);
        if (d_row.size() != 6) {
            throw std::invalid_argument("VRPTW depot must have 6 entries: [x, y, demand, ready, due, service]");
        }
        std::size_t rows = 0, cols = 0;
        std::vector<double> c_raw = read_2d_f64(customers_obj, "customers", rows, cols, true);
        if (cols != 6 || rows < 1) {
            throw std::invalid_argument("VRPTW customers must have shape (n, 6) with n >= 1: [x, y, demand, ready, due, service]");
        }
        problems::VrptwNode depot = parse_node(d_row.data(), "VRPTW depot");
        std::vector<problems::VrptwNode> custs(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            custs[i] = parse_node(c_raw.data() + 6 * i, "VRPTW customer");
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::Vrptw>(depot, custs, capacity, integer_distances, std::move(cfg_copy));
    }

    nb::dict decoded_solution() const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        auto g = best_genes_unlocked();
        auto ws = problem->make_workspace();
        const double cost = problem->decode_routes(g, ws);
        std::vector<std::vector<int>> routes(static_cast<std::size_t>(ws.num_routes));
        double total_dist = 0.0, total_tw = 0.0;
        for (int r = 0; r < ws.num_routes; ++r) {
            const int st = ws.r_start[r], len = ws.r_len[r];
            routes[static_cast<std::size_t>(r)].assign(ws.route_nodes.begin() + st, ws.route_nodes.begin() + st + len);
            total_dist += ws.r_seg[r].dist;
            total_tw += ws.r_seg[r].tw;
        }
        nb::dict out;
        out["cost"] = cost;
        out["distance"] = total_dist;
        out["time_warp"] = total_tw;
        out["feasible"] = (total_tw <= 1e-9);
        out["routes"] = routes;
        out["giant_tour"] = make_1d_i32(g.data, g.size);
        return out;
    }
};

// --- CVRP ---
struct PyCvrpSolver : CombEngineHolder<problems::Cvrp> {
    PyCvrpSolver(double depot_x, double depot_y, nb::handle customers_obj, int capacity,
                 bool integer_distances, std::uint64_t seed, problems::CvrpConfig problem_cfg,
                 ga::Config engine_cfg, std::size_t islands,
                 std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::Cvrp>(
            make_problem(depot_x, depot_y, customers_obj, capacity, integer_distances, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static std::unique_ptr<problems::Cvrp> make_problem(double depot_x, double depot_y,
                                                        nb::handle customers_obj, int capacity,
                                                        bool integer_distances,
                                                        problems::CvrpConfig cfg_copy) {
        if (!std::isfinite(depot_x) || !std::isfinite(depot_y)) {
            throw std::invalid_argument("CVRP depot coordinates must be finite");
        }
        std::size_t rows = 0, cols = 0;
        std::vector<double> c_raw = read_2d_f64(customers_obj, "customers", rows, cols, true);
        if (cols != 3 || rows < 1) {
            throw std::invalid_argument("CVRP customers must have shape (n, 3) with n >= 1: [x, y, demand]");
        }
        std::vector<problems::CvrpCustomer> custs(rows);
        for (std::size_t i = 0; i < rows; ++i) {
            const double d_raw = c_raw[3 * i + 2];
            const double d_rnd = std::round(d_raw);
            if (!std::isfinite(d_raw) || std::abs(d_raw - d_rnd) > 1e-9 ||
                d_rnd < 0.0 || d_rnd > double(std::numeric_limits<int>::max())) {
                throw std::invalid_argument("CVRP customer demand must be a non-negative integer");
            }
            custs[i] = problems::CvrpCustomer{c_raw[3 * i], c_raw[3 * i + 1], static_cast<int>(d_rnd)};
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::Cvrp>(depot_x, depot_y, custs, capacity, integer_distances, std::move(cfg_copy));
    }

    nb::dict decoded_solution() const {
        ScopedBusyGuard g_sol(busy, kCombBusyMsg);
        auto g = best_genes_unlocked();
        auto ws = problem->make_workspace();
        const double cost = problem->decode_routes(g, ws);
        std::vector<std::vector<int>> routes(static_cast<std::size_t>(ws.num_routes));
        std::vector<std::int64_t> loads(static_cast<std::size_t>(ws.num_routes));
        for (int r = 0; r < ws.num_routes; ++r) {
            const int st = ws.r_start[r], len = ws.r_len[r];
            routes[static_cast<std::size_t>(r)].assign(ws.route_nodes.begin() + st, ws.route_nodes.begin() + st + len);
            loads[static_cast<std::size_t>(r)] = ws.r_load[r];
        }
        nb::dict out;
        out["cost"] = cost;
        out["routes"] = routes;
        out["loads"] = loads;
        out["giant_tour"] = make_1d_i32(g.data, g.size);
        return out;
    }
};

// --- PFSP ---
struct PyPfspSolver : CombEngineHolder<problems::Pfsp> {
    PyPfspSolver(nb::handle proc_times_obj, std::uint64_t seed,
                 problems::PfspConfig problem_cfg, ga::Config engine_cfg,
                 std::size_t islands, std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::Pfsp>(
            make_problem(proc_times_obj, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static std::unique_ptr<problems::Pfsp> make_problem(nb::handle proc_times_obj,
                                                        problems::PfspConfig cfg_copy) {
        std::size_t n_jobs = 0, n_machines = 0;
        std::vector<int> proc = read_2d_i32(proc_times_obj, "processing_times", n_jobs, n_machines);
        if (n_jobs < 1 || n_machines < 1 || n_jobs > std::size_t(std::numeric_limits<int>::max()) ||
            n_machines > std::size_t(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("PFSP processing_times must be a non-empty 2D integer matrix (jobs x machines)");
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::Pfsp>(static_cast<int>(n_jobs), static_cast<int>(n_machines),
                                                std::move(proc), std::move(cfg_copy));
    }
};

// --- GCP ---
struct PyGcpSolver : CombEngineHolder<problems::Gcp> {
    PyGcpSolver(int num_vertices, int num_colors, nb::handle edges_obj, std::uint64_t seed,
                problems::GcpConfig problem_cfg, ga::Config engine_cfg,
                std::size_t islands, std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::Gcp>(
            make_problem(num_vertices, num_colors, edges_obj, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static std::unique_ptr<problems::Gcp> make_problem(int num_vertices, int num_colors,
                                                       nb::handle edges_obj, problems::GcpConfig cfg_copy) {
        std::vector<std::pair<int, int>> edges;
        if (!edges_obj.is_none()) {
            const bool is_empty_seq = (PyList_Check(edges_obj.ptr()) || PyTuple_Check(edges_obj.ptr())) &&
                                      PySequence_Fast_GET_SIZE(edges_obj.ptr()) == 0;
            if (!is_empty_seq) {
                std::size_t rows = 0, cols = 0;
                std::vector<int> flat = read_2d_i32(edges_obj, "edges", rows, cols);
                if (cols != 2) throw std::invalid_argument("GCP edges must have shape (m, 2)");
                edges.reserve(rows);
                for (std::size_t i = 0; i < rows; ++i) {
                    edges.emplace_back(flat[2 * i], flat[2 * i + 1]);
                }
            }
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::Gcp>(num_vertices, num_colors, edges, std::move(cfg_copy));
    }
};

// --- QAP ---
struct PyQapSolver : CombEngineHolder<problems::Qap> {
    PyQapSolver(nb::handle flow_obj, nb::handle dist_obj, std::uint64_t seed,
                problems::QapConfig problem_cfg, ga::Config engine_cfg,
                std::size_t islands, std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::Qap>(
            make_problem(flow_obj, dist_obj, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static std::unique_ptr<problems::Qap> make_problem(nb::handle flow_obj, nb::handle dist_obj,
                                                       problems::QapConfig cfg_copy) {
        std::size_t fr = 0, fc = 0, dr = 0, dc = 0;
        std::vector<double> flow = read_2d_f64(flow_obj, "flow", fr, fc, true);
        std::vector<double> dist = read_2d_f64(dist_obj, "dist", dr, dc, true);
        if (fr < 2 || fr != fc || dr != dc || fr != dr) {
            throw std::invalid_argument("QAP flow and dist must be square (n, n) matrices of matching size n >= 2");
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::Qap>(static_cast<int>(fr), std::move(flow), std::move(dist), std::move(cfg_copy));
    }
};

// --- MaxSat / MaxCut ---
struct PyMaxSatSolver : CombEngineHolder<problems::MaxSat> {
    PyMaxSatSolver(int num_vars, nb::handle clauses_obj, std::uint64_t seed,
                   problems::MaxSatConfig problem_cfg, ga::Config engine_cfg,
                   std::size_t islands, std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::MaxSat>(
            make_problem(num_vars, clauses_obj, std::move(problem_cfg)),
            seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    PyMaxSatSolver(std::unique_ptr<problems::MaxSat> p, std::uint64_t seed,
                   ga::Config engine_cfg, std::size_t islands,
                   std::uint64_t migration_work, bool heterogeneous, bool parallel) :
        CombEngineHolder<problems::MaxSat>(
            std::move(p), seed, std::move(engine_cfg), islands, migration_work, heterogeneous, parallel) {}

    static std::unique_ptr<problems::MaxSat> make_problem(int num_vars, nb::handle clauses_obj,
                                                          problems::MaxSatConfig problem_cfg_copy) {
        std::vector<problems::WeightedClause> clauses;
        for (nb::handle item : clauses_obj) {
            nb::sequence seq;
            if (!nb::try_cast<nb::sequence>(item, seq) || nb::isinstance<nb::str>(item) || nb::len(seq) != 2) {
                throw std::invalid_argument("Each MaxSat clause must be a 2-tuple (weight_or_None_for_hard, literals)");
            }
            std::vector<int> lits = read_1d_i32(seq[1], "clause literals");
            if (seq[0].is_none()) {
                clauses.push_back(problems::WeightedClause::make_hard(std::move(lits)));
            } else {
                std::int64_t iw = 0;
                if (try_read_exact_int64(seq[0], iw, "clause weight")) {
                    if (iw < 0) {
                        throw std::invalid_argument("MaxSat integer clause weight must be >= 0");
                    }
                    clauses.push_back(problems::WeightedClause::make_soft_int(iw, std::move(lits)));
                } else {
                    const double w = read_scalar_f64(seq[0], "clause weight");
                    if (!std::isfinite(w) || w < 0.0) {
                        throw std::invalid_argument("MaxSat clause weight must be finite and >= 0");
                    }
                    clauses.push_back(problems::WeightedClause::make_soft(w, std::move(lits)));
                }
            }
        }
        nb::gil_scoped_release rel;
        return std::make_unique<problems::MaxSat>(num_vars, clauses, std::move(problem_cfg_copy));
    }

    static std::unique_ptr<PyMaxSatSolver> from_maxcut(int num_vertices, nb::handle edges_obj,
                                                       std::uint64_t seed, problems::MaxSatConfig problem_cfg_copy,
                                                       ga::Config engine_cfg_copy, std::size_t islands,
                                                       std::uint64_t migration_work, bool heterogeneous, bool parallel) {
        std::vector<problems::MaxCutEdge> edges;
        for (nb::handle item : edges_obj) {
            nb::sequence seq;
            if (!nb::try_cast<nb::sequence>(item, seq) || nb::isinstance<nb::str>(item) ||
                (nb::len(seq) != 2 && nb::len(seq) != 3)) {
                throw std::invalid_argument("Each MaxCut edge must be (u, v) or (u, v, weight)");
            }
            const int u = read_exact_int32(seq[0], "MaxCut vertex u");
            const int v = read_exact_int32(seq[1], "MaxCut vertex v");
            if (u < 0 || u >= num_vertices || v < 0 || v >= num_vertices || u == v) {
                throw std::invalid_argument("MaxCut requires distinct vertices in [0, num_vertices)");
            }
            double w = 1.0;
            if (nb::len(seq) == 3) {
                nb::object weight = seq[2];
                std::int64_t iw = 0;
                if (try_read_exact_int64(weight, iw, "edge weight")) {
                    w = static_cast<double>(iw);
                    // INT64_MAX rounds to 2^63. Compare in uint64_t to avoid signed overflow.
                    if (iw > 0 && static_cast<std::uint64_t>(w) != static_cast<std::uint64_t>(iw)) {
                        throw std::invalid_argument("MaxCut integer weight cannot be represented exactly as float64");
                    }
                } else {
                    w = read_scalar_f64(weight, "edge weight");
                }
                if (!std::isfinite(w) || w <= 0.0 || (w * 0.5) * 2.0 != w) {
                    throw std::invalid_argument("MaxCut weight must be finite, positive and exactly divisible by two in float64");
                }
            }
            edges.push_back(problems::MaxCutEdge{u, v, w});
        }
        std::unique_ptr<problems::MaxSat> prob;
        {
            nb::gil_scoped_release rel;
            prob = std::make_unique<problems::MaxSat>(
                problems::MaxSat::from_maxcut(num_vertices, edges, std::move(problem_cfg_copy)));
        }
        return std::make_unique<PyMaxSatSolver>(
            std::move(prob), seed, std::move(engine_cfg_copy), islands, migration_work, heterogeneous, parallel);
    }
};

} // namespace

void bind_combinatorial(nb::module_& m) {
    // --- Combinatorial Configs ---
    nb::enum_<problems::Crossover>(m, "TspCrossover")
        .value("ox", problems::Crossover::ox)
        .value("eax", problems::Crossover::eax)
        .value("gpx2", problems::Crossover::gpx2)
        .value("hybrid", problems::Crossover::hybrid)
        .value("none", problems::Crossover::none);

    nb::class_<problems::TspConfig>(m, "TspConfig")
        .def(nb::init<>())
        .def_rw("crossover", &problems::TspConfig::crossover)
        .def_rw("neighbours", &problems::TspConfig::neighbours)
        .def_rw("relocation", &problems::TspConfig::relocation)
        .def_rw("three_opt", &problems::TspConfig::three_opt)
        .def_rw("alpha_candidates", &problems::TspConfig::alpha_candidates)
        .def_rw("sparse_alpha_candidates", &problems::TspConfig::sparse_alpha_candidates)
        .def_rw("lk_depth", &problems::TspConfig::lk_depth)
        .def_rw("nonseq_four_opt", &problems::TspConfig::nonseq_four_opt)
        .def_rw("incremental_dlb", &problems::TspConfig::incremental_dlb)
        .def_rw("eax_brood", &problems::TspConfig::eax_brood)
        .def_rw("eax_block2", &problems::TspConfig::eax_block2)
        .def_rw("mutation", &problems::TspConfig::mutation);

    nb::class_<problems::VrptwConfig>(m, "VrptwConfig")
        .def(nb::init<>())
        .def_rw("neighbours", &problems::VrptwConfig::neighbours)
        .def_rw("tw_penalty", &problems::VrptwConfig::tw_penalty)
        .def_rw("cap_penalty", &problems::VrptwConfig::cap_penalty)
        .def_rw("local_search", &problems::VrptwConfig::local_search)
        .def_rw("srex_crossover", &problems::VrptwConfig::srex_crossover)
        .def_rw("mutation", &problems::VrptwConfig::mutation);

    nb::class_<problems::CvrpConfig>(m, "CvrpConfig")
        .def(nb::init<>())
        .def_rw("neighbours", &problems::CvrpConfig::neighbours)
        .def_rw("swap_star", &problems::CvrpConfig::swap_star)
        .def_rw("route_pair_swap_star", &problems::CvrpConfig::route_pair_swap_star)
        .def_rw("mutation", &problems::CvrpConfig::mutation)
        .def_rw("penalty_search", &problems::CvrpConfig::penalty_search);

    nb::class_<problems::PfspConfig>(m, "PfspConfig")
        .def(nb::init<>())
        .def_rw("ig_destruction", &problems::PfspConfig::ig_destruction)
        .def_rw("local_search", &problems::PfspConfig::local_search)
        .def_rw("swap_polish", &problems::PfspConfig::swap_polish)
        .def_rw("sjox_crossover", &problems::PfspConfig::sjox_crossover)
        .def_rw("mutation", &problems::PfspConfig::mutation)
        .def_rw("max_ls_passes", &problems::PfspConfig::max_ls_passes);

    nb::class_<problems::GcpConfig>(m, "GcpConfig")
        .def(nb::init<>())
        .def_rw("tabu_steps", &problems::GcpConfig::tabu_steps)
        .def_rw("tabu_base_tenure", &problems::GcpConfig::tabu_base_tenure)
        .def_rw("use_gpx", &problems::GcpConfig::use_gpx)
        .def_rw("local_search", &problems::GcpConfig::local_search)
        .def_rw("mutation", &problems::GcpConfig::mutation);

    nb::class_<problems::QapConfig>(m, "QapConfig")
        .def(nb::init<>())
        .def_rw("tabu_steps", &problems::QapConfig::tabu_steps)
        .def_rw("tabu_tenure", &problems::QapConfig::tabu_tenure)
        .def_rw("mutation", &problems::QapConfig::mutation)
        .def_rw("bls_escapes", &problems::QapConfig::bls_escapes);

    nb::class_<problems::MaxSatConfig>(m, "MaxSatConfig")
        .def(nb::init<>())
        .def_rw("partition_crossover", &problems::MaxSatConfig::partition_crossover)
        .def_rw("walk_noise", &problems::MaxSatConfig::walk_noise)
        .def_rw("tabu_tenure", &problems::MaxSatConfig::tabu_tenure)
        .def_rw("max_flips", &problems::MaxSatConfig::max_flips)
        .def_rw("mutation", &problems::MaxSatConfig::mutation)
        .def_rw("px_exact_block_limit", &problems::MaxSatConfig::px_exact_block_limit);

    nb::class_<problems::MaxSatCost>(m, "MaxSatCost")
        .def_ro("hard_unsat", &problems::MaxSatCost::hard_unsat)
        .def_ro("soft_unsat_int", &problems::MaxSatCost::soft_unsat_int)
        .def_ro("soft_unsat", &problems::MaxSatCost::soft_unsat)
        .def_ro("exact_int", &problems::MaxSatCost::exact_int)
        .def("feasible", &problems::MaxSatCost::feasible);

    // --- TspSolver (configs copied by value under GIL, R1-A02) ---
    nb::class_<PyTspSolver>(m, "TspSolver", "Euclidean TSP memetic solver (GIL-released C++).")
        .def(nb::init<nb::handle, bool, std::uint64_t, problems::TspConfig, ga::Config,
                      std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("coords"),
             nb::arg("integer_distances") = false,
             nb::arg("seed") = 1,
             nb::arg("config") = problems::TspConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyTspSolver::run, nb::arg("budget"))
        .def("evaluate", &PyTspSolver::evaluate, nb::arg("tour"))
        .def_prop_ro("size", [](const PyTspSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("has_best", &PyTspSolver::has_best)
        .def_prop_ro("best_score", &PyTspSolver::best_score)
        .def_prop_ro("best", &PyTspSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyTspSolver::stats);

    // --- VrpTwSolver (configs copied by value under GIL, R1-A02) ---
    nb::class_<PyVrpTwSolver>(m, "VrpTwSolver", "VRPTW memetic solver with exact Split DP (GIL-released C++).")
        .def(nb::init<nb::handle, nb::handle, int, bool, std::uint64_t, problems::VrptwConfig,
                      ga::Config, std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("depot"),
             nb::arg("customers"),
             nb::arg("capacity"),
             nb::arg("integer_distances") = false,
             nb::arg("seed") = 1,
             nb::arg("config") = problems::VrptwConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyVrpTwSolver::run, nb::arg("budget"))
        .def("decoded_solution", &PyVrpTwSolver::decoded_solution)
        .def_prop_ro("size", [](const PyVrpTwSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("has_best", &PyVrpTwSolver::has_best)
        .def_prop_ro("best_score", &PyVrpTwSolver::best_score)
        .def_prop_ro("best", &PyVrpTwSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyVrpTwSolver::stats);

    // --- CvrpSolver (configs copied by value under GIL, R1-A02) ---
    nb::class_<PyCvrpSolver>(m, "CvrpSolver", "CVRP memetic HGS solver with O(n) Split DP & SWAP* (GIL-released C++).")
        .def(nb::init<double, double, nb::handle, int, bool, std::uint64_t, problems::CvrpConfig,
                      ga::Config, std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("depot_x"),
             nb::arg("depot_y"),
             nb::arg("customers"),
             nb::arg("capacity"),
             nb::arg("integer_distances") = false,
             nb::arg("seed") = 1,
             nb::arg("config") = problems::CvrpConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyCvrpSolver::run, nb::arg("budget"))
        .def("decoded_solution", &PyCvrpSolver::decoded_solution)
        .def_prop_ro("size", [](const PyCvrpSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("has_best", &PyCvrpSolver::has_best)
        .def_prop_ro("best_score", &PyCvrpSolver::best_score)
        .def_prop_ro("best", &PyCvrpSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyCvrpSolver::stats);

    // --- PfspSolver (configs copied by value under GIL, R1-A02) ---
    nb::class_<PyPfspSolver>(m, "PfspSolver", "Permutation Flowshop Scheduling (Taillard makespan) solver (GIL-released C++).")
        .def(nb::init<nb::handle, std::uint64_t, problems::PfspConfig, ga::Config,
                      std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("processing_times"),
             nb::arg("seed") = 1,
             nb::arg("config") = problems::PfspConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyPfspSolver::run, nb::arg("budget"))
        .def_prop_ro("size", [](const PyPfspSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("has_best", &PyPfspSolver::has_best)
        .def_prop_ro("best_score", &PyPfspSolver::best_score)
        .def_prop_ro("best", &PyPfspSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyPfspSolver::stats);

    // --- GcpSolver (configs copied by value under GIL, R1-A02) ---
    nb::class_<PyGcpSolver>(m, "GcpSolver", "Graph Coloring (GPX + incremental TabuCol) solver (GIL-released C++).")
        .def(nb::init<int, int, nb::handle, std::uint64_t, problems::GcpConfig, ga::Config,
                      std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("num_vertices"),
             nb::arg("num_colors"),
             nb::arg("edges"),
             nb::arg("seed") = 1,
             nb::arg("config") = problems::GcpConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyGcpSolver::run, nb::arg("budget"))
        .def_prop_ro("size", [](const PyGcpSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("has_best", &PyGcpSolver::has_best)
        .def_prop_ro("best_score", &PyGcpSolver::best_score)
        .def_prop_ro("best", &PyGcpSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyGcpSolver::stats);

    // --- QapSolver (configs copied by value under GIL, R1-A02) ---
    nb::class_<PyQapSolver>(m, "QapSolver", "Quadratic Assignment Problem (Robust Tabu + memetic) solver (GIL-released C++).")
        .def(nb::init<nb::handle, nb::handle, std::uint64_t, problems::QapConfig, ga::Config,
                      std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("flow"),
             nb::arg("dist"),
             nb::arg("seed") = 1,
             nb::arg("config") = problems::QapConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyQapSolver::run, nb::arg("budget"))
        .def_prop_ro("size", [](const PyQapSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("has_best", &PyQapSolver::has_best)
        .def_prop_ro("best_score", &PyQapSolver::best_score)
        .def_prop_ro("best", &PyQapSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyQapSolver::stats);

    // --- MaxSatSolver (configs copied by value under GIL, R1-A02; unified 0D int64 weights, R1-A03) ---
    nb::class_<PyMaxSatSolver>(m, "MaxSatSolver", "Partial Weighted MAX-kSAT & Max-Cut (PX + WalkSAT/Tabu) solver (GIL-released C++).")
        .def(nb::init<int, nb::handle, std::uint64_t, problems::MaxSatConfig, ga::Config,
                      std::size_t, std::uint64_t, bool, bool>(),
             nb::arg("num_vars"),
             nb::arg("clauses"),
             nb::arg("seed") = 1,
             nb::arg("config") = problems::MaxSatConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def_static("from_maxcut", &PyMaxSatSolver::from_maxcut,
             nb::arg("num_vertices"),
             nb::arg("edges"),
             nb::arg("seed") = 1,
             nb::arg("config") = problems::MaxSatConfig{},
             nb::arg("engine_config") = ga::Config{},
             nb::arg("islands") = 1,
             nb::arg("migration_work") = 400000,
             nb::arg("heterogeneous") = true,
             nb::arg("parallel") = false)
        .def("run", &PyMaxSatSolver::run, nb::arg("budget"))
        .def_prop_ro("size", [](const PyMaxSatSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->size(); })
        .def_prop_ro("total_soft_weight", [](const PyMaxSatSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->total_soft_weight(); })
        .def_prop_ro("total_soft_weight_int", [](const PyMaxSatSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->total_soft_weight_int(); })
        .def_prop_ro("is_exact_int", [](const PyMaxSatSolver& s) { ScopedBusyGuard g(s.busy, kCombBusyMsg); return s.problem->is_exact_int(); })
        .def_prop_ro("has_best", &PyMaxSatSolver::has_best)
        .def_prop_ro("best_score", &PyMaxSatSolver::best_score)
        .def_prop_ro("best", &PyMaxSatSolver::best_array, nb::rv_policy::move)
        .def_prop_ro("stats", &PyMaxSatSolver::stats);
}

} // namespace libga_py
