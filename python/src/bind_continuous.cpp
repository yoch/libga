#include "py_common.hpp"

#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libga_py {

namespace {

static constexpr const char* kOptBusyMsg =
    "optimizer is currently busy in another active call or thread (reentrant/concurrent calls are forbidden)";
static constexpr const char* kBudgetBusyMsg =
    "Budget is currently in use by another active solver call";

// Cyclic GC hooks for every binding class owning a Python callable (`prob->func`).
// Allows Python's cycle collector to detect and collect `owner.opt = Opt(owner.method, ...)`
// cycles cleanly (including releasing PyBatchBayesOpt's persistent worker pool).
template<class WrapperT>
int callback_tp_traverse(PyObject* self, visitproc visit, void* arg) {
    Py_VISIT(Py_TYPE(self));
    if (!nb::inst_ready(self)) return 0;
    auto* w = nb::inst_ptr<WrapperT>(self);
    if (w && w->prob && w->prob->func.is_valid()) {
        Py_VISIT(w->prob->func.ptr());
    }
    return 0;
}

template<class WrapperT>
int callback_tp_clear(PyObject* self) {
    if (!nb::inst_ready(self)) return 0;
    auto* w = nb::inst_ptr<WrapperT>(self);
    if (w && w->prob && !w->busy.load(std::memory_order_acquire)) {
        // Release callback reference & any saved exception outside any C++ mutex while GIL is held.
        nb::object old_func = std::move(w->prob->func);
        w->prob->func = nb::none();
        w->prob->bridge.clear_under_gil();
        old_func.reset();
    }
    return 0;
}

template<class WrapperT>
const PyType_Slot kCallbackGcSlots[] = {
    {Py_tp_traverse, reinterpret_cast<void*>(&callback_tp_traverse<WrapperT>)},
    {Py_tp_clear, reinterpret_cast<void*>(&callback_tp_clear<WrapperT>)},
    {0, nullptr},
};

// Helper template unifying Minimize and Maximize C++ engines into a single Python class.
// Declaration order guarantees `eng_min` / `eng_max` are destroyed BEFORE `prob`.
template<template<class, ga::Objective> class EngineT, class ProblemT, class ConfigT>
struct DualEngineHolder {
    std::unique_ptr<ProblemT> prob;
    ga::Objective dir;
    mutable std::atomic<bool> busy{false};
    std::unique_ptr<EngineT<const ProblemT, ga::Objective::minimize>> eng_min;
    std::unique_ptr<EngineT<const ProblemT, ga::Objective::maximize>> eng_max;

    DualEngineHolder(std::unique_ptr<ProblemT> p, std::uint64_t seed, ga::Objective d, ConfigT cfg) :
        prob(std::move(p)), dir(d) {
        if (dir == ga::Objective::minimize) {
            eng_min = std::make_unique<EngineT<const ProblemT, ga::Objective::minimize>>(*prob, seed, std::move(cfg));
        } else {
            eng_max = std::make_unique<EngineT<const ProblemT, ga::Objective::maximize>>(*prob, seed, std::move(cfg));
        }
    }

    template<class Fn>
    decltype(auto) visit(Fn&& fn) {
        if (dir == ga::Objective::minimize) return fn(*eng_min);
        return fn(*eng_max);
    }

    template<class Fn>
    decltype(auto) visit(Fn&& fn) const {
        if (dir == ga::Objective::minimize) return fn(*eng_min);
        return fn(*eng_max);
    }

    template<class Fn>
    decltype(auto) locked_read(Fn&& fn) const {
        ScopedBusyGuard g(busy, kOptBusyMsg);
        return visit(std::forward<Fn>(fn));
    }
};

struct PyLShade : DualEngineHolder<ga::real::LShade, PyContinuousProblem, ga::real::LShadeConfig> {
    using Base = DualEngineHolder<ga::real::LShade, PyContinuousProblem, ga::real::LShadeConfig>;
    PyLShade(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
             ga::Objective objective, ga::real::LShadeConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("LShade requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PySepCmaEs : DualEngineHolder<ga::real::SepCmaEs, PyContinuousProblem, ga::real::SepCmaConfig> {
    using Base = DualEngineHolder<ga::real::SepCmaEs, PyContinuousProblem, ga::real::SepCmaConfig>;
    PySepCmaEs(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
               ga::Objective objective, ga::real::SepCmaConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("SepCmaEs requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PyCovCmaEs : DualEngineHolder<ga::real::CovCmaEs, PyContinuousProblem, ga::real::CovCmaConfig> {
    using Base = DualEngineHolder<ga::real::CovCmaEs, PyContinuousProblem, ga::real::CovCmaConfig>;
    PyCovCmaEs(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
               ga::Objective objective, ga::real::CovCmaConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("CovCmaEs requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

// PowellPolisher has no random state: this adapter drops the seed DualEngineHolder passes to every engine.
template<class ProblemT, ga::Objective Direction>
struct SeedlessPowell : ga::real::PowellPolisher<ProblemT, Direction> {
    SeedlessPowell(ProblemT& problem, std::uint64_t, ga::real::PowellConfig cfg) :
        ga::real::PowellPolisher<ProblemT, Direction>(problem, cfg) {}
};

struct PyPowellPolisher : DualEngineHolder<SeedlessPowell, PyContinuousProblem, ga::real::PowellConfig> {
    using Base = DualEngineHolder<SeedlessPowell, PyContinuousProblem, ga::real::PowellConfig>;
    PyPowellPolisher(nb::object func, nb::handle lower, nb::handle upper,
                     ga::Objective objective, ga::real::PowellConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), 0, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("PowellPolisher requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void seed_from(nb::handle x_obj, nb::handle score_obj) {
        const std::vector<double> x = read_1d_f64(x_obj, "x", true);
        const ga::View<const double> view{x.data(), x.size()};
        if (score_obj.is_none()) {
            ScopedBusyGuard g_opt(busy, kOptBusyMsg);
            visit([&](auto& e) { e.seed_from(view); });
        } else {
            const double score = read_scalar_f64(score_obj, "score");
            ScopedBusyGuard g_opt(busy, kOptBusyMsg);
            visit([&](auto& e) { e.seed_from(view, score); });
        }
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PyBayesOpt : DualEngineHolder<ga::surrogate::BayesOpt, PyContinuousProblem, ga::surrogate::BayesOptConfig> {
    using Base = DualEngineHolder<ga::surrogate::BayesOpt, PyContinuousProblem, ga::surrogate::BayesOptConfig>;
    PyBayesOpt(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
               ga::Objective objective, ga::surrogate::BayesOptConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("BayesOpt requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PySurrogateLShade : DualEngineHolder<ga::surrogate::SurrogateLShade, PyContinuousProblem, ga::surrogate::SurrogateLShadeConfig> {
    using Base = DualEngineHolder<ga::surrogate::SurrogateLShade, PyContinuousProblem, ga::surrogate::SurrogateLShadeConfig>;
    PySurrogateLShade(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
                      ga::Objective objective, ga::surrogate::SurrogateLShadeConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("SurrogateLShade requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PySurrogateSepCmaEs : DualEngineHolder<ga::surrogate::SurrogateSepCmaEs, PyContinuousProblem, ga::surrogate::SurrogateSepCmaConfig> {
    using Base = DualEngineHolder<ga::surrogate::SurrogateSepCmaEs, PyContinuousProblem, ga::surrogate::SurrogateSepCmaConfig>;
    PySurrogateSepCmaEs(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
                        ga::Objective objective, ga::surrogate::SurrogateSepCmaConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        if (func.is_none()) throw std::invalid_argument("SurrogateSepCmaEs requires a callable objective");
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PyConstrainedLShade : DualEngineHolder<ga::constrained::ConstrainedLShade, PyConstrainedProblem, ga::constrained::ConstrainedLShadeConfig> {
    using Base = DualEngineHolder<ga::constrained::ConstrainedLShade, PyConstrainedProblem, ga::constrained::ConstrainedLShadeConfig>;
    PyConstrainedLShade(nb::object func, nb::handle lower, nb::handle upper, std::size_t num_constraints,
                        std::uint64_t seed, ga::Objective objective,
                        ga::constrained::ConstrainedLShadeConfig cfg) :
        Base(make_prob(std::move(func), lower, upper, num_constraints), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyConstrainedProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper,
                                                           std::size_t num_constraints) {
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyConstrainedProblem>(std::move(func), std::move(lo), std::move(hi), num_constraints);
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PyConstrainedBayesOpt : DualEngineHolder<ga::constrained::ConstrainedBayesOpt, PyConstrainedProblem, ga::constrained::ConstrainedBayesOptConfig> {
    using Base = DualEngineHolder<ga::constrained::ConstrainedBayesOpt, PyConstrainedProblem, ga::constrained::ConstrainedBayesOptConfig>;
    PyConstrainedBayesOpt(nb::object func, nb::handle lower, nb::handle upper, std::size_t num_constraints,
                          std::uint64_t seed, ga::Objective objective,
                          ga::constrained::ConstrainedBayesOptConfig cfg) :
        Base(make_prob(std::move(func), lower, upper, num_constraints), seed, objective, std::move(cfg)) {}

    static std::unique_ptr<PyConstrainedProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper,
                                                           std::size_t num_constraints) {
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyConstrainedProblem>(std::move(func), std::move(lo), std::move(hi), num_constraints);
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

struct PyBatchBayesOpt : DualEngineHolder<ga::surrogate::BatchBayesOpt, PyContinuousProblem, ga::surrogate::BatchBayesOptConfig> {
    using Base = DualEngineHolder<ga::surrogate::BatchBayesOpt, PyContinuousProblem, ga::surrogate::BatchBayesOptConfig>;

    PyBatchBayesOpt(nb::object func, nb::handle lower, nb::handle upper, std::uint64_t seed,
                    ga::Objective objective, ga::surrogate::BatchBayesOptConfig cfg) :
        Base(make_prob(std::move(func), lower, upper), seed, objective, std::move(cfg)) {}

    ~PyBatchBayesOpt() {
        // Release GIL while joining any active BatchWorkerPool threads during GC/destruction.
        if (Py_IsInitialized()) {
            nb::gil_scoped_release rel;
            if (eng_min) eng_min->shutdown_pool();
            if (eng_max) eng_max->shutdown_pool();
        }
    }

    static std::unique_ptr<PyContinuousProblem> make_prob(nb::object func, nb::handle lower, nb::handle upper) {
        auto [lo, hi] = read_bounds(lower, upper);
        return std::make_unique<PyContinuousProblem>(std::move(func), std::move(lo), std::move(hi));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        if (prob->func.is_none()) {
            throw std::invalid_argument("BatchBayesOpt.run() requires an objective callable (func was None)");
        }
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }

    void run_parallel(PyBudget& budget, std::size_t num_threads) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        if (prob->func.is_none()) {
            throw std::invalid_argument("BatchBayesOpt.run_parallel() requires an objective callable (func was None)");
        }
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run_parallel(budget.inner, num_threads); }); });
    }

    void shutdown_pool() {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        nb::gil_scoped_release rel;
        visit([](auto& e) { e.shutdown_pool(); });
    }

    Arr2dF64 ask(std::optional<std::size_t> k, PyBudget* budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        OptionalBusyGuard g_bud(budget ? &budget->busy : nullptr, kBudgetBusyMsg);
        const std::size_t d = prob->size();
        const std::size_t k_req = k.has_value() ? *k : visit([](const auto& e) { return e.batch_size(); });
        if (k_req > 256) throw std::invalid_argument("BatchBayesOpt.ask() k must be <= 256");
        std::vector<double> buf(checked_mul_sz(k_req, d, "ask output"), 0.0);
        std::size_t got = 0;
        {
            nb::gil_scoped_release rel;
            got = visit([&](auto& e) {
                return e.ask({buf.data(), buf.size()}, k_req, budget ? &budget->inner : nullptr);
            });
        }
        return make_2d_f64(buf.data(), got, d);
    }

    bool refresh_incumbent() {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        nb::gil_scoped_release rel;
        return visit([](auto& e) { return e.refresh_incumbent(); });
    }

    void cancel_ask() {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        visit([](auto& e) { e.cancel_ask(); });
    }

    nb::tuple ask_async(PyBudget* budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        OptionalBusyGuard g_bud(budget ? &budget->busy : nullptr, kBudgetBusyMsg);
        const std::size_t d = prob->size();
        std::vector<double> buf(d, 0.0);
        ga::surrogate::ProposalToken tok{};
        {
            nb::gil_scoped_release rel;
            tok = visit([&](auto& e) {
                return e.ask_async({buf.data(), buf.size()}, budget ? &budget->inner : nullptr);
            });
        }
        if (!tok.valid()) {
            return nb::make_tuple(tok, nb::none());
        }
        return nb::make_tuple(tok, make_1d_f64(buf.data(), d));
    }

    nb::tuple ask_async_batch(std::size_t k, PyBudget* budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        OptionalBusyGuard g_bud(budget ? &budget->busy : nullptr, kBudgetBusyMsg);
        const std::size_t d = prob->size();
        if (k > 256) throw std::invalid_argument("BatchBayesOpt.ask_async_batch() k must be <= 256");
        std::vector<double> buf(checked_mul_sz(k, d, "ask_async_batch output"), 0.0);
        std::vector<ga::surrogate::ProposalToken> toks(k);
        std::size_t got = 0;
        {
            nb::gil_scoped_release rel;
            got = visit([&](auto& e) {
                return e.ask_async_batch({buf.data(), buf.size()}, {toks.data(), toks.size()}, k,
                                         budget ? &budget->inner : nullptr);
            });
        }
        toks.resize(got);
        return nb::make_tuple(toks, make_2d_f64(buf.data(), got, d));
    }

    ga::surrogate::AsyncTellStatus try_tell(ga::surrogate::ProposalToken tok, nb::handle score_obj) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        const double score = read_scalar_f64(score_obj, "score");
        return visit([&](auto& e) { return e.try_tell(tok, score); });
    }

    void tell_token(ga::surrogate::ProposalToken tok, nb::handle score_obj) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        const double score = read_scalar_f64(score_obj, "score");
        visit([&](auto& e) { e.tell(tok, score); });
    }

    void tell_point(nb::handle x_obj, nb::handle score_obj) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        std::vector<double> x = read_1d_f64(x_obj, "x", false);
        const double score = read_scalar_f64(score_obj, "score");
        visit([&](auto& e) { e.tell({x.data(), x.size()}, score); });
    }

    void tell_batch(nb::handle X_obj, nb::handle scores_obj) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        std::size_t rows = 0, cols = 0;
        std::vector<double> X = read_2d_f64(X_obj, "X", rows, cols, false);
        std::vector<double> scores = read_1d_f64(scores_obj, "scores", false);
        if (cols != prob->size()) {
            throw std::invalid_argument("BatchBayesOpt.tell_batch() X column count (" + std::to_string(cols) +
                                        ") does not match problem dimension (" + std::to_string(prob->size()) + ")");
        }
        if (rows != scores.size()) {
            throw std::invalid_argument("BatchBayesOpt.tell_batch() X rows (" + std::to_string(rows) +
                                        ") does not match scores length (" + std::to_string(scores.size()) + ")");
        }
        visit([&](auto& e) {
            e.tell_batch({X.data(), X.size()}, {scores.data(), scores.size()}, rows);
        });
    }

    bool cancel(ga::surrogate::ProposalToken tok) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        return visit([&](auto& e) { return e.cancel(tok); });
    }

    std::size_t cancel_all_async() {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        return visit([](auto& e) { return e.cancel_all_async(); });
    }

    nb::object active_token_coords(ga::surrogate::ProposalToken tok) const {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ga::View<const double> v = visit([&](const auto& e) { return e.active_token_coords(tok); });
        if (v.data == nullptr || v.size == 0) return nb::none();
        return nb::cast(make_1d_f64(v.data, v.size));
    }
};

struct PyMoeaD {
    std::unique_ptr<PyMultiObjProblem> prob;
    mutable std::atomic<bool> busy{false};
    std::unique_ptr<ga::MoeaD<const PyMultiObjProblem>> eng;

    PyMoeaD(nb::object func, nb::handle lower, nb::handle upper, std::size_t num_objectives,
            std::uint64_t seed, ga::MoeadConfig cfg) {
        auto [lo, hi] = read_bounds(lower, upper);
        prob = std::make_unique<PyMultiObjProblem>(std::move(func), std::move(lo), std::move(hi), num_objectives);
        eng = std::make_unique<ga::MoeaD<const PyMultiObjProblem>>(*prob, seed, std::move(cfg));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { eng->run(budget.inner); });
    }

    std::vector<std::size_t> pareto_indices_unlocked() const {
        const std::size_t pop = eng->population_size();
        const std::size_t m = prob->num_objectives();
        std::vector<std::size_t> nd;
        for (std::size_t i = 0; i < pop; ++i) {
            const auto oi = eng->member_objectives(i);
            bool dominated = false;
            for (std::size_t j = 0; j < pop; ++j) {
                if (i == j) continue;
                const auto oj = eng->member_objectives(j);
                bool all_le = true, any_lt = false;
                for (std::size_t k = 0; k < m; ++k) {
                    if (oj[k] > oi[k]) { all_le = false; break; }
                    if (oj[k] < oi[k]) any_lt = true;
                }
                if (all_le && any_lt) { dominated = true; break; }
            }
            if (!dominated) nd.push_back(i);
        }
        return nd;
    }

    std::vector<std::size_t> pareto_indices() const {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        return pareto_indices_unlocked();
    }

    nb::tuple pareto_front() const {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        const auto idx = pareto_indices_unlocked();
        const std::size_t k = idx.size();
        const std::size_t d = prob->size();
        const std::size_t m = prob->num_objectives();
        std::vector<double> xs(checked_mul_sz(k, d, "pareto_x")), fs(checked_mul_sz(k, m, "pareto_f"));
        for (std::size_t r = 0; r < k; ++r) {
            const auto xi = eng->member(idx[r]);
            const auto fi = eng->member_objectives(idx[r]);
            std::memcpy(xs.data() + r * d, xi.data, d * sizeof(double));
            std::memcpy(fs.data() + r * m, fi.data, m * sizeof(double));
        }
        return nb::make_tuple(make_2d_f64(xs.data(), k, d), make_2d_f64(fs.data(), k, m));
    }
};

struct PySurrogateMoeaD {
    std::unique_ptr<PyMultiObjProblem> prob;
    mutable std::atomic<bool> busy{false};
    std::unique_ptr<ga::surrogate::SurrogateMoeaD<const PyMultiObjProblem>> eng;

    PySurrogateMoeaD(nb::object func, nb::handle lower, nb::handle upper, std::size_t num_objectives,
                     std::uint64_t seed, ga::surrogate::SurrogateMoeadConfig cfg) {
        auto [lo, hi] = read_bounds(lower, upper);
        prob = std::make_unique<PyMultiObjProblem>(std::move(func), std::move(lo), std::move(hi), num_objectives);
        eng = std::make_unique<ga::surrogate::SurrogateMoeaD<const PyMultiObjProblem>>(*prob, seed, std::move(cfg));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { eng->run(budget.inner); });
    }

    nb::tuple pareto_front() const {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        const auto idx = eng->pareto_indices();
        const std::size_t k = idx.size();
        const std::size_t d = prob->size();
        const std::size_t m = prob->num_objectives();
        std::vector<double> xs(checked_mul_sz(k, d, "pareto_x")), fs(checked_mul_sz(k, m, "pareto_f"));
        for (std::size_t r = 0; r < k; ++r) {
            const auto xi = eng->individual(idx[r]);
            const auto fi = eng->objectives(idx[r]);
            std::memcpy(xs.data() + r * d, xi.data, d * sizeof(double));
            std::memcpy(fs.data() + r * m, fi.data, m * sizeof(double));
        }
        return nb::make_tuple(make_2d_f64(xs.data(), k, d), make_2d_f64(fs.data(), k, m));
    }
};

struct PyMapElites {
    std::unique_ptr<PyQDProblem> prob;
    ga::Objective dir;
    mutable std::atomic<bool> busy{false};
    std::unique_ptr<ga::MapElites<const PyQDProblem, ga::Objective::minimize>> eng_min;
    std::unique_ptr<ga::MapElites<const PyQDProblem, ga::Objective::maximize>> eng_max;

    PyMapElites(nb::object func, nb::handle lower, nb::handle upper, std::size_t descriptor_dim,
                std::uint64_t seed, std::size_t bins_per_dim, std::size_t init_batch,
                ga::Objective objective) :
        dir(objective) {
        auto [lo, hi] = read_bounds(lower, upper);
        prob = std::make_unique<PyQDProblem>(std::move(func), std::move(lo), std::move(hi), descriptor_dim);
        if (dir == ga::Objective::minimize) {
            eng_min = std::make_unique<ga::MapElites<const PyQDProblem, ga::Objective::minimize>>(
                *prob, seed, bins_per_dim, init_batch);
        } else {
            eng_max = std::make_unique<ga::MapElites<const PyQDProblem, ga::Objective::maximize>>(
                *prob, seed, bins_per_dim, init_batch);
        }
    }

    template<class Fn>
    decltype(auto) visit(Fn&& fn) {
        if (dir == ga::Objective::minimize) return fn(*eng_min);
        return fn(*eng_max);
    }

    template<class Fn>
    decltype(auto) visit(Fn&& fn) const {
        if (dir == ga::Objective::minimize) return fn(*eng_min);
        return fn(*eng_max);
    }

    template<class Fn>
    decltype(auto) locked_read(Fn&& fn) const {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        return visit(std::forward<Fn>(fn));
    }

    void run(PyBudget& budget) {
        ScopedBusyGuard g_opt(busy, kOptBusyMsg);
        ScopedBusyGuard g_bud(budget.busy, kBudgetBusyMsg);
        run_with_gil_release(prob->bridge, [&] { visit([&](auto& e) { e.run(budget.inner); }); });
    }
};

} // namespace

void bind_continuous(nb::module_& m) {
    // --- Configs ---
    nb::class_<ga::real::LShadeConfig>(m, "LShadeConfig")
        .def(nb::init<>())
        .def_rw("init_pop", &ga::real::LShadeConfig::init_pop)
        .def_rw("min_pop", &ga::real::LShadeConfig::min_pop)
        .def_rw("history_size", &ga::real::LShadeConfig::history_size)
        .def_rw("p_best_rate", &ga::real::LShadeConfig::p_best_rate)
        .def_rw("archive_rate", &ga::real::LShadeConfig::archive_rate)
        .def_rw("lpsr_evaluations", &ga::real::LShadeConfig::lpsr_evaluations);

    nb::class_<ga::real::SepCmaConfig>(m, "SepCmaConfig")
        .def(nb::init<>())
        .def_rw("lambda_", &ga::real::SepCmaConfig::lambda)
        .def_rw("initial_sigma", &ga::real::SepCmaConfig::initial_sigma);

    nb::class_<ga::real::CovCmaConfig>(m, "CovCmaConfig")
        .def(nb::init<>())
        .def_rw("lambda_", &ga::real::CovCmaConfig::lambda)
        .def_rw("initial_sigma", &ga::real::CovCmaConfig::initial_sigma);

    nb::class_<ga::real::PowellConfig>(m, "PowellConfig")
        .def(nb::init<>())
        .def_rw("initial_step", &ga::real::PowellConfig::initial_step)
        .def_rw("tol", &ga::real::PowellConfig::tol)
        .def_rw("max_cycles", &ga::real::PowellConfig::max_cycles);

    nb::class_<ga::surrogate::BayesOptConfig>(m, "BayesOptConfig")
        .def(nb::init<>())
        .def_rw("init_samples", &ga::surrogate::BayesOptConfig::init_samples)
        .def_rw("candidates_per_step", &ga::surrogate::BayesOptConfig::candidates_per_step)
        .def_rw("max_archive", &ga::surrogate::BayesOptConfig::max_archive)
        .def_rw("init_trust_radius", &ga::surrogate::BayesOptConfig::init_trust_radius)
        .def_rw("min_trust_radius", &ga::surrogate::BayesOptConfig::min_trust_radius)
        .def_rw("max_trust_radius", &ga::surrogate::BayesOptConfig::max_trust_radius)
        .def_rw("refit_interval", &ga::surrogate::BayesOptConfig::refit_interval)
        .def_rw("refit_on_improvement", &ga::surrogate::BayesOptConfig::refit_on_improvement)
        .def_rw("ard_refit_interval", &ga::surrogate::BayesOptConfig::ard_refit_interval)
        .def_rw("noisy_observations", &ga::surrogate::BayesOptConfig::noisy_observations);

    nb::class_<ga::surrogate::SurrogateLShadeConfig>(m, "SurrogateLShadeConfig")
        .def(nb::init<>())
        .def_rw("base", &ga::surrogate::SurrogateLShadeConfig::base)
        .def_rw("pre_candidates", &ga::surrogate::SurrogateLShadeConfig::pre_candidates)
        .def_rw("max_archive", &ga::surrogate::SurrogateLShadeConfig::max_archive)
        .def_rw("lcb_kappa", &ga::surrogate::SurrogateLShadeConfig::lcb_kappa)
        .def_rw("epsilon_random", &ga::surrogate::SurrogateLShadeConfig::epsilon_random)
        .def_rw("refit_interval", &ga::surrogate::SurrogateLShadeConfig::refit_interval)
        .def_rw("refit_on_improvement", &ga::surrogate::SurrogateLShadeConfig::refit_on_improvement)
        .def_rw("ard_refit_interval", &ga::surrogate::SurrogateLShadeConfig::ard_refit_interval);

    nb::class_<ga::surrogate::SurrogateSepCmaConfig>(m, "SurrogateSepCmaConfig")
        .def(nb::init<>())
        .def_rw("base", &ga::surrogate::SurrogateSepCmaConfig::base)
        .def_rw("oversample_factor", &ga::surrogate::SurrogateSepCmaConfig::oversample_factor)
        .def_rw("max_archive", &ga::surrogate::SurrogateSepCmaConfig::max_archive)
        .def_rw("lcb_kappa", &ga::surrogate::SurrogateSepCmaConfig::lcb_kappa)
        .def_rw("ard_refit_interval", &ga::surrogate::SurrogateSepCmaConfig::ard_refit_interval);

    nb::class_<ga::constrained::ConstrainedLShadeConfig>(m, "ConstrainedLShadeConfig")
        .def(nb::init<>())
        .def_rw("base", &ga::constrained::ConstrainedLShadeConfig::base);

    nb::class_<ga::constrained::ConstrainedBayesOptConfig>(m, "ConstrainedBayesOptConfig")
        .def(nb::init<>())
        .def_rw("init_samples", &ga::constrained::ConstrainedBayesOptConfig::init_samples)
        .def_rw("candidates_per_step", &ga::constrained::ConstrainedBayesOptConfig::candidates_per_step)
        .def_rw("max_archive", &ga::constrained::ConstrainedBayesOptConfig::max_archive)
        .def_rw("init_trust_radius", &ga::constrained::ConstrainedBayesOptConfig::init_trust_radius)
        .def_rw("min_trust_radius", &ga::constrained::ConstrainedBayesOptConfig::min_trust_radius)
        .def_rw("max_trust_radius", &ga::constrained::ConstrainedBayesOptConfig::max_trust_radius)
        .def_rw("refit_interval", &ga::constrained::ConstrainedBayesOptConfig::refit_interval)
        .def_rw("refit_on_improvement", &ga::constrained::ConstrainedBayesOptConfig::refit_on_improvement)
        .def_rw("use_bilog_constraints", &ga::constrained::ConstrainedBayesOptConfig::use_bilog_constraints)
        .def_rw("ard_refit_interval", &ga::constrained::ConstrainedBayesOptConfig::ard_refit_interval)
        .def_rw("mixed_plateau_weighting", &ga::constrained::ConstrainedBayesOptConfig::mixed_plateau_weighting);

    nb::class_<ga::surrogate::BatchBayesOptConfig>(m, "BatchBayesOptConfig")
        .def(nb::init<>())
        .def_rw("batch_size", &ga::surrogate::BatchBayesOptConfig::batch_size)
        .def_rw("init_samples", &ga::surrogate::BatchBayesOptConfig::init_samples)
        .def_rw("candidates_per_step", &ga::surrogate::BatchBayesOptConfig::candidates_per_step)
        .def_rw("max_archive", &ga::surrogate::BatchBayesOptConfig::max_archive)
        .def_rw("init_trust_radius", &ga::surrogate::BatchBayesOptConfig::init_trust_radius)
        .def_rw("min_trust_radius", &ga::surrogate::BatchBayesOptConfig::min_trust_radius)
        .def_rw("max_trust_radius", &ga::surrogate::BatchBayesOptConfig::max_trust_radius)
        .def_rw("refit_interval", &ga::surrogate::BatchBayesOptConfig::refit_interval)
        .def_rw("refit_on_improvement", &ga::surrogate::BatchBayesOptConfig::refit_on_improvement)
        .def_rw("diversity_penalization", &ga::surrogate::BatchBayesOptConfig::diversity_penalization)
        .def_rw("exclude_history_duplicates", &ga::surrogate::BatchBayesOptConfig::exclude_history_duplicates)
        .def_rw("diversity_mode", &ga::surrogate::BatchBayesOptConfig::diversity_mode)
        .def_rw("ard_refit_interval", &ga::surrogate::BatchBayesOptConfig::ard_refit_interval)
        .def_rw("max_in_flight", &ga::surrogate::BatchBayesOptConfig::max_in_flight)
        .def_rw("persistent_worker_pool", &ga::surrogate::BatchBayesOptConfig::persistent_worker_pool)
        .def_rw("noisy_observations", &ga::surrogate::BatchBayesOptConfig::noisy_observations);

    nb::class_<ga::MoeadConfig>(m, "MoeadConfig")
        .def(nb::init<>())
        .def_rw("subproblems", &ga::MoeadConfig::subproblems)
        .def_rw("neighborhood", &ga::MoeadConfig::neighborhood)
        .def_rw("neighbor_mating_prob", &ga::MoeadConfig::neighbor_mating_prob)
        .def_rw("max_replacements", &ga::MoeadConfig::max_replacements);

    using Variation = ga::surrogate::MoeadVariation;
    nb::enum_<Variation>(m, "MoeadVariation")
        .value("mixed", Variation::mixed)
        .value("sbx", Variation::sbx)
        .value("sbx_single_mutation", Variation::sbx_single_mutation);

    nb::class_<ga::surrogate::SurrogateMoeadConfig>(m, "SurrogateMoeadConfig")
        .def(nb::init<>())
        .def_static("compact_sbx", &ga::surrogate::SurrogateMoeadConfig::compact_sbx,
                    "Favor convergence over front coverage on rugged, low-budget problems.")
        .def_rw("subproblems", &ga::surrogate::SurrogateMoeadConfig::subproblems)
        .def_rw("neighborhood", &ga::surrogate::SurrogateMoeadConfig::neighborhood)
        .def_rw("neighbor_mating_prob", &ga::surrogate::SurrogateMoeadConfig::neighbor_mating_prob)
        .def_rw("max_replacements", &ga::surrogate::SurrogateMoeadConfig::max_replacements)
        .def_rw("pre_candidates", &ga::surrogate::SurrogateMoeadConfig::pre_candidates)
        .def_rw("max_archive", &ga::surrogate::SurrogateMoeadConfig::max_archive)
        .def_rw("lcb_kappa", &ga::surrogate::SurrogateMoeadConfig::lcb_kappa)
        .def_rw("de_f", &ga::surrogate::SurrogateMoeadConfig::de_f)
        .def_rw("de_cr", &ga::surrogate::SurrogateMoeadConfig::de_cr)
        .def_rw("mut_prob", &ga::surrogate::SurrogateMoeadConfig::mut_prob)
        .def_rw("mut_sigma", &ga::surrogate::SurrogateMoeadConfig::mut_sigma)
        .def_rw("refit_interval", &ga::surrogate::SurrogateMoeadConfig::refit_interval)
        .def_rw("refit_on_improvement", &ga::surrogate::SurrogateMoeadConfig::refit_on_improvement)
        .def_rw("use_surrogate_screening", &ga::surrogate::SurrogateMoeadConfig::use_surrogate_screening)
        .def_rw("variation", &ga::surrogate::SurrogateMoeadConfig::variation, nb::for_setter(nb::arg().noconvert()))
        .def_rw("ard_refit_interval", &ga::surrogate::SurrogateMoeadConfig::ard_refit_interval);

    // --- LShade ---
    nb::class_<PyLShade>(m, "LShade", "Self-adaptive Differential Evolution (L-SHADE).",
                         nb::type_slots(kCallbackGcSlots<PyLShade>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective, ga::real::LShadeConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::real::LShadeConfig{})
        .def("run", &PyLShade::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PyLShade& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("has_best", [](const PyLShade& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PyLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("LShade has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("population_size", [](const PyLShade& s) { return s.locked_read([](const auto& e) { return e.population_size(); }); })
        .def_prop_ro("archive_size", [](const PyLShade& s) { return s.locked_read([](const auto& e) { return e.archive_size(); }); })
        .def_prop_ro("best", [](const PyLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("LShade has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- SepCmaEs ---
    nb::class_<PySepCmaEs>(m, "SepCmaEs", "Separable CMA-ES in unit-normalized box coordinates.",
                           nb::type_slots(kCallbackGcSlots<PySepCmaEs>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective, ga::real::SepCmaConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::real::SepCmaConfig{})
        .def("run", &PySepCmaEs::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PySepCmaEs& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("generations", [](const PySepCmaEs& s) { return s.locked_read([](const auto& e) { return e.generations(); }); })
        .def_prop_ro("lambda_", [](const PySepCmaEs& s) { return s.locked_read([](const auto& e) { return e.lambda(); }); })
        .def_prop_ro("sigma", [](const PySepCmaEs& s) { return s.locked_read([](const auto& e) { return e.sigma(); }); })
        .def_prop_ro("has_best", [](const PySepCmaEs& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PySepCmaEs& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("SepCmaEs has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("mean", [](const PySepCmaEs& s) {
            return s.locked_read([](const auto& e) {
                auto v = e.mean();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move)
        .def_prop_ro("best", [](const PySepCmaEs& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("SepCmaEs has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- CovCmaEs ---
    nb::class_<PyCovCmaEs>(m, "CovCmaEs", "Full-covariance CMA-ES for rotated or ill-conditioned problems.",
                           nb::type_slots(kCallbackGcSlots<PyCovCmaEs>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective, ga::real::CovCmaConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::real::CovCmaConfig{})
        .def("run", &PyCovCmaEs::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PyCovCmaEs& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("generations", [](const PyCovCmaEs& s) { return s.locked_read([](const auto& e) { return e.generations(); }); })
        .def_prop_ro("eigen_updates", [](const PyCovCmaEs& s) { return s.locked_read([](const auto& e) { return e.eigen_updates(); }); })
        .def_prop_ro("lambda_", [](const PyCovCmaEs& s) { return s.locked_read([](const auto& e) { return e.lambda(); }); })
        .def_prop_ro("sigma", [](const PyCovCmaEs& s) { return s.locked_read([](const auto& e) { return e.sigma(); }); })
        .def_prop_ro("has_best", [](const PyCovCmaEs& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PyCovCmaEs& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("CovCmaEs has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("mean", [](const PyCovCmaEs& s) {
            return s.locked_read([](const auto& e) {
                auto v = e.mean();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move)
        .def_prop_ro("best", [](const PyCovCmaEs& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("CovCmaEs has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- PowellPolisher ---
    nb::class_<PyPowellPolisher>(m, "PowellPolisher",
                                 "Derivative-free Powell local polisher (deterministic, no seed). "
                                 "Starts from the box centre unless seed_from() is called.",
                                 nb::type_slots(kCallbackGcSlots<PyPowellPolisher>))
        .def(nb::init<nb::object, nb::handle, nb::handle, ga::Objective, ga::real::PowellConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::real::PowellConfig{})
        .def("seed_from", &PyPowellPolisher::seed_from, nb::arg("x"), nb::arg("score") = nb::none(),
             "Start a new round from x. Pass score, the known objective value at x, to save one evaluation.")
        .def("run", &PyPowellPolisher::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PyPowellPolisher& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("converged", [](const PyPowellPolisher& s) { return s.locked_read([](const auto& e) { return e.converged(); }); },
                     "True once the current round has finished: run() then returns immediately until seed_from().")
        .def_prop_ro("has_best", [](const PyPowellPolisher& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PyPowellPolisher& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("PowellPolisher has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best", [](const PyPowellPolisher& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("PowellPolisher has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- BayesOpt ---
    nb::class_<PyBayesOpt>(m, "BayesOpt", "Trust-Region Rank-Warped Matérn-5/2 GP Bayesian Optimizer.",
                           nb::type_slots(kCallbackGcSlots<PyBayesOpt>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective, ga::surrogate::BayesOptConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::surrogate::BayesOptConfig{})
        .def("run", &PyBayesOpt::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("surrogate_queries", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.surrogate_queries; }); })
        .def_prop_ro("gp_fits", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_fits; }); })
        .def_prop_ro("gp_full_fits", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_full_fits(); }); })
        .def_prop_ro("gp_incremental_fits", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_incremental_fits(); }); })
        .def_prop_ro("gp_ready", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_ready(); }); })
        .def_prop_ro("gp_fitted_size", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_fitted_size(); }); })
        .def_prop_ro("has_best", [](const PyBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PyBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("BayesOpt has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best", [](const PyBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("BayesOpt has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- SurrogateLShade ---
    nb::class_<PySurrogateLShade>(m, "SurrogateLShade", "Rank-GP Surrogate-Assisted L-SHADE.",
                                  nb::type_slots(kCallbackGcSlots<PySurrogateLShade>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective, ga::surrogate::SurrogateLShadeConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::surrogate::SurrogateLShadeConfig{})
        .def("run", &PySurrogateLShade::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("surrogate_queries", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.surrogate_queries; }); })
        .def_prop_ro("gp_fits", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.gp_fits; }); })
        .def_prop_ro("gp_full_fits", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.gp_full_fits(); }); })
        .def_prop_ro("gp_incremental_fits", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.gp_incremental_fits(); }); })
        .def_prop_ro("gp_ready", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.gp_ready(); }); })
        .def_prop_ro("has_best", [](const PySurrogateLShade& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PySurrogateLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("SurrogateLShade has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best", [](const PySurrogateLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("SurrogateLShade has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- SurrogateSepCmaEs ---
    nb::class_<PySurrogateSepCmaEs>(m, "SurrogateSepCmaEs", "Rank-GP Surrogate-Assisted Separable CMA-ES.",
                                    nb::type_slots(kCallbackGcSlots<PySurrogateSepCmaEs>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective, ga::surrogate::SurrogateSepCmaConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::surrogate::SurrogateSepCmaConfig{})
        .def("run", &PySurrogateSepCmaEs::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("surrogate_queries", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.surrogate_queries; }); })
        .def_prop_ro("gp_fits", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.gp_fits; }); })
        .def_prop_ro("gp_full_fits", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.gp_full_fits(); }); })
        .def_prop_ro("gp_incremental_fits", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.gp_incremental_fits(); }); })
        .def_prop_ro("gp_ready", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.gp_ready(); }); })
        .def_prop_ro("has_best", [](const PySurrogateSepCmaEs& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PySurrogateSepCmaEs& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("SurrogateSepCmaEs has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best", [](const PySurrogateSepCmaEs& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("SurrogateSepCmaEs has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- ConstrainedLShade ---
    nb::class_<PyConstrainedLShade>(m, "ConstrainedLShade", "Constrained L-SHADE using Deb's feasibility rule (g_k(x) <= 0).",
                                    nb::type_slots(kCallbackGcSlots<PyConstrainedLShade>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::size_t, std::uint64_t, ga::Objective,
                      ga::constrained::ConstrainedLShadeConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"), nb::arg("num_constraints"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::constrained::ConstrainedLShadeConfig{})
        .def("run", &PyConstrainedLShade::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PyConstrainedLShade& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("feasible_evaluations", [](const PyConstrainedLShade& s) { return s.locked_read([](const auto& e) { return e.feasible_evaluations; }); })
        .def_prop_ro("has_best", [](const PyConstrainedLShade& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("has_feasible", [](const PyConstrainedLShade& s) { return s.locked_read([](const auto& e) { return e.has_feasible(); }); })
        .def_prop_ro("best_score", [](const PyConstrainedLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedLShade has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best_violation", [](const PyConstrainedLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedLShade has no best solution yet");
                return e.best_violation();
            });
        })
        .def_prop_ro("best_max_violation", [](const PyConstrainedLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedLShade has no best solution yet");
                return e.best_max_violation();
            });
        })
        .def_prop_ro("best", [](const PyConstrainedLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedLShade has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move)
        .def_prop_ro("best_constraints", [](const PyConstrainedLShade& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedLShade has no best solution yet");
                auto v = e.best_constraints();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- ConstrainedBayesOpt ---
    nb::class_<PyConstrainedBayesOpt>(m, "ConstrainedBayesOpt", "Constrained Trust-Region Bayesian Optimizer (SCBO / Constrained EI).",
                                      nb::type_slots(kCallbackGcSlots<PyConstrainedBayesOpt>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::size_t, std::uint64_t, ga::Objective,
                      ga::constrained::ConstrainedBayesOptConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"), nb::arg("num_constraints"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::constrained::ConstrainedBayesOptConfig{})
        .def("run", &PyConstrainedBayesOpt::run, nb::arg("budget"))
        .def_prop_ro("evaluations", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("feasible_evaluations", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.feasible_evaluations; }); })
        .def_prop_ro("surrogate_queries", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.surrogate_queries; }); })
        .def_prop_ro("gp_fits", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_fits; }); })
        .def_prop_ro("gp_full_fits", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_full_fits(); }); })
        .def_prop_ro("gp_incremental_fits", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_incremental_fits(); }); })
        .def_prop_ro("gp_ready", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_ready(); }); })
        .def_prop_ro("has_best", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("has_feasible", [](const PyConstrainedBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_feasible(); }); })
        .def_prop_ro("best_score", [](const PyConstrainedBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedBayesOpt has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best_violation", [](const PyConstrainedBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedBayesOpt has no best solution yet");
                return e.best_violation();
            });
        })
        .def_prop_ro("best_max_violation", [](const PyConstrainedBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedBayesOpt has no best solution yet");
                return e.best_max_violation();
            });
        })
        .def_prop_ro("best", [](const PyConstrainedBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedBayesOpt has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move)
        .def_prop_ro("best_constraints", [](const PyConstrainedBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("ConstrainedBayesOpt has no best solution yet");
                auto v = e.best_constraints();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- BatchBayesOpt ---
    nb::class_<PyBatchBayesOpt>(m, "BatchBayesOpt",
        "Batch & Asynchronous Token Bayesian Optimizer with persistent worker pool and busy-point conditioning.",
        nb::type_slots(kCallbackGcSlots<PyBatchBayesOpt>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::uint64_t, ga::Objective,
                      ga::surrogate::BatchBayesOptConfig>(),
             nb::arg("func").none(),
             nb::arg("lower"),
             nb::arg("upper"),
             nb::arg("seed") = 1,
             nb::arg("objective") = ga::Objective::minimize,
             nb::arg("config") = ga::surrogate::BatchBayesOptConfig{})
        .def("run", &PyBatchBayesOpt::run, nb::arg("budget"))
        .def("run_parallel", &PyBatchBayesOpt::run_parallel, nb::arg("budget"), nb::arg("num_threads") = 0)
        .def("shutdown_pool", &PyBatchBayesOpt::shutdown_pool)
        .def("ask", &PyBatchBayesOpt::ask, nb::arg("k") = nb::none(), nb::arg("budget") = nb::none())
        .def("cancel_ask", &PyBatchBayesOpt::cancel_ask)
        .def("refresh_incumbent", &PyBatchBayesOpt::refresh_incumbent,
             "With config.noisy_observations: make best / best_score account for the latest observations "
             "(the model holds at most config.max_archive of them). "
             "Call it after the last tell() or after a timed run. Costs one model fit and never changes later proposals.")
        .def("ask_async", &PyBatchBayesOpt::ask_async, nb::arg("budget") = nb::none())
        .def("ask_async_batch", &PyBatchBayesOpt::ask_async_batch, nb::arg("k"), nb::arg("budget") = nb::none())
        .def("try_tell", &PyBatchBayesOpt::try_tell, nb::arg("token"), nb::arg("score"))
        .def("tell", &PyBatchBayesOpt::tell_token, nb::arg("token"), nb::arg("score"))
        .def("tell", &PyBatchBayesOpt::tell_point, nb::arg("x"), nb::arg("score"))
        .def("tell_batch", &PyBatchBayesOpt::tell_batch, nb::arg("X"), nb::arg("scores"))
        .def("cancel", &PyBatchBayesOpt::cancel, nb::arg("token"))
        .def("cancel_all_async", &PyBatchBayesOpt::cancel_all_async)
        .def("token_state", [](const PyBatchBayesOpt& s, ga::surrogate::ProposalToken tok) {
            return s.locked_read([&](const auto& e) { return e.token_state(tok); });
        }, nb::arg("token"))
        .def("is_token_active", [](const PyBatchBayesOpt& s, ga::surrogate::ProposalToken tok) {
            return s.locked_read([&](const auto& e) { return e.is_token_active(tok); });
        }, nb::arg("token"))
        .def("active_token_coords", &PyBatchBayesOpt::active_token_coords, nb::arg("token"))
        .def_prop_ro("evaluations", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("internal_evaluations", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.internal_evaluations; }); })
        .def_prop_ro("external_observations", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.external_observations; }); })
        .def_prop_ro("eval_attempts", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.eval_attempts; }); })
        .def_prop_ro("eval_succeeded", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.eval_succeeded; }); })
        .def_prop_ro("eval_failed", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.eval_failed; }); })
        .def_prop_ro("batches_completed", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.batches_completed; }); })
        .def_prop_ro("surrogate_queries", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.surrogate_queries; }); })
        .def_prop_ro("gp_fits", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_fits; }); })
        .def_prop_ro("gp_full_fits", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_full_fits(); }); })
        .def_prop_ro("gp_incremental_fits", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_incremental_fits(); }); })
        .def_prop_ro("gp_ready", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.gp_ready(); }); })
        .def_prop_ro("batch_size", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.batch_size(); }); })
        .def_prop_ro("max_in_flight", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.max_in_flight(); }); })
        .def_prop_ro("async_in_flight", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_in_flight(); }); })
        .def_prop_ro("async_available_slots", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_available_slots(); }); })
        .def_prop_ro("has_active_async", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_active_async(); }); })
        .def_prop_ro("has_active_external", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_active_external(); }); })
        .def_prop_ro("has_pending_internal", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_pending_internal(); }); })
        .def_prop_ro("has_active_pool", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_active_pool(); }); })
        .def_prop_ro("pool_worker_count", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.pool_worker_count(); }); })
        .def_prop_ro("pool_spawns", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.pool_spawns; }); })
        .def_prop_ro("pool_reuses", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.pool_reuses; }); })
        .def_prop_ro("async_proposals_issued", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_proposals_issued; }); })
        .def_prop_ro("async_completions", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_completions; }); })
        .def_prop_ro("async_cancellations", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_cancellations; }); })
        .def_prop_ro("async_stale_ignored", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_stale_ignored; }); })
        .def_prop_ro("async_busy_conditionings", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.async_busy_conditionings; }); })
        .def_prop_ro("busy_schur_updates_completed", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.busy_schur_updates_completed; }); })
        .def_prop_ro("diversity_mode", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.diversity_mode(); }); })
        .def_prop_ro("trust_radius", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.trust_radius(); }); })
        .def_prop_ro("instance_id", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.instance_id(); }); })
        .def_prop_ro("has_best", [](const PyBatchBayesOpt& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PyBatchBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("BatchBayesOpt has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best", [](const PyBatchBayesOpt& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("BatchBayesOpt has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);

    // --- MoeaD ---
    nb::class_<PyMoeaD>(m, "MoeaD", "Multi-Objective Evolutionary Algorithm based on Decomposition (MOEA/D).",
                        nb::type_slots(kCallbackGcSlots<PyMoeaD>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::size_t, std::uint64_t, ga::MoeadConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"), nb::arg("num_objectives"),
             nb::arg("seed") = 1,
             nb::arg("config") = ga::MoeadConfig{})
        .def("run", &PyMoeaD::run, nb::arg("budget"))
        .def("pareto_indices", &PyMoeaD::pareto_indices)
        .def("pareto_front", &PyMoeaD::pareto_front)
        .def("member", [](const PyMoeaD& s, std::size_t i) {
            ScopedBusyGuard g(s.busy, kOptBusyMsg);
            auto v = s.eng->member(i);
            return make_1d_f64(v.data, v.size);
        }, nb::arg("index"))
        .def("member_objectives", [](const PyMoeaD& s, std::size_t i) {
            ScopedBusyGuard g(s.busy, kOptBusyMsg);
            auto v = s.eng->member_objectives(i);
            return make_1d_f64(v.data, v.size);
        }, nb::arg("index"))
        .def_prop_ro("evaluations", [](const PyMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->evaluations; })
        .def_prop_ro("population_size", [](const PyMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->population_size(); })
        .def_prop_ro("ideal_point", [](const PyMoeaD& s) {
            ScopedBusyGuard g(s.busy, kOptBusyMsg);
            auto v = s.eng->ideal_point();
            return make_1d_f64(v.data, v.size);
        }, nb::rv_policy::move);

    // --- SurrogateMoeaD ---
    nb::class_<PySurrogateMoeaD>(m, "SurrogateMoeaD", "Surrogate-Assisted MOEA/D (SA-MOEA/D) with M independent Rank-GPs.",
                                 nb::type_slots(kCallbackGcSlots<PySurrogateMoeaD>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::size_t, std::uint64_t,
                      ga::surrogate::SurrogateMoeadConfig>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"), nb::arg("num_objectives"),
             nb::arg("seed") = 1,
             nb::arg("config") = ga::surrogate::SurrogateMoeadConfig{})
        .def("run", &PySurrogateMoeaD::run, nb::arg("budget"))
        .def("pareto_indices", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->pareto_indices(); })
        .def("pareto_front", &PySurrogateMoeaD::pareto_front)
        .def("individual", [](const PySurrogateMoeaD& s, std::size_t i) {
            ScopedBusyGuard g(s.busy, kOptBusyMsg);
            auto v = s.eng->individual(i);
            return make_1d_f64(v.data, v.size);
        }, nb::arg("index"))
        .def("objectives", [](const PySurrogateMoeaD& s, std::size_t i) {
            ScopedBusyGuard g(s.busy, kOptBusyMsg);
            auto v = s.eng->objectives(i);
            return make_1d_f64(v.data, v.size);
        }, nb::arg("index"))
        .def_prop_ro("evaluations", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->evaluations; })
        .def_prop_ro("population_size", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->population_size(); })
        .def_prop_ro("num_objectives", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->num_objectives(); })
        .def_prop_ro("surrogate_queries", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->surrogate_queries; })
        .def_prop_ro("gp_fits", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->gp_fits; })
        .def_prop_ro("gp_full_fits", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->gp_full_fits(); })
        .def_prop_ro("gp_incremental_fits", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->gp_incremental_fits(); })
        .def_prop_ro("gp_ready", [](const PySurrogateMoeaD& s) { ScopedBusyGuard g(s.busy, kOptBusyMsg); return s.eng->gp_ready(); })
        .def_prop_ro("ideal", [](const PySurrogateMoeaD& s) {
            ScopedBusyGuard g(s.busy, kOptBusyMsg);
            auto v = s.eng->ideal();
            return make_1d_f64(v.data, v.size);
        }, nb::rv_policy::move);

    // --- MapElites ---
    nb::class_<PyMapElites>(m, "MapElites", "MAP-Elites Quality-Diversity archive optimizer.",
                            nb::type_slots(kCallbackGcSlots<PyMapElites>))
        .def(nb::init<nb::object, nb::handle, nb::handle, std::size_t, std::uint64_t, std::size_t, std::size_t, ga::Objective>(),
             nb::arg("func"), nb::arg("lower"), nb::arg("upper"), nb::arg("descriptor_dim"),
             nb::arg("seed") = 1,
             nb::arg("bins_per_dim") = 10,
             nb::arg("init_batch") = 64,
             nb::arg("objective") = ga::Objective::minimize)
        .def("run", &PyMapElites::run, nb::arg("budget"))
        .def("cell_occupied", [](const PyMapElites& s, std::size_t c) { return s.locked_read([&](const auto& e) { return e.cell_occupied(c); }); }, nb::arg("cell"))
        .def("cell_fitness", [](const PyMapElites& s, std::size_t c) { return s.locked_read([&](const auto& e) { return e.cell_fitness(c); }); }, nb::arg("cell"))
        .def("cell_genome", [](const PyMapElites& s, std::size_t c) {
            return s.locked_read([&](const auto& e) {
                auto v = e.cell_genome(c);
                return make_1d_f64(v.data, v.size);
            });
        }, nb::arg("cell"))
        .def("qd_score", [](const PyMapElites& s, double floor_offset) {
            return s.locked_read([&](const auto& e) { return e.qd_score(floor_offset); });
        }, nb::arg("floor_offset") = 0.0)
        .def_prop_ro("evaluations", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.evaluations; }); })
        .def_prop_ro("updates", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.updates; }); })
        .def_prop_ro("capacity", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.capacity(); }); })
        .def_prop_ro("filled_cells", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.filled_cells(); }); })
        .def_prop_ro("coverage", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.coverage(); }); })
        .def_prop_ro("active_cells", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.active_cells(); }); })
        .def_prop_ro("has_best", [](const PyMapElites& s) { return s.locked_read([](const auto& e) { return e.has_best(); }); })
        .def_prop_ro("best_score", [](const PyMapElites& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("MapElites has no best solution yet");
                return e.best_score();
            });
        })
        .def_prop_ro("best", [](const PyMapElites& s) {
            return s.locked_read([](const auto& e) {
                if (!e.has_best()) throw std::logic_error("MapElites has no best solution yet");
                auto v = e.best();
                return make_1d_f64(v.data, v.size);
            });
        }, nb::rv_policy::move);
}

} // namespace libga_py
