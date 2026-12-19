#include "py_common.hpp"

#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/surrogate.hpp"

#include <chrono>
#include <sstream>

namespace libga_py {

void bind_core(nb::module_& m) {
    nb::enum_<ga::Objective>(m, "Objective", "Optimization direction")
        .value("minimize", ga::Objective::minimize)
        .value("maximize", ga::Objective::maximize);

    nb::enum_<ga::surrogate::TargetTransform>(m, "TargetTransform", "Rank-GP target transformation")
        .value("rank_normal", ga::surrogate::TargetTransform::rank_normal)
        .value("standardized", ga::surrogate::TargetTransform::standardized)
        .value("bilog_standardized", ga::surrogate::TargetTransform::bilog_standardized);

    nb::enum_<ga::surrogate::BatchDiversityMode>(m, "BatchDiversityMode", "Batch diversity / busy-point conditioning mode")
        .value("posterior_schur", ga::surrogate::BatchDiversityMode::posterior_schur)
        .value("prior_kernel", ga::surrogate::BatchDiversityMode::prior_kernel)
        .value("none", ga::surrogate::BatchDiversityMode::none);

    nb::enum_<ga::surrogate::AsyncTokenState>(m, "AsyncTokenState", "Asynchronous proposal token lifecycle state")
        .value("invalid", ga::surrogate::AsyncTokenState::invalid)
        .value("active", ga::surrogate::AsyncTokenState::active)
        .value("completed", ga::surrogate::AsyncTokenState::completed)
        .value("cancelled", ga::surrogate::AsyncTokenState::cancelled)
        .value("retired", ga::surrogate::AsyncTokenState::retired);

    nb::enum_<ga::surrogate::AsyncTellStatus>(m, "AsyncTellStatus", "Return status of BatchBayesOpt.try_tell()")
        .value("accepted", ga::surrogate::AsyncTellStatus::accepted)
        .value("already_completed", ga::surrogate::AsyncTellStatus::already_completed)
        .value("cancelled", ga::surrogate::AsyncTellStatus::cancelled)
        .value("retired", ga::surrogate::AsyncTellStatus::retired);

    // Immutable, hashable process-local correlation token (read-only fields preserve Python dict/set invariants).
    nb::class_<ga::surrogate::ProposalToken>(m, "ProposalToken",
        "Immutable process-local monotonic correlation token for asynchronous Ask/Tell proposals.")
        .def("__init__", [](ga::surrogate::ProposalToken* self, std::uint64_t batch_id, std::uint32_t slot,
                            std::uint64_t generation, std::uint64_t owner_id) {
            new (self) ga::surrogate::ProposalToken{batch_id, slot, generation, owner_id};
        },
             nb::arg("batch_id") = 0,
             nb::arg("slot") = 0,
             nb::arg("generation") = 0,
             nb::arg("owner_id") = 0)
        .def_ro("batch_id", &ga::surrogate::ProposalToken::batch_id)
        .def_ro("slot", &ga::surrogate::ProposalToken::slot)
        .def_ro("generation", &ga::surrogate::ProposalToken::generation)
        .def_ro("owner_id", &ga::surrogate::ProposalToken::owner_id)
        .def("valid", &ga::surrogate::ProposalToken::valid)
        .def("__bool__", &ga::surrogate::ProposalToken::valid)
        .def("__eq__", &ga::surrogate::ProposalToken::operator==)
        .def("__ne__", &ga::surrogate::ProposalToken::operator!=)
        .def("__hash__", [](const ga::surrogate::ProposalToken& t) {
            std::uint64_t h = ga::mix64(t.owner_id);
            h ^= ga::mix64(t.batch_id + 0x9e3779b97f4a7c15ULL);
            h ^= ga::mix64(t.generation + 0xbf58476d1ce4e5b9ULL);
            h ^= ga::mix64(static_cast<std::uint64_t>(t.slot) + 0x94d049bb133111ebULL);
            return static_cast<Py_hash_t>(h);
        })
        .def("__repr__", [](const ga::surrogate::ProposalToken& t) {
            std::ostringstream oss;
            oss << "ProposalToken(owner_id=" << t.owner_id
                << ", batch_id=" << t.batch_id
                << ", slot=" << t.slot
                << ", generation=" << t.generation
                << ", valid=" << (t.valid() ? "True" : "False") << ")";
            return oss.str();
        });

    nb::class_<ga::constrained::FeasibleMetrics>(m, "FeasibleMetrics",
        "Overflow-safe feasibility & objective metrics for constrained optimization.")
        .def(nb::init<>())
        .def_ro("obj", &ga::constrained::FeasibleMetrics::obj)
        .def_ro("max_viol", &ga::constrained::FeasibleMetrics::max_viol)
        .def_ro("sum_viol", &ga::constrained::FeasibleMetrics::sum_viol)
        .def_ro("feasible", &ga::constrained::FeasibleMetrics::feasible)
        .def("__repr__", [](const ga::constrained::FeasibleMetrics& fm) {
            std::ostringstream oss;
            oss << "FeasibleMetrics(obj=" << fm.obj
                << ", feasible=" << (fm.feasible ? "True" : "False")
                << ", max_viol=" << fm.max_viol
                << ", sum_viol=" << fm.sum_viol << ")";
            return oss.str();
        });

    nb::class_<PyBudget>(m, "Budget",
        "Work-unit and/or cooperative wall-clock execution budget (guarded against concurrent use).")
        .def("__init__", [](PyBudget* self, std::uint64_t limit) {
            new (self) PyBudget(ga::Budget(limit));
        }, nb::arg("limit"), "Create a deterministic fixed-work budget (zero clock reads).")
        .def_static("from_seconds", [](double seconds) {
            return std::make_unique<PyBudget>(ga::Budget(ga::Budget::Clock::now(), seconds));
        }, nb::arg("seconds"), "Create a cooperative wall-clock time budget starting now.")
        .def_static("combined", [](std::uint64_t limit, double seconds) {
            ga::Budget b(ga::Budget::Clock::now(), seconds);
            return std::make_unique<PyBudget>(b.slice(limit, seconds));
        }, nb::arg("limit"), nb::arg("seconds"),
           "Create a combined work-limit and cooperative wall-clock time budget.")
        .def_prop_rw("work",
            [](const PyBudget& b) {
                ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
                return b.inner.work;
            },
            [](PyBudget& b, std::uint64_t w) {
                ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
                b.inner.work = w;
            })
        .def_prop_ro("limit", [](const PyBudget& b) {
            ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
            return b.inner.limit();
        })
        .def_prop_ro("is_timed", [](const PyBudget& b) {
            ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
            return b.inner.is_timed();
        })
        .def_prop_ro("remaining", [](const PyBudget& b) {
            ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
            return b.inner.remaining();
        })
        .def_prop_ro("seconds_left", [](const PyBudget& b) {
            ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
            return b.inner.seconds_left();
        })
        .def("stopped", [](PyBudget& b) {
            ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
            return b.inner.stopped();
        })
        .def("slice", [](PyBudget& b, std::uint64_t max_slice, double max_seconds) {
            ScopedBusyGuard g(b.busy, "Budget is currently in use by an active solver call");
            return std::make_unique<PyBudget>(b.inner.slice(max_slice, max_seconds));
        }, nb::arg("max_slice"), nb::arg("max_seconds") = std::numeric_limits<double>::infinity())
        .def("absorb", [](PyBudget& b, const PyBudget& child) {
            if (&b == &child) throw std::invalid_argument("Budget cannot absorb itself");
            ScopedBusyGuard g1(b.busy, "Budget is currently in use by an active solver call");
            ScopedBusyGuard g2(child.busy, "Child Budget is currently in use by an active solver call");
            b.inner.absorb(child.inner);
        }, nb::arg("child"))
        .def("__repr__", [](const PyBudget& b) {
            if (b.busy.load(std::memory_order_acquire)) {
                return std::string("Budget(<busy>)");
            }
            std::ostringstream oss;
            oss << "Budget(work=" << b.inner.work << ", limit=" << b.inner.limit()
                << ", is_timed=" << (b.inner.is_timed() ? "True" : "False") << ")";
            return oss.str();
        });

    nb::class_<ga::Config>(m, "EngineConfig", "Configuration for memetic Engine<Problem>.")
        .def(nb::init<>())
        .def_rw("population", &ga::Config::population)
        .def_rw("tournament", &ga::Config::tournament)
        .def_rw("diversity", &ga::Config::diversity)
        .def_rw("crowding", &ga::Config::crowding)
        .def_rw("renewal", &ga::Config::renewal)
        .def_rw("stagnation", &ga::Config::stagnation)
        .def_rw("elite_fraction", &ga::Config::elite_fraction)
        .def_rw("diversity_weight", &ga::Config::diversity_weight);

    nb::class_<ga::IslandConfig>(m, "IslandConfig", "Configuration for multi-island IslandEngine<Problem>.")
        .def(nb::init<>())
        .def_rw("islands", &ga::IslandConfig::islands)
        .def_rw("migration_work", &ga::IslandConfig::migration_work)
        .def_rw("base", &ga::IslandConfig::base)
        .def_rw("heterogeneous", &ga::IslandConfig::heterogeneous);

    nb::class_<ga::Stats>(m, "Stats", "Evolutionary engine statistics.")
        .def(nb::init<>())
        .def_ro("children", &ga::Stats::children)
        .def_ro("accepted", &ga::Stats::accepted)
        .def_ro("duplicates", &ga::Stats::duplicates)
        .def_ro("renewals", &ga::Stats::renewals)
        .def_ro("improvements", &ga::Stats::improvements)
        .def_ro("migrations", &ga::Stats::migrations)
        .def("__repr__", [](const ga::Stats& s) {
            std::ostringstream oss;
            oss << "Stats(children=" << s.children
                << ", accepted=" << s.accepted
                << ", improvements=" << s.improvements
                << ", renewals=" << s.renewals
                << ", migrations=" << s.migrations << ")";
            return oss.str();
        });
}

} // namespace libga_py
