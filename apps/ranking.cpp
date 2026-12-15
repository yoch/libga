#include "problems/ranking.hpp"
#include "ga/surrogate.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <string>

// Input:
//   num_queries num_features top_k
//   For each query q = 0 .. num_queries - 1:
//     num_docs
//     rel_0 f_{0,0} ... f_{0,F-1}
//     ...
//     rel_{D-1} f_{D-1,0} ... f_{D-1,F-1}
// Output:
//   best_ndcg
//   w_0 w_1 ... w_{F-1}
int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 1.0;
        std::uint64_t work = 3000, seed = 1;
        bool fixed = true, json = false;
        std::string solver = "lshade"; // "lshade", "sepcma", "brkga", "bo", "sa-lshade", "sa-sepcma"
        double lo = -1.0, hi = 10.0;

        auto parse_u64 = [](std::string const& s) {
            if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        auto parse_double = [](std::string const& s) {
            if (s.empty()) throw std::invalid_argument("expected number");
            std::size_t pos = 0;
            const double v = std::stod(s, &pos);
            if (pos != s.size() || !std::isfinite(v)) throw std::invalid_argument("expected finite number: " + s);
            return v;
        };

        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            auto val = [&]() {
                if (++i == argc) throw std::invalid_argument("missing option value");
                return std::string(argv[i]);
            };
            if (key == "--seconds") { seconds = parse_double(val()); fixed = false; }
            else if (key == "--work") { work = parse_u64(val()); fixed = true; }
            else if (key == "--seed") seed = parse_u64(val());
            else if (key == "--solver") solver = val();
            else if (key == "--lower") lo = parse_double(val());
            else if (key == "--upper") hi = parse_double(val());
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        int Q, F, top_k;
        if (!(std::cin >> Q >> F >> top_k) || Q < 1 || Q > 100000 || F < 1 || F > 4096 || top_k < 1)
            throw std::invalid_argument("expected: num_queries num_features top_k");
        std::vector<problems::RankingQuery> queries(Q);
        for (int qi = 0; qi < Q; ++qi) {
            int D;
            if (!(std::cin >> D) || D < 1 || D > 100000) throw std::invalid_argument("invalid num_docs");
            queries[qi].num_docs = D;
            queries[qi].relevance.resize(D);
            queries[qi].features.resize(std::size_t(D) * F);
            for (int d = 0; d < D; ++d) {
                if (!(std::cin >> queries[qi].relevance[d])) throw std::invalid_argument("invalid relevance");
                for (int j = 0; j < F; ++j) {
                    if (!(std::cin >> queries[qi].features[std::size_t(d) * F + j]))
                        throw std::invalid_argument("invalid feature");
                }
            }
        }

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        const problems::RankingCalibration problem(std::size_t(F), queries, top_k, lo, hi);

        // Zero-allocation wrapper counting every real evaluate_ndcg() invocation directly at the objective boundary.
        struct CountingRanking {
            const problems::RankingCalibration& inner;
            mutable std::uint64_t real_evals = 0;
            mutable problems::RankingCalibration::Scratch scratch;

            struct Workspace {
                problems::RankingCalibration::Scratch scratch;
                std::vector<double> weights;
                std::uint64_t real_evals = 0;
                Workspace(problems::RankingCalibration::Scratch sc, std::size_t f)
                    : scratch(std::move(sc)), weights(f, 0.0) {}
            };

            explicit CountingRanking(const problems::RankingCalibration& r)
                : inner(r), scratch(r.make_scratch()) {}

            Workspace make_workspace() const { return Workspace(inner.make_scratch(), inner.size()); }
            std::size_t size() const noexcept { return inner.size(); }
            double lower(std::size_t d) const noexcept { return inner.lower(d); }
            double upper(std::size_t d) const noexcept { return inner.upper(d); }

            double evaluate(ga::View<const double> w) const {
                ++real_evals;
                return inner.evaluate_ndcg(w, scratch);
            }

            double decode(ga::View<const double> keys, Workspace& ws) const {
                inner.decode_weights(keys, {ws.weights.data(), ws.weights.size()});
                ++ws.real_evals;
                return inner.evaluate_ndcg({ws.weights.data(), ws.weights.size()}, ws.scratch);
            }
        };

        CountingRanking counted(problem);
        std::vector<double> best_w(F, 1.0);
        double best_ndcg = 0.0;
        std::uint64_t evaluations = 0, surrogate_queries = 0, loop_allocs = 0;

        if (solver == "lshade") {
            ga::real::LShadeConfig lcfg;
            lcfg.init_pop = std::min<std::size_t>(64, std::max<std::size_t>(18, 4 * std::size_t(F)));
            ga::real::LShade<CountingRanking, ga::Objective::maximize> opt(counted, seed, lcfg);
            const auto alloc_before = ga::alloc::current();
            opt.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            ga::copy(opt.best(), {best_w.data(), best_w.size()});
            best_ndcg = opt.best_score();
            evaluations = counted.real_evals;
        } else if (solver == "sepcma") {
            ga::real::SepCmaConfig ccfg;
            ccfg.lambda = std::max<std::size_t>(12, 2 * std::size_t(F));
            ga::real::SepCmaEs<CountingRanking, ga::Objective::maximize> opt(counted, seed, ccfg);
            const auto alloc_before = ga::alloc::current();
            opt.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            ga::copy(opt.best(), {best_w.data(), best_w.size()});
            best_ndcg = opt.best_score();
            evaluations = counted.real_evals;
        } else if (solver == "bo") {
            ga::surrogate::BayesOpt<CountingRanking, ga::Objective::maximize> opt(counted, seed);
            const auto alloc_before = ga::alloc::current();
            opt.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            ga::copy(opt.best(), {best_w.data(), best_w.size()});
            best_ndcg = opt.best_score();
            evaluations = counted.real_evals;
            surrogate_queries = opt.surrogate_queries;
        } else if (solver == "sa-lshade") {
            ga::surrogate::SurrogateLShadeConfig scfg;
            scfg.base.init_pop = std::min<std::size_t>(36, std::max<std::size_t>(14, 2 * std::size_t(F)));
            scfg.pre_candidates = 5;
            ga::surrogate::SurrogateLShade<CountingRanking, ga::Objective::maximize> opt(counted, seed, scfg);
            const auto alloc_before = ga::alloc::current();
            opt.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            ga::copy(opt.best(), {best_w.data(), best_w.size()});
            best_ndcg = opt.best_score();
            evaluations = counted.real_evals;
            surrogate_queries = opt.surrogate_queries;
        } else if (solver == "sa-sepcma") {
            ga::surrogate::SurrogateSepCmaConfig scfg;
            scfg.base.lambda = std::max<std::size_t>(10, std::size_t(F));
            scfg.oversample_factor = 4;
            ga::surrogate::SurrogateSepCmaEs<CountingRanking, ga::Objective::maximize> opt(counted, seed, scfg);
            const auto alloc_before = ga::alloc::current();
            opt.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            ga::copy(opt.best(), {best_w.data(), best_w.size()});
            best_ndcg = opt.best_score();
            evaluations = counted.real_evals;
            surrogate_queries = opt.surrogate_queries;
        } else if (solver == "brkga") {
            using Brkga = ga::real::BrkgaProblem<CountingRanking, ga::Objective::maximize>;
            Brkga brkga(counted);
            ga::Config gcfg;
            gcfg.population = std::max<std::size_t>(24, 3 * std::size_t(F));
            gcfg.diversity = true;
            gcfg.stagnation = 200;
            ga::Engine<Brkga, ga::Objective::maximize> engine(brkga, seed, gcfg);
            const auto alloc_before = ga::alloc::current();
            engine.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            problem.decode_weights(engine.best(), {best_w.data(), best_w.size()});
            best_ndcg = engine.best_score();
            evaluations = engine.workspace().decoder_ws.real_evals;
        } else {
            throw std::invalid_argument("unknown ranking solver: " + solver);
        }

        std::cout << std::setprecision(12) << best_ndcg << '\n';
        for (int j = 0; j < F; ++j) {
            if (j) std::cout << ' ';
            std::cout << best_w[j];
        }
        std::cout << '\n';
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            std::cerr << std::setprecision(17) << "{\"ndcg\":" << best_ndcg
                      << ",\"solver\":\"" << solver << "\""
                      << ",\"elapsed\":" << elapsed
                      << ",\"work\":" << budget.work
                      << ",\"evaluations\":" << evaluations
                      << ",\"surrogate_queries\":" << surrogate_queries
                      << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
