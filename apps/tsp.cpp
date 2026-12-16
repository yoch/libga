#include "problems/tsp.hpp"
#ifndef GA_CODINGAME
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include "problems/historical_tsp.hpp"
#endif
#include <cstdlib>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 4.8;
        std::uint64_t seed = 1, work = 0;
        bool fixed = false, integer = false;
        ga::Config config;
        config.population = 48;
        config.crowding = true;
        config.diversity = false;
        config.renewal = true;
        config.stagnation = 360;
        config.tournament = 2;
        problems::TspConfig tsp_config;
#ifndef GA_CODINGAME
        bool json = false;
        std::string mode = "ga";
        std::size_t islands = 1;
        std::uint64_t migration_work = 400000;
        auto parse_u64 = [](std::string const& s) {
            if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        auto parse_int = [](std::string const& s) {
            if (s.empty()) throw std::invalid_argument("expected integer");
            std::size_t pos = 0;
            const int v = std::stoi(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected integer: " + s);
            return v;
        };
        auto parse_double = [](std::string const& s) {
            if (s.empty()) throw std::invalid_argument("expected number");
            std::size_t pos = 0;
            const double v = std::stod(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected number: " + s);
            return v;
        };
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            auto value = [&]() {
                if (++i == argc) throw std::invalid_argument("missing option value");
                return std::string(argv[i]);
            };
            if (key == "--seconds") seconds = parse_double(value());
            else if (key == "--work") { work = parse_u64(value()); fixed = true; }
            else if (key == "--seed") seed = parse_u64(value());
            else if (key == "--mode") mode = value();
            else if (key == "--islands") islands = std::size_t(parse_u64(value()));
            else if (key == "--migration-work") migration_work = parse_u64(value());
            else if (key == "--crossover") {
                auto c = value();
                if (c == "ox") tsp_config.crossover = problems::Crossover::ox;
                else if (c == "eax") tsp_config.crossover = problems::Crossover::eax;
                else if (c == "gpx2") tsp_config.crossover = problems::Crossover::gpx2;
                else if (c == "hybrid") tsp_config.crossover = problems::Crossover::hybrid;
                else if (c == "none") tsp_config.crossover = problems::Crossover::none;
                else throw std::invalid_argument("crossover");
            }
            else if (key == "--tournament") config.tournament = std::size_t(parse_u64(value()));
            else if (key == "--population") config.population = std::size_t(parse_u64(value()));
            else if (key == "--neighbours") tsp_config.neighbours = parse_int(value());
            else if (key == "--mutation") tsp_config.mutation = parse_double(value());
            else if (key == "--stagnation") config.stagnation = parse_u64(value());
            else if (key == "--brood") tsp_config.eax_brood = parse_int(value());
            else if (key == "--no-block2") tsp_config.eax_block2 = false;
            else if (key == "--no-diversity") config.diversity = false;
            else if (key == "--no-renewal") config.renewal = false;
            else if (key == "--renewal") config.renewal = true;
            else if (key == "--diversity") { config.diversity = true; config.crowding = false; }
            else if (key == "--crowding") { config.crowding = true; config.diversity = false; }
            else if (key == "--no-crowding") config.crowding = false;
            else if (key == "--three-opt") tsp_config.three_opt = parse_int(value());
            else if (key == "--lk-depth") tsp_config.lk_depth = parse_int(value());
            else if (key == "--no-nonseq") tsp_config.nonseq_four_opt = false;
            else if (key == "--no-inc-dlb") tsp_config.incremental_dlb = false;
            else if (key == "--no-alpha") tsp_config.alpha_candidates = false;
            else if (key == "--alpha") tsp_config.alpha_candidates = true;
            else if (key == "--no-relocation") tsp_config.relocation = false;
            else if (key == "--integer") integer = true;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }
        if (islands < 1 || islands > 64 || migration_work < 1)
            throw std::invalid_argument("invalid island configuration");
#else
        (void)argc; (void)argv;
#endif
        if (config.tournament < 1 || config.tournament > 10000 ||
            config.population < 2 || config.population > 3000 ||
            (config.renewal && config.stagnation < 1) ||
            tsp_config.neighbours < 1 || tsp_config.neighbours > 1000 ||
            tsp_config.three_opt < 0 || tsp_config.three_opt > 1000 ||
            tsp_config.lk_depth < 0 || tsp_config.lk_depth > 7 ||
            tsp_config.eax_brood < 1 || tsp_config.eax_brood > 32 ||
            !std::isfinite(seconds) || seconds < 0 || seconds > 3600 ||
            !std::isfinite(tsp_config.mutation) || tsp_config.mutation < 0 || tsp_config.mutation > 1)
            throw std::invalid_argument("invalid configuration");
        int n;
        if (!(std::cin >> n) || n < 1 || n > problems::Tsp::MAX_CITIES)
            throw std::invalid_argument("expected 1..MAX_CITIES cities");
        std::vector<problems::Point> points(n);
        for (auto& p : points)
            if (!(std::cin >> p.x >> p.y) || !std::isfinite(p.x) || !std::isfinite(p.y) ||
                std::abs(p.x) > 1e100 || std::abs(p.y) > 1e100)
                throw std::invalid_argument("invalid coordinates");
        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        problems::Tsp problem(points, integer, tsp_config);
        std::vector<int> best(n);
#ifndef GA_CODINGAME
        double best_score = INFINITY;
        ga::Stats stats;
        problems::TspStats tstats;
        auto allocations_before = ga::alloc::current(), loop_allocations = std::uint64_t(0);
        if (mode == "historical") {
            ga::Random rng(seed); problems::HistoricalWorkspace workspace(n); allocations_before = ga::alloc::current();
            best_score = problems::historical_tsp(problem, {best.data(), best.size()}, rng, budget, stats.children, workspace);
            tstats.opt_attempts = budget.work;
            loop_allocations = ga::alloc::current() - allocations_before;
        } else if (mode == "local") {
            ga::Random rng(seed); std::vector<int> candidate(n); std::size_t restarts = 0;
            auto ws = problem.make_workspace();
            allocations_before = ga::alloc::current();
            do {
                problem.initialize({candidate.data(), candidate.size()}, ws, rng, restarts++);
                double cost = problem.evaluate({candidate.data(), candidate.size()});
                problem.improve({candidate.data(), candidate.size()}, cost, ws, rng, budget);
                cost = problem.evaluate({candidate.data(), candidate.size()});
                if (cost < best_score) { best_score = cost; best = candidate; ++stats.improvements; }
                ++stats.children;
            } while (!budget.stopped() && budget.tick());
            tstats = ws.stats;
            loop_allocations = ga::alloc::current() - allocations_before;
        } else if (mode != "ga") throw std::invalid_argument("mode");
        if (mode == "ga") {
            if (islands > 1) {
                ga::IslandConfig icfg;
                icfg.islands = islands;
                icfg.migration_work = migration_work;
                icfg.base = config;
                ga::IslandEngine<problems::Tsp> iengine(problem, seed, icfg);
                allocations_before = ga::alloc::current();
                iengine.run(budget);
                loop_allocations = ga::alloc::current() - allocations_before;
                ga::copy(iengine.best(), {best.data(), best.size()});
                best_score = iengine.best_score();
                stats = iengine.stats;
                for (std::size_t m = 0; m < iengine.island_count(); ++m) {
                    const auto& s = iengine.island(m).workspace().stats;
                    tstats.opt_attempts += s.opt_attempts; tstats.opt_moves += s.opt_moves;
                    tstats.three_attempts += s.three_attempts; tstats.three_moves += s.three_moves;
                    for (int t = 0; t < 4; ++t) tstats.three_types[t] += s.three_types[t];
                    tstats.lk_moves += s.lk_moves; tstats.nonseq_moves += s.nonseq_moves;
                    tstats.eax_cycles += s.eax_cycles; tstats.repairs += s.repairs;
                    tstats.repair_aborts += s.repair_aborts;
                    tstats.gpx_calls += s.gpx_calls; tstats.gpx_success += s.gpx_success;
                    tstats.gpx_components += s.gpx_components; tstats.block2_uses += s.block2_uses;
                }
            } else {
                ga::Engine<problems::Tsp> engine(problem, seed, config);
                allocations_before = ga::alloc::current();
                engine.run(budget);
                loop_allocations = ga::alloc::current() - allocations_before;
                ga::copy(engine.best(), {best.data(), best.size()});
                best_score = engine.best_score();
                stats = engine.stats;
                tstats = engine.workspace().stats;
            }
        }
        if (!problem.valid({best.data(), best.size()})) throw std::logic_error("invalid output tour");
#else
        ga::Engine<const problems::Tsp> engine(problem, seed, config);
        engine.run(budget);
        ga::copy(engine.best(), {best.data(), best.size()});
        if (!problem.valid({best.data(), best.size()}, engine.workspace())) throw std::logic_error("invalid output tour");
#endif
        for (auto v : best) std::cout << v << ' ';
        std::cout << 0 << '\n'; std::cout.flush();
#ifndef GA_CODINGAME
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            std::cerr << std::setprecision(17) << "{\"length\":" << best_score << ",\"elapsed\":" << elapsed
                << ",\"sparse\":" << (problem.is_sparse() ? "true" : "false")
                << ",\"work\":" << budget.work << ",\"children\":" << stats.children
                << ",\"accepted\":" << stats.accepted << ",\"duplicates\":" << stats.duplicates
                << ",\"renewals\":" << stats.renewals << ",\"improvements\":" << stats.improvements
                << ",\"migrations\":" << stats.migrations
                << ",\"opt_attempts\":" << tstats.opt_attempts << ",\"opt_moves\":" << tstats.opt_moves
                << ",\"three_attempts\":" << tstats.three_attempts << ",\"three_moves\":" << tstats.three_moves
                << ",\"lk_moves\":" << tstats.lk_moves << ",\"nonseq_moves\":" << tstats.nonseq_moves
                << ",\"eax_cycles\":" << tstats.eax_cycles << ",\"repairs\":" << tstats.repairs
                << ",\"repair_aborts\":" << tstats.repair_aborts
                << ",\"gpx_calls\":" << tstats.gpx_calls << ",\"gpx_success\":" << tstats.gpx_success
                << ",\"gpx_components\":" << tstats.gpx_components << ",\"block2_uses\":" << tstats.block2_uses
                << ",\"allocations_total\":" << ga::alloc::current()
                << ",\"loop_allocations\":" << loop_allocations << "}\n";
        }
#endif
    } catch (std::exception const& e) { std::cerr << e.what() << '\n'; return 1; }
}
