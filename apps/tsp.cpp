#include "problems/tsp.hpp"
#ifndef GA_CODINGAME
#include "problems/historical_tsp.hpp"
#endif
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <new>

#ifndef GA_CODINGAME
namespace { std::uint64_t allocation_count = 0; }
void* operator new(std::size_t size) {
    if (auto p = std::malloc(size ? size : 1)) { ++allocation_count; return p; }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 4.8;
        std::uint64_t seed = 1, work = 0;
        bool fixed = false, integer = false;
        [[maybe_unused]] bool json = false;
        std::string mode = "ga";
        ga::Config config;
        config.population = 56;
        config.crowding = true;
        config.diversity = false;
        config.renewal = true;
        config.stagnation = 450;
        config.tournament = 2;
        problems::TspConfig tsp_config;
#ifndef GA_CODINGAME
        auto parse_u64 = [](std::string const& s) {
            if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            auto value = [&]() {
                if (++i == argc) throw std::invalid_argument("missing option value");
                return std::string(argv[i]);
            };
            if (key == "--seconds") seconds = std::stod(value());
            else if (key == "--work") { work = parse_u64(value()); fixed = true; }
            else if (key == "--seed") seed = parse_u64(value());
            else if (key == "--mode") mode = value();
            else if (key == "--crossover") {
                auto c = value();
                if (c == "ox") tsp_config.crossover = problems::Crossover::ox;
                else if (c == "eax") tsp_config.crossover = problems::Crossover::eax;
                else if (c == "none") tsp_config.crossover = problems::Crossover::none;
                else throw std::invalid_argument("crossover");
            }
            else if (key == "--tournament") config.tournament = std::size_t(parse_u64(value()));
            else if (key == "--population") config.population = std::size_t(parse_u64(value()));
            else if (key == "--neighbours") tsp_config.neighbours = std::stoi(value());
            else if (key == "--mutation") tsp_config.mutation = std::stod(value());
            else if (key == "--stagnation") config.stagnation = parse_u64(value());
            else if (key == "--no-diversity") config.diversity = false;
            else if (key == "--no-renewal") config.renewal = false;
            else if (key == "--renewal") config.renewal = true;
            else if (key == "--diversity") { config.diversity = true; config.crowding = false; }
            else if (key == "--crowding") { config.crowding = true; config.diversity = false; }
            else if (key == "--no-crowding") config.crowding = false;
            else if (key == "--three-opt") tsp_config.three_opt = std::stoi(value());
            else if (key == "--lk-depth") tsp_config.lk_depth = std::stoi(value());
            else if (key == "--no-nonseq") tsp_config.nonseq_four_opt = false;
            else if (key == "--no-inc-dlb") tsp_config.incremental_dlb = false;
            else if (key == "--no-alpha") tsp_config.alpha_candidates = false;
            else if (key == "--alpha") tsp_config.alpha_candidates = true;
            else if (key == "--no-relocation") tsp_config.relocation = false;
            else if (key == "--integer") integer = true;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }
#else
        (void)argc; (void)argv;
#endif
        if (config.tournament < 1 || config.tournament > 10000 ||
            config.population < 2 || config.population > 10000 ||
            (config.renewal && config.stagnation < 1) ||
            tsp_config.neighbours < 1 || tsp_config.neighbours > 300 ||
            tsp_config.three_opt < 0 || tsp_config.three_opt > 300 ||
            tsp_config.lk_depth < 0 || tsp_config.lk_depth > 5 ||
            !std::isfinite(seconds) || seconds < 0 || seconds > 3600 ||
            !std::isfinite(tsp_config.mutation) || tsp_config.mutation < 0 || tsp_config.mutation > 1)
            throw std::invalid_argument("invalid configuration");
        int n;
        if (!(std::cin >> n) || n < 1 || n > 300) throw std::invalid_argument("expected 1..300 cities");
        std::vector<problems::Point> points(n);
        for (auto& p : points)
            if (!(std::cin >> p.x >> p.y) || !std::isfinite(p.x) || !std::isfinite(p.y) ||
                std::abs(p.x) > 1e100 || std::abs(p.y) > 1e100)
                throw std::invalid_argument("invalid coordinates");
        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        problems::Tsp problem(points, integer, tsp_config);
        std::vector<int> best(n);
        [[maybe_unused]] double best_score = INFINITY;
        ga::Stats stats;
#ifndef GA_CODINGAME
        auto allocations_before = allocation_count, loop_allocations = std::uint64_t(0);
        if (mode == "historical") {
            ga::Random rng(seed); problems::HistoricalWorkspace workspace(n); allocations_before = allocation_count;
            best_score = problems::historical_tsp(problem, {best.data(), best.size()}, rng, budget, stats.children, workspace);
            problem.stats.opt_attempts = budget.work;
            loop_allocations = allocation_count - allocations_before;
        } else if (mode == "local") {
            ga::Random rng(seed); std::vector<int> candidate(n); std::size_t restarts = 0;
            allocations_before = allocation_count;
            do {
                problem.initialize({candidate.data(), candidate.size()}, rng, restarts++);
                double cost = problem.evaluate({candidate.data(), candidate.size()});
                problem.improve({candidate.data(), candidate.size()}, cost, rng, budget);
                cost = problem.evaluate({candidate.data(), candidate.size()});
                if (cost < best_score) { best_score = cost; best = candidate; ++stats.improvements; }
                ++stats.children;
            } while (!budget.stopped() && budget.tick());
            loop_allocations = allocation_count - allocations_before;
        } else if (mode != "ga") throw std::invalid_argument("mode");
        if (mode == "ga") {
#endif
            ga::Engine<problems::Tsp> engine(problem, seed, config);
#ifndef GA_CODINGAME
            allocations_before = allocation_count;
#endif
            engine.run(budget);
            ga::copy(engine.best(), {best.data(), best.size()});
            best_score = engine.best_score();
            stats = engine.stats;
#ifndef GA_CODINGAME
            loop_allocations = allocation_count - allocations_before;
        }
#endif
        if (!problem.valid({best.data(), best.size()})) throw std::logic_error("invalid output tour");
        for (auto v : best) std::cout << v << ' ';
        std::cout << 0 << '\n'; std::cout.flush();
#ifndef GA_CODINGAME
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            std::cerr << std::setprecision(17) << "{\"length\":" << best_score << ",\"elapsed\":" << elapsed
                << ",\"work\":" << budget.work << ",\"children\":" << stats.children
                << ",\"accepted\":" << stats.accepted << ",\"duplicates\":" << stats.duplicates
                << ",\"renewals\":" << stats.renewals << ",\"improvements\":" << stats.improvements
                << ",\"opt_attempts\":" << problem.stats.opt_attempts << ",\"opt_moves\":" << problem.stats.opt_moves
                << ",\"three_attempts\":" << problem.stats.three_attempts << ",\"three_moves\":" << problem.stats.three_moves
                << ",\"lk_moves\":" << problem.stats.lk_moves << ",\"nonseq_moves\":" << problem.stats.nonseq_moves
                << ",\"eax_cycles\":" << problem.stats.eax_cycles << ",\"repairs\":" << problem.stats.repairs
                << ",\"repair_aborts\":" << problem.stats.repair_aborts << ",\"allocations_total\":" << allocation_count
                << ",\"loop_allocations\":" << loop_allocations << "}\n";
        }
#endif
    } catch (std::exception const& e) { std::cerr << e.what() << '\n'; return 1; }
}
