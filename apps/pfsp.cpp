#include "problems/pfsp.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

// Input:
//   n_jobs n_machines
//   p_{0,0} p_{0,1} ... p_{0,m-1}
//   ...
//   p_{n-1,0} ... p_{n-1,m-1}
// Output:
//   best_makespan
//   j_0 j_1 ... j_{n-1}
int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 2.0;
        std::uint64_t work = 0, seed = 1;
        bool fixed = false, json = false;
        ga::Config config;
        config.population = 28;
        config.diversity = true;
        config.crowding = false;
        config.tournament = 2;
        config.stagnation = 250;
        problems::PfspConfig pfsp_cfg;

        auto parse_u64 = [](std::string const& s) {
            if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        auto parse_i32 = [](std::string const& s) {
            if (s.empty()) throw std::invalid_argument("expected integer");
            std::size_t st = (s[0] == '-') ? 1 : 0;
            if (st == s.size() || s[st] < '0' || s[st] > '9') throw std::invalid_argument("expected integer: " + s);
            std::size_t pos = 0;
            const long long v = std::stoll(s, &pos);
            if (pos != s.size() || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
                throw std::out_of_range("integer out of range: " + s);
            return int(v);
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
            if (key == "--seconds") seconds = parse_double(val());
            else if (key == "--work") { work = parse_u64(val()); fixed = true; }
            else if (key == "--seed") seed = parse_u64(val());
            else if (key == "--population") config.population = std::size_t(parse_u64(val()));
            else if (key == "--ig-d") pfsp_cfg.ig_destruction = parse_i32(val());
            else if (key == "--max-ls-passes") pfsp_cfg.max_ls_passes = parse_i32(val());
            else if (key == "--no-ls") pfsp_cfg.local_search = false;
            else if (key == "--no-sjox") pfsp_cfg.sjox_crossover = false;
            else if (key == "--no-swap") pfsp_cfg.swap_polish = false;
            else if (key == "--swap") pfsp_cfg.swap_polish = true;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        int n_jobs, n_machines;
        if (!(std::cin >> n_jobs >> n_machines) || n_jobs < 1 || n_jobs > 2000 || n_machines < 1 || n_machines > 500)
            throw std::invalid_argument("expected: n_jobs n_machines");
        std::vector<int> proc(std::size_t(n_jobs) * n_machines);
        for (int& p : proc) {
            if (!(std::cin >> p) || p < 0)
                throw std::invalid_argument("invalid processing time");
        }

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        const problems::Pfsp problem(n_jobs, n_machines, std::move(proc), pfsp_cfg);
        ga::Engine<const problems::Pfsp> engine(problem, seed, config);
        const auto alloc_before = ga::alloc::current();
        engine.run(budget);
        const auto loop_allocs = ga::alloc::current() - alloc_before;

        auto ws = problem.make_workspace();
        if (!problem.valid(engine.best(), ws)) throw std::logic_error("invalid PFSP schedule");
        const auto best_cmax = static_cast<long long>(std::llround(engine.best_score()));
        std::cout << best_cmax << '\n';
        for (std::size_t i = 0; i < engine.best().size; ++i) {
            if (i) std::cout << ' ';
            std::cout << engine.best()[i];
        }
        std::cout << '\n';
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            const auto& ews = engine.workspace();
            std::cerr << std::setprecision(17) << "{\"makespan\":" << best_cmax
                      << ",\"elapsed\":" << elapsed
                      << ",\"work\":" << budget.work
                      << ",\"children\":" << engine.stats.children
                      << ",\"insert_evals\":" << ews.insert_evals
                      << ",\"local_moves\":" << ews.local_moves
                      << ",\"ig_kicks\":" << ews.ig_kicks
                      << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
