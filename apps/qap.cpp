#include "problems/qap.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <string>

// Input (standard QAPLIB format):
//   n
//   F[0,0] ... F[n-1,n-1]
//   D[0,0] ... D[n-1,n-1]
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
        problems::QapConfig qcfg;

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
            if (pos != s.size()) throw std::invalid_argument("expected number: " + s);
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
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        int n;
        if (!(std::cin >> n) || n < 1 || n > 1000) throw std::invalid_argument("invalid QAP dimension");
        std::vector<double> F(std::size_t(n) * n), D(std::size_t(n) * n);
        for (auto& v : F) if (!(std::cin >> v)) throw std::invalid_argument("truncated QAP flow matrix");
        for (auto& v : D) if (!(std::cin >> v)) throw std::invalid_argument("truncated QAP distance matrix");

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        problems::Qap problem(n, std::move(F), std::move(D), qcfg);
        ga::Engine<problems::Qap> engine(problem, seed, config);
        const auto alloc_before = ga::alloc::current();
        engine.run(budget);
        const auto loop_allocs = ga::alloc::current() - alloc_before;

        std::cout << std::setprecision(15) << engine.best_score() << '\n';
        const auto best = engine.best();
        for (int i = 0; i < n; ++i) std::cout << best[i] << (i + 1 == n ? '\n' : ' ');

        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            const auto& ews = engine.workspace();
            std::cerr << std::setprecision(17) << "{\"cost\":" << engine.best_score()
                      << ",\"elapsed\":" << elapsed << ",\"work\":" << budget.work
                      << ",\"children\":" << engine.stats.children << ",\"swaps\":" << ews.swaps
                      << ",\"pr_moves\":" << ews.pr_moves << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
