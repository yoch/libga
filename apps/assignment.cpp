#include "problems/assignment.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        auto parse_u64 = [](const char* raw) {
            std::string s(raw);
            if (s.empty() || s[0] < '0' || s[0] > '9') throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        std::uint64_t work = argc > 1 ? parse_u64(argv[1]) : 100000;
        std::uint64_t seed = argc > 2 ? parse_u64(argv[2]) : 1;
        int rows, cols;
        if (!(std::cin >> rows >> cols) || rows < 1 || rows > 10000 || cols < 1 || cols > 10000)
            throw std::invalid_argument("dimensions");
        std::vector<int> values(std::size_t(rows) * cols);
        for (auto& v : values) if (!(std::cin >> v)) throw std::invalid_argument("matrix");
        problems::Assignment problem(rows, cols, std::move(values));
        ga::Config config;
        config.population = 64;
        config.diversity = false;
        ga::Engine<problems::Assignment, ga::Objective::maximize> engine(problem, seed, config);
        ga::Budget budget(work);
        engine.run(budget);
        std::cout << engine.best_score() << '\n';
        for (int g : engine.best()) std::cout << g << ' ';
        std::cout << '\n';
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
