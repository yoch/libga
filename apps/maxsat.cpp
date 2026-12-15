#include "problems/maxsat.hpp"
#include "ga/alloc_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

// Accepts:
// 1) Classic DIMACS WCNF: 'c ...' comments, 'p wcnf nvars nclauses [top]', then '<weight> l1 l2 ... 0'
// 2) Modern 2022+ headerless WCNF: 'c ...' comments, then 'h l1 l2 ... 0' (hard) or '<weight> l1 l2 ... 0' (soft)
// 3) Plain header: 'nvars nclauses' followed by nclauses lines '<weight> l1 l2 ... 0'
int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 2.0;
        std::uint64_t work = 0, seed = 1;
        bool fixed = false, json = false;
        ga::Config config;
        config.population = 32;
        config.crowding = true;
        config.diversity = false;
        problems::MaxSatConfig mcfg;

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
            else if (key == "--no-px") mcfg.partition_crossover = false;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        int nvars = 0, expected_clauses = -1;
        bool header_seen = false, headerless = false;
        std::vector<problems::WeightedClause> clauses;
        std::vector<std::size_t> hard_indices;
        double soft_sum = 0.0;
        std::string line;

        auto parse_clause_line = [&](std::string const& content) {
            std::istringstream iss(content);
            std::string first;
            if (!(iss >> first)) return;
            bool is_hard = false;
            double w = 0.0;
            if (first == "h") {
                is_hard = true;
            } else {
                w = parse_double(first);
                if (!std::isfinite(w) || w < 0.0) throw std::invalid_argument("invalid clause weight");
                soft_sum += w;
            }
            std::vector<int> lits;
            int lit = 0;
            bool terminated = false;
            while (iss >> lit) {
                if (lit == 0) { terminated = true; break; }
                if (lit == std::numeric_limits<int>::min()) throw std::invalid_argument("MaxSat literal out of range");
                const int v = (lit > 0) ? lit : -lit;
                if (headerless && v > nvars) nvars = v;
                lits.push_back(lit);
            }
            if (!terminated) throw std::invalid_argument("unterminated WCNF clause (missing 0)");
            if (is_hard) hard_indices.push_back(clauses.size());
            clauses.push_back({w, std::move(lits)});
        };

        while (std::getline(std::cin, line)) {
            const std::size_t pos = line.find_first_not_of(" \t\r");
            if (pos == std::string::npos || line[pos] == 'c') continue;
            const std::string content = line.substr(pos);
            if (!header_seen) {
                header_seen = true;
                if (content[0] == 'p') {
                    std::istringstream iss(content);
                    std::string p_tok, fmt;
                    if (!(iss >> p_tok >> fmt >> nvars >> expected_clauses) || p_tok != "p" || fmt != "wcnf")
                        throw std::invalid_argument("invalid WCNF header (expected 'p wcnf nvars nclauses [top]')");
                    if (nvars < 1 || expected_clauses < 0) throw std::invalid_argument("invalid MaxSat dimensions");
                    clauses.reserve(std::size_t(expected_clauses));
                    continue;
                }
                // Distinguish 2-token plain header 'nvars nclauses' from 2022+ headerless clause line ('h ... 0' or 'w ... 0').
                std::istringstream iss(content);
                std::vector<std::string> toks;
                for (std::string tok; iss >> tok;) toks.push_back(tok);
                if (toks.size() == 2 && toks[0] != "h" && toks[1] != "0") {
                    nvars = int(parse_u64(toks[0]));
                    expected_clauses = int(parse_u64(toks[1]));
                    if (nvars < 1 || expected_clauses < 0) throw std::invalid_argument("invalid MaxSat dimensions");
                    clauses.reserve(std::size_t(expected_clauses));
                    continue;
                }
                headerless = true;
            }
            parse_clause_line(content);
        }

        if (!header_seen || nvars < 1) throw std::invalid_argument("empty or invalid MaxSat input");
        if (expected_clauses >= 0 && int(clauses.size()) != expected_clauses)
            throw std::invalid_argument("WCNF clause count does not match header");
        if (!hard_indices.empty()) {
            const double hard_w = std::max(1.0, soft_sum + 1.0);
            for (std::size_t idx : hard_indices) clauses[idx].weight = hard_w;
        }

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        problems::MaxSat problem(nvars, clauses, mcfg);
        ga::Engine<problems::MaxSat, ga::Objective::maximize> engine(problem, seed, config);
        const auto alloc_before = ga::alloc::current();
        engine.run(budget);
        const auto loop_allocs = ga::alloc::current() - alloc_before;

        const double sat_w = engine.best_score();
        const double unsat_w = std::max(0.0, problem.total_weight() - sat_w);
        std::cout << std::setprecision(12) << sat_w << ' ' << unsat_w << '\n';
        const auto best = engine.best();
        for (int v = 0; v < nvars; ++v) std::cout << (best[v] ? (v + 1) : -(v + 1)) << (v + 1 == nvars ? '\n' : ' ');

        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            const auto& ews = engine.workspace();
            std::cerr << std::setprecision(17) << "{\"satisfied_weight\":" << sat_w
                      << ",\"unsatisfied_weight\":" << unsat_w << ",\"elapsed\":" << elapsed
                      << ",\"work\":" << budget.work << ",\"children\":" << engine.stats.children
                      << ",\"px_calls\":" << ews.px_calls << ",\"px_success\":" << ews.px_success
                      << ",\"px_components\":" << ews.px_components << ",\"flips\":" << ews.flips
                      << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
