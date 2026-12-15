#include "problems/maxsat.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <cctype>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

// Supported WCNF input formats:
// 1) Classic DIMACS WCNF:
//      'c' comment lines, then 'p wcnf <nvars> <nclauses> [<top>]' (no extra tokens),
//      followed by exactly <nclauses> lines '<weight> l1 l2 ... 0' (no trailing tokens after 0).
//      When <top> is specified, every clause with weight >= top is treated as a hard clause.
// 2) Modern MaxSAT Evaluation 2022+ headerless WCNF:
//      'c' comment lines, then clause lines 'h l1 l2 ... 0' (hard) or '<weight> l1 l2 ... 0' (soft),
//      with nvars inferred as max(|lit|).
// 3) Plain numeric header:
//      '<nvars> <nclauses>' followed by exactly <nclauses> clause lines ('h ... 0' or '<weight> ... 0').
//
// Supported weight domains:
// - Exact 64-bit signed integers in [0, INT64_MAX] when all soft weights are integers and total sum <= INT64_MAX.
// - Finite non-negative IEEE-754 double weights with finite sum <= 1e300 otherwise.
//
// Output:
//   Line 1: <satisfied_soft_weight> <unsatisfied_soft_weight> <hard_violations> <FEASIBLE|INFEASIBLE_INCUMBENT>
//   Line 2: signed 1-based variable assignment (e.g. '1 -2 3 ...')
//   Note: as a metaheuristic solver, libga never reports UNSAT without a complete proof.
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

        auto parse_u64 = [](std::string const& s) -> std::uint64_t {
            if (s.empty() || s[0] < '0' || s[0] > '9')
                throw std::invalid_argument("expected unsigned integer: " + s);
            std::size_t pos = 0;
            const auto v = std::stoull(s, &pos);
            if (pos != s.size()) throw std::invalid_argument("expected unsigned integer: " + s);
            return v;
        };
        auto parse_i32_strict = [](std::string const& s) -> int {
            if (s.empty()) throw std::invalid_argument("expected integer");
            std::size_t start_idx = (s[0] == '-') ? 1 : 0;
            if (start_idx == s.size() || s[start_idx] < '0' || s[start_idx] > '9')
                throw std::invalid_argument("expected integer: " + s);
            std::size_t pos = 0;
            const long long v = std::stoll(s, &pos);
            if (pos != s.size() || v <= std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
                throw std::out_of_range("integer out of range: " + s);
            return static_cast<int>(v);
        };
        auto parse_double = [](std::string const& s) -> double {
            if (s.empty()) throw std::invalid_argument("expected number");
            std::size_t pos = 0;
            const double v = std::stod(s, &pos);
            if (pos != s.size() || !std::isfinite(v)) throw std::invalid_argument("expected finite number: " + s);
            return v;
        };
        auto is_digits_only = [](std::string const& s) -> bool {
            if (s.empty()) return false;
            for (unsigned char ch : s) if (!std::isdigit(ch)) return false;
            return true;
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
        bool header_seen = false, headerless = false, classic_p = false;
        bool has_top = false, top_is_int = true;
        std::uint64_t top_u64 = 0;
        double top_dbl = 0.0;
        std::vector<problems::WeightedClause> clauses;
        std::string line;

        auto tokenize = [](std::string const& s) {
            std::istringstream iss(s);
            std::vector<std::string> toks;
            for (std::string tok; iss >> tok;) toks.push_back(std::move(tok));
            return toks;
        };

        auto parse_clause_tokens = [&](std::vector<std::string> const& toks) {
            if (toks.size() < 2) throw std::invalid_argument("malformed WCNF clause line");
            bool is_hard = false;
            bool is_int_w = false;
            std::int64_t iw = 0;
            double dw = 0.0;

            if (toks[0] == "h") {
                if (classic_p) throw std::invalid_argument("unexpected 'h' clause in classic 'p wcnf' file");
                is_hard = true;
            } else if (is_digits_only(toks[0])) {
                const auto uval = parse_u64(toks[0]);
                if (has_top) {
                    if (top_is_int) {
                        if (uval >= top_u64) is_hard = true;
                    } else {
                        // Exact comparison of uint64 weight against positive finite double top_dbl:
                        // uval >= top_dbl <=> uval >= ceil(top_dbl) when top_dbl < 2^64.
                        if (top_dbl < 18446744073709551616.0 &&
                            uval >= static_cast<std::uint64_t>(std::ceil(top_dbl))) {
                            is_hard = true;
                        }
                    }
                }
                if (!is_hard) {
                    if (uval > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                        throw std::out_of_range("soft clause weight exceeds int64 domain: " + toks[0]);
                    is_int_w = true;
                    iw = static_cast<std::int64_t>(uval);
                    dw = static_cast<double>(iw);
                }
            } else {
                dw = parse_double(toks[0]);
                if (dw < 0.0) throw std::invalid_argument("invalid negative clause weight: " + toks[0]);
                if (has_top) {
                    if (top_is_int) {
                        // Exact comparison of non-negative finite double dw against integer top_u64:
                        // dw >= top_u64 <=> floor(dw) >= top_u64 (since top_u64 is an exact integer).
                        if (dw >= 18446744073709551616.0 ||
                            static_cast<std::uint64_t>(std::floor(dw)) >= top_u64) {
                            is_hard = true;
                        }
                    } else if (dw >= top_dbl) {
                        is_hard = true;
                    }
                }
            }

            std::vector<int> lits;
            lits.reserve(toks.size() - 2);
            bool terminated = false;
            for (std::size_t idx = 1; idx < toks.size(); ++idx) {
                const int lit = parse_i32_strict(toks[idx]);
                if (lit == 0) {
                    if (idx + 1 != toks.size())
                        throw std::invalid_argument("unexpected trailing tokens after clause terminator 0");
                    terminated = true;
                    break;
                }
                const int v = (lit > 0) ? lit : -lit;
                if (headerless) {
                    if (v > nvars) nvars = v;
                } else if (v > nvars) {
                    throw std::invalid_argument("literal variable exceeds declared nvars");
                }
                lits.push_back(lit);
            }
            if (!terminated) throw std::invalid_argument("unterminated WCNF clause (missing 0)");
            if (is_hard) clauses.push_back(problems::WeightedClause::make_hard(std::move(lits)));
            else if (is_int_w) clauses.push_back(problems::WeightedClause::make_soft_int(iw, std::move(lits)));
            else clauses.push_back(problems::WeightedClause::make_soft(dw, std::move(lits)));
        };

        while (std::getline(std::cin, line)) {
            const std::size_t pos = line.find_first_not_of(" \t\r");
            if (pos == std::string::npos) continue;
            if (line[pos] == 'c' && (pos + 1 == line.size() || line[pos + 1] == ' ' || line[pos + 1] == '\t' || line[pos + 1] == '\r'))
                continue;
            const auto toks = tokenize(line.substr(pos));
            if (toks.empty()) continue;

            if (!header_seen) {
                header_seen = true;
                if (toks[0] == "p") {
                    if (toks.size() != 4 && toks.size() != 5)
                        throw std::invalid_argument("invalid WCNF header (expected 'p wcnf nvars nclauses [top]')");
                    if (toks[1] != "wcnf")
                        throw std::invalid_argument("invalid WCNF header format (expected 'p wcnf')");
                    nvars = parse_i32_strict(toks[2]);
                    expected_clauses = parse_i32_strict(toks[3]);
                    if (nvars < 1 || expected_clauses < 0)
                        throw std::invalid_argument("invalid MaxSat header dimensions");
                    if (toks.size() == 5) {
                        has_top = true;
                        if (is_digits_only(toks[4])) {
                            top_is_int = true;
                            top_u64 = parse_u64(toks[4]);
                            if (top_u64 == 0) throw std::invalid_argument("WCNF top must be > 0");
                        } else {
                            top_is_int = false;
                            top_dbl = parse_double(toks[4]);
                            if (top_dbl <= 0.0) throw std::invalid_argument("WCNF top must be > 0");
                        }
                    }
                    classic_p = true;
                    clauses.reserve(std::size_t(expected_clauses));
                    continue;
                }
                if (toks.size() == 2 && toks[0] != "h" && toks[1] != "0" && is_digits_only(toks[0]) && is_digits_only(toks[1])) {
                    nvars = parse_i32_strict(toks[0]);
                    expected_clauses = parse_i32_strict(toks[1]);
                    if (nvars < 1 || expected_clauses < 0)
                        throw std::invalid_argument("invalid MaxSat dimensions");
                    clauses.reserve(std::size_t(expected_clauses));
                    continue;
                }
                headerless = true;
            }
            parse_clause_tokens(toks);
        }

        if (!header_seen || nvars < 1) throw std::invalid_argument("empty or invalid MaxSat input");
        if (expected_clauses >= 0 && static_cast<std::size_t>(expected_clauses) != clauses.size())
            throw std::invalid_argument("WCNF clause count does not match header");

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        problems::MaxSat problem(nvars, clauses, mcfg);
        ga::Engine<problems::MaxSat, ga::Objective::minimize> engine(problem, seed, config);
        const auto alloc_before = ga::alloc::current();
        engine.run(budget);
        const auto loop_allocs = ga::alloc::current() - alloc_before;

        const auto best = engine.best();
        // Independent verification of the returned assignment directly against all parsed raw clauses.
        std::uint64_t ver_hard_unsat = 0;
        std::int64_t ver_soft_sat_i = 0, ver_soft_unsat_i = 0;
        double ver_soft_sat_d = 0.0, ver_sat_c = 0.0, ver_soft_unsat_d = 0.0, ver_unsat_c = 0.0;
        auto neumaier = [](double& s, double& c, double x) {
            const double t = s + x;
            c += (std::abs(s) >= std::abs(x)) ? ((s - t) + x) : ((x - t) + s);
            s = t;
        };
        for (auto const& cl : clauses) {
            bool sat = false;
            for (int lit : cl.lits) {
                const int v = (lit > 0 ? lit : -lit) - 1;
                if ((lit > 0 && best[v] != 0) || (lit < 0 && best[v] == 0)) { sat = true; break; }
            }
            if (cl.hard) {
                if (!sat) ++ver_hard_unsat;
            } else if (problem.is_exact_int()) {
                const std::int64_t w = cl.use_int_weight ? cl.int_weight : static_cast<std::int64_t>(std::llround(cl.weight));
                if (sat) ver_soft_sat_i += w;
                else ver_soft_unsat_i += w;
            } else {
                const double w = cl.use_int_weight ? static_cast<double>(cl.int_weight) : cl.weight;
                if (sat) neumaier(ver_soft_sat_d, ver_sat_c, w);
                else neumaier(ver_soft_unsat_d, ver_unsat_c, w);
            }
        }
        ver_soft_sat_d += ver_sat_c;
        ver_soft_unsat_d += ver_unsat_c;
        const auto best_cost = engine.best_score();
        if (ver_hard_unsat != best_cost.hard_unsat ||
            (problem.is_exact_int() && ver_soft_unsat_i != best_cost.soft_unsat_int) ||
            (!problem.is_exact_int() && std::abs(ver_soft_unsat_d - best_cost.soft_unsat) > 1e-9 * std::max(1.0, problem.total_soft_weight())))
            throw std::logic_error("MaxSat independent solution verification mismatch");

        const bool feasible = (ver_hard_unsat == 0);
        const char* status_str = feasible ? "FEASIBLE" : "INFEASIBLE_INCUMBENT";

        if (problem.is_exact_int()) {
            std::cout << ver_soft_sat_i << ' ' << ver_soft_unsat_i << ' ' << ver_hard_unsat << ' ' << status_str << '\n';
        } else {
            std::cout << std::setprecision(15) << ver_soft_sat_d << ' ' << ver_soft_unsat_d
                      << ' ' << ver_hard_unsat << ' ' << status_str << '\n';
        }
        for (int v = 0; v < nvars; ++v) std::cout << (best[v] ? (v + 1) : -(v + 1)) << (v + 1 == nvars ? '\n' : ' ');

        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            const auto& ews = engine.workspace();
            std::cerr << std::setprecision(17) << "{";
            if (problem.is_exact_int()) {
                std::cerr << "\"satisfied_weight\":" << ver_soft_sat_i
                          << ",\"unsatisfied_weight\":" << ver_soft_unsat_i;
            } else {
                std::cerr << "\"satisfied_weight\":" << ver_soft_sat_d
                          << ",\"unsatisfied_weight\":" << ver_soft_unsat_d;
            }
            std::cerr << ",\"hard_violations\":" << ver_hard_unsat
                      << ",\"feasible\":" << (feasible ? "true" : "false")
                      << ",\"status\":\"" << (feasible ? "feasible" : "infeasible_incumbent") << "\""
                      << ",\"exact_int\":" << (problem.is_exact_int() ? "true" : "false")
                      << ",\"elapsed\":" << elapsed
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
