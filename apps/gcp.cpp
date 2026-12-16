#include "problems/gcp.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

// Input (DIMACS .col format or compact header):
//   Optional 'c ...' or '# ...' comment lines
//   'p edge V E [K]'  OR  'V E [K]'
//   'e u v' (1-based DIMACS)  OR  'u v' (0-based when compact header used; --colors K overrides K)
// Output:
//   conflicts num_colors
//   c_0 c_1 ... c_{V-1}
int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 2.0;
        std::uint64_t work = 0, seed = 1;
        int cli_colors = 0;
        bool fixed = false, json = false;
        std::string mode = "hea"; // "hea" (GPX + TabuCol) or "tabu" (multi-start TabuCol)
        ga::Config config;
        config.population = 20;
        config.diversity = true;
        config.crowding = false;
        config.tournament = 2;
        config.stagnation = 200;
        problems::GcpConfig gcp_cfg;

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
            else if (key == "--colors") cli_colors = parse_i32(val());
            else if (key == "--population") config.population = std::size_t(parse_u64(val()));
            else if (key == "--tabu-steps") gcp_cfg.tabu_steps = parse_i32(val());
            else if (key == "--mode") mode = val();
            else if (key == "--uniform-crossover") gcp_cfg.use_gpx = false;
            else if (key == "--no-ls") gcp_cfg.local_search = false;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        int V = 0, E = 0, K = cli_colors;
        bool header_seen = false, dimacs = false;
        std::vector<std::pair<int, int>> edges;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::istringstream iss(line);
            std::string tok;
            if (!(iss >> tok)) continue;
            if (tok == "c" || tok[0] == '#') continue;
            if (tok == "p") {
                if (header_seen) throw std::invalid_argument("duplicate GCP header line");
                std::string fmt, sV, sE, sK, extra;
                if (!(iss >> fmt >> sV >> sE) || (fmt != "edge" && fmt != "col"))
                    throw std::invalid_argument("invalid DIMACS p line");
                V = parse_i32(sV);
                E = parse_i32(sE);
                if (iss >> sK) {
                    if (iss >> extra) throw std::invalid_argument("unexpected trailing token on DIMACS p line");
                    const int opt_k = parse_i32(sK);
                    if (cli_colors == 0) K = opt_k;
                }
                if (V < 1 || V > 10000 || E < 0 || E > 50000000) throw std::invalid_argument("invalid GCP header dimensions");
                header_seen = true;
                dimacs = true;
                edges.reserve(std::size_t(E));
            } else if (tok == "e") {
                if (!header_seen || !dimacs) throw std::invalid_argument("unexpected DIMACS e line before p header");
                std::string su, sv, extra;
                if (!(iss >> su >> sv) || (iss >> extra)) throw std::invalid_argument("invalid DIMACS e line");
                const int u1 = parse_i32(su), v1 = parse_i32(sv);
                if (u1 < 1 || u1 > V || v1 < 1 || v1 > V) throw std::invalid_argument("DIMACS edge endpoint out of 1..V range");
                edges.emplace_back(u1 - 1, v1 - 1);
            } else if (!header_seen) {
                std::string sE, sK, extra;
                V = parse_i32(tok);
                if (!(iss >> sE)) throw std::invalid_argument("expected V E [K]");
                E = parse_i32(sE);
                if (iss >> sK) {
                    if (iss >> extra) throw std::invalid_argument("unexpected trailing token on header");
                    const int opt_k = parse_i32(sK);
                    if (cli_colors == 0) K = opt_k;
                }
                if (V < 1 || V > 10000 || E < 0 || E > 50000000) throw std::invalid_argument("invalid GCP header dimensions");
                header_seen = true;
                edges.reserve(std::size_t(E));
            } else {
                if (dimacs) throw std::invalid_argument("unexpected non-DIMACS edge line after p header");
                std::string sv, extra;
                const int u = parse_i32(tok);
                if (!(iss >> sv) || (iss >> extra)) throw std::invalid_argument("invalid edge pair");
                const int v = parse_i32(sv);
                if (u < 0 || u >= V || v < 0 || v >= V) throw std::invalid_argument("edge endpoint out of 0..V-1 range");
                edges.emplace_back(u, v);
            }
        }
        if (!header_seen || V < 1 || K < 2) throw std::invalid_argument("GCP requires valid header with V >= 1 and K >= 2 (pass --colors K)");
        if (edges.size() != std::size_t(E))
            throw std::invalid_argument("GCP edge count mismatch: declared E != edges read");

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        problems::Gcp problem(V, K, edges, gcp_cfg);
        std::vector<int> best(V, 0);
        double best_conf = INFINITY;
        std::uint64_t children = 0, gpx_calls = 0, tabu_moves = 0, loop_allocs = 0;

        if (mode == "tabu") {
            ga::Random rng(seed);
            auto ws = problem.make_workspace();
            std::vector<int> cand(V, 0);
            std::size_t restarts = 0;
            const auto alloc_before = ga::alloc::current();
            do {
                problem.initialize({cand.data(), cand.size()}, ws, rng, restarts++);
                double sc = problem.evaluate({cand.data(), cand.size()});
                problem.improve({cand.data(), cand.size()}, sc, ws, rng, budget);
                if (sc < best_conf) { best_conf = sc; best = cand; }
                ++children;
            } while (best_conf > 0.0 && !budget.stopped() && budget.tick());
            loop_allocs = ga::alloc::current() - alloc_before;
            tabu_moves = ws.tabu_moves;
        } else if (mode == "hea") {
            ga::Engine<const problems::Gcp> engine(problem, seed, config);
            const auto alloc_before = ga::alloc::current();
            engine.run(budget);
            loop_allocs = ga::alloc::current() - alloc_before;
            ga::copy(engine.best(), {best.data(), best.size()});
            best_conf = engine.best_score();
            children = engine.stats.children;
            gpx_calls = engine.workspace().gpx_calls;
            tabu_moves = engine.workspace().tabu_moves;
        } else {
            throw std::invalid_argument("unknown GCP mode: " + mode);
        }

        if (!problem.valid({best.data(), best.size()})) throw std::logic_error("invalid coloring");
        const auto conf_int = static_cast<long long>(std::llround(best_conf));
        const auto ver_conf = static_cast<long long>(std::llround(problem.evaluate({best.data(), best.size()})));
        if (conf_int != ver_conf) throw std::logic_error("GCP conflict count mismatch");
        std::cout << conf_int << ' ' << K << '\n';
        for (int v = 0; v < V; ++v) {
            if (v) std::cout << ' ';
            std::cout << best[v];
        }
        std::cout << '\n';
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            std::cerr << std::setprecision(17) << "{\"conflicts\":" << conf_int
                      << ",\"colors\":" << K
                      << ",\"vertices\":" << V
                      << ",\"edges\":" << problem.num_edges()
                      << ",\"elapsed\":" << elapsed
                      << ",\"work\":" << budget.work
                      << ",\"children\":" << children
                      << ",\"gpx_calls\":" << gpx_calls
                      << ",\"tabu_moves\":" << tabu_moves
                      << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
