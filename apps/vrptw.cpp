#include "problems/vrptw.hpp"
#define GA_ALLOC_TRACKER_IMPLEMENTATION
#include "ga/alloc_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <string>

// Input (Solomon-style):
//   n_customers capacity
//   depot_x depot_y depot_ready depot_due depot_service
//   x_1 y_1 demand_1 ready_1 due_1 service_1
//   ...
//   x_n y_n demand_n ready_n due_n service_n
// Output:
//   best_distance num_routes total_time_warp
//   0 c_{r,1} ... c_{r,k} 0   (one line per vehicle route)
int main(int argc, char** argv) {
    const auto start = ga::Budget::Clock::now();
    std::ios::sync_with_stdio(false); std::cin.tie(nullptr);
    try {
        double seconds = 2.0;
        std::uint64_t work = 0, seed = 1;
        bool fixed = false, integer = false, json = false;
        ga::Config config;
        config.population = 32;
        config.diversity = true;
        config.crowding = false;
        config.tournament = 2;
        config.stagnation = 300;
        problems::VrptwConfig vrptw_cfg;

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
            if (key == "--seconds") seconds = parse_double(val());
            else if (key == "--work") { work = parse_u64(val()); fixed = true; }
            else if (key == "--seed") seed = parse_u64(val());
            else if (key == "--population") config.population = std::size_t(parse_u64(val()));
            else if (key == "--no-ls") vrptw_cfg.local_search = false;
            else if (key == "--no-srex") vrptw_cfg.srex_crossover = false;
            else if (key == "--integer") integer = true;
            else if (key == "--json") json = true;
            else throw std::invalid_argument("unknown option: " + key);
        }

        int n, capacity;
        problems::VrptwNode depot{};
        depot.demand = 0;
        if (!(std::cin >> n >> capacity >> depot.x >> depot.y >> depot.ready >> depot.due >> depot.service) ||
            n < 1 || n > 2000 || capacity < 1)
            throw std::invalid_argument("expected: n capacity depot_x depot_y ready due service");
        std::vector<problems::VrptwNode> customers(n);
        for (auto& c : customers) {
            if (!(std::cin >> c.x >> c.y >> c.demand >> c.ready >> c.due >> c.service))
                throw std::invalid_argument("invalid VRPTW customer row");
        }

        ga::Budget budget = fixed ? ga::Budget(work) : ga::Budget(start, seconds);
        const problems::Vrptw problem(depot, customers, capacity, integer, vrptw_cfg);
        ga::Engine<const problems::Vrptw> engine(problem, seed, config);
        const auto alloc_before = ga::alloc::current();
        engine.run(budget);
        const auto loop_allocs = ga::alloc::current() - alloc_before;

        auto ws = problem.make_workspace();
        if (!problem.valid(engine.best(), ws)) throw std::logic_error("invalid VRPTW giant tour");
        const double penalized_cost = problem.decode_routes(engine.best(), ws);

        // Independent 106-bit double-double forward verification of every decoded route (does NOT trust the monoid).
        double total_dist = 0.0, total_tw = 0.0, monoid_tw = 0.0;
        std::int64_t total_cap_excess = 0;
        std::vector<unsigned char> seen_cust(std::size_t(n + 1), 0);
        int seen_cnt = 0;
        for (int r = 0; r < ws.num_routes; ++r) {
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) {
                const int u = ws.route_nodes[s + p];
                if (u < 1 || u > n || seen_cust[u]) throw std::logic_error("VRPTW decoded routes missing/duplicate customer");
                seen_cust[u] = 1;
                ++seen_cnt;
            }
            const auto sim = problem.simulate_route_dd(ws.route_nodes.data() + s, l);
            total_dist += sim.dist;
            total_tw += sim.tw;
            monoid_tw += ws.r_seg[r].tw;
            if (sim.load > std::int64_t(problem.capacity()))
                total_cap_excess += sim.load - std::int64_t(problem.capacity());
        }
        if (seen_cnt != n) throw std::logic_error("VRPTW decoded routes do not cover all customers");
        const bool feasible = (total_cap_excess == 0 && total_tw <= 1e-9);
        const double verified_penalized_cost = total_dist + vrptw_cfg.tw_penalty * total_tw
                                             + vrptw_cfg.cap_penalty * double(total_cap_excess);

        std::cout << std::setprecision(12) << total_dist << ' ' << ws.num_routes << ' ' << total_tw << '\n';
        for (int r = 0; r < ws.num_routes; ++r) {
            std::cout << 0 << ' ';
            const int s = ws.r_start[r], l = ws.r_len[r];
            for (int p = 0; p < l; ++p) std::cout << ws.route_nodes[s + p] << ' ';
            std::cout << 0 << '\n';
        }
        if (json) {
            const double elapsed = std::chrono::duration<double>(ga::Budget::Clock::now() - start).count();
            const auto& ews = engine.workspace();
            std::cerr << std::setprecision(17) << "{\"cost\":" << penalized_cost
                      << ",\"engine_cost\":" << engine.best_score()
                      << ",\"verified_cost\":" << verified_penalized_cost
                      << ",\"distance\":" << total_dist
                      << ",\"time_warp\":" << total_tw
                      << ",\"monoid_time_warp\":" << monoid_tw
                      << ",\"capacity_excess\":" << total_cap_excess
                      << ",\"feasible\":" << (feasible ? "true" : "false")
                      << ",\"routes\":" << ws.num_routes
                      << ",\"elapsed\":" << elapsed
                      << ",\"work\":" << budget.work
                      << ",\"children\":" << engine.stats.children
                      << ",\"split_calls\":" << ews.split_calls
                      << ",\"split_cache_hits\":" << ews.split_cache_hits
                      << ",\"local_moves\":" << ews.local_moves
                      << ",\"loop_allocations\":" << loop_allocs << "}\n";
        }
    } catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
