#include "ga/alloc_tracker.hpp"
#include "ga/batch.hpp"
#include "ga/constrained.hpp"
#include "ga/core.hpp"
#include "ga/linkage.hpp"
#include "ga/moqd.hpp"
#include "ga/real.hpp"
#include "ga/surrogate.hpp"
#include "ga/surrogate_mo.hpp"
#include "problems/cvrp.hpp"
#include "problems/gcp.hpp"
#include "problems/maxsat.hpp"
#include "problems/pfsp.hpp"
#include "problems/qap.hpp"
#include "problems/ranking.hpp"
#include "problems/tsp.hpp"
#include "problems/vrptw.hpp"
#include <vector>

// Secondary translation unit: deliberately does NOT define GA_ALLOC_TRACKER_IMPLEMENTATION.
// Must link cleanly with multitu_a.cpp and report heap allocations into the shared atomic counter.
std::uint64_t multitu_secondary_probe(std::size_t count) {
    const auto before = ga::alloc::current();
    std::vector<int> v;
    v.reserve(count);
    for (std::size_t i = 0; i < count; ++i) v.push_back(int(i));
    const auto after = ga::alloc::current();
    return after - before + (v.empty() ? 0 : std::uint64_t(v[0]));
}
