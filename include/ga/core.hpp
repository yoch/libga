#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ga {
template<class T> struct View {
    T* data; std::size_t size;
    T& operator[](std::size_t i) const { return data[i]; }
    T* begin() const { return data; }
    T* end() const { return data + size; }
    template<class U = T, std::enable_if_t<!std::is_const<U>::value && std::is_same<U, T>::value, int> = 0>
    operator View<const U>() const noexcept { return {data, size}; }
};
using Genes = View<int>;
using ConstGenes = View<const int>;
template<class T> inline View<const T> readonly(View<T> x) { return {x.data, x.size}; }
template<class T> inline void copy(View<const T> a, View<T> b) { std::copy(a.begin(), a.end(), b.begin()); }

// Bijective 64-bit SplitMix64 finalizer: reusable for stateless Zobrist edge/gene hashing.
inline constexpr std::uint64_t mix64(std::uint64_t z) noexcept {
    z += UINT64_C(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

// SplitMix64: one explicit stream, including shuffles. Lemire's method avoids modulo bias and division.
class Random {
    std::uint64_t state_;
public:
    explicit Random(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() noexcept {
        auto z = (state_ += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    }
    std::size_t index(std::size_t n) {
        if (!n) throw std::invalid_argument("empty random range");
        const std::uint64_t range = static_cast<std::uint64_t>(n);
#if defined(__SIZEOF_INT128__)
        __extension__ using u128 = unsigned __int128;
        u128 m = static_cast<u128>(next()) * range;
        std::uint64_t l = static_cast<std::uint64_t>(m);
        if (l < range) {
            const std::uint64_t t = (std::uint64_t(0) - range) % range;
            while (l < t) {
                m = static_cast<u128>(next()) * range;
                l = static_cast<std::uint64_t>(m);
            }
        }
        return static_cast<std::size_t>(m >> 64);
#else
        const std::uint64_t threshold = (std::uint64_t(0) - range) % range;
        std::uint64_t x; do { x = next(); } while (x < threshold);
        return static_cast<std::size_t>(x % range);
#endif
    }
    double unit() noexcept { return (next() >> 11) * 0x1.0p-53; }
    double normal() noexcept {
        double u, v, s;
        do {
            u = 2.0 * unit() - 1.0;
            v = 2.0 * unit() - 1.0;
            s = u * u + v * v;
        } while (s >= 1.0 || s == 0.0);
        return u * std::sqrt(-2.0 * std::log(s) / s);
    }
    double cauchy(double loc = 0.0, double scale = 0.1) noexcept {
        double u;
        do { u = unit(); } while (u <= 0.0 || u >= 1.0);
        return loc + scale * std::tan(3.14159265358979323846 * (u - 0.5));
    }
    template<class T> void shuffle(T* p, std::size_t n) {
        for (std::size_t i = n; i > 1; --i) std::swap(p[i - 1], p[index(i)]);
    }
};

class Budget {
public:
    using Clock = std::chrono::steady_clock;
    std::uint64_t work = 0;
private:
    Clock::time_point deadline_{};
    std::uint64_t limit_;
    bool timed_, expired_ = false;
    Budget(Clock::time_point deadline, std::uint64_t limit, bool timed, bool expired = false) :
        deadline_(deadline), limit_(limit), timed_(timed), expired_(expired) {}
public:
    // A work unit is one problem-defined inner-loop attempt, or one engine step.
    explicit Budget(std::uint64_t limit) : limit_(limit), timed_(false) {}
    Budget(Clock::time_point start, double seconds) :
        limit_(std::numeric_limits<std::uint64_t>::max()), timed_(true) {
        if (!std::isfinite(seconds) || seconds < 0.0 || seconds > 1e9)
            throw std::invalid_argument("invalid time budget");
        deadline_ = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    }
    bool stopped() noexcept {
        if (!expired_ && (work >= limit_ || (timed_ && Clock::now() >= deadline_))) expired_ = true;
        return expired_;
    }
    bool is_timed() const noexcept { return timed_; }
    std::uint64_t limit() const noexcept { return limit_; }
    double seconds_left() const noexcept {
        return timed_ ? std::chrono::duration<double>(deadline_ - Clock::now()).count()
                      : std::numeric_limits<double>::infinity();
    }
    bool tick() noexcept {
        if (expired_ || work >= limit_) { expired_ = true; return false; }
        if (timed_ && (work & 1023) == 0 && Clock::now() >= deadline_) { expired_ = true; return false; }
        ++work; return true;
    }
    // Create a bounded child budget sharing this deadline and capped to at most max_slice ticks.
    Budget slice(std::uint64_t max_slice) noexcept {
        if (stopped()) return Budget(deadline_, 0, timed_, true);
        const std::uint64_t rem = limit_ - work;
        const std::uint64_t cap = (max_slice < rem) ? max_slice : rem;
        return Budget(deadline_, cap, timed_, false);
    }
    void absorb(Budget const& child) noexcept {
        work += child.work;
        if (work >= limit_ || (timed_ && child.expired_ && child.work < child.limit_)) expired_ = true;
    }
};

// Zero-allocation discounted UCB1 bandit for online Adaptive Operator Selection (AOS).
template<std::size_t K> class OperatorBandit {
    static_assert(K >= 1, "OperatorBandit requires at least one arm");
    std::array<double, K> plays_{};
    std::array<double, K> rewards_{};
    double total_plays_ = 0.0;
    double decay_ = 0.985;
    double c_ = 0.35;
public:
    OperatorBandit(double decay = 0.985, double exploration = 0.35) noexcept :
        decay_((std::isfinite(decay) && decay > 0.0 && decay <= 1.0) ? decay : 0.985),
        c_((std::isfinite(exploration) && exploration >= 0.0) ? exploration : 0.35) {}
    void reset() noexcept {
        plays_.fill(0.0);
        rewards_.fill(0.0);
        total_plays_ = 0.0;
    }
    std::size_t select(Random& rng) const {
        if constexpr (K == 1) {
            (void)rng;
            return 0;
        } else {
            std::size_t unvisited[K];
            std::size_t n_unvisited = 0;
            for (std::size_t k = 0; k < K; ++k) if (plays_[k] < 1e-9) unvisited[n_unvisited++] = k;
            if (n_unvisited > 0) return unvisited[rng.index(n_unvisited)];
            const double log_total = std::log(1.0 + total_plays_);
            std::size_t best_k = 0, ties = 1;
            double best_ucb = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
                const double mean = rewards_[k] / plays_[k];
                const double bonus = c_ * std::sqrt(log_total / plays_[k]);
                const double ucb = mean + bonus;
                if (ucb > best_ucb) { best_ucb = ucb; best_k = k; ties = 1; }
                else if (ucb == best_ucb) { ++ties; if (rng.index(ties) == 0) best_k = k; }
            }
            return best_k;
        }
    }
    void update(std::size_t arm, double reward) noexcept {
        if (arm >= K) return;
        const double r = (reward > 0.0 && std::isfinite(reward)) ? std::min(reward, 1.0) : 0.0;
        total_plays_ = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
            plays_[k] *= decay_;
            rewards_[k] *= decay_;
            total_plays_ += plays_[k];
        }
        plays_[arm] += 1.0;
        rewards_[arm] += r;
        total_plays_ += 1.0;
    }
    double arm_plays(std::size_t arm) const noexcept { return plays_[arm]; }
    double arm_mean(std::size_t arm) const noexcept { return plays_[arm] > 1e-12 ? rewards_[arm] / plays_[arm] : 0.0; }
};

enum class Objective { minimize, maximize };
struct Config {
    std::size_t population = 24;
    std::size_t tournament = 2;
    bool diversity = true;
    bool crowding = false;
    bool renewal = true;
    std::uint64_t stagnation = 600;
    double elite_fraction = 0.15;    // Protected top-quality fraction in Vidal HGS biased fitness
    double diversity_weight = -1.0;  // < 0 selects automatic HGS weight (1 - n_elite / total), else explicit weight
};
struct Stats {
    std::uint64_t children = 0, accepted = 0, duplicates = 0, renewals = 0, improvements = 0, migrations = 0;
};

struct EmptyWorkspace {};

template<class P, class = void> struct GeneOf { using type = int; };
template<class P> struct GeneOf<P, std::void_t<typename P::Gene>> { using type = typename P::Gene; };
template<class P> using MutableGenome = View<typename GeneOf<P>::type>;
template<class P> using ImmutableGenome = View<const typename GeneOf<P>::type>;

template<class P, class = void> struct HasWorkspace : std::false_type {};
template<class P> struct HasWorkspace<P, std::void_t<typename P::Workspace,
    std::enable_if_t<std::is_convertible<decltype(std::declval<const P&>().make_workspace()), typename P::Workspace>::value>>> : std::true_type {};
template<class P, bool = HasWorkspace<P>::value> struct WorkspaceOf { using type = EmptyWorkspace; };
template<class P> struct WorkspaceOf<P, true> { using type = typename P::Workspace; };
template<class P> using WorkspaceRef = typename WorkspaceOf<P>::type&;

// Compile-time detection of workspace-aware vs legacy problem hooks (zero virtual overhead).
namespace detail {
template<class P, class = void> struct HasInitWs : std::false_type {};
template<class P> struct HasInitWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().initialize(
        std::declval<MutableGenome<P>>(), std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::size_t(0)))>> : std::true_type {};

template<class P, class = void> struct HasEvalWs : std::false_type {};
template<class P> struct HasEvalWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().evaluate(
        std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>()))>> : std::true_type {};

template<class P, class = void> struct HasCrossWs : std::false_type {};
template<class P> struct HasCrossWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().crossover(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<MutableGenome<P>>(),
        std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasMutateWs : std::false_type {};
template<class P> struct HasMutateWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().mutate(
        std::declval<MutableGenome<P>>(), std::declval<WorkspaceRef<P>>(), std::declval<Random&>()))>> : std::true_type {};

template<class P, class = void> struct HasRecombineWs : std::false_type {};
template<class P> struct HasRecombineWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().recombine(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<MutableGenome<P>>(),
        std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasRecombinePlain : std::false_type {};
template<class P> struct HasRecombinePlain<P, std::void_t<decltype(std::declval<P&>().recombine(
    std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<MutableGenome<P>>(),
    std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasFeedbackWs : std::false_type {};
template<class P> struct HasFeedbackWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().on_polished(
        std::declval<WorkspaceRef<P>>(), 0.0, 0.0))>> : std::true_type {};

template<class P, class = void> struct HasImproveWs : std::false_type {};
template<class P> struct HasImproveWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().improve(
        std::declval<MutableGenome<P>>(), std::declval<double&>(), std::declval<WorkspaceRef<P>>(),
        std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasImprovePlain : std::false_type {};
template<class P> struct HasImprovePlain<P, std::void_t<decltype(std::declval<P&>().improve(
    std::declval<MutableGenome<P>>(), std::declval<double&>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasDistanceWs : std::false_type {};
template<class P> struct HasDistanceWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().distance(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>()))>> : std::true_type {};

template<class P, class = void> struct HasDistancePlain : std::false_type {};
template<class P> struct HasDistancePlain<P, std::void_t<decltype(std::declval<P&>().distance(
    std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>()))>> : std::true_type {};

template<class P, class = void> struct HasSameWs : std::false_type {};
template<class P> struct HasSameWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().same(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>()))>> : std::true_type {};

template<class P, class = void> struct HasSamePlain : std::false_type {};
template<class P> struct HasSamePlain<P, std::void_t<decltype(std::declval<P&>().same(
    std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>()))>> : std::true_type {};

template<class P, class = void> struct HasHashWs : std::false_type {};
template<class P> struct HasHashWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<P&>().hash(
        std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>()))>> : std::true_type {};

template<class P, class = void> struct HasHashPlain : std::false_type {};
template<class P> struct HasHashPlain<P, std::void_t<decltype(std::declval<P&>().hash(
    std::declval<ImmutableGenome<P>>()))>> : std::true_type {};
} // namespace detail

template<class P, class = void> struct HasImprove : std::bool_constant<detail::HasImproveWs<P>::value || detail::HasImprovePlain<P>::value> {};
template<class P, class = void> struct HasDistance : std::bool_constant<detail::HasDistanceWs<P>::value || detail::HasDistancePlain<P>::value> {};
template<class P, class = void> struct HasSame : std::bool_constant<detail::HasSameWs<P>::value || detail::HasSamePlain<P>::value> {};
template<class P, class = void> struct HasHash : std::bool_constant<detail::HasHashWs<P>::value || detail::HasHashPlain<P>::value> {};
template<class P, class = void> struct HasRecombine : std::bool_constant<detail::HasRecombineWs<P>::value || detail::HasRecombinePlain<P>::value> {};

// Engine owns disjoint parents, child, global elite, optional Workspace and O(1) Zobrist hash table.
// Buffers are prepared once; no allocation occurs inside run().
template<class Problem, Objective Direction = Objective::minimize> class Engine {
    using Gene = typename GeneOf<Problem>::type;
    using Genes = View<Gene>;
    using ConstGenes = View<const Gene>;
    using Ws = typename WorkspaceOf<Problem>::type;
    static constexpr bool use_hash_ = HasHash<Problem>::value;

    Problem& problem_;
    Config config_;
    bool track_diversity_;
    Random rng_;
    std::size_t n_, count_ = 0;
    Ws workspace_;
    std::vector<Gene> population_, child_, best_;
    std::vector<double> fitness_, distances_, child_dist_, novelty_;
    std::vector<std::size_t> order_, diversity_order_, diversity_rank_;
    std::vector<std::uint64_t> hashes_;
    std::vector<std::size_t> hash_table_; // Open-addressed table storing (slot + 1), 0 = empty
    std::size_t hash_mask_ = 0;
    double best_score_;
    std::uint64_t stale_ = 0;

    static Ws init_ws(Problem& p) {
        if constexpr (HasWorkspace<Problem>::value) return p.make_workspace();
        else { (void)p; return EmptyWorkspace{}; }
    }
    static std::size_t next_pow2_table(std::size_t pop) {
        if (pop > (std::numeric_limits<std::size_t>::max() >> 3))
            throw std::invalid_argument("population too large for hash table");
        std::size_t cap = 8;
        while (cap < pop * 4) cap <<= 1;
        return cap;
    }

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    Genes individual(std::size_t i) noexcept { return {population_.data() + i * n_, n_}; }
    ConstGenes individual(std::size_t i) const noexcept { return {population_.data() + i * n_, n_}; }

    void call_initialize(Genes x, std::size_t ordinal) {
        if constexpr (detail::HasInitWs<Problem>::value) problem_.initialize(x, workspace_, rng_, ordinal);
        else problem_.initialize(x, rng_, ordinal);
    }
    double call_evaluate(ConstGenes x) {
        if constexpr (detail::HasEvalWs<Problem>::value) return problem_.evaluate(x, workspace_);
        else return problem_.evaluate(x);
    }
    void call_variation(ConstGenes a, ConstGenes b, Genes out, Budget& budget) {
        if constexpr (detail::HasRecombineWs<Problem>::value) {
            problem_.recombine(a, b, out, workspace_, rng_, budget);
        } else if constexpr (detail::HasRecombinePlain<Problem>::value) {
            problem_.recombine(a, b, out, rng_, budget);
        } else {
            if constexpr (detail::HasCrossWs<Problem>::value) problem_.crossover(a, b, out, workspace_, rng_, budget);
            else problem_.crossover(a, b, out, rng_, budget);
            if constexpr (detail::HasMutateWs<Problem>::value) problem_.mutate(out, workspace_, rng_);
            else problem_.mutate(out, rng_);
        }
    }
    double distance(ConstGenes a, ConstGenes b) {
        if constexpr (detail::HasDistanceWs<Problem>::value) return problem_.distance(a, b, workspace_);
        else if constexpr (detail::HasDistancePlain<Problem>::value) return problem_.distance(a, b);
        else {
            std::size_t diff = 0;
            for (std::size_t i = 0; i < n_; ++i) diff += (a[i] != b[i]);
            return double(diff) / n_;
        }
    }
    bool same_genome(ConstGenes a, ConstGenes b) {
        if constexpr (detail::HasSameWs<Problem>::value) return problem_.same(a, b, workspace_);
        else if constexpr (detail::HasSamePlain<Problem>::value) return problem_.same(a, b);
        else if constexpr (HasDistance<Problem>::value) return distance(a, b) == 0;
        else return std::equal(a.begin(), a.end(), b.begin());
    }
    std::uint64_t compute_hash(ConstGenes x) {
        if constexpr (detail::HasHashWs<Problem>::value) {
            const std::uint64_t h = problem_.hash(x, workspace_);
            return h ? h : 1;
        } else if constexpr (detail::HasHashPlain<Problem>::value) {
            const std::uint64_t h = problem_.hash(x);
            return h ? h : 1;
        } else {
            (void)x;
            return 0;
        }
    }

    // Backward-shift deletion keeps the open-addressed hash table tombstone-free in O(1) expected time.
    void hash_insert(std::size_t slot, std::uint64_t h) noexcept {
        if constexpr (use_hash_) {
            hashes_[slot] = h;
            std::size_t pos = static_cast<std::size_t>(h) & hash_mask_;
            while (hash_table_[pos] != 0) pos = (pos + 1) & hash_mask_;
            hash_table_[pos] = slot + 1;
        } else { (void)slot; (void)h; }
    }
    void hash_erase(std::size_t slot) noexcept {
        if constexpr (use_hash_) {
            const std::uint64_t h = hashes_[slot];
            if (!h) return;
            std::size_t pos = static_cast<std::size_t>(h) & hash_mask_;
            while (hash_table_[pos] != 0 && hash_table_[pos] != slot + 1) pos = (pos + 1) & hash_mask_;
            if (hash_table_[pos] == 0) return;
            std::size_t empty = pos;
            std::size_t cur = (empty + 1) & hash_mask_;
            while (hash_table_[cur] != 0) {
                const std::size_t s = hash_table_[cur] - 1;
                const std::size_t ideal = static_cast<std::size_t>(hashes_[s]) & hash_mask_;
                const bool can_keep = (empty <= cur) ? (ideal > empty && ideal <= cur)
                                                     : (ideal > empty || ideal <= cur);
                if (!can_keep) {
                    hash_table_[empty] = hash_table_[cur];
                    empty = cur;
                }
                cur = (cur + 1) & hash_mask_;
            }
            hash_table_[empty] = 0;
            hashes_[slot] = 0;
        } else { (void)slot; }
    }
    bool hash_contains_duplicate(ConstGenes x, std::uint64_t h, std::size_t skip) {
        if constexpr (use_hash_) {
            std::size_t pos = static_cast<std::size_t>(h) & hash_mask_;
            while (hash_table_[pos] != 0) {
                const std::size_t s = hash_table_[pos] - 1;
                if (s != skip && hashes_[s] == h && same_genome(x, readonly(individual(s)))) {
                    ++stats.duplicates;
                    return true;
                }
                pos = (pos + 1) & hash_mask_;
            }
            return false;
        } else {
            (void)x; (void)h; (void)skip;
            return false;
        }
    }

    void record(ConstGenes x, double score) {
        if (better(score, best_score_)) {
            copy(x, {best_.data(), n_});
            best_score_ = score;
            ++stats.improvements;
            stale_ = 0;
        }
    }
    double polish(Genes x, Budget& budget) {
        double score = call_evaluate(readonly(x));
        if constexpr (detail::HasImproveWs<Problem>::value) {
            problem_.improve(x, score, workspace_, rng_, budget);
            score = call_evaluate(readonly(x));
        } else if constexpr (detail::HasImprovePlain<Problem>::value) {
            problem_.improve(x, score, rng_, budget);
            score = call_evaluate(readonly(x));
        }
        if (!std::isfinite(score)) throw std::domain_error("nonfinite fitness");
        return score;
    }
    std::size_t parent() {
        auto selected = rng_.index(count_);
        for (std::size_t draw = 1; draw < config_.tournament; ++draw) {
            const auto candidate = rng_.index(count_);
            if (!better(fitness_[selected], fitness_[candidate])) selected = candidate;
        }
        return selected;
    }

    // Check uniqueness against all slots != skip; populate child_dist_ when tracking diversity.
    bool is_duplicate(ConstGenes x, std::uint64_t h, std::size_t skip) {
        if constexpr (use_hash_) {
            if (hash_contains_duplicate(x, h, skip)) return true;
            if (track_diversity_) {
                for (std::size_t i = 0; i < count_; ++i) {
                    if (i == skip) continue;
                    const double d = distance(x, readonly(individual(i)));
                    if (d == 0) { ++stats.duplicates; return true; }
                    child_dist_[i] = d;
                }
            }
            return false;
        } else {
            for (std::size_t i = 0; i < count_; ++i) {
                if (i == skip) continue;
                if (track_diversity_) {
                    const double d = distance(x, readonly(individual(i)));
                    if (d == 0) { ++stats.duplicates; return true; }
                    child_dist_[i] = d;
                } else if (same_genome(x, readonly(individual(i)))) {
                    ++stats.duplicates; return true;
                }
            }
            return false;
        }
    }

    void commit(std::size_t slot, ConstGenes x, double score, std::uint64_t h) {
        if constexpr (use_hash_) {
            if (slot < count_) hash_erase(slot);
        }
        copy(x, individual(slot));
        fitness_[slot] = score;
        if constexpr (use_hash_) hash_insert(slot, h);
        if (track_diversity_) {
            const auto P = config_.population;
            for (std::size_t j = 0; j < count_; ++j) {
                const double d = (j == slot) ? 0.0 : child_dist_[j];
                distances_[slot * P + j] = distances_[j * P + slot] = d;
            }
        }
        ++stats.accepted;
    }

    bool insert(ConstGenes cand, double score) {
        if (!track_diversity_ || count_ <= 2) {
            std::size_t victim = 0;
            for (std::size_t i = 1; i < count_; ++i)
                if (better(fitness_[victim], fitness_[i]) || (fitness_[victim] == fitness_[i] && i > victim)) victim = i;
            if (!better(score, fitness_[victim])) return false;
            const auto h = compute_hash(cand);
            if (is_duplicate(cand, h, count_)) return false;
            commit(victim, cand, score, h);
            return true;
        }
        const auto h = compute_hash(cand);
        if (is_duplicate(cand, h, count_)) return false;
        const auto P = config_.population;
        const std::size_t total = count_ + 1;
        const double inf = std::numeric_limits<double>::infinity();
        fitness_[count_] = score;
        double c_first = inf, c_second = inf;
        for (std::size_t i = 0; i < count_; ++i) {
            double first = child_dist_[i], second = inf;
            const double* row = distances_.data() + i * P;
            for (std::size_t j = 0; j < count_; ++j) if (i != j) {
                const double d = row[j];
                if (d < first) { second = first; first = d; }
                else if (d < second) second = d;
            }
            novelty_[i] = (first + second) * 0.5;
            const double cd = child_dist_[i];
            if (cd < c_first) { c_second = c_first; c_first = cd; }
            else if (cd < c_second) c_second = cd;
        }
        novelty_[count_] = (c_first + c_second) * 0.5;
        std::iota(order_.begin(), order_.begin() + total, 0);
        std::sort(order_.begin(), order_.begin() + total, [&](auto a, auto b) {
            return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
        });
        std::iota(diversity_order_.begin(), diversity_order_.begin() + total, 0);
        std::sort(diversity_order_.begin(), diversity_order_.begin() + total, [&](auto a, auto b) {
            return novelty_[a] == novelty_[b] ? a < b : novelty_[a] > novelty_[b];
        });
        for (std::size_t r = 0; r < total; ++r) diversity_rank_[diversity_order_[r]] = r;
        // Vidal HGS-style parametric biased fitness: protect top n_elite distinct individuals unconditionally.
        const std::size_t n_elite = std::min(total - 1,
            std::max(std::size_t(1), static_cast<std::size_t>(std::llround(config_.elite_fraction * double(count_)))));
        const double div_w = (config_.diversity_weight >= 0.0)
            ? config_.diversity_weight
            : (1.0 - double(n_elite) / double(total));
        std::size_t victim = order_[total - 1];
        double worst = -1.0;
        for (std::size_t rank = n_elite; rank < total; ++rank) {
            const auto i = order_[rank];
            const double penalty = double(rank) + div_w * double(diversity_rank_[i]);
            if (penalty > worst) { worst = penalty; victim = i; }
        }
        if (victim == count_) return false;
        commit(victim, cand, score, h);
        return true;
    }
public:
    Stats stats;
    Engine(Problem& problem, std::uint64_t seed, Config config = {}) :
        problem_(problem), config_(config), track_diversity_(config.diversity && !config.crowding),
        rng_(seed), n_(problem.size()), workspace_(init_ws(problem)),
        population_(config.population * n_), child_(n_), best_(n_), fitness_(config.population + 1),
        distances_(track_diversity_ ? config.population * config.population : 0, 0.0),
        child_dist_(track_diversity_ ? config.population : 0),
        novelty_(track_diversity_ ? config.population + 1 : 0),
        order_(config.population + 1),
        diversity_order_(track_diversity_ ? config.population + 1 : 0),
        diversity_rank_(track_diversity_ ? config.population + 1 : 0),
        hashes_(use_hash_ ? config.population : 0, 0),
        hash_table_(use_hash_ ? next_pow2_table(config.population) : 0, 0),
        hash_mask_(use_hash_ ? (hash_table_.size() - 1) : 0),
        best_score_(Direction == Objective::minimize ? std::numeric_limits<double>::infinity()
                                                     : -std::numeric_limits<double>::infinity()) {
        if (!n_ || config.population < 2 || config.tournament < 1 || (config.renewal && config.stagnation < 1) ||
            !std::isfinite(config.elite_fraction) || config.elite_fraction < 0.0 || config.elite_fraction > 1.0 ||
            !std::isfinite(config.diversity_weight))
            throw std::invalid_argument("nonempty genome, population >=2, tournament >=1, stagnation >=1, elite_fraction in [0,1] and finite diversity_weight required");
    }

    void initialize(Budget& budget) {
        if (count_ >= config_.population) return;
        const std::size_t old_count = count_;
        // Always produce at least one valid genome even if preparation consumed the deadline.
        for (std::size_t i = old_count; i < config_.population; ++i) {
            if (i && budget.stopped()) break;
            call_initialize(individual(i), i);
            fitness_[i] = polish(individual(i), budget);
            const auto h = compute_hash(readonly(individual(i)));
            ++count_;
            if constexpr (use_hash_) hash_insert(i, h);
            record(readonly(individual(i)), fitness_[i]);
        }
        if (track_diversity_ && count_ > old_count) {
            const auto P = config_.population;
            for (std::size_t i = old_count; i < count_; ++i) {
                distances_[i * P + i] = 0.0;
                for (std::size_t j = 0; j < i; ++j) {
                    const double d = distance(readonly(individual(i)), readonly(individual(j)));
                    distances_[i * P + j] = distances_[j * P + i] = d;
                }
            }
        }
    }

    void run(Budget& budget) {
        initialize(budget);
        std::size_t crowd_pos = count_;
        while (!budget.stopped() && budget.tick()) {
            ++stale_;
            if (config_.renewal && stale_ >= config_.stagnation && count_ > 1) {
                std::iota(order_.begin(), order_.begin() + count_, 0);
                std::sort(order_.begin(), order_.begin() + count_, [&](auto a, auto b) {
                    return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
                });
                const std::size_t k_renew = std::min(count_ - 1, std::max(std::size_t(1), count_ / 4));
                for (std::size_t i = 0; i < k_renew && !budget.stopped(); ++i) {
                    const std::size_t slot = order_[count_ - 1 - i];
                    call_initialize({child_.data(), n_}, count_ + stats.renewals);
                    const auto score = polish({child_.data(), n_}, budget);
                    record({child_.data(), n_}, score);
                    const auto h = compute_hash({child_.data(), n_});
                    if (!is_duplicate({child_.data(), n_}, h, slot)) commit(slot, {child_.data(), n_}, score, h);
                    ++stats.renewals;
                }
                crowd_pos = count_;
                stale_ = 0;
            } else {
                std::size_t a, b;
                if (config_.crowding && count_ > 1) {
                    if (crowd_pos >= count_) {
                        std::iota(order_.begin(), order_.begin() + count_, 0);
                        rng_.shuffle(order_.data(), count_);
                        crowd_pos = 0;
                    }
                    a = order_[crowd_pos];
                    b = order_[(crowd_pos + 1 == count_) ? 0 : crowd_pos + 1];
                    ++crowd_pos;
                } else {
                    a = parent();
                    b = parent();
                    if (count_ > 1 && b == a) b = (a + 1 + rng_.index(count_ - 1)) % count_;
                }
                const double parent_score = fitness_[a];
                call_variation(readonly(individual(a)), readonly(individual(b)), {child_.data(), n_}, budget);
                const auto score = polish({child_.data(), n_}, budget);
                if constexpr (detail::HasFeedbackWs<Problem>::value) {
                    const double ref_score = better(fitness_[b], parent_score) ? fitness_[b] : parent_score;
                    problem_.on_polished(workspace_, ref_score, score);
                }
                ++stats.children;
                record({child_.data(), n_}, score);
                const ConstGenes cv{child_.data(), n_};
                if (config_.crowding && count_ > 1) {
                    if (better(score, fitness_[a])) {
                        const auto h = compute_hash(cv);
                        if (!is_duplicate(cv, h, count_)) commit(a, cv, score, h);
                    }
                } else {
                    insert(cv, score);
                }
            }
        }
    }

    // Zero-allocation migration injection from another island (side-effect-free on rejection).
    bool inject(ConstGenes migrant, double score) {
        if (migrant.size != n_ || !std::isfinite(score) || count_ <= 1) return false;
        if (config_.crowding) {
            std::size_t victim = 0;
            for (std::size_t i = 1; i < count_; ++i)
                if (better(fitness_[victim], fitness_[i]) || (fitness_[victim] == fitness_[i] && i > victim)) victim = i;
            if (!better(score, fitness_[victim])) return false;
            const auto h = compute_hash(migrant);
            if (is_duplicate(migrant, h, count_)) return false;
            commit(victim, migrant, score, h);
            record(migrant, score);
            ++stats.migrations;
            return true;
        }
        if (insert(migrant, score)) {
            record(migrant, score);
            ++stats.migrations;
            return true;
        }
        return false;
    }

    Ws& workspace() noexcept { return workspace_; }
    const Ws& workspace() const noexcept { return workspace_; }
    ConstGenes best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
    std::size_t population_size() const noexcept { return count_; }
    ConstGenes member(std::size_t i) const noexcept { return individual(i); }
    double member_score(std::size_t i) const noexcept { return fitness_[i]; }
};

#ifndef GA_CODINGAME
struct IslandConfig {
    std::size_t islands = 3;
    std::uint64_t migration_work = 400000;
    Config base = {};
    bool heterogeneous = true; // Alternate crowding-exploitation and diversity-exploration islands
};

// Deterministic ring-topology multi-island evolutionary orchestrator.
// Zero allocations inside run(); fixed-work runs remain bit-for-bit reproducible.
template<class Problem, Objective Direction = Objective::minimize> class IslandEngine {
    using Gene = typename GeneOf<Problem>::type;
    using ConstGenes = View<const Gene>;
    Problem& problem_;
    IslandConfig cfg_;
    std::size_t n_;
    std::vector<Engine<Problem, Direction>> islands_;
    std::vector<Gene> best_, migrant_buf_;
    double best_score_;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    void sync_best() {
        for (auto const& isl : islands_) {
            if (isl.population_size() > 0 && better(isl.best_score(), best_score_)) {
                best_score_ = isl.best_score();
                copy(isl.best(), {best_.data(), n_});
            }
        }
    }
public:
    Stats stats;
    IslandEngine(Problem& problem, std::uint64_t seed, IslandConfig cfg = {}) :
        problem_(problem), cfg_(cfg), n_(problem.size()), best_(n_), migrant_buf_(n_),
        best_score_(Direction == Objective::minimize ? std::numeric_limits<double>::infinity()
                                                     : -std::numeric_limits<double>::infinity()) {
        if (cfg.islands < 1 || cfg.migration_work < 1)
            throw std::invalid_argument("islands >= 1 and migration_work >= 1 required");
        islands_.reserve(cfg.islands);
        for (std::size_t m = 0; m < cfg.islands; ++m) {
            Config ic = cfg.base;
            if (cfg.heterogeneous && cfg.islands > 1) {
                if (m % 2 == 0) { ic.crowding = true; ic.diversity = false; }
                else { ic.crowding = false; ic.diversity = true; ic.tournament = std::max<std::size_t>(2, ic.tournament); }
            }
            islands_.emplace_back(problem_, mix64(seed ^ (UINT64_C(0x9e3779b97f4a7c15) * (m + 1))), ic);
        }
    }

    void run(Budget& budget) {
        const std::size_t M = islands_.size();
        // Avoid starving islands 1..M-1 when total fixed-work budget is smaller than M * migration_work.
        std::uint64_t slice_work = cfg_.migration_work;
        if (!budget.is_timed() && M > 1 && budget.limit() < slice_work * M) {
            slice_work = std::max<std::uint64_t>(1, budget.limit() / (M * 2));
        }
        while (!budget.stopped()) {
            for (std::size_t m = 0; m < M; ++m) {
                if (budget.stopped()) break;
                Budget sub = budget.slice(slice_work);
                islands_[m].run(sub);
                budget.absorb(sub);
            }
            sync_best();
            if (M > 1 && !budget.stopped()) {
                // Synchronous ring migration: snapshot island 0 and shift backward so no island cascades.
                const bool has0 = (islands_[0].population_size() > 0 && std::isfinite(islands_[0].best_score()));
                const double score0 = has0 ? islands_[0].best_score() : 0.0;
                if (has0) copy(islands_[0].best(), {migrant_buf_.data(), n_});
                for (std::size_t m = M - 1; m >= 1; --m) {
                    const auto& src = islands_[m];
                    auto& dst = islands_[(m + 1) % M];
                    if (src.population_size() > 0 && std::isfinite(src.best_score())) {
                        dst.inject(src.best(), src.best_score());
                    }
                }
                if (has0) islands_[1].inject({migrant_buf_.data(), n_}, score0);
                sync_best();
            }
        }
        // Guarantee at least island 0 produced a valid solution even on zero-budget start.
        if (!std::isfinite(best_score_)) {
            islands_[0].initialize(budget);
            sync_best();
        }
        stats = {};
        for (auto const& isl : islands_) {
            stats.children += isl.stats.children;
            stats.accepted += isl.stats.accepted;
            stats.duplicates += isl.stats.duplicates;
            stats.renewals += isl.stats.renewals;
            stats.improvements += isl.stats.improvements;
            stats.migrations += isl.stats.migrations;
        }
    }

    std::size_t island_count() const noexcept { return islands_.size(); }
    Engine<Problem, Direction>& island(std::size_t m) noexcept { return islands_[m]; }
    const Engine<Problem, Direction>& island(std::size_t m) const noexcept { return islands_[m]; }
    ConstGenes best() const noexcept { return {best_.data(), n_}; }
    double best_score() const noexcept { return best_score_; }
};
#endif
} // namespace ga
