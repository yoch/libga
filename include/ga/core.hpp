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
#ifndef GA_CODINGAME
#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#endif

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

// Cooperative work/deadline budget:
// - One tick represents one engine-level step (individual initialization, child generation, renewal,
//   or migration barrier) or one problem-defined inner-loop step.
// - At zero budget (Budget(0) or already-expired deadline), Engine::initialize still produces one
//   valid individual without calling improve() so best() is always defined.
// - Non-timed Budget(work) never reads any clock (bit-exact work trajectories).
// - Timed Budget(start, seconds) supports two distinct polling granularities:
//   * tick(): fine-grained homogeneous kernels (adaptive check_mask_ from 1/1 up to 1/1024 ticks).
//   * evaluation_tick(): potentially expensive black-box evaluations (unconditional clock poll,
//     resetting check_mask_ = 0 so sudden intra-loop fast-to-slow phase shifts never lag).
#ifndef GA_CODINGAME
template<class ClockT>
class BasicBudget {
public:
    using Clock = ClockT;
    std::uint64_t work = 0;
private:
    typename Clock::time_point deadline_{};
    typename Clock::time_point last_check_{};
    std::uint64_t limit_;
    std::uint64_t check_mask_ = 0;
    bool timed_, expired_ = false;
    BasicBudget(typename Clock::time_point deadline, std::uint64_t limit, bool timed, bool expired = false) noexcept :
        deadline_(deadline), last_check_(timed ? Clock::now() : typename Clock::time_point{}),
        limit_(limit), timed_(timed), expired_(expired) {}
public:
    explicit BasicBudget(std::uint64_t limit) : limit_(limit), timed_(false) {}
    BasicBudget(typename Clock::time_point start, double seconds) :
        last_check_(start), limit_(std::numeric_limits<std::uint64_t>::max()), timed_(true) {
        if (!std::isfinite(seconds) || seconds < 0.0 || seconds > 1e9)
            throw std::invalid_argument("invalid time budget");
        deadline_ = start + std::chrono::duration_cast<typename Clock::duration>(std::chrono::duration<double>(seconds));
    }
    bool stopped() noexcept {
        if (!expired_ && (work >= limit_ || (timed_ && Clock::now() >= deadline_))) expired_ = true;
        return expired_;
    }
    // Wall-clock deadline check only (ignores work >= limit_ so an already-reserved tick in a timed slice() can finish).
    bool deadline_expired() noexcept {
        if (!timed_) return false;
        if (Clock::now() >= deadline_) { expired_ = true; return true; }
        return false;
    }
    // Reset adaptive polling interval (e.g. when reusing a timed budget across different loop speeds).
    void reset_poll() noexcept {
        if (timed_) { check_mask_ = 0; last_check_ = Clock::now(); }
    }
    bool is_timed() const noexcept { return timed_; }
    std::uint64_t limit() const noexcept { return limit_; }
    std::uint64_t check_mask() const noexcept { return check_mask_; }
    std::uint64_t remaining() const noexcept { return (expired_ || work >= limit_) ? 0 : (limit_ - work); }
    double seconds_left() const noexcept {
        return timed_ ? std::chrono::duration<double>(deadline_ - Clock::now()).count()
                      : std::numeric_limits<double>::infinity();
    }
    // Fine-grained kernel tick with adaptive clock polling (50-200 us target reaction band).
    bool tick() noexcept {
        if (expired_ || work >= limit_) { expired_ = true; return false; }
        if (timed_ && (work & check_mask_) == 0) {
            const auto now = Clock::now();
            if (now >= deadline_) { expired_ = true; return false; }
            if (work > 0) {
                const auto dt = now - last_check_;
                const auto rem = deadline_ - now;
                if (rem <= std::chrono::microseconds(500) && dt >= std::chrono::microseconds(10)) {
                    check_mask_ >>= 2;
                } else if (dt < std::chrono::microseconds(50) && rem > std::chrono::milliseconds(2)) {
                    check_mask_ = (check_mask_ < 1023) ? ((check_mask_ << 2) | 3) : 1023;
                } else if (dt >= std::chrono::microseconds(200)) {
                    check_mask_ = (dt >= std::chrono::microseconds(500)) ? 0 : (check_mask_ >> 2);
                }
            }
            last_check_ = now;
        }
        ++work; return true;
    }
    // Expensive black-box evaluation tick: zero clock reads when !timed_; unconditional clock check when timed_.
    bool evaluation_tick() noexcept {
        if (expired_ || work >= limit_) { expired_ = true; return false; }
        if (timed_) {
            const auto now = Clock::now();
            last_check_ = now;
            check_mask_ = 0;
            if (now >= deadline_) { expired_ = true; return false; }
        }
        ++work; return true;
    }
    // Create a bounded child budget sharing this deadline (optionally capped to max_seconds) and at most max_slice ticks.
    // Non-positive max_seconds yields an immediately expired timed slice; non-finite or > 1e9 max_seconds keeps parent deadline.
    BasicBudget slice(std::uint64_t max_slice, double max_seconds = std::numeric_limits<double>::infinity()) noexcept {
        if (stopped()) return BasicBudget(timed_ ? Clock::now() : deadline_, 0, timed_, true);
        const std::uint64_t rem = limit_ - work;
        const std::uint64_t cap = (max_slice < rem) ? max_slice : rem;
        typename Clock::time_point dl = deadline_;
        if (timed_ && std::isfinite(max_seconds)) {
            if (max_seconds <= 0.0) return BasicBudget(Clock::now(), 0, true, true);
            if (max_seconds <= 1e9) {
                const auto sub_dl = Clock::now() + std::chrono::duration_cast<typename Clock::duration>(
                    std::chrono::duration<double>(max_seconds));
                if (sub_dl < dl) dl = sub_dl;
            }
        }
        return BasicBudget(dl, cap, timed_, false);
    }
    void absorb(BasicBudget const& child) noexcept {
        if (child.work > std::numeric_limits<std::uint64_t>::max() - work)
            work = std::numeric_limits<std::uint64_t>::max();
        else
            work += child.work;
        if (work >= limit_) { expired_ = true; return; }
        if (timed_) {
            const auto now = Clock::now();
            last_check_ = now;
            check_mask_ = 0;
            if (now >= deadline_) expired_ = true;
        }
    }
};
using Budget = BasicBudget<std::chrono::steady_clock>;
#else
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
    std::uint64_t remaining() const noexcept { return (expired_ || work >= limit_) ? 0 : (limit_ - work); }
    double seconds_left() const noexcept {
        return timed_ ? std::chrono::duration<double>(deadline_ - Clock::now()).count()
                      : std::numeric_limits<double>::infinity();
    }
    bool tick() noexcept {
        if (expired_ || work >= limit_) { expired_ = true; return false; }
        if (timed_ && (work & 1023) == 0 && Clock::now() >= deadline_) { expired_ = true; return false; }
        ++work; return true;
    }
    Budget slice(std::uint64_t max_slice, double max_seconds = std::numeric_limits<double>::infinity()) noexcept {
        if (stopped()) return Budget(deadline_, 0, timed_, true);
        const std::uint64_t rem = limit_ - work;
        const std::uint64_t cap = (max_slice < rem) ? max_slice : rem;
        Clock::time_point dl = deadline_;
        if (timed_ && std::isfinite(max_seconds)) {
            if (max_seconds <= 0.0) return Budget(deadline_, 0, true, true);
            if (max_seconds <= 1e9) {
                const auto sub_dl = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(max_seconds));
                if (sub_dl < dl) dl = sub_dl;
            }
        }
        return Budget(dl, cap, timed_, false);
    }
    void absorb(Budget const& child) noexcept {
        if (child.work > std::numeric_limits<std::uint64_t>::max() - work)
            work = std::numeric_limits<std::uint64_t>::max();
        else
            work += child.work;
        if (work >= limit_ || (timed_ && Clock::now() >= deadline_)) expired_ = true;
    }
};
#endif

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

template<class P, class = void> struct HasWorkspaceType : std::false_type {};
template<class P> struct HasWorkspaceType<P, std::void_t<typename P::Workspace>> : std::true_type {};

template<class P, class = void> struct HasWorkspace : std::false_type {};
template<class P> struct HasWorkspace<P, std::void_t<typename P::Workspace,
    std::enable_if_t<
        std::is_same<std::decay_t<decltype(std::declval<const P&>().make_workspace())>, typename P::Workspace>::value ||
        std::is_convertible<decltype(std::declval<const P&>().make_workspace()), typename P::Workspace>::value
    >>> : std::true_type {};
template<class P, bool = HasWorkspace<P>::value> struct WorkspaceOf { using type = EmptyWorkspace; };
template<class P> struct WorkspaceOf<P, true> { using type = typename P::Workspace; };
template<class P> using WorkspaceRef = typename WorkspaceOf<P>::type&;

// Compile-time detection of workspace-aware vs legacy problem hooks (zero virtual overhead).
// Reentrancy policy:
// - Workspace Problems (defining `struct Workspace` + `make_workspace() const`) MUST expose `const`-qualified
//   hooks (all Has*Ws and plain fallbacks are detected & dispatched via `const P&`). Note: `const` qualification
//   prevents accidental writes to normal members, but does not make a user Problem thread-safe if it uses
//   unsynchronized `mutable` members or shared global state.
// - Legacy Problems (without `struct Workspace`) are matched and dispatched via `P&` with explicit stateful semantics.
namespace detail {
template<class P> using PlainRef = std::conditional_t<HasWorkspace<P>::value, const P&, P&>;

template<class S, class = void> struct ScoreTraits {
    static bool is_finite(S const& s) noexcept {
        if constexpr (std::is_floating_point<S>::value) return std::isfinite(s);
        else return true;
    }
    template<Objective D> static S worst() noexcept {
        if constexpr (std::is_floating_point<S>::value) {
            return (D == Objective::minimize) ? std::numeric_limits<S>::infinity()
                                              : -std::numeric_limits<S>::infinity();
        } else {
            return (D == Objective::minimize) ? std::numeric_limits<S>::max()
                                              : std::numeric_limits<S>::lowest();
        }
    }
};
template<class S> struct ScoreTraits<S, std::void_t<
    decltype(S::worst_min()), decltype(S::worst_max()), decltype(std::declval<S const&>().is_finite())>> {
    static bool is_finite(S const& s) noexcept { return static_cast<bool>(s.is_finite()); }
    template<Objective D> static S worst() noexcept {
        if constexpr (D == Objective::minimize) return S::worst_min();
        else return S::worst_max();
    }
};

template<class P, class = void> struct HasInitWs : std::false_type {};
template<class P> struct HasInitWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().initialize(
        std::declval<MutableGenome<P>>(), std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::size_t(0)))>> : std::true_type {};

template<class P, class = void> struct HasEvalWs : std::false_type {};
template<class P> struct HasEvalWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().evaluate(
        std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>()))>> : std::true_type {};

template<class P, bool = HasEvalWs<P>::value> struct ScoreOf {
    using type = std::decay_t<decltype(std::declval<PlainRef<P>>().evaluate(std::declval<ImmutableGenome<P>>()))>;
};
template<class P> struct ScoreOf<P, true> {
    using type = std::decay_t<decltype(std::declval<const P&>().evaluate(std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>()))>;
};

template<class P, class = void> struct HasCrossWs : std::false_type {};
template<class P> struct HasCrossWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().crossover(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<MutableGenome<P>>(),
        std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasMutateWs : std::false_type {};
template<class P> struct HasMutateWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().mutate(
        std::declval<MutableGenome<P>>(), std::declval<WorkspaceRef<P>>(), std::declval<Random&>()))>> : std::true_type {};

#ifndef GA_CODINGAME
template<class P, class = void> struct HasRecombineScoredWs : std::false_type {};
template<class P> struct HasRecombineScoredWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().recombine(
        std::declval<ImmutableGenome<P>>(), std::declval<typename ScoreOf<P>::type const&>(),
        std::declval<ImmutableGenome<P>>(), std::declval<typename ScoreOf<P>::type const&>(),
        std::declval<MutableGenome<P>>(), std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};
#endif

template<class P, class = void> struct HasRecombineWs : std::false_type {};
template<class P> struct HasRecombineWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().recombine(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<MutableGenome<P>>(),
        std::declval<WorkspaceRef<P>>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasRecombinePlain : std::false_type {};
template<class P> struct HasRecombinePlain<P, std::void_t<decltype(std::declval<PlainRef<P>>().recombine(
    std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<MutableGenome<P>>(),
    std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasFeedbackWs : std::false_type {};
template<class P> struct HasFeedbackWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().on_polished(
        std::declval<WorkspaceRef<P>>(), std::declval<typename ScoreOf<P>::type const&>(), std::declval<typename ScoreOf<P>::type const&>()))>> : std::true_type {};

template<class P, class = void> struct HasImproveWs : std::false_type {};
template<class P> struct HasImproveWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    decltype(std::declval<const P&>().improve(
        std::declval<MutableGenome<P>>(), std::declval<typename ScoreOf<P>::type&>(), std::declval<WorkspaceRef<P>>(),
        std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasImprovePlain : std::false_type {};
template<class P> struct HasImprovePlain<P, std::void_t<decltype(std::declval<PlainRef<P>>().improve(
    std::declval<MutableGenome<P>>(), std::declval<typename ScoreOf<P>::type&>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};

template<class P, class = void> struct HasDistanceWs : std::false_type {};
template<class P> struct HasDistanceWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    std::enable_if_t<std::is_convertible<decltype(std::declval<const P&>().distance(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>())), double>::value>>> : std::true_type {};

template<class P, class = void> struct HasDistancePlain : std::false_type {};
template<class P> struct HasDistancePlain<P, std::void_t<
    std::enable_if_t<std::is_convertible<decltype(std::declval<PlainRef<P>>().distance(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>())), double>::value>>> : std::true_type {};

template<class P, class = void> struct HasSameWs : std::false_type {};
template<class P> struct HasSameWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    std::enable_if_t<std::is_convertible<decltype(std::declval<const P&>().same(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>())), bool>::value>>> : std::true_type {};

template<class P, class = void> struct HasSamePlain : std::false_type {};
template<class P> struct HasSamePlain<P, std::void_t<
    std::enable_if_t<std::is_convertible<decltype(std::declval<PlainRef<P>>().same(
        std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>())), bool>::value>>> : std::true_type {};

template<class P, class = void> struct HasHashWs : std::false_type {};
template<class P> struct HasHashWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    std::enable_if_t<std::is_convertible<decltype(std::declval<const P&>().hash(
        std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>())), std::uint64_t>::value>>> : std::true_type {};

template<class P, class = void> struct HasHashPlain : std::false_type {};
template<class P> struct HasHashPlain<P, std::void_t<
    std::enable_if_t<std::is_convertible<decltype(std::declval<PlainRef<P>>().hash(
        std::declval<ImmutableGenome<P>>())), std::uint64_t>::value>>> : std::true_type {};

template<class P, class = void> struct HasValidWs : std::false_type {};
template<class P> struct HasValidWs<P, std::void_t<std::enable_if_t<HasWorkspace<P>::value>,
    std::enable_if_t<std::is_convertible<decltype(std::declval<const P&>().valid(
        std::declval<ImmutableGenome<P>>(), std::declval<WorkspaceRef<P>>())), bool>::value>>> : std::true_type {};

template<class P, class = void> struct HasValidPlain : std::false_type {};
template<class P> struct HasValidPlain<P, std::void_t<
    std::enable_if_t<std::is_convertible<decltype(std::declval<PlainRef<P>>().valid(
        std::declval<ImmutableGenome<P>>())), bool>::value>>> : std::true_type {};

#ifndef GA_CODINGAME
template<class P, class = void> struct TrustImproveScore : std::false_type {};
template<class P> struct TrustImproveScore<P, std::void_t<
    std::enable_if_t<std::is_same<decltype(&P::improve_returns_exact_score), const bool*>::value>,
    std::bool_constant<P::improve_returns_exact_score>>>
    : std::bool_constant<P::improve_returns_exact_score> {};
#endif
} // namespace detail

template<class P, class = void> struct HasImprove : std::bool_constant<detail::HasImproveWs<P>::value || detail::HasImprovePlain<P>::value> {};
template<class P, class = void> struct HasDistance : std::bool_constant<detail::HasDistanceWs<P>::value || detail::HasDistancePlain<P>::value> {};
template<class P, class = void> struct HasSame : std::bool_constant<detail::HasSameWs<P>::value || detail::HasSamePlain<P>::value> {};
template<class P, class = void> struct HasHash : std::bool_constant<detail::HasHashWs<P>::value || detail::HasHashPlain<P>::value> {};
template<class P, class = void> struct HasRecombine : std::bool_constant<detail::HasRecombineWs<P>::value || detail::HasRecombinePlain<P>::value> {};
template<class P, class = void> struct HasValid : std::bool_constant<detail::HasValidWs<P>::value || detail::HasValidPlain<P>::value> {};
template<class P> using ScoreOf = typename detail::ScoreOf<P>::type;

#ifndef GA_CODINGAME
template<class Problem, Objective Direction> class IslandEngine;
template<class Problem, Objective Direction> class ParallelIslandEngine;
#endif

// Engine owns disjoint parents, child, global elite, optional Workspace and O(1) Zobrist hash table.
// Buffers are prepared once; no allocation occurs inside run().
// Population invariant: slots 0..count_-1 are pairwise distinct and bijectively indexed in hash_table_.
template<class Problem, Objective Direction = Objective::minimize> class Engine {
    static_assert(!HasWorkspaceType<Problem>::value || HasWorkspace<Problem>::value,
                  "Problem defines struct Workspace but lacks 'Workspace make_workspace() const'");
    using Gene = typename GeneOf<Problem>::type;
    using Score = ScoreOf<Problem>;
    using Genes = View<Gene>;
    using ConstGenes = View<const Gene>;
    using Ws = typename WorkspaceOf<Problem>::type;
    static constexpr bool use_hash_ = HasHash<Problem>::value;

#ifndef GA_CODINGAME
    friend class IslandEngine<Problem, Direction>;
    template<class P2, Objective D2> friend class ParallelIslandEngine;
#endif

    Problem& problem_;
    Config config_;
    bool track_diversity_;
    Random rng_;
    std::size_t n_, count_ = 0, init_ordinal_ = 0;
    bool has_best_ = false;
    Ws workspace_;
    std::vector<Gene> population_, child_, best_;
    std::vector<Score> fitness_;
    std::vector<double> distances_, child_dist_, novelty_;
    std::vector<std::size_t> order_, diversity_order_, diversity_rank_;
    std::vector<std::uint64_t> hashes_;
    std::vector<std::size_t> hash_table_; // Open-addressed table storing (slot + 1), 0 = empty
    std::size_t hash_mask_ = 0;
    Score best_score_;
    std::uint64_t stale_ = 0;

    static Ws init_ws(Problem& p) {
        if constexpr (HasWorkspace<Problem>::value) return p.make_workspace();
        else { (void)p; return EmptyWorkspace{}; }
    }
    static std::size_t validate_config(std::size_t n, Config const& cfg) {
        if (!n || cfg.population < 2 || cfg.tournament < 1 || (cfg.renewal && cfg.stagnation < 1) ||
            !std::isfinite(cfg.elite_fraction) || cfg.elite_fraction < 0.0 || cfg.elite_fraction > 1.0 ||
            !std::isfinite(cfg.diversity_weight))
            throw std::invalid_argument("nonempty genome, population >=2, tournament >=1, stagnation >=1, elite_fraction in [0,1] and finite diversity_weight required");
        if (cfg.population > std::numeric_limits<std::size_t>::max() - 1)
            throw std::invalid_argument("population overflow");
        return n;
    }
    static std::size_t checked_mul(std::size_t a, std::size_t b) {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::invalid_argument("buffer size overflow");
        return a * b;
    }
    static std::size_t next_pow2_table(std::size_t pop) {
        if (pop > (std::numeric_limits<std::size_t>::max() >> 3))
            throw std::invalid_argument("population too large for hash table");
        std::size_t cap = 8;
        while (cap < pop * 4) cap <<= 1;
        return cap;
    }

    static bool better(Score const& a, Score const& b)
        noexcept(Direction == Objective::minimize ? noexcept(a < b) : noexcept(a > b)) {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static bool score_finite(Score const& s) noexcept {
        return detail::ScoreTraits<Score>::is_finite(s);
    }
    Genes individual(std::size_t i) noexcept { return {population_.data() + i * n_, n_}; }
    ConstGenes individual(std::size_t i) const noexcept { return {population_.data() + i * n_, n_}; }

    const Problem& cp() const noexcept { return problem_; }
    detail::PlainRef<Problem> pp() noexcept { return problem_; }
    void call_initialize(Genes x, std::size_t ordinal) {
        if constexpr (detail::HasInitWs<Problem>::value) cp().initialize(x, workspace_, rng_, ordinal);
        else pp().initialize(x, rng_, ordinal);
    }
    Score call_evaluate(ConstGenes x) {
        if constexpr (detail::HasEvalWs<Problem>::value) return cp().evaluate(x, workspace_);
        else return pp().evaluate(x);
    }
    bool call_valid(ConstGenes x) {
        if constexpr (detail::HasValidWs<Problem>::value) return static_cast<bool>(cp().valid(x, workspace_));
        else if constexpr (detail::HasValidPlain<Problem>::value) return static_cast<bool>(pp().valid(x));
        else { (void)x; return true; }
    }
    void call_variation(ConstGenes a, Score const& fa, ConstGenes b, Score const& fb, Genes out, Budget& budget) {
#ifndef GA_CODINGAME
        if constexpr (detail::HasRecombineScoredWs<Problem>::value) {
            cp().recombine(a, fa, b, fb, out, workspace_, rng_, budget);
        } else
#endif
        if constexpr (detail::HasRecombineWs<Problem>::value) {
            (void)fa; (void)fb;
            cp().recombine(a, b, out, workspace_, rng_, budget);
        } else if constexpr (detail::HasRecombinePlain<Problem>::value) {
            (void)fa; (void)fb;
            pp().recombine(a, b, out, rng_, budget);
        } else {
            (void)fa; (void)fb;
            if constexpr (detail::HasCrossWs<Problem>::value) cp().crossover(a, b, out, workspace_, rng_, budget);
            else pp().crossover(a, b, out, rng_, budget);
            if constexpr (detail::HasMutateWs<Problem>::value) cp().mutate(out, workspace_, rng_);
            else pp().mutate(out, rng_);
        }
    }
    double distance(ConstGenes a, ConstGenes b) {
        double d;
        if constexpr (detail::HasDistanceWs<Problem>::value) d = cp().distance(a, b, workspace_);
        else if constexpr (detail::HasDistancePlain<Problem>::value) d = pp().distance(a, b);
        else {
            std::size_t diff = 0;
            for (std::size_t i = 0; i < n_; ++i) diff += (a[i] != b[i]);
            d = double(diff) / double(n_);
        }
        if (!std::isfinite(d) || d < 0.0) throw std::domain_error("invalid nonfinite or negative distance");
        return d;
    }
    bool same_genome(ConstGenes a, ConstGenes b) {
        if constexpr (detail::HasSameWs<Problem>::value) return static_cast<bool>(cp().same(a, b, workspace_));
        else if constexpr (detail::HasSamePlain<Problem>::value) return static_cast<bool>(pp().same(a, b));
        else if constexpr (HasDistance<Problem>::value) return distance(a, b) == 0.0;
        else return std::equal(a.begin(), a.end(), b.begin());
    }
    std::uint64_t compute_hash(ConstGenes x) {
        if constexpr (detail::HasHashWs<Problem>::value) {
            const std::uint64_t h = static_cast<std::uint64_t>(cp().hash(x, workspace_));
            return h ? h : 1;
        } else if constexpr (detail::HasHashPlain<Problem>::value) {
            const std::uint64_t h = static_cast<std::uint64_t>(pp().hash(x));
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
    bool hash_contains_duplicate(ConstGenes x, std::uint64_t h, std::size_t skip, bool count_dup) {
        if constexpr (use_hash_) {
            std::size_t pos = static_cast<std::size_t>(h) & hash_mask_;
            while (hash_table_[pos] != 0) {
                const std::size_t s = hash_table_[pos] - 1;
                if (s != skip && hashes_[s] == h && same_genome(x, readonly(individual(s)))) {
                    if (count_dup) ++stats.duplicates;
                    return true;
                }
                pos = (pos + 1) & hash_mask_;
            }
            return false;
        } else {
            (void)x; (void)h; (void)skip; (void)count_dup;
            return false;
        }
    }

    void record(ConstGenes x, Score const& score) {
        if (!has_best_ || better(score, best_score_)) {
            Score tmp(score);
            copy(x, {best_.data(), n_});
            best_score_ = std::move(tmp);
            has_best_ = true;
            ++stats.improvements;
            stale_ = 0;
        }
    }
    Score polish(Genes x, Budget& budget) {
        Score score = call_evaluate(readonly(x));
        if (!score_finite(score)) throw std::domain_error("nonfinite fitness");
        if (!budget.stopped()) {
            bool modified = true;
            if constexpr (detail::HasImproveWs<Problem>::value) {
                using Ret = decltype(cp().improve(x, score, workspace_, rng_, budget));
                if constexpr (std::is_same<Ret, bool>::value) modified = cp().improve(x, score, workspace_, rng_, budget);
                else cp().improve(x, score, workspace_, rng_, budget);
            } else if constexpr (detail::HasImprovePlain<Problem>::value) {
                using Ret = decltype(pp().improve(x, score, rng_, budget));
                if constexpr (std::is_same<Ret, bool>::value) modified = pp().improve(x, score, rng_, budget);
                else pp().improve(x, score, rng_, budget);
            } else {
                modified = false;
            }
            if (modified) {
#ifndef GA_CODINGAME
                if constexpr (!detail::TrustImproveScore<Problem>::value) {
                    score = call_evaluate(readonly(x));
                }
#else
                score = call_evaluate(readonly(x));
#endif
                if (!score_finite(score)) throw std::domain_error("nonfinite fitness");
            }
        }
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
    bool is_duplicate(ConstGenes x, std::uint64_t h, std::size_t skip, bool count_dup = true) {
        if constexpr (use_hash_) {
            if (hash_contains_duplicate(x, h, skip, count_dup)) return true;
            if (track_diversity_) {
                for (std::size_t i = 0; i < count_; ++i) {
                    if (i == skip) continue;
                    const double d = distance(x, readonly(individual(i)));
                    if (d == 0.0) { if (count_dup) ++stats.duplicates; return true; }
                    child_dist_[i] = d;
                }
            }
            return false;
        } else {
            for (std::size_t i = 0; i < count_; ++i) {
                if (i == skip) continue;
                if (track_diversity_) {
                    const double d = distance(x, readonly(individual(i)));
                    if (d == 0.0) { if (count_dup) ++stats.duplicates; return true; }
                    child_dist_[i] = d;
                } else if (same_genome(x, readonly(individual(i)))) {
                    if (count_dup) ++stats.duplicates;
                    return true;
                }
            }
            return false;
        }
    }

    void commit(std::size_t slot, ConstGenes x, Score const& score, std::uint64_t h, bool count_acc = true) {
        Score tmp(score);
        const bool appending = (slot == count_);
        copy(x, individual(slot));
        fitness_[slot] = std::move(tmp);
        if constexpr (use_hash_) {
            if (!appending) hash_erase(slot);
        }
        if (appending) ++count_;
        if constexpr (use_hash_) hash_insert(slot, h);
        if (track_diversity_) {
            const auto P = config_.population;
            for (std::size_t j = 0; j < count_; ++j) {
                const double d = (j == slot) ? 0.0 : child_dist_[j];
                distances_[slot * P + j] = distances_[j * P + slot] = d;
            }
        }
        if (count_acc) ++stats.accepted;
    }

    bool insert(ConstGenes cand, Score const& score, bool count_dup = true) {
        if (count_ < config_.population) {
            const auto h = compute_hash(cand);
            if (is_duplicate(cand, h, count_, count_dup)) return false;
            commit(count_, cand, score, h);
            return true;
        }
        if (!track_diversity_ || count_ <= 2) {
            std::size_t victim = 0;
            for (std::size_t i = 1; i < count_; ++i)
                if (better(fitness_[victim], fitness_[i]) || (fitness_[victim] == fitness_[i] && i > victim)) victim = i;
            if (!better(score, fitness_[victim])) return false;
            const auto h = compute_hash(cand);
            if (is_duplicate(cand, h, count_, count_dup)) return false;
            commit(victim, cand, score, h);
            return true;
        }
        const auto h = compute_hash(cand);
        if (is_duplicate(cand, h, count_, count_dup)) return false;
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

#ifndef GA_CODINGAME
    // Trusted internal migration path (used by IslandEngine between sibling engines sharing the same Problem).
    // Strictly side-effect-free on rejection (no stats or population mutation).
    bool inject_trusted(ConstGenes migrant, Score const& score) {
        if (migrant.size != n_ || !score_finite(score)) return false;
        if (count_ < config_.population) {
            const auto h = compute_hash(migrant);
            if (is_duplicate(migrant, h, count_, false)) return false;
            commit(count_, migrant, score, h);
            record(migrant, score);
            ++stats.migrations;
            return true;
        }
        if (config_.crowding) {
            std::size_t victim = 0;
            for (std::size_t i = 1; i < count_; ++i)
                if (better(fitness_[victim], fitness_[i]) || (fitness_[victim] == fitness_[i] && i > victim)) victim = i;
            if (!better(score, fitness_[victim])) return false;
            const auto h = compute_hash(migrant);
            if (is_duplicate(migrant, h, count_, false)) return false;
            commit(victim, migrant, score, h);
            record(migrant, score);
            ++stats.migrations;
            return true;
        }
        if (insert(migrant, score, false)) {
            record(migrant, score);
            ++stats.migrations;
            return true;
        }
        return false;
    }
#endif

public:
    Stats stats;
    Engine(Problem& problem, std::uint64_t seed, Config config = {}) :
        problem_(problem), config_(config), track_diversity_(config.diversity && !config.crowding),
        rng_(seed), n_(validate_config(problem.size(), config)), workspace_(init_ws(problem)),
        population_(checked_mul(config.population, n_)), child_(n_), best_(n_),
        fitness_(config.population + 1, detail::ScoreTraits<Score>::template worst<Direction>()),
        distances_(track_diversity_ ? checked_mul(config.population, config.population) : 0, 0.0),
        child_dist_(track_diversity_ ? config.population : 0),
        novelty_(track_diversity_ ? config.population + 1 : 0),
        order_(config.population + 1),
        diversity_order_(track_diversity_ ? config.population + 1 : 0),
        diversity_rank_(track_diversity_ ? config.population + 1 : 0),
        hashes_(use_hash_ ? config.population : 0, 0),
        hash_table_(use_hash_ ? next_pow2_table(config.population) : 0, 0),
        hash_mask_(use_hash_ ? (hash_table_.size() - 1) : 0),
        best_score_(detail::ScoreTraits<Score>::template worst<Direction>()) {}

    void initialize(Budget& budget) {
        if (count_ >= config_.population) return;
        const std::size_t max_consec_dups = std::max<std::size_t>(8, config_.population);
        std::size_t consec_dups = 0;
        // Always produce at least one valid genome even if budget is zero or already expired.
        // Temporary duplicate cap prevents infinite loops on tiny spaces while allowing later renewal/run() recovery.
        while (count_ < config_.population) {
            if (count_ > 0) {
                if (budget.stopped() || !budget.tick()) break;
            } else {
                (void)budget.tick();
            }
            const Genes cv{child_.data(), n_};
            call_initialize(cv, init_ordinal_++);
            const Score score = polish(cv, budget);
            const ConstGenes ccv = readonly(cv);
            const auto h = compute_hash(ccv);
            const bool dup = is_duplicate(ccv, h, count_, true);
            record(ccv, score);
            if (!dup) {
                commit(count_, ccv, score, h, false);
                consec_dups = 0;
            } else if (++consec_dups >= max_consec_dups) {
                break;
            }
        }
    }

    void run(Budget& budget) {
        initialize(budget);
        std::size_t crowd_pos = count_;
        while (!budget.stopped() && budget.tick()) {
            ++stale_;
            if (config_.renewal && stale_ >= config_.stagnation && count_ >= 1) {
                if (count_ < config_.population) {
                    // Population under-filled due to temporary init saturation: probe fresh ordinals & expand!
                    const std::size_t k_probe = std::max<std::size_t>(1, config_.population / 4);
                    for (std::size_t i = 0; i < k_probe && count_ < config_.population; ++i) {
                        if (i > 0 && (budget.stopped() || !budget.tick())) break;
                        call_initialize({child_.data(), n_}, init_ordinal_++);
                        const Score score = polish({child_.data(), n_}, budget);
                        const ConstGenes cv{child_.data(), n_};
                        const auto h = compute_hash(cv);
                        const bool dup = is_duplicate(cv, h, count_, true);
                        record(cv, score);
                        if (!dup) commit(count_, cv, score, h);
                        ++stats.renewals;
                    }
                } else if (count_ > 1) {
                    std::iota(order_.begin(), order_.begin() + count_, 0);
                    std::sort(order_.begin(), order_.begin() + count_, [&](auto a, auto b) {
                        return fitness_[a] == fitness_[b] ? a < b : better(fitness_[a], fitness_[b]);
                    });
                    const std::size_t k_renew = std::min(count_ - 1, std::max(std::size_t(1), count_ / 4));
                    for (std::size_t i = 0; i < k_renew; ++i) {
                        if (i > 0 && (budget.stopped() || !budget.tick())) break;
                        const std::size_t slot = order_[count_ - 1 - i];
                        call_initialize({child_.data(), n_}, init_ordinal_++);
                        const Score score = polish({child_.data(), n_}, budget);
                        const ConstGenes cv{child_.data(), n_};
                        const auto h = compute_hash(cv);
                        const bool dup = is_duplicate(cv, h, slot, true);
                        record(cv, score);
                        if (!dup) commit(slot, cv, score, h);
                        ++stats.renewals;
                    }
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
                const Score parent_score = fitness_[a];
                const Score b_score = fitness_[b];
                call_variation(readonly(individual(a)), parent_score, readonly(individual(b)), b_score, {child_.data(), n_}, budget);
                const Score score = polish({child_.data(), n_}, budget);
                if constexpr (detail::HasFeedbackWs<Problem>::value) {
                    const Score ref_score = better(b_score, parent_score) ? b_score : parent_score;
                    cp().on_polished(workspace_, ref_score, score);
                }
                ++stats.children;
                const ConstGenes cv{child_.data(), n_};
                record(cv, score);
                if (config_.crowding && count_ > 1) {
                    if (count_ < config_.population) {
                        const auto h = compute_hash(cv);
                        if (!is_duplicate(cv, h, count_, true)) commit(count_, cv, score, h);
                    } else if (better(score, fitness_[a])) {
                        const auto h = compute_hash(cv);
                        if (!is_duplicate(cv, h, count_, true)) commit(a, cv, score, h);
                    }
                } else {
                    insert(cv, score, true);
                }
            }
        }
    }

#ifndef GA_CODINGAME
    // Verified public injection API: validates genome (if Problem defines valid()) and recomputes score.
    // Side-effect-free on rejection (stats, best and population remain unchanged).
    bool inject(ConstGenes migrant) {
        if (migrant.size != n_ || !call_valid(migrant)) return false;
        const Score score = call_evaluate(migrant);
        return inject_trusted(migrant, score);
    }
#endif

    Ws& workspace() noexcept { return workspace_; }
    const Ws& workspace() const noexcept { return workspace_; }
    bool has_best() const noexcept { return has_best_; }
    ConstGenes best() const noexcept { return {best_.data(), n_}; }
    Score best_score() const noexcept { return best_score_; }
    std::size_t population_size() const noexcept { return count_; }
    ConstGenes member(std::size_t i) const noexcept { return individual(i); }
    Score member_score(std::size_t i) const noexcept { return fitness_[i]; }
};

#ifndef GA_CODINGAME
struct IslandConfig {
    std::size_t islands = 3;
    std::uint64_t migration_work = 400000;
    Config base = {};
    bool heterogeneous = true; // Alternate crowding-exploitation and diversity-exploration islands
};

// Deterministic sequential ring-topology multi-island evolutionary orchestrator.
// Zero allocations inside run(); fixed-work runs remain bit-for-bit reproducible.
template<class Problem, Objective Direction = Objective::minimize> class IslandEngine {
    using Gene = typename GeneOf<Problem>::type;
    using Score = ScoreOf<Problem>;
    using ConstGenes = View<const Gene>;
    Problem& problem_;
    IslandConfig cfg_;
    std::size_t n_;
    std::vector<Engine<Problem, Direction>> islands_;
    std::vector<Gene> best_, migrant_buf_;
    Score best_score_;
    bool has_best_ = false;

    static bool better(Score const& a, Score const& b)
        noexcept(Direction == Objective::minimize ? noexcept(a < b) : noexcept(a > b)) {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    void sync_best() {
        for (auto const& isl : islands_) {
            if (isl.has_best() && (!has_best_ || better(isl.best_score(), best_score_))) {
                Score tmp(isl.best_score());
                copy(isl.best(), {best_.data(), n_});
                best_score_ = std::move(tmp);
                has_best_ = true;
            }
        }
    }
    void sync_stats() noexcept {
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
public:
    Stats stats;
    IslandEngine(Problem& problem, std::uint64_t seed, IslandConfig cfg = {}) :
        problem_(problem), cfg_(cfg), n_(problem.size()), best_(n_), migrant_buf_(n_),
        best_score_(detail::ScoreTraits<Score>::template worst<Direction>()) {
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
        // Scale slice_work to remaining work (not total limit) so resumed or short budgets do not starve islands 1..M-1.
        std::uint64_t slice_work = cfg_.migration_work;
        if (!budget.is_timed() && M > 1) {
            const std::uint64_t rem = budget.remaining();
            if (rem / M < slice_work) {
                slice_work = std::max<std::uint64_t>(1, rem / (M * 2));
            }
        }
        struct SyncGuard {
            IslandEngine* self;
            ~SyncGuard() {
                try { self->sync_best(); } catch (...) {}
                self->sync_stats();
            }
        } guard{this};

        while (!budget.stopped()) {
            const double time_cap = (budget.is_timed() && M > 1)
                ? std::max(0.001, budget.seconds_left() / double(M * 2))
                : std::numeric_limits<double>::infinity();
            for (std::size_t m = 0; m < M; ++m) {
                if (budget.stopped()) break;
                Budget sub = budget.slice(slice_work, time_cap);
                struct AbsorbGuard {
                    Budget& parent;
                    Budget& child;
                    ~AbsorbGuard() { parent.absorb(child); }
                } ag{budget, sub};
                islands_[m].run(sub);
            }
            sync_best();
            if (M > 1 && !budget.stopped() && budget.tick()) {
                // Synchronous ring migration: snapshot island 0 and shift backward so no island cascades.
                const bool has0 = islands_[0].has_best();
                const Score score0 = has0 ? islands_[0].best_score() : detail::ScoreTraits<Score>::template worst<Direction>();
                if (has0) copy(islands_[0].best(), {migrant_buf_.data(), n_});
                for (std::size_t m = M - 1; m >= 1; --m) {
                    const auto& src = islands_[m];
                    auto& dst = islands_[(m + 1) % M];
                    if (src.has_best()) {
                        dst.inject_trusted(src.best(), src.best_score());
                    }
                }
                if (has0) islands_[1].inject_trusted({migrant_buf_.data(), n_}, score0);
                sync_best();
            }
        }
        // Guarantee at least island 0 produced a valid solution even on zero-budget start.
        if (!has_best_) {
            islands_[0].initialize(budget);
            sync_best();
        }
    }

    std::size_t island_count() const noexcept { return islands_.size(); }
    Engine<Problem, Direction>& island(std::size_t m) noexcept { return islands_[m]; }
    const Engine<Problem, Direction>& island(std::size_t m) const noexcept { return islands_[m]; }
    bool has_best() const noexcept { return has_best_; }
    ConstGenes best() const noexcept { return {best_.data(), n_}; }
    Score best_score() const noexcept { return best_score_; }
};

struct ParallelIslandConfig {
    std::size_t islands = 4;              // Number of concurrent worker islands (1 .. 4096)
    std::uint64_t migration_work = 400000; // Work slice per island between asynchronous ring mailbox polls
                                           // (same default as IslandConfig: small slices truncate local search)
    double migration_seconds = 0.010;     // Wall-clock slice cap (seconds) for timed Budgets
    Config base = {};
    bool heterogeneous = true;            // Alternate crowding-exploitation and diversity-exploration islands
};

// Native C++17 multi-threaded asynchronous ring-mailbox island orchestrator.
// DETERMINISM: unlike Engine and IslandEngine, results are NOT reproducible for islands > 1, even under a fixed
// work Budget and a fixed seed: islands claim work slices from a shared atomic counter and read migrants
// asynchronously, so the work each island receives and the migrants it sees depend on thread scheduling.
// With islands == 1 the run is deterministic. Use IslandEngine when bit-reproducibility is required.
// - Instantiates per-island Engine<const BaseProblem, Direction> so const-thread-safety & per-thread Workspace
//   isolation are enforced statically at compile time.
// - Cache-line padded per-island Mailboxes eliminate global lock contention; global winner & Stats reduction
//   run lock-free after worker thread join.
// - Zero heap allocations inside worker loops (all mailbox & incoming buffers pre-allocated in constructor).
template<class Problem, Objective Direction = Objective::minimize> class ParallelIslandEngine {
    using BaseProblem = std::remove_const_t<Problem>;
    using ConstProblem = const BaseProblem;
    using Gene = typename GeneOf<ConstProblem>::type;
    using Score = ScoreOf<ConstProblem>;
    using ConstGenes = View<const Gene>;

    struct alignas(64) Mailbox {
        std::mutex mtx;
        std::uint64_t version = 0;
        std::vector<Gene> genes;
        Score score;
        Mailbox() : score(detail::ScoreTraits<Score>::template worst<Direction>()) {}
    };

public:
    static constexpr std::size_t max_islands = 4096; // one std::thread per island

private:
    // Validated before any allocation; the bound also lets compilers prove the Mailbox[] size cannot overflow
    // (GCC 16 -Walloc-size-larger-than otherwise reports the new[] overflow path of an unbounded count).
    static ParallelIslandConfig validated(ParallelIslandConfig const& cfg) {
        if (cfg.islands < 1 || cfg.islands > max_islands || cfg.migration_work < 1 ||
            !std::isfinite(cfg.migration_seconds) || cfg.migration_seconds <= 0.0)
            throw std::invalid_argument("1 <= islands <= 4096, migration_work >= 1 and finite migration_seconds > 0 required");
        return cfg;
    }

    ConstProblem& problem_;
    ParallelIslandConfig cfg_;
    std::size_t n_;
    std::vector<Engine<ConstProblem, Direction>> islands_;
    std::unique_ptr<Mailbox[]> mailboxes_;
    std::vector<Gene> best_, incoming_buf_;
    std::vector<std::uint64_t> seen_ver_, work_used_;
    std::vector<Score> published_score_;
    std::vector<unsigned char> has_published_;
    Score best_score_;
    bool has_best_ = false;

    static bool better(Score const& a, Score const& b)
        noexcept(Direction == Objective::minimize ? noexcept(a < b) : noexcept(a > b)) {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    void sync_best() {
        for (auto const& isl : islands_) {
            if (isl.has_best() && (!has_best_ || better(isl.best_score(), best_score_))) {
                Score tmp(isl.best_score());
                copy(isl.best(), {best_.data(), n_});
                best_score_ = std::move(tmp);
                has_best_ = true;
            }
        }
    }
    void sync_stats() noexcept {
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

public:
    Stats stats;

    ParallelIslandEngine(ConstProblem& problem, std::uint64_t seed, ParallelIslandConfig cfg = {}) :
        problem_(problem), cfg_(validated(cfg)), n_(problem.size()),
        mailboxes_(std::make_unique<Mailbox[]>(std::min(cfg_.islands, max_islands))),
        best_(n_),
        incoming_buf_(Engine<ConstProblem, Direction>::checked_mul(std::max<std::size_t>(1, cfg.islands), n_)),
        seen_ver_(cfg.islands, 0),
        work_used_(cfg.islands, 0),
        published_score_(cfg.islands, detail::ScoreTraits<Score>::template worst<Direction>()),
        has_published_(cfg.islands, 0),
        best_score_(detail::ScoreTraits<Score>::template worst<Direction>()) {
        islands_.reserve(cfg.islands);
        for (std::size_t m = 0; m < cfg.islands; ++m) {
            mailboxes_[m].genes.resize(n_);
            Config ic = cfg.base;
            if (cfg.heterogeneous && cfg.islands > 1) {
                if (m % 2 == 0) { ic.crowding = true; ic.diversity = false; }
                else { ic.crowding = false; ic.diversity = true; ic.tournament = std::max<std::size_t>(2, ic.tournament); }
            }
            islands_.emplace_back(problem_, mix64(seed ^ (UINT64_C(0x9e3779b97f4a7c15) * (m + 1))), ic);
        }
    }

    bool inject(ConstGenes migrant) {
        const bool ok = islands_[0].inject(migrant);
        if (ok) {
            sync_best();
            sync_stats();
        }
        return ok;
    }

    void run(Budget& budget) {
        const std::size_t M = islands_.size();
        struct SyncGuard {
            ParallelIslandEngine* self;
            ~SyncGuard() {
                try { self->sync_best(); } catch (...) {}
                self->sync_stats();
            }
        } guard{this};

        if (budget.stopped()) {
            if (!has_best_) islands_[0].initialize(budget);
            return;
        }
        if (M == 1) {
            islands_[0].run(budget);
            if (!islands_[0].has_best()) islands_[0].initialize(budget);
            return;
        }

        const bool timed = budget.is_timed();
        const std::uint64_t total_rem = budget.remaining();
        const Budget time_snap = budget.slice(total_rem);
        std::uint64_t base_slice = cfg_.migration_work;
        if (total_rem / M < base_slice) {
            base_slice = std::max<std::uint64_t>(1, total_rem / (M * 2));
        }

        std::fill(work_used_.begin(), work_used_.end(), 0);
        std::atomic<std::uint64_t> claimed_work{0};
        std::atomic<bool> stop_flag{false};
        std::mutex err_mtx;
        std::exception_ptr first_err = nullptr;

        auto worker_fn = [&](std::size_t m) {
            try {
                auto& eng = islands_[m];
                const std::size_t prev = (m == 0) ? (M - 1) : (m - 1);
                Gene* my_in = incoming_buf_.data() + m * n_;
                Score in_score = detail::ScoreTraits<Score>::template worst<Direction>();

                while (!stop_flag.load(std::memory_order_relaxed)) {
                    double rem_sec = std::numeric_limits<double>::infinity();
                    if (timed) {
                        rem_sec = time_snap.seconds_left();
                        if (rem_sec <= 0.0) break;
                    }
                    std::uint64_t claim = 0;
                    std::uint64_t cur = claimed_work.load(std::memory_order_relaxed);
                    while (cur < total_rem) {
                        const std::uint64_t take = std::min(base_slice, total_rem - cur);
                        if (claimed_work.compare_exchange_weak(cur, cur + take, std::memory_order_relaxed)) {
                            claim = take;
                            break;
                        }
                    }
                    if (claim == 0) break;

                    Budget sub = timed
                        ? Budget(Budget::Clock::now(), std::min(rem_sec, cfg_.migration_seconds)).slice(claim)
                        : Budget(claim);
                    eng.run(sub);
                    work_used_[m] += sub.work;
                    if (sub.work < claim) {
                        claimed_work.fetch_sub(claim - sub.work, std::memory_order_relaxed);
                    }

                    if (eng.has_best() && (!has_published_[m] || better(eng.best_score(), published_score_[m]))) {
                        published_score_[m] = eng.best_score();
                        has_published_[m] = 1;
                        std::lock_guard<std::mutex> lk(mailboxes_[m].mtx);
                        copy(eng.best(), {mailboxes_[m].genes.data(), n_});
                        mailboxes_[m].score = published_score_[m];
                        ++mailboxes_[m].version;
                    }

                    bool got_migrant = false;
                    {
                        std::lock_guard<std::mutex> lk(mailboxes_[prev].mtx);
                        if (mailboxes_[prev].version != seen_ver_[m]) {
                            seen_ver_[m] = mailboxes_[prev].version;
                            copy(ConstGenes{mailboxes_[prev].genes.data(), n_}, View<Gene>{my_in, n_});
                            in_score = mailboxes_[prev].score;
                            got_migrant = true;
                        }
                    }
                    if (got_migrant) {
                        eng.inject_trusted({my_in, n_}, in_score);
                    }
                }
            } catch (...) {
                stop_flag.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) first_err = std::current_exception();
            }
        };

        std::vector<std::thread> workers;
        workers.reserve(M - 1);
        struct JoinGuard {
            std::vector<std::thread>& ths;
            std::atomic<bool>& stop;
            ~JoinGuard() {
                // On an exceptional exit (e.g. std::thread creation failure) ask running islands to stop at their
                // next slice boundary instead of letting them consume the whole remaining budget.
                stop.store(true, std::memory_order_relaxed);
                for (auto& t : ths) if (t.joinable()) t.join();
            }
        } jg{workers, stop_flag};

        for (std::size_t m = 1; m < M; ++m) workers.emplace_back(worker_fn, m);
        worker_fn(0);
        for (auto& t : workers) if (t.joinable()) t.join();

        std::uint64_t tot_work = 0;
        for (std::uint64_t w : work_used_) {
            tot_work = (w > std::numeric_limits<std::uint64_t>::max() - tot_work)
                ? std::numeric_limits<std::uint64_t>::max()
                : (tot_work + w);
        }
        Budget absorbed(tot_work);
        absorbed.work = tot_work;
        budget.absorb(absorbed);

        if (first_err) std::rethrow_exception(first_err);
        sync_best();
        if (!has_best_) {
            islands_[0].initialize(budget);
        }
    }

    std::size_t island_count() const noexcept { return islands_.size(); }
    Engine<ConstProblem, Direction>& island(std::size_t m) noexcept { return islands_[m]; }
    const Engine<ConstProblem, Direction>& island(std::size_t m) const noexcept { return islands_[m]; }
    bool has_best() const noexcept { return has_best_; }
    ConstGenes best() const noexcept { return {best_.data(), n_}; }
    Score best_score() const noexcept { return best_score_; }
};
#endif
} // namespace ga
