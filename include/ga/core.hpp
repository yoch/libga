#pragma once
#include <algorithm>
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
};
using Genes = View<int>;
using ConstGenes = View<const int>;
template<class T> inline View<const T> readonly(View<T> x) { return {x.data, x.size}; }
template<class T> inline void copy(View<const T> a, View<T> b) { std::copy(a.begin(), a.end(), b.begin()); }

// SplitMix64: one explicit stream, including shuffles. Rejection avoids modulo bias.
class Random {
    std::uint64_t state_;
public:
    explicit Random(std::uint64_t seed) : state_(seed) {}
    std::uint64_t next() {
        auto z = (state_ += UINT64_C(0x9e3779b97f4a7c15));
        z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
        return z ^ (z >> 31);
    }
    std::size_t index(std::size_t n) {
        if (!n) throw std::invalid_argument("empty random range");
        const auto threshold = -std::uint64_t(n) % n;
        std::uint64_t x; do { x = next(); } while (x < threshold);
        return x % n;
    }
    double unit() { return (next() >> 11) * 0x1.0p-53; }
    template<class T> void shuffle(T* p, std::size_t n) {
        for (std::size_t i=n; i>1; --i) std::swap(p[i-1], p[index(i)]);
    }
};

class Budget {
public:
    using Clock = std::chrono::steady_clock;
    std::uint64_t work = 0;
private:
    Clock::time_point deadline_;
    std::uint64_t limit_;
    bool timed_, expired_ = false;
public:
    // A work unit is one problem-defined inner-loop attempt, or one engine step.
    explicit Budget(std::uint64_t limit) : limit_(limit), timed_(false) {}
    Budget(Clock::time_point start, double seconds) :
        deadline_(start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds))),
        limit_(std::numeric_limits<std::uint64_t>::max()), timed_(true) {}
    bool stopped() {
        if (!expired_ && (work >= limit_ || (timed_ && Clock::now() >= deadline_))) expired_=true;
        return expired_;
    }
    double seconds_left() const {return timed_ ? std::chrono::duration<double>(deadline_-Clock::now()).count() : std::numeric_limits<double>::infinity();}
    bool tick() {
        if (expired_ || work >= limit_) { expired_=true; return false; }
        if (timed_ && (work & 63)==0 && Clock::now() >= deadline_) { expired_=true; return false; }
        ++work; return true;
    }
};

enum class Objective { minimize, maximize };
struct Config {
    std::size_t population = 24;
    std::size_t tournament = 2;
    bool diversity = true;
    bool renewal = true;
    std::uint64_t stagnation = 600;
};
struct Stats {
    std::uint64_t children=0, accepted=0, duplicates=0, renewals=0, improvements=0;
};

template<class P, class=void> struct GeneOf { using type=int; };
template<class P> struct GeneOf<P,std::void_t<typename P::Gene>> {using type=typename P::Gene;};
template<class P> using MutableGenome=View<typename GeneOf<P>::type>;
template<class P> using ImmutableGenome=View<const typename GeneOf<P>::type>;

// Optional hooks; absence of improve() or distance() is supported, without virtual calls.
template<class P, class=void> struct HasImprove : std::false_type {};
template<class P> struct HasImprove<P, std::void_t<decltype(std::declval<P&>().improve(
    std::declval<MutableGenome<P>>(), std::declval<double&>(), std::declval<Random&>(), std::declval<Budget&>()))>> : std::true_type {};
template<class P, class=void> struct HasDistance : std::false_type {};
template<class P> struct HasDistance<P, std::void_t<decltype(std::declval<P&>().distance(
    std::declval<ImmutableGenome<P>>(), std::declval<ImmutableGenome<P>>()))>> : std::true_type {};

// Problem owns operator scratch. Engine owns disjoint parents, child and global elite.
// prepare buffers once; no allocation occurs inside step()/run().
template<class Problem, Objective Direction = Objective::minimize> class Engine {
    using Gene=typename GeneOf<Problem>::type;
    using Genes=View<Gene>;
    using ConstGenes=View<const Gene>;
    Problem& problem_;
    Config config_;
    Random rng_;
    std::size_t n_, count_=0;
    std::vector<Gene> population_, child_, best_;
    std::vector<double> fitness_, distances_, novelty_;
    std::vector<std::size_t> order_, diversity_order_;
    double best_score_;
    std::uint64_t stale_=0;
    bool better(double a, double b) const {
        if constexpr(Direction==Objective::minimize) return a < b;
        else return a > b;
    }
    Genes individual(std::size_t i) { return {population_.data()+i*n_, n_}; }
    ConstGenes individual(std::size_t i) const { return {population_.data()+i*n_, n_}; }
    double distance(ConstGenes a, ConstGenes b) {
        if constexpr(HasDistance<Problem>::value) return problem_.distance(a,b);
        else { std::size_t different=0; for(std::size_t i=0;i<n_;++i) different += a[i]!=b[i]; return double(different)/n_; }
    }
    void record(ConstGenes x, double score) {
        if (better(score,best_score_)) { copy(x,{best_.data(),n_}); best_score_=score; ++stats.improvements; stale_=0; }
    }
    double polish(Genes x, Budget& budget) {
        double score=problem_.evaluate(readonly(x));
        if constexpr(HasImprove<Problem>::value) problem_.improve(x,score,rng_,budget);
        // One evaluation after a whole local search, to remove accumulated FP drift.
        score=problem_.evaluate(readonly(x));
        if(!std::isfinite(score)) throw std::domain_error("nonfinite fitness");
        return score;
    }
    void update_distances(std::size_t i) {
        for(std::size_t j=0;j<count_;++j) {
            const auto d=i==j ? 0 : distance(readonly(individual(i)),readonly(individual(j)));
            distances_[i*config_.population+j]=distances_[j*config_.population+i]=d;
        }
    }
    void ranks() {
        std::iota(order_.begin(),order_.begin()+count_,0);
        std::sort(order_.begin(),order_.begin()+count_,[&](auto a,auto b){
            return fitness_[a]==fitness_[b] ? a<b : better(fitness_[a],fitness_[b]);
        });
    }
    std::size_t parent() {
        auto selected=rng_.index(count_);
        for(std::size_t draw=1;draw<config_.tournament;++draw) {
            const auto candidate=rng_.index(count_);
            if(!better(fitness_[selected],fitness_[candidate])) selected=candidate;
        }
        return selected;
    }
    bool insert(double score, bool force=false) {
        // Exact equivalence supplied by distance==0, not just an unchecked hash.
        for(std::size_t i=0;i<count_;++i) if(distance({child_.data(),n_},readonly(individual(i)))==0) {
            ++stats.duplicates; return false;
        }
        ranks();
        std::size_t victim=order_[count_-1];
        if(config_.diversity && count_>2) {
            for(std::size_t i=0;i<count_;++i) {
                double first=2, second=2;
                for(std::size_t j=0;j<count_;++j) if(i!=j) {
                    const auto d=distances_[i*config_.population+j];
                    if(d<first) {second=first;first=d;} else if(d<second) second=d;
                }
                novelty_[i]=(first+second)*0.5;
            }
            std::iota(diversity_order_.begin(),diversity_order_.begin()+count_,0);
            std::sort(diversity_order_.begin(),diversity_order_.begin()+count_,[&](auto a,auto b){
                return novelty_[a]==novelty_[b] ? a<b : novelty_[a]>novelty_[b];
            });
            // Rank of poor quality + rank of proximity; always protect best population member.
            double worst=-1;
            for(std::size_t rank=1;rank<count_;++rank) {
                auto i=order_[rank];
                const auto dr=std::find(diversity_order_.begin(),diversity_order_.begin()+count_,i)-diversity_order_.begin();
                const double penalty=double(rank)+0.35*double(dr);
                if(penalty>worst) {worst=penalty;victim=i;}
            }
        }
        if(!force && !config_.diversity && !better(score,fitness_[victim])) return false;
        copy({child_.data(),n_},individual(victim)); fitness_[victim]=score;
        if(config_.diversity) update_distances(victim);
        ++stats.accepted; return true;
    }
public:
    Stats stats;
    Engine(Problem& problem, std::uint64_t seed, Config config={}) : problem_(problem),config_(config),rng_(seed),n_(problem.size()),
        population_(config.population*n_),child_(n_),best_(n_),fitness_(config.population),
        distances_(config.population*config.population),novelty_(config.population),order_(config.population),diversity_order_(config.population),
        best_score_(Direction==Objective::minimize ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity()) {
        if(!n_ || config.population<2 || config.tournament<1) throw std::invalid_argument("nonempty genome, population >=2 and tournament >=1 required");
    }
    void initialize(Budget& budget) {
        if(count_) return;
        // First valid genome even if input/preparation consumed the deadline.
        for(std::size_t i=0;i<config_.population;++i) {
            if(i && budget.stopped()) break;
            problem_.initialize(individual(i),rng_,i);
            fitness_[i]=polish(individual(i),budget);
            ++count_; record(readonly(individual(i)),fitness_[i]);
        }
        if(config_.diversity) for(std::size_t i=0;i<count_;++i) update_distances(i);
    }
    void run(Budget& budget) {
        initialize(budget);
        while(!budget.stopped() && budget.tick()) {
            ++stale_;
            if(config_.renewal && stale_>=config_.stagnation && count_>1) {
                // Replace a quarter of the population, while retaining an independent elite.
                for(std::size_t i=0;i<std::max(std::size_t(1),count_/4) && !budget.stopped();++i) {
                    problem_.initialize({child_.data(),n_},rng_,count_+stats.renewals);
                    const auto score=polish({child_.data(),n_},budget);
                    record({child_.data(),n_},score); insert(score,true); ++stats.renewals;
                }
                stale_=0;
            } else {
                const auto a=parent(); auto b=parent();
                if(count_>1 && b==a) b=(a+1+rng_.index(count_-1))%count_;
                problem_.crossover(readonly(individual(a)),readonly(individual(b)),{child_.data(),n_},rng_,budget);
                problem_.mutate({child_.data(),n_},rng_);
                const auto score=polish({child_.data(),n_},budget);
                ++stats.children; record({child_.data(),n_},score); insert(score);
            }
        }
    }
    ConstGenes best() const { return {best_.data(),n_}; }
    double best_score() const { return best_score_; }
    std::size_t population_size() const { return count_; }
    ConstGenes member(std::size_t i) const { return individual(i); }
    double member_score(std::size_t i) const { return fitness_[i]; }
};
} // namespace ga
