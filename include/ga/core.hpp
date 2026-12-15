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

// SplitMix64: one explicit stream, including shuffles. Lemire's method avoids modulo bias and division.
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
#if defined(__SIZEOF_INT128__)
        __extension__ using u128 = unsigned __int128;
        const std::uint64_t range = static_cast<std::uint64_t>(n);
        u128 m = static_cast<u128>(next()) * range;
        std::uint64_t l = static_cast<std::uint64_t>(m);
        if (l < range) {
            const std::uint64_t t = -range % range;
            while (l < t) {
                m = static_cast<u128>(next()) * range;
                l = static_cast<std::uint64_t>(m);
            }
        }
        return static_cast<std::size_t>(m >> 64);
#else
        const auto threshold = -std::uint64_t(n) % n;
        std::uint64_t x; do { x = next(); } while (x < threshold);
        return x % n;
#endif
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
        if (timed_ && (work & 1023)==0 && Clock::now() >= deadline_) { expired_=true; return false; }
        ++work; return true;
    }
};

enum class Objective { minimize, maximize };
struct Config {
    std::size_t population = 24;
    std::size_t tournament = 2;
    bool diversity = true;
    bool crowding = false;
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
template<class P, class=void> struct HasPrepareDistance : std::false_type {};
template<class P> struct HasPrepareDistance<P, std::void_t<
    decltype(std::declval<P&>().prepare_distance(std::declval<ImmutableGenome<P>>())),
    decltype(std::declval<P&>().distance_prepared(std::declval<ImmutableGenome<P>>()))>> : std::true_type {};

// Problem owns operator scratch. Engine owns disjoint parents, child and global elite.
// Prepare buffers once; no allocation occurs inside step()/run().
template<class Problem, Objective Direction = Objective::minimize> class Engine {
    using Gene=typename GeneOf<Problem>::type;
    using Genes=View<Gene>;
    using ConstGenes=View<const Gene>;
    Problem& problem_;
    Config config_;
    Random rng_;
    std::size_t n_, count_=0;
    std::vector<Gene> population_, child_, best_;
    std::vector<double> fitness_, distances_, child_dist_, novelty_;
    std::vector<std::size_t> order_, diversity_order_, diversity_rank_;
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
    bool same_genome(ConstGenes a, ConstGenes b) {
        if constexpr(HasDistance<Problem>::value) return problem_.distance(a,b)==0;
        else return std::equal(a.begin(),a.end(),b.begin());
    }
    void record(ConstGenes x, double score) {
        if (better(score,best_score_)) { copy(x,{best_.data(),n_}); best_score_=score; ++stats.improvements; stale_=0; }
    }
    double polish(Genes x, Budget& budget) {
        double score=problem_.evaluate(readonly(x));
        if constexpr(HasImprove<Problem>::value) {
            problem_.improve(x,score,rng_,budget);
            // One evaluation after a whole local search, to remove accumulated FP drift.
            score=problem_.evaluate(readonly(x));
        }
        if(!std::isfinite(score)) throw std::domain_error("nonfinite fitness");
        return score;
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
        const ConstGenes child_view{child_.data(),n_};
        if(!config_.diversity || count_<=2) {
            std::size_t victim=0;
            for(std::size_t i=1;i<count_;++i) {
                if(better(fitness_[victim],fitness_[i]) || (fitness_[victim]==fitness_[i] && i>victim)) victim=i;
            }
            if(!force && !better(score,fitness_[victim])) return false;
            if constexpr(HasPrepareDistance<Problem>::value) {
                problem_.prepare_distance(child_view);
                for(std::size_t i=0;i<count_;++i) if(problem_.distance_prepared(readonly(individual(i)))==0) {
                    ++stats.duplicates; return false;
                }
            } else {
                for(std::size_t i=0;i<count_;++i) if(same_genome(child_view,readonly(individual(i)))) {
                    ++stats.duplicates; return false;
                }
            }
            copy(child_view,individual(victim)); fitness_[victim]=score;
            if(config_.diversity) {
                const auto P=config_.population;
                if constexpr(HasPrepareDistance<Problem>::value) {
                    problem_.prepare_distance(readonly(individual(victim)));
                    for(std::size_t j=0;j<count_;++j) {
                        const double d=j==victim ? 0.0 : problem_.distance_prepared(readonly(individual(j)));
                        distances_[victim*P+j]=distances_[j*P+victim]=d;
                    }
                } else {
                    for(std::size_t j=0;j<count_;++j) {
                        const double d=j==victim ? 0.0 : distance(readonly(individual(victim)),readonly(individual(j)));
                        distances_[victim*P+j]=distances_[j*P+victim]=d;
                    }
                }
            }
            ++stats.accepted; return true;
        }
        // Compute distances to child once: duplicate detection and O(P) cache update.
        if constexpr(HasPrepareDistance<Problem>::value) {
            problem_.prepare_distance(child_view);
            for(std::size_t i=0;i<count_;++i) {
                const double d=problem_.distance_prepared(readonly(individual(i)));
                if(d==0) { ++stats.duplicates; return false; }
                child_dist_[i]=d;
            }
        } else {
            for(std::size_t i=0;i<count_;++i) {
                const double d=distance(child_view,readonly(individual(i)));
                if(d==0) { ++stats.duplicates; return false; }
                child_dist_[i]=d;
            }
        }
        const auto P=config_.population;
        const std::size_t total=count_+1;
        fitness_[count_]=score;
        // Novelty over the augmented (count_ + 1) pool: average distance to 2 nearest neighbours.
        double c_first=2, c_second=2;
        for(std::size_t i=0;i<count_;++i) {
            double first=child_dist_[i], second=2;
            const double* row=distances_.data()+i*P;
            for(std::size_t j=0;j<count_;++j) if(i!=j) {
                const double d=row[j];
                if(d<first) { second=first; first=d; } else if(d<second) second=d;
            }
            novelty_[i]=(first+second)*0.5;
            const double cd=child_dist_[i];
            if(cd<c_first) { c_second=c_first; c_first=cd; } else if(cd<c_second) c_second=cd;
        }
        novelty_[count_]=(c_first+c_second)*0.5;
        std::iota(order_.begin(),order_.begin()+total,0);
        std::sort(order_.begin(),order_.begin()+total,[&](auto a,auto b){
            return fitness_[a]==fitness_[b] ? a<b : better(fitness_[a],fitness_[b]);
        });
        std::iota(diversity_order_.begin(),diversity_order_.begin()+total,0);
        std::sort(diversity_order_.begin(),diversity_order_.begin()+total,[&](auto a,auto b){
            return novelty_[a]==novelty_[b] ? a<b : novelty_[a]>novelty_[b];
        });
        for(std::size_t r=0;r<total;++r) diversity_rank_[diversity_order_[r]]=r;
        // Biased fitness: rank of poor quality + rank of proximity; always protect best member.
        std::size_t victim=order_[total-1];
        double worst=-1;
        for(std::size_t rank=1;rank<total;++rank) {
            const auto i=order_[rank];
            if(force && i==count_) continue;
            const double penalty=double(rank)+0.35*double(diversity_rank_[i]);
            if(penalty>worst) { worst=penalty; victim=i; }
        }
        if(victim==count_) return false;
        copy(child_view,individual(victim)); fitness_[victim]=score;
        for(std::size_t j=0;j<count_;++j) {
            const double d=j==victim ? 0.0 : child_dist_[j];
            distances_[victim*P+j]=distances_[j*P+victim]=d;
        }
        ++stats.accepted; return true;
    }
    bool insert_at(std::size_t slot, double score) {
        if(!better(score, fitness_[slot])) return false;
        const ConstGenes child_view{child_.data(), n_};
        if constexpr(HasPrepareDistance<Problem>::value) {
            problem_.prepare_distance(child_view);
            for(std::size_t i=0;i<count_;++i) {
                const double d=problem_.distance_prepared(readonly(individual(i)));
                if(d==0) { ++stats.duplicates; return false; }
                child_dist_[i]=d;
            }
        } else {
            for(std::size_t i=0;i<count_;++i) {
                if(config_.diversity) {
                    const double d=distance(child_view,readonly(individual(i)));
                    if(d==0) { ++stats.duplicates; return false; }
                    child_dist_[i]=d;
                } else if(same_genome(child_view,readonly(individual(i)))) {
                    ++stats.duplicates; return false;
                }
            }
        }
        copy(child_view, individual(slot));
        fitness_[slot]=score;
        if(config_.diversity) {
            const auto P=config_.population;
            for(std::size_t j=0;j<count_;++j) {
                const double d=j==slot ? 0.0 : child_dist_[j];
                distances_[slot*P+j]=distances_[j*P+slot]=d;
            }
        }
        ++stats.accepted;
        return true;
    }
public:
    Stats stats;
    Engine(Problem& problem, std::uint64_t seed, Config config={}) : problem_(problem),config_(config),rng_(seed),n_(problem.size()),
        population_(config.population*n_),child_(n_),best_(n_),fitness_(config.population+1),
        distances_(config.population*config.population,0.0),child_dist_(config.population),novelty_(config.population+1),
        order_(config.population+1),diversity_order_(config.population+1),diversity_rank_(config.population+1),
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
        if(config_.diversity) {
            const auto P=config_.population;
            for(std::size_t i=0;i<count_;++i) {
                distances_[i*P+i]=0.0;
                if constexpr(HasPrepareDistance<Problem>::value) {
                    problem_.prepare_distance(readonly(individual(i)));
                    for(std::size_t j=i+1;j<count_;++j) {
                        const double d=problem_.distance_prepared(readonly(individual(j)));
                        distances_[i*P+j]=distances_[j*P+i]=d;
                    }
                } else {
                    for(std::size_t j=i+1;j<count_;++j) {
                        const double d=distance(readonly(individual(i)),readonly(individual(j)));
                        distances_[i*P+j]=distances_[j*P+i]=d;
                    }
                }
            }
        }
    }
    void run(Budget& budget) {
        initialize(budget);
        std::size_t crowd_pos=count_;
        while(!budget.stopped() && budget.tick()) {
            ++stale_;
            if(config_.renewal && stale_>=config_.stagnation && count_>1) {
                // Replace the worst quarter of distinct population slots, always protecting order_[0].
                std::iota(order_.begin(),order_.begin()+count_,0);
                std::sort(order_.begin(),order_.begin()+count_,[&](auto a,auto b){
                    return fitness_[a]==fitness_[b] ? a<b : better(fitness_[a],fitness_[b]);
                });
                const std::size_t k_renew=std::min(count_-1, std::max(std::size_t(1), count_/4));
                for(std::size_t i=0;i<k_renew && !budget.stopped();++i) {
                    const std::size_t slot=order_[count_-1-i];
                    problem_.initialize({child_.data(),n_},rng_,count_+stats.renewals);
                    const auto score=polish({child_.data(),n_},budget);
                    record({child_.data(),n_},score);
                    const ConstGenes child_view{child_.data(),n_};
                    bool dup=false;
                    if constexpr(HasPrepareDistance<Problem>::value) {
                        problem_.prepare_distance(child_view);
                        for(std::size_t j=0;j<count_;++j) {
                            const double d=problem_.distance_prepared(readonly(individual(j)));
                            if(j!=slot && d==0) { dup=true; break; }
                            child_dist_[j]=d;
                        }
                    } else {
                        for(std::size_t j=0;j<count_;++j) {
                            if(config_.diversity) {
                                const double d=distance(child_view,readonly(individual(j)));
                                if(j!=slot && d==0) { dup=true; break; }
                                child_dist_[j]=d;
                            } else if(j!=slot && same_genome(child_view,readonly(individual(j)))) {
                                dup=true; break;
                            }
                        }
                    }
                    if(dup) { ++stats.duplicates; }
                    else {
                        copy(child_view,individual(slot)); fitness_[slot]=score;
                        if(config_.diversity) {
                            const auto P=config_.population;
                            for(std::size_t j=0;j<count_;++j) {
                                const double d=j==slot ? 0.0 : child_dist_[j];
                                distances_[slot*P+j]=distances_[j*P+slot]=d;
                            }
                        }
                        ++stats.accepted;
                    }
                    ++stats.renewals;
                }
                crowd_pos=count_;
                stale_=0;
            } else if(config_.crowding && count_>1) {
                // Nagata-style deterministic crowding: shuffled pairing, child competes against parent a.
                if(crowd_pos>=count_) {
                    std::iota(order_.begin(),order_.begin()+count_,0);
                    rng_.shuffle(order_.data(),count_);
                    crowd_pos=0;
                }
                const auto a=order_[crowd_pos];
                const auto b=order_[(crowd_pos+1==count_) ? 0 : crowd_pos+1];
                ++crowd_pos;
                problem_.crossover(readonly(individual(a)),readonly(individual(b)),{child_.data(),n_},rng_,budget);
                problem_.mutate({child_.data(),n_},rng_);
                const auto score=polish({child_.data(),n_},budget);
                ++stats.children; record({child_.data(),n_},score); insert_at(a,score);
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
