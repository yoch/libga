#pragma once
#include "ga/core.hpp"
namespace problems {
// Exactly ht_individus.py on valid genes: sum of per-column maxima, clamped at zero.
// This is not the conventional sum-of-selected-entries assignment objective.
class Assignment {
    int rows_,columns_;
    std::vector<int> values_;
    std::vector<std::int64_t> maxima_;
public:
    Assignment(int rows,int columns,std::vector<int> values) : rows_(rows),columns_(columns),values_(std::move(values)),maxima_(columns) {
        if(rows<1 || columns<1 || values_.size()!=std::size_t(rows)*columns) throw std::invalid_argument("assignment dimensions");
    }
    std::size_t size() const {return rows_;}
    void initialize(ga::Genes x,ga::Random& rng,std::size_t) {
        for(int i=0;i<rows_;++i) x[i]=i%columns_;
        rng.shuffle(x.data,x.size);
    }
    double evaluate(ga::ConstGenes x) {
        std::fill(maxima_.begin(),maxima_.end(),std::numeric_limits<std::int64_t>::lowest());
        for(int i=0;i<rows_;++i) {assert_gene(x[i]);maxima_[x[i]]=std::max(maxima_[x[i]],std::int64_t(values_[i*columns_+x[i]]));}
        double score=0;for(auto m:maxima_) if(m!=std::numeric_limits<std::int64_t>::lowest()) score+=m;
        return std::max(0.0,score);
    }
    void assert_gene(int j) const {if(j<0 || j>=columns_) throw std::invalid_argument("invalid assignment gene");}
    void crossover(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng,ga::Budget&) {
        for(int i=0;i<rows_;++i) out[i]=(rng.next()&1) ? a[i] : b[i];
    }
    void mutate(ga::Genes x,ga::Random& rng) {
        for(int i=0;i<rows_;++i) if(rng.unit()<1.0/rows_) x[i]=int(rng.index(columns_));
        // Exchange two rows as well: useful when improving two columns requires a coupled move.
        if(rows_>1 && rng.unit()<0.5) std::swap(x[rng.index(rows_)],x[rng.index(rows_)]);
    }
    // No local-search or diversity hook: the engine also supports pure genetic search.
};
}
