#pragma once
#include "problems/tsp.hpp"
namespace problems {
// Algorithmic translation of the archived 2024 submission, with coherent elite fitness.
// Random streams and sorting tie rules differ from NumPy; compare distributions, not traces.
struct HistoricalWorkspace {
    std::vector<int> current,next,parents,rank,ia,ib,keys,ids;
    std::vector<double> costs,next_costs;
    explicit HistoricalWorkspace(int n) : current(16*n),next(16*n),parents(16),rank(16),ia(n),ib(n),keys(n),ids(n),costs(16),next_costs(16) {}
};
inline double historical_tsp(Tsp& problem,ga::Genes best,ga::Random& rng,ga::Budget& budget,std::uint64_t& children,HistoricalWorkspace& w) {
    const int n=int(problem.size()),p=16;
    auto& current=w.current;auto& next=w.next;auto& parents=w.parents;auto& rank=w.rank;
    auto& ia=w.ia;auto& ib=w.ib;auto& keys=w.keys;auto& ids=w.ids;
    auto& costs=w.costs;auto& next_costs=w.next_costs;
    double best_cost=INFINITY;
    auto view=[&](std::vector<int>& data,int i){return ga::Genes{data.data()+i*n,std::size_t(n)};};
    auto normalize=[](ga::Genes x){auto zero=std::find(x.begin(),x.end(),0);std::rotate(x.begin(),zero,x.end());};
    auto attempt=[&](ga::Genes x,bool always) {
        if(n<3) return;
        int i=1+int(rng.index(n-1)),j=1+int(rng.index(n-2));if(j>=i) ++j;if(i>j) std::swap(i,j);
        if(always || problem.two_opt_delta(ga::readonly(x),i,j)<0) std::reverse(x.begin()+i,x.begin()+j+1);
    };
    auto collect=[&] {
        for(int i=0;i<p;++i) if(costs[i]<best_cost) {best_cost=costs[i];ga::copy(ga::readonly(view(current,i)),best);}
        // Reinsert elite and update its cached score together (historical bug fixed).
        auto minimum=*std::min_element(costs.begin(),costs.end());
        if(minimum>best_cost) {ga::copy(ga::readonly(best),view(current,p-1));costs[p-1]=best_cost;}
    };
    for(int i=0;i<p;++i) {auto x=view(current,i);std::iota(x.begin(),x.end(),0);rng.shuffle(x.data+1,n-1);costs[i]=problem.evaluate(ga::readonly(x));}
    collect();
    while(!budget.stopped() && budget.seconds_left()>0.02) {
        std::iota(rank.begin(),rank.end(),0);
        // Original selection gives rank zero probability zero, best rank 15 probability 15/120.
        std::sort(rank.begin(),rank.end(),[&](int a,int b){return costs[a]==costs[b]?a<b:costs[a]>costs[b];});
        for(int i=0;i<p;++i) {auto ticket=rng.index(120);int r=1;while(ticket>=std::size_t(r)){ticket-=r;++r;}parents[i]=rank[r];}
        rng.shuffle(parents.data(),p);
        bool stop=false;
        for(int pair=0;pair<p;pair+=2) {
            auto a=view(current,parents[pair]),b=view(current,parents[pair+1]);
            const bool cross=rng.unit()<0.20;
            if(cross) for(int j=0;j<n;++j) {ia[a[j]]=j;ib[b[j]]=j;}
            for(int side=0;side<2;++side) {
                auto out=view(next,pair+side);
                if(cross) {
                    std::iota(ids.begin(),ids.end(),0);
                    for(int j=0;j<n;++j) keys[j]=side ? ia[j]+3*ib[j] : 3*ia[j]+ib[j];
                    std::sort(ids.begin(),ids.end(),[&](int u,int v){return keys[u]==keys[v]?u<v:keys[u]<keys[v];});
                    std::copy(ids.begin(),ids.end(),out.begin());normalize(out);
                } else ga::copy(ga::readonly(side ? b : a),out);
                if(rng.unit()<0.12) attempt(out,true);
                for(int t=0;t<12;++t) {if(!budget.tick()){stop=true;break;}attempt(out,false);}
                auto score=problem.evaluate(ga::readonly(out));next_costs[pair+side]=score;++children;
                if(score<best_cost) {best_cost=score;ga::copy(ga::readonly(out),best);}
                if(stop) break;
            }
            if(stop) break;
        }
        if(stop) break;
        current.swap(next);costs.swap(next_costs);collect();
    }
    for(int i=0;i<1000 && budget.tick();++i) attempt(best,false);
    return problem.evaluate(ga::readonly(best));
}
}
