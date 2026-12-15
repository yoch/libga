#pragma once
#include "ga/core.hpp"
#include <array>
#include <cassert>
#include <string>

namespace problems {
struct Point { double x,y; };
enum class Crossover { ox, eax, none };
struct TspConfig {
    Crossover crossover=Crossover::eax;
    int neighbours=24;
    bool relocation=true;
    int three_opt=8;
    double mutation=0.5;
};
struct TspStats { std::uint64_t opt_attempts=0,opt_moves=0,eax_cycles=0,repairs=0,repair_aborts=0,three_attempts=0,three_moves=0; std::array<std::uint64_t,4> three_types{}; };
class Tsp {
    int n_, k_;
    TspConfig config_;
    std::vector<double> dist_;
    std::vector<int> near_, pos_, temp_, seen_, component_, stack_, order_;
    std::vector<unsigned char> dont_;
    // Degree-two undirected tour and degree-four two-colour union.
    std::vector<std::array<int,2>> adjacency_;
    std::vector<std::array<int,4>> incidence_;
    std::vector<int> eu_, ev_, colour_, paired_u_, paired_v_;
    std::vector<int> cycle_;
    void positions(ga::ConstGenes x) { for(int i=0;i<n_;++i) pos_[x[i]]=i; }
    void remove_edge(int a,int b) {
        auto& v=adjacency_[a]; if(v[0]==b) v[0]=-1; else {assert(v[1]==b);v[1]=-1;}
        auto& w=adjacency_[b]; if(w[0]==a) w[0]=-1; else {assert(w[1]==a);w[1]=-1;}
    }
    void add_edge(int a,int b) {
        auto& v=adjacency_[a]; assert(v[0]<0 || v[1]<0); v[v[0]<0 ? 0 : 1]=b;
        auto& w=adjacency_[b]; assert(w[0]<0 || w[1]<0); w[w[0]<0 ? 0 : 1]=a;
    }
    int components() {
        std::fill(component_.begin(),component_.end(),-1);
        int count=0;
        for(int i=0;i<n_;++i) if(component_[i]<0) {
            int top=0;stack_[top++]=i;component_[i]=count;
            while(top) {
                int u=stack_[--top];
                for(auto v:adjacency_[u]) { assert(v>=0); if(component_[v]<0) {component_[v]=count;stack_[top++]=v;} }
            }
            ++count;
        }
        return count;
    }
    bool repair(ga::Budget& budget) {
        // Globally cheapest 2-edge joining of two distinct components.
        // Every merge preserves degree two and reduces the component count by one.
        while(components()>1) {
            double best=std::numeric_limits<double>::infinity();
            int a=-1,b=-1,c=-1,d=-1; bool flip=false;
            for(int u=0;u<n_;++u) for(int v=u+1;v<n_;++v) if(component_[u]!=component_[v]) {
                for(auto ub:adjacency_[u]) for(auto vd:adjacency_[v]) {
                    if(!budget.tick()) {++stats.repair_aborts;return false;}
                    const double old=distance_at(u,ub)+distance_at(v,vd);
                    const double delta=distance_at(u,v)+distance_at(ub,vd)-old;
                    const double alternate=distance_at(u,vd)+distance_at(ub,v)-old;
                    if(delta<best) {best=delta;a=u;b=ub;c=v;d=vd;flip=false;}
                    if(alternate<best) {best=alternate;a=u;b=ub;c=v;d=vd;flip=true;}
                }
            }
            assert(a>=0);remove_edge(a,b);remove_edge(c,d);
            if(flip) {add_edge(a,d);add_edge(b,c);} else {add_edge(a,c);add_edge(b,d);}
            ++stats.repairs;
        }
        return true;
    }
    // Four genuine symmetric 3-opt reconnections. Neighbour candidates bound
    // the quadratic inner loop; only an improving complete tour is committed.
    bool three_opt(ga::Genes x,double& cost,ga::Budget& budget) {
        const int width=std::min(k_,config_.three_opt);
        for(auto a:order_) {
            const int i=pos_[a],b=x[after(i)];
            for(int q=0;q<width;++q) for(int sj=0;sj<2;++sj) {
                const int v=near_[a*k_+q];
                const int j=sj ? before(pos_[v]) : pos_[v];
                if(j<=i) continue;
                const int c=x[j],d=x[after(j)];
                const double abcd=distance_at(a,b)+distance_at(c,d);
                for(int r=0;r<width;++r) for(int sk=0;sk<2;++sk) {
                    if(!budget.tick()) return false;
                    const int w=near_[b*k_+r];
                    const int k=sk ? before(pos_[w]) : pos_[w];
                    if(k<=j) continue;
                    const int e=x[k],f=x[after(k)];
                    const double old=abcd+distance_at(e,f);
                    const double be=distance_at(b,e),ad=distance_at(a,d),cf=distance_at(c,f);
                    const double change[4]={
                        distance_at(a,c)+be+distance_at(d,f)-old,
                        ad+be+cf-old,
                        ad+distance_at(e,c)+distance_at(b,f)-old,
                        distance_at(a,e)+distance_at(d,b)+cf-old};
                    stats.three_attempts+=4;
                    int best=0;for(int z=1;z<4;++z) if(change[z]<change[best]) best=z;
                    if(change[best]>=-1e-10) continue;
                    int p=i+1;
                    auto append=[&](int l,int h,bool reverse) {
                        if(reverse) for(int t=h;t>=l;--t) temp_[p++]=x[t];
                        else for(int t=l;t<=h;++t) temp_[p++]=x[t];
                    };
                    if(best==0) {append(i+1,j,true);append(j+1,k,true);}
                    else {append(j+1,k,best==3);append(i+1,j,best==2);}
                    std::copy(temp_.begin()+i+1,temp_.begin()+k+1,x.begin()+i+1);
                    cost+=change[best];positions(ga::readonly(x));
                    std::fill(dont_.begin(),dont_.end(),0);++stats.three_moves;++stats.three_types[best];
                    return true;
                }
            }
        }
        return false;
    }
public:
    TspStats stats;
    Tsp(std::vector<Point> const& points, bool integer_distances=false,TspConfig config={}) :
        n_(int(points.size())),k_(std::min(config.neighbours,std::max(0,n_-1))),config_(config),
        dist_(n_*n_),near_(n_*k_),pos_(n_),temp_(n_),seen_(n_),component_(n_),stack_(n_),order_(n_),dont_(n_),
        adjacency_(n_),incidence_(n_),eu_(2*n_),ev_(2*n_),colour_(2*n_),paired_u_(2*n_),paired_v_(2*n_),cycle_(2*n_) {
        if(n_<1 || config.neighbours<1) throw std::invalid_argument("positive TSP size/neighbours required");
        for(int i=0;i<n_;++i) for(int j=i+1;j<n_;++j) {
            double d=std::hypot(points[i].x-points[j].x,points[i].y-points[j].y);
            dist_[i*n_+j]=dist_[j*n_+i]=integer_distances ? std::floor(d+0.5) : d;
        }
        for(int i=0;i<n_;++i) {
            std::iota(temp_.begin(),temp_.end(),0);
            std::sort(temp_.begin(),temp_.end(),[&](int a,int b){
                if(a==i || b==i) return a==i && b!=i;
                const double da=distance_at(i,a), db=distance_at(i,b);
                return da==db ? a<b : da<db;
            });
            for(int j=0;j<k_;++j) near_[i*k_+j]=temp_[j+1];
        }
    }
    std::size_t size() const {return n_;}
    double distance_at(int a,int b) const {return dist_[a*n_+b];}
    int after(int i) const {return i+1==n_ ? 0 : i+1;}
    int before(int i) const {return i==0 ? n_-1 : i-1;}
    double evaluate(ga::ConstGenes x) const {
        double score=0;
        for(int i=1;i<n_;++i) score+=distance_at(x[i-1],x[i]);
        return score+distance_at(x[n_-1],x[0]);
    }
    bool valid(ga::ConstGenes x) {
        if(x.size!=std::size_t(n_) || x[0]!=0) return false;
        std::fill(seen_.begin(),seen_.end(),0);
        for(auto i:x) if(i<0 || i>=n_ || seen_[i]++) return false;
        return true;
    }
    void normalize(ga::Genes x) {
        auto i=std::find(x.begin(),x.end(),0);std::rotate(x.begin(),i,x.end());
    }
    void initialize(ga::Genes x,ga::Random& rng,std::size_t ordinal) {
        std::iota(x.begin(),x.end(),0);
        if(n_<3) return;
        if(ordinal%4==3) {rng.shuffle(x.data+1,n_-1);return;}
        // First starts greedy; later starts random and choose among 1..3 nearest unvisited.
        std::fill(seen_.begin(),seen_.end(),0);
        int current=ordinal==0 ? 0 : int(rng.index(n_));x[0]=current;seen_[current]=1;
        for(int i=1;i<n_;++i) {
            int choices[3]={-1,-1,-1}; double costs[3]={INFINITY,INFINITY,INFINITY};
            const int width=ordinal%4==2 ? 3 : 1;
            for(int v=0;v<n_;++v) if(!seen_[v]) {
                double d=distance_at(current,v);
                for(int s=0;s<width;++s) if(d<costs[s]) {
                    for(int t=width-1;t>s;--t) {costs[t]=costs[t-1];choices[t]=choices[t-1];}
                    costs[s]=d;choices[s]=v;break;
                }
            }
            current=choices[rng.index(std::min(width,n_-i))];x[i]=current;seen_[current]=1;
        }
        normalize(x);
    }
    double two_opt_delta(ga::ConstGenes x,int i,int j) const {
        return distance_at(x[i-1],x[j])+distance_at(x[i],x[after(j)])
            -distance_at(x[i-1],x[i])-distance_at(x[j],x[after(j)]);
    }
    void reverse(ga::Genes x,int i,int j,double& cost) {
        cost+=two_opt_delta(ga::readonly(x),i,j);
        std::reverse(x.begin()+i,x.begin()+j+1);
    }
    void improve(ga::Genes x,double& cost,ga::Random& rng,ga::Budget& budget) {
        if(n_<4) return;
        positions(ga::readonly(x));std::fill(dont_.begin(),dont_.end(),0);
        std::iota(order_.begin(),order_.end(),0);rng.shuffle(order_.data(),n_);
        bool changed=true;
        while(changed && !budget.stopped()) {
            changed=false;
            for(auto a:order_) {
                if(dont_[a]) continue;
                bool moved=false;
                for(int q=0;q<k_ && !moved;++q) {
                    const int c=near_[a*k_+q];
                    for(int side=0;side<2 && !moved;++side) {
                        if(!budget.tick()) return;
                        ++stats.opt_attempts;
                        int left=pos_[a],right=(side ? before(pos_[c]) : pos_[c]);
                        if(left>right) std::swap(left,right);
                        if(right<=left+1 || (left==0 && right==n_-1)) continue;
                        const int b=x[left+1],d=x[after(right)],u=x[left],v=x[right];
                        const double delta=two_opt_delta(ga::readonly(x),left+1,right);
                        if(delta < -1e-10) {
                            cost+=delta;std::reverse(x.begin()+left+1,x.begin()+right+1);
                            for(int p=left+1;p<=right;++p) pos_[x[p]]=p;
                            dont_[u]=dont_[v]=dont_[b]=dont_[d]=0;
                            moved=changed=true;++stats.opt_moves;
                        }
                    }
                }
                if(!moved) dont_[a]=1;
            }
            if(changed) continue;
            // Neighbour-guided Or-opt (one city): cheaply escape some 2-opt minima.
            if(config_.relocation) for(auto a:order_) {
                bool moved=false;
                const int i=pos_[a],prev=x[before(i)],next=x[after(i)];
                if(a==0) continue;
                for(int q=0;q<k_ && !moved;++q) {
                    if(!budget.tick()) return;
                    ++stats.opt_attempts;
                    const int b=near_[a*k_+q],j=pos_[b],c=x[after(j)];
                    if(a==b || a==c) continue;
                    const double delta=distance_at(prev,next)+distance_at(b,a)+distance_at(a,c)
                        -distance_at(prev,a)-distance_at(a,next)-distance_at(b,c);
                    if(delta < -1e-10) {
                        if(i<j) {std::move(x.begin()+i+1,x.begin()+j+1,x.begin()+i);x[j]=a;}
                        else {std::move_backward(x.begin()+j+1,x.begin()+i,x.begin()+i+1);x[j+1]=a;}
                        cost+=delta;positions(ga::readonly(x));std::fill(dont_.begin(),dont_.end(),0);
                        changed=moved=true;++stats.opt_moves;
                    }
                }
                if(moved) break;
            }
            if(!changed && config_.three_opt>0) changed=three_opt(x,cost,budget);
        }
    }
    void ox(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng) {
        if(n_<3) {ga::copy(a,out);return;}
        int l=int(rng.index(n_)),r=int(rng.index(n_));if(l>r) std::swap(l,r);
        std::fill(seen_.begin(),seen_.end(),0);
        for(int i=l;i<=r;++i) {out[i]=a[i];seen_[a[i]]=1;}
        int p=(r+1)%n_;
        for(int j=1;j<=n_;++j) {auto v=b[(r+j)%n_];if(!seen_[v]) {out[p]=v;p=(p+1)%n_;}}
        normalize(out);
    }
    void eax(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng,ga::Budget& budget) {
        ga::copy(a,out);if(n_<4 || budget.stopped()) return;
        for(int i=0;i<n_;++i) adjacency_[a[i]]={a[before(i)],a[after(i)]};
        for(auto& v:incidence_) v={-1,-1,-1,-1};
        int edges=0,red_edges=0;
        auto add_coloured=[&](int u,int v,int colour) {
            const int e=edges++;eu_[e]=u;ev_[e]=v;colour_[e]=colour;
            for(auto node:{u,v}) {
                int slot=2*colour; if(incidence_[node][slot]>=0) ++slot;
                incidence_[node][slot]=e;
            }
        };
        positions(b);
        for(int i=0;i<n_;++i) {
            const int u=a[i],v=a[after(i)],p=pos_[u];
            if(b[after(p)]!=v && b[before(p)]!=v) add_coloured(u,v,0);
        }
        red_edges=edges;if(!edges) return;
        for(int i=0;i<n_;++i) {
            const int u=b[i],v=b[after(i)];
            if(adjacency_[u][0]!=v && adjacency_[u][1]!=v) add_coloured(u,v,1);
        }
        // Pair red/blue half-edges at each vertex, decomposing the union into AB circuits.
        auto set_pair=[&](int e,int v,int other) {if(eu_[e]==v) paired_u_[e]=other;else paired_v_[e]=other;};
        for(int v=0;v<n_;++v) {
            auto inc=incidence_[v];
            if(inc[0]<0) continue;
            if(inc[1]>=0 && (rng.next()&1)) std::swap(inc[2],inc[3]);
            for(int i=0;i<2;++i) if(inc[i]>=0) {assert(inc[i+2]>=0);set_pair(inc[i],v,inc[i+2]);set_pair(inc[i+2],v,inc[i]);}
        }
        int e=int(rng.index(red_edges)),start=e,v=eu_[e],start_v=v,length=0;
        do {
            if(!budget.tick()) return; // out still equals the valid parent.
            assert(length<2*n_);cycle_[length++]=e;
            const int w=eu_[e]==v ? ev_[e] : eu_[e];
            const int next=eu_[e]==w ? paired_u_[e] : paired_v_[e];v=w;e=next;
        } while(e!=start || v!=start_v);
        for(int i=0;i<length;++i) {e=cycle_[i];if(colour_[e]==0) remove_edge(eu_[e],ev_[e]);}
        for(int i=0;i<length;++i) {e=cycle_[i];if(colour_[e]==1) add_edge(eu_[e],ev_[e]);}
        ++stats.eax_cycles;
        if(!repair(budget)) return;
        int current=0,previous=-1;
        for(int i=0;i<n_;++i) {
            temp_[i]=current;auto adj=adjacency_[current];
            int next=adj[0]==previous ? adj[1] : adj[0];previous=current;current=next;
        }
        assert(current==0);std::copy(temp_.begin(),temp_.end(),out.begin());
    }
    void crossover(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng,ga::Budget& budget) {
        if(config_.crossover==Crossover::ox) ox(a,b,out,rng);
        else if(config_.crossover==Crossover::eax) eax(a,b,out,rng,budget);
        else ga::copy(a,out);
    }
    void mutate(ga::Genes x,ga::Random& rng) {
        if(n_<4 || rng.unit()>=config_.mutation) return;
        if(n_<8) {
            int i=1+int(rng.index(n_-1)),j=1+int(rng.index(n_-1));if(i>j) std::swap(i,j);
            std::reverse(x.begin()+i,x.begin()+j+1);return;
        }
        // Four nonempty blocks A B C D -> A D C B; a nonlocal double-bridge perturbation.
        int a=1+int(rng.index(n_-3)),b=a+1+int(rng.index(n_-a-2)),c=b+1+int(rng.index(n_-b-1));
        int p=0;for(int i=0;i<a;++i) temp_[p++]=x[i];for(int i=c;i<n_;++i) temp_[p++]=x[i];
        for(int i=b;i<c;++i) temp_[p++]=x[i];
        for(int i=a;i<b;++i) temp_[p++]=x[i];
        std::copy(temp_.begin(),temp_.end(),x.begin());
    }
    double distance(ga::ConstGenes a,ga::ConstGenes b) {
        if(n_<3) return 0;
        positions(b);int different=0;
        for(int i=0;i<n_;++i) {
            const int u=a[i],v=a[after(i)],j=pos_[u];
            different+=(b[after(j)]!=v && b[before(j)]!=v);
        }
        return double(different)/n_;
    }
    // Test seam for independently exercising repair on a valid cycle cover.
    bool repair_cover(std::vector<std::array<int,2>> const& cover,ga::Genes out,ga::Budget& budget) {
        if(cover.size()!=std::size_t(n_)) throw std::invalid_argument("cover size");
        adjacency_=cover;
        if(!repair(budget)) return false;
        int current=0,previous=-1;
        for(int i=0;i<n_;++i) {out[i]=current;auto adj=adjacency_[current];int next=adj[0]==previous?adj[1]:adj[0];previous=current;current=next;}
        return current==0;
    }
};
} // namespace problems
