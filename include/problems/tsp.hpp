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
    int three_opt=20;
    bool alpha_candidates=true;
    int lk_depth=5;
    bool nonseq_four_opt=true;
    bool incremental_dlb=true;
    double mutation=0.30;
};
struct TspStats { std::uint64_t opt_attempts=0,opt_moves=0,eax_cycles=0,repairs=0,repair_aborts=0,three_attempts=0,three_moves=0,lk_moves=0,nonseq_moves=0; std::array<std::uint64_t,4> three_types{}; };
class Tsp {
    struct Neighbor { int city; double dist; };
    struct TourAdj { int c[2]; double d[2]; };
    int n_, k_, ka_;
    TspConfig config_;
    std::vector<double> dist_;
    std::vector<Neighbor> near_, alpha_near_;
    std::vector<TourAdj> tadj_;
    std::vector<std::array<int,2>> dist_adj_;
    std::vector<int> pos_, temp_, seen_, component_, stack_, order_;
    std::vector<int> comp_head_, comp_tail_, comp_next_, comp_size_;
    std::vector<unsigned char> dont_, dont_or_, dont3_, dont_lk_, dont_ns_, seed_dirty_;
    // Degree-two undirected tour and degree-four two-colour union.
    std::vector<std::array<int,2>> adjacency_;
    std::vector<std::array<int,4>> incidence_;
    std::vector<int> eu_, ev_, colour_, paired_u_, paired_v_;
    std::vector<int> cycle_, edge_used_, cycle_starts_, cycle_lengths_;
    std::vector<double> cycle_deltas_;
    // Small fixed-size ring cache of hashes of tours known to be fully polished.
    std::array<std::uint64_t, 256> polished_hashes_{};
    std::size_t polished_pos_=0;
    std::uint64_t seed_hash_=0;
    bool tadj_valid_=false;
    std::uint64_t tour_hash(ga::ConstGenes x) const {
        std::uint64_t h=UINT64_C(14695981039346656037);
        for(int i=0;i<n_;++i) { h^=static_cast<std::uint64_t>(x[i]+1); h*=UINT64_C(1099511628211); }
        return h ? h : 1;
    }
    bool is_polished(std::uint64_t h) const {
        for(auto v:polished_hashes_) if(v==h) return true;
        return false;
    }
    void record_polished(std::uint64_t h) {
        if(!is_polished(h)) { polished_hashes_[polished_pos_]=h; polished_pos_=(polished_pos_+1)&255; }
    }
    void mark_seed_region(int u) {
        seed_dirty_[u]=1;
        const Neighbor* nb=alpha_near_.data()+u*ka_;
        for(int q=0;q<ka_;++q) seed_dirty_[nb[q].city]=1;
    }
    void positions(ga::ConstGenes x) { for(int i=0;i<n_;++i) pos_[x[i]]=i; }
    void sync_tadj(ga::ConstGenes x) {
        int prev=x[n_-1];
        for(int i=0;i<n_;++i) {
            const int cur=x[i];
            const int nxt=(i+1==n_) ? x[0] : x[i+1];
            tadj_[cur]={{prev,nxt},{distance_at(cur,prev),distance_at(cur,nxt)}};
            prev=cur;
        }
        tadj_valid_=true;
    }
    void remove_edge(int a,int b) {
        auto& v=adjacency_[a]; if(v[0]==b) v[0]=-1; else {assert(v[1]==b);v[1]=-1;}
        auto& w=adjacency_[b]; if(w[0]==a) w[0]=-1; else {assert(w[1]==a);w[1]=-1;}
    }
    void add_edge(int a,int b) {
        auto& v=adjacency_[a]; assert(v[0]<0 || v[1]<0); v[v[0]<0 ? 0 : 1]=b;
        auto& w=adjacency_[b]; assert(w[0]<0 || w[1]<0); w[w[0]<0 ? 0 : 1]=a;
    }
    int init_components() {
        std::fill(component_.begin(),component_.end(),-1);
        int count=0;
        for(int i=0;i<n_;++i) if(component_[i]<0) {
            int top=0;stack_[top++]=i;component_[i]=count;
            comp_head_[count]=i; comp_tail_[count]=i; comp_next_[i]=-1; comp_size_[count]=1;
            while(top) {
                int u=stack_[--top];
                for(auto v:adjacency_[u]) {
                    assert(v>=0);
                    if(component_[v]<0) {
                        component_[v]=count; stack_[top++]=v;
                        comp_next_[comp_tail_[count]]=v; comp_tail_[count]=v; comp_next_[v]=-1; ++comp_size_[count];
                    }
                }
            }
            ++count;
        }
        return count;
    }
    bool repair(ga::Budget& budget, bool track_dirty=false) {
        int total_comps=init_components();
        int active=total_comps;
        while(active>1) {
            int c_min=-1, min_sz=n_+1;
            for(int c=0;c<total_comps;++c) if(comp_size_[c]>0 && comp_size_[c]<min_sz) { min_sz=comp_size_[c]; c_min=c; }
            assert(c_min>=0);
            double best=std::numeric_limits<double>::infinity();
            int a=-1,b=-1,c=-1,d=-1; bool flip=false;
            for(int u=comp_head_[c_min]; u>=0; u=comp_next_[u]) {
                const auto adj_u=adjacency_[u];
                const double du0=distance_at(u,adj_u[0]), du1=distance_at(u,adj_u[1]);
                const Neighbor* nbs=near_.data()+u*k_;
                for(int q=0;q<k_;++q) {
                    const int v=nbs[q].city;
                    if(component_[v]==c_min) continue;
                    const double duv=nbs[q].dist;
                    const auto adj_v=adjacency_[v];
                    for(int iv=0;iv<2;++iv) {
                        const int vd=adj_v[iv];
                        const double dvd=distance_at(v,vd);
                        const double duvd=distance_at(u,vd);
                        for(int iu=0;iu<2;++iu) {
                            if(!budget.tick()) {++stats.repair_aborts;return false;}
                            const int ub=adj_u[iu];
                            const double old=(iu==0 ? du0 : du1)+dvd;
                            const double delta=duv+distance_at(ub,vd)-old;
                            const double alternate=duvd+distance_at(ub,v)-old;
                            if(delta<best) {best=delta;a=u;b=ub;c=v;d=vd;flip=false;}
                            if(alternate<best) {best=alternate;a=u;b=ub;c=v;d=vd;flip=true;}
                        }
                    }
                }
            }
            if(a<0) {
                for(int u=comp_head_[c_min]; u>=0; u=comp_next_[u]) {
                    const auto adj_u=adjacency_[u];
                    const double du0=distance_at(u,adj_u[0]), du1=distance_at(u,adj_u[1]);
                    const double* dist_u=dist_.data()+u*n_;
                    for(int v=0;v<n_;++v) if(component_[v]!=c_min) {
                        const double duv=dist_u[v];
                        const auto adj_v=adjacency_[v];
                        for(int iv=0;iv<2;++iv) {
                            const int vd=adj_v[iv];
                            const double dvd=distance_at(v,vd);
                            const double duvd=dist_u[vd];
                            for(int iu=0;iu<2;++iu) {
                                if(!budget.tick()) {++stats.repair_aborts;return false;}
                                const int ub=adj_u[iu];
                                const double old=(iu==0 ? du0 : du1)+dvd;
                                const double delta=duv+distance_at(ub,vd)-old;
                                const double alternate=duvd+distance_at(ub,v)-old;
                                if(delta<best) {best=delta;a=u;b=ub;c=v;d=vd;flip=false;}
                                if(alternate<best) {best=alternate;a=u;b=ub;c=v;d=vd;flip=true;}
                            }
                        }
                    }
                }
            }
            assert(a>=0);
            const int c_other=component_[c];
            remove_edge(a,b);remove_edge(c,d);
            if(flip) {add_edge(a,d);add_edge(b,c);} else {add_edge(a,c);add_edge(b,d);}
            if(track_dirty) { mark_seed_region(a); mark_seed_region(b); mark_seed_region(c); mark_seed_region(d); }
            for(int u=comp_head_[c_min]; u>=0; u=comp_next_[u]) component_[u]=c_other;
            comp_next_[comp_tail_[c_other]]=comp_head_[c_min];
            comp_tail_[c_other]=comp_tail_[c_min];
            comp_size_[c_other]+=comp_size_[c_min];
            comp_size_[c_min]=0;
            --active;
            ++stats.repairs;
        }
        return true;
    }
    void mark_active(int v) { dont_[v]=0; dont_or_[v]=0; dont3_[v]=0; dont_lk_[v]=0; dont_ns_[v]=0; }
    void flip_arc(ga::Genes x, int i, int j) {
        if(i>j) std::swap(i,j);
        const int l=i+1, r=j;
        const int len_in=r-l+1;
        const int len_out=n_-len_in;
        if(len_in<=len_out) {
            int p=l, q=r;
            while(p<q) {
                std::swap(x[p],x[q]);
                pos_[x[p]]=p; pos_[x[q]]=q;
                ++p; --q;
            }
        } else {
            int p=(r+1==n_) ? 0 : r+1;
            int q=(l==0) ? n_-1 : l-1;
            int steps=len_out/2;
            while(steps--) {
                std::swap(x[p],x[q]);
                pos_[x[p]]=p; pos_[x[q]]=q;
                if(++p==n_) p=0;
                if(--q<0) q=n_-1;
            }
        }
        tadj_valid_=false;
    }
    // General exact k-opt verifier and applier (m in 2..5, sequential or non-sequential).
    bool try_apply_kopt(ga::Genes x, double& cost, double gain, int m,
                        const int broken[][2], const int added[][2], int* three_type_out=nullptr) {
        assert(m>=2 && m<=5);
        int cuts[5];
        for(int s=0;s<m;++s) {
            const int pu=pos_[broken[s][0]], pv=pos_[broken[s][1]];
            if(after(pu)==pv) cuts[s]=pu;
            else if(after(pv)==pu) cuts[s]=pv;
            else return false;
            for(int prev=0;prev<s;++prev) if(cuts[prev]==cuts[s]) return false;
        }
        for(int s=1;s<m;++s) {
            int key=cuts[s], j=s-1;
            while(j>=0 && cuts[j]>key) { cuts[j+1]=cuts[j]; --j; }
            cuts[j+1]=key;
        }
        int ep[10];
        for(int s=0;s<m;++s) {
            const int prev_cut=(s==0) ? cuts[m-1] : cuts[s-1];
            ep[2*s]=x[after(prev_cut)];
            ep[2*s+1]=x[cuts[s]];
        }
        int ext[10];
        for(int e=0;e<2*m;++e) ext[e]=-1;
        for(int s=0;s<m;++s) {
            const int u=added[s][0], v=added[s][1];
            int ea=-1;
            for(int e=0;e<2*m;++e) if(ext[e]<0 && ep[e]==u) { ea=e; break; }
            if(ea<0) return false;
            int eb=-1;
            for(int e=0;e<2*m;++e) if(e!=ea && ext[e]<0 && ep[e]==v) { eb=e; break; }
            if(eb<0) return false;
            ext[ea]=eb; ext[eb]=ea;
        }
        int order_seg[5], order_rev[5];
        int cur=0, visited=0;
        do {
            order_seg[visited]=cur>>1;
            order_rev[visited]=cur&1;
            cur=ext[cur^1];
            ++visited;
        } while(cur!=0 && visited<m);
        if(visited!=m || cur!=0) return false;
        if(three_type_out) {
            if(m!=3 || ext[1]==2 || ext[3]==4 || ext[5]==0) return false;
            if(order_seg[1]==1) *three_type_out=0;
            else if(!order_rev[1] && !order_rev[2]) *three_type_out=1;
            else if(!order_rev[1] && order_rev[2]) *three_type_out=2;
            else *three_type_out=3;
        }
        int p=cuts[0]+1;
        for(int step=1;step<m;++step) {
            const int seg=order_seg[step];
            const int l=cuts[seg-1]+1, h=cuts[seg];
            if(order_rev[step]) {
                for(int idx=h;idx>=l;--idx) temp_[p++]=x[idx];
            } else {
                for(int idx=l;idx<=h;++idx) temp_[p++]=x[idx];
            }
        }
        assert(p==cuts[m-1]+1);
        for(int idx=cuts[0]+1; idx<=cuts[m-1]; ++idx) { x[idx]=temp_[idx]; pos_[x[idx]]=idx; }
        if(tadj_valid_) {
            for(int s=0;s<m;++s) {
                const int u=broken[s][0], v=broken[s][1];
                if(tadj_[u].c[0]==v) tadj_[u].c[0]=-1; else { assert(tadj_[u].c[1]==v); tadj_[u].c[1]=-1; }
                if(tadj_[v].c[0]==u) tadj_[v].c[0]=-1; else { assert(tadj_[v].c[1]==u); tadj_[v].c[1]=-1; }
            }
            for(int s=0;s<m;++s) {
                const int u=added[s][0], v=added[s][1];
                const double d=distance_at(u,v);
                const int su=(tadj_[u].c[0]<0) ? 0 : 1; tadj_[u].c[su]=v; tadj_[u].d[su]=d;
                const int sv=(tadj_[v].c[0]<0) ? 0 : 1; tadj_[v].c[sv]=u; tadj_[v].d[sv]=d;
            }
        }
        cost-=gain;
        for(int s=0;s<m;++s) { mark_active(broken[s][0]); mark_active(broken[s][1]); }
        return true;
    }
    bool three_opt(ga::Genes x,double& cost,ga::Budget& budget) {
        const int width=std::min(k_,config_.three_opt);
        if(width<=0 || n_<6) return false;
        if(!tadj_valid_) sync_tadj(ga::readonly(x));
        bool any_moved=false;
        for(auto t1:order_) {
            if(dont3_[t1]) continue;
            bool moved=false;
            const double* dist_t1=dist_.data()+t1*n_;
            for(int dir=0; dir<2 && !moved; ++dir) {
                const auto adj1=tadj_[t1];
                const int t2=adj1.c[dir];
                const double d12=adj1.d[dir];
                const Neighbor* nb_t2=near_.data()+t2*k_;
                for(int q=0; q<width && !moved; ++q) {
                    const double d23=nb_t2[q].dist;
                    if(d23>=d12-1e-10) break;
                    const int t3=nb_t2[q].city;
                    if(t3==t1) continue;
                    const double g1=d12-d23;
                    const auto adj3=tadj_[t3];
                    for(int s4=0; s4<2 && !moved; ++s4) {
                        const int t4=adj3.c[s4];
                        if(t4==t1 || t4==t2) continue;
                        const double g1_d34=g1+adj3.d[s4];
                        const Neighbor* nb_t4=near_.data()+t4*k_;
                        for(int r=0; r<width && !moved; ++r) {
                            const double d45=nb_t4[r].dist;
                            if(d45>=g1_d34-1e-10) break;
                            if(!budget.tick()) return any_moved;
                            const int t5=nb_t4[r].city;
                            if(t5==t1 || t5==t2 || t5==t3 || t5==t4) continue;
                            const double g2=g1_d34-d45;
                            const auto adj5=tadj_[t5];
                            stats.three_attempts+=2;
                            for(int s6=0; s6<2; ++s6) {
                                const int t6=adj5.c[s6];
                                if(t6==t1 || t6==t2 || t6==t3 || t6==t4) continue;
                                const double gain=g2+adj5.d[s6]-dist_t1[t6];
                                if(gain<=1e-10) continue;
                                const int broken[3][2]={{t1,t2},{t3,t4},{t5,t6}};
                                const int added[3][2]={{t2,t3},{t4,t5},{t6,t1}};
                                int type=0;
                                if(try_apply_kopt(x,cost,gain,3,broken,added,&type)) {
                                    ++stats.three_moves; ++stats.three_types[type];
                                    moved=any_moved=true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if(!moved) dont3_[t1]=1;
        }
        return any_moved;
    }
    // Non-sequential 4-opt (improving double-bridge) guided by alpha-nearness candidates.
    bool nonseq_four_opt(ga::Genes x, double& cost, ga::Budget& budget) {
        if(!config_.nonseq_four_opt || n_<8 || ka_<=0) return false;
        const int w=std::min(ka_, 6);
        bool any_moved=false;
        for(auto a:order_) {
            if(dont_ns_[a]) continue;
            bool moved=false;
            for(int dir=0; dir<2 && !moved; ++dir) {
                const int i=pos_[a];
                const int ib=dir ? before(i) : after(i);
                const int b=x[ib];
                const double d_ab=distance_at(a,b);
                const Neighbor* nb_a=alpha_near_.data()+a*ka_;
                const double* dist_b=dist_.data()+b*n_;
                for(int q=0; q<w && !moved; ++q) {
                    const double d_ac=nb_a[q].dist;
                    if(d_ac>=d_ab-1e-10) continue;
                    const int c=nb_a[q].city;
                    if(c==b) continue;
                    const int j=pos_[c];
                    // Pick the non-2-opt orientation so replacing (a,b),(c,d) by (a,c),(b,d) yields 2 subtours.
                    const int id=dir ? after(j) : before(j);
                    const int d=x[id];
                    if(d==a || d==b) continue;
                    const double g1=d_ab+distance_at(c,d)-d_ac-dist_b[d];
                    if(g1<=1e-10) continue;
                    // Identify the two subtour index intervals separated by cuts (p1, p2).
                    const int cut1=dir ? ib : i;      // edge (x[cut1], x[after(cut1)])
                    const int cut2=dir ? j : id;      // edge (x[cut2], x[after(cut2)])
                    int lo=cut1, hi=cut2;
                    if(lo>hi) std::swap(lo,hi);
                    const int len1=hi-lo;             // vertices in (lo .. hi]
                    const int len2=n_-len1;
                    if(len1<2 || len2<2) continue;
                    const bool iter_first=(len1<=len2);
                    auto in_first=[&](int idx) -> bool { return idx>lo && idx<=hi; };
                    const int start_idx=iter_first ? after(lo) : after(hi);
                    const int count_edges=iter_first ? (len1-1) : (len2-1);
                    int idx=start_idx;
                    for(int step=0; step<count_edges && !moved; ++step) {
                        const int e=x[idx], f=x[after(idx)];
                        const double d_ef=distance_at(e,f);
                        const Neighbor* nb_e=alpha_near_.data()+e*ka_;
                        const double* dist_f=dist_.data()+f*n_;
                        for(int r=0; r<w && !moved; ++r) {
                            if(!budget.tick()) return any_moved;
                            const int g=nb_e[r].city;
                            const int kg=pos_[g];
                            if(in_first(kg)==iter_first) continue;
                            if(g==a || g==b || g==c || g==d || g==e || g==f) continue;
                            const double d_eg=nb_e[r].dist;
                            for(int sh=0; sh<2; ++sh) {
                                const int kh=sh ? before(kg) : after(kg);
                                const int h=x[kh];
                                if(in_first(kh)==iter_first) continue;
                                if(h==a || h==b || h==c || h==d || h==e || h==f) continue;
                                const double d_gh=distance_at(g,h);
                                const double gain_direct=g1+d_ef+d_gh-d_eg-dist_f[h];
                                const double gain_cross=g1+d_ef+d_gh-distance_at(e,h)-dist_f[g];
                                const bool use_cross=(gain_cross>gain_direct);
                                const double gain=use_cross ? gain_cross : gain_direct;
                                if(gain<=1e-10) continue;
                                const int b4[4][2]={{a,b},{c,d},{e,f},{g,h}};
                                const int a4[4][2]={{a,c},{b,d},{e,use_cross ? h : g},{f,use_cross ? g : h}};
                                if(try_apply_kopt(x,cost,gain,4,b4,a4)) {
                                    ++stats.nonseq_moves;
                                    moved=any_moved=true;
                                    break;
                                }
                            }
                        }
                        idx=after(idx);
                    }
                }
            }
            if(!moved) dont_ns_[a]=1;
        }
        return any_moved;
    }
    // Bounded sequential Lin-Kernighan search (4-opt and 5-opt chains) over alpha-nearness candidates,
    // using L1-resident TourAdj to avoid random lookups into the O(n^2) distance matrix.
    bool lk_search(ga::Genes x, double& cost, ga::Budget& budget) {
        if(config_.lk_depth<4 || n_<8 || ka_<=0) return false;
        if(!tadj_valid_) sync_tadj(ga::readonly(x));
        const bool try_5opt = (config_.lk_depth>=5 && n_>=10);
        const int w1=std::min(ka_, 8);
        const int w2=std::min(ka_, 6);
        const int w3=std::min(ka_, 5);
        const int w4=std::min(ka_, 4);
        bool any_moved=false;
        for(auto t1:order_) {
            if(dont_lk_[t1]) continue;
            bool moved=false;
            int node_budget=384;
            const double* dist_t1=dist_.data()+t1*n_;
            for(int dir=0; dir<2 && !moved && node_budget>0; ++dir) {
                const auto adj1=tadj_[t1];
                const int t2=adj1.c[dir];
                const double d12=adj1.d[dir];
                const Neighbor* nb2=alpha_near_.data()+t2*ka_;
                for(int q1=0; q1<w1 && !moved && node_budget>0; ++q1) {
                    const double d23=nb2[q1].dist;
                    if(d23>=d12-1e-10) continue;
                    const int t3=nb2[q1].city;
                    if(t3==t1) continue;
                    const double g1=d12-d23;
                    const auto adj3=tadj_[t3];
                    for(int s4=0; s4<2 && !moved && node_budget>0; ++s4) {
                        const int t4=adj3.c[s4];
                        if(t4==t1 || t4==t2) continue;
                        const double g1_d34=g1+adj3.d[s4];
                        const Neighbor* nb4=alpha_near_.data()+t4*ka_;
                        for(int q2=0; q2<w2 && !moved && node_budget>0; ++q2) {
                            const double d45=nb4[q2].dist;
                            if(d45>=g1_d34-1e-10) continue;
                            const int t5=nb4[q2].city;
                            if(t5==t1 || t5==t2 || t5==t3 || t5==t4) continue;
                            const double g2=g1_d34-d45;
                            const auto adj5=tadj_[t5];
                            for(int s6=0; s6<2 && !moved && node_budget>0; ++s6) {
                                const int t6=adj5.c[s6];
                                if(t6==t1 || t6==t2 || t6==t3 || t6==t4) continue;
                                const double g2_d56=g2+adj5.d[s6];
                                const double gain3=g2_d56-dist_t1[t6];
                                if(gain3>1e-10) {
                                    const int b3[3][2]={{t1,t2},{t3,t4},{t5,t6}};
                                    const int a3[3][2]={{t2,t3},{t4,t5},{t6,t1}};
                                    if(try_apply_kopt(x,cost,gain3,3,b3,a3)) {
                                        ++stats.lk_moves; moved=any_moved=true; break;
                                    }
                                }
                                const Neighbor* nb6=alpha_near_.data()+t6*ka_;
                                for(int q3=0; q3<w3 && !moved && node_budget>0; ++q3) {
                                    const double d67=nb6[q3].dist;
                                    if(d67>=g2_d56-1e-10) continue;
                                    if(!budget.tick()) return any_moved;
                                    --node_budget;
                                    const int t7=nb6[q3].city;
                                    if(t7==t1 || t7==t2 || t7==t3 || t7==t4 || t7==t5 || t7==t6) continue;
                                    const double g3=g2_d56-d67;
                                    const auto adj7=tadj_[t7];
                                    for(int s8=0; s8<2 && !moved; ++s8) {
                                        const int t8=adj7.c[s8];
                                        if(t8==t1 || t8==t2 || t8==t3 || t8==t4 || t8==t5 || t8==t6) continue;
                                        const double g3_d78=g3+adj7.d[s8];
                                        const double gain4=g3_d78-dist_t1[t8];
                                        if(gain4>1e-10) {
                                            const int b4[4][2]={{t1,t2},{t3,t4},{t5,t6},{t7,t8}};
                                            const int a4[4][2]={{t2,t3},{t4,t5},{t6,t7},{t8,t1}};
                                            if(try_apply_kopt(x,cost,gain4,4,b4,a4)) {
                                                ++stats.lk_moves; moved=any_moved=true; break;
                                            }
                                        }
                                        if(!try_5opt || node_budget<=0) continue;
                                        const Neighbor* nb8=alpha_near_.data()+t8*ka_;
                                        for(int q4=0; q4<w4 && !moved && node_budget>0; ++q4) {
                                            const double d89=nb8[q4].dist;
                                            if(d89>=g3_d78-1e-10) continue;
                                            if(!budget.tick()) return any_moved;
                                            --node_budget;
                                            const int t9=nb8[q4].city;
                                            if(t9==t1 || t9==t2 || t9==t3 || t9==t4 || t9==t5 || t9==t6 || t9==t7 || t9==t8) continue;
                                            const double g4=g3_d78-d89;
                                            const auto adj9=tadj_[t9];
                                            for(int s10=0; s10<2; ++s10) {
                                                const int t10=adj9.c[s10];
                                                if(t10==t1 || t10==t2 || t10==t3 || t10==t4 || t10==t5 || t10==t6 || t10==t7 || t10==t8) continue;
                                                const double gain5=g4+adj9.d[s10]-dist_t1[t10];
                                                if(gain5<=1e-10) continue;
                                                const int b5[5][2]={{t1,t2},{t3,t4},{t5,t6},{t7,t8},{t9,t10}};
                                                const int a5[5][2]={{t2,t3},{t4,t5},{t6,t7},{t8,t9},{t10,t1}};
                                                if(try_apply_kopt(x,cost,gain5,5,b5,a5)) {
                                                    ++stats.lk_moves; moved=any_moved=true; break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if(!moved) dont_lk_[t1]=1;
        }
        return any_moved;
    }
    bool or_opt(ga::Genes x, double& cost, ga::Budget& budget) {
        if(n_<5) return false;
        bool any_moved=false;
        const int max_len=std::min(3, n_-2);
        const int width=std::min(k_, 16);
        double max_edge=0.0;
        {
            int prev=x[n_-1];
            for(int i=0;i<n_;++i) { const int cur=x[i]; max_edge=std::max(max_edge, distance_at(prev,cur)); prev=cur; }
        }
        for(auto a:order_) {
            if(dont_or_[a]) continue;
            bool moved=false;
            for(int len=1; len<=max_len && !moved; ++len) {
                const int i=pos_[a];
                int i_end=i+len-1; if(i_end>=n_) i_end-=n_;
                const int prev=x[before(i)], next=x[after(i_end)];
                const int u1=a, uL=x[i_end];
                const double d_rem=distance_at(prev,u1)+distance_at(uL,next)-distance_at(prev,next);
                const double cutoff=d_rem+max_edge-1e-10;
                const Neighbor* nb_u1=near_.data()+u1*k_;
                const double* dist_uL=dist_.data()+uL*n_;
                for(int q=0; q<width && !moved; ++q) {
                    const double d_bu1=nb_u1[q].dist;
                    if(len==1 && d_bu1>=cutoff) break;
                    if(!budget.tick()) return any_moved;
                    ++stats.opt_attempts;
                    const int b=nb_u1[q].city;
                    const int j=pos_[b];
                    int rel=j-i; if(rel<0) rel+=n_;
                    if(rel<len || rel==n_-1) continue;
                    const int c=x[after(j)];
                    const double d_bc=distance_at(b,c);
                    const double gain_fwd=d_rem+d_bc-d_bu1-dist_uL[c];
                    const double gain_rev=(len>=2) ? (d_rem+d_bc-dist_uL[b]-distance_at(u1,c)) : -1.0;
                    const bool rev=gain_rev>gain_fwd;
                    const double gain=rev ? gain_rev : gain_fwd;
                    if(gain<=1e-10) continue;
                    int seg[3];
                    for(int s=0;s<len;++s) { int idx=i+s; if(idx>=n_) idx-=n_; seg[s]=x[idx]; }
                    int p=0;
                    int idx=after(i_end);
                    while(true) {
                        temp_[p++]=x[idx];
                        if(idx==j) {
                            if(rev) for(int s=len-1;s>=0;--s) temp_[p++]=seg[s];
                            else for(int s=0;s<len;++s) temp_[p++]=seg[s];
                        }
                        idx=after(idx);
                        if(idx==i) break;
                    }
                    assert(p==n_);
                    for(int t=0;t<n_;++t) { x[t]=temp_[t]; pos_[x[t]]=t; }
                    tadj_valid_=false;
                    cost-=gain;
                    mark_active(prev); mark_active(u1); mark_active(uL); mark_active(next); mark_active(b); mark_active(c);
                    moved=any_moved=true; ++stats.opt_moves;
                }
            }
            if(!moved) dont_or_[a]=1;
        }
        return any_moved;
    }
    void build_candidates() {
        if(k_<=0) return;
        const bool use_alpha = config_.alpha_candidates && n_>k_+1 && n_>=6;
        if(!use_alpha) {
            for(int i=0;i<n_;++i) {
                const double* row=dist_.data()+i*n_;
                std::iota(temp_.begin(),temp_.end(),0);
                std::partial_sort(temp_.begin(),temp_.begin()+k_+1,temp_.end(),[&](int a,int b){
                    if(a==i || b==i) return a==i && b!=i;
                    const double da=row[a], db=row[b];
                    return da==db ? a<b : da<db;
                });
                for(int j=0;j<k_;++j) near_[i*k_+j]={temp_[j+1], row[temp_[j+1]]};
                for(int j=0;j<ka_;++j) alpha_near_[i*ka_+j]=near_[i*k_+j];
            }
            return;
        }
        std::vector<double> pi(n_,0.0), best_pi(n_,0.0), key(n_), tree_w(n_);
        std::vector<int> parent(n_,-1), deg(n_,0), last_v(n_,0), in_mst(n_,0);
        int special=0, special_nb=1;
        double special_cost=0.0;
        auto one_tree_full=[&](std::vector<double> const& p) -> double {
            std::fill(in_mst.begin(),in_mst.end(),0);
            std::fill(deg.begin(),deg.end(),0);
            std::fill(parent.begin(),parent.end(),-1);
            const double* row0=dist_.data();
            in_mst[0]=1;
            for(int j=1;j<n_;++j) { key[j]=row0[j]+p[0]+p[j]; parent[j]=0; }
            double total=0.0;
            for(int step=1;step<n_;++step) {
                int u=-1; double best_k=std::numeric_limits<double>::infinity();
                for(int j=1;j<n_;++j) if(!in_mst[j] && key[j]<best_k) { best_k=key[j]; u=j; }
                in_mst[u]=1; tree_w[u]=best_k; total+=best_k;
                ++deg[u]; ++deg[parent[u]];
                const double* row_u=dist_.data()+u*n_;
                const double pu=p[u];
                for(int j=1;j<n_;++j) if(!in_mst[j]) {
                    const double c=row_u[j]+pu+p[j];
                    if(c<key[j]) { key[j]=c; parent[j]=u; }
                }
            }
            int child0=-1;
            if(deg[0]==1) for(int j=1;j<n_;++j) if(parent[j]==0) { child0=j; break; }
            special=-1; special_nb=-1; special_cost=-std::numeric_limits<double>::infinity();
            for(int i=0;i<n_;++i) if(deg[i]==1) {
                const int mst_nb=(i==0) ? child0 : parent[i];
                const double* row_i=dist_.data()+i*n_;
                const double pi_i=p[i];
                int best_j=-1; double best_c=std::numeric_limits<double>::infinity();
                for(int j=0;j<n_;++j) if(j!=i && j!=mst_nb) {
                    const double c=row_i[j]+pi_i+p[j];
                    if(c<best_c) { best_c=c; best_j=j; }
                }
                if(best_c>special_cost) { special_cost=best_c; special=i; special_nb=best_j; }
            }
            if(special<0) { special=0; special_nb=1; special_cost=dist_[1]+p[0]+p[1]; }
            ++deg[special]; ++deg[special_nb];
            double sum_p=0.0; for(double x:p) sum_p+=x;
            return total+special_cost-2.0*sum_p;
        };
        // Precompute Euclidean nearest neighbours once; reused for sparse Held-Karp and final candidate fill.
        const int sk=std::min(n_-1, std::max(k_, 28));
        std::vector<int> euc_near(n_*sk);
        for(int i=0;i<n_;++i) {
            const double* row=dist_.data()+i*n_;
            std::iota(temp_.begin(),temp_.end(),0);
            std::partial_sort(temp_.begin(),temp_.begin()+sk+1,temp_.end(),[&](int a,int b){
                if(a==i || b==i) return a==i && b!=i;
                const double da=row[a], db=row[b];
                return da==db ? a<b : da<db;
            });
            for(int t=0;t<sk;++t) euc_near[i*sk+t]=temp_[t+1];
        }
        double W=one_tree_full(pi), best_W=W;
        if(W>1e-12) {
            // Symmetrized sparse graph (Euclidean nearest + initial 1-tree edges) for fast Held-Karp ascent.
            std::vector<std::vector<int>> sp(n_);
            for(int i=0;i<n_;++i) {
                sp[i].reserve(sk+8);
                for(int t=0;t<sk;++t) sp[i].push_back(euc_near[i*sk+t]);
            }
            for(int u=1;u<n_;++u) { sp[u].push_back(parent[u]); sp[parent[u]].push_back(u); }
            sp[special].push_back(special_nb); sp[special_nb].push_back(special);
            for(int u=0;u<n_;++u) {
                const int sz=int(sp[u].size());
                for(int j=0;j<sz;++j) sp[sp[u][j]].push_back(u);
            }
            for(int u=0;u<n_;++u) {
                std::fill(seen_.begin(),seen_.end(),0);
                seen_[u]=1;
                int out_sz=0;
                for(int v:sp[u]) if(!seen_[v]) { seen_[v]=1; sp[u][out_sz++]=v; }
                sp[u].resize(out_sz);
            }
            auto one_tree_sparse=[&](std::vector<double> const& p) -> double {
                std::fill(in_mst.begin(),in_mst.end(),0);
                std::fill(deg.begin(),deg.end(),0);
                std::fill(parent.begin(),parent.end(),-1);
                std::fill(key.begin(),key.end(),std::numeric_limits<double>::infinity());
                in_mst[0]=1;
                const double* row0=dist_.data();
                for(int v:sp[0]) { key[v]=row0[v]+p[0]+p[v]; parent[v]=0; }
                double total=0.0;
                for(int step=1;step<n_;++step) {
                    int u=-1; double best_k=std::numeric_limits<double>::infinity();
                    for(int j=1;j<n_;++j) if(!in_mst[j] && key[j]<best_k) { best_k=key[j]; u=j; }
                    if(u<0) return one_tree_full(p);
                    in_mst[u]=1; tree_w[u]=best_k; total+=best_k;
                    ++deg[u]; ++deg[parent[u]];
                    const double* row_u=dist_.data()+u*n_;
                    const double pu=p[u];
                    for(int v:sp[u]) if(!in_mst[v]) {
                        const double c=row_u[v]+pu+p[v];
                        if(c<key[v]) { key[v]=c; parent[v]=u; }
                    }
                }
                int child0=-1;
                if(deg[0]==1) for(int j=1;j<n_;++j) if(parent[j]==0) { child0=j; break; }
                special=-1; special_nb=-1; special_cost=-std::numeric_limits<double>::infinity();
                for(int i=0;i<n_;++i) if(deg[i]==1) {
                    const int mst_nb=(i==0) ? child0 : parent[i];
                    const double* row_i=dist_.data()+i*n_;
                    const double pi_i=p[i];
                    int best_j=-1; double best_c=std::numeric_limits<double>::infinity();
                    for(int j:sp[i]) if(j!=mst_nb) {
                        const double c=row_i[j]+pi_i+p[j];
                        if(c<best_c) { best_c=c; best_j=j; }
                    }
                    if(best_j>=0 && best_c>special_cost) { special_cost=best_c; special=i; special_nb=best_j; }
                }
                if(special<0) return one_tree_full(p);
                ++deg[special]; ++deg[special_nb];
                double sum_p=0.0; for(double x:p) sum_p+=x;
                return total+special_cost-2.0*sum_p;
            };
            double step=W/(2.0*n_);
            int period=std::min(std::max(10,n_/2),48);
            int total_iters=0;
            while(period>0 && step>1e-9*W/n_ && total_iters<80) {
                for(int it=0;it<period && total_iters<80;++it,++total_iters) {
                    bool all_zero=true;
                    for(int i=0;i<n_;++i) {
                        const int v=deg[i]-2;
                        if(v!=0) all_zero=false;
                        pi[i]+=step*(0.7*v+0.3*last_v[i]);
                        last_v[i]=v;
                    }
                    if(all_zero) { best_pi=pi; period=0; break; }
                    double mean=0.0; for(double x:pi) mean+=x; mean/=n_;
                    for(double& x:pi) x-=mean;
                    W=one_tree_sparse(pi);
                    if(W>best_W) { best_W=W; best_pi=pi; }
                }
                step*=0.5;
                period/=2;
            }
        }
        one_tree_full(best_pi);
        std::vector<int> head(n_,-1), to(2*n_), nxt(2*n_);
        std::vector<double> wgt(2*n_);
        int ec=0;
        auto add_arc=[&](int u,int v,double w){ to[ec]=v; wgt[ec]=w; nxt[ec]=head[u]; head[u]=ec++; };
        for(int u=1;u<n_;++u) {
            add_arc(u,parent[u],tree_w[u]);
            add_arc(parent[u],u,tree_w[u]);
        }
        std::vector<double> beta(n_), alpha(n_);
        std::vector<int> bfs_q(n_), bfs_p(n_), cand(n_);
        const int alpha_quota=std::min(k_, std::max(8, k_/2));
        for(int i=0;i<n_;++i) {
            int qh=0, qt=0;
            bfs_q[qt++]=i; bfs_p[i]=-1; beta[i]=-std::numeric_limits<double>::infinity();
            while(qh<qt) {
                const int u=bfs_q[qh++];
                for(int e=head[u]; e>=0; e=nxt[e]) {
                    const int v=to[e];
                    if(v==bfs_p[u]) continue;
                    bfs_p[v]=u;
                    beta[v]=(u==i) ? wgt[e] : std::max(beta[u], wgt[e]);
                    bfs_q[qt++]=v;
                }
            }
            const double* row=dist_.data()+i*n_;
            const double pi_i=best_pi[i];
            for(int j=0;j<n_;++j) {
                if(j==i) { alpha[j]=-2.0; continue; }
                const bool in_tree=(parent[j]==i || parent[i]==j ||
                                    (i==special && j==special_nb) || (j==special && i==special_nb));
                if(in_tree) alpha[j]=-1.0;
                else {
                    const double cij=row[j]+pi_i+best_pi[j];
                    if(i==special || j==special) alpha[j]=std::max(0.0, cij-special_cost);
                    else alpha[j]=std::max(0.0, cij-beta[j]);
                }
            }
            std::iota(cand.begin(),cand.end(),0);
            std::partial_sort(cand.begin(),cand.begin()+alpha_quota+1,cand.end(),[&](int a,int b){
                if(a==i || b==i) return a==i && b!=i;
                const double aa=alpha[a], ab=alpha[b];
                if(std::abs(aa-ab)>1e-12) return aa<ab;
                const double da=row[a], db=row[b];
                return da==db ? a<b : da<db;
            });
            for(int t=0;t<ka_;++t) alpha_near_[i*ka_+t]={cand[t+1], row[cand[t+1]]};
            std::fill(seen_.begin(),seen_.end(),0);
            seen_[i]=1;
            int chosen=0;
            for(int t=1;t<=alpha_quota;++t) { temp_[chosen++]=cand[t]; seen_[cand[t]]=1; }
            for(int t=0;t<sk && chosen<k_;++t) {
                const int v=euc_near[i*sk+t];
                if(!seen_[v]) { temp_[chosen++]=v; seen_[v]=1; }
            }
            std::sort(temp_.begin(),temp_.begin()+k_,[&](int a,int b){
                const double da=row[a], db=row[b];
                return da==db ? a<b : da<db;
            });
            for(int j=0;j<k_;++j) near_[i*k_+j]={temp_[j], row[temp_[j]]};
        }
    }
    // Uniform, localized, or alpha-walk double-bridge perturbation (A B C D -> A D C B).
    void double_bridge(ga::Genes x, ga::Random& rng, bool track_dirty=false) {
        if(n_<8) {
            if(n_>=4) {
                int i=1+int(rng.index(n_-1)),j=1+int(rng.index(n_-1));if(i>j) std::swap(i,j);
                if(track_dirty) {
                    mark_seed_region(x[before(i)]); mark_seed_region(x[i]);
                    mark_seed_region(x[j]); mark_seed_region(x[after(j)]);
                }
                std::reverse(x.begin()+i,x.begin()+j+1);
            }
            return;
        }
        int cuts[4];
        const int mode = (n_>=24) ? int(rng.index(3)) : 0;
        const int base=int(rng.index(n_));
        if(mode==0) {
            const int rem=n_-8;
            int r[3]={int(rng.index(rem+1)), int(rng.index(rem+1)), int(rng.index(rem+1))};
            std::sort(r, r+3);
            const int l0=2+r[0], l1=2+(r[1]-r[0]), l2=2+(r[2]-r[1]);
            cuts[0]=base;
            cuts[1]=(base+l0)%n_;
            cuts[2]=(base+l0+l1)%n_;
            cuts[3]=(base+l0+l1+l2)%n_;
        } else if(mode==1) {
            const int span=std::min(n_-2, std::max(12, std::min(n_/2, 64)));
            const int rem=span-6;
            int r[3]={int(rng.index(rem+1)), int(rng.index(rem+1)), int(rng.index(rem+1))};
            std::sort(r, r+3);
            const int l0=2+r[0], l1=2+(r[1]-r[0]), l2=2+(r[2]-r[1]);
            cuts[0]=base;
            cuts[1]=(base+l0)%n_;
            cuts[2]=(base+l0+l1)%n_;
            cuts[3]=(base+l0+l1+l2)%n_;
        } else {
            // Geometrically correlated alpha-walk kick (4 cuts found by short walks in alpha_near_).
            positions(ga::readonly(x));
            cuts[0]=base;
            int cur_city=x[base];
            int filled=1;
            for(int attempt=0; attempt<24 && filled<4; ++attempt) {
                const Neighbor* nb=alpha_near_.data()+cur_city*ka_;
                const int nxt_city=nb[rng.index(ka_)].city;
                const int p=pos_[nxt_city];
                bool ok=true;
                for(int prev=0;prev<filled;++prev) {
                    const int diff=std::abs(p-cuts[prev]);
                    if(diff<2 || diff>n_-2) { ok=false; break; }
                }
                cur_city=nxt_city;
                if(ok) cuts[filled++]=p;
            }
            if(filled<4) {
                const int rem=n_-8;
                int r[3]={int(rng.index(rem+1)), int(rng.index(rem+1)), int(rng.index(rem+1))};
                std::sort(r, r+3);
                const int l0=2+r[0], l1=2+(r[1]-r[0]), l2=2+(r[2]-r[1]);
                cuts[0]=base; cuts[1]=(base+l0)%n_; cuts[2]=(base+l0+l1)%n_; cuts[3]=(base+l0+l1+l2)%n_;
            }
        }
        std::sort(cuts, cuts+4);
        if(track_dirty) {
            for(int c=0;c<4;++c) { mark_seed_region(x[cuts[c]]); mark_seed_region(x[after(cuts[c])]); }
        }
        int p=0;
        for(int i=0;i<=cuts[0];++i) temp_[p++]=x[i];
        for(int i=cuts[2]+1;i<=cuts[3];++i) temp_[p++]=x[i];
        for(int i=cuts[1]+1;i<=cuts[2];++i) temp_[p++]=x[i];
        for(int i=cuts[0]+1;i<=cuts[1];++i) temp_[p++]=x[i];
        for(int i=cuts[3]+1;i<n_;++i) temp_[p++]=x[i];
        assert(p==n_);
        std::copy(temp_.begin(),temp_.end(),x.begin());
        normalize(x);
    }
public:
    TspStats stats;
    Tsp(std::vector<Point> const& points, bool integer_distances=false,TspConfig config={}) :
        n_(int(points.size())),k_(std::min(config.neighbours,std::max(0,n_-1))),ka_(std::min(k_,8)),config_(config),
        dist_(n_*n_,0.0),near_(n_*k_),alpha_near_(n_*ka_),tadj_(n_),dist_adj_(n_),
        pos_(n_),temp_(n_),seen_(n_),component_(n_),stack_(n_),order_(n_),
        comp_head_(n_),comp_tail_(n_),comp_next_(n_),comp_size_(n_),
        dont_(n_),dont_or_(n_),dont3_(n_),dont_lk_(n_),dont_ns_(n_),seed_dirty_(n_),
        adjacency_(n_),incidence_(n_),eu_(2*n_),ev_(2*n_),colour_(2*n_),paired_u_(2*n_),paired_v_(2*n_),
        cycle_(2*n_),edge_used_(2*n_),cycle_starts_(n_),cycle_lengths_(n_),cycle_deltas_(n_) {
        if(n_<1 || config.neighbours<1) throw std::invalid_argument("positive TSP size/neighbours required");
        for(int i=0;i<n_;++i) for(int j=i+1;j<n_;++j) {
            const double dx=points[i].x-points[j].x, dy=points[i].y-points[j].y;
            const double m=std::max(std::abs(dx),std::abs(dy));
            const double d=(m<1e150) ? std::sqrt(dx*dx+dy*dy) : std::hypot(dx,dy);
            dist_[i*n_+j]=dist_[j*n_+i]=integer_distances ? std::floor(d+0.5) : d;
        }
        build_candidates();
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
        auto i=std::find(x.begin(),x.end(),0);
        if(i!=x.begin()) std::rotate(x.begin(),i,x.end());
    }
    void initialize(ga::Genes x,ga::Random& rng,std::size_t ordinal) {
        std::iota(x.begin(),x.end(),0);
        if(n_<3) return;
        if(ordinal%8==7) {rng.shuffle(x.data+1,n_-1);return;}
        std::fill(seen_.begin(),seen_.end(),0);
        int current=ordinal==0 ? 0 : int(rng.index(n_));x[0]=current;seen_[current]=1;
        const bool alpha_guided = (ka_>0 && (ordinal%4!=3));
        const int alpha_width = (ordinal==0) ? 1 : (ordinal%4==0 ? 1 : (ordinal%4==1 ? 2 : 3));
        for(int i=1;i<n_;++i) {
            int chosen=-1;
            if(alpha_guided) {
                const Neighbor* nb=alpha_near_.data()+current*ka_;
                int avail[3]; int cnt=0;
                for(int q=0;q<ka_ && cnt<alpha_width;++q) {
                    if(!seen_[nb[q].city]) avail[cnt++]=nb[q].city;
                }
                if(cnt>0) chosen=avail[rng.index(cnt)];
            }
            if(chosen<0) {
                int choices[3]={-1,-1,-1}; double costs[3]={INFINITY,INFINITY,INFINITY};
                const int width=(ordinal%4==3 || ordinal%4==2) ? 3 : 1;
                const double* row=dist_.data()+current*n_;
                for(int v=0;v<n_;++v) if(!seen_[v]) {
                    const double d=row[v];
                    for(int s=0;s<width;++s) if(d<costs[s]) {
                        for(int t=width-1;t>s;--t) {costs[t]=costs[t-1];choices[t]=choices[t-1];}
                        costs[s]=d;choices[s]=v;break;
                    }
                }
                chosen=choices[rng.index(std::min(width,n_-i))];
            }
            current=chosen; x[i]=current; seen_[current]=1;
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
        const bool incremental = config_.incremental_dlb && seed_hash_!=0 && tour_hash(ga::readonly(x))==seed_hash_;
        seed_hash_=0;
        tadj_valid_=false;
        struct Normalizer {
            Tsp& self; ga::Genes g; ga::Budget& b;
            ~Normalizer() {
                self.normalize(g);
                if(!b.stopped()) self.record_polished(self.tour_hash(ga::readonly(g)));
            }
        } guard{*this, x, budget};
        positions(ga::readonly(x));
        std::fill(dont_.begin(),dont_.end(),0);
        if(incremental) {
            for(int i=0;i<n_;++i) {
                const unsigned char skip = seed_dirty_[i] ? 0 : 1;
                dont_or_[i]=skip;
                dont3_[i]=skip;
                dont_lk_[i]=skip;
                dont_ns_[i]=skip;
            }
        } else {
            std::fill(dont_or_.begin(),dont_or_.end(),0);
            std::fill(dont3_.begin(),dont3_.end(),0);
            std::fill(dont_lk_.begin(),dont_lk_.end(),0);
            std::fill(dont_ns_.begin(),dont_ns_.end(),0);
        }
        std::iota(order_.begin(),order_.end(),0);rng.shuffle(order_.data(),n_);
        bool changed=true;
        while(changed && !budget.stopped()) {
            changed=false;
            for(auto a:order_) {
                if(dont_[a]) continue;
                bool moved=false;
                {
                    const int i=pos_[a], b=x[after(i)];
                    const double d_ab=distance_at(a,b);
                    const Neighbor* nbs=near_.data()+a*k_;
                    const double* dist_b=dist_.data()+b*n_;
                    for(int q=0;q<k_;++q) {
                        const double d_ac=nbs[q].dist;
                        if(d_ac>=d_ab-1e-10) break;
                        if(!budget.tick()) return;
                        ++stats.opt_attempts;
                        const int c=nbs[q].city, j=pos_[c], d=x[after(j)];
                        if(c==b || d==a) continue;
                        const double delta=d_ac+dist_b[d]-d_ab-distance_at(c,d);
                        if(delta < -1e-10) {
                            cost+=delta; flip_arc(x,i,j);
                            mark_active(a); mark_active(b); mark_active(c); mark_active(d);
                            moved=changed=true;++stats.opt_moves;break;
                        }
                    }
                }
                if(!moved) {
                    const int i=pos_[a], ib=before(i), b=x[ib];
                    const double d_ab=distance_at(a,b);
                    const Neighbor* nbs=near_.data()+a*k_;
                    const double* dist_b=dist_.data()+b*n_;
                    for(int q=0;q<k_;++q) {
                        const double d_ac=nbs[q].dist;
                        if(d_ac>=d_ab-1e-10) break;
                        if(!budget.tick()) return;
                        ++stats.opt_attempts;
                        const int c=nbs[q].city, j=pos_[c], id=before(j), d=x[id];
                        if(c==b || d==a) continue;
                        const double delta=d_ac+dist_b[d]-d_ab-distance_at(c,d);
                        if(delta < -1e-10) {
                            cost+=delta; flip_arc(x,ib,id);
                            mark_active(a); mark_active(b); mark_active(c); mark_active(d);
                            moved=changed=true;++stats.opt_moves;break;
                        }
                    }
                }
                if(!moved) dont_[a]=1;
            }
            if(changed) continue;
            if(config_.relocation) changed=or_opt(x,cost,budget);
            if(!changed && config_.three_opt>0) changed=three_opt(x,cost,budget);
            if(!changed && config_.lk_depth>=4) changed=lk_search(x,cost,budget);
            if(!changed && config_.nonseq_four_opt) changed=nonseq_four_opt(x,cost,budget);
        }
    }
    void ox(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng) {
        if(n_<3) {ga::copy(a,out);return;}
        int l=int(rng.index(n_)),r=int(rng.index(n_));if(l>r) std::swap(l,r);
        std::fill(seen_.begin(),seen_.end(),0);
        for(int i=l;i<=r;++i) {out[i]=a[i];seen_[a[i]]=1;}
        int p=(r+1==n_) ? 0 : r+1;
        int idx=p;
        for(int j=0;j<n_;++j) {
            const auto v=b[idx];
            if(++idx==n_) idx=0;
            if(!seen_[v]) {out[p]=v;if(++p==n_) p=0;}
        }
        normalize(out);
    }
    void eax(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng,ga::Budget& budget) {
        ga::copy(a,out);
        seed_hash_=0;
        if(n_<4 || budget.stopped()) return;
        const bool parent_polished = config_.incremental_dlb && is_polished(tour_hash(a));
        if(parent_polished) std::fill(seed_dirty_.begin(),seed_dirty_.end(),0);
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
        red_edges=edges;
        if(!edges) {
            double_bridge(out,rng,parent_polished);
            if(parent_polished) seed_hash_=tour_hash(ga::readonly(out));
            return;
        }
        for(int i=0;i<n_;++i) {
            const int u=b[i],v=b[after(i)];
            if(adjacency_[u][0]!=v && adjacency_[u][1]!=v) add_coloured(u,v,1);
        }
        auto set_pair=[&](int e,int v,int other) {if(eu_[e]==v) paired_u_[e]=other;else paired_v_[e]=other;};
        for(int v=0;v<n_;++v) {
            auto inc=incidence_[v];
            if(inc[0]<0) continue;
            if(inc[1]>=0 && (rng.next()&1)) std::swap(inc[2],inc[3]);
            for(int i=0;i<2;++i) if(inc[i]>=0) {assert(inc[i+2]>=0);set_pair(inc[i],v,inc[i+2]);set_pair(inc[i+2],v,inc[i]);}
        }
        std::fill(edge_used_.begin(),edge_used_.begin()+edges,0);
        int num_cycles=0, total_len=0;
        for(int seed_e=0; seed_e<red_edges; ++seed_e) if(!edge_used_[seed_e]) {
            int e=seed_e, start=e, v=eu_[e], start_v=v;
            const int c_start=total_len;
            double delta=0.0;
            do {
                if(!budget.tick()) return;
                assert(total_len<2*n_);
                edge_used_[e]=1;
                cycle_[total_len++]=e;
                const double w_e=distance_at(eu_[e],ev_[e]);
                delta += (colour_[e]==1) ? w_e : -w_e;
                const int w=eu_[e]==v ? ev_[e] : eu_[e];
                const int next=eu_[e]==w ? paired_u_[e] : paired_v_[e];
                v=w; e=next;
            } while(e!=start || v!=start_v);
            cycle_starts_[num_cycles]=c_start;
            cycle_lengths_[num_cycles]=total_len-c_start;
            cycle_deltas_[num_cycles]=delta;
            ++num_cycles;
        }
        if(num_cycles<=1) {
            double_bridge(out,rng,parent_polished);
            if(parent_polished) seed_hash_=tour_hash(ga::readonly(out));
            return;
        }
        const bool rand_subset = (num_cycles>=3 && (rng.next()%10)<3);
        if(!rand_subset) {
            // Tournament of 2 over AB cycles by exact E-set cost delta (preserves diversity, favours good cuts).
            int pick=int(rng.index(num_cycles));
            const int alt=int(rng.index(num_cycles));
            if(cycle_deltas_[alt]<cycle_deltas_[pick]) pick=alt;
            const int st=cycle_starts_[pick], len=cycle_lengths_[pick];
            for(int i=0;i<len;++i) {
                int e=cycle_[st+i];
                if(colour_[e]==0) remove_edge(eu_[e],ev_[e]);
                if(parent_polished) { mark_seed_region(eu_[e]); mark_seed_region(ev_[e]); }
            }
            for(int i=0;i<len;++i) { int e=cycle_[st+i]; if(colour_[e]==1) add_edge(eu_[e],ev_[e]); }
        } else {
            int picked_count=0;
            for(int c=0;c<num_cycles;++c) { seen_[c]=int(rng.next()&1); picked_count+=seen_[c]; }
            if(picked_count==0) seen_[rng.index(num_cycles)]=1;
            else if(picked_count==num_cycles) seen_[rng.index(num_cycles)]=0;
            for(int c=0;c<num_cycles;++c) if(seen_[c]) {
                const int st=cycle_starts_[c], len=cycle_lengths_[c];
                for(int i=0;i<len;++i) {
                    int e=cycle_[st+i];
                    if(colour_[e]==0) remove_edge(eu_[e],ev_[e]);
                    if(parent_polished) { mark_seed_region(eu_[e]); mark_seed_region(ev_[e]); }
                }
            }
            for(int c=0;c<num_cycles;++c) if(seen_[c]) {
                const int st=cycle_starts_[c], len=cycle_lengths_[c];
                for(int i=0;i<len;++i) { int e=cycle_[st+i]; if(colour_[e]==1) add_edge(eu_[e],ev_[e]); }
            }
        }
        ++stats.eax_cycles;
        if(!repair(budget, parent_polished)) return;
        int current=0,previous=-1;
        for(int i=0;i<n_;++i) {
            temp_[i]=current;auto adj=adjacency_[current];
            int next=adj[0]==previous ? adj[1] : adj[0];previous=current;current=next;
        }
        assert(current==0);std::copy(temp_.begin(),temp_.end(),out.begin());
        if(parent_polished) seed_hash_=tour_hash(ga::readonly(out));
    }
    void crossover(ga::ConstGenes a,ga::ConstGenes b,ga::Genes out,ga::Random& rng,ga::Budget& budget) {
        if(config_.crossover==Crossover::ox) ox(a,b,out,rng);
        else if(config_.crossover==Crossover::eax) eax(a,b,out,rng,budget);
        else ga::copy(a,out);
    }
    void mutate(ga::Genes x,ga::Random& rng) {
        if(n_<4 || rng.unit()>=config_.mutation) return;
        const std::uint64_t h=tour_hash(ga::readonly(x));
        const bool continue_dirty = config_.incremental_dlb && seed_hash_!=0 && h==seed_hash_;
        const bool start_dirty = config_.incremental_dlb && !continue_dirty && is_polished(h);
        if(start_dirty) std::fill(seed_dirty_.begin(),seed_dirty_.end(),0);
        const bool track = continue_dirty || start_dirty;
        double_bridge(x,rng,track);
        seed_hash_ = track ? tour_hash(ga::readonly(x)) : 0;
    }
    void prepare_distance(ga::ConstGenes a) {
        if(n_<3) return;
        int prev=a[n_-1];
        for(int i=0;i<n_;++i) {
            const int cur=a[i];
            const int nxt=(i+1==n_) ? a[0] : a[i+1];
            dist_adj_[cur]={prev,nxt};
            prev=cur;
        }
    }
    double distance_prepared(ga::ConstGenes b) const {
        if(n_<3) return 0;
        int u=b[n_-1], common=0;
        for(int i=0;i<n_;++i) {
            const int v=b[i];
            const auto ad=dist_adj_[u];
            common+=int(ad[0]==v)+int(ad[1]==v);
            u=v;
        }
        return double(n_-common)/n_;
    }
    double distance(ga::ConstGenes a,ga::ConstGenes b) {
        if(n_<3) return 0;
        prepare_distance(a);
        return distance_prepared(b);
    }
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
