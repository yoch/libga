#include "problems/tsp.hpp"
#include "problems/assignment.hpp"
#include <iostream>
#include <set>
#define CHECK(condition) do {if(!(condition)) throw std::runtime_error(std::string("check failed: ")+ #condition+" at "+std::to_string(__LINE__));} while(false)

static double exact(problems::Tsp& p) {
    const int n=int(p.size()),m=1<<n;
    std::vector<double> dp(m*n,INFINITY);dp[n]=0;
    for(int s=1;s<m;s+=2) for(int i=0;i<n;++i) if((s>>i)&1) {
        const double base=dp[s*n+i];
        for(int j=1;j<n;++j) if(!((s>>j)&1)) {
            double& target=dp[(s|(1<<j))*n+j];target=std::min(target,base+p.distance_at(i,j));
        }
    }
    double best=INFINITY;for(int i=0;i<n;++i) best=std::min(best,dp[(m-1)*n+i]+p.distance_at(i,0));return best;
}
static void tsp_properties() {
    ga::Random rng(936);
    std::uint64_t repairs=0;
    for(int n=1;n<=90;++n) {
        std::vector<problems::Point> points(n);for(auto& p:points) p={rng.unit()*100,rng.unit()*100};
        problems::Tsp problem(points);std::vector<int> a(n),b(n),c(n),saved(n);
        ga::Genes av{a.data(),a.size()},bv{b.data(),b.size()},cv{c.data(),c.size()};
        for(int trial=0;trial<80;++trial) {
            problem.initialize(av,rng,trial);problem.initialize(bv,rng,trial+1);saved=a;
            CHECK(problem.valid(ga::readonly(av)));CHECK(problem.valid(ga::readonly(bv)));
            problem.ox(ga::readonly(av),ga::readonly(bv),cv,rng);CHECK(problem.valid(ga::readonly(cv)));
            ga::Budget cross_budget(trial%7==0 ? std::uint64_t(trial) : UINT64_C(10000000));
            problem.eax(ga::readonly(av),ga::readonly(bv),cv,rng,cross_budget);
            CHECK(problem.valid(ga::readonly(cv)));CHECK(a==saved);
            problem.mutate(cv,rng);CHECK(problem.valid(ga::readonly(cv)));
            double cost=problem.evaluate(ga::readonly(cv));
            ga::Budget local_budget(trial%5==0 ? 3 : 1000000);
            problem.improve(cv,cost,rng,local_budget);CHECK(problem.valid(ga::readonly(cv)));
            CHECK(std::abs(cost-problem.evaluate(ga::readonly(cv)))<1e-8);
            CHECK(a==saved);
            if(n>2) {
                int i=1+int(rng.index(n-1)),j=1+int(rng.index(n-1));if(i>j) std::swap(i,j);
                problem.reverse(cv,i,j,cost);CHECK(std::abs(cost-problem.evaluate(ga::readonly(cv)))<1e-8);
            }
        }
        repairs+=problem.stats.repairs;
        std::reverse(a.begin()+1,a.end());CHECK(problem.distance(ga::readonly(av),ga::readonly(av))==0);
        b=a;std::reverse(b.begin()+1,b.end());CHECK(problem.distance(ga::readonly(av),ga::readonly(bv))==0);
    }
    CHECK(repairs>0);
    // Explicit three disconnected triangles, joined independently from EAX generation.
    std::vector<problems::Point> points(9);for(int i=0;i<9;++i) points[i]={double(i),double(i%3)};
    problems::Tsp p(points);std::vector<std::array<int,2>> cover(9);
    for(int i=0;i<9;++i) {int start=i/3*3;cover[i]={start+(i+1)%3,start+(i+2)%3};}
    std::vector<int> out(9);ga::Genes tour{out.data(),out.size()};ga::Budget budget(100000);
    CHECK(p.repair_cover(cover,tour,budget));CHECK(p.valid(ga::readonly(tour)));CHECK(p.stats.repairs==2);
    ga::Budget none(0);CHECK(!p.repair_cover(cover,tour,none));CHECK(p.stats.repair_aborts==1);
}
static void three_opt_tests() {
    ga::Random rng(673);std::uint64_t moves=0,lk_moves=0,ns_moves=0;std::array<std::uint64_t,4> types{};
    for(int n=4;n<=80;++n) {
        std::vector<problems::Point> pts(n);
        for(auto& p:pts) p={rng.unit()*500,rng.unit()*500};
        problems::TspConfig config;config.three_opt=12;
        problems::Tsp p(pts,false,config);std::vector<int> x(n);ga::Genes v{x.data(),x.size()};
        for(int trial=0;trial<15;++trial) {
            p.initialize(v,rng,trial);double score=p.evaluate(ga::readonly(v)),start=score;
            ga::Budget budget(trial<5 ? std::uint64_t(trial*200+1) : UINT64_C(2000000));
            p.improve(v,score,rng,budget);CHECK(p.valid(ga::readonly(v)));
            CHECK(score<=start+1e-8);CHECK(std::abs(score-p.evaluate(ga::readonly(v)))<1e-7);
        }
        moves+=p.stats.three_moves;lk_moves+=p.stats.lk_moves;ns_moves+=p.stats.nonseq_moves;
        for(int i=0;i<4;++i) types[i]+=p.stats.three_types[i];
    }
    CHECK(moves>0);CHECK(lk_moves>0);CHECK(ns_moves>0);for(auto count:types) CHECK(count>0);
    // Verify fast undirected tour equality `same()` matches `distance()==0` on random, rotated, and reversed tours.
    std::vector<problems::Point> pts(40);
    for(auto& p:pts) p={rng.unit()*100,rng.unit()*100};
    problems::Tsp p(pts,true);
    std::vector<int> a(40),b(40);ga::Genes av{a.data(),40},bv{b.data(),40};
    for(int t=0;t<20;++t) {
        p.initialize(av,rng,t);p.initialize(bv,rng,t+1);
        CHECK(p.same(ga::readonly(av),ga::readonly(bv))==(p.distance(ga::readonly(av),ga::readonly(bv))==0));
        b=a;std::reverse(b.begin()+1,b.end());
        CHECK(p.same(ga::readonly(av),ga::readonly(bv)));
        std::rotate(b.begin(),b.begin()+7,b.end());
        CHECK(p.same(ga::readonly(av),ga::readonly(bv)));
    }
    // Validate input guards: negative neighbours, out-of-range lk_depth, non-finite/overflowing coordinates, invalid budget.
    auto throws_invalid=[](auto fn){ try { fn(); return false; } catch(std::invalid_argument const&) { return true; } };
    problems::TspConfig bad_cfg; bad_cfg.neighbours=-1;
    CHECK(throws_invalid([&]{ problems::Tsp bad(pts,false,bad_cfg); }));
    problems::TspConfig bad_lk; bad_lk.lk_depth=6;
    CHECK(throws_invalid([&]{ problems::Tsp bad(pts,false,bad_lk); }));
    std::vector<problems::Point> nan_pts={{0,0},{std::numeric_limits<double>::quiet_NaN(),1}};
    CHECK(throws_invalid([&]{ problems::Tsp bad(nan_pts); }));
    std::vector<problems::Point> ovf_pts={{-1e308,0},{1e308,0}};
    CHECK(throws_invalid([&]{ problems::Tsp bad(ovf_pts); }));
    // Finite distances whose 1-tree sum overflows to +inf must remain safe (no UB/crash).
    std::vector<problems::Point> huge_pts(30);
    for(int i=0;i<30;++i) huge_pts[i]={(i%2 ? 1e307 : -1e307), double(i%3)*1e306};
    problems::Tsp huge(huge_pts);
    CHECK(huge.size()==30);
    CHECK(throws_invalid([&]{ ga::Budget bad(ga::Budget::Clock::now(),-1.0); }));
    CHECK(throws_invalid([&]{ ga::Budget bad(ga::Budget::Clock::now(),std::numeric_limits<double>::infinity()); }));
}
struct WideDistanceProblem {
    using Gene=double;
    std::size_t size() const {return 2;}
    void initialize(ga::View<double> x,ga::Random& rng,std::size_t) {x[0]=rng.unit()*100;x[1]=rng.unit()*100;}
    double evaluate(ga::View<const double> x) const {return x[0]*x[0]+x[1]*x[1];}
    void crossover(ga::View<const double> a,ga::View<const double> b,ga::View<double> out,ga::Random&,ga::Budget&) {out[0]=(a[0]+b[0])*0.5;out[1]=(a[1]+b[1])*0.5;}
    void mutate(ga::View<double> x,ga::Random& rng) {x[rng.index(2)]*=0.95;}
    double distance(ga::View<const double> a,ga::View<const double> b) const {return std::hypot(a[0]-b[0],a[1]-b[1]);}
};
static void engine_tests() {
    ga::Random rng(77);
    for(int kind=0;kind<4;++kind) for(int n:{1,2,3,8,9,35}) {
        std::vector<problems::Point> points(n);
        for(int i=0;i<n;++i) {
            if(kind==0) points[i]={0,0};
            if(kind==1) points[i]={double(i),0};
            if(kind==2) points[i]={double(i%3),double(i%4)};
            if(kind==3) points[i]={rng.unit()*50,rng.unit()*50};
        }
        for(bool crowding : {false, true}) {
            problems::Tsp p(points);ga::Config config;config.stagnation=30;config.crowding=crowding;config.diversity=!crowding;
            ga::Engine<problems::Tsp> e(p,31,config);ga::Budget b(120000);e.run(b);
            CHECK(p.valid(e.best()));CHECK(e.best_score()==p.evaluate(e.best()));CHECK(b.work==120000);
            for(std::size_t i=0;i<e.population_size();++i) {CHECK(p.valid(e.member(i)));CHECK(e.member_score(i)==p.evaluate(e.member(i)));CHECK(e.best_score()<=e.member_score(i));}
            // Reusing the SAME Tsp instance must remain deterministic.
            ga::Engine<problems::Tsp> e2(p,31,config);ga::Budget b2(120000);e2.run(b2);
            CHECK(std::equal(e.best().begin(),e.best().end(),e2.best().begin()));CHECK(e.best_score()==e2.best_score());CHECK(e.stats.children==e2.stats.children);
            if(n<=9) CHECK(std::abs(e.best_score()-exact(p))<1e-8);
        }
        // Interrupted initialize() followed by a fresh run() must resume population initialization
        // in both crowding and diversity modes.
        for(bool crowding : {false, true}) {
            problems::Tsp p(points);
            ga::Config cfg; cfg.population=8; cfg.crowding=crowding; cfg.diversity=!crowding;
            ga::Engine<problems::Tsp> resumed(p,2,cfg);
            ga::Budget expired_b(ga::Budget::Clock::now(),0);
            resumed.run(expired_b);
            CHECK(p.valid(resumed.best()));CHECK(expired_b.work==0);CHECK(resumed.population_size()==1);
            ga::Budget fresh(500000);
            resumed.run(fresh);
            CHECK(resumed.population_size()==8);CHECK(p.valid(resumed.best()));
        }
    }
    // Problem with unbounded distances (> 2.0) and stagnation==0 validation.
    WideDistanceProblem wp;
    ga::Config bad_stag; bad_stag.renewal=true; bad_stag.stagnation=0;
    bool caught=false; try { ga::Engine<WideDistanceProblem> bad(wp,1,bad_stag); } catch(std::invalid_argument const&) { caught=true; }
    CHECK(caught);
    ga::Config wcfg; wcfg.population=12; wcfg.diversity=true; wcfg.crowding=false;
    ga::Engine<WideDistanceProblem> we(wp,7,wcfg); ga::Budget wb(5000); we.run(wb);
    CHECK(we.best_score()<10.0);
    // Deadline reached during a large local search must return a complete permutation.
    std::vector<problems::Point> points(300);for(auto& p:points) p={rng.unit()*1000,rng.unit()*1000};
    problems::Tsp p(points);std::vector<int> x(300);ga::Genes v{x.data(),x.size()};p.initialize(v,rng,3);
    double score=p.evaluate(ga::readonly(v));const auto start=ga::Budget::Clock::now();ga::Budget b(start,0.0003);
    p.improve(v,score,rng,b);CHECK(p.valid(ga::readonly(v)));CHECK(std::abs(score-p.evaluate(ga::readonly(v)))<1e-7);
    CHECK(std::chrono::duration<double>(ga::Budget::Clock::now()-start).count()<0.2);
}
struct RealProblem {
    using Gene=double;
    std::size_t size() const {return 4;}
    void initialize(ga::View<double> x,ga::Random& rng,std::size_t) {for(auto& v:x) v=rng.unit()*2-1;}
    double evaluate(ga::View<const double> x) const {double cost=0;for(auto v:x) cost+=v*v;return cost;}
    void crossover(ga::View<const double> a,ga::View<const double> b,ga::View<double> out,ga::Random&,ga::Budget&) {for(std::size_t i=0;i<out.size;++i) out[i]=(a[i]+b[i])*0.5;}
    void mutate(ga::View<double> x,ga::Random& rng) {x[rng.index(x.size)]*=0.9;}
};
static void assignment_tests() {
    RealProblem real;ga::Engine<RealProblem> real_engine(real,1);ga::Budget real_budget(20000);real_engine.run(real_budget);CHECK(real_engine.best_score()<1e-10);
    problems::Assignment p(3,3,{7,6,4,3,2,5,1,8,3});
    std::vector<int> genes={0,0,1};CHECK(p.evaluate({genes.data(),3})==15); // max(7,3)+8, not 7+3+8.
    double optimum=0;
    for(int a=0;a<3;++a) for(int b=0;b<3;++b) for(int c=0;c<3;++c) {genes={a,b,c};optimum=std::max(optimum,p.evaluate({genes.data(),3}));}
    ga::Engine<problems::Assignment,ga::Objective::maximize> e(p,81);ga::Budget budget(20000);e.run(budget);
    CHECK(e.best_score()==optimum);CHECK(e.best_score()==p.evaluate(e.best()));
    for(std::size_t i=0;i<e.population_size();++i) CHECK(e.member_score(i)==p.evaluate(e.member(i)));
    problems::Assignment negative(2,2,{-5,-2,-3,-4});genes={0,1};CHECK(negative.evaluate({genes.data(),2})==0);
    problems::Assignment extreme(2,2,{std::numeric_limits<int>::lowest(),1,1,3});genes={0,1};CHECK(extreme.evaluate({genes.data(),2})==0);
}
int main() {
    try {tsp_properties();three_opt_tests();engine_tests();assignment_tests();std::cout<<"All property, exact, interruption and reuse checks passed.\n";}
    catch(std::exception const& e) {std::cerr<<e.what()<<'\n';return 1;}
}
