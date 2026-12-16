#pragma once
#include "ga/core.hpp"

namespace ga {

// Zero-allocation Quality-Diversity (MAP-Elites, Mouret & Clune) behavioral grid archive.
// Resumable across multiple run() calls; deterministic under fixed work Budget.
// QDProblem exposes:
//   - size(), descriptor_dim()
//   - initialize(View<Gene>, Random&, size_t)
//   - evaluate(View<const Gene>, View<double> descriptor_out) -> double
//     (must write all descriptor_dim() finite entries normalized in [0, 1]; unwritten entries trigger domain_error)
//   - crossover(View<const Gene>, View<const Gene>, View<Gene>, Random&, Budget&)
//   - mutate(View<Gene>, Random&)
template<class QDProblem, Objective Direction = Objective::minimize> class MapElites {
    using Gene = typename GeneOf<QDProblem>::type;
    using Genes = View<Gene>;
    using ConstGenes = View<const Gene>;

    QDProblem& problem_;
    Random rng_;
    std::size_t n_, d_dim_, bins_per_dim_, total_cells_, init_batch_, init_done_ = 0;
    std::vector<Gene> archive_, child_;
    std::vector<double> fitness_, desc_;
    std::vector<unsigned char> occupied_;
    std::vector<std::size_t> active_cells_;
    std::size_t best_cell_ = 0;
    double best_score_;
    bool has_best_ = false;

    bool better(double a, double b) const noexcept {
        if constexpr (Direction == Objective::minimize) return a < b;
        else return a > b;
    }
    static std::size_t checked_mul(std::size_t a, std::size_t b) {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::invalid_argument("MapElites buffer size overflow");
        return a * b;
    }
    static std::size_t checked_cells(std::size_t n, std::size_t d_dim, std::size_t bins_per_dim) {
        if (!n || !d_dim || bins_per_dim < 2)
            throw std::invalid_argument("MapElites requires n >= 1, descriptor_dim >= 1 and bins_per_dim >= 2");
        std::size_t r = 1;
        for (std::size_t i = 0; i < d_dim; ++i) {
            if (r > 1000000 / bins_per_dim) throw std::invalid_argument("MAP-Elites grid exceeds 1M cells");
            r *= bins_per_dim;
        }
        return r;
    }
    std::size_t cell_index() const {
        std::size_t idx = 0;
        for (std::size_t d = 0; d < d_dim_; ++d) {
            if (!std::isfinite(desc_[d])) throw std::domain_error("nonfinite MapElites descriptor");
            const double c = desc_[d] < 0.0 ? 0.0 : (desc_[d] > 1.0 ? 1.0 : desc_[d]);
            std::size_t bin = static_cast<std::size_t>(c * double(bins_per_dim_));
            if (bin >= bins_per_dim_) bin = bins_per_dim_ - 1;
            idx = idx * bins_per_dim_ + bin;
        }
        return idx;
    }
    bool place_at(std::size_t cell, ConstGenes cand, double sc) noexcept {
        if (!occupied_[cell]) {
            occupied_[cell] = 1;
            active_cells_.push_back(cell);
            fitness_[cell] = sc;
            copy(cand, Genes{archive_.data() + cell * n_, n_});
            if (!has_best_ || better(sc, best_score_)) { best_score_ = sc; best_cell_ = cell; has_best_ = true; }
            return true;
        }
        if (better(sc, fitness_[cell])) {
            fitness_[cell] = sc;
            copy(cand, Genes{archive_.data() + cell * n_, n_});
            if (!has_best_ || better(sc, best_score_)) { best_score_ = sc; best_cell_ = cell; has_best_ = true; }
            return true;
        }
        return false;
    }
public:
    std::uint64_t evaluations = 0, updates = 0;

    MapElites(QDProblem& problem, std::uint64_t seed, std::size_t bins_per_dim = 10, std::size_t init_batch = 64) :
        problem_(problem), rng_(seed), n_(problem.size()), d_dim_(problem.descriptor_dim()),
        bins_per_dim_(bins_per_dim), total_cells_(checked_cells(n_, d_dim_, bins_per_dim)),
        init_batch_(std::max<std::size_t>(2, init_batch)),
        archive_(checked_mul(total_cells_, n_)), child_(n_),
        fitness_(total_cells_, Direction == Objective::minimize ? std::numeric_limits<double>::infinity()
                                                                : -std::numeric_limits<double>::infinity()),
        desc_(d_dim_, 0.0), occupied_(total_cells_, 0),
        best_score_(Direction == Objective::minimize ? std::numeric_limits<double>::infinity()
                                                     : -std::numeric_limits<double>::infinity()) {
        active_cells_.reserve(total_cells_);
    }

    void run(Budget& budget) {
        while (init_done_ < init_batch_) {
            if (init_done_ > 0 && !budget.tick()) break;
            if (init_done_ == 0) (void)budget.tick();
            problem_.initialize({child_.data(), n_}, rng_, init_done_);
            std::fill(desc_.begin(), desc_.end(), std::numeric_limits<double>::quiet_NaN());
            const double sc = problem_.evaluate(ConstGenes{child_.data(), n_}, {desc_.data(), d_dim_});
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite MapElites fitness");
            const std::size_t cell = cell_index();
            ++evaluations;
            ++init_done_;
            if (place_at(cell, ConstGenes{child_.data(), n_}, sc)) ++updates;
        }
        if (active_cells_.empty()) return;

        while (!budget.stopped() && budget.tick()) {
            const std::size_t c1 = active_cells_[rng_.index(active_cells_.size())];
            const std::size_t c2 = active_cells_[rng_.index(active_cells_.size())];
            ConstGenes p1{archive_.data() + c1 * n_, n_};
            ConstGenes p2{archive_.data() + c2 * n_, n_};
            if (rng_.unit() < 0.75 && active_cells_.size() > 1) {
                problem_.crossover(p1, p2, {child_.data(), n_}, rng_, budget);
            } else {
                copy(p1, {child_.data(), n_});
            }
            problem_.mutate({child_.data(), n_}, rng_);
            std::fill(desc_.begin(), desc_.end(), std::numeric_limits<double>::quiet_NaN());
            const double sc = problem_.evaluate(ConstGenes{child_.data(), n_}, {desc_.data(), d_dim_});
            if (!std::isfinite(sc)) throw std::domain_error("nonfinite MapElites fitness");
            const std::size_t cell = cell_index();
            ++evaluations;
            if (place_at(cell, ConstGenes{child_.data(), n_}, sc)) ++updates;
        }
    }

    std::size_t capacity() const noexcept { return total_cells_; }
    std::size_t filled_cells() const noexcept { return active_cells_.size(); }
    std::size_t initialized_count() const noexcept { return init_done_; }
    double coverage() const noexcept { return double(active_cells_.size()) / double(total_cells_); }
    bool cell_occupied(std::size_t cell) const noexcept { return cell < total_cells_ && occupied_[cell] != 0; }
    double cell_fitness(std::size_t cell) const {
        if (cell >= total_cells_) throw std::out_of_range("MapElites cell index out of range");
        return fitness_[cell];
    }
    ConstGenes cell_genome(std::size_t cell) const {
        if (cell >= total_cells_ || !occupied_[cell])
            throw std::out_of_range("MapElites cell out of range or unoccupied");
        return {archive_.data() + cell * n_, n_};
    }
    std::vector<std::size_t> const& active_cells() const noexcept { return active_cells_; }
    double qd_score(double floor_offset = 0.0) const noexcept {
        double sum = 0.0;
        for (std::size_t c : active_cells_) {
            if constexpr (Direction == Objective::maximize) sum += (fitness_[c] - floor_offset);
            else sum += (floor_offset - fitness_[c]);
        }
        return sum;
    }
    bool has_best() const noexcept { return has_best_; }
    double best_score() const noexcept { return best_score_; }
    ConstGenes best() const noexcept { return {archive_.data() + best_cell_ * n_, n_}; }
};

struct MoeadConfig {
    std::size_t subproblems = 50;
    std::size_t neighborhood = 8;
    double neighbor_mating_prob = 0.85;
    std::size_t max_replacements = 2; // Restricted replacement count nr (MOEA/D-DE style)
};

// Zero-allocation Multi-Objective Evolutionary Algorithm based on Tchebycheff Decomposition (MOEA/D, Zhang & Li).
// Uses shuffled replacement order (unbiased MOEA/D-DE); resumable across run() calls.
// Chunk-invariance across multiple run() calls holds when crossover() does not depend on partial budget termination.
// MultiObjProblem (minimization of M objectives) exposes:
//   - size(), num_objectives()
//   - initialize(View<Gene>, Random&, size_t)
//   - evaluate_multi(View<const Gene>, View<double> objs_out)
//   - crossover(View<const Gene>, View<const Gene>, View<Gene>, Random&, Budget&)
//   - mutate(View<Gene>, Random&)
template<class MultiObjProblem> class MoeaD {
    using Gene = typename GeneOf<MultiObjProblem>::type;
    using Genes = View<Gene>;
    using ConstGenes = View<const Gene>;

    MultiObjProblem& problem_;
    MoeadConfig cfg_;
    Random rng_;
    std::size_t n_, m_, pop_, T_, init_done_ = 0, step_cursor_ = 0;
    bool perm_ready_ = false;
    std::vector<Gene> pop_genes_, child_;
    std::vector<double> weights_, objs_, child_objs_, ideal_;
    std::vector<std::size_t> neighbors_, perm_, upd_order_;

    static std::size_t checked_mul(std::size_t a, std::size_t b) {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::invalid_argument("MoeaD buffer size overflow");
        return a * b;
    }
    bool tchebycheff_le(const double* fa, const double* fb, const double* w) const noexcept {
        bool scale_half = false;
        for (std::size_t j = 0; j < m_; ++j) {
            if (!std::isfinite(fa[j] - ideal_[j]) || !std::isfinite(fb[j] - ideal_[j])) {
                scale_half = true;
                break;
            }
        }
        double mxa = -1.0, mxb = -1.0;
        for (std::size_t j = 0; j < m_; ++j) {
            const double wj = (w[j] < 1e-6) ? 1e-6 : w[j];
            const double da = scale_half ? std::abs(0.5 * fa[j] - 0.5 * ideal_[j]) : std::abs(fa[j] - ideal_[j]);
            const double db = scale_half ? std::abs(0.5 * fb[j] - 0.5 * ideal_[j]) : std::abs(fb[j] - ideal_[j]);
            const double va = wj * da;
            const double vb = wj * db;
            if (va > mxa) mxa = va;
            if (vb > mxb) mxb = vb;
        }
        return mxa <= mxb;
    }
public:
    std::uint64_t evaluations = 0;

    MoeaD(MultiObjProblem& problem, std::uint64_t seed, MoeadConfig cfg = {}) :
        problem_(problem), cfg_(cfg), rng_(seed),
        n_(problem.size()), m_(problem.num_objectives()),
        pop_(cfg.subproblems), T_(std::min(cfg.subproblems, std::max<std::size_t>(2, cfg.neighborhood))) {
        if (!n_ || m_ < 2 || pop_ < 4 || cfg.max_replacements < 1 ||
            !std::isfinite(cfg.neighbor_mating_prob) || cfg.neighbor_mating_prob < 0.0 || cfg.neighbor_mating_prob > 1.0)
            throw std::invalid_argument("MoeaD requires n>=1, M>=2, subproblems>=4, max_replacements>=1 and valid prob");

        pop_genes_.resize(checked_mul(pop_, n_));
        child_.resize(n_);
        weights_.assign(checked_mul(pop_, m_), 0.0);
        objs_.assign(checked_mul(pop_, m_), std::numeric_limits<double>::infinity());
        child_objs_.assign(m_, 0.0);
        ideal_.assign(m_, std::numeric_limits<double>::infinity());
        neighbors_.assign(checked_mul(pop_, T_), 0);
        perm_.assign(pop_, 0);
        upd_order_.assign(pop_, 0);

        if (m_ == 2) {
            for (std::size_t i = 0; i < pop_; ++i) {
                const double w0 = double(i) / double(pop_ - 1);
                weights_[i * 2] = w0;
                weights_[i * 2 + 1] = 1.0 - w0;
            }
        } else {
            for (std::size_t i = 0; i < pop_; ++i) {
                double s = 0.0;
                for (std::size_t j = 0; j < m_; ++j) {
                    double u = rng_.unit();
                    if (u < 1e-12) u = 1e-12;
                    const double e = -std::log(u);
                    weights_[i * m_ + j] = e;
                    s += e;
                }
                for (std::size_t j = 0; j < m_; ++j) weights_[i * m_ + j] /= s;
            }
        }

        std::vector<std::pair<double, std::size_t>> dists(pop_);
        for (std::size_t i = 0; i < pop_; ++i) {
            for (std::size_t k = 0; k < pop_; ++k) {
                double d2 = 0.0;
                for (std::size_t j = 0; j < m_; ++j) {
                    const double df = weights_[i * m_ + j] - weights_[k * m_ + j];
                    d2 += df * df;
                }
                dists[k] = {d2, k};
            }
            std::partial_sort(dists.begin(), dists.begin() + T_, dists.end());
            for (std::size_t t = 0; t < T_; ++t) neighbors_[i * T_ + t] = dists[t].second;
        }
    }

    void run(Budget& budget) {
        while (init_done_ < pop_) {
            if (init_done_ > 0 && !budget.tick()) return;
            if (init_done_ == 0) (void)budget.tick();
            const std::size_t i = init_done_;
            Genes xi{pop_genes_.data() + i * n_, n_};
            problem_.initialize(xi, rng_, i);
            std::fill(child_objs_.begin(), child_objs_.end(), std::numeric_limits<double>::quiet_NaN());
            problem_.evaluate_multi(readonly(xi), {child_objs_.data(), m_});
            for (std::size_t j = 0; j < m_; ++j) {
                if (!std::isfinite(child_objs_[j])) throw std::domain_error("nonfinite MoeaD objective");
            }
            for (std::size_t j = 0; j < m_; ++j) {
                objs_[i * m_ + j] = child_objs_[j];
                if (child_objs_[j] < ideal_[j]) ideal_[j] = child_objs_[j];
            }
            ++evaluations;
            ++init_done_;
        }

        while (!budget.stopped()) {
            if (!perm_ready_) {
                std::iota(perm_.begin(), perm_.end(), 0);
                rng_.shuffle(perm_.data(), pop_);
                perm_ready_ = true;
                step_cursor_ = 0;
            }
            for (; step_cursor_ < pop_; ++step_cursor_) {
                if (!budget.tick()) return;
                const std::size_t i = perm_[step_cursor_];
                const bool use_nb = (rng_.unit() < cfg_.neighbor_mating_prob);
                const std::size_t mate_pool = use_nb ? T_ : pop_;
                const std::size_t r1 = rng_.index(mate_pool);
                std::size_t r2 = rng_.index(mate_pool - 1);
                if (r2 >= r1) ++r2;
                const std::size_t p1 = use_nb ? neighbors_[i * T_ + r1] : r1;
                const std::size_t p2 = use_nb ? neighbors_[i * T_ + r2] : r2;

                problem_.crossover(ConstGenes{pop_genes_.data() + p1 * n_, n_},
                                   ConstGenes{pop_genes_.data() + p2 * n_, n_},
                                   {child_.data(), n_}, rng_, budget);
                problem_.mutate({child_.data(), n_}, rng_);
                std::fill(child_objs_.begin(), child_objs_.end(), std::numeric_limits<double>::quiet_NaN());
                problem_.evaluate_multi(ConstGenes{child_.data(), n_}, {child_objs_.data(), m_});
                for (std::size_t j = 0; j < m_; ++j) {
                    if (!std::isfinite(child_objs_[j])) throw std::domain_error("nonfinite MoeaD child objective");
                }
                ++evaluations;

                for (std::size_t j = 0; j < m_; ++j) {
                    if (child_objs_[j] < ideal_[j]) ideal_[j] = child_objs_[j];
                }

                // Shuffled unbiased replacement pool (MOEA/D-DE, Li & Zhang 2009)
                const std::size_t pool_sz = use_nb ? T_ : pop_;
                if (use_nb) {
                    for (std::size_t t = 0; t < T_; ++t) upd_order_[t] = neighbors_[i * T_ + t];
                } else {
                    std::iota(upd_order_.begin(), upd_order_.end(), 0);
                }
                rng_.shuffle(upd_order_.data(), pool_sz);

                std::size_t replaced = 0;
                for (std::size_t t = 0; t < pool_sz && replaced < cfg_.max_replacements; ++t) {
                    const std::size_t k = upd_order_[t];
                    const double* wk = weights_.data() + k * m_;
                    if (tchebycheff_le(child_objs_.data(), objs_.data() + k * m_, wk)) {
                        copy(ConstGenes{child_.data(), n_}, Genes{pop_genes_.data() + k * n_, n_});
                        std::copy(child_objs_.begin(), child_objs_.end(), objs_.begin() + k * m_);
                        ++replaced;
                    }
                }
            }
            perm_ready_ = false;
            step_cursor_ = 0;
        }
    }

    std::size_t population_size() const noexcept { return init_done_; }
    ConstGenes member(std::size_t i) const {
        if (i >= init_done_) throw std::out_of_range("MoeaD member index out of range");
        return {pop_genes_.data() + i * n_, n_};
    }
    View<const double> member_objectives(std::size_t i) const {
        if (i >= init_done_) throw std::out_of_range("MoeaD member index out of range");
        return {objs_.data() + i * m_, m_};
    }
    View<const double> ideal_point() const noexcept { return {ideal_.data(), m_}; }
};

} // namespace ga
