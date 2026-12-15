#pragma once
#include "ga/core.hpp"

namespace ga {

// Zero-allocation Linkage Tree & Gene-pool Optimal Mixing (GOMEA, Thierens & Bosman) for discrete genomes.
// Learns a hierarchical Family of Subsets (FOS) of 2*n - 2 non-trivial variable clusters via
// Nearest-Neighbor Chain UPGMA on pairwise empirical mutual information.
class LinkageTree {
    std::size_t n_, alphabet_, max_subsets_;
    std::vector<int> subsets_;               // Flat storage of subset elements
    std::vector<std::size_t> sub_start_;     // Offset of subset s in subsets_ (size max_subsets_ + 1)
    std::vector<std::size_t> order_;         // Shuffled traversal order over active subsets
    std::vector<double> sim_;                // UPGMA cluster similarity matrix (2*n - 1) x (2*n - 1)
    std::vector<std::size_t> active_;        // Active cluster IDs during UPGMA
    std::vector<std::size_t> cluster_sz_;    // Size of each cluster
    std::vector<std::size_t> chain_;         // NN-chain stack
    std::vector<int> backup_;                // Internal scratch for optimal_mixing
    std::vector<std::uint32_t> freq1_;       // Marginal counts [n_ * alphabet_]
    std::vector<std::uint32_t> freq2_;       // Pairwise counts [alphabet_ * alphabet_]
    std::size_t num_subsets_ = 0;
    static std::size_t validate_dims(std::size_t n, std::size_t alphabet_size) {
        if (!n) throw std::invalid_argument("LinkageTree requires n >= 1");
        if (alphabet_size < 2) throw std::invalid_argument("LinkageTree requires alphabet_size >= 2");
        constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        if (n > max_sz / 4 || (2 * n) > max_sz / (2 * n) ||
            n > max_sz / alphabet_size || alphabet_size > max_sz / alphabet_size)
            throw std::overflow_error("LinkageTree dimensions overflow size_t");
        return n;
    }
public:
    LinkageTree(std::size_t n, std::size_t alphabet_size = 2) :
        n_(validate_dims(n, alphabet_size)), alphabet_(alphabet_size),
        max_subsets_(n_ > 1 ? (2 * n_ - 2) : 1),
        // Exact worst-case skewed caterpillar tree sum (excluding full root) is n*(n+1)/2 - 1.
        subsets_(n_ * (n_ + 1) / 2 + 1),
        sub_start_(max_subsets_ + 2, 0),
        order_(max_subsets_),
        sim_((2 * n_) * (2 * n_), 0.0),
        active_(2 * n_),
        cluster_sz_(2 * n_, 0),
        chain_(2 * n_),
        backup_(n_),
        freq1_(n_ * alphabet_, 0),
        freq2_(alphabet_ * alphabet_, 0) {}

    std::size_t alphabet_size() const noexcept { return alphabet_; }
    std::size_t subset_count() const noexcept { return num_subsets_; }
    View<const int> subset(std::size_t idx) const noexcept {
        return {subsets_.data() + sub_start_[idx], sub_start_[idx + 1] - sub_start_[idx]};
    }

    // Rebuild the linkage tree from a flat population buffer [pop_count * n_]; zero heap allocation.
    void rebuild(const int* pop, std::size_t pop_count, Random& rng) {
        if (pop_count > 0 && !pop) throw std::invalid_argument("LinkageTree::rebuild requires non-null pop");
        if (pop_count > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("LinkageTree::rebuild pop_count overflows uint32");
        const std::size_t K = alphabet_;
        std::fill(freq1_.begin(), freq1_.end(), 0);
        for (std::size_t p = 0; p < pop_count; ++p) {
            const int* row = pop + p * n_;
            for (std::size_t i = 0; i < n_; ++i) {
                if (row[i] < 0 || static_cast<std::size_t>(row[i]) >= K)
                    throw std::out_of_range("LinkageTree allele out of [0, alphabet)");
                ++freq1_[i * K + static_cast<std::size_t>(row[i])];
            }
        }
        num_subsets_ = 0;
        sub_start_[0] = 0;
        if (n_ == 1) {
            subsets_[0] = 0;
            sub_start_[1] = 1;
            num_subsets_ = 1;
            return;
        }
        const std::size_t stride = 2 * n_;

        const double inv_p = 1.0 / double(std::max<std::size_t>(1, pop_count));
        for (std::size_t i = 0; i < n_; ++i) {
            sim_[i * stride + i] = 0.0;
            for (std::size_t j = i + 1; j < n_; ++j) {
                std::fill(freq2_.begin(), freq2_.end(), 0);
                for (std::size_t p = 0; p < pop_count; ++p) {
                    const int* row = pop + p * n_;
                    const std::size_t vi = static_cast<std::size_t>(row[i]);
                    const std::size_t vj = static_cast<std::size_t>(row[j]);
                    ++freq2_[vi * K + vj];
                }
                double mi = 0.0;
                for (std::size_t a = 0; a < K; ++a) {
                    const std::uint32_t ca = freq1_[i * K + a];
                    if (!ca) continue;
                    const double pa = double(ca) * inv_p;
                    for (std::size_t b = 0; b < K; ++b) {
                        const std::uint32_t cab = freq2_[a * K + b];
                        if (!cab) continue;
                        const double pb = double(freq1_[j * K + b]) * inv_p;
                        const double pab = double(cab) * inv_p;
                        mi += pab * std::log(pab / (pa * pb));
                    }
                }
                // Tiny deterministic jitter breaks exact ties uniformly without allocations.
                const double jitter = 1e-12 * rng.unit();
                sim_[i * stride + j] = sim_[j * stride + i] = std::max(0.0, mi) + jitter;
            }
        }

        // Leaf subsets 0 .. n_-1
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < n_; ++i) {
            subsets_[cursor++] = int(i);
            sub_start_[i + 1] = cursor;
            active_[i] = i;
            cluster_sz_[i] = 1;
        }
        std::size_t n_active = n_;
        std::size_t next_id = n_;
        std::size_t chain_len = 0;

        // Nearest-Neighbor Chain UPGMA in O(n^2); stop before emitting the full-genome root (size == n_).
        while (n_active > 1) {
            if (chain_len == 0) {
                chain_[chain_len++] = active_[rng.index(n_active)];
            }
            const std::size_t top = chain_[chain_len - 1];
            const std::size_t prev = (chain_len >= 2) ? chain_[chain_len - 2] : stride;

            std::size_t best_nb = active_[0];
            double best_s = -1.0;
            for (std::size_t idx = 0; idx < n_active; ++idx) {
                const std::size_t c = active_[idx];
                if (c == top) continue;
                const double s = sim_[top * stride + c];
                if (s > best_s || (s == best_s && (c == prev || (best_nb != prev && c < best_nb)))) {
                    best_s = s;
                    best_nb = c;
                }
            }

            if (best_nb == prev) {
                // Reciprocal nearest neighbors found: merge (prev, top).
                chain_len -= 2;
                const std::size_t c1 = prev, c2 = top;
                const std::size_t sz1 = cluster_sz_[c1], sz2 = cluster_sz_[c2];
                const std::size_t merged_sz = sz1 + sz2;

                // Remove c1 and c2 from active_.
                std::size_t w = 0;
                for (std::size_t idx = 0; idx < n_active; ++idx)
                    if (active_[idx] != c1 && active_[idx] != c2) active_[w++] = active_[idx];
                n_active = w;

                if (merged_sz == n_) break; // Omit trivial all-variables root mask

                const std::size_t mid = next_id++;
                for (std::size_t p = sub_start_[c1]; p < sub_start_[c1 + 1]; ++p) subsets_[cursor++] = subsets_[p];
                for (std::size_t p = sub_start_[c2]; p < sub_start_[c2 + 1]; ++p) subsets_[cursor++] = subsets_[p];
                sub_start_[mid + 1] = cursor;
                cluster_sz_[mid] = merged_sz;

                sim_[mid * stride + mid] = 0.0;
                for (std::size_t idx = 0; idx < n_active; ++idx) {
                    const std::size_t o = active_[idx];
                    const double s1 = sim_[c1 * stride + o], s2 = sim_[c2 * stride + o];
                    // Clamp average to max(s1, s2) to preserve exact IEEE 754 Bruynooghe reducibility.
                    const double s = std::min(std::max(s1, s2),
                        (double(sz1) * s1 + double(sz2) * s2) / double(merged_sz));
                    sim_[mid * stride + o] = sim_[o * stride + mid] = s;
                }
                active_[n_active++] = mid;
            } else {
                chain_[chain_len++] = best_nb;
            }
        }
        num_subsets_ = next_id;
    }

    // Gene-pool Optimal Mixing (GOM) + Forced Improvement (FI) on target genome x; zero heap allocation.
    // Returns true iff score strictly improved.
    template<Objective Direction = Objective::minimize, class EvalFn>
    bool optimal_mixing(Genes x, double& score, const int* pop, std::size_t pop_count,
                        ConstGenes elite, double elite_score, int* backup,
                        EvalFn&& eval_fn, Random& rng, Budget& budget) {
        if (!num_subsets_ || !pop_count || !pop || x.size != n_ || elite.size != n_ || budget.stopped()) return false;
        int* bkp = backup ? backup : backup_.data();
        auto better_or_eq = [](double a, double b) noexcept {
            if constexpr (Direction == Objective::minimize) return a <= b;
            else return a >= b;
        };
        auto strictly_better = [](double a, double b) noexcept {
            if constexpr (Direction == Objective::minimize) return a < b;
            else return a > b;
        };
        struct MaskRollback {
            Genes& x;
            View<const int> mask;
            const int* bkp;
            bool active = true;
            ~MaskRollback() {
                if (active) {
                    for (std::size_t k = 0; k < mask.size; ++k) x[mask[k]] = bkp[k];
                }
            }
        };

        std::iota(order_.begin(), order_.begin() + num_subsets_, 0);
        rng.shuffle(order_.data(), num_subsets_);
        bool improved = false;

        for (std::size_t step = 0; step < num_subsets_; ++step) {
            const auto mask = subset(order_[step]);
            const int* donor = pop + rng.index(pop_count) * n_;
            bool diff = false;
            for (std::size_t k = 0; k < mask.size; ++k) {
                const int idx = mask[k];
                bkp[k] = x[idx];
                if (x[idx] != donor[idx]) { x[idx] = donor[idx]; diff = true; }
            }
            if (!diff) continue;
            MaskRollback guard{x, mask, bkp, true};
            if (!budget.tick()) break;
            const double cand_score = eval_fn(readonly(x));
            if (!std::isfinite(cand_score)) throw std::domain_error("nonfinite LinkageTree fitness");
            if (better_or_eq(cand_score, score)) {
                if (strictly_better(cand_score, score)) improved = true;
                score = cand_score;
                guard.active = false;
            }
        }

        // Forced Improvement (FI) phase towards global elite if GOM produced no strict gain.
        // Standard GOMEA fallback (Thierens & Bosman 2011): if all proper FOS masks fail to strictly improve x
        // while elite is strictly better, replace x with elite directly (escapes deceptive traps larger than any mask).
        if (!improved && !budget.stopped() && strictly_better(elite_score, score)) {
            rng.shuffle(order_.data(), num_subsets_);
            bool fi_completed = true;
            for (std::size_t step = 0; step < num_subsets_; ++step) {
                const auto mask = subset(order_[step]);
                bool diff = false;
                for (std::size_t k = 0; k < mask.size; ++k) {
                    const int idx = mask[k];
                    bkp[k] = x[idx];
                    if (x[idx] != elite[idx]) { x[idx] = elite[idx]; diff = true; }
                }
                if (!diff) continue;
                MaskRollback guard{x, mask, bkp, true};
                if (!budget.tick()) {
                    fi_completed = false;
                    break;
                }
                const double cand_score = eval_fn(readonly(x));
                if (!std::isfinite(cand_score)) throw std::domain_error("nonfinite LinkageTree fitness");
                if (strictly_better(cand_score, score)) {
                    score = cand_score;
                    improved = true;
                    guard.active = false;
                    break;
                }
            }
            if (!improved && fi_completed && strictly_better(elite_score, score)) {
                copy(elite, x);
                score = elite_score;
                improved = true;
            }
        }
        return improved;
    }

    template<Objective Direction = Objective::minimize, class EvalFn>
    bool optimal_mixing(Genes x, double& score, const int* pop, std::size_t pop_count,
                        ConstGenes elite, double elite_score,
                        EvalFn&& eval_fn, Random& rng, Budget& budget) {
        return optimal_mixing<Direction>(x, score, pop, pop_count, elite, elite_score, backup_.data(),
                                         std::forward<EvalFn>(eval_fn), rng, budget);
    }
};

} // namespace ga
