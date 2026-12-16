#pragma once
#include "ga/real.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace problems {

struct RankingQuery {
    int num_docs = 0;
    std::vector<int> relevance;    // length num_docs, integer grade in 0..15
    std::vector<double> features;  // flat [num_docs * num_features]
};

// Non-Differentiable Learning-to-Rank / Multi-Field Linear Score Calibration (NDCG@k maximization):
// Evaluates discontinuous staircase IR metrics (mean NDCG@k across evaluable queries with IDCG@k > 0)
// without gradient surrogates.
// Contract:
// - Deterministic tie-breaking by document index (smaller index ranks higher on equal linear scores).
// - Queries with IDCG@k == 0 (no relevant documents) are skipped; if every query has IDCG@k == 0,
//   evaluate_ndcg returns 1.0 by convention.
// Compatible with L-SHADE, sep-CMA-ES, BayesOpt, SA-L-SHADE, SA-sep-CMA-ES, and BRKGA-IPR, with zero heap
// allocations inside evaluate()/decode(). Use evaluate_ndcg(..., Scratch&) const for concurrent thread safety.
class RankingCalibration {
    std::size_t f_;
    int top_k_;
    double lo_, hi_;
    int max_docs_ = 0;
    std::vector<int> q_start_, q_len_;
    std::vector<int> rel_;
    std::vector<double> feat_;      // flat [total_docs * f_]
    std::vector<double> idcg_;      // precomputed exact IDCG@k per query
    std::vector<double> log_disc_;  // precomputed 1 / log2(rank + 2) for rank = 0 .. max_docs - 1

public:
    struct Scratch {
        std::vector<double> scores;
        std::vector<double> weights;
        std::vector<int> order;
        Scratch(int max_d, std::size_t f) :
            scores(std::max(1, max_d), 0.0),
            weights(std::max<std::size_t>(1, f), 0.0),
            order(std::max(1, max_d), 0) {}
    };
    using Workspace = Scratch;

private:
    Scratch scratch_;

public:
    RankingCalibration(std::size_t num_features, std::vector<RankingQuery> const& queries,
                       int top_k = 10, double lower_bound = -1.0, double upper_bound = 10.0) :
        f_(num_features), top_k_(top_k), lo_(lower_bound), hi_(upper_bound), scratch_(1, 1) {
        if (f_ < 1 || top_k_ < 1 || queries.empty() || !std::isfinite(lo_) || !std::isfinite(hi_) ||
            !(lo_ < hi_) || !std::isfinite(hi_ - lo_))
            throw std::invalid_argument("RankingCalibration requires features>=1, top_k>=1, queries>=1 and finite lo<hi");

        std::size_t total_docs = 0;
        for (auto const& q : queries) {
            if (q.num_docs < 1 || int(q.relevance.size()) != q.num_docs)
                throw std::invalid_argument("invalid RankingQuery dimensions");
            if (std::size_t(q.num_docs) > std::numeric_limits<std::size_t>::max() / f_ ||
                q.features.size() != std::size_t(q.num_docs) * f_)
                throw std::invalid_argument("invalid RankingQuery feature dimensions");
            if (total_docs > static_cast<std::size_t>(std::numeric_limits<int>::max()) - std::size_t(q.num_docs))
                throw std::overflow_error("RankingCalibration total document count overflow");
            q_start_.push_back(int(total_docs));
            q_len_.push_back(q.num_docs);
            max_docs_ = std::max(max_docs_, q.num_docs);
            for (int r : q.relevance) {
                if (r < 0 || r > 15) throw std::invalid_argument("relevance grade out of range 0..15");
                rel_.push_back(r);
            }
            for (double fv : q.features) {
                if (!std::isfinite(fv)) throw std::invalid_argument("nonfinite RankingQuery feature value");
                feat_.push_back(fv);
            }
            total_docs += std::size_t(q.num_docs);
        }

        log_disc_.resize(std::size_t(max_docs_));
        for (int rank = 0; rank < max_docs_; ++rank) {
            log_disc_[rank] = 1.0 / std::log2(double(rank + 2));
        }

        idcg_.resize(queries.size(), 0.0);
        std::vector<int> sorted_rel;
        for (std::size_t qi = 0; qi < queries.size(); ++qi) {
            const int s = q_start_[qi], l = q_len_[qi];
            sorted_rel.assign(rel_.begin() + s, rel_.begin() + s + l);
            std::sort(sorted_rel.begin(), sorted_rel.end(), std::greater<int>());
            const int lim = std::min(l, top_k_);
            double idcg = 0.0;
            for (int r = 0; r < lim; ++r) {
                if (sorted_rel[r] > 0) idcg += double((1 << sorted_rel[r]) - 1) * log_disc_[r];
            }
            idcg_[qi] = idcg;
        }
        scratch_ = Scratch(max_docs_, f_);
    }

    Scratch make_scratch() const { return Scratch(max_docs_, f_); }
    Workspace make_workspace() const { return make_scratch(); }
    std::size_t size() const noexcept { return f_; }
    std::size_t num_queries() const noexcept { return q_len_.size(); }
    int top_k() const noexcept { return top_k_; }
    double lower(std::size_t) const noexcept { return lo_; }
    double upper(std::size_t) const noexcept { return hi_; }

    void decode_weights(ga::View<const double> keys, ga::View<double> weights_out) const {
        if (keys.size != f_ || weights_out.size != f_)
            throw std::invalid_argument("RankingCalibration::decode_weights dimension mismatch");
        for (std::size_t j = 0; j < f_; ++j) {
            if (!std::isfinite(keys[j])) throw std::domain_error("nonfinite RankingCalibration key");
            weights_out[j] = lo_ + keys[j] * (hi_ - lo_);
        }
    }

    double evaluate_ndcg(ga::View<const double> weights, Scratch& sc) const {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        if (weights.size != f_ || sc.scores.size() < std::size_t(max_docs_) || sc.order.size() < std::size_t(max_docs_))
            throw std::invalid_argument("RankingCalibration::evaluate_ndcg dimension or Scratch mismatch");
        for (std::size_t j = 0; j < f_; ++j) {
            if (!std::isfinite(weights[j])) throw std::domain_error("nonfinite RankingCalibration weight");
        }
        double sum_ndcg = 0.0;
        std::size_t valid_q = 0;
        for (std::size_t qi = 0; qi < q_len_.size(); ++qi) {
            if (idcg_[qi] <= 0.0) continue;
            ++valid_q;
            const int s = q_start_[qi], l = q_len_[qi];
            for (int d = 0; d < l; ++d) {
                const double* fd = feat_.data() + std::size_t(s + d) * f_;
                double dot = 0.0;
                for (std::size_t j = 0; j < f_; ++j) dot += weights[j] * fd[j];
                if (!std::isfinite(dot)) throw std::domain_error("nonfinite RankingCalibration document score");
                sc.scores[d] = dot;
                sc.order[d] = d;
            }
            const int lim = std::min(l, top_k_);
            std::partial_sort(sc.order.begin(), sc.order.begin() + lim, sc.order.begin() + l, [&](int a, int b) {
                return sc.scores[a] == sc.scores[b] ? a < b : sc.scores[a] > sc.scores[b];
            });
            double dcg = 0.0;
            for (int r = 0; r < lim; ++r) {
                const int grade = rel_[s + sc.order[r]];
                if (grade > 0) dcg += double((1 << grade) - 1) * log_disc_[r];
            }
            sum_ndcg += dcg / idcg_[qi];
        }
        return valid_q ? (sum_ndcg / double(valid_q)) : 1.0;
    }

    // Thread-safe Workspace overload
    double evaluate(ga::View<const double> weights, Workspace& ws) const {
        return evaluate_ndcg(weights, ws);
    }

    // Single-threaded convenience ContinuousProblem interface (non-const to avoid hidden mutable data races)
    double evaluate(ga::View<const double> weights) {
        return evaluate_ndcg(weights, scratch_);
    }

    // Thread-safe Workspace BRKGA Decoder overload (used automatically by ga::real::BrkgaProblem)
    double decode(ga::View<const double> keys, Workspace& ws) const {
        if (keys.size != f_ || ws.weights.size() < f_)
            throw std::invalid_argument("RankingCalibration::decode dimension or Workspace mismatch");
        decode_weights(keys, {ws.weights.data(), f_});
        return evaluate_ndcg({ws.weights.data(), f_}, ws);
    }

    // Single-threaded convenience BRKGA Decoder interface
    double decode(ga::View<const double> keys) {
        return decode(keys, scratch_);
    }
};

} // namespace problems
