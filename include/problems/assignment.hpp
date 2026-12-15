#pragma once
#include "ga/core.hpp"

namespace problems {
// Exactly ht_individus.py on valid genes: sum of per-column maxima, clamped at zero.
// Stateless const Problem using per-engine Workspace; intentionally omits improve() so Engine's pure-GA path stays tested.
class Assignment {
    int rows_, columns_;
    std::vector<int> values_;
public:
    struct Workspace {
        std::vector<std::int64_t> maxima;
        explicit Workspace(int cols) : maxima(cols) {}
    };
private:
    Workspace default_ws_;
    static int validate_dims(int rows, int cols, std::size_t sz) {
        if (rows < 1 || cols < 1 || sz != std::size_t(rows) * std::size_t(cols))
            throw std::invalid_argument("assignment dimensions");
        return cols;
    }
public:
    Assignment(int rows, int columns, std::vector<int> values) :
        rows_(rows), columns_(validate_dims(rows, columns, values.size())),
        values_(std::move(values)), default_ws_(columns_) {}
    Workspace make_workspace() const { return Workspace(columns_); }
    std::size_t size() const noexcept { return rows_; }
    int rows() const noexcept { return rows_; }
    int columns() const noexcept { return columns_; }

    void initialize(ga::Genes x, Workspace&, ga::Random& rng, std::size_t) const {
        for (int i = 0; i < rows_; ++i) x[i] = i % columns_;
        rng.shuffle(x.data, x.size);
    }
    void initialize(ga::Genes x, ga::Random& rng, std::size_t ord) { initialize(x, default_ws_, rng, ord); }

    double evaluate(ga::ConstGenes x, Workspace& ws) const {
        if (x.size != std::size_t(rows_)) throw std::invalid_argument("assignment genome length");
        std::fill(ws.maxima.begin(), ws.maxima.end(), std::numeric_limits<std::int64_t>::lowest());
        for (int i = 0; i < rows_; ++i) {
            assert_gene(x[i]);
            const auto v = std::int64_t(values_[std::size_t(i) * columns_ + x[i]]);
            if (v > ws.maxima[x[i]]) ws.maxima[x[i]] = v;
        }
        double score = 0.0;
        for (auto m : ws.maxima) if (m != std::numeric_limits<std::int64_t>::lowest()) score += double(m);
        return std::max(0.0, score);
    }
    double evaluate(ga::ConstGenes x) { return evaluate(x, default_ws_); }

    std::uint64_t hash(ga::ConstGenes x) const noexcept {
        std::uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
        for (std::size_t i = 0; i < x.size; ++i)
            h ^= ga::mix64((static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint32_t>(x[i]));
        return h ? h : 1;
    }

    void assert_gene(int j) const {
        if (j < 0 || j >= columns_) throw std::invalid_argument("invalid assignment gene");
    }
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, Workspace&, ga::Random& rng, ga::Budget&) const {
        for (int i = 0; i < rows_; ++i) out[i] = (rng.next() & 1) ? a[i] : b[i];
    }
    void crossover(ga::ConstGenes a, ga::ConstGenes b, ga::Genes out, ga::Random& rng, ga::Budget& bgt) {
        crossover(a, b, out, default_ws_, rng, bgt);
    }
    void mutate(ga::Genes x, Workspace&, ga::Random& rng) const {
        for (int i = 0; i < rows_; ++i) if (rng.unit() < 1.0 / rows_) x[i] = int(rng.index(columns_));
        if (rows_ > 1 && rng.unit() < 0.5) std::swap(x[rng.index(rows_)], x[rng.index(rows_)]);
    }
    void mutate(ga::Genes x, ga::Random& rng) { mutate(x, default_ws_, rng); }
};
} // namespace problems
