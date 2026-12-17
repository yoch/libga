#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ga/core.hpp"
#include "ga/real.hpp"

namespace nb = nanobind;

namespace libga_py {

using Arr1dF64 = nb::ndarray<nb::numpy, double, nb::ndim<1>>;
using Arr2dF64 = nb::ndarray<nb::numpy, double, nb::ndim<2>>;
using Arr1dI32 = nb::ndarray<nb::numpy, int, nb::ndim<1>>;

inline std::size_t checked_mul_sz(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(what) + " size overflow");
    }
    return a * b;
}

inline Arr1dF64 make_1d_f64(const double* src, std::size_t n) {
    double* data = n ? new double[n] : nullptr;
    if (n && src) std::memcpy(data, src, n * sizeof(double));
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::size_t shape[1] = {n};
    return Arr1dF64(data, 1, shape, owner);
}

inline Arr2dF64 make_2d_f64(const double* src, std::size_t rows, std::size_t cols) {
    const std::size_t total = checked_mul_sz(rows, cols, "2D float64 array");
    double* data = total ? new double[total] : nullptr;
    if (total && src) std::memcpy(data, src, total * sizeof(double));
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::size_t shape[2] = {rows, cols};
    return Arr2dF64(data, 2, shape, owner);
}

inline Arr1dI32 make_1d_i32(const int* src, std::size_t n) {
    int* data = n ? new int[n] : nullptr;
    if (n && src) std::memcpy(data, src, n * sizeof(int));
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<int*>(p); });
    const std::size_t shape[1] = {n};
    return Arr1dI32(data, 1, shape, owner);
}

// Fail-fast non-blocking exclusivity guard preventing same-instance reentrancy,
// concurrent mutation during GIL-released native execution, and worker self-shutdown deadlocks.
struct ScopedBusyGuard {
    std::atomic<bool>* flag;

    ScopedBusyGuard(std::atomic<bool>& f, const char* msg) : flag(&f) {
        bool expected = false;
        if (!flag->compare_exchange_strong(expected, true, std::memory_order_acquire)) {
            throw std::runtime_error(msg);
        }
    }
    ~ScopedBusyGuard() {
        if (flag) flag->store(false, std::memory_order_release);
    }
    ScopedBusyGuard(const ScopedBusyGuard&) = delete;
    ScopedBusyGuard& operator=(const ScopedBusyGuard&) = delete;
};

struct OptionalBusyGuard {
    std::atomic<bool>* flag = nullptr;

    OptionalBusyGuard() = default;
    OptionalBusyGuard(std::atomic<bool>* f, const char* msg) : flag(f) {
        if (flag) {
            bool expected = false;
            if (!flag->compare_exchange_strong(expected, true, std::memory_order_acquire)) {
                flag = nullptr;
                throw std::runtime_error(msg);
            }
        }
    }
    ~OptionalBusyGuard() {
        if (flag) flag->store(false, std::memory_order_release);
    }
    OptionalBusyGuard(const OptionalBusyGuard&) = delete;
    OptionalBusyGuard& operator=(const OptionalBusyGuard&) = delete;
};

// Python-exposed Budget wrapper with fail-fast concurrent-use protection.
struct PyBudget {
    ga::Budget inner;
    mutable std::atomic<bool> busy{false};

    explicit PyBudget(ga::Budget b) : inner(std::move(b)) {}
};

// Validates dtype kind strictly BEFORE any numeric conversion, normalizes non-native endianness,
// non-element byte strides, and unaligned buffers via np.ascontiguousarray(..., dtype=native).
inline nb::object as_validated_raw_ndarray(nb::handle obj, const char* name, int expected_ndim, bool int_only) {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object raw = np.attr("asarray")(obj);
    const int ndim = nb::cast<int>(raw.attr("ndim"));
    if (ndim != expected_ndim) {
        throw std::invalid_argument(std::string(name) + " must be a " + std::to_string(expected_ndim) + "D array");
    }
    std::string kind = nb::cast<std::string>(raw.attr("dtype").attr("kind"));
    if (int_only) {
        if (kind != "i" && kind != "u") {
            throw std::invalid_argument(std::string(name) + " must contain integer values (not bool/float/object)");
        }
        return raw;
    }
    if (kind != "f" && kind != "i" && kind != "u") {
        throw std::invalid_argument(std::string(name) + " must contain real numeric values (not bool/string/complex/object)");
    }
    return raw;
}

inline std::vector<double> read_1d_f64(nb::handle obj, const char* name, bool require_finite = true) {
    nb::object raw = as_validated_raw_ndarray(obj, name, 1, false);
    nb::module_ np = nb::module_::import_("numpy");
    // Native-endian, aligned, C-contiguous float64 buffer (handles >f8, unaligned/byte-strided views safely).
    nb::object c_arr = np.attr("ascontiguousarray")(raw, nb::arg("dtype") = np.attr("dtype")("=f8"));
    auto arr = nb::cast<nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>>(c_arr);
    const std::size_t n = arr.shape(0);
    const double* ptr = arr.data();
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double v = ptr[i];
        if (require_finite && !std::isfinite(v)) {
            throw std::invalid_argument(std::string(name) + " must contain only finite numbers");
        }
        out[i] = v;
    }
    return out;
}

inline std::vector<double> read_2d_f64(nb::handle obj, const char* name,
                                       std::size_t& rows_out, std::size_t& cols_out,
                                       bool require_finite = true) {
    nb::object raw = as_validated_raw_ndarray(obj, name, 2, false);
    nb::tuple shp = nb::cast<nb::tuple>(raw.attr("shape"));
    rows_out = nb::cast<std::size_t>(shp[0]);
    cols_out = nb::cast<std::size_t>(shp[1]);
    const std::size_t total = checked_mul_sz(rows_out, cols_out, name);
    nb::module_ np = nb::module_::import_("numpy");
    nb::object c_arr = np.attr("ascontiguousarray")(raw, nb::arg("dtype") = np.attr("dtype")("=f8"));
    auto arr = nb::cast<nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>>(c_arr);
    const double* ptr = arr.data();
    std::vector<double> out(total);
    for (std::size_t i = 0; i < total; ++i) {
        const double v = ptr[i];
        if (require_finite && !std::isfinite(v)) {
            throw std::invalid_argument(std::string(name) + " must contain only finite numbers");
        }
        out[i] = v;
    }
    return out;
}

inline std::vector<int> read_i32_from_validated(nb::object raw, const char* name, std::size_t total) {
    nb::module_ np = nb::module_::import_("numpy");
    std::string kind = nb::cast<std::string>(raw.attr("dtype").attr("kind"));
    std::vector<int> out(total);
    if (kind == "u") {
        // Unsigned path: normalize to native uint64 and range-check BEFORE converting to signed int!
        nb::object u_arr = np.attr("ascontiguousarray")(raw, nb::arg("dtype") = np.attr("dtype")("=u8"));
        auto arr = nb::cast<nb::ndarray<const std::uint64_t, nb::c_contig, nb::device::cpu>>(u_arr);
        const std::uint64_t* ptr = arr.data();
        const std::uint64_t max_i = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        for (std::size_t i = 0; i < total; ++i) {
            if (ptr[i] > max_i) {
                throw std::invalid_argument(std::string(name) + " unsigned entry overflows 32-bit signed int");
            }
            out[i] = static_cast<int>(ptr[i]);
        }
        return out;
    }
    nb::object i_arr = np.attr("ascontiguousarray")(raw, nb::arg("dtype") = np.attr("dtype")("=i8"));
    auto arr = nb::cast<nb::ndarray<const std::int64_t, nb::c_contig, nb::device::cpu>>(i_arr);
    const std::int64_t* ptr = arr.data();
    for (std::size_t i = 0; i < total; ++i) {
        const std::int64_t v = ptr[i];
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
            throw std::invalid_argument(std::string(name) + " entry overflows 32-bit signed int");
        }
        out[i] = static_cast<int>(v);
    }
    return out;
}

inline std::vector<int> read_1d_i32(nb::handle obj, const char* name) {
    nb::object raw = as_validated_raw_ndarray(obj, name, 1, true);
    const std::size_t n = nb::cast<std::size_t>(nb::cast<nb::tuple>(raw.attr("shape"))[0]);
    return read_i32_from_validated(std::move(raw), name, n);
}

inline std::vector<int> read_2d_i32(nb::handle obj, const char* name,
                                    std::size_t& rows_out, std::size_t& cols_out) {
    nb::object raw = as_validated_raw_ndarray(obj, name, 2, true);
    nb::tuple shp = nb::cast<nb::tuple>(raw.attr("shape"));
    rows_out = nb::cast<std::size_t>(shp[0]);
    cols_out = nb::cast<std::size_t>(shp[1]);
    const std::size_t total = checked_mul_sz(rows_out, cols_out, name);
    return read_i32_from_validated(std::move(raw), name, total);
}

// Preserves exact 64-bit integer semantics for BOTH Python int and NumPy integer scalars (e.g. np.int64, np.uint64)
// without passing through double (which would lose precision above 2^53). Rejects bool explicitly.
inline bool try_read_exact_int64(nb::handle obj, std::int64_t& out, const char* name) {
    if (PyBool_Check(obj.ptr())) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not bool");
    }
    if (PyLong_Check(obj.ptr())) {
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
        if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            throw std::overflow_error(std::string(name) + " overflows signed 64-bit integer");
        }
        out = static_cast<std::int64_t>(v);
        return true;
    }
    nb::module_ np = nb::module_::import_("numpy");
    if (nb::isinstance(obj, np.attr("bool_"))) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not numpy.bool_");
    }
    if (nb::isinstance(obj, np.attr("integer"))) {
        nb::object py_int = obj.attr("item")();
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(py_int.ptr(), &overflow);
        if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            throw std::overflow_error(std::string(name) + " overflows signed 64-bit integer");
        }
        out = static_cast<std::int64_t>(v);
        return true;
    }
    return false;
}

// Error-preserving, dtype-strict real scalar conversion:
// - Strictly rejects bool, numpy.bool_, complex, numpy.complexfloating, str, bytes, and multi-element arrays.
// - Preserves ANY Python exception raised inside custom __float__() / __index__() (including KeyboardInterrupt!).
inline double read_scalar_f64(nb::handle obj, const char* name) {
    PyObject* ptr = obj.ptr();
    if (PyBool_Check(ptr) || PyComplex_Check(ptr) || PyUnicode_Check(ptr) || PyBytes_Check(ptr)) {
        throw std::invalid_argument(std::string(name) + " must be a real scalar (not bool/complex/str/bytes)");
    }
    if (PyFloat_CheckExact(ptr)) {
        return PyFloat_AS_DOUBLE(ptr);
    }
    if (PyLong_CheckExact(ptr)) {
        const double v = PyLong_AsDouble(ptr);
        if (v == -1.0 && PyErr_Occurred()) throw nb::python_error();
        return v;
    }
    nb::module_ np = nb::module_::import_("numpy");
    if (nb::isinstance(obj, np.attr("generic"))) {
        std::string kind = nb::cast<std::string>(obj.attr("dtype").attr("kind"));
        if (kind != "f" && kind != "i" && kind != "u") {
            throw std::invalid_argument(std::string(name) + " must be a real numeric scalar (not numpy.bool_/complex/str)");
        }
        PyObject* fobj = PyNumber_Float(ptr);
        if (!fobj) throw nb::python_error();
        const double v = PyFloat_AS_DOUBLE(fobj);
        Py_DECREF(fobj);
        return v;
    }
    if (nb::isinstance(obj, np.attr("ndarray"))) {
        if (nb::cast<int>(obj.attr("ndim")) != 0) {
            throw std::invalid_argument(std::string(name) + " must be a 0D real scalar, not an array");
        }
        std::string kind = nb::cast<std::string>(obj.attr("dtype").attr("kind"));
        if (kind != "f" && kind != "i" && kind != "u") {
            throw std::invalid_argument(std::string(name) + " must be a real numeric scalar");
        }
        return read_scalar_f64(obj.attr("item")(), name);
    }
    // Custom Python objects implementing __float__ / __index__: preserve exact exception (including KeyboardInterrupt)!
    if (PyObject_HasAttrString(ptr, "__float__") || PyObject_HasAttrString(ptr, "__index__")) {
        PyObject* fobj = PyNumber_Float(ptr);
        if (!fobj) throw nb::python_error();
        const double v = PyFloat_AS_DOUBLE(fobj);
        Py_DECREF(fobj);
        return v;
    }
    throw std::invalid_argument(std::string(name) + " must be a real scalar");
}

inline std::pair<std::vector<double>, std::vector<double>>
read_bounds(nb::handle lower_obj, nb::handle upper_obj) {
    std::vector<double> lo = read_1d_f64(lower_obj, "lower", true);
    std::vector<double> hi = read_1d_f64(upper_obj, "upper", true);
    if (lo.empty()) throw std::invalid_argument("bounds must have dimension >= 1");
    if (lo.size() != hi.size()) throw std::invalid_argument("lower and upper bounds must have the same length");
    for (std::size_t i = 0; i < lo.size(); ++i) {
        if (lo[i] > hi[i]) {
            throw std::invalid_argument("lower bound exceeds upper bound at dimension " + std::to_string(i));
        }
    }
    return {std::move(lo), std::move(hi)};
}

// Plain C++ exception carried across GIL-released C++ frames and BatchWorkerPool threads
// without touching any Python reference counts outside the GIL.
struct PyCallbackAbort : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Thread-safe & GIL-safe bridge for capturing the first Python exception raised inside a C++
// callback (including from multiple BatchWorkerPool worker threads) and re-raising it cleanly
// once the outer Python binding frame has re-acquired the GIL.
// Never destroys an nb::python_error while holding `mu` (avoiding finalizer-triggered mutex reentrancy).
struct PyCallbackBridge {
    mutable std::mutex mu;
    mutable std::optional<nb::python_error> first_error;

    void clear_under_gil() const noexcept {
        std::optional<nb::python_error> discarded;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (first_error.has_value()) {
                discarded.emplace(std::move(*first_error));
                first_error.reset();
            }
        }
        // `discarded` is destroyed here AFTER unlocking `mu`, while GIL is held.
    }

    void capture_under_gil(nb::python_error&& err) const {
        std::optional<nb::python_error> discarded;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (!first_error.has_value()) {
                first_error.emplace(std::move(err));
            } else {
                discarded.emplace(std::move(err));
            }
        }
        // Any secondary `nb::python_error` is destroyed AFTER unlocking `mu`, while GIL is held.
    }

    void rethrow_if_error_under_gil() const {
        std::optional<nb::python_error> err;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (first_error.has_value()) {
                err.emplace(std::move(*first_error));
                first_error.reset();
            }
        }
        if (err.has_value()) {
            err->restore();
            throw nb::python_error();
        }
    }
};

// Runs `fn()` with GIL released, guarantees every captured nb::python_error is restored/destroyed
// strictly while holding the GIL (and outside bridge.mu), and preserves pure C++ exceptions cleanly.
template<class Fn>
inline void run_with_gil_release(const PyCallbackBridge& bridge, Fn&& fn) {
    bridge.clear_under_gil();
    std::exception_ptr cpp_exc;
    {
        nb::gil_scoped_release release;
        try {
            fn();
        } catch (const PyCallbackAbort&) {
            // Captured inside bridge.first_error under GIL.
        } catch (...) {
            cpp_exc = std::current_exception();
        }
    }
    // GIL is held again here.
    bridge.rethrow_if_error_under_gil();
    if (cpp_exc) std::rethrow_exception(cpp_exc);
}

struct PyContinuousProblem {
    nb::object func; // May be None for pure Ask/Tell BatchBayesOpt
    std::vector<double> lo;
    std::vector<double> hi;
    mutable PyCallbackBridge bridge;

    PyContinuousProblem(nb::object f, std::vector<double> lower, std::vector<double> upper) :
        func(std::move(f)), lo(std::move(lower)), hi(std::move(upper)) {
        if (!func.is_none() && !PyCallable_Check(func.ptr())) {
            throw std::invalid_argument("objective must be callable or None");
        }
    }

    std::size_t size() const noexcept { return lo.size(); }
    double lower(std::size_t d) const noexcept { return lo[d]; }
    double upper(std::size_t d) const noexcept { return hi[d]; }

    double evaluate(ga::View<const double> x) const {
        nb::gil_scoped_acquire gil;
        if (func.is_none()) {
            throw std::logic_error("objective callable is None (Ask/Tell-only or cleared instance)");
        }
        if (PyErr_CheckSignals() != 0) {
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python signal interrupt");
        }
        try {
            Arr1dF64 x_arr = make_1d_f64(x.data, x.size);
            nb::object res = func(x_arr);
            return read_scalar_f64(res, "objective return value");
        } catch (nb::python_error& e) {
            bridge.capture_under_gil(std::move(e));
            throw PyCallbackAbort("Python callback exception");
        } catch (const std::invalid_argument& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python callback value error");
        }
    }
};

struct PyConstrainedProblem {
    nb::object func;
    std::vector<double> lo;
    std::vector<double> hi;
    std::size_t n_cons;
    mutable PyCallbackBridge bridge;

    PyConstrainedProblem(nb::object f, std::vector<double> lower, std::vector<double> upper, std::size_t num_constraints) :
        func(std::move(f)), lo(std::move(lower)), hi(std::move(upper)), n_cons(num_constraints) {
        if (!PyCallable_Check(func.ptr())) {
            throw std::invalid_argument("constrained objective must be callable");
        }
        if (n_cons == 0) {
            throw std::invalid_argument("num_constraints must be >= 1");
        }
    }

    std::size_t size() const noexcept { return lo.size(); }
    std::size_t num_constraints() const noexcept { return n_cons; }
    double lower(std::size_t d) const noexcept { return lo[d]; }
    double upper(std::size_t d) const noexcept { return hi[d]; }

    double evaluate_constrained(ga::View<const double> x, ga::View<double> g_out) const {
        nb::gil_scoped_acquire gil;
        if (func.is_none()) {
            throw std::logic_error("constrained objective callable was cleared");
        }
        if (PyErr_CheckSignals() != 0) {
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python signal interrupt");
        }
        try {
            Arr1dF64 x_arr = make_1d_f64(x.data, x.size);
            nb::object res = func(x_arr);
            nb::sequence seq;
            if (!nb::try_cast<nb::sequence>(res, seq) || nb::isinstance<nb::str>(res) ||
                nb::isinstance<nb::bytes>(res) || nb::len(seq) != 2) {
                throw std::invalid_argument("constrained objective must return a 2-tuple (score, constraints)");
            }
            const double obj = read_scalar_f64(seq[0], "constrained objective score");
            std::vector<double> g = read_1d_f64(seq[1], "constraints", false);
            if (g.size() != n_cons || g_out.size != n_cons) {
                throw std::invalid_argument("constraints length (" + std::to_string(g.size()) +
                                            ") does not match num_constraints (" + std::to_string(n_cons) + ")");
            }
            for (std::size_t k = 0; k < n_cons; ++k) g_out[k] = g[k];
            return obj;
        } catch (nb::python_error& e) {
            bridge.capture_under_gil(std::move(e));
            throw PyCallbackAbort("Python callback exception");
        } catch (const std::invalid_argument& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python callback value error");
        }
    }
};

struct PyMultiObjProblem {
    using Gene = double;

    nb::object func;
    std::vector<double> lo;
    std::vector<double> hi;
    std::size_t n_obj;
    mutable PyCallbackBridge bridge;

    PyMultiObjProblem(nb::object f, std::vector<double> lower, std::vector<double> upper, std::size_t num_objectives) :
        func(std::move(f)), lo(std::move(lower)), hi(std::move(upper)), n_obj(num_objectives) {
        if (!PyCallable_Check(func.ptr())) {
            throw std::invalid_argument("multi-objective function must be callable");
        }
        if (n_obj < 2) {
            throw std::invalid_argument("num_objectives must be >= 2");
        }
    }

    std::size_t size() const noexcept { return lo.size(); }
    std::size_t num_objectives() const noexcept { return n_obj; }
    double lower(std::size_t d) const noexcept { return lo[d]; }
    double upper(std::size_t d) const noexcept { return hi[d]; }

    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const noexcept {
        for (std::size_t i = 0; i < x.size; ++i) {
            x[i] = ga::real::safe_lerp(lo[i], hi[i], rng.unit());
        }
    }

    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const noexcept {
        for (std::size_t i = 0; i < out.size; ++i) {
            ga::real::sbx_crossover({a.data + i, 1}, {b.data + i, 1}, {out.data + i, 1},
                                    lo[i], hi[i], 15.0, rng);
        }
    }

    void mutate(ga::View<double> x, ga::Random& rng) const noexcept {
        const double prob = 1.0 / double(std::max<std::size_t>(1, x.size));
        for (std::size_t i = 0; i < x.size; ++i) {
            ga::real::polynomial_mutation({x.data + i, 1}, lo[i], hi[i], prob, 20.0, rng);
        }
    }

    void evaluate_multi(ga::View<const double> x, ga::View<double> objs_out) const {
        nb::gil_scoped_acquire gil;
        if (func.is_none()) {
            throw std::logic_error("multi-objective callable was cleared");
        }
        if (PyErr_CheckSignals() != 0) {
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python signal interrupt");
        }
        try {
            Arr1dF64 x_arr = make_1d_f64(x.data, x.size);
            nb::object res = func(x_arr);
            std::vector<double> objs = read_1d_f64(res, "objectives", false);
            if (objs.size() != n_obj || objs_out.size != n_obj) {
                throw std::invalid_argument("objectives length (" + std::to_string(objs.size()) +
                                            ") does not match num_objectives (" + std::to_string(n_obj) + ")");
            }
            for (std::size_t j = 0; j < n_obj; ++j) objs_out[j] = objs[j];
        } catch (nb::python_error& e) {
            bridge.capture_under_gil(std::move(e));
            throw PyCallbackAbort("Python callback exception");
        } catch (const std::invalid_argument& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python callback value error");
        }
    }
};

struct PyQDProblem {
    using Gene = double;

    nb::object func;
    std::vector<double> lo;
    std::vector<double> hi;
    std::size_t desc_dim;
    mutable PyCallbackBridge bridge;

    PyQDProblem(nb::object f, std::vector<double> lower, std::vector<double> upper, std::size_t descriptor_dim) :
        func(std::move(f)), lo(std::move(lower)), hi(std::move(upper)), desc_dim(descriptor_dim) {
        if (!PyCallable_Check(func.ptr())) {
            throw std::invalid_argument("MAP-Elites objective must be callable");
        }
        if (desc_dim == 0) {
            throw std::invalid_argument("descriptor_dim must be >= 1");
        }
    }

    std::size_t size() const noexcept { return lo.size(); }
    std::size_t descriptor_dim() const noexcept { return desc_dim; }
    double lower(std::size_t d) const noexcept { return lo[d]; }
    double upper(std::size_t d) const noexcept { return hi[d]; }

    void initialize(ga::View<double> x, ga::Random& rng, std::size_t) const noexcept {
        for (std::size_t i = 0; i < x.size; ++i) {
            x[i] = ga::real::safe_lerp(lo[i], hi[i], rng.unit());
        }
    }

    void crossover(ga::View<const double> a, ga::View<const double> b, ga::View<double> out,
                   ga::Random& rng, ga::Budget&) const noexcept {
        for (std::size_t i = 0; i < out.size; ++i) {
            ga::real::sbx_crossover({a.data + i, 1}, {b.data + i, 1}, {out.data + i, 1},
                                    lo[i], hi[i], 10.0, rng);
        }
    }

    void mutate(ga::View<double> x, ga::Random& rng) const noexcept {
        const double prob = std::max(0.25, 1.0 / double(std::max<std::size_t>(1, x.size)));
        for (std::size_t i = 0; i < x.size; ++i) {
            ga::real::polynomial_mutation({x.data + i, 1}, lo[i], hi[i], prob, 15.0, rng);
        }
    }

    double evaluate(ga::View<const double> x, ga::View<double> desc_out) const {
        nb::gil_scoped_acquire gil;
        if (func.is_none()) {
            throw std::logic_error("MAP-Elites callable was cleared");
        }
        if (PyErr_CheckSignals() != 0) {
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python signal interrupt");
        }
        try {
            Arr1dF64 x_arr = make_1d_f64(x.data, x.size);
            nb::object res = func(x_arr);
            nb::sequence seq;
            if (!nb::try_cast<nb::sequence>(res, seq) || nb::isinstance<nb::str>(res) ||
                nb::isinstance<nb::bytes>(res) || nb::len(seq) != 2) {
                throw std::invalid_argument("MAP-Elites objective must return a 2-tuple (fitness, descriptor)");
            }
            const double score = read_scalar_f64(seq[0], "MAP-Elites fitness");
            std::vector<double> d = read_1d_f64(seq[1], "MAP-Elites descriptor", false);
            if (d.size() != desc_dim || desc_out.size != desc_dim) {
                throw std::invalid_argument("descriptor length (" + std::to_string(d.size()) +
                                            ") does not match descriptor_dim (" + std::to_string(desc_dim) + ")");
            }
            for (std::size_t k = 0; k < desc_dim; ++k) desc_out[k] = d[k];
            return score;
        } catch (nb::python_error& e) {
            bridge.capture_under_gil(std::move(e));
            throw PyCallbackAbort("Python callback exception");
        } catch (const std::invalid_argument& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
            bridge.capture_under_gil(nb::python_error());
            throw PyCallbackAbort("Python callback value error");
        }
    }
};

void bind_core(nb::module_& m);
void bind_continuous(nb::module_& m);
void bind_combinatorial(nb::module_& m);

} // namespace libga_py
