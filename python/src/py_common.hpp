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

// Cached per-call NumPy type handles avoiding repeated attribute lookups during recursive sequence checks.
struct NpTypeHandles {
    nb::module_ np;
    nb::object ndarray;
    nb::object generic;
    nb::object bool_;
    nb::object integer;
    nb::object floating;
    nb::object complexfloating;

    explicit NpTypeHandles(nb::module_ m) :
        np(std::move(m)),
        ndarray(np.attr("ndarray")),
        generic(np.attr("generic")),
        bool_(np.attr("bool_")),
        integer(np.attr("integer")),
        floating(np.attr("floating")),
        complexfloating(np.attr("complexfloating")) {}
};

inline void check_dtype_kind(const std::string& kind, const char* name, bool int_only) {
    if (int_only) {
        if (kind != "i" && kind != "u") {
            throw std::invalid_argument(std::string(name) + " must contain integer values (not bool/float/object)");
        }
        return;
    }
    if (kind != "f" && kind != "i" && kind != "u") {
        throw std::invalid_argument(std::string(name) + " must contain real numeric values (not bool/string/complex/object)");
    }
}

// Contract (R1-A04): strict pre-coercion element validation on Python sequences before np.asarray().
// Rejects `bool` / `numpy.bool_`, `complex`, `str` / `bytes`, and (when `int_only`) `float` / `numpy.floating`
// even inside heterogeneous sequences such as `[1, True]` or `[[0.0, 0.0], [1.0, False]]` where `np.asarray()`
// would otherwise coerce booleans silently to integers/floats. Homogeneous `np.ndarray` inputs take an O(1) fast path.
inline void validate_initial_elements(nb::handle cur, const NpTypeHandles& npt, const char* name,
                                      int expected_ndim, bool int_only, int depth = 0) {
    PyObject* p = cur.ptr();
    if (PyBool_Check(p) || nb::isinstance(cur, npt.bool_)) {
        throw std::invalid_argument(std::string(name) + " must not contain boolean values");
    }
    if (PyUnicode_Check(p) || PyBytes_Check(p) || PyByteArray_Check(p)) {
        throw std::invalid_argument(std::string(name) + " must contain numeric values (not str/bytes)");
    }
    if (PyComplex_Check(p) || nb::isinstance(cur, npt.complexfloating)) {
        throw std::invalid_argument(std::string(name) + " must contain real numeric values (not complex)");
    }
    if (int_only && (PyFloat_Check(p) || nb::isinstance(cur, npt.floating))) {
        throw std::invalid_argument(std::string(name) + " must contain integer values (not float)");
    }
    if (nb::isinstance(cur, npt.ndarray)) {
        const std::string kind = nb::cast<std::string>(cur.attr("dtype").attr("kind"));
        check_dtype_kind(kind, name, int_only);
        return;
    }
    if (nb::isinstance(cur, npt.generic)) {
        const std::string kind = nb::cast<std::string>(cur.attr("dtype").attr("kind"));
        check_dtype_kind(kind, name, int_only);
        return;
    }
    if (PyLong_Check(p) || PyFloat_Check(p)) {
        return;
    }
    if (PyList_Check(p) || PyTuple_Check(p)) {
        if (depth >= expected_ndim) {
            throw std::invalid_argument(std::string(name) + " must be a " + std::to_string(expected_ndim) + "D array");
        }
        const Py_ssize_t len = PySequence_Fast_GET_SIZE(p);
        PyObject** items = PySequence_Fast_ITEMS(p);
        for (Py_ssize_t i = 0; i < len; ++i) {
            validate_initial_elements(items[i], npt, name, expected_ndim, int_only, depth + 1);
        }
        return;
    }
    // Generic non-buffer, non-__array__ Python sequences (e.g., collections.UserList)
    if (!PyMemoryView_Check(p) && !PyObject_CheckBuffer(p) &&
        !PyObject_HasAttrString(p, "__array__") && !PyObject_HasAttrString(p, "__dlpack__") &&
        PySequence_Check(p)) {
        if (depth >= expected_ndim) {
            throw std::invalid_argument(std::string(name) + " must be a " + std::to_string(expected_ndim) + "D array");
        }
        const Py_ssize_t len = PySequence_Size(p);
        if (len < 0) {
            throw nb::python_error();
        }
        for (Py_ssize_t i = 0; i < len; ++i) {
            nb::object item = nb::steal(PySequence_GetItem(p, i));
            if (!item.is_valid()) {
                throw nb::python_error();
            }
            validate_initial_elements(item, npt, name, expected_ndim, int_only, depth + 1);
        }
    }
}

// Validates initial sequence elements (R1-A04) AND resulting ndarray shape + dtype kind strictly BEFORE numeric reads.
inline nb::object as_validated_raw_ndarray(nb::handle obj, const NpTypeHandles& npt,
                                           const char* name, int expected_ndim, bool int_only) {
    validate_initial_elements(obj, npt, name, expected_ndim, int_only, 0);
    nb::object raw = npt.np.attr("asarray")(obj);
    const int ndim = nb::cast<int>(raw.attr("ndim"));
    if (ndim != expected_ndim) {
        throw std::invalid_argument(std::string(name) + " must be a " + std::to_string(expected_ndim) + "D array");
    }
    const std::string kind = nb::cast<std::string>(raw.attr("dtype").attr("kind"));
    check_dtype_kind(kind, name, int_only);
    return raw;
}

// Guarantees BOTH C-contiguity AND native hardware alignment via `np.require(..., requirements=("C", "A"))`,
// then copies from an untyped `const void*` DLPack buffer via `std::memcpy` into an aligned `std::vector<T>` (R1-A01).
// Never forms or dereferences a potentially misaligned typed `const T*` pointer in C++17 (100% UBSan-clean).
template<class T>
inline std::vector<T> copy_aligned_contiguous_buffer(const NpTypeHandles& npt, nb::handle raw,
                                                     const char* dtype_code, std::size_t expected_total,
                                                     const char* name) {
    nb::object req = npt.np.attr("require")(
        raw,
        nb::arg("dtype") = npt.np.attr("dtype")(dtype_code),
        nb::arg("requirements") = nb::make_tuple("C", "A")
    );
    nb::object flags = req.attr("flags");
    if (!nb::cast<bool>(flags["C_CONTIGUOUS"]) || !nb::cast<bool>(flags["ALIGNED"])) {
        throw std::invalid_argument(std::string(name) + " failed C_CONTIGUOUS + ALIGNED normalization");
    }
    auto view = nb::cast<nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>>(req);
    if (view.size() != expected_total || view.itemsize() != sizeof(T)) {
        throw std::invalid_argument(std::string(name) + " buffer size/itemsize mismatch during normalization");
    }
    std::vector<T> out(expected_total);
    if (expected_total > 0) {
        const void* src_ptr = view.data();
        if (src_ptr == nullptr) {
            throw std::invalid_argument(std::string(name) + " has null buffer pointer");
        }
        std::memcpy(out.data(), src_ptr, expected_total * sizeof(T));
    }
    return out;
}

inline std::vector<double> read_1d_f64(nb::handle obj, const char* name, bool require_finite = true) {
    NpTypeHandles npt(nb::module_::import_("numpy"));
    nb::object raw = as_validated_raw_ndarray(obj, npt, name, 1, false);
    const std::size_t n = nb::cast<std::size_t>(nb::cast<nb::tuple>(raw.attr("shape"))[0]);
    std::vector<double> out = copy_aligned_contiguous_buffer<double>(npt, raw, "=f8", n, name);
    if (require_finite) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(out[i])) {
                throw std::invalid_argument(std::string(name) + " must contain only finite numbers");
            }
        }
    }
    return out;
}

inline std::vector<double> read_2d_f64(nb::handle obj, const char* name,
                                       std::size_t& rows_out, std::size_t& cols_out,
                                       bool require_finite = true) {
    NpTypeHandles npt(nb::module_::import_("numpy"));
    nb::object raw = as_validated_raw_ndarray(obj, npt, name, 2, false);
    nb::tuple shp = nb::cast<nb::tuple>(raw.attr("shape"));
    rows_out = nb::cast<std::size_t>(shp[0]);
    cols_out = nb::cast<std::size_t>(shp[1]);
    const std::size_t total = checked_mul_sz(rows_out, cols_out, name);
    std::vector<double> out = copy_aligned_contiguous_buffer<double>(npt, raw, "=f8", total, name);
    if (require_finite) {
        for (std::size_t i = 0; i < total; ++i) {
            if (!std::isfinite(out[i])) {
                throw std::invalid_argument(std::string(name) + " must contain only finite numbers");
            }
        }
    }
    return out;
}

inline std::vector<int> read_i32_from_validated(const NpTypeHandles& npt, nb::object raw,
                                                const char* name, std::size_t total) {
    const std::string kind = nb::cast<std::string>(raw.attr("dtype").attr("kind"));
    std::vector<int> out(total);
    if (kind == "u") {
        // Unsigned path: normalize to aligned native uint64 and range-check BEFORE converting to signed int!
        std::vector<std::uint64_t> buf = copy_aligned_contiguous_buffer<std::uint64_t>(npt, raw, "=u8", total, name);
        const std::uint64_t max_i = static_cast<std::uint64_t>(std::numeric_limits<int>::max());
        for (std::size_t i = 0; i < total; ++i) {
            if (buf[i] > max_i) {
                throw std::invalid_argument(std::string(name) + " unsigned entry overflows 32-bit signed int");
            }
            out[i] = static_cast<int>(buf[i]);
        }
        return out;
    }
    // Signed path: normalize to aligned native int64 and range-check BEFORE converting to signed int!
    std::vector<std::int64_t> buf = copy_aligned_contiguous_buffer<std::int64_t>(npt, raw, "=i8", total, name);
    for (std::size_t i = 0; i < total; ++i) {
        const std::int64_t v = buf[i];
        if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
            throw std::invalid_argument(std::string(name) + " entry overflows 32-bit signed int");
        }
        out[i] = static_cast<int>(v);
    }
    return out;
}

inline std::vector<int> read_1d_i32(nb::handle obj, const char* name) {
    NpTypeHandles npt(nb::module_::import_("numpy"));
    nb::object raw = as_validated_raw_ndarray(obj, npt, name, 1, true);
    const std::size_t n = nb::cast<std::size_t>(nb::cast<nb::tuple>(raw.attr("shape"))[0]);
    return read_i32_from_validated(npt, std::move(raw), name, n);
}

inline std::vector<int> read_2d_i32(nb::handle obj, const char* name,
                                    std::size_t& rows_out, std::size_t& cols_out) {
    NpTypeHandles npt(nb::module_::import_("numpy"));
    nb::object raw = as_validated_raw_ndarray(obj, npt, name, 2, true);
    nb::tuple shp = nb::cast<nb::tuple>(raw.attr("shape"));
    rows_out = nb::cast<std::size_t>(shp[0]);
    cols_out = nb::cast<std::size_t>(shp[1]);
    const std::size_t total = checked_mul_sz(rows_out, cols_out, name);
    return read_i32_from_validated(npt, std::move(raw), name, total);
}

// Unified scalar & 0D NumPy array unwrapping and validation (R1-A03):
// - Rejects `bool`, `numpy.bool_`, `complex`, `numpy.complexfloating`, `str`, `bytes`, `bytearray`,
//   any `ndarray` with `ndim != 0`, and any 0D `ndarray` whose `dtype.kind` is not in `{"i", "u", "f"}`
//   (e.g., 0D bool, complex, string, void, or object arrays).
// - Extracts 0D integer arrays (`kind == "i"` or `"u"`) via `.item()` into exact arbitrary-precision Python `int`
//   BEFORE any floating-point conversion can occur (preserving values above 2^53 such as 9,007,199,254,740,993).
inline nb::object unwrap_validated_scalar_or_0d(nb::handle obj, const NpTypeHandles& npt,
                                                const char* name, bool& is_float_0d_out) {
    is_float_0d_out = false;
    PyObject* ptr = obj.ptr();
    if (PyBool_Check(ptr) || nb::isinstance(obj, npt.bool_)) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not bool");
    }
    if (PyComplex_Check(ptr) || nb::isinstance(obj, npt.complexfloating) ||
        PyUnicode_Check(ptr) || PyBytes_Check(ptr) || PyByteArray_Check(ptr)) {
        throw std::invalid_argument(std::string(name) + " must be a real or integer scalar (not complex/str/bytes)");
    }
    if (nb::isinstance(obj, npt.ndarray)) {
        const int ndim = nb::cast<int>(obj.attr("ndim"));
        if (ndim != 0) {
            throw std::invalid_argument(std::string(name) + " must be a scalar or 0D array, not a " +
                                        std::to_string(ndim) + "D array");
        }
        const std::string kind = nb::cast<std::string>(obj.attr("dtype").attr("kind"));
        if (kind != "i" && kind != "u" && kind != "f") {
            throw std::invalid_argument(std::string(name) + " must be a real or integer numeric scalar (not bool/complex/str/object)");
        }
        is_float_0d_out = (kind == "f");
        return obj.attr("item")();
    }
    return nb::borrow<nb::object>(obj);
}

inline std::int64_t checked_pylong_to_int64(PyObject* py_long, const char* name) {
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(py_long, &overflow);
    if (overflow != 0) {
        throw std::overflow_error(std::string(name) + " overflows signed 64-bit integer");
    }
    if (v == -1 && PyErr_Occurred()) {
        throw nb::python_error();
    }
    return static_cast<std::int64_t>(v);
}

// Unified exact 64-bit integer conversion for Python `int` (and subclasses), NumPy integer scalars (`np.int8..64`,
// `np.uint8..64`), 0D integer `np.ndarray`s (aligned or unaligned), and PEP-357 `__index__` integer objects (R1-A03).
// Enforces 64-bit signed domain checks BEFORE any floating-point fallback; preserves custom `__index__` exceptions.
inline bool try_read_exact_int64(nb::handle obj, std::int64_t& out, const char* name) {
    PyObject* raw_ptr = obj.ptr();
    if (PyBool_Check(raw_ptr)) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not bool");
    }
    if (PyLong_CheckExact(raw_ptr)) {
        out = checked_pylong_to_int64(raw_ptr, name);
        return true;
    }
    if (PyFloat_CheckExact(raw_ptr)) {
        return false;
    }
    NpTypeHandles npt(nb::module_::import_("numpy"));
    bool is_float_0d = false;
    nb::object cur = unwrap_validated_scalar_or_0d(obj, npt, name, is_float_0d);
    if (is_float_0d) {
        return false;
    }
    PyObject* p = cur.ptr();
    if (PyBool_Check(p) || nb::isinstance(cur, npt.bool_)) {
        throw std::invalid_argument(std::string(name) + " must be numeric, not bool");
    }
    if (PyLong_Check(p)) {
        out = checked_pylong_to_int64(p, name);
        return true;
    }
    if (nb::isinstance(cur, npt.integer)) {
        nb::object py_int = cur.attr("item")();
        out = checked_pylong_to_int64(py_int.ptr(), name);
        return true;
    }
    if (PyFloat_Check(p) || nb::isinstance(cur, npt.generic)) {
        if (nb::isinstance(cur, npt.generic)) {
            const std::string kind = nb::cast<std::string>(cur.attr("dtype").attr("kind"));
            if (kind != "f" && kind != "i" && kind != "u") {
                throw std::invalid_argument(std::string(name) + " must be a real or integer numeric scalar");
            }
        }
        return false;
    }
    if (PyIndex_Check(p)) {
        nb::object idx_int = nb::steal(PyNumber_Index(p));
        if (!idx_int.is_valid()) {
            throw nb::python_error();
        }
        out = checked_pylong_to_int64(idx_int.ptr(), name);
        return true;
    }
    return false;
}

inline int read_exact_int32(nb::handle obj, const char* name) {
    std::int64_t v = 0;
    if (!try_read_exact_int64(obj, v, name)) {
        throw std::invalid_argument(std::string(name) + " must be an integer");
    }
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(name) + " overflows 32-bit signed int");
    }
    return static_cast<int>(v);
}

// Error-preserving, dtype-strict real scalar conversion (unified with `unwrap_validated_scalar_or_0d`):
// - Strictly rejects bool, numpy.bool_, 0D bool ndarray, complex, str, bytes, object, and >=1D arrays.
// - Preserves ANY Python exception raised inside custom __float__() / __index__() (including KeyboardInterrupt!).
inline double read_scalar_f64(nb::handle obj, const char* name) {
    PyObject* raw_ptr = obj.ptr();
    if (PyBool_Check(raw_ptr) || PyComplex_Check(raw_ptr) ||
        PyUnicode_Check(raw_ptr) || PyBytes_Check(raw_ptr) || PyByteArray_Check(raw_ptr)) {
        throw std::invalid_argument(std::string(name) + " must be a real scalar (not bool/complex/str/bytes)");
    }
    if (PyFloat_CheckExact(raw_ptr)) {
        return PyFloat_AS_DOUBLE(raw_ptr);
    }
    if (PyLong_CheckExact(raw_ptr)) {
        const double v = PyLong_AsDouble(raw_ptr);
        if (v == -1.0 && PyErr_Occurred()) throw nb::python_error();
        return v;
    }
    NpTypeHandles npt(nb::module_::import_("numpy"));
    bool is_float_0d = false;
    nb::object cur = unwrap_validated_scalar_or_0d(obj, npt, name, is_float_0d);
    (void)is_float_0d;
    PyObject* ptr = cur.ptr();
    if (PyBool_Check(ptr) || nb::isinstance(cur, npt.bool_)) {
        throw std::invalid_argument(std::string(name) + " must be a real scalar, not bool");
    }
    if (PyFloat_CheckExact(ptr)) {
        return PyFloat_AS_DOUBLE(ptr);
    }
    if (PyLong_CheckExact(ptr)) {
        const double v = PyLong_AsDouble(ptr);
        if (v == -1.0 && PyErr_Occurred()) throw nb::python_error();
        return v;
    }
    if (nb::isinstance(cur, npt.generic)) {
        const std::string kind = nb::cast<std::string>(cur.attr("dtype").attr("kind"));
        if (kind != "f" && kind != "i" && kind != "u") {
            throw std::invalid_argument(std::string(name) + " must be a real numeric scalar (not numpy.bool_/complex/str)");
        }
        PyObject* fobj = PyNumber_Float(ptr);
        if (!fobj) throw nb::python_error();
        const double v = PyFloat_AS_DOUBLE(fobj);
        Py_DECREF(fobj);
        return v;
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
