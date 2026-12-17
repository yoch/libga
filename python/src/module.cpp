#include "py_common.hpp"

NB_MODULE(_libga, m) {
    m.doc() = "Lightweight nanobind C++17 Python bindings for libga";
    m.attr("__version__") = "8.1.0";

    libga_py::bind_core(m);
    libga_py::bind_continuous(m);
    libga_py::bind_combinatorial(m);
}
