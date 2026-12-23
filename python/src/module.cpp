#include "py_common.hpp"
#include "libga_build_info.hpp"

#if defined(_WIN32)
#define LIBGA_EXPORT_STAMP __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define LIBGA_EXPORT_STAMP __attribute__((used, visibility("default")))
#else
#define LIBGA_EXPORT_STAMP
#endif

// Physical .rodata provenance symbol retained across LTO and -Wl,--gc-sections, inspectable directly
// inside the compiled wheel/extension binary even without importing Python (R1-B03).
extern "C" LIBGA_EXPORT_STAMP const char libga_v8_1_source_stamp[] =
    "LIBGA_V8_1_SOURCE_STAMP:" LIBGA_EMBEDDED_HEADERS_DIGEST ":" LIBGA_EMBEDDED_BINDINGS_DIGEST ":" LIBGA_EMBEDDED_SOURCE_TREE_DIGEST;

NB_MODULE(_libga, m) {
    m.doc() = "Lightweight nanobind C++17 Python bindings for libga";
    m.attr("__version__") = LIBGA_PYTHON_VERSION;
    m.attr("__headers_digest__") = LIBGA_EMBEDDED_HEADERS_DIGEST;
    m.attr("__python_bindings_digest__") = LIBGA_EMBEDDED_BINDINGS_DIGEST;
    m.attr("__source_tree_digest__") = LIBGA_EMBEDDED_SOURCE_TREE_DIGEST;

    const char* volatile stamp_ptr = libga_v8_1_source_stamp;
    nb::dict build_info;
    build_info["headers_digest"] = LIBGA_EMBEDDED_HEADERS_DIGEST;
    build_info["python_bindings_digest"] = LIBGA_EMBEDDED_BINDINGS_DIGEST;
    build_info["source_tree_digest"] = LIBGA_EMBEDDED_SOURCE_TREE_DIGEST;
    build_info["compiler"] = LIBGA_EMBEDDED_COMPILER;
    build_info["build_type"] = LIBGA_EMBEDDED_BUILD_TYPE;
    build_info["source_stamp"] = std::string(stamp_ptr);
    m.attr("__build_info__") = build_info;

    libga_py::bind_core(m);
    libga_py::bind_continuous(m);
    libga_py::bind_combinatorial(m);
}
