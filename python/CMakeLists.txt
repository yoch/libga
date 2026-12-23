cmake_minimum_required(VERSION 3.16)
project(libga_python VERSION 9.1.0 LANGUAGES CXX)

option(LIBGA_PYTHON_WERROR "Treat compiler warnings as errors in Python bindings" OFF)

set(LIBGA_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(LIBGA_INCLUDE_DIR "${LIBGA_ROOT_DIR}/include")
if(NOT EXISTS "${LIBGA_INCLUDE_DIR}/ga/core.hpp")
  message(FATAL_ERROR "libga headers not found at ${LIBGA_INCLUDE_DIR}")
endif()

find_package(Threads REQUIRED)
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# Track all headers and binding/packaging sources so incremental builds always refresh embedded digests (R1-B03).
file(GLOB_RECURSE _LIBGA_HDR_DEPS CONFIGURE_DEPENDS "${LIBGA_INCLUDE_DIR}/*.hpp")
file(GLOB _LIBGA_PY_DEPS CONFIGURE_DEPENDS
  "${LIBGA_ROOT_DIR}/pyproject.toml"
  "${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/libga/*.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/libga/py.typed"
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_LIBGA_HDR_DEPS} ${_LIBGA_PY_DEPS})

set(LIBGA_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${LIBGA_GEN_DIR}")
set(LIBGA_BUILD_INFO_HPP "${LIBGA_GEN_DIR}/libga_build_info.hpp")
set(_LIBGA_COMPILER_DESC "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
set(_LIBGA_BUILD_TYPE_DESC "${CMAKE_BUILD_TYPE}")
if(_LIBGA_BUILD_TYPE_DESC STREQUAL "")
  set(_LIBGA_BUILD_TYPE_DESC "Unspecified")
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
out_hpp = Path(sys.argv[2])
comp_desc = sys.argv[3]
btype_desc = sys.argv[4]

h_hdr = hashlib.sha256()
hdrs = sorted(p for p in (root / 'include').rglob('*.hpp') if p.is_file())
assert len(hdrs) > 0, 'no headers found under include/'
for p in hdrs:
    h_hdr.update(p.relative_to(root).as_posix().encode('utf-8') + b'\\0' + p.read_bytes() + b'\\0')
headers_digest = h_hdr.hexdigest()

h_py = hashlib.sha256()
py_files = [root / 'pyproject.toml']
py_dir = root / 'python'
for pat in ('CMakeLists.txt', 'src/*.hpp', 'src/*.cpp', 'libga/*.py', 'libga/py.typed'):
    py_files.extend(sorted(py_dir.glob(pat)))
py_files = sorted({p for p in py_files if p.is_file()})
assert len(py_files) >= 6, 'incomplete python binding sources'
for p in py_files:
    h_py.update(p.relative_to(root).as_posix().encode('utf-8') + b'\\0' + p.read_bytes() + b'\\0')
bindings_digest = h_py.hexdigest()

tree_digest = hashlib.sha256(f'{headers_digest}:{bindings_digest}'.encode('ascii')).hexdigest()
esc = lambda s: s.replace('\\\\', '\\\\\\\\').replace('\"', '\\\\\"')
content = (
    '#pragma once\\n'
    f'#define LIBGA_EMBEDDED_HEADERS_DIGEST \"{headers_digest}\"\\n'
    f'#define LIBGA_EMBEDDED_BINDINGS_DIGEST \"{bindings_digest}\"\\n'
    f'#define LIBGA_EMBEDDED_SOURCE_TREE_DIGEST \"{tree_digest}\"\\n'
    f'#define LIBGA_EMBEDDED_COMPILER \"{esc(comp_desc)}\"\\n'
    f'#define LIBGA_EMBEDDED_BUILD_TYPE \"{esc(btype_desc)}\"\\n'
)
if not out_hpp.is_file() or out_hpp.read_text(encoding='utf-8') != content:
    out_hpp.write_text(content, encoding='utf-8')
" "${LIBGA_ROOT_DIR}" "${LIBGA_BUILD_INFO_HPP}" "${_LIBGA_COMPILER_DESC}" "${_LIBGA_BUILD_TYPE_DESC}"
  RESULT_VARIABLE _bi_rc
)
if(NOT _bi_rc EQUAL 0)
  message(FATAL_ERROR "Failed to generate libga_build_info.hpp source provenance header")
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT
  RESULT_VARIABLE _nb_rc
)
if(NOT _nb_rc EQUAL 0)
  message(FATAL_ERROR "Failed to locate nanobind CMake directory via `${Python_EXECUTABLE} -m nanobind --cmake_dir`")
endif()
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(
  _libga
  NB_STATIC
  NOMINSIZE
  src/module.cpp
  src/bind_core.cpp
  src/bind_continuous.cpp
  src/bind_combinatorial.cpp
)

target_compile_features(_libga PRIVATE cxx_std_17)
target_compile_definitions(_libga PRIVATE "LIBGA_PYTHON_VERSION=\"${PROJECT_VERSION}\"")
target_include_directories(_libga PRIVATE "${LIBGA_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${LIBGA_GEN_DIR}")
target_link_libraries(_libga PRIVATE Threads::Threads)

if(MSVC)
  target_compile_options(_libga PRIVATE /W4)
  if(LIBGA_PYTHON_WERROR)
    target_compile_options(_libga PRIVATE /WX)
  endif()
else()
  target_compile_options(_libga PRIVATE -Wall -Wextra -Wpedantic)
  if(LIBGA_PYTHON_WERROR)
    target_compile_options(_libga PRIVATE -Werror)
  endif()
endif()

install(TARGETS _libga LIBRARY DESTINATION libga)
