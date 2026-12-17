cmake_minimum_required(VERSION 3.16)
project(libga_python VERSION 8.1.0 LANGUAGES CXX)

option(LIBGA_PYTHON_WERROR "Treat compiler warnings as errors in Python bindings" OFF)

set(LIBGA_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../include")
if(NOT EXISTS "${LIBGA_INCLUDE_DIR}/ga/core.hpp")
  message(FATAL_ERROR "libga headers not found at ${LIBGA_INCLUDE_DIR}")
endif()

find_package(Threads REQUIRED)
find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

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
target_include_directories(_libga PRIVATE "${LIBGA_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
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
