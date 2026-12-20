cmake_minimum_required(VERSION 3.16)
project(libga VERSION 7.0.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" LIBGA_IS_TOP_LEVEL)
option(LIBGA_BUILD_APPS "Build libga CLI executables" ${LIBGA_IS_TOP_LEVEL})
option(LIBGA_BUILD_TESTS "Build libga unit, audit and multi-TU tests" ${LIBGA_IS_TOP_LEVEL})
option(LIBGA_INSTALL "Generate CMake install target for libga" ${LIBGA_IS_TOP_LEVEL})
option(GA_SANITIZE "Address and undefined-behaviour sanitizers" OFF)

# Public header-only interface library (does not leak compiler warning flags to downstream consumers)
find_package(Threads REQUIRED)
add_library(ga INTERFACE)
add_library(libga::ga ALIAS ga)
add_library(libga::libga ALIAS ga)
target_compile_features(ga INTERFACE cxx_std_17)
target_link_libraries(ga INTERFACE Threads::Threads)
target_include_directories(ga INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# Internal warning & sanitizer flags for libga's own apps and test targets
add_library(libga_internal_flags INTERFACE)
if(MSVC)
  target_compile_options(libga_internal_flags INTERFACE /W4)
else()
  target_compile_options(libga_internal_flags INTERFACE -Wall -Wextra -Wpedantic)
endif()
if(GA_SANITIZE)
  if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    message(FATAL_ERROR "GA_SANITIZE requires GCC or Clang with Unix sanitizer flags")
  endif()
  target_compile_options(libga_internal_flags INTERFACE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
  target_link_options(libga_internal_flags INTERFACE -fsanitize=address,undefined)
  if(NOT APPLE)
    target_compile_options(libga_internal_flags INTERFACE -fno-pie)
    target_link_options(libga_internal_flags INTERFACE -no-pie)
  endif()
endif()

if(LIBGA_IS_TOP_LEVEL)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

if(LIBGA_BUILD_APPS)
  foreach(_app tsp assignment cvrp maxsat qap pfsp vrptw gcp ranking surrogate constrained)
    add_executable(${_app} apps/${_app}.cpp)
    target_link_libraries(${_app} PRIVATE libga::libga libga_internal_flags)
  endforeach()
  add_executable(ga_operations benchmarks/operations.cpp)
  target_link_libraries(ga_operations PRIVATE libga::libga libga_internal_flags)
endif()

if(LIBGA_BUILD_TESTS)
  find_package(Threads REQUIRED)
  add_executable(ga_tests tests/test.cpp)
  target_link_libraries(ga_tests PRIVATE libga::libga libga_internal_flags Threads::Threads)
  add_executable(ga_audit_tests tests/audit_test.cpp)
  target_link_libraries(ga_audit_tests PRIVATE libga::libga libga_internal_flags Threads::Threads)
  add_executable(ga_adversarial_tests tests/adversarial_v8_2.cpp)
  target_link_libraries(ga_adversarial_tests PRIVATE libga::libga libga_internal_flags Threads::Threads)
  target_compile_definitions(ga_adversarial_tests PRIVATE COUNT_ALLOCS)
  add_executable(ga_multitu_tests tests/multitu_a.cpp tests/multitu_b.cpp)
  target_link_libraries(ga_multitu_tests PRIVATE libga::libga libga_internal_flags Threads::Threads)
  enable_testing()
  add_test(NAME correctness COMMAND ga_tests)
  add_test(NAME audit COMMAND ga_audit_tests)
  add_test(NAME multitu COMMAND ga_multitu_tests)
  add_test(NAME adversarial COMMAND ga_adversarial_tests)
endif()

if(LIBGA_INSTALL)
  install(TARGETS ga EXPORT libgaTargets)
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT libgaTargets
    FILE libgaTargets.cmake
    NAMESPACE libga::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libga
  )
  configure_package_config_file(
    cmake/libgaConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/libgaConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libga
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/libgaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
    ARCH_INDEPENDENT
  )
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/libgaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/libgaConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/libga
  )
endif()
