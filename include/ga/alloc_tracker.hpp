#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#ifndef GA_CODINGAME
#if defined(_WIN32)
#include <malloc.h>
#else
#include <stdlib.h>
#endif

#if defined(__SANITIZE_THREAD__)
#define GA_ALLOC_TSAN_ACTIVE 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GA_ALLOC_TSAN_ACTIVE 1
#endif
#endif

namespace ga::alloc {
inline std::atomic<std::uint64_t> count{0};
#ifdef GA_ALLOC_TSAN_ACTIVE
inline constexpr bool operators_disabled_by_sanitizer = true;
#else
inline constexpr bool operators_disabled_by_sanitizer = false;
#endif

inline std::uint64_t current() noexcept {
    return count.load(std::memory_order_relaxed);
}

inline void* try_raw_alloc(std::size_t size, std::size_t alignment) noexcept {
    const std::size_t bytes = size ? size : 1;
    if (alignment <= alignof(std::max_align_t)) {
        if (void* p = std::malloc(bytes)) {
            count.fetch_add(1, std::memory_order_relaxed);
            return p;
        }
        return nullptr;
    }
    constexpr std::size_t max_align = std::size_t(1) << (sizeof(std::size_t) * 8 - 1);
    if (alignment > max_align) return nullptr;
    std::size_t eff_align = sizeof(void*);
    while (eff_align < alignment) eff_align <<= 1;
#if defined(_WIN32)
    if (void* p = _aligned_malloc(bytes, eff_align)) {
        count.fetch_add(1, std::memory_order_relaxed);
        return p;
    }
#else
    void* p = nullptr;
    if (posix_memalign(&p, eff_align, bytes) == 0 && p) {
        count.fetch_add(1, std::memory_order_relaxed);
        return p;
    }
#endif
    return nullptr;
}

inline void* raw_alloc(std::size_t size, std::size_t alignment) {
    for (;;) {
        if (void* p = try_raw_alloc(size, alignment)) return p;
        auto handler = std::get_new_handler();
        if (!handler) throw std::bad_alloc();
        handler();
    }
}

// Per C++17 [new.delete.single], nothrow operator new must still invoke std::get_new_handler()
// via the throwing allocation path and translate std::bad_alloc into nullptr.
inline void* raw_alloc_nothrow(std::size_t size, std::size_t alignment) noexcept {
    try {
        return raw_alloc(size, alignment);
    } catch (...) {
        return nullptr;
    }
}

inline void raw_free(void* p, bool aligned) noexcept {
    if (!p) return;
#if defined(_WIN32)
    if (aligned) { _aligned_free(p); return; }
#else
    (void)aligned;
#endif
    std::free(p);
}
} // namespace ga::alloc

// Header-only multi-TU safe opt-in: define GA_ALLOC_TRACKER_IMPLEMENTATION in exactly ONE
// translation unit of an executable to install the global operator new / operator delete hooks.
// Any number of translation units may safely #include "ga/alloc_tracker.hpp" without defining it.
// Automatically skipped under ThreadSanitizer (whose static Linux runtime defines strong operator new/delete).
#if defined(GA_ALLOC_TRACKER_IMPLEMENTATION) && !defined(GA_ALLOC_TRACKER_NO_OPERATORS) && !defined(GA_ALLOC_TSAN_ACTIVE)
#if defined(__GNUC__) || defined(__clang__)
#define GA_ALLOC_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define GA_ALLOC_NOINLINE __declspec(noinline)
#else
#define GA_ALLOC_NOINLINE
#endif

GA_ALLOC_NOINLINE void* operator new(std::size_t size) { return ga::alloc::raw_alloc(size, alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void* operator new[](std::size_t size) { return ga::alloc::raw_alloc(size, alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void* operator new(std::size_t size, std::align_val_t al) { return ga::alloc::raw_alloc(size, static_cast<std::size_t>(al)); }
GA_ALLOC_NOINLINE void* operator new[](std::size_t size, std::align_val_t al) { return ga::alloc::raw_alloc(size, static_cast<std::size_t>(al)); }
GA_ALLOC_NOINLINE void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return ga::alloc::raw_alloc_nothrow(size, alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return ga::alloc::raw_alloc_nothrow(size, alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void* operator new(std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept { return ga::alloc::raw_alloc_nothrow(size, static_cast<std::size_t>(al)); }
GA_ALLOC_NOINLINE void* operator new[](std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept { return ga::alloc::raw_alloc_nothrow(size, static_cast<std::size_t>(al)); }

GA_ALLOC_NOINLINE void operator delete(void* p) noexcept { ga::alloc::raw_free(p, false); }
GA_ALLOC_NOINLINE void operator delete[](void* p) noexcept { ga::alloc::raw_free(p, false); }
GA_ALLOC_NOINLINE void operator delete(void* p, std::size_t) noexcept { ga::alloc::raw_free(p, false); }
GA_ALLOC_NOINLINE void operator delete[](void* p, std::size_t) noexcept { ga::alloc::raw_free(p, false); }
GA_ALLOC_NOINLINE void operator delete(void* p, std::align_val_t al) noexcept { ga::alloc::raw_free(p, static_cast<std::size_t>(al) > alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void operator delete[](void* p, std::align_val_t al) noexcept { ga::alloc::raw_free(p, static_cast<std::size_t>(al) > alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t al) noexcept { ga::alloc::raw_free(p, static_cast<std::size_t>(al) > alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t al) noexcept { ga::alloc::raw_free(p, static_cast<std::size_t>(al) > alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void operator delete(void* p, const std::nothrow_t&) noexcept { ga::alloc::raw_free(p, false); }
GA_ALLOC_NOINLINE void operator delete[](void* p, const std::nothrow_t&) noexcept { ga::alloc::raw_free(p, false); }
GA_ALLOC_NOINLINE void operator delete(void* p, std::align_val_t al, const std::nothrow_t&) noexcept { ga::alloc::raw_free(p, static_cast<std::size_t>(al) > alignof(std::max_align_t)); }
GA_ALLOC_NOINLINE void operator delete[](void* p, std::align_val_t al, const std::nothrow_t&) noexcept { ga::alloc::raw_free(p, static_cast<std::size_t>(al) > alignof(std::max_align_t)); }
#endif
#else
namespace ga::alloc {
inline constexpr std::uint64_t count = 0;
inline constexpr bool operators_disabled_by_sanitizer = false;
inline constexpr std::uint64_t current() noexcept { return 0; }
} // namespace ga::alloc
#endif
