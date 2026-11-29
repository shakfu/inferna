// Guards against concurrent native calls into one wrapper object.
//
// BusyGuard: RAII guard for the per-context Python `threading.Lock` used by the
// whisper and sd nanobind wrappers to serialize entry into non-thread-safe
// native calls. Construction acquires the lock (raising on contention),
// destruction releases it -- so error paths and `gil_scoped_release` can
// no longer drift out of sync between wrappers.

#pragma once

#include <nanobind/nanobind.h>
#include <atomic>
#include <stdexcept>
#include <string>

namespace inferna {

class BusyGuard {
public:
    BusyGuard(nanobind::object& lock, const char* contention_msg)
        : lock_(lock)
    {
        namespace nb = nanobind;
        using namespace nb::literals;
        nb::object acquired = lock_.attr("acquire")("blocking"_a = false);
        if (!nb::cast<bool>(acquired)) {
            throw std::runtime_error(contention_msg);
        }
    }

    ~BusyGuard() {
        try { lock_.attr("release")(); } catch (...) {}
    }

    BusyGuard(const BusyGuard&) = delete;
    BusyGuard& operator=(const BusyGuard&) = delete;

private:
    nanobind::object& lock_;
};

// Per-object flag for the llama wrappers. A native call holds it across
// gil_scoped_release, which nb::lock_self() does not: a free-threaded
// critical section is suspended while the thread state is detached.
struct Busy {
    std::atomic<bool> held{false};
};

// Holds a Busy for one call. A second holder, on another thread or a
// callback re-entering the object, gets RuntimeError instead of waiting.
class BusyScope {
public:
    BusyScope(Busy& b, const char* contention_msg) : b_(b) {
        if (b_.held.exchange(true, std::memory_order_acquire))
            throw std::runtime_error(contention_msg);
    }
    ~BusyScope() { b_.held.store(false, std::memory_order_release); }

    BusyScope(const BusyScope&) = delete;
    BusyScope& operator=(const BusyScope&) = delete;

private:
    Busy& b_;
};

// BusyScope plus W::ensure_valid(), for wrappers that can be closed.
template <class W>
class Use : BusyScope {
public:
    explicit Use(W& w) : BusyScope(w.busy, W::kBusyMsg) { w.ensure_valid(); }
};

} // namespace inferna
