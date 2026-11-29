// A Python callable behind a process-wide C callback.

#pragma once

#include <nanobind/nanobind.h>

namespace inferna {

// Upstream calls the C callback from worker threads. On a free-threaded build
// the GIL no longer orders those reads against set(), so both take a lock.
class CallbackSlot {
public:
    // A new reference, or an invalid object when unset. Needs an attached thread state.
    nanobind::object get() {
        nanobind::ft_lock_guard g(mu_);
        return cb_;
    }
    void set(nanobind::object cb) {
        nanobind::object old;
        {
            nanobind::ft_lock_guard g(mu_);
            old = std::move(cb_);
            cb_ = std::move(cb);
        }
        // old is released outside the lock: its finalizer may run Python code
    }

private:
    nanobind::ft_mutex mu_;
    nanobind::object cb_;
};

}  // namespace inferna
