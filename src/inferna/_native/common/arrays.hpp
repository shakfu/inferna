// Array returns (plan 6.5): an owning copy exposed as a typed memoryview.
// Upstream buffers are reused by the next decode, so they are never borrowed.
// A memoryview indexes like a list and passes the buffer protocol to numpy,
// torch.frombuffer and array without a further copy.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstring>
#include <initializer_list>

namespace inferna {

template <class T>
nanobind::memoryview owned_memview(const T* src, std::initializer_list<size_t> shape) {
    size_t n = 1;
    for (size_t d : shape) n *= d;
    T* buf = new T[n ? n : 1];
    if (n) std::memcpy(buf, src, n * sizeof(T));
    nanobind::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<T*>(p); });
    return nanobind::borrow<nanobind::memoryview>(
        nanobind::cast(nanobind::ndarray<nanobind::memview, T>(buf, shape.size(), shape.begin(), owner)));
}

}  // namespace inferna
