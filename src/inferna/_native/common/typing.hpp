// Return types that render in generated stubs (scripts/gen_stubs.py) as the
// Python type instead of `object`.

#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include <optional>

namespace inferna {

// An nb::object that stubs show as T: a bound class, nb::str, std::optional<...>.
template <class T>
using Typed = nanobind::typed<nanobind::object, T>;
template <class T>
using OptTyped = nanobind::typed<nanobind::object, std::optional<T>>;

// A callback argument; with "name"_a.none() stubs show Callable[..., None] | None.
using Callback = Typed<nanobind::typed<nanobind::callable, void(...)>>;

// Hand a new wrapper to Python, typed as its class.
template <class W>
Typed<W> own(W* w) {
    return nanobind::cast(w, nanobind::rv_policy::take_ownership);
}

// Stub-only names for objects built in Python: Typed<PyName<...>> renders as the name.
struct ArrayFloatName {};
struct TranscriptionName {};

}  // namespace inferna

namespace nanobind::detail {
template <>
struct type_caster<inferna::ArrayFloatName> {
    static constexpr auto Name = const_name("array.array[float]");
};
template <>
struct type_caster<inferna::TranscriptionName> {
    static constexpr auto Name = const_name("inferna.core.Transcription");
};
}  // namespace nanobind::detail
