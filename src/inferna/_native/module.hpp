// Submodule initialisers of the inferna._native extension (module.cpp).

#pragma once

#include <nanobind/nanobind.h>

namespace inferna {
void init_llama(nanobind::module_& m);
void init_core(nanobind::module_& m);
#ifdef INFERNA_WITH_WHISPER
void init_whisper(nanobind::module_& m);
void init_core_transcriber(nanobind::module_& m);
#endif
#ifdef INFERNA_WITH_SD
void init_sd(nanobind::module_& m);
#endif
}  // namespace inferna
