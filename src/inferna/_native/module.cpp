// The inferna._native extension: llama, whisper and sd bindings as submodules,
// linked against one copy of ggml so all three share one backend registry.

#include "module.hpp"

namespace nb = nanobind;

NB_MODULE(_native, m) {
    m.doc() = "inferna native bindings: llama.cpp, whisper.cpp and stable-diffusion.cpp.";

    nb::module_ llama = m.def_submodule("llama", "llama.cpp and mtmd bindings.");
    inferna::init_llama(llama);
    nb::module_ core = m.def_submodule("core", "High-level Model and Session, implemented in C++.");
    inferna::init_core(core);
#ifdef INFERNA_WITH_WHISPER
    nb::module_ whisper = m.def_submodule("whisper", "whisper.cpp bindings.");
    inferna::init_whisper(whisper);
    inferna::init_core_transcriber(core);
#endif
#ifdef INFERNA_WITH_SD
    nb::module_ sd = m.def_submodule("sd", "stable-diffusion.cpp bindings.");
    inferna::init_sd(sd);
#endif
}
