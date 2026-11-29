// The ggml_backend_load_all binding shared by the llama, whisper and sd
// submodules. The including TU declares the ggml_backend_load* C symbols:
// llama includes ggml-backend.h, whisper and sd forward-declare them to avoid
// header conflicts.

#pragma once

#include <nanobind/nanobind.h>
#include <string>
#include <vector>

namespace inferna {

// Serializes changes to ggml's backend registry and llama.cpp's global init,
// which have no lock of their own. One instance across the three submodules.
inline nanobind::ft_mutex& registry_mutex() {
    static nanobind::ft_mutex m;
    return m;
}

// Load ggml backend plugins from the directory of the inferna._native
// extension, then the relocated copies that
// inferna._internal.backend_dl.libs_to_load reports (auditwheel, delvewheel).
inline void load_all_backends() {
    namespace nb = nanobind;
    nb::module_ os         = nb::module_::import_("os");
    nb::module_ backend_dl = nb::module_::import_("inferna._internal.backend_dl");
    nb::object  path       = os.attr("path");
    nb::object  file       = nb::module_::import_("inferna._native").attr("__file__");

    std::string pkg_dir = nb::cast<std::string>(path.attr("dirname")(path.attr("abspath")(file)));
    std::string site = nb::cast<std::string>(path.attr("dirname")(pkg_dir));
    std::vector<std::string> libs;
    for (nb::handle p : backend_dl.attr("libs_to_load")(site)) libs.push_back(nb::cast<std::string>(p));

    nb::ft_lock_guard g(registry_mutex());
    ggml_backend_load_all_from_path(pkg_dir.c_str());
    for (const auto& p : libs) ggml_backend_load(p.c_str());
}

}  // namespace inferna
