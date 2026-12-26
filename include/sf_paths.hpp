#pragma once

#include <cstdlib>
#include <unistd.h>

namespace sf {

// Used when no explicit model argument was given. Relative paths are
// resolved from the working directory, normally the repository root.
inline const char* default_model_path() noexcept {
    if (const char* path = std::getenv("SF_MODEL"); path && *path) return path;
    constexpr const char* sibling =
        "../models/Qwen4-35B-A3B-Uncensored-Basalt/Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt";
    constexpr const char* local = sibling + (sizeof("../") - 1);
    if (::access(sibling, R_OK) != 0 && ::access(local, R_OK) == 0) return local;
    return sibling;
}

inline const char* basalt_root() noexcept {
    if (const char* path = std::getenv("SF_BASALT_ROOT"); path && *path) return path;
    return "../basalt";
}

} // namespace sf
