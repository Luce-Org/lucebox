#pragma once

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>

// Matches server/src/common/platform_env.h: unset, empty, "0", "false", "no",
// and "off" (in any ASCII case) are off; any other value is on.
static inline bool ds4_env_value_enabled(const char * value) {
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    char lower[6] = {};
    for (size_t i = 0; value[i] != '\0'; ++i) {
        if (i == sizeof(lower) - 1) {
            return true;  // longer than every off value
        }
        lower[i] = (char) std::tolower((unsigned char) value[i]);
    }
    return std::strcmp(lower, "0") != 0 && std::strcmp(lower, "false") != 0 &&
           std::strcmp(lower, "no") != 0 && std::strcmp(lower, "off") != 0;
}

static inline bool ds4_env_flag_enabled(const char * name) {
    return ds4_env_value_enabled(std::getenv(name));
}

static inline bool ds4_mla_split_kv_enabled(bool device_default) {
    const bool forced = ds4_env_flag_enabled("GGML_CUDA_MLA_SPLIT_KV") ||
                        ds4_env_flag_enabled("GGML_DS4_FA_SPLIT_KV");
    const bool disabled = ds4_env_flag_enabled("GGML_CUDA_MLA_NO_SPLIT_KV") ||
                          ds4_env_flag_enabled("GGML_DS4_FA_NO_SPLIT_KV");
    return !disabled && (forced || device_default);
}
