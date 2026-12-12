// Cross-platform environment variable helpers.

#pragma once

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace luce::common {

// Match POSIX setenv() semantics on every platform. In particular,
// overwrite=false must preserve an existing value; _putenv_s() does not
// provide that behavior by itself.
inline int set_environment_variable(
        const char * name, const char * value, bool overwrite) {
#if defined(_WIN32)
    if (!overwrite && std::getenv(name) != nullptr) {
        return 0;
    }
    return ::_putenv_s(name, value);
#else
    return ::setenv(name, value, overwrite ? 1 : 0);
#endif
}

inline int unset_environment_variable(const char * name) {
#if defined(_WIN32)
    return ::_putenv_s(name, "");
#else
    return ::unsetenv(name);
#endif
}

// On/off switches read from the environment. Unset, empty, "0", "false", "no"
// and "off" (in any case) are off; any other value is on.
inline bool env_value_enabled(const char * value) {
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

inline bool env_flag_enabled(const char * name) {
    return env_value_enabled(std::getenv(name));
}

// Read a canonical on/off switch with an optional legacy alias fallback.
// When the canonical variable is set and non-empty, its value wins even when
// it disables the switch (e.g. canonical="0" overrides legacy="1").
inline bool env_flag_enabled_with_fallback(
        const char * name, const char * fallback_name, bool default_value = false) {
    const char * value = std::getenv(name);
    if (value != nullptr && value[0] != '\0') {
        return env_value_enabled(value);
    }
    if (fallback_name != nullptr) {
        value = std::getenv(fallback_name);
        if (value != nullptr && value[0] != '\0') {
            return env_value_enabled(value);
        }
    }
    return default_value;
}

// Non-negative integer mode/threshold parsed from the environment.
// Unset or empty returns fallback; explicit off strings ("false", "no", "off")
// return 0; valid integers are clamped to [0, max_value].
inline int env_nonneg_int_or_default(const char * name, int fallback, int max_value) {
    const char * raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return fallback;
    }
    if (!env_value_enabled(raw)) {
        return 0;
    }
    char * end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return fallback;
    }
    if (value < 0) return 0;
    if (value > max_value) return max_value;
    return (int) value;
}

}  // namespace luce::common
