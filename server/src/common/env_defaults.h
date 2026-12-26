// Launch-profile environment defaults.
//
// One process-wide registry of variable names whose current value was
// installed by a launch profile (or another set of launch defaults) rather
// than chosen by the operator. The server installs defaults and queries the
// registry here, and a backend that must revise a default the launch makes
// unsafe can tell a default from an explicit operator setting.
#pragma once
#include <set>
#include <string>

namespace luce::common {

inline std::set<std::string> & installed_env_defaults() {
    static std::set<std::string> names;
    return names;
}

// True when `name`'s current value came from a launch default
// (env_default_installed() is false for an explicit operator setting).
inline bool env_default_installed(const char * name) {
    return name != nullptr && installed_env_defaults().count(name) != 0;
}

}  // namespace luce::common
