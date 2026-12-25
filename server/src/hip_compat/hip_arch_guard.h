#pragma once

#include <cctype>
#include <cstddef>
#include <string>

// Header-only matcher that checks whether a ROCm device architecture
// (hipDeviceProp_t::gcnArchName) is covered by the comma- or semicolon-
// separated list of compiled HIP architectures (LUCE_COMPILED_HIP_ARCHS).
//
// Pure C++17 with no HIP/CUDA headers so it can be unit-tested on CPU, CUDA,
// and HIP builds.
inline bool luce_hip_arch_in_compiled_list(const char * gcn_arch_name,
                                           const char * compiled_archs_csv) {
    if (!compiled_archs_csv || !compiled_archs_csv[0] ||
        !gcn_arch_name || !gcn_arch_name[0]) {
        return true;
    }

    auto trim = [](std::string & s) {
        size_t start = 0;
        while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
            ++start;
        }
        size_t end = s.size();
        while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
            --end;
        }
        if (start > 0 || end < s.size()) {
            s = s.substr(start, end - start);
        }
    };

    auto strip_target_features = [&](std::string s) {
        const size_t colon = s.find(":");
        if (colon != std::string::npos) {
            s.resize(colon);
        }
        trim(s);
        return s;
    };

    auto is_lower_hex = [](char c) {
        return (c >= "0"[0] && c <= "9"[0]) || (c >= "a"[0] && c <= "f"[0]);
    };

    const std::string dev = strip_target_features(gcn_arch_name);
    if (dev.empty()) {
        return true;
    }

    const std::string list(compiled_archs_csv);
    size_t pos = 0;
    while (pos <= list.size()) {
        size_t sep = list.find_first_of(",;", pos);
        if (sep == std::string::npos) {
            sep = list.size();
        }
        std::string entry = strip_target_features(list.substr(pos, sep - pos));
        pos = sep + 1;
        if (entry.empty()) {
            continue;
        }
        if (entry == dev) {
            return true;
        }
        constexpr const char kGenericSuffix[] = "-generic";
        constexpr size_t kGenericLen = sizeof(kGenericSuffix) - 1;
        if (entry.size() > kGenericLen &&
            entry.compare(entry.size() - kGenericLen, kGenericLen, kGenericSuffix) == 0) {
            std::string prefix;
            prefix.reserve(entry.size() - kGenericLen);
            for (size_t i = 0; i < entry.size() - kGenericLen; ++i) {
                if (entry[i] != "-"[0]) {
                    prefix.push_back(entry[i]);
                }
            }
            if (prefix.size() >= 4 &&
                dev.size() > prefix.size() &&
                dev.compare(0, prefix.size(), prefix) == 0 &&
                is_lower_hex(dev[prefix.size()])) {
                return true;
            }
        }
    }
    return false;
}
