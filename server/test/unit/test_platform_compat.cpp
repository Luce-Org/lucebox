#include "CppUnitTestFramework.hpp"
#include "common/platform_env.h"
#include "server/socket_handle.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(_WIN32)
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace CppUnitTestFramework;
using namespace luce::common;

namespace {

struct PlatformCompatFixture : CommonFixture {
    using CommonFixture::CommonFixture;
};

}  // namespace

TEST_CASE(PlatformCompatFixture, platform_environment_and_socket_compatibility) {
    constexpr const char * kEnvName = "LUCE_PLATFORM_COMPAT_TEST";

    if (unset_environment_variable(kEnvName) != 0) {
        CHECK(false);
    }
    if (set_environment_variable(kEnvName, "original", true) != 0) {
        CHECK(false);
    }
    if (set_environment_variable(kEnvName, "replacement", false) != 0) {
        CHECK(false);
    }
    const char * value = std::getenv(kEnvName);
    if (value == nullptr || std::strcmp(value, "original") != 0) {
        CHECK(false);
    }
    if (set_environment_variable(kEnvName, "replacement", true) != 0) {
        CHECK(false);
    }
    value = std::getenv(kEnvName);
    if (value == nullptr || std::strcmp(value, "replacement") != 0) {
        CHECK(false);
    }
    if (unset_environment_variable(kEnvName) != 0 ||
        std::getenv(kEnvName) != nullptr) {
        CHECK(false);
    }

    if (socket_is_valid(kInvalidSocket)) {
        CHECK(false);
    }

#if defined(_WIN32)
    static_assert(sizeof(SocketHandle) == sizeof(void *),
                  "Win64 socket handles must remain pointer-width");
    WSADATA wsa_data{};
    const int wsa_error = WSAStartup(MAKEWORD(2, 2), &wsa_data);
    if (wsa_error != 0) {
        CHECK(false);
    }
#endif

    const SocketHandle socket_handle = ::socket(AF_INET, SOCK_STREAM, 0);
    if (!socket_is_valid(socket_handle)) {
#if defined(_WIN32)
        WSACleanup();
#endif
        CHECK(false);
        return;
    }

#if defined(_WIN32)
    closesocket(socket_handle);
    WSACleanup();
#else
    ::close(socket_handle);
#endif

}

TEST_CASE(PlatformCompatFixture, env_flag_reads_one_on_off_rule) {
    constexpr const char * kEnvName = "LUCE_PLATFORM_COMPAT_FLAG";

    unset_environment_variable(kEnvName);
    CHECK_FALSE(env_flag_enabled(kEnvName));
    for (const char * off : {"", "0", "false", "FALSE", "No", "off", "OFF"}) {
        set_environment_variable(kEnvName, off, true);
        CHECK_FALSE(env_flag_enabled(kEnvName));
    }
    for (const char * on : {"1", "true", "yes", "on", "01", "offline", "falsey"}) {
        set_environment_variable(kEnvName, on, true);
        CHECK_TRUE(env_flag_enabled(kEnvName));
    }
    unset_environment_variable(kEnvName);
}

TEST_CASE(PlatformCompatFixture, env_flag_fallback_precedence_and_nonneg_mode) {
    constexpr const char * kCanonical = "LUCE_PLATFORM_COMPAT_CANONICAL";
    constexpr const char * kLegacy = "LUCE_PLATFORM_COMPAT_LEGACY";
    constexpr const char * kMode = "LUCE_PLATFORM_COMPAT_MODE";

    unset_environment_variable(kCanonical);
    unset_environment_variable(kLegacy);
    CHECK_FALSE(env_flag_enabled_with_fallback(kCanonical, kLegacy, false));
    CHECK_TRUE(env_flag_enabled_with_fallback(kCanonical, kLegacy, true));

    // Legacy applies when canonical is unset or empty.
    set_environment_variable(kLegacy, "1", true);
    CHECK_TRUE(env_flag_enabled_with_fallback(kCanonical, kLegacy, false));
    set_environment_variable(kCanonical, "", true);
    CHECK_TRUE(env_flag_enabled_with_fallback(kCanonical, kLegacy, false));

    // Explicit canonical disable overrides legacy enable.
    for (const char * off : {"0", "false", "OFF", "no"}) {
        set_environment_variable(kCanonical, off, true);
        CHECK_FALSE(env_flag_enabled_with_fallback(kCanonical, kLegacy, true));
    }
    // Explicit canonical enable overrides legacy disable.
    set_environment_variable(kLegacy, "0", true);
    set_environment_variable(kCanonical, "1", true);
    CHECK_TRUE(env_flag_enabled_with_fallback(kCanonical, kLegacy, false));

    unset_environment_variable(kCanonical);
    unset_environment_variable(kLegacy);

    // Non-negative mode parser preserves 0 and explicit off words instead of clamping to 1.
    unset_environment_variable(kMode);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 0, 4096), 0);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 2, 4096), 2);
    set_environment_variable(kMode, "", true);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 2, 4096), 2);
    for (const char * zero : {"0", "-1", "false", "OFF", "no"}) {
        set_environment_variable(kMode, zero, true);
        CHECK_EQUAL(env_nonneg_int_or_default(kMode, 2, 4096), 0);
    }
    set_environment_variable(kMode, "1", true);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 0, 4096), 1);
    set_environment_variable(kMode, "2", true);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 0, 4096), 2);
    set_environment_variable(kMode, "99999", true);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 0, 4096), 4096);
    set_environment_variable(kMode, "invalid", true);
    CHECK_EQUAL(env_nonneg_int_or_default(kMode, 1, 4096), 1);

    unset_environment_variable(kMode);
}
