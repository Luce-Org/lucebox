// Target-shard IPC session fail-closed behavior (POSIX only).

#include "CppUnitTestFramework.hpp"

#include "common/target_shard_ipc.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace luce::common;

namespace {

struct TargetShardIpcFixture {};

#if !defined(_WIN32)
std::string fixture_tmp_path(const char * name) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("luce-target-shard-unit-" + std::to_string((long long) getpid()));
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };
    static Cleanup cleanup{dir};
    return (dir / name).string();
}

void require(bool condition, int line, const char * expression) {
    if (!condition) {
        throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(line) +
                                 ": " + expression);
    }
}
#define REQUIRE_TS(expr) require((expr), __LINE__, #expr)
#endif

}  // namespace

#if !defined(_WIN32)
TEST_CASE(TargetShardIpcFixture, truncated_forward_reply_closes_session) {
    const std::string script = fixture_tmp_path("truncated_target_shard.sh");
    std::remove(script.c_str());
    {
        std::ofstream out(script);
        out << "#!/bin/sh\n"
               "for arg in \"$@\"; do\n"
               "  case \"$arg\" in\n"
               "    --stream-fd=*) fd=\"${arg#--stream-fd=}\" ;;\n"
               "    --payload-fd=*) payload_fd=\"${arg#--payload-fd=}\" ;;\n"
               "  esac\n"
               "done\n"
               "eval \"printf '\\\\000\\\\000\\\\000\\\\000' >&$fd\"\n"
               "IFS= read -r line || exit 0\n"
               "eval \"head -c 16 <&$payload_fd >/dev/null\"\n"
               "eval \"printf '\\\\000\\\\000\\\\000\\\\000' >&$fd\"\n"
               "exit 0\n";
    }
    REQUIRE_TS(::chmod(script.c_str(), 0755) == 0);

    TargetShardIpcLaunchConfig cfg;
    cfg.mode = BackendIpcMode::Qwen35TargetShard;
    cfg.bin = script;
    cfg.target_path = "/tmp/luce_test_target_shard_target.gguf";
    cfg.gpus = {0};
    cfg.layer_begins = {0};
    cfg.layer_ends = {1};
    cfg.max_ctx = 16;
    cfg.hidden = 4;
    cfg.vocab = 8;
    cfg.max_tokens = 2;
    std::string work_dir = fixture_tmp_path("work");
    std::error_code ec;
    std::filesystem::create_directories(work_dir, ec);
    cfg.work_dir = work_dir;
    TargetShardIpcSession session;
    REQUIRE_TS(session.start(cfg));
    const std::vector<float> activation(4, 1.0f);
    TargetShardForwardRequest req;
    req.base_pos = 0;
    req.n_tokens = 1;
    req.boundary_activation = &activation;
    TargetShardForwardResponse resp;
    REQUIRE_TS(!session.forward(req, resp));
    REQUIRE_TS(!session.active());
    std::remove(script.c_str());
}
#endif
