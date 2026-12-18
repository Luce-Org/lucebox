// CPU-only contract tests. Device discovery is intercepted, never performed.
#include "pflash/qwen35_drafter.h"
#include "luce.h"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>
using namespace luce::common;
static int failures = 0, discoveries = 0;
static void check(bool ok, const char * message) {
    std::cout << (ok ? "PASS " : "FAIL ") << message << '\n';
    failures += !ok;
}
extern "C" size_t __wrap_ggml_backend_dev_count() { ++discoveries; return 0; }
static bool unavailable() {
    return std::string(luce_last_error()).find("not available in the Vulkan launcher") != std::string::npos;
}
static std::string identity(const std::string & path, const struct stat & s) {
    return path + "@" + std::to_string(s.st_size) + ":" + std::to_string(s.st_mtim.tv_sec) + "." +
        std::to_string(s.st_mtim.tv_nsec) + ":" + std::to_string(s.st_ctim.tv_sec) + "." +
        std::to_string(s.st_ctim.tv_nsec) + ":" + std::to_string(s.st_ino);
}
int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    DrafterContext ctx;
    for (int i = 0; i < 3; ++i) {
        set_last_error("stale");
        check(!load_drafter("unused.gguf",999,0,ctx) && unavailable(), "load fails explicitly before device discovery");
        check(discoveries == 0 && !ctx.backend && !ctx.state && !ctx.loaded && ctx.gpu == -1,
              "failed load leaves no device or drafter ownership");
        set_last_error("stale");
        check(!load_qwen35_drafter("unused.gguf",ctx) && unavailable(), "direct Qwen drafter load diagnoses unavailable");
        set_last_error("stale");
        check(drafter_score_and_compress(ctx,{1,2},0.5f).empty() && unavailable(), "public scoring fails explicitly");
        luce::pflash::PFlashSelectionConfig config;
        set_last_error("stale");
        check(qwen35_drafter_score_and_compress(ctx,{1,2},0.5f,32,8,13,2,config,{}).empty() && unavailable(),
              "direct scoring fails explicitly");
        free_drafter(ctx); free_drafter(ctx);
        check(!ctx.backend && !ctx.state && !ctx.loaded && ctx.path.empty(), "repeated cleanup is safe");
    }
    const std::string path = std::string(argv[1])+"/identity.bin", moved = path+".old";
    check(pflash_file_identity("").empty(), "unset identity is empty");
    check(pflash_file_identity(path+".missing") == path+".missing", "missing identity retains path");
    { std::ofstream f(path); f << "old"; }
    FILE * f = std::fopen(path.c_str(),"rb");
    if (!f) return 2;
    struct stat s{}; fstat(fileno(f), &s);
    check(pflash_file_identity(path) == identity(path,s), "identity preserves upstream stat format");
    std::rename(path.c_str(),moved.c_str());
    { std::ofstream replacement(path); replacement << "replacement"; }
    fstat(fileno(f), &s);
    check(pflash_file_identity_from_fd(path,fileno(f)) == identity(path,s), "open descriptor identity survives pathname replacement");
    check(pflash_file_identity_from_fd(path,fileno(f)) != pflash_file_identity(path), "descriptor is not silently re-statted by pathname");
    check(pflash_file_identity_from_fd(path,-1) == pflash_file_identity(path), "invalid descriptor falls back like upstream");
    std::fclose(f); std::remove(path.c_str()); std::remove(moved.c_str());
    return failures ? 1 : 0;
}
