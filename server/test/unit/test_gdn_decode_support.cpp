#include "CppUnitTestFramework.hpp"
#include "bench/gdn_decode_support.h"

#include <filesystem>
#include <fstream>
#include <random>

namespace {
struct GdnDecodeSupport {};
namespace fs = std::filesystem;
using namespace gdn_decode_bench;

template <class F> bool rejects(F f) {
    try { f(); return false; } catch (const std::exception &) { return true; }
}

Options options(std::vector<std::string> args) {
    args.insert(args.begin(), "bench_gdn_decode");
    std::vector<char *> argv;
    for (auto & arg : args) argv.push_back(arg.data());
    return parse((int) argv.size(), argv.data());
}

struct Temp {
    fs::path dir;
    Temp() {
        std::random_device rng;
        for (int i = 0; i < 20; ++i) {
            dir = fs::temp_directory_path() / ("luce-gdn-ref-" + std::to_string(rng()));
            if (fs::create_directory(dir)) return;
        }
        throw std::runtime_error("could not create private test directory");
    }
    ~Temp() { std::error_code ec; fs::remove_all(dir, ec); }
    std::string path() const { return (dir / "reference.bin").string(); }
};

void write_reference(const std::string & path) {
    Options o; o.write_reference = path;
    Reference ref(o);
    ref.floats({1.0f, -0.0f, 3.0f});
    ref.finish();
}
}

TEST_CASE(GdnDecodeSupport, cli_bounds_and_modes_are_checked_before_execution) {
    const auto o = options({"--heads", "48", "--key-heads", "16", "--cpu-only",
                            "--state-mode", "mapped_inplace", "--padding", "--shared-gates"});
    CHECK(o.cpu_only && o.check_only && o.padding && o.shared_gates);
    CHECK(rejects([] { options({"--heads", "3", "--key-heads", "2"}); }));
    CHECK(rejects([] { options({"--sequences", "0"}); }));
    CHECK(rejects([] { options({"--samples", "-1"}); }));
    CHECK(rejects([] { options({"--steps", "999999999999999999999999"}); }));
    CHECK(rejects([] { options({"--gates", "typo"}); }));
    CHECK(rejects([] { options({"--padding"}); }));
    CHECK(rejects([] { options({"--seed"}); }));
    CHECK(rejects([] { options({"--write-reference", "a", "--compare-reference", "b"}); }));
}

TEST_CASE(GdnDecodeSupport, references_preserve_exact_bytes_including_signed_zero) {
    Temp temp;
    write_reference(temp.path());
    Options o; o.read_reference = temp.path();
    { Reference ref(o); ref.floats({1.0f, -0.0f, 3.0f}); ref.finish(); }
    CHECK(rejects([&] { Reference ref(o); ref.floats({1.0f, 0.0f, 3.0f}); }));
}

TEST_CASE(GdnDecodeSupport, references_reject_identity_size_and_backend_mismatch) {
    Temp temp;
    write_reference(temp.path());
    Options o; o.read_reference = temp.path();
    CHECK(rejects([&] { auto changed = o; changed.seed++; Reference ref(changed); }));
    CHECK(rejects([&] { auto changed = o; changed.cpu_only = true; Reference ref(changed); }));
    CHECK(rejects([&] { Reference ref(o); ref.floats({1.0f}); }));
}

TEST_CASE(GdnDecodeSupport, references_reject_truncation_trailing_bytes_and_corruption) {
    Temp temp;
    write_reference(temp.path());
    Options o; o.read_reference = temp.path();
    const auto size = fs::file_size(temp.path());
    fs::resize_file(temp.path(), size - 1);
    CHECK(rejects([&] { Reference ref(o); ref.floats({1.0f, -0.0f, 3.0f}); }));
    write_reference(temp.path());
    { std::ofstream out(temp.path(), std::ios::binary | std::ios::app); out.put('x'); }
    CHECK(rejects([&] { Reference ref(o); ref.floats({1.0f, -0.0f, 3.0f}); ref.finish(); }));
    write_reference(temp.path());
    { std::fstream out(temp.path(), std::ios::binary | std::ios::in | std::ios::out);
      out.seekp(-1, std::ios::end); out.put('x'); }
    CHECK(rejects([&] { Reference ref(o); ref.floats({1.0f, -0.0f, 3.0f}); }));
}
