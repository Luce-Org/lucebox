#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdn_decode_bench {
inline void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

struct Options {
    int heads = 48, key_heads = 16, sequences = 1;
    int steps = 3, samples = 100, warmups = 20;
    uint32_t seed = 1729;
    bool raw = true, cpu_only = false, check_only = false;
    bool padding = false, shared_gates = false;
    std::string mode = "direct_inplace", write_reference, read_reference;

    std::string identity() const {
        return "gdn-decode-v1:S128:H" + std::to_string(heads) + ":K" +
            std::to_string(key_heads) + ":B" + std::to_string(sequences) +
            ":T1:" + mode + (raw ? ":raw" : ":plain") +
            ":seed" + std::to_string(seed) + ":steps" + std::to_string(steps) +
            (padding ? ":padding" : "") + (shared_gates ? ":shared" : "");
    }
};

inline uint64_t number(const std::string & text, uint64_t maximum) {
    require(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos,
            "expected a nonnegative decimal integer, got " + text);
    size_t used = 0;
    const auto value = std::stoull(text, &used);
    require(used == text.size() && value <= maximum, "integer exceeds allowed range");
    return value;
}

inline Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu-only") { o.cpu_only = o.check_only = true; continue; }
        if (arg == "--check-only") { o.check_only = true; continue; }
        if (arg == "--padding") { o.padding = true; continue; }
        if (arg == "--shared-gates") { o.shared_gates = true; continue; }
        require(i + 1 < argc, "missing value for " + arg);
        const std::string value = argv[++i];
        if (arg == "--heads") o.heads = (int) number(value, 128);
        else if (arg == "--key-heads") o.key_heads = (int) number(value, 128);
        else if (arg == "--sequences") o.sequences = (int) number(value, 10);
        else if (arg == "--steps") o.steps = (int) number(value, 16);
        else if (arg == "--samples") o.samples = (int) number(value, 100000);
        else if (arg == "--warmups") o.warmups = (int) number(value, 100000);
        else if (arg == "--seed") o.seed = (uint32_t) number(value, UINT32_MAX);
        else if (arg == "--state-mode") o.mode = value;
        else if (arg == "--gates") {
            require(value == "raw" || value == "plain", "--gates must be raw or plain");
            o.raw = value == "raw";
        } else if (arg == "--write-reference") o.write_reference = value;
        else if (arg == "--compare-reference") o.read_reference = value;
        else throw std::runtime_error("unknown option " + arg);
    }
    require(o.heads > 0 && o.key_heads > 0 && o.heads % o.key_heads == 0,
            "positive heads must be divisible by key-heads");
    require(o.sequences > 0 && o.steps > 0 && o.samples > 0, "sequences, steps and samples must be positive");
    require(o.mode == "direct_inplace" || o.mode == "direct_out_of_place" ||
            o.mode == "mapped_inplace", "invalid state mode");
    require(!o.padding || o.mode == "mapped_inplace", "padding requires mapped_inplace");
    require(o.write_reference.empty() || o.read_reference.empty(), "reference read and write are mutually exclusive");
    return o;
}

// Framed exact-byte references, streamed one step at a time. The expected
// lengths come from this fixture, never from untrusted file allocations.
class Reference {
    std::fstream file;
    bool writing = false, active = false;
    void frame(const void * data, size_t size) {
        uint64_t n = size;
        if (writing) {
            file.write(reinterpret_cast<const char *>(&n), sizeof(n));
            file.write(static_cast<const char *>(data), (std::streamsize) size);
        } else {
            uint64_t read_size = 0;
            file.read(reinterpret_cast<char *>(&read_size), sizeof(read_size));
            require(file.good() && read_size == size, "reference frame size/truncation mismatch");
            const char * expected = static_cast<const char *>(data);
            char chunk[65536];
            for (size_t offset = 0; offset < size;) {
                const size_t count = std::min(sizeof(chunk), size - offset);
                file.read(chunk, (std::streamsize) count);
                require(file.good() && std::memcmp(chunk, expected + offset, count) == 0,
                        "baseline reference byte mismatch");
                offset += count;
            }
        }
        require(file.good(), "reference I/O failed");
    }
public:
    Reference(const Options & o) {
        writing = !o.write_reference.empty();
        const std::string path = writing ? o.write_reference : o.read_reference;
        active = !path.empty();
        if (!active) return;
        file.open(path, std::ios::binary | (writing ? std::ios::out | std::ios::trunc : std::ios::in));
        require(file.is_open(), "cannot open reference file");
        const std::string id = o.identity() + (o.cpu_only ? ":CPU_ONLY" : ":GPU");
        const uint32_t endian = 0x01020304;
        frame(&endian, sizeof(endian));
        frame(id.data(), id.size());
    }
    void floats(const std::vector<float> & values) {
        if (active) frame(values.data(), values.size() * sizeof(float));
    }
    void finish() {
        if (!active) return;
        if (writing) { file.flush(); require(file.good(), "reference flush failed"); }
        else require(file.peek() == std::char_traits<char>::eof() && !file.bad(), "reference has trailing bytes or read error");
    }
};

} // namespace gdn_decode_bench
