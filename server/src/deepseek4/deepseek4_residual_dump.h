#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ggml_tensor;

namespace luce::common {

// Binary format for per-layer collapsed block-input residual dumps
// (pre-norm hc_attn_pre equivalent at the last prompt token, float32):
//   [0..3]   magic[4]  = {'L', 'R', 'S', 'D'}
//   [4..7]   version   = 1 (uint32_t LE)
//   [8..11]  n_layers  (uint32_t LE)
//   [12..15] n_embd    (uint32_t LE)
//   [16..]   float32[n_layers * n_embd] in layer order 0 .. n_layers-1
constexpr char     DS4_RESIDUAL_DUMP_MAGIC[4] = {'L', 'R', 'S', 'D'};
constexpr uint32_t DS4_RESIDUAL_DUMP_VERSION  = 1;

struct ResidualDumpHeader {
    char     magic[4];
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_embd;
};
static_assert(sizeof(ResidualDumpHeader) == 16, "ResidualDumpHeader must be 16 bytes");

// Returns the value of LUCE_DUMP_RESIDUALS if set and non-empty, else empty.
std::string deepseek4_residual_dump_path();

// True when LUCE_DUMP_RESIDUALS is set and non-empty.
inline bool deepseek4_residual_dump_enabled() {
    return !deepseek4_residual_dump_path().empty();
}

// Accumulates per-layer collapsed block-input activations (single [n_embd]
// float32 vector per layer, pre-norm) at the last prompt token of a prefill.
struct DeepSeek4ResidualDump {
    int                  n_layers = 0;
    int                  n_embd   = 0;
    std::vector<float>   data;      // [n_layers * n_embd] in layer order
    std::vector<uint8_t> recorded;  // [n_layers]

    void reset(int layers, int embd);
    bool record_layer(int layer, const float * vec, int embd);
    bool record_layer_from_tensor(int layer, const ggml_tensor * tensor, int token_idx);
    bool complete() const;

    // Writes the header and per-layer vectors in layer order to `path`.
    // If `path` is an existing directory or ends with '/' (or '\\'), writes
    // sequential files `residual_000000.bin`, `residual_000001.bin`, ... inside it.
    bool write_to_file(const std::string & path, std::string * err = nullptr) const;
};

// Reads and validates a residual dump file written by DeepSeek4ResidualDump.
bool read_deepseek4_residual_dump(const std::string & path,
                                  ResidualDumpHeader & hdr,
                                  std::vector<float> & data,
                                  std::string * err = nullptr);

}  // namespace luce::common
