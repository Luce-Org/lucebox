#include "deepseek4_residual_dump.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

namespace luce::common {

namespace {

std::atomic<uint64_t> g_dir_dump_counter{0};

bool is_directory_target(const std::string & path) {
    if (path.empty()) return false;
    const char back = path.back();
    if (back == '/' || back == '\\') return true;
    struct stat st{};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        return true;
    }
    return false;
}

std::string resolve_dump_output_path(const std::string & path) {
    if (!is_directory_target(path)) return path;
    const uint64_t seq = g_dir_dump_counter.fetch_add(1, std::memory_order_relaxed);
    char name[64];
    std::snprintf(name, sizeof(name), "residual_%06llu.bin",
                  static_cast<unsigned long long>(seq));
    const char back = path.back();
    if (back == '/' || back == '\\') {
        return path + name;
    }
    return path + "/" + name;
}

}  // namespace

std::string deepseek4_residual_dump_path() {
    const char * raw = std::getenv("LUCE_DUMP_RESIDUALS");
    if (!raw || !*raw) return {};
    return std::string(raw);
}

void DeepSeek4ResidualDump::reset(int layers, int embd) {
    if (layers <= 0 || embd <= 0) {
        n_layers = 0;
        n_embd   = 0;
        data.clear();
        recorded.clear();
        return;
    }
    n_layers = layers;
    n_embd   = embd;
    data.assign(static_cast<size_t>(layers) * static_cast<size_t>(embd), 0.0f);
    recorded.assign(static_cast<size_t>(layers), 0);
}

bool DeepSeek4ResidualDump::record_layer(int layer, const float * vec, int embd) {
    if (!vec || layer < 0 || layer >= n_layers || embd != n_embd || n_embd <= 0) {
        return false;
    }
    float * dst = data.data() + static_cast<size_t>(layer) * static_cast<size_t>(n_embd);
    std::memcpy(dst, vec, static_cast<size_t>(n_embd) * sizeof(float));
    recorded[static_cast<size_t>(layer)] = 1;
    return true;
}

bool DeepSeek4ResidualDump::record_layer_from_tensor(int layer,
                                                     const ggml_tensor * tensor,
                                                     int token_idx) {
    if (!tensor || layer < 0 || layer >= n_layers || n_embd <= 0) {
        return false;
    }
    if (tensor->type != GGML_TYPE_F32 ||
        tensor->ne[0] != static_cast<int64_t>(n_embd) ||
        token_idx < 0 ||
        token_idx >= tensor->ne[1] ||
        tensor->nb[0] != sizeof(float)) {
        return false;
    }
    const size_t offset = static_cast<size_t>(token_idx) * tensor->nb[1];
    const size_t bytes  = static_cast<size_t>(n_embd) * sizeof(float);
    float * dst = data.data() + static_cast<size_t>(layer) * static_cast<size_t>(n_embd);

    if (tensor->buffer != nullptr) {
        ggml_backend_tensor_get(tensor, dst, offset, bytes);
    } else if (tensor->data != nullptr) {
        std::memcpy(dst, static_cast<const uint8_t *>(tensor->data) + offset, bytes);
    } else {
        return false;
    }
    recorded[static_cast<size_t>(layer)] = 1;
    return true;
}

bool DeepSeek4ResidualDump::complete() const {
    if (n_layers <= 0 || n_embd <= 0) return false;
    if (recorded.size() != static_cast<size_t>(n_layers)) return false;
    if (data.size() != static_cast<size_t>(n_layers) * static_cast<size_t>(n_embd)) {
        return false;
    }
    for (uint8_t flag : recorded) {
        if (flag == 0) return false;
    }
    return true;
}

bool DeepSeek4ResidualDump::write_to_file(const std::string & path, std::string * err) const {
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    if (path.empty()) {
        return fail("residual dump output path is empty");
    }
    if (!complete()) {
        return fail("residual dump is incomplete (missing one or more layers)");
    }

    const std::string target_path = resolve_dump_output_path(path);
    FILE * fp = std::fopen(target_path.c_str(), "wb");
    if (!fp) {
        return fail("failed to open residual dump output file: " + target_path);
    }

    ResidualDumpHeader hdr{};
    std::memcpy(hdr.magic, DS4_RESIDUAL_DUMP_MAGIC, sizeof(hdr.magic));
    hdr.version  = DS4_RESIDUAL_DUMP_VERSION;
    hdr.n_layers = static_cast<uint32_t>(n_layers);
    hdr.n_embd   = static_cast<uint32_t>(n_embd);

    const bool ok_hdr = std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1;
    const bool ok_dat = ok_hdr &&
        (std::fwrite(data.data(), sizeof(float), data.size(), fp) == data.size());
    const bool ok_close = std::fclose(fp) == 0;
    if (!ok_hdr || !ok_dat || !ok_close) {
        return fail("failed to write residual dump file: " + target_path);
    }
    return true;
}

bool read_deepseek4_residual_dump(const std::string & path,
                                  ResidualDumpHeader & hdr,
                                  std::vector<float> & data,
                                  std::string * err) {
    auto fail = [&](const std::string & msg) {
        if (err) *err = msg;
        return false;
    };
    hdr = ResidualDumpHeader{};
    data.clear();

    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        return fail("failed to open residual dump file: " + path);
    }

    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        std::fclose(fp);
        return fail("truncated residual dump header: " + path);
    }
    if (std::memcmp(hdr.magic, DS4_RESIDUAL_DUMP_MAGIC, sizeof(hdr.magic)) != 0) {
        std::fclose(fp);
        return fail("invalid residual dump magic in: " + path);
    }
    if (hdr.version != DS4_RESIDUAL_DUMP_VERSION) {
        std::fclose(fp);
        return fail("unsupported residual dump version in: " + path);
    }
    if (hdr.n_layers == 0 || hdr.n_embd == 0) {
        std::fclose(fp);
        return fail("invalid residual dump dimensions in: " + path);
    }

    const size_t count = static_cast<size_t>(hdr.n_layers) * static_cast<size_t>(hdr.n_embd);
    data.resize(count);
    if (std::fread(data.data(), sizeof(float), count, fp) != count) {
        std::fclose(fp);
        data.clear();
        return fail("truncated residual dump payload: " + path);
    }

    // Ensure no trailing garbage bytes.
    uint8_t extra = 0;
    if (std::fread(&extra, 1, 1, fp) != 0) {
        std::fclose(fp);
        data.clear();
        return fail("unexpected trailing bytes in residual dump: " + path);
    }
    std::fclose(fp);
    return true;
}

}  // namespace luce::common
