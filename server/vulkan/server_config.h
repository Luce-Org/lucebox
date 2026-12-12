#pragma once
#include "startup_policy.h"
#include "server/http_server.h"

namespace luce::common {
// Keep launcher defaults in one exercised seam; no device/model work here.
inline ServerConfig vulkan_server_config(const std::string & path, const std::string & arch,
                                        int port, int ctx, int chunk, const VulkanChatTemplate & chat_template) {
    const bool lfm = vulkan_model(arch) == VulkanModel::Lfm2Moe;
    ServerConfig cfg;
    cfg.host = "127.0.0.1"; cfg.port = port;
    cfg.model_name = lfm ? "lfm2.5-8b-a1b-vulkan" : "qwen2.5-vulkan";
    cfg.model_path = path; cfg.arch = arch;
    cfg.runtime_backend = lfm ? "native_lfm2_vulkan" : "native_qwen2_vulkan";
    cfg.target_device = "vulkan:0"; cfg.kv_cache_k = "f16"; cfg.kv_cache_v = "f16";
    cfg.max_ctx = ctx; cfg.chunk = chunk;
    cfg.prefix_cache_cap = 0; cfg.prefill_cache_cap = 0; cfg.shared_prefix = SharedPrefixMode::off;
    cfg.decode_kv_offload_bytes = 0; cfg.default_max_tokens = 1024;
    cfg.max_tokens = 1024; cfg.hard_limit_reply_budget = 0;
    cfg.sampler_defaults.temperature = 0;
    cfg.chat_template_src = chat_template.source;
    cfg.chat_template_path = chat_template.path;
    return cfg;
}
} // namespace luce::common
