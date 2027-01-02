// luce_server — native C++ HTTP server for luce::common.
//
// Owns the target ModelBackend directly, while optional draft/PFlash IPC
// paths can be used for mixed-backend placement. Benefits:
//   - Immediate client-disconnect cancellation (via send() failure)
//   - Lower latency (no IPC overhead)
//   - Single binary deployment
//
// Usage:
//   luce_server <model.gguf> [--draft <draft.gguf>] [--port 8080]
//                              [--host 0.0.0.0] [--max-ctx 131072]
//                              [--max-tokens 4096] [--target-device auto:0]
//   luce_server <moss-image.gguf> --text-encoder <Qwen3.5-9B.gguf> [--text-encoder-device hip:N] [--standby]
//                                 [--port 8080]

#include "http_server.h"
#include "admission.h"
#include "chat_template.h"
#include "launch_profiles.h"
#include "luce.h"
#include "model_card.h"
#include "common/backend_factory.h"
#include "muse_glimmer/muse_glimmer_backend.h"
#include "cluster/cluster_config.h"
#include "cluster/cluster_head_backend.h"
#include "cluster/cluster_worker_main.h"
#include "common/chain_rollback_policy.h"
#include "common/gguf_inspect.h"
#include "gguf.h"
#include "common/layer_split_utils.h"
#include "common/lora.h"
#include "common/model_capabilities.h"
#include "common/paged_attention_config.h"
#include "common/spark_corpus.h"
#include "common/moe_routing_collector.h"
#include "common/moe_hybrid_routing_stats.h"
#include "common/platform_env.h"
#include "common/peer_access.h"
#include "common/specla_mode.h"
#include "engine/luce_engine.h"
#include "placement/pflash_placement.h"
#include "pflash/pflash_drafter.h"
#include "pflash/pflash_selection.h"
#include "pflash/pflash_seg_reranker.h"
#include "placement/draft_residency.h"
#include "placement/device_select.h"
#include "placement/kfd_topology.h"
#include "kvflash_pager.h"
#include "kv_quant.h"
#include "swap_group.h"
#ifdef LUCE_MOSS_IMAGE
#include "moss_image/image_server.h"
#include "moss_image/pipeline.h"
#endif

#include <filesystem>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace luce::common;

// Global server pointer for signal handling.
static HttpServer * g_server = nullptr;

static void signal_handler(int sig) {
    (void)sig;
    if (g_server) {
        g_server->request_stop();
    }
}

static bool parse_double_list(const char * value, std::vector<double> & out) {
    out.clear();
    if (!value || !*value) return false;
    const char * p = value;
    while (*p) {
        char * end = nullptr;
        double v = std::strtod(p, &end);
        if (end == p) return false;
        out.push_back(v);
        if (*end == '\0') return true;
        if (*end != ',') return false;
        p = end + 1;
        if (!*p) return false;
    }
    return !out.empty();
}

// Parses a non-negative MiB count into bytes; rejects values that do not
// fit in addressable memory.
static bool parse_mib(const char * value, size_t & out_bytes) {
    const char * end = value + std::strlen(value);
    uint64_t mib = 0;
    const auto parsed = std::from_chars(value, end, mib);
    constexpr uint64_t bytes_per_mib = 1024ull * 1024ull;
    if (parsed.ec != std::errc{} || parsed.ptr != end ||
        mib > (uint64_t)std::numeric_limits<size_t>::max() / bytes_per_mib) {
        return false;
    }
    out_bytes = (size_t)(mib * bytes_per_mib);
    return true;
}

// parse_mib, or `auto_bytes` for the literal "auto".
static bool parse_mib_or_auto(const char * value, size_t auto_bytes,
                              size_t & out_bytes) {
    if (std::strcmp(value, "auto") == 0) {
        out_bytes = auto_bytes;
        return true;
    }
    return parse_mib(value, out_bytes);
}

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s <model.gguf> [options]\n"
        "       %s --list-devices [model.gguf]\n"
        "\n"
        "Options:\n"
        "  --profile <name>    Apply a launch profile from the model cards\n"
        "                      (share/model_cards). A single model gets the\n"
        "                      first of its card's default profiles whose\n"
        "                      qualified GPUs, with the memory it needs, are\n"
        "                      the first visible ones; none applies no\n"
        "                      profile. Explicit flags, --no-<flag>\n"
        "                      (leaves a profile flag out) and already-set\n"
        "                      environment variables take precedence.\n"
        "  --model <path>      Begin a model block; set placement with --target-device.\n"
        "  --load-balancing    Enable primary-first fallback (disabled by default).\n"
        "  --load-balancing-primary-gpu <backend:gpu> Select the primary model by its target device.\n"
        "                      Defaults to the first block; request model names\n"
        "                      do not change generation routing.\n"
        "  --draft <path>       Draft model for speculative decode (DFlash for Qwen,\n"
        "                       Gemma and Laguna; DSpark for DeepSeek4; MTP for Qwen4Exp).\n"
        "                       Qwen4Exp auto-discovers <model repo>/MTP/mtp-*.gguf.\n"
        "  --no-draft           Disable draft model and speculative decoding (target only)\n"
        "  --lora <path>        GGUF LoRA adapter to apply at inference time (repeatable;\n"
        "                       qwen35/gemma4/deepseek4 single-device or layer-split, plus\n"
        "                       single-device qwen35moe, qwen3, qwen4exp, deepseek41, inkling2)\n"
        "  --lora-scale <float> LoRA adapter scale multiplier (default: 1.0; applies to\n"
        "                       the preceding --lora, or as default when given before --lora)\n"
        "  --ple <path>         Standalone per-layer n-gram (engram) table GGUF (qwen4exp)\n"
        "  --mmproj <path>      Vision projector GGUF: enables image input (Qwen3.5/3.8/4, DS4V, NemoChonk, MuseGlimmer)\n"
        "  --mmproj-device hip:N  Run the image encoder on another GPU (DS4V one-GPU layout, NemoChonk, MuseGlimmer)\n"
        "  --max-request-images <N> Max images per request (default: 16; 0 = unlimited;\n"
        "                       larger image-heavy requests use more encoder scratch, image\n"
        "                       tokens, and prefill time for concurrent text streams)\n"
        "  --text-encoder <path> Qwen3.5-9B GGUF for a moss-image (text-to-image) model,\n"
        "                       served with the images API; --host, --port and\n"
        "                       --model-name apply to it\n"
        "  --text-encoder-device hip:N  Run the moss-image text encoder on another GPU\n"
        "  --standby            moss-image: share the GPU with another model. The weights\n"
        "                       wait in host memory and the server gives its GPU memory\n"
        "                       back on request (POST /memory/release, /memory/load)\n"
        "  --port <N>           Listen port (default: 8080)\n"
        "  --swap-group <dir>   Take turns on shared GPUs with the other servers started\n"
        "                       with this directory: a request to this model asks the\n"
        "                       servers holding its GPUs to release them, then loads it\n"
        "                       back (GET/POST /v1/residency; docs/specs/model-swap.md)\n"
        "  --swap-start <released|resident>  With --swap-group: release the GPUs a peer\n"
        "                       may need once loaded (default: resident)\n"
        "  --host <addr>        Bind address (default: 0.0.0.0)\n"
        "  --max-ctx <N|auto>   Max context length (default: 8192). auto: the model's\n"
        "                       trained context, lowered to what the devices hold\n"
        "                       (Qwen3.8-Flash-Next, Qwen4)\n"
        "  --max-tokens <N>     Default max output tokens (legacy alias for\n"
        "                       --default-max-tokens; loses to --default-max-tokens\n"
        "                       when both are passed)\n"
        "  --target-device <backend:gpu|auto>\n"
        "                                 Target device (default: auto:0, the first\n"
        "                                 GPU). auto skips GPUs another process\n"
        "                                 computes on and sizes by free memory: a\n"
        "                                 discrete GPU that holds the model, else\n"
        "                                 the model's multi-GPU technique over all\n"
        "                                 free GPUs (DeepSeek4 expert parallel,\n"
        "                                 others layer split; not with --profile),\n"
        "                                 else one GPU that holds it; see\n"
        "                                 --list-devices. Env: LUCE_TARGET_DEVICE\n"
        "  --draft-device <backend:gpu>   Draft device (default: auto:0; DeepSeek4\n"
        "                                 and --target-device auto: the target GPU)\n"
        "  --expert-device <backend:gpu>  DeepSeek4, Qwen3.8-Flash-Next, Qwen4, Inkling2,\n"
        "                                 NemoChonk: keep dense work and hot/replica experts on\n"
        "                                 the target and run remaining/split routed experts on this GPU\n"
        "  --draft-ipc-bin <path>         Remote backend IPC daemon for mixed backends\n"
        "  --draft-ipc-work-dir <path>    Remote draft IPC scratch directory\n"
        "  --draft-ipc-ring-cap <N>       Remote draft feature ring capacity\n"
        "  --draft-block-size <N>         Dense Qwen DFlash proposal/verify width\n"
        "                                 (2..2x checkpoint metadata, max 32; default:\n"
        "                                 metadata. e.g. 16 on the block-8 DFlash2)\n"
        "  --draft-swa <N>                Draft sliding-window attention size (0=off; e.g.\n"
        "                                 2048 for unsloth Qwen3.6 targets, per server/README.md.\n"
        "                                 Env: LUCE_DRAFT_SWA)\n"
        "  --target-shard-ipc-bin <path>  Remote target shard IPC daemon for mixed target split\n"
        "  --target-shard-ipc-work-dir <path>  Remote target shard IPC scratch directory\n"
        "  --target-devices <list>        Target devices, e.g. cuda:0,cuda:1\n"
        "  --target-split-mode <mode>     Multi-GPU mode: layer (default) or tensor\n"
        "  --target-layer-split <weights>  Reserved layer-split weights\n"
        "  --target-split-fast-rollback   Opt in to exact F32 checkpoints for local\n"
        "                                 qwen35 layer splits (extra VRAM; env:\n"
        "                                 LUCE_SPLIT_FAST_ROLLBACK=1)\n"
        "  --peer-access        Enable peer access for multi-GPU placement\n"
        "  --chunk <N>          Chunked-prefill chunk size (default: 512; qwen4exp memory-sized)\n"
        "  --ds4-fused-decode   Enable DeepSeek4 single-graph GPU decode\n"
        "  --ds4-fused-verify-f16-kv\n"
        "                       Reuse F16 MLA cache in batched DeepSeek4 verification\n"
        "  --ds4-expert-top-k <N>\n"
        "                       Keep and renormalize the highest-ranked N routed experts\n"
        "                       (0=model default; single-device DeepSeek4 only)\n"
        "  --verify-expert-budget <N>\n"
        "                       Cap unique cold/streamed experts per layer during speculative\n"
        "                       verification while keeping root tokens exact (0=off; DeepSeek4/4.1 only)\n"
        "  --expert-placement <FILE>\n"
        "                       Expert placement. DeepSeek4: per-expert owner, primary GPU,\n"
        "                       secondary GPU or streamed from the model file (JSON, see\n"
        "                       docs/DS41.md). Qwen3.8-Flash-Next with --expert-device:\n"
        "                       routing-stats CSV; its most-routed experts, up to\n"
        "                       LUCE_EXPERT_BUDGET_MB (default 8192), run on the target.\n"
        "                       Alias: --ds4-expert-placement\n"
        "  --ds4-router-bias <FILE>\n"
        "                       Add f32 [n_layer][n_expert] to the routing selection bias\n"
        "  --ds4-protected-experts <FILE>\n"
        "                       Experts that keep a token's native routing and stay on\n"
        "                       the primary GPU (JSON {\"layer\": [ids]})\n"
        "  --ds4-prefill <mode> DeepSeek4 prefill: exact, dense, or sparse\n"
        "                       (default: exact; dense/sparse are experimental\n"
        "                       and may change generated tokens)\n"
        "  --cluster-rank <r>           This box's rank in [0, N); rank 0 serves HTTP\n"
        "  --cluster-size <N>           Number of ranks (2..8)\n"
        "  --cluster-dense-rank <0|-1>  Mixed pair: 0 makes rank 0 (the head and only sampler)\n"
        "                               own all attention and the whole shared expert; other\n"
        "                               ranks hold routed experts only and need no\n"
        "                               --expert-device (default: -1 = matched pair)\n"
        "  --cluster-head <host:port>   Control endpoint; rank 0 binds, workers connect\n"
        "  --cluster-ifname <if>        RoCE interface -> NCCL_SOCKET_IFNAME\n"
        "  --cluster-ib-hca <hca[:port]>  RDMA device -> NCCL_IB_HCA\n"
        "  --cluster-gid-index <n>      RoCE v2 GID index -> NCCL_IB_GID_INDEX\n"
        "  --cluster-expert-placement uniform|balanced|<file.json>\n"
        "                               Rank of every routed expert (same file on every rank)\n"
        "  --cluster-shared-expert replicate|shard  (default: shard)\n"
        "  --cluster-allreduce-dtype f32|bf16|auto  (default: auto = f32)\n"
        "  --cluster-timeout-ms <ms>    Collective/control watchdog (default: 30000)\n"
        "  --cluster-replicate-hot <k>  Replicate each layer's k hottest experts on every rank\n"
        "  --cluster-selftest           Bootstrap, run the collective self-test, exit\n"
        "  --fa-window <N>     Flash-attention sliding window (default: 0=full).\n"
        "                       WARNING: >0 drops system prompt / tool definitions\n"
        "                       from attention at long contexts. Use 0 for tools.\n"
        "  --paged-attention   Use paged autoregressive decode for dense Qwen3.5,\n"
        "                       Qwen3.6, Qwen3.8, and Muse Glimmer targets with\n"
        "                       16-token blocks, or DeepSeek4 targets with 128-token\n"
        "                       blocks.\n"
        "  --routing-queue-limit <N> Maximum waiting auto requests (default: 32)\n"
        "  --queue-limit <N>   Requests that may wait while every slot is busy;\n"
        "                       past them a request gets 503 with Retry-After\n"
        "                       before it is tokenized (default: no limit;\n"
        "                       0: refuse while every slot is taken or promised).\n"
        "                       One model only.\n"
        "  --decode-kv-offload-mb <auto|N> RAM budget for active KV suspension (default: auto)\n"
        "                              N is MiB; 0 disables.\n"
        "  --max-concurrency <N>  Maximum concurrent decode sequences (1..10)\n"
        "                         (default: 1; qwen4exp/nemochonk: 2..10 full-cache slots;\n"
        "                          other models: N > 1 enables paged attention)\n"
        "  --admission-coalesce-ms <N>  Idle-to-busy batching window\n"
        "                               (default: 20; 0 disables)\n"
        "  --shared-prefix-wait-min-tokens <N>  A prompt that starts with a\n"
        "                               prefix another request is saving waits\n"
        "                               for it when it is N+ tokens longer than\n"
        "                               what it can restore (default: 512; 0 off)\n"
        "  --thinking-loop-repeats <N>  Continuous batching: close thinking once one\n"
        "                               64-token span of it has appeared N >= 2 times\n"
        "                               (default: 0, off; 6 closes greedy spirals)\n"
        "  --thermal-hint-file <path>  Write the engine's thermal hint (seconds of\n"
        "                       full-power work ahead, phase, queue) to <path> every\n"
        "                       --thermal-hint-interval-ms for the box fan controller.\n"
        "                       The same hint is always served at GET /v1/lucebox/thermal.\n"
        "  --thermal-hint-interval-ms <N>  Hint write period (default: 1000; 100-10000)\n"
        "  --kv-pool-tokens <N> Total paged K/V pool shared by all\n"
        "                       --max-concurrency slots, in tokens\n"
        "                       By default, Qwen sizes the pool from available device\n"
        "                       memory. DeepSeek4 reserves --max-ctx per slot.\n"
        "  --model-name <name>  Model name for /v1/models (default: luce)\n"
        "  --prefix-cache-slots <N>  Prefix cache slots (default: 32, 0 disables)\n"
        "  --prefix-cache-max-mib <auto|MiB>\n"
        "                       Resident RAM limit for prefix snapshots (default:\n"
        "                       auto = three snapshots at --max-ctx, at most 1/4 of\n"
        "                       available memory; 0 unlimited). Qwen and DeepSeek4\n"
        "                       single-sequence only (not DeepSeek4 mixed-backend\n"
        "                       splits): other backends stay unlimited under auto\n"
        "                       and reject an explicit limit\n"
        "  --concurrent-prefix-cache-max-mib <MiB>\n"
        "                       Resident RAM limit for copied concurrent paged\n"
        "                       checkpoints (default: auto = 2 x --max-concurrency + 1\n"
        "                       checkpoints at --max-ctx, at least 4096 MiB; above\n"
        "                       that at most 1/4 of available memory; 0 unlimited)\n"
        "  --agent-turn-cache   When the next request renders a tool-call turn\n"
        "                       with other tokens, prefill it into the prefix\n"
        "                       cache while idle. Default: on with one sequence at\n"
        "                       a time and prefix slots; elsewhere asking for it\n"
        "                       fails the launch\n"
        "  --no-agent-turn-cache Turn that replay off\n"
        "  --no-tool-checks    Serve chat requests with tools without the tool-use\n"
        "                       checks (rules, re-plan, final self-check; default: on)\n"
        "  --prefill-cache-slots <N> Full prompt/prefill cache slots (default: 0)\n"
        "  --fast-rollback     Enable speculative fast rollback (default: on)\n"
        "  --no-fast-rollback  Disable speculative fast rollback, even with --ddtree\n"
        "  --specla            Enable speculative linear-attention verification\n"
        "                       when supported (Qwen3.6 uses DDTree automatically)\n"
        "  --specla-top-k <K>  SpecLA draft-tree width (default: 4)\n"
        "  --ddtree             Enable DDTree speculative decode\n"
        "  --ddtree-budget <N>  DDTree budget (default: 22)\n"
        "  --budget <N>         Alias for --ddtree-budget (<=0 disables speculative decode)\n"
        "  --ddtree-tau <T>     Confidence margin on cumulative log-prob\n"
        "                       (default: 6 with --specla; otherwise off)\n"
        "  --spec-verify <mode> Sampled speculative verification: standard (default),\n"
        "                       ze (exact zero-entropy), mze (monotone turbo)\n"
        "  --verify-width <N>   laguna chain spec verify width (default: base 8,\n"
        "                       trimmed per step by drafter confidence; N = fixed base)\n"
        "                       Qwen4Exp: 0=adaptive k=1..7 (default), 1=off,\n"
        "                       2..8=fixed k=1..7; width includes the seed token.\n"
        "  --adaptive-experts [tau]  MoE expert-count gating on verify batches\n"
        "                       (near-lossless; default tau 0.80 when passed)\n"
        "  --no-cors            Disable CORS headers\n"
        "  --think-max-tokens <N>     Phase-1 reasoning cap when a request opts in\n"
        "                             via thinking:{type:enabled} (default: 15488 =\n"
        "                             default_max_tokens - hard_limit_reply_budget;\n"
        "                             may be raised by share/model_cards/<name>.json)\n"
        "  --default-max-tokens <N>   Combined cap when request omits max_tokens\n"
        "                             (default: 16000, matches antirez/ds4 ds4_eval.c;\n"
        "                             may be raised by share/model_cards/<name>.json)\n"
        "  --hard-limit-reply-budget <N>\n"
        "                             Level 2 force-close: when this many tokens\n"
        "                             remain (of the combined cap), inject </think>\n"
        "                             so the model gets that budget to write the\n"
        "                             visible answer. Mirrors ds4_eval.c's\n"
        "                             hard_limit_reply_budget. 0 disables. (default: 4096)\n"
        "  --reasoning-effort <tier>       Default reasoning effort when a request omits one\n"
        "                                  (none, low, medium, high, x-high, max; default: model)\n"
        "  --reasoning-effort-low <N>      Phase-1 budget when request asks effort=low\n"
        "  --reasoning-effort-medium <N>   Phase-1 budget when request asks effort=medium\n"
        "  --reasoning-effort-high <N>     Phase-1 budget when request asks effort=high\n"
        "  --reasoning-effort-x-high <N>   Phase-1 budget when request asks effort=x-high\n"
        "  --reasoning-effort-max <N>      Phase-1 budget when request asks effort=max\n"
        "                                  Defaults come from share/model_cards/<name>.json;\n"
        "                                  see docs/specs/thinking-budget.md §3.\n"
        "\n"
        "KV cache:\n"
        "  --cache-type-k <type>  KV cache K type (f16,bf16,q4_0,q4_1,q5_0,q5_1,q8_0,tq3_0)\n"
        "  --cache-type-v <type>  KV cache V type (same choices as above)\n"
#ifdef GGML_USE_HIP
        "                         Default: q4_0 (HIP builds; tq3_0 fattn unsupported)\n"
#else
        "                         Default: per model family (laguna q8_0, else q4_0)\n"
#endif
        "  --kvflash <tokens|auto>       Enable bounded KV residency\n"
        "  --kvflash-policy <policy>     drafter or lru (default: drafter; mode 5 PFlash v3 on qwen35)\n"
        "  --kvflash-tau <N>             Non-qwen35 drafter-policy decode reselect interval (default: 64)\n"
        "\n"
        "PFlash (speculative prefill compression):\n"
        "  --pflash on|off|auto        Compress prompts from --prefill-threshold\n"
        "                              tokens (default: auto, on when\n"
        "                              --prefill-drafter and all four PFlash\n"
        "                              components are available: scoring head,\n"
        "                              segment probe, request probe, and segment\n"
        "                              reranker). Sibling GGUFs beside\n"
        "                              PFLASH_SCORING_HEAD_GGUF are auto-discovered.\n"
        "                              If any component is missing, PFlash cannot\n"
        "                              be selected.\n"
        "  --prefill-threshold <N>     Droppable tokens a message needs to be paged,\n"
        "                              or messages of 2048+ together (default:\n"
        "                              8192, the release profile)\n"
        "  --prefill-keep-ratio <F>    Fraction of tokens to keep (default: the\n"
        "                              release curve)\n"
        "  --prefill-curve T:R [T:R ...]  Piecewise keep-ratio curve over\n"
        "                              (token,ratio) breakpoints; linear interp.\n"
        "                              Overrides --prefill-keep-ratio. Example:\n"
        "                              10000:0.5 40000:0.2 100000:0.1 (quoted\n"
        "                              as one argument works the same)\n"
        "                              Neither flag: the release curve\n"
        "                              8192:0.450 16384:0.350 32768:0.270\n"
        "                              65536:0.260 120000:0.240\n"
        "  --prefill-drafter <path>    Drafter GGUF for compression (Qwen3.5-0.8B)\n"
        "  --prefill-skip-park         Skip park/unpark (for >=32GB GPUs)\n"
        "  --prefill-drafter-device <backend:gpu>\n"
        "                              Score on this device (default: the\n"
        "                              --draft-device). On another GPU than the\n"
        "                              target, nothing is reserved or parked on it\n"
        "  --draft-residency auto|persistent|request-scoped\n"
        "                         Drafter lifetime policy (default: auto)\n"
        "  --lazy-draft                Legacy alias for --draft-residency=request-scoped\n"
        "\n"
        "PFlash upstream proxy (forward compressed prompt to a backend):\n"
        "  --prefill-upstream-base <URL>   OpenAI-compatible upstream. Compressed\n"
        "                              requests POST the raw prompt to\n"
        "                              <URL>/v1/completions; uncompressed pass\n"
        "                              through to <URL>/v1/chat/completions.\n"
        "  --prefill-upstream-key <KEY>    Bearer token for the upstream.\n"
        "  --prefill-upstream-model <NAME> Model name on forwarded requests.\n"
        "\n"
        "Disk KV cache:\n"
        "  --kv-cache-dir <path>|off   Directory for the on-disk KV session cache\n"
        "                              (default: $XDG_CACHE_HOME/lucebox/kv-cache, else\n"
        "                              ~/.cache/lucebox/kv-cache; off disables it)\n"
        "                              On Windows: %LOCALAPPDATA%/lucebox/kv-cache\n"
        "  --no-kv-cache               Same as --kv-cache-dir off\n"
        "  --kv-cache-budget <MB>      Max disk usage in MB, hard cap with LRU eviction,\n"
        "                              clamped to the free space (default: 131072 = 128 GB)\n"
        "  --kv-cache-ttl <hours>      Delete snapshots unused for this long (default: 72, 0 = never)\n"
        "  --kv-cache-shutdown-flush <s>  Max seconds a graceful shutdown spends writing\n"
        "                              RAM snapshots to disk (default: 120, -1 = no limit)\n"
        "  --kv-cache-min-tokens <N>   Min tokens to persist (default: 512)\n"
        "  --kv-cache-cold-max <N>     A session's disk files keep their ancestors up to\n"
        "                              N tokens, the shared head (default: 10240)\n"
        "  --disk-prefix-cache off|full|N\n"
        "                              Default disk prefix-cache policy (default: full).\n"
        "                              A plain N caches the first N prompt tokens.\n"
        "                              Needs RAM prefix slots to write new entries.\n"
        "  --shared-prefix auto|freeze|off\n"
        "                              The tools and system prompt a client repeats in\n"
        "                              every request (default: auto). auto captures it\n"
        "                              where requests agree, freeze keeps the known cuts\n"
        "                              still (benchmarks), off is plain prefix caching.\n"
        "\n"
        "Chat template (optional, overrides the model-family renderer):\n"
        "  --chat-template-file <path>  Load a Jinja chat template file.\n"
        "                               Receives structured tool calls and schemas.\n"
        "                               An empty file is ignored.\n"
        "  --chat-codec <name>          Render the model's official template to tokens\n"
        "                               (qwen4: Qwen4; qwen3.8: Qwen3.8 27B and\n"
        "                               Flash-Next; qwen3.6: Qwen3.6; qwen3.5: Qwen3.5;\n"
        "                               deepseek4.1, deepseek4: DeepSeek V4.1 and V4 Flash;\n"
        "                               inkling2: Inkling 2; muse-glimmer: Muse Glimmer 1.5;\n"
        "                               nemochonk: Mistral 5 Nano).\n"
        "                               Default: the\n"
        "                               model card's codec, else the arch's; none: the\n"
        "                               built-in renderer (Gemma 4, Laguna and\n"
        "                               BailingMoE3 only).\n"
        "\n"
        "MoE expert placement:\n"
        "  --spark                      Enable self-tuning hot/cold expert placement\n"
        "  --spark-slots <N>            Explicit expert-cache slots per layer\n"
        "  --spark-vram <GiB>           Total VRAM target (default: whole card)\n"
        "\n"
        "Expert routing analysis:\n"
        "  --freq                       Enable expert frequency tracking + print analysis at shutdown\n"
        "  --collect-routing <path>     Log binary routing data (hidden states + expert IDs)\n"
        "                               for offline predictor training\n"
        "\n", prog, prog);
}

// Own everything borrowed by a model's HTTP/scheduler context. Shutdown must
// join the worker and client users before releasing backend or tokenizer state.
struct LoadedModel {
    Tokenizer tokenizer;
    Tokenizer drafter_tokenizer;
    std::unique_ptr<luce::engine::LuceEngine> engine;
    MoeRoutingCollector routing_collector;
    std::unique_ptr<HttpServer> server;
    bool freq_tracking = false;

    ~LoadedModel() {
        server.reset();
        if (!engine) return;
        ModelBackend & backend = engine->backend();
        if (freq_tracking) {
            if (const auto * stats = backend.get_routing_stats()) {
                stats->print_freq_analysis();
            } else {
                std::fprintf(stderr, "[server] --freq: no routing stats available (model may not be MoE)\n");
            }
        }
        if (routing_collector.is_open()) {
            backend.set_routing_collector(nullptr);
            routing_collector.close();
        }
        // engine destruction owns backend shutdown: ~LuceEngine joins the
        // serving thread (already stopped by server.reset() above), then the
        // concrete backend destructor performs shutdown().
    }
};

struct ModelOptions {
    BackendArgs bargs;
    ServerConfig sconfig;
    ModelOptions() {
        sconfig.min_prefix_capture_tokens = SharedPrefixes::kMinTokens;
    }
    bool   spark_autotune = false; // --spark: self-tuning hot/cold MoE residency
    int    spark_slots = -1;       // --spark-slots: explicit cache slots/layer (-1=auto)
    double spark_vram_gib = 0.0;   // --spark-vram: total VRAM target in GiB (0=use card)
    std::string cache_type_k;  // explicit --cache-type-k override
    std::string cache_type_v;  // explicit --cache-type-v override
    bool fast_rollback_forced_off = false;
    bool target_split_fast_rollback_cli = false;
    bool prefix_cache_slots_set = false;
    // --agent-turn-cache (true) or --no-agent-turn-cache (false); unset turns
    // it on wherever it can run (resolve_agent_turn_cache).
    std::optional<bool> agent_turn_cache;
    bool target_device_auto = false;   // --target-device auto
    bool target_device_from_env = false;  // the device came from LUCE_TARGET_DEVICE
    bool draft_device_set = false;     // --draft-device given explicitly
    bool pflash_pin_rejected = false;  // --pflash auto dropped an invalid/busy pinned drafter GPU
    std::optional<DevicePlacement> pflash_drafter_device;  // --prefill-drafter-device
    bool pflash_set = false;           // --pflash on|off given explicitly (unset: auto)
    bool pflash_threshold_set = false; // --prefill-threshold given explicitly
    bool pflash_ratio_set = false;     // --prefill-keep-ratio or --prefill-curve given explicitly
    luce::server::PFlashComponents pflash_comps;  // resolved once at startup validation
    std::optional<DevicePlacement> expert_device;  // --expert-device
    // The model card's profile for this block (--profile or the card's
    // default); its environment is installed at load.
    std::optional<luce::server::LaunchProfile> profile;
    bool profile_by_default = false;
    std::vector<std::string> profile_injected_flags;
    std::vector<std::pair<std::string, std::string>> profile_installed_env;

    // Track which thinking-budget tunables the operator set via CLI.
    // Those values win over the model card (spec §3.1: "Explicit CLI
    // flag" is the first source in the resolution order). Anything not
    // overridden is taken from the resolved ModelCard after backend load.
    struct CliOverrides {
        bool think_max_tokens        = false;
        bool default_max_tokens      = false;
        bool hard_limit_reply_budget = false;
        bool effort_low              = false;
        bool effort_medium           = false;
        bool effort_high             = false;
        bool effort_x_high           = false;
        bool effort_max              = false;
    } cli_set;

    // Keep process-wide options inert until the selected model is loaded.
    std::string adaptive_experts_tau;
    std::string kvflash_pool, kvflash_policy, kvflash_tau;

    // Track whether the operator passed the legacy --max-tokens alias.
    // When set and --default-max-tokens is NOT also passed, --max-tokens
    // wins over the model card for default_max_tokens (it was a documented
    // CLI flag before the thinking-budget v2 work, and shipped deployments
    // rely on it actually capping output).
    bool legacy_max_tokens_set = false;
    int  legacy_max_tokens_val = 0;
    // --chat-codec was passed (a name, or none): the model card's codec does not apply.
    bool chat_codec_set = false;

};

// Native cache directory, or empty when no usable home/cache path is set.
static std::string default_cache_dir() {
#if defined(_WIN32)
    for (const char * variable : {"LOCALAPPDATA", "USERPROFILE"}) {
        const char * value = std::getenv(variable);
        if (value && *value && std::filesystem::path(value).is_absolute()) {
            return (std::filesystem::path(value) / "lucebox").string();
        }
    }
#endif
    const char * xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] == '/') return std::string(xdg) + "/lucebox";
    const char * home = std::getenv("HOME");
    if (home && home[0] == '/') return std::string(home) + "/.cache/lucebox";
    return std::string();
}

static std::string default_kv_cache_dir() {
    const std::string dir = default_cache_dir();
    return dir.empty() ? dir : (std::filesystem::path(dir) / "kv-cache").string();
}

static int parse_model_options(int argc, char ** argv, ModelOptions & model,
                               bool load_balancing, bool first_model) {
    if (argc < 2 || argv[1][0] == '-') {
        print_usage(argv[0]);
        return 2;
    }
    auto & bargs = model.bargs;
    auto & sconfig = model.sconfig;
    auto & spark_autotune = model.spark_autotune;
    auto & spark_slots = model.spark_slots;
    auto & spark_vram_gib = model.spark_vram_gib;
    auto & cache_type_k = model.cache_type_k;
    auto & cache_type_v = model.cache_type_v;
    auto & fast_rollback_forced_off = model.fast_rollback_forced_off;
    auto & target_split_fast_rollback_cli = model.target_split_fast_rollback_cli;
    auto & cli_set = model.cli_set;
    auto & legacy_max_tokens_set = model.legacy_max_tokens_set;
    auto & legacy_max_tokens_val = model.legacy_max_tokens_val;
    auto & chat_codec_set = model.chat_codec_set;
    bool target_device_seen = false;
    bool target_devices_seen = false;
    std::vector<bool> lora_scale_explicit;
    std::optional<float> lora_default_scale;
    bargs.model_path = argv[1];
    // The disk session cache is on by default (--kv-cache-dir off disables).
    sconfig.disk_cache_dir = default_kv_cache_dir();

    for (int i = 2; i < argc; i++) {
        const std::string option = argv[i];
        if (!first_model &&
            (option == "--host" || option == "--port" || option == "--no-cors" ||
             option == "--routing-queue-limit" || option == "--thermal-hint-file" ||
             option == "--thermal-hint-interval-ms")) {
            std::fprintf(stderr, "[server] %s belongs in the first model block: there is one listener\n", argv[i]);
            return 2;
        }
        if (load_balancing && (option == "--peer-access" || option == "--expert-device" ||
            option == "--no-fast-rollback" || option == "--target-split-fast-rollback" ||
            option == "--adaptive-experts" || option == "--specla" ||
            option == "--specla-top-k" || option.rfind("--kvflash", 0) == 0 ||
            option.rfind("--spark", 0) == 0)) {
            std::fprintf(stderr, "[server] %s changes process-wide policy and cannot be scoped to a model\n", argv[i]);
            return 2;
        }
        if (std::strcmp(argv[i], "--draft") == 0) {
            // An empty path would silently start without speculation, while
            // --draft promises a drafter or a failed start.
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::fprintf(stderr, "[server] --draft needs a draft model path\n");
                return 2;
            }
            bargs.draft_path = argv[++i];
        } else if (std::strcmp(argv[i], "--no-draft") == 0) {
            bargs.draft_path = std::nullopt;
            bargs.fast_rollback = false;
        } else if (std::strcmp(argv[i], "--lora") == 0 ||
                   std::strncmp(argv[i], "--lora=", 7) == 0) {
            const char * value = argv[i][6] == '='
                ? argv[i] + 7
                : (i + 1 < argc ? argv[++i] : nullptr);
            if (!value || value[0] == '\0') {
                std::fprintf(stderr, "[server] --lora needs a LoRA adapter GGUF path\n");
                return 2;
            }
            bargs.loras.push_back(LoraAdapterSpec{value, lora_default_scale.value_or(1.0f)});
            lora_scale_explicit.push_back(false);
        } else if (std::strcmp(argv[i], "--lora-scale") == 0 ||
                   std::strncmp(argv[i], "--lora-scale=", 13) == 0) {
            const char * value = argv[i][12] == '='
                ? argv[i] + 13
                : (i + 1 < argc ? argv[++i] : nullptr);
            if (!value || value[0] == '\0') {
                std::fprintf(stderr, "[server] --lora-scale needs a finite float value\n");
                return 2;
            }
            char * end = nullptr;
            errno = 0;
            const float scale = std::strtof(value, &end);
            if (errno == ERANGE || end == value || *end != '\0' || !std::isfinite(scale)) {
                std::fprintf(stderr,
                    "[server] --lora-scale expects a finite float, got '%s'\n", value);
                return 2;
            }
            if (bargs.loras.empty()) {
                if (lora_default_scale.has_value()) {
                    std::fprintf(stderr,
                        "[server] --lora-scale given more than once before --lora\n");
                    return 2;
                }
                lora_default_scale = scale;
            } else {
                if (lora_scale_explicit.back()) {
                    std::fprintf(stderr,
                        "[server] --lora-scale given more than once for the same --lora adapter\n");
                    return 2;
                }
                bargs.loras.back().scale = scale;
                lora_scale_explicit.back() = true;
            }
        } else if (std::strcmp(argv[i], "--ple") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::fprintf(stderr, "[server] --ple needs a per-layer embedding GGUF path\n");
                return 2;
            }
            bargs.ple_path = argv[++i];
        } else if (std::strcmp(argv[i], "--mmproj") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[server] --mmproj needs a projector GGUF path\n");
                return 2;
            }
            bargs.mmproj_path = argv[++i];
        } else if (std::strcmp(argv[i], "--mmproj-device") == 0 && i + 1 < argc) {
            DevicePlacement vision_device;
            if (!parse_placement_device(argv[++i], vision_device)) {
                std::fprintf(stderr, "[server] bad --mmproj-device value (expected hip:gpu)\n");
                return 2;
            }
            bargs.mmproj_device = vision_device;
        } else if (std::strcmp(argv[i], "--max-request-images") == 0 ||
                   std::strncmp(argv[i], "--max-request-images=", 21) == 0) {
            const char * value = argv[i][20] == '='
                ? argv[i] + 21
                : (i + 1 < argc ? argv[++i] : nullptr);
            size_t limit = 0;
            if (!value || !parse_max_request_images(value, limit)) {
                std::fprintf(stderr,
                    "[server] --max-request-images expects a nonnegative integer (0 = unlimited), got '%s'\n",
                    value ? value : "");
                return 2;
            }
            sconfig.max_request_images = limit;
            bargs.max_request_images = limit;
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            sconfig.port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--swap-group") == 0 && i + 1 < argc) {
            sconfig.swap_group_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--swap-start") == 0 && i + 1 < argc) {
            const std::string value = argv[++i];
            if (value != "released" && value != "resident") {
                std::fprintf(stderr, "[server] --swap-start must be released or resident\n");
                return 2;
            }
            sconfig.swap_start_released = value == "released";
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            sconfig.host = argv[++i];
        } else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) {
            bargs.device.fit_ctx = std::strcmp(argv[++i], "auto") == 0;
            int v = bargs.device.fit_ctx ? 0 : std::atoi(argv[i]);
            sconfig.max_ctx = v;
            bargs.device.max_ctx = v;
        } else if (std::strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            // Legacy alias for --default-max-tokens. Resolved after the
            // arg-parse loop so an explicit --default-max-tokens still wins
            // regardless of CLI order.
            legacy_max_tokens_val = std::atoi(argv[++i]);
            legacy_max_tokens_set = true;
            sconfig.max_tokens = legacy_max_tokens_val;
        } else if (std::strcmp(argv[i], "--target-device") == 0 && i + 1 < argc) {
            if (target_devices_seen) {
                std::fprintf(stderr, "[server] --target-device conflicts with --target-devices\n");
                return 2;
            }
            target_device_seen = true;
            const char * value = argv[++i];
            model.target_device_auto = std::strcmp(value, "auto") == 0;
            if (!model.target_device_auto &&
                !parse_placement_device(value, bargs.device)) {
                std::fprintf(stderr, "[server] bad --target-device value (expected backend:gpu or auto)\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--draft-swa") == 0 && i + 1 < argc) {
            bargs.draft_swa_window = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--draft-block-size") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, bargs.draft_block_size);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                bargs.draft_block_size < 2 || bargs.draft_block_size > 32) {
                std::fprintf(stderr,
                    "--draft-block-size expects an integer in [2, 32] and no "
                    "larger than 2x the drafter's checkpoint metadata, got '%s'\n",
                    value);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--draft-device") == 0 && i + 1 < argc) {
            if (!parse_placement_device(argv[++i], bargs.draft_device)) {
                std::fprintf(stderr, "[server] bad --draft-device value (expected backend:gpu)\n");
                return 2;
            }
            model.draft_device_set = true;
        } else if (std::strcmp(argv[i], "--expert-device") == 0 && i + 1 < argc) {
            DevicePlacement expert;
            if (!parse_placement_device(argv[++i], expert)) {
                std::fprintf(stderr, "[server] bad --expert-device value (expected backend:gpu)\n");
                return 2;
            }
            model.expert_device = expert;
            bargs.expert_device = expert;
        } else if (std::strcmp(argv[i], "--profile") == 0) {
            // main() expands profiles before blocks are parsed.
            std::fprintf(stderr, "[server] --profile needs a profile name\n");
            return 2;
        } else if (std::strcmp(argv[i], "--draft-ipc-bin") == 0 && i + 1 < argc) {
            bargs.remote_draft.ipc_bin = argv[++i];
        } else if (std::strcmp(argv[i], "--draft-ipc-work-dir") == 0 && i + 1 < argc) {
            bargs.remote_draft.work_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--draft-ipc-ring-cap") == 0 && i + 1 < argc) {
            bargs.remote_draft.ring_cap = std::atoi(argv[++i]);
            if (bargs.remote_draft.ring_cap <= 0) {
                std::fprintf(stderr, "[server] bad --draft-ipc-ring-cap value\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--target-shard-ipc-bin") == 0 && i + 1 < argc) {
            bargs.remote_target_shard.ipc_bin = argv[++i];
        } else if (std::strcmp(argv[i], "--target-shard-ipc-work-dir") == 0 && i + 1 < argc) {
            bargs.remote_target_shard.work_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--target-devices") == 0 && i + 1 < argc) {
            if (target_device_seen) {
                std::fprintf(stderr, "[server] --target-devices conflicts with --target-device\n");
                return 2;
            }
            target_devices_seen = true;
            if (!parse_placement_device_list(argv[++i], bargs.device)) {
                std::fprintf(stderr, "[server] bad --target-devices value (expected backend:gpu[,backend:gpu...])\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--target-split-mode") == 0 && i + 1 < argc) {
            if (!parse_target_split_mode(argv[++i], bargs.device.split_mode)) {
                std::fprintf(stderr,
                    "[server] bad --target-split-mode value (expected layer or tensor)\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--target-layer-split") == 0 && i + 1 < argc) {
            if (!parse_double_list(argv[++i], bargs.device.layer_split_weights)) {
                std::fprintf(stderr, "[server] bad --target-layer-split value\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--target-split-fast-rollback") == 0) {
            target_split_fast_rollback_cli = true;
        } else if (std::strcmp(argv[i], "--peer-access") == 0) {
            bargs.device.peer_access = true;
        } else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
            bargs.chunk = std::atoi(argv[++i]);
            bargs.chunk_set = true;
        } else if (std::strcmp(argv[i], "--ds4-fused-decode") == 0) {
            bargs.ds4_fused_decode = true;
        } else if (std::strcmp(argv[i], "--ds4-fused-verify-f16-kv") == 0) {
            bargs.ds4_fused_verify_f16_kv = true;
        } else if (std::strcmp(argv[i], "--ds4-expert-top-k") == 0 && i + 1 < argc) {
            bargs.ds4_expert_top_k = std::atoi(argv[++i]);
            if (bargs.ds4_expert_top_k < 0) {
                std::fprintf(stderr, "[server] --ds4-expert-top-k must be non-negative\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--verify-expert-budget") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[server] --verify-expert-budget requires a nonnegative integer argument\n");
                return 2;
            }
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, bargs.verify_expert_budget);
            if (parsed.ec != std::errc{} || parsed.ptr != end || bargs.verify_expert_budget < 0) {
                std::fprintf(stderr, "[server] --verify-expert-budget expects a nonnegative integer, got %s\n", value);
                return 2;
            }
        } else if ((std::strcmp(argv[i], "--expert-placement") == 0 ||
                    std::strcmp(argv[i], "--ds4-expert-placement") == 0 ||
                    std::strcmp(argv[i], "--ds4-router-bias") == 0 ||
                    std::strcmp(argv[i], "--ds4-protected-experts") == 0) && i + 1 < argc) {
            // Checked here so a wrong path fails before the model is mapped.
            const char * flag = argv[i];
            const char * path = argv[++i];
            std::error_code ec;
            if (!*path || !std::filesystem::is_regular_file(path, ec)) {
                std::fprintf(stderr, "[server] %s: no such file '%s'\n", flag, path);
                return 2;
            }
            std::string & dst = std::strcmp(flag, "--ds4-router-bias") == 0 ? bargs.ds4_router_bias
                              : std::strcmp(flag, "--ds4-protected-experts") == 0 ? bargs.ds4_protected_experts
                                                                                  : bargs.expert_placement;
            dst = path;
        } else if (std::strncmp(argv[i], "--cluster-", 10) == 0) {
            // Expert-parallel cluster flags.
            const char * flag = argv[i];
            const auto int_value = [&](int & out) {
                if (i + 1 >= argc) return false;
                const char * v = argv[++i];
                const char * end = v + std::strlen(v);
                const auto parsed = std::from_chars(v, end, out);
                if (parsed.ec != std::errc{} || parsed.ptr != end) {
                    std::fprintf(stderr, "[server] %s expects an integer, got '%s'\n", flag, v);
                    return false;
                }
                return true;
            };
            std::string err;
            if (std::strcmp(flag, "--cluster-rank") == 0) {
                if (!int_value(bargs.cluster.rank)) return 2;
            } else if (std::strcmp(flag, "--cluster-dense-rank") == 0) {
                if (!int_value(bargs.cluster.dense_rank)) return 2;
            } else if (std::strcmp(flag, "--cluster-size") == 0) {
                if (!int_value(bargs.cluster.size)) return 2;
            } else if (std::strcmp(flag, "--cluster-head") == 0 && i + 1 < argc) {
                if (!luce::cluster::parse_host_port(argv[++i], bargs.cluster.head_host,
                                                    bargs.cluster.head_port, &err)) {
                    std::fprintf(stderr, "[server] bad --cluster-head value: %s\n", err.c_str());
                    return 2;
                }
            } else if (std::strcmp(flag, "--cluster-ifname") == 0 && i + 1 < argc) {
                bargs.cluster.ifname = argv[++i];
            } else if (std::strcmp(flag, "--cluster-ib-hca") == 0 && i + 1 < argc) {
                bargs.cluster.ib_hca = argv[++i];
            } else if (std::strcmp(flag, "--cluster-gid-index") == 0) {
                if (!int_value(bargs.cluster.gid_index) || bargs.cluster.gid_index < 0) {
                    std::fprintf(stderr, "[server] --cluster-gid-index must be non-negative\n");
                    return 2;
                }
            } else if (std::strcmp(flag, "--cluster-expert-placement") == 0 && i + 1 < argc) {
                if (!luce::cluster::parse_placement_source(argv[++i], bargs.cluster.placement_source,
                                                           bargs.cluster.placement_file, &err)) {
                    std::fprintf(stderr, "[server] bad --cluster-expert-placement: %s\n", err.c_str());
                    return 2;
                }
            } else if (std::strcmp(flag, "--cluster-shared-expert") == 0 && i + 1 < argc) {
                if (!luce::cluster::parse_shared_expert_mode(argv[++i], bargs.cluster.shared_expert, &err)) {
                    std::fprintf(stderr, "[server] bad --cluster-shared-expert: %s\n", err.c_str());
                    return 2;
                }
            } else if (std::strcmp(flag, "--cluster-allreduce-dtype") == 0 && i + 1 < argc) {
                if (!luce::cluster::parse_allreduce_dtype(argv[++i], bargs.cluster.allreduce_dtype, &err)) {
                    std::fprintf(stderr, "[server] bad --cluster-allreduce-dtype: %s\n", err.c_str());
                    return 2;
                }
            } else if (std::strcmp(flag, "--cluster-timeout-ms") == 0) {
                int v = 0;
                if (!int_value(v) || v <= 0) {
                    std::fprintf(stderr, "[server] --cluster-timeout-ms must be positive\n");
                    return 2;
                }
                bargs.cluster.timeout_ms = (uint32_t) v;
            } else if (std::strcmp(flag, "--cluster-replicate-hot") == 0) {
                if (!int_value(bargs.cluster.replicate_hot) || bargs.cluster.replicate_hot < 0) {
                    std::fprintf(stderr, "[server] --cluster-replicate-hot must be non-negative\n");
                    return 2;
                }
            } else if (std::strcmp(flag, "--cluster-selftest") == 0) {
                bargs.cluster.selftest = true;
            } else {
                std::fprintf(stderr, "[server] unknown or incomplete cluster flag %s\n", flag);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--ds4-prefill") == 0 && i + 1 < argc) {
            const char * mode = argv[++i];
            bargs.ds4_prefill_mode_set = true;
            if (std::strcmp(mode, "exact") == 0) {
                bargs.ds4_prefill_mode = PrefillAttentionMode::Exact;
            } else if (std::strcmp(mode, "dense") == 0) {
                bargs.ds4_prefill_mode = PrefillAttentionMode::Dense;
            } else if (std::strcmp(mode, "sparse") == 0) {
                bargs.ds4_prefill_mode = PrefillAttentionMode::Sparse;
            } else {
                std::fprintf(stderr,
                    "[server] --ds4-prefill expects exact, dense, or sparse\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--fa-window") == 0 && i + 1 < argc) {
            bargs.fa_window = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--paged-attention") == 0) {
            bargs.paged_attention = true;
        } else if (std::strcmp(argv[i], "--routing-queue-limit") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, sconfig.routing_queue_limit);
            if (parsed.ec != std::errc{} || parsed.ptr != end || sconfig.routing_queue_limit < 0) {
                std::fprintf(stderr, "[server] --routing-queue-limit must be a nonnegative integer\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--queue-limit") == 0 && i + 1 < argc) {
            if (load_balancing) {
                std::fprintf(stderr, "[server] --queue-limit is for a server with one model; "
                             "with several, --routing-queue-limit bounds the waiting requests\n");
                return 2;
            }
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, sconfig.queue_limit);
            if (parsed.ec != std::errc{} || parsed.ptr != end || sconfig.queue_limit < 0) {
                std::fprintf(stderr, "[server] --queue-limit must be a nonnegative integer\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--decode-kv-offload-mb") == 0 && i + 1 < argc) {
            if (!parse_mib_or_auto(argv[++i], kAutoKvOffloadBytes,
                                   sconfig.decode_kv_offload_bytes)) {
                std::fprintf(stderr, "[server] --decode-kv-offload-mb requires a nonnegative integer within byte range\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--max-concurrency") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, bargs.max_concurrency);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                std::fprintf(stderr,
                    "[server] --max-concurrency must be an integer\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--admission-coalesce-ms") == 0 &&
                   i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, sconfig.admission_coalesce_ms);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                std::fprintf(stderr,
                    "[server] --admission-coalesce-ms must be an integer\n");
                return 2;
            }
            if (sconfig.admission_coalesce_ms < 0 ||
                sconfig.admission_coalesce_ms > 1000) {
                std::fprintf(stderr,
                    "[server] --admission-coalesce-ms must be in [0,1000]\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--shared-prefix-wait-min-tokens") == 0 &&
                   i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, sconfig.shared_prefix_wait_min_tokens);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                sconfig.shared_prefix_wait_min_tokens < 0) {
                std::fprintf(stderr,
                    "[server] --shared-prefix-wait-min-tokens must be a "
                    "non-negative integer\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--thinking-loop-repeats") == 0 &&
                   i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, sconfig.thinking_loop_repeats);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                sconfig.thinking_loop_repeats < 0 ||
                sconfig.thinking_loop_repeats == 1) {
                // One appearance is not a loop.
                std::fprintf(stderr,
                    "[server] --thinking-loop-repeats must be 0 or at "
                    "least 2\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--thermal-hint-file") == 0 && i + 1 < argc) {
            sconfig.thermal_hint_file = argv[++i];
            if (sconfig.thermal_hint_file.empty()) {
                std::fprintf(stderr, "[server] --thermal-hint-file needs a path\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--thermal-hint-interval-ms") == 0 &&
                   i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, sconfig.thermal_hint_interval_ms);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                std::fprintf(stderr,
                    "[server] --thermal-hint-interval-ms must be an integer\n");
                return 2;
            }
            if (sconfig.thermal_hint_interval_ms < 100 ||
                sconfig.thermal_hint_interval_ms > 10000) {
                std::fprintf(stderr,
                    "[server] --thermal-hint-interval-ms must be in [100,10000]\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--kv-pool-tokens") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, bargs.kv_pool_tokens);
            if (parsed.ec != std::errc{} || parsed.ptr != end) {
                std::fprintf(stderr,
                    "[server] --kv-pool-tokens must be an integer\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            sconfig.model_name = argv[++i];
        } else if (std::strcmp(argv[i], "--prefix-cache-slots") == 0 && i + 1 < argc) {
            sconfig.prefix_cache_cap = std::atoi(argv[++i]);
            model.prefix_cache_slots_set = true;
        } else if (std::strcmp(
                       argv[i], "--concurrent-prefix-cache-max-mib") == 0) {
            if (i + 1 >= argc ||
                !parse_mib_or_auto(argv[++i], ServerConfig::kPrefixCacheBudgetAuto,
                                   sconfig.concurrent_prefix_cache_max_bytes)) {
                std::fprintf(stderr,
                    "[server] --concurrent-prefix-cache-max-mib must be auto or a "
                    "non-negative "
                    "integer that fits in addressable memory\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--prefix-cache-max-mib") == 0) {
            if (i + 1 >= argc ||
                !parse_mib_or_auto(argv[++i], ServerConfig::kPrefixCacheBudgetAuto,
                                   sconfig.prefix_cache_max_bytes)) {
                std::fprintf(stderr,
                    "[server] --prefix-cache-max-mib must be auto or a "
                    "non-negative integer that fits in addressable memory\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--agent-turn-cache") == 0) {
            model.agent_turn_cache = true;
        } else if (std::strcmp(argv[i], "--no-agent-turn-cache") == 0) {
            model.agent_turn_cache = false;
        } else if (std::strcmp(argv[i], "--no-tool-checks") == 0) {
            sconfig.tool_checks = false;
        } else if (std::strcmp(argv[i], "--prefill-cache-slots") == 0 && i + 1 < argc) {
            sconfig.prefill_cache_cap = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--fast-rollback") == 0) {
            bargs.fast_rollback = true;
        } else if (std::strcmp(argv[i], "--specla") == 0) {
            bargs.specla_mode = true;
            bargs.fast_rollback = true;
        } else if (std::strcmp(argv[i], "--specla-top-k") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(
                value, end, bargs.specla_top_k);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                bargs.specla_top_k <= 0) {
                std::fprintf(stderr,
                    "--specla-top-k expects a positive integer, got '%s'\n", value);
                return 2;
            }
            bargs.specla_top_k_explicit = true;
        } else if (std::strcmp(argv[i], "--ddtree") == 0) {
            bargs.ddtree_mode = true;
            bargs.fast_rollback = true;
        } else if ((std::strcmp(argv[i], "--ddtree-budget") == 0 ||
                    std::strcmp(argv[i], "--budget") == 0) && i + 1 < argc) {
            bargs.ddtree_budget = std::atoi(argv[++i]);
            if (bargs.ddtree_budget <= 0) {
                bargs.ddtree_mode = false;
                bargs.fast_rollback = false;
            }
        } else if (std::strcmp(argv[i], "--ddtree-tau") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            char * end = nullptr;
            errno = 0;
            const float tau = std::strtof(value, &end);
            if (errno == ERANGE || end == value || *end != '\0' ||
                !std::isfinite(tau) || tau < 0.0f) {
                std::fprintf(stderr,
                    "--ddtree-tau expects a non-negative finite number, got '%s'\n",
                    value);
                return 2;
            }
            bargs.ddtree_tau = tau;
            bargs.ddtree_tau_explicit = true;
        } else if (std::strcmp(argv[i], "--spec-verify") == 0) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[server] --spec-verify requires an argument (standard|ze|mze)\n");
                return 2;
            }
            const char * value = argv[++i];
            if (!parse_ze_spec_mode(value, bargs.spec_verify_mode)) {
                std::fprintf(stderr,
                    "[server] --spec-verify expects standard, ze, or mze, got '%s'\n",
                    value);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--adaptive-experts") == 0) {
            const char * tau = "0.80";
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                tau = argv[++i];
            }
            char * end = nullptr;
            const double tv = std::strtod(tau, &end);
            if (end == tau || *end != '\0' || tv <= 0.0 || tv > 1.0) {
                std::fprintf(stderr,
                    "--adaptive-experts: tau must be a float in (0,1], got \"%s\"\n", tau);
                return 1;
            }
            if (model.adaptive_experts_tau.empty()) model.adaptive_experts_tau = tau;
            bargs.adaptive_experts_requested = true;
        } else if (std::strcmp(argv[i], "--verify-width") == 0 && i + 1 < argc) {
            const char * value = argv[++i];
            const char * end = value + std::strlen(value);
            const auto parsed = std::from_chars(value, end, bargs.verify_width);
            if (parsed.ec != std::errc{} || parsed.ptr != end || bargs.verify_width < 0) {
                std::fprintf(stderr, "--verify-width expects a nonnegative integer, got '%s'\n", value);
                return 2;
            }
        } else if (std::strcmp(argv[i], "--no-fast-rollback") == 0) {
            fast_rollback_forced_off = true;
            bargs.fast_rollback = false;
        } else if (std::strcmp(argv[i], "--kvflash") == 0 && i + 1 < argc) {
            // Bounded KV residency: attention KV lives in a fixed pool of N
            // tokens; cold 64-token chunks page to host. Works with or
            // without pflash (drafter becomes the reselect scorer when
            // loaded; plain LRU otherwise). Forces AR decode.
            ++i;
            if (std::strcmp(argv[i], "auto") != 0 && std::atoi(argv[i]) <= 0) {
                std::fprintf(stderr, "--kvflash expects a positive token count or "
                                     "'auto', got '%s'\n", argv[i]);
                return 1;
            }
            model.kvflash_pool = argv[i];
        } else if (std::strcmp(argv[i], "--kvflash-policy") == 0 && i + 1 < argc) {
            ++i;
            if (std::strcmp(argv[i], "drafter") != 0 && std::strcmp(argv[i], "lru") != 0) {
                std::fprintf(stderr,
                    "--kvflash-policy expects 'drafter' or 'lru' (standalone 'qk' is retired), got '%s'\n",
                    argv[i]);
                return 1;
            }
            model.kvflash_policy = argv[i];
        } else if (std::strcmp(argv[i], "--kvflash-tau") == 0 && i + 1 < argc) {
            if (std::atoi(argv[++i]) <= 0) {
                std::fprintf(stderr, "--kvflash-tau expects a positive interval, got '%s'\n",
                             argv[i]);
                return 1;
            }
            model.kvflash_tau = argv[i];
        } else if (std::strcmp(argv[i], "--spark") == 0) {
            spark_autotune = true;
        } else if (std::strcmp(argv[i], "--spark-slots") == 0 && i + 1 < argc) {
            spark_slots = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--spark-vram") == 0 && i + 1 < argc) {
            spark_vram_gib = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-cors") == 0) {
            sconfig.enable_cors = false;
        } else if (std::strcmp(argv[i], "--think-max-tokens") == 0 && i + 1 < argc) {
            sconfig.think_max_tokens = std::atoi(argv[++i]);
            cli_set.think_max_tokens = true;
        } else if (std::strcmp(argv[i], "--default-max-tokens") == 0 && i + 1 < argc) {
            sconfig.default_max_tokens = std::atoi(argv[++i]);
            cli_set.default_max_tokens = true;
        } else if (std::strcmp(argv[i], "--hard-limit-reply-budget") == 0 && i + 1 < argc) {
            sconfig.hard_limit_reply_budget = std::atoi(argv[++i]);
            cli_set.hard_limit_reply_budget = true;
        } else if (std::strcmp(argv[i], "--reasoning-effort") == 0 ||
                   std::strncmp(argv[i], "--reasoning-effort=", 19) == 0) {
            const char * value = argv[i][18] == '=' ? argv[i] + 19 : (i + 1 < argc ? argv[++i] : "");
            if (!ServerConfig::is_valid_reasoning_effort(value)) {
                std::fprintf(stderr,
                    "[server] --reasoning-effort takes none, low, medium, high, x-high, or max, not '%s'\n",
                    value);
                print_usage(argv[0]);
                return 1;
            }
            sconfig.default_reasoning_effort = value;
        } else if (std::strcmp(argv[i], "--reasoning-effort-low") == 0 && i + 1 < argc) {
            sconfig.effort_tiers.low = std::atoi(argv[++i]);
            cli_set.effort_low = true;
        } else if (std::strcmp(argv[i], "--reasoning-effort-medium") == 0 && i + 1 < argc) {
            sconfig.effort_tiers.medium = std::atoi(argv[++i]);
            cli_set.effort_medium = true;
        } else if (std::strcmp(argv[i], "--reasoning-effort-high") == 0 && i + 1 < argc) {
            sconfig.effort_tiers.high = std::atoi(argv[++i]);
            cli_set.effort_high = true;
        } else if (std::strcmp(argv[i], "--reasoning-effort-x-high") == 0 && i + 1 < argc) {
            sconfig.effort_tiers.x_high = std::atoi(argv[++i]);
            cli_set.effort_x_high = true;
        } else if (std::strcmp(argv[i], "--reasoning-effort-max") == 0 && i + 1 < argc) {
            sconfig.effort_tiers.max = std::atoi(argv[++i]);
            cli_set.effort_max = true;
        } else if (std::strcmp(argv[i], "--pflash") == 0 || std::strncmp(argv[i], "--pflash=", 9) == 0) {
            const char * value = argv[i][8] == '=' ? argv[i] + 9 : (i + 1 < argc ? argv[++i] : "");
            if (std::strcmp(value, "on") == 0) {
                sconfig.pflash = true;
                model.pflash_set = true;
            } else if (std::strcmp(value, "off") == 0) {
                sconfig.pflash = false;
                model.pflash_set = true;
            } else if (std::strcmp(value, "auto") == 0) {
                sconfig.pflash = false;
                model.pflash_set = false;
            } else {
                std::fprintf(stderr, "[server] --pflash takes on, off or auto, not '%s'\n", value);
                print_usage(argv[0]);
                return 1;
            }
        } else if (std::strcmp(argv[i], "--prefill-compression") == 0) {
            std::fprintf(stderr, "[server] --prefill-compression was replaced by --pflash on|off "
                                 "(auto is on; for always, add --prefill-threshold 0)\n");
            return 1;
        } else if (std::strcmp(argv[i], "--prefill-threshold") == 0 && i + 1 < argc) {
            sconfig.pflash_threshold = std::atoi(argv[++i]);
            model.pflash_threshold_set = true;
        } else if (std::strcmp(argv[i], "--prefill-keep-ratio") == 0 && i + 1 < argc) {
            sconfig.pflash_keep_ratio = (float)std::atof(argv[++i]);
            model.pflash_ratio_set = true;
        } else if (std::strcmp(argv[i], "--prefill-drafter") == 0 && i + 1 < argc) {
            sconfig.pflash_drafter_path = argv[++i];
        } else if (std::strcmp(argv[i], "--prefill-skip-park") == 0) {
            sconfig.pflash_skip_park = true;
        } else if (std::strcmp(argv[i], "--prefill-drafter-device") == 0 && i + 1 < argc) {
            DevicePlacement drafter;
            if (!parse_placement_device(argv[++i], drafter)) {
                std::fprintf(stderr, "[server] bad --prefill-drafter-device value (expected backend:gpu)\n");
                return 2;
            }
            model.pflash_drafter_device = drafter;
        } else if (std::strcmp(argv[i], "--prefill-upstream-base") == 0 && i + 1 < argc) {
            sconfig.pflash_upstream_base = argv[++i];
            // Strip trailing slash
            while (!sconfig.pflash_upstream_base.empty() && sconfig.pflash_upstream_base.back() == '/')
                sconfig.pflash_upstream_base.pop_back();
        } else if (std::strcmp(argv[i], "--prefill-upstream-key") == 0 && i + 1 < argc) {
            sconfig.pflash_upstream_key = argv[++i];
        } else if (std::strcmp(argv[i], "--prefill-upstream-model") == 0 && i + 1 < argc) {
            sconfig.pflash_upstream_model = argv[++i];
        } else if (std::strcmp(argv[i], "--prefill-curve") == 0 && i + 1 < argc) {
            sconfig.pflash_curve.clear();
            model.pflash_ratio_set = true;
            std::string curve_error;
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                if (!luce::server::parse_pflash_curve_arg(argv[++i], sconfig.pflash_curve, curve_error)) break;
            }
            if (curve_error.empty() && sconfig.pflash_curve.empty()) curve_error = "no TOKENS:RATIO points";
            if (!curve_error.empty()) {
                std::fprintf(stderr, "[server] --prefill-curve: %s\n", curve_error.c_str());
                print_usage(argv[0]);
                return 1;
            }
            std::sort(sconfig.pflash_curve.begin(), sconfig.pflash_curve.end());
        } else if (std::strcmp(argv[i], "--draft-residency") == 0 && i + 1 < argc) {
            if (!parse_draft_residency_policy(argv[++i], sconfig.draft_residency)) {
                std::fprintf(stderr,
                    "[server] unknown --draft-residency policy: '%s' "
                    "(expected: auto, persistent, request-scoped)\n", argv[i]);
                print_usage(argv[0]);
                return 1;
            }
            sconfig.lazy_draft =
                (sconfig.draft_residency == DraftResidencyPolicy::RequestScoped);
        } else if (std::strcmp(argv[i], "--lazy-draft") == 0) {
            sconfig.lazy_draft = true;
            sconfig.draft_residency = DraftResidencyPolicy::RequestScoped;
        } else if (std::strcmp(argv[i], "--chat-codec") == 0 && i + 1 < argc) {
            sconfig.chat_codec = argv[++i];
            chat_codec_set = true;
            if (sconfig.chat_codec == "none") {
                sconfig.chat_codec.clear();
            } else if (!make_chat_codec(sconfig.chat_codec)) {
                std::string names;
                for (const auto & name : chat_codec_names()) names += (names.empty() ? "" : ", ") + name;
                std::fprintf(stderr, "[server] unknown --chat-codec '%s' (expected: %s)\n",
                             sconfig.chat_codec.c_str(), names.c_str());
                return 1;
            }
        } else if (std::strcmp(argv[i], "--chat-template-file") == 0 && i + 1 < argc) {
            const char * path = argv[++i];
            std::FILE * f = std::fopen(path, "rb");
            if (!f) {
                std::fprintf(stderr, "[server] --chat-template-file: cannot open '%s'\n", path);
                return 1;
            }
            std::fseek(f, 0, SEEK_END);
            long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (n <= 0) {
                // An empty file is ignored (as the usage text says): the
                // model's own prompt format applies, its codec or the arch's
                // built-in renderer.
                std::fclose(f);
                std::fprintf(stderr, "[server] --chat-template-file: '%s' is empty, "
                                     "using the model's default prompt format\n", path);
            } else {
                sconfig.chat_template_src.resize((size_t)n);
                size_t got = std::fread(sconfig.chat_template_src.data(), 1, (size_t)n, f);
                std::fclose(f);
                if (got != (size_t)n) {
                    std::fprintf(stderr, "[server] --chat-template-file: short read on '%s'\n", path);
                    return 1;
                }
                sconfig.chat_template_path = path;
                std::fprintf(stderr, "[server] loaded chat template from %s (%ld bytes)\n", path, n);
            }
        } else if (std::strcmp(argv[i], "--kv-cache-dir") == 0 && i + 1 < argc) {
            const std::string dir = argv[++i];
            sconfig.disk_cache_dir =
                (dir == "off" || dir == "none" || dir.empty()) ? std::string() : dir;
        } else if (std::strcmp(argv[i], "--no-kv-cache") == 0) {
            sconfig.disk_cache_dir.clear();
        } else if (std::strcmp(argv[i], "--kv-cache-shutdown-flush") == 0 && i + 1 < argc) {
            char * end = nullptr;
            const double secs = std::strtod(argv[++i], &end);
            if (!end || *end != '\0') {
                std::fprintf(stderr, "--kv-cache-shutdown-flush expects seconds, got %s\n",
                             argv[i]);
                return 1;
            }
            sconfig.disk_cache_shutdown_flush_s = secs;
        } else if (std::strcmp(argv[i], "--kv-cache-budget") == 0 && i + 1 < argc) {
            sconfig.disk_cache_budget_mb = (size_t)std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--kv-cache-ttl") == 0 && i + 1 < argc) {
            char * end = nullptr;
            const double hours = std::strtod(argv[++i], &end);
            if (!end || *end != '\0' || !(hours >= 0.0)) {
                std::fprintf(stderr, "--kv-cache-ttl expects hours >= 0 (0 = never), got %s\n",
                             argv[i]);
                return 1;
            }
            sconfig.disk_cache_ttl_hours = hours;
        } else if (std::strcmp(argv[i], "--kv-cache-min-tokens") == 0 && i + 1 < argc) {
            sconfig.disk_cache_min_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--kv-cache-interval") == 0 && i + 1 < argc) {
            // The continued checkpoints it paced are retired: with RAM prefix
            // slots a session reaches disk when it leaves RAM.
            ++i;
            std::fprintf(stderr, "[server] --kv-cache-interval is retired and has no effect\n");
        } else if (std::strcmp(argv[i], "--kv-cache-cold-max") == 0 && i + 1 < argc) {
            sconfig.disk_cache_cold_max_tokens = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--disk-prefix-cache") == 0 && i + 1 < argc) {
            DiskPrefixCachePolicy policy;
            if (!parse_disk_prefix_cache_policy(argv[++i], policy)) {
                std::fprintf(stderr,
                    "[server] --disk-prefix-cache must be off, full or a positive token count\n");
                return 2;
            }
            sconfig.disk_cache_policy = policy;
        } else if (std::strcmp(argv[i], "--shared-prefix") == 0 && i + 1 < argc) {
            if (!parse_shared_prefix_mode(argv[++i], sconfig.shared_prefix)) {
                std::fprintf(stderr, "[server] --shared-prefix must be auto, freeze or off\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--disk-prefix-cache-compress") == 0) {
            std::fprintf(stderr, "[server] --disk-prefix-cache-compress is retired and has no effect\n");
        } else if (std::strcmp(argv[i], "--cache-type-k") == 0 && i + 1 < argc) {
            cache_type_k = argv[++i];
        } else if (std::strcmp(argv[i], "--cache-type-v") == 0 && i + 1 < argc) {
            cache_type_v = argv[++i];
        } else if (std::strcmp(argv[i], "--freq") == 0) {
            sconfig.freq_tracking = true;
        } else if (std::strcmp(argv[i], "--collect-routing") == 0 && i + 1 < argc) {
            sconfig.collect_routing_path = argv[++i];
        } else {
            std::fprintf(stderr, "[server] unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }
    // LUCE_TARGET_DEVICE supplies the device when the block names none (a
    // profile's --target-device counts as naming one). The container sets it
    // to auto; native launches keep auto:0 unless they export it.
    if (!target_device_seen && !target_devices_seen && !load_balancing) {
        const char * env_device = std::getenv("LUCE_TARGET_DEVICE");
        if (env_device && *env_device) {
            model.target_device_from_env = true;
            model.target_device_auto = std::strcmp(env_device, "auto") == 0;
            if (!model.target_device_auto &&
                !parse_placement_device(env_device, bargs.device)) {
                std::fprintf(stderr,
                    "[server] bad LUCE_TARGET_DEVICE value '%s' (expected backend:gpu or auto)\n",
                    env_device);
                return 2;
            }
        }
    }
    if (model.target_device_auto && model.expert_device) {
        std::fprintf(stderr,
            "[server] --expert-device needs an explicit --target-device for the dense work%s\n",
            model.target_device_from_env
                ? " (LUCE_TARGET_DEVICE=auto, which the container sets, does not name one)"
                : "");
        return 2;
    }
    if (model.target_device_auto && load_balancing) {
        std::fprintf(stderr,
            "[server] --target-device auto is unavailable with --load-balancing; "
            "give each model block an explicit backend:gpu\n");
        return 2;
    }
    if (lora_default_scale.has_value() && bargs.loras.empty()) {
        std::fprintf(stderr, "[server] --lora-scale requires --lora\n");
        return 2;
    }
    if (!bargs.loras.empty() && !sconfig.pflash_upstream_base.empty()) {
        std::fprintf(stderr,
            "[server] --lora is incompatible with --prefill-upstream-base "
            "(upstream forwarding does not apply local LoRA adapters)\n");
        return 2;
    }
    if (bargs.specla_top_k_explicit && !bargs.specla_mode) {
        std::fprintf(stderr, "[server] --specla-top-k requires --specla\n");
        return 2;
    }
    if (bargs.specla_mode && fast_rollback_forced_off) {
        std::fprintf(stderr,
            "[server] --specla is incompatible with --no-fast-rollback\n");
        return 2;
    }
    if (bargs.specla_mode && !bargs.specla_top_k_explicit) {
        bargs.specla_top_k = specla_tree_topk();
    }

    for (const auto * type : {&cache_type_k, &cache_type_v}) {
        if (!type->empty() && luce::parse_kv_type(type->c_str()) == GGML_TYPE_COUNT) {
            std::fprintf(stderr, "[server] invalid KV cache type '%s' (use f16, bf16, q4_0, q4_1, q5_0, q5_1, q8_0 or tq3_0)\n", type->c_str());
            return 2;
        }
    }
    // Validate every block before model files or GPU resources are loaded.
    if (load_balancing && bargs.max_concurrency < 1) {
        std::fprintf(stderr, "[server] --max-concurrency must be positive for model '%s'\n",
            sconfig.model_name.c_str());
        return 2;
    }
    // qwen4exp, nemochonk, and inkling2 own full per-slot caches; other concurrent engines use paging.
    if (bargs.max_concurrency > 1) {
        const std::string conc_arch = inspect_gguf_model_info(bargs.model_path.c_str()).arch;
        if (conc_arch != "qwen4exp" && conc_arch != "nemochonk" &&
            !luce::common::arch_is_inkling2_family(conc_arch)) {
            bargs.paged_attention = true;
        }
    }
    // --max-ctx auto starts from the trained context; the backend lowers it to what its devices hold.
    if (bargs.device.fit_ctx) {
        const GgufMetadata meta = read_gguf_metadata(bargs.model_path, false);
        const bool fit_ok = (meta.general_architecture == "qwen4exp" ||
                             luce::common::arch_is_inkling2_family(meta.general_architecture));
        if (!fit_ok || meta.context_length <= 0) {
            std::fprintf(stderr, "[server] --max-ctx auto needs a model whose backend fits its context to the "
                                 "devices (Qwen3.8-Flash-Next, Inkling 2); give --max-ctx a token count\n");
            return 2;
        }
        bargs.device.max_ctx = meta.context_length;
    }
    if (sconfig.decode_kv_offload_bytes &&
        sconfig.decode_kv_offload_bytes != kAutoKvOffloadBytes && bargs.max_concurrency <= 1) {
        std::fprintf(stderr, "[server] --decode-kv-offload-mb requires --max-concurrency greater than 1\n");
        return 2;
    }
    // --pflash auto (the default): PFlash is on only when all required files
    // are available -- the drafter (--prefill-drafter) and all four PFlash
    // components (scoring head, segment probe, request probe, segment reranker)
    // with valid GGUF contracts matching the drafter.
    model.pflash_comps = luce::server::pflash_resolve_components();
    const auto & pflash_comps = model.pflash_comps;
    if (!model.pflash_set && !load_balancing && !sconfig.pflash_drafter_path.empty()) {
        if (!pflash_comps.complete()) {
            std::fprintf(stderr, "[server] PFlash off: --prefill-drafter is set but PFlash requires all four "
                                 "components (missing: %s)\n",
                                 pflash_comps.missing_summary().c_str());
        } else {
            std::string gguf_err;
            if (luce::common::validate_pflash_component_ggufs(
                    sconfig.pflash_drafter_path, pflash_comps.scoring_head,
                    pflash_comps.segment_probe, pflash_comps.request_probe,
                    pflash_comps.seg_reranker, gguf_err)) {
                sconfig.pflash = true;
                std::fprintf(stderr, "[server] PFlash on: --prefill-drafter and all four PFlash components are available "
                                     "(--pflash off turns it off)\n");
            } else {
                std::fprintf(stderr, "[server] PFlash off: PFlash GGUF contract check failed (%s)\n",
                                     gguf_err.c_str());
            }
        }
    }
    if (sconfig.pflash && !sconfig.pflash_drafter_path.empty()) {
        if (!pflash_comps.complete()) {
            std::fprintf(stderr, "[server] --pflash on requires all four PFlash components (missing: %s), "
                                 "or turn PFlash off\n",
                                 pflash_comps.missing_summary().c_str());
            return 2;
        }
        if (model.pflash_set) {
            std::string gguf_err;
            if (!luce::common::validate_pflash_component_ggufs(
                    sconfig.pflash_drafter_path, pflash_comps.scoring_head,
                    pflash_comps.segment_probe, pflash_comps.request_probe,
                    pflash_comps.seg_reranker, gguf_err)) {
                std::fprintf(stderr, "[server] --pflash on: PFlash GGUF contract check failed (%s), "
                                     "or turn PFlash off\n",
                                     gguf_err.c_str());
                return 2;
            }
        }
    }
    if (load_balancing && (bargs.device.is_multi_device() ||
            bargs.remote_draft.enabled() || bargs.remote_target_shard.enabled() ||
            sconfig.pflash ||
            !sconfig.pflash_upstream_base.empty() || sconfig.lazy_draft ||
            sconfig.freq_tracking || !sconfig.collect_routing_path.empty())) {
        std::fprintf(stderr, "[server] model '%s' requires local serving; compression, sharding, request-scoped drafts and routing collection are unsupported with load balancing\n", sconfig.model_name.c_str());
        return 2;
    }
    return 0;
}

static double bytes_to_gib(uint64_t bytes) {
    return (double) bytes / (1024.0 * 1024.0 * 1024.0);
}

static int qwen4exp_kvflash_pool(const ModelOptions & model) {
    const char * raw = !model.kvflash_pool.empty()
        ? model.kvflash_pool.c_str()
        : std::getenv("LUCE_KVFLASH");
    if (!kvflash_pool_requested(raw)) return 0;
    if (!kvflash_fixed_pool_requested(raw)) return -1;  // "auto"
    return std::atoi(raw);
}

// The KV cache a model block's context needs on its GPU(s), with its
// cache-type flags (already validated) as overrides; 0 when the family is not
// estimated or when `--max-ctx auto` sizes itself to the chosen devices.
static uint64_t model_kv_cache_bytes(const ModelOptions & model) {
    if (model.bargs.device.fit_ctx || model.bargs.model_path.empty()) return 0;
    const std::string arch = inspect_gguf_model_info(model.bargs.model_path.c_str()).arch;
    auto override_type = [](const std::string & name) {
        return name.empty() ? GGML_TYPE_COUNT : luce::parse_kv_type(name.c_str());
    };
    GgufKvCacheOptions opts;
    opts.cache_type_k = override_type(model.cache_type_k);
    opts.cache_type_v = override_type(model.cache_type_v);
    opts.max_concurrency = model.bargs.max_concurrency;
    opts.paged_attention = model.bargs.paged_attention;
    opts.kv_pool_tokens = model.bargs.kv_pool_tokens > 0 ? (uint64_t) model.bargs.kv_pool_tokens : 0;
    opts.chunk = model.bargs.chunk > 0 ? model.bargs.chunk : 512;
    opts.with_vision = model.bargs.mmproj_path.has_value();
    if (arch == "qwen4exp") {
        opts.kvflash_pool = qwen4exp_kvflash_pool(model);
        if (opts.kvflash_pool != 0) {
            const char * recall_env = std::getenv("LUCE_Q4_INDEXER_RECALL");
            opts.kvflash_recall = !(recall_env && std::strcmp(recall_env, "0") == 0);
        }
    }
    if (model.bargs.draft_path) opts.draft_path = *model.bargs.draft_path;
    opts.verify_width = model.bargs.verify_width;
    return gguf_kv_cache_bytes(model.bargs.model_path, model.bargs.device.max_ctx, opts);
}

// The placement `--target-device auto` picks for a model: availability over
// live device state, and the architecture's multi-GPU technique. A launch
// profile is a recipe qualified for one topology, so an explicit `--profile`
// lets auto pick only the device.
static AutoPlacement plan_auto_placement(const std::vector<GpuDeviceInfo> & devices,
                                         const BackendArgs & args,
                                         const GgufModelMemory & mem, uint64_t kv_bytes,
                                         bool allow_multi_gpu,
                                         uint64_t draft_bytes = 0,
                                         uint64_t rollback_bytes = 0,
                                         int qwen4_kvflash_pool = 0,
                                         uint64_t pflash_drafter_bytes = 0) {
    const std::string arch = inspect_gguf_model_info(args.model_path.c_str()).arch;
    AutoPlacementRequest request;
    request.model_bytes = mem.total_bytes;
    request.kv_bytes = kv_bytes;
    request.draft_bytes = draft_bytes;
    request.rollback_bytes = rollback_bytes;
    request.pflash_drafter_bytes = pflash_drafter_bytes;
    if (mem.has_expert_split) {
        request.target_min_bytes =
            arch_is_inkling2_family(arch) ? mem.total_bytes : mem.dense_bytes;
        request.expert_min_bytes =
            arch_is_deepseek4_family(arch) ? 0 : mem.expert_bytes;
    }
    // qwen4exp_backend.cpp:614,651 disables remote full-attention overflow whenever
    // any KVFlash pool is requested (kvflash_pool_ != 0).
    const bool qwen4_pooled = (arch == "qwen4exp") && (qwen4_kvflash_pool != 0);
    const bool inkling2_2dsd = arch_is_inkling2_family(arch) &&
        gguf_inkling2_uses_2dsd(args.model_path, args.draft_path.value_or(""), args.verify_width);
    request.expert_kv_overflow =
        (arch == "qwen4exp" && !qwen4_pooled) ||
        (arch_is_inkling2_family(arch) && !inkling2_2dsd);
    request.expert_can_stream = arch_is_deepseek4_family(arch) &&
        deepseek4_can_stream_expert_parallel(
            args.paged_attention, args.max_concurrency, mem.has_unstreamable_experts);
    request.technique = allow_multi_gpu ? auto_multi_gpu_technique(arch, args)
                                        : MultiGpuTechnique::None;
    request.can_offload = arch_has_expert_offload(arch);
    request.paged_expert_parallel = arch_is_deepseek4_family(arch) && args.paged_attention;
    return choose_auto_placement(devices, request);
}

static std::string auto_placement_devices(const AutoPlacement & placement) {
    const char * backend = placement_backend_name(compiled_placement_backend());
    std::string out;
    for (int gpu : placement.gpus) {
        out += std::string(out.empty() ? "" : ",") + backend + ":" + std::to_string(gpu);
    }
    return out;
}

// The decode drafter `--target-device auto` places with the target, and what
// the two cost beside each other: the drafter's weights, and the rollback
// checkpoints the target allocates at its first speculative request
// (migrate_prefill_cache). Only the single-sequence Qwen3.5/3.6/3.8 hybrid with
// an in-process drafter on no device of its own. Left alone: a profile (a
// recipe qualified for one topology), concurrent serving (it keeps the drafter
// on the target's GPU) and PFlash (its drafter follows the decode drafter, and
// parking is sized for it beside the target). Both 0: auto ignores the drafter.
static void auto_drafter_bytes(const ModelOptions & model,
                               uint64_t & draft_bytes, uint64_t & rollback_bytes) {
    draft_bytes = 0;
    rollback_bytes = 0;
    const BackendArgs & args = model.bargs;
    if (!args.draft_path || model.draft_device_set || model.profile ||
        args.remote_draft.enabled() || args.paged_attention || args.max_concurrency > 1 ||
        model.sconfig.pflash ||
        inspect_gguf_model_info(args.model_path.c_str()).arch != "qwen35") {
        return;
    }
    draft_bytes = gguf_model_bytes(*args.draft_path);
    if (draft_bytes == 0) return;

    // The verify width the backend sizes the checkpoints for (the
    // max_verify_tokens it passes to migrate_prefill_cache): the drafter's
    // block, or a DDTree's nodes.
    // --specla turns DDTree on during backend planning, after this runs.
    const bool tree = args.ddtree_mode || args.specla_mode;
    if (!args.fast_rollback && !tree) return;
    int block = args.draft_block_size > 0 ? args.draft_block_size
                                          : (int) gguf_draft_block_size(*args.draft_path);
    if (block <= 0) block = LUCE_DRAFT_BLOCK_SIZE;
    const int max_verify_tokens = tree ? std::max(block, args.ddtree_budget + 1) : block;
    const bool kvflash = !model.kvflash_pool.empty() || std::getenv("LUCE_KVFLASH") != nullptr;
    rollback_bytes = gguf_rollback_cache_bytes(
        args.model_path, max_verify_tokens,
        luce::common::resolve_chain_rollback_policy().checkpoint_f32,
        /*specla=*/args.specla_mode && args.fast_rollback && !kvflash);
}

// Forward declaration: resolve_auto_target_device may roll back an auto-applied
// multi-GPU default profile's environment defaults on single-GPU fallback.
static std::set<std::string> & installed_env_defaults();

// --target-device auto: bind the model block to the placement the policy picks.
static bool resolve_auto_target_device(ModelOptions & model) {
    const std::vector<GpuDeviceInfo> devices = enumerate_gpu_devices(/*query_free=*/true);
    GgufModelMemory mem = gguf_model_memory(
        model.bargs.model_path, /*allow_missing_extra_shards=*/model.bargs.ple_path.has_value());
    if (mem.total_bytes == 0) {
        std::fprintf(stderr, "[server] --target-device auto: cannot read model %s\n",
                     model.bargs.model_path.c_str());
        return false;
    }
    const uint64_t lora_bytes = estimate_lora_adapters_bytes(model.bargs.loras);
    mem.total_bytes = sat_add_u64(mem.total_bytes, lora_bytes);
    if (mem.has_expert_split) {
        mem.dense_bytes = sat_add_u64(mem.dense_bytes, lora_bytes);
    }
    const uint64_t model_bytes = mem.total_bytes;
    // One sequence at --max-ctx must fit (or all slots for full-cache models);
    // paged serving and `--max-ctx auto` size themselves from remaining memory.
    // Resident PFlash reserves device memory beside the model on the PFlash
    // drafter's GPU (weights + per-context-token scoring workspace). When the
    // user did not pin --prefill-drafter-device / --draft-device, pass it to
    // auto placement so a fast discrete GPU can hold the model alone while the
    // PFlash drafter moves to another GPU, or auto falls back to a larger GPU.
    uint64_t pflash_reserve_bytes = 0;
    uint64_t pflash_auto_bytes = 0;
    int pflash_explicit_gpu = -1;
    if (model.sconfig.pflash) {
        const std::string auto_arch =
            inspect_gguf_model_info(model.bargs.model_path.c_str()).arch;
        const bool needs_resident_pflash = pflash_uses_resident_reserve(
            auto_arch, model.bargs.device.fit_ctx, model.sconfig.pflash_skip_park,
            model.bargs.max_concurrency);
        // --prefill-drafter-device with --target-device auto is already refused
        // by pflash_drafter_device_refusal(); only --draft-device can pin here.
        const bool local_drafter =
            !model.draft_device_set ||
            resolved_placement_backend(model.bargs.draft_device.backend) ==
                compiled_placement_backend();
        if (needs_resident_pflash && local_drafter) {
            std::error_code size_error;
            const auto drafter_bytes =
                std::filesystem::file_size(model.sconfig.pflash_drafter_path, size_error);
            // --max-ctx auto starts at the trained context and shrinks inside
            // the backend; charge only the minimum viable context here so
            // single-GPU fitting is not rejected prematurely.
            const int reserve_ctx = model.bargs.device.fit_ctx
                ? std::min(model.bargs.device.max_ctx, 4096)
                : model.bargs.device.max_ctx;
            const uint64_t reserve = (uint64_t) pflash_concurrent_reserve_bytes(
                size_error ? 0 : (long long) drafter_bytes, reserve_ctx);
            if (model.draft_device_set && model.bargs.draft_device.gpu >= 0) {
                pflash_reserve_bytes = reserve;
                pflash_explicit_gpu = model.bargs.draft_device.gpu;
            } else {
                pflash_auto_bytes = reserve;
            }
        }
    }
    std::vector<GpuDeviceInfo> placement_devices = devices;
    bool pinned_pflash_invalid = false;
    std::string pinned_pflash_reason;
    uint64_t pinned_pflash_orig_cap = 0;
    if (pflash_explicit_gpu >= 0 && pflash_reserve_bytes > 0) {
        const auto it = std::find_if(placement_devices.begin(), placement_devices.end(),
            [&](const GpuDeviceInfo & d) { return d.index == pflash_explicit_gpu; });
        if (it == placement_devices.end()) {
            pinned_pflash_invalid = true;
            pinned_pflash_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                   " was not found";
        } else if (it->busy) {
            pinned_pflash_invalid = true;
            pinned_pflash_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                   " is busy" + (it->busy_by.empty() ? "" : " (" + it->busy_by + ")");
        } else {
            pinned_pflash_orig_cap = auto_device_capacity(*it);
            if (pinned_pflash_orig_cap < pflash_reserve_bytes) {
                pinned_pflash_invalid = true;
                pinned_pflash_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                       " does not have enough free memory for its PFlash reserve";
            } else {
                it->free_bytes = pinned_pflash_orig_cap - pflash_reserve_bytes;
            }
        }
    }
    const uint64_t kv_bytes = model_kv_cache_bytes(model);
    for (const GpuDeviceInfo & device : devices) {
        std::fprintf(stderr,
            "[server] --target-device auto: %s:%d (%s, %s) %.1f GiB free%s%s\n",
            placement_backend_name(compiled_placement_backend()), device.index,
            device.name.c_str(), device.arch.c_str(), bytes_to_gib(auto_device_capacity(device)),
            device.busy ? ", busy: " : "", device.busy_by.c_str());
    }
    uint64_t draft_bytes = 0, rollback_bytes = 0;
    auto_drafter_bytes(model, draft_bytes, rollback_bytes);
    const bool allow_multi_gpu = !model.profile || model.profile_by_default;
    AutoPlacement placement = pinned_pflash_invalid
        ? AutoPlacement{}
        : plan_auto_placement(
              placement_devices, model.bargs, mem, kv_bytes,
              allow_multi_gpu, draft_bytes, rollback_bytes, qwen4exp_kvflash_pool(model),
              pflash_auto_bytes);
    if (!pinned_pflash_invalid && pflash_explicit_gpu >= 0 && pflash_reserve_bytes > 0 &&
        !placement.gpus.empty()) {
        const bool pinned_on_model = std::find(placement.gpus.begin(), placement.gpus.end(),
                                               pflash_explicit_gpu) != placement.gpus.end();
        if (!pinned_on_model && pinned_pflash_orig_cap < auto_device_required_bytes(pflash_reserve_bytes)) {
            pinned_pflash_invalid = true;
            pinned_pflash_reason = "pinned PFlash GPU " + std::to_string(pflash_explicit_gpu) +
                                   " does not have enough free memory for its PFlash reserve";
            placement.gpus.clear();
        }
    }
    uint64_t active_pflash_bytes =
        pflash_auto_bytes > 0 ? pflash_auto_bytes
                              : (pflash_explicit_gpu >= 0 ? pflash_reserve_bytes : 0);
    if ((pinned_pflash_invalid || placement.gpus.empty()) &&
        active_pflash_bytes > 0 && !model.pflash_set) {
        const AutoPlacement without_pflash = plan_auto_placement(
            devices, model.bargs, mem, model_kv_cache_bytes(model),
            allow_multi_gpu, draft_bytes, rollback_bytes, qwen4exp_kvflash_pool(model),
            /*pflash_drafter_bytes=*/0);
        if (!without_pflash.gpus.empty()) {
            if (pinned_pflash_invalid) {
                std::fprintf(stderr, "[server] PFlash off: %s\n", pinned_pflash_reason.c_str());
                model.pflash_pin_rejected = true;
            } else {
                std::fprintf(stderr,
                    "[server] PFlash off: --target-device auto found no GPU with room for its %.1f GiB reserve\n",
                    bytes_to_gib(active_pflash_bytes));
            }
            model.sconfig.pflash = false;
            pflash_auto_bytes = 0;
            pflash_reserve_bytes = 0;
            pflash_explicit_gpu = -1;
            active_pflash_bytes = 0;
            pinned_pflash_invalid = false;
            placement = without_pflash;
        }
    }
    if (pinned_pflash_invalid || placement.gpus.empty()) {
        const std::string & reason = pinned_pflash_invalid ? pinned_pflash_reason : placement.reason;
        std::string pflash_note;
        if (active_pflash_bytes > 0) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), " + %.1f GiB PFlash", bytes_to_gib(active_pflash_bytes));
            pflash_note = buf;
        }
        if (mem.has_expert_split) {
            std::fprintf(stderr,
                "[server] --target-device auto: %s (%.1f GiB model [%.1f GiB dense + %.1f GiB experts] + %.1f GiB KV%s)\n",
                reason.c_str(), bytes_to_gib(model_bytes),
                bytes_to_gib(mem.dense_bytes), bytes_to_gib(mem.expert_bytes),
                bytes_to_gib(kv_bytes), pflash_note.c_str());
        } else {
            std::fprintf(stderr, "[server] --target-device auto: %s (%.1f GiB model + %.1f GiB KV%s)\n",
                         reason.c_str(), bytes_to_gib(model_bytes),
                         bytes_to_gib(kv_bytes), pflash_note.c_str());
        }
        return false;
    }
    DevicePlacement & target = model.bargs.device;
    const PlacementBackend backend = compiled_placement_backend();
    target.backend = backend;
    target.gpu = placement.gpus[0];
    auto profile_injected = [&](const char * flag) {
        return std::any_of(model.profile_injected_flags.begin(), model.profile_injected_flags.end(),
            [&](const std::string & f) { return luce::server::launch_flags_overlap(f, flag); });
    };
    if (placement.technique == MultiGpuTechnique::LayerSplit) {
        target.split_mode = TargetSplitMode::Layer;
        target.layer_split_gpus = placement.gpus;
        target.layer_split_backends.assign(placement.gpus.size(), backend);
        target.layer_split_weights = placement.layer_weights;
    } else if (placement.technique == MultiGpuTechnique::ExpertParallel) {
        DevicePlacement expert;
        expert.backend = backend;
        expert.gpu = placement.gpus[1];
        model.expert_device = expert;
        model.bargs.expert_device = expert;
        // The routed-expert join copies between the two GPUs every layer.
        target.peer_access = true;
    } else if (model.profile && model.profile_by_default &&
               luce::server::profile_is_multi_gpu(*model.profile)) {
        // An auto-applied multi-GPU default profile (e.g. ds41-halo) must not
        // stay active when auto falls back to a single GPU (e.g. GPU 0 busy).
        // Only undo flags and env defaults that the profile actually injected,
        // preserving any explicit CLI or environment overrides.
        std::fprintf(stderr,
            "[server] --target-device auto: single-GPU placement; ignoring default profile %s%s\n",
            model.profile->name.c_str(),
            model.profile_installed_env.empty() ? "" : " and rolling back its environment defaults");
        if (profile_injected("--expert-placement"))      model.bargs.expert_placement.clear();
        if (profile_injected("--ds4-router-bias"))       model.bargs.ds4_router_bias.clear();
        if (profile_injected("--ds4-protected-experts")) model.bargs.ds4_protected_experts.clear();
        if (profile_injected("--peer-access"))           target.peer_access = false;
        for (const auto & [env_name, env_val] : model.profile_installed_env) {
            const char * cur = std::getenv(env_name.c_str());
            if (cur && env_val == cur) {
                unset_environment_variable(env_name.c_str());
            }
            installed_env_defaults().erase(env_name);
        }
        model.profile_installed_env.clear();
        model.profile.reset();
    }
    std::string split_detail;
    if (placement.technique == MultiGpuTechnique::ExpertParallel &&
        placement.gpus.size() >= 2 && mem.has_expert_split) {
        auto free_for = [&](int idx) -> uint64_t {
            for (const GpuDeviceInfo & d : devices) {
                if (d.index == idx) return auto_device_capacity(d);
            }
            return 0;
        };
        const char * bname = placement_backend_name(backend);
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            " (dense %.1f GiB, experts %.1f GiB; target %s:%d %.1f GiB free, expert %s:%d %.1f GiB free)",
            bytes_to_gib(mem.dense_bytes), bytes_to_gib(mem.expert_bytes),
            bname, placement.gpus[0], bytes_to_gib(free_for(placement.gpus[0])),
            bname, placement.gpus[1], bytes_to_gib(free_for(placement.gpus[1])));
        split_detail = buf;
    }
    std::fprintf(stderr,
        "[server] --target-device auto: %s on %s for a %.1f GiB model + %.1f GiB KV at %d tokens%s: %s\n",
        multi_gpu_technique_name(placement.technique), auto_placement_devices(placement).c_str(),
        bytes_to_gib(model_bytes), bytes_to_gib(kv_bytes), target.max_ctx,
        split_detail.c_str(), placement.reason.c_str());
    if (placement.draft_gpu >= 0) {
        // An explicit placement from here on: resolve_draft_placement() keeps it.
        model.bargs.draft_device.backend = backend;
        model.bargs.draft_device.gpu = placement.draft_gpu;
        model.draft_device_set = true;
        std::fprintf(stderr,
            "[server] --target-device auto: drafter on %s:%d: beside the model on %s:%d its %.1f GiB "
            "and the %.1f GiB of rollback checkpoints do not fit\n",
            placement_backend_name(backend), placement.draft_gpu,
            placement_backend_name(backend), target.gpu,
            bytes_to_gib(draft_bytes), bytes_to_gib(rollback_bytes));
    }
    if (placement.pflash_drafter_gpu >= 0) {
        DevicePlacement pf_dev;
        pf_dev.backend = backend;
        pf_dev.gpu = placement.pflash_drafter_gpu;
        model.pflash_drafter_device = pf_dev;
        model.bargs.kvflash_drafter_gpu = pf_dev.gpu;
        std::fprintf(stderr,
            "[server] --target-device auto: PFlash drafter on %s:%d: beside the model on %s:%d its %.1f GiB "
            "reserve does not fit\n",
            placement_backend_name(backend), placement.pflash_drafter_gpu,
            placement_backend_name(backend), target.gpu,
            bytes_to_gib(pflash_auto_bytes));
    }
    return true;
}

// After a failed load on a fixed device, name the device auto would pick when
// the fixed one is too small for the model and a different one is available.
static void print_target_device_hint(const std::string & model_path,
                                     const DevicePlacement & target,
                                     uint64_t kv_bytes,
                                     bool has_prefill_drafter_device = false) {
    if (model_path.empty() || target.is_multi_device()) return;
    const std::vector<GpuDeviceInfo> devices = enumerate_gpu_devices();
    const uint64_t model_bytes = gguf_model_memory(model_path).total_bytes;
    if (devices.size() < 2 || model_bytes == 0) return;
    if (target.gpu < 0 || (size_t) target.gpu >= devices.size()) return;
    const GpuDeviceInfo & current = devices[(size_t) target.gpu];
    if (current.total_bytes >= auto_device_required_bytes(model_bytes, kv_bytes)) return;
    const AutoDeviceChoice choice = choose_auto_target_device(devices, model_bytes, kv_bytes);
    if (choice.index < 0 || choice.index == target.gpu) return;
    const GpuDeviceInfo & better = devices[(size_t) choice.index];
    const char * backend = placement_backend_name(compiled_placement_backend());
    std::fprintf(stderr,
        "[server] hint: the %.1f GiB model is too large for %s:%d (%s, %.1f GiB). "
        "%s:%d (%s, %s, %.1f GiB) is the better fit: pass --target-device %s:%d"
        "%s (see --list-devices).\n",
        bytes_to_gib(model_bytes), backend, target.gpu, current.name.c_str(),
        bytes_to_gib(current.total_bytes), backend, choice.index, better.name.c_str(),
        better.arch.c_str(), bytes_to_gib(better.total_bytes), backend, choice.index,
        has_prefill_drafter_device ? "" : " or --target-device auto");
}

// --expert-device: in-process expert parallelism. For DeepSeek4 the flag is the
// command-line spelling of LUCE_DS4_MOE_TP=1 LUCE_DS4_MOE_TP_INPROC=1
// LUCE_DS4_MOE_TP_GPU=<n> LUCE_DS4_MOE_TP_BACKEND=<backend>; Qwen3.8-Flash-Next
// (qwen4exp) reads it from the backend plan.
static bool apply_expert_device(const DevicePlacement & expert,
                                const BackendPlan & plan) {
    const DevicePlacement & target = plan.placement().target;
    const bool qwen4exp = plan.arch() == "qwen4exp";
    const bool inkling2 = luce::common::arch_is_inkling2_family(plan.arch());
    const bool nemochonk = plan.arch() == "nemochonk";
    if (!luce::common::arch_supports_expert_parallel(plan.arch())) {
        std::fprintf(stderr,
            "[server] --expert-device is only valid for DeepSeek V4 / V4.1, Qwen3.8-Flash-Next, Inkling 2, and NemoChonk models "
            "(detected '%s')\n",
            plan.arch().c_str());
        return false;
    }
    if (target.is_multi_device() || plan.placement().remote_target_shard.enabled()) {
        std::fprintf(stderr, "[server] --expert-device requires one local --target-device\n");
        return false;
    }
    const PlacementBackend compiled = compiled_placement_backend();
    const PlacementBackend target_backend =
        target.backend == PlacementBackend::Auto ? compiled : target.backend;
    const PlacementBackend expert_backend =
        expert.backend == PlacementBackend::Auto ? compiled : expert.backend;
    if (expert_backend == target_backend && expert.gpu == target.gpu) {
        std::fprintf(stderr, "[server] --expert-device must differ from the target device\n");
        return false;
    }
    if (qwen4exp || inkling2 || nemochonk) return true;
    const std::string gpu = std::to_string(expert.gpu);
    set_environment_variable("LUCE_DS4_MOE_TP", "1", true);
    set_environment_variable("LUCE_DS4_MOE_TP_INPROC", "1", true);
    set_environment_variable("LUCE_DS4_MOE_TP_GPU", gpu.c_str(), true);
    set_environment_variable("LUCE_DS4_MOE_TP_BACKEND",
                             placement_backend_name(expert_backend), true);
    return true;
}

// Variables an earlier set of defaults installed (cluster mode before a
// launch profile): a later set leaves them alone without calling them explicit.
static std::set<std::string> & installed_env_defaults() {
    static std::set<std::string> names;
    return names;
}

// Install a set of environment defaults. Variables that are already set keep
// their value, and the log names the ones the operator set.
// `leave_out` (optional) names defaults this launch must not install.
// `installed_out` (optional) records the names newly installed by this call.
static void apply_env_defaults(const std::string & owner,
                               const std::vector<luce::server::LaunchProfileEnv> & defaults,
                               bool (*leave_out)(std::string_view) = nullptr,
                               std::vector<std::pair<std::string, std::string>> * installed_out = nullptr) {
    if (defaults.empty()) return;
    int applied = 0;
    std::string kept_env, left_out;
    for (const luce::server::LaunchProfileEnv & env : defaults) {
        if (leave_out && leave_out(env.name)) {
            left_out += std::string(left_out.empty() ? "" : ", ") + env.name;
            continue;
        }
        if (std::getenv(env.name.c_str())) {
            if (!installed_env_defaults().count(env.name)) {
                kept_env += std::string(kept_env.empty() ? "" : ", ") + env.name;
            }
            continue;
        }
        set_environment_variable(env.name.c_str(), env.value.c_str(), false);
        installed_env_defaults().insert(env.name);
        if (installed_out) installed_out->emplace_back(env.name, env.value);
        ++applied;
    }
    std::fprintf(stderr, "[server] %s: %d environment defaults applied%s%s%s%s\n",
                 owner.c_str(), applied,
                 kept_env.empty() ? "" : "; kept explicit ",
                 kept_env.c_str(),
                 left_out.empty() ? "" : "; left out (not qualified with this launch) ",
                 left_out.c_str());
}

// Paged DeepSeek V4.1 serving is qualified with the default expert-owner
// kernels only: the profile's TP switches stay out under --paged-attention.
static void apply_launch_profile_env(const luce::server::LaunchProfile & profile,
                                     bool paged_deepseek41,
                                     std::vector<std::pair<std::string, std::string>> * installed_out = nullptr) {
    apply_env_defaults(std::string("profile ") + profile.name, profile.env,
                       paged_deepseek41 ? &luce::common::deepseek41_paged_unqualified_env : nullptr,
                       installed_out);
}

static int load_model(ModelOptions & model, LoadedModel & loaded, bool multi_model) {
    // Cluster mode's defaults go in before a profile's, so they win over it.
    if (model.bargs.cluster.enabled()) {
        apply_env_defaults("cluster mode", luce::server::cluster_launch_env());
    }
    // Install profile environment before the first HIP/CUDA runtime call
    // (including enumerate_gpu_devices in resolve_auto_target_device) so
    // runtime-init flags such as GPU_MAX_HW_QUEUES and HSA_FORCE_FINE_GRAIN_PCIE
    // take effect. Multi-GPU default profiles roll these back on single-GPU fallback.
    if (model.profile) {
        const bool paged_deepseek41 = model.bargs.paged_attention &&
            inspect_gguf_model_info(model.bargs.model_path.c_str()).arch == "deepseek41";
        apply_launch_profile_env(*model.profile, paged_deepseek41, &model.profile_installed_env);
    }
    if (!model.adaptive_experts_tau.empty())
        set_environment_variable("LUCE_ADAPTIVE_K_TAU", model.adaptive_experts_tau.c_str(), false);
    // Apply shipped KVFlash recall defaults first, then CLI overrides, and
    // render the startup banner from the final resolved configuration.
    if (!model.kvflash_pool.empty()) {
        const std::string arch = inspect_gguf_model_info(model.bargs.model_path.c_str()).arch;
        const bool preselect_from_env = [] {
            const char * v = std::getenv("LUCE_KVFLASH_PREFILL_RESELECT");
            return v != nullptr && *v != '\0';
        }();
        if (preselect_from_env) {
            const std::string refusal = luce::common::kvflash_retired_reselect_refusal(
                std::getenv("LUCE_KVFLASH_PREFILL_RESELECT"));
            if (!refusal.empty()) {
                std::fprintf(stderr, "[kvflash] %s\n", refusal.c_str());
                return 2;
            }
        }
        apply_env_defaults("KVFlash recall", luce::server::kvflash_recall_env(arch));
        set_environment_variable("LUCE_KVFLASH", model.kvflash_pool.c_str(), true);
        if (!model.kvflash_policy.empty())
            set_environment_variable("LUCE_KVFLASH_POLICY", model.kvflash_policy.c_str(), true);
        if (!model.kvflash_tau.empty())
            set_environment_variable("LUCE_KVFLASH_TAU", model.kvflash_tau.c_str(), true);
        std::fprintf(stderr, "[kvflash] %s\n", luce::server::kvflash_recall_banner(arch, [&](const char * k) {
            if (!preselect_from_env && std::strcmp(k, "LUCE_KVFLASH_PREFILL_RESELECT") == 0) {
                return std::string();
            }
            const char * v = std::getenv(k);
            return std::string(v ? v : "");
        }, /*concurrent=*/model.bargs.max_concurrency > 1).c_str());
    } else {
        if (!model.kvflash_policy.empty())
            set_environment_variable("LUCE_KVFLASH_POLICY", model.kvflash_policy.c_str(), true);
        if (!model.kvflash_tau.empty())
            set_environment_variable("LUCE_KVFLASH_TAU", model.kvflash_tau.c_str(), true);
    }
    // /props.kvflash reads the variables the backend reads, once the flags above have set them.
    if (const char * pool = std::getenv("LUCE_KVFLASH"); pool && *pool) {
        const auto env = [](const char * k) { const char * v = std::getenv(k); return std::string(v ? v : ""); };
        model.sconfig.kvflash_enabled     = true;
        model.sconfig.kvflash_pool_tokens = std::max(0, std::atoi(pool));  // 0: "auto", sized at load
        model.sconfig.kvflash_recall_mode = luce::server::kvflash_recall_mode(
            inspect_gguf_model_info(model.bargs.model_path.c_str()).arch, env("LUCE_KVFLASH_PREFILL_RESELECT"),
            env("LUCE_KVFLASH_POLICY"));
    }
    // KVFlash can use this drafter even when prefill compression is off.
    if (!model.sconfig.pflash_drafter_path.empty())
        set_environment_variable("LUCE_KVFLASH_DRAFTER", model.sconfig.pflash_drafter_path.c_str(), true);
    if (model.pflash_drafter_device && model.pflash_drafter_device->gpu >= 0) {
        model.bargs.kvflash_drafter_gpu = model.pflash_drafter_device->gpu;
    }
    auto & bargs = model.bargs;
    auto & sconfig = model.sconfig;
    if (const char * refusal = pflash_drafter_device_refusal(
            bargs.device, model.target_device_auto, model.pflash_drafter_device)) {
        std::fprintf(stderr, "[server] --prefill-drafter-device %s\n", refusal);
        return 2;
    }
    if (!sconfig.pflash && sconfig.kvflash_enabled && !sconfig.pflash_drafter_path.empty() &&
        model.pflash_comps.complete()) {
        // KVFlash Mode 5 can use the four PFlash v3 assets even when prefill compression is off.
        std::string gguf_err;
        if (luce::common::validate_pflash_component_ggufs(
                sconfig.pflash_drafter_path, model.pflash_comps.scoring_head,
                model.pflash_comps.segment_probe, model.pflash_comps.request_probe,
                model.pflash_comps.seg_reranker, gguf_err)) {
            const auto release_env = luce::server::pflash_release_env(model.pflash_comps);
            if (!release_env.empty()) {
                apply_env_defaults("KVFlash PFlash assets", release_env);
            }
        } else if (sconfig.kvflash_recall_mode == "prefill-reselect=5") {
            std::fprintf(stderr,
                "[server] KVFlash mode 5: PFlash GGUF contract check failed (%s)\n",
                gguf_err.c_str());
            return 2;
        } else {
            std::fprintf(stderr,
                "[server] KVFlash PFlash assets skipped: GGUF contract check failed (%s)\n",
                gguf_err.c_str());
        }
    }
    if (sconfig.pflash) {
        if (!model.pflash_comps.complete()) {
            std::fprintf(stderr,
                "[server] PFlash requires all four PFlash components (missing: %s)\n",
                model.pflash_comps.missing_summary().c_str());
            return 1;
        }
        // Publish the startup-resolved component paths (no second filesystem scan)
        // and apply the measured release profile for unset CLI flags.
        const auto release_env = luce::server::pflash_release_env(model.pflash_comps);
        if (!release_env.empty()) {
            apply_env_defaults("PFlash release profile", release_env);
            if (!model.pflash_threshold_set) {
                sconfig.pflash_threshold = luce::server::kPFlashReleaseThreshold;
            }
            if (!model.pflash_ratio_set) {
                sconfig.pflash_curve = luce::server::pflash_release_curve();
                sconfig.pflash_adaptive_keep = true;
            }
        }
        std::string error;
        if (!http_detail::validate_pflash_environment(error)) {
            std::fprintf(stderr, "[server] invalid PFlash configuration: %s\n", error.c_str());
            return 1;
        }
        // Concurrent dense Qwen3.5 / Muse Glimmer serving and NemoChonk
        // (which always runs on BatchScheduler) compress on a thread of their
        // own while the slots decode: the target stays resident and the drafter
        // must be released after each prompt. Exact device colocation and
        // kv_pool_reserve_bytes are resolved below once target/draft placement
        // finishes.
        const std::string pf_arch = inspect_gguf_model_info(bargs.model_path.c_str()).arch;
        const bool concurrent_paged_pflash =
            bargs.max_concurrency > 1 &&
            (pf_arch == "qwen35" || luce::common::arch_is_muse_glimmer_family(pf_arch));
        const bool nemochonk_scheduler_pflash = (pf_arch == "nemochonk");
        if (concurrent_paged_pflash || nemochonk_scheduler_pflash) {
            if (sconfig.draft_residency == DraftResidencyPolicy::Persistent) {
                if (!model.pflash_set) {
                    std::fprintf(stderr,
                        "[server] PFlash off: --draft-residency persistent cannot combine with "
                        "concurrent serving or NemoChonk\n");
                    sconfig.pflash = false;
                } else {
                    std::fprintf(stderr,
                        "[server] PFlash with concurrent serving or NemoChonk needs the drafter released after "
                        "each prompt: --draft-residency persistent keeps its scoring sessions on the "
                        "device, outside the memory reserved for it\n");
                    return 1;
                }
            }
            if (sconfig.pflash && !sconfig.pflash_skip_park) {
                sconfig.pflash_skip_park = true;
                std::fprintf(stderr,
                    "[server] PFlash with --max-concurrency %d (%s): the drafter scores beside the "
                    "resident target (--prefill-skip-park)\n",
                    bargs.max_concurrency, pf_arch.c_str());
            }
        }
    }
    auto & spark_autotune = model.spark_autotune;
    auto & spark_slots = model.spark_slots;
    auto & spark_vram_gib = model.spark_vram_gib;
    auto & cache_type_k = model.cache_type_k;
    auto & cache_type_v = model.cache_type_v;
    auto & fast_rollback_forced_off = model.fast_rollback_forced_off;
    auto & target_split_fast_rollback_cli = model.target_split_fast_rollback_cli;
    auto & cli_set = model.cli_set;
    auto & chat_codec_set = model.chat_codec_set;
    auto & legacy_max_tokens_set = model.legacy_max_tokens_set;
    auto & legacy_max_tokens_val = model.legacy_max_tokens_val;
    if (fast_rollback_forced_off) {
        bargs.fast_rollback = false;
        target_split_fast_rollback_cli = false;
        // This is the global rollback kill switch, including an externally
        // supplied layer-split opt-in.
        unset_environment_variable("LUCE_SPLIT_FAST_ROLLBACK");
    } else if (target_split_fast_rollback_cli) {
        if (!bargs.device.is_layer_split()) {
            std::fprintf(stderr,
                "[server] --target-split-fast-rollback requires "
                "--target-devices with at least two local devices\n");
            return 2;
        }
        if (bargs.device.is_mixed_layer_split() ||
            bargs.remote_target_shard.enabled()) {
            std::fprintf(stderr,
                "[server] --target-split-fast-rollback supports only local "
                "same-backend target splits\n");
            return 2;
        }
        set_environment_variable("LUCE_SPLIT_FAST_ROLLBACK", "1", true);
    }

    // Resolve documented environment defaults before factory preparation so
    // compatibility warnings describe the effective backend configuration.
    // An explicit --draft-swa value continues to take precedence.
    if (bargs.draft_swa_window == 0) {
        if (const char * e = std::getenv("LUCE_DRAFT_SWA")) {
            bargs.draft_swa_window = std::atoi(e);
        }
    }

    if (model.target_device_auto && !resolve_auto_target_device(model)) {
        return 1;
    }
    bargs.draft_device = resolve_draft_placement(
        bargs.draft_device, model.draft_device_set, bargs.device,
        model.target_device_auto);

    // PFlash beside Qwen3.8-Flash (qwen4exp), NemoChonk (nemochonk), or
    // Inkling 2 (inkling2_loop / inkling2, when sizing context automatically
    // or explicitly skipping park): the drafter scores each prompt beside the
    // resident model, which sizes its context and prompt chunk with the
    // drafter's room kept free on the drafter's GPU: its weights and the
    // scoring workspace per prompt token measured for concurrent Qwen3.5 (the
    // same drafter, whatever the target).
    if (sconfig.pflash) {
        const std::string pflash_arch = inspect_gguf_model_info(bargs.model_path.c_str()).arch;
        const DevicePlacement eff_pflash_dev =
            pflash_drafter_device(bargs.draft_device, model.pflash_drafter_device);
        const bool same_backend =
            resolved_placement_backend(bargs.device.backend) ==
            resolved_placement_backend(eff_pflash_dev.backend);
        const std::vector<int> target_gpus = bargs.device.is_multi_device()
            ? bargs.device.layer_split_gpus
            : std::vector<int>{bargs.device.gpu};
        const bool drafter_on_any_target = same_backend &&
            std::find(target_gpus.begin(), target_gpus.end(),
                      eff_pflash_dev.gpu) != target_gpus.end();
        const bool drafter_on_model_gpu = drafter_on_any_target ||
            (model.expert_device && same_backend &&
             eff_pflash_dev.gpu == model.expert_device->gpu);
        const bool concurrent_paged_pflash =
            bargs.max_concurrency > 1 &&
            (pflash_arch == "qwen35" ||
             luce::common::arch_is_muse_glimmer_family(pflash_arch));
        if (concurrent_paged_pflash && drafter_on_any_target) {
            std::error_code size_error;
            const auto drafter_bytes =
                std::filesystem::file_size(sconfig.pflash_drafter_path, size_error);
            bargs.kv_pool_reserve_bytes = pflash_concurrent_reserve_bytes(
                size_error ? 0 : (long long) drafter_bytes, bargs.device.max_ctx);
            std::fprintf(stderr,
                "[server] PFlash with --max-concurrency %d: %.2f GiB of device memory "
                "reserved for the drafter, for prompts up to %d tokens\n",
                bargs.max_concurrency, bargs.kv_pool_reserve_bytes / 1073741824.0,
                bargs.device.max_ctx);
        }
        // On a GPU of its own (apart from every target shard) the drafter needs
        // no room on the target's: the paged pool keeps all of it, and a single
        // request is not parked.
        if (!drafter_on_any_target) {
            sconfig.pflash_skip_park = true;
            std::fprintf(stderr,
                "[server] PFlash drafter on gpu %d, apart from the target: nothing reserved "
                "or parked on the target's GPU\n", eff_pflash_dev.gpu);
        }
        const bool pflash_resident_reserve =
            drafter_on_model_gpu && !concurrent_paged_pflash &&
            pflash_uses_resident_reserve(pflash_arch, bargs.device.fit_ctx,
                                         sconfig.pflash_skip_park, bargs.max_concurrency);
        if (pflash_resident_reserve) {
            std::error_code size_error;
            const auto drafter_bytes =
                std::filesystem::file_size(sconfig.pflash_drafter_path, size_error);
            bargs.pflash_reserve_gpu = eff_pflash_dev.gpu;
            bargs.pflash_reserve_bytes = size_error ? 0 : (long long) drafter_bytes;
            bargs.pflash_reserve_bytes_per_token = kPFlashScoringBytesPerToken;
            // Parking would drop and reload the whole model for every prompt.
            sconfig.pflash_skip_park = true;
            std::fprintf(stderr,
                "[server] PFlash: the drafter scores beside the resident model (--prefill-skip-park); where the model "
                "plans its context on gpu %d (target or expert device) it keeps %.2f GiB plus %lld KiB per context "
                "token free there for it\n",
                bargs.pflash_reserve_gpu,
                bargs.pflash_reserve_bytes / 1073741824.0, kPFlashScoringBytesPerToken / 1024);
        }
    }

    // Explicit --cache-type-* overrides enter the request here; the qwen35
    // env/default resolution runs inside prepare_backend() once the model
    // architecture is known. Other families still consume their env vars.
    if (!cache_type_k.empty())
        bargs.cache_type_k = luce::parse_kv_type(cache_type_k.c_str());
    if (!cache_type_v.empty())
        bargs.cache_type_v = luce::parse_kv_type(cache_type_v.c_str());

    // Ask the factory to resolve model/placement facts and apply its feature
    // admission policy before any setup work. server_main only maps the
    // categorized result to the existing process exit convention.
    bargs.routing_stats_requested =
        sconfig.freq_tracking || !sconfig.collect_routing_path.empty();

    // ── Expert-parallel cluster: structural validation, RCCL environment.
    // The request descriptor the head broadcasts carries no prefix-cache
    // restore points and snapshots are not shipped between ranks, so every
    // snapshot cache stays off on a cluster rank.
    const luce::cluster::ClusterConfig cluster_cfg = bargs.cluster;
    if (cluster_cfg.enabled() || cluster_cfg.rank >= 0 || cluster_cfg.dense_rank != -1) {
        if (!cluster_cfg.enabled()) {
            std::fprintf(stderr, "[server] %s requires --cluster-size\n",
                         cluster_cfg.rank >= 0 ? "--cluster-rank" : "--cluster-dense-rank");
            return 2;
        }
        const std::string cluster_error = cluster_cfg.validate();
        if (!cluster_error.empty()) {
            std::fprintf(stderr, "[server] %s\n", cluster_error.c_str());
            return 2;
        }
        // Rank 0 reloads alone after PFlash scoring and keeps the prompt
        // chunks both ranks agreed at start-up; a drafter left on its device
        // could leave too little room for them.
        if (cluster_cfg.dense_rank == 0 && sconfig.pflash &&
            sconfig.draft_residency == DraftResidencyPolicy::Persistent) {
            std::fprintf(stderr,
                "[server] PFlash with --cluster-dense-rank 0 needs the drafter released after "
                "each prompt: --draft-residency persistent keeps it on the device while rank 0 "
                "keeps the prompt chunks agreed with rank 1\n");
            return 2;
        }
        // Rank 1 holds no second owner, so it refuses every picture request
        // that rank 0 would start.
        if (cluster_cfg.dense_rank == 0 && bargs.mmproj_path) {
            std::fprintf(stderr, "[server] --mmproj is not supported with --cluster-dense-rank 0\n");
            return 2;
        }
        sconfig.prefix_cache_cap = 0;
        sconfig.prefill_cache_cap = 0;
        sconfig.disk_cache_dir.clear();
        sconfig.disk_cache_policy.mode = DiskPrefixCacheMode::Off;
        // The other ranks wait while rank 0 sends to its client: it drops one
        // that stops reading before they give up on rank 0 (the fast reduce's
        // watchdog at 15 s, a worker's wait for the next decision at 30 s).
        sconfig.client_stall_s = 10;
        const int n_env = luce::cluster::export_rccl_environment(cluster_cfg);
        std::fprintf(stderr,
            "cluster: rank %d/%d head=%s:%d iface=%s hca=%s placement=%s "
            "(gid=%d shared_expert=%s allreduce=%s timeout=%u ms; %d NCCL vars exported)\n",
            cluster_cfg.rank, cluster_cfg.size,
            cluster_cfg.head_host.c_str(), cluster_cfg.head_port,
            cluster_cfg.ifname.empty() ? "(env)" : cluster_cfg.ifname.c_str(),
            cluster_cfg.ib_hca.empty() ? "(env)" : cluster_cfg.ib_hca.c_str(),
            cluster_cfg.placement_source == luce::cluster::PlacementSource::File
                ? cluster_cfg.placement_file.c_str()
                : luce::cluster::placement_source_name(cluster_cfg.placement_source),
            cluster_cfg.gid_index,
            luce::cluster::shared_expert_mode_name(cluster_cfg.shared_expert),
            luce::cluster::allreduce_dtype_name(cluster_cfg.allreduce_dtype),
            cluster_cfg.timeout_ms, n_env);
    }

    BackendAdmissionContext backend_admission;
    backend_admission.pflash_enabled =
        sconfig.pflash;
    backend_admission.pflash_drafter_configured =
        !sconfig.pflash_drafter_path.empty();
    backend_admission.draft_residency = sconfig.draft_residency;
    // Fixed pools are known incompatibilities before model setup. Automatic
    // sizing needs the backend's real VRAM budget; if it produces a live pool,
    // the backend rejects the pairing after sizing.
    const char * kvflash_config = std::getenv("LUCE_KVFLASH");
    backend_admission.kvflash = kvflash_fixed_pool_requested(kvflash_config)
        ? KvFlashRequest::Fixed
        : kvflash_pool_requested(kvflash_config)
            ? KvFlashRequest::Auto
            : KvFlashRequest::Off;
    // Resolve the effective local PFlash/KVFlash drafter GPU before
    // prepare_backend() moves bargs into BackendPlan, only when PFlash is
    // active or an explicit drafter device was pinned and not rejected.
    if (!sconfig.pflash_drafter_path.empty() && bargs.kvflash_drafter_gpu < 0 &&
        (sconfig.pflash || model.pflash_drafter_device.has_value() ||
         (model.draft_device_set && !model.pflash_pin_rejected))) {
        const DevicePlacement eff_pf =
            pflash_drafter_device(bargs.draft_device, model.pflash_drafter_device);
        const bool same_backend =
            resolved_placement_backend(bargs.device.backend) ==
            resolved_placement_backend(eff_pf.backend);
        if (same_backend && eff_pf.gpu >= 0) {
            bargs.kvflash_drafter_gpu = eff_pf.gpu;
        }
    }
    // --pflash auto: a launch PFlash cannot combine with (paged attention without concurrency, tensor
    // parallelism, ...) is admitted with PFlash off instead of refused.
    const bool pflash_auto = sconfig.pflash && !model.pflash_set;
    BackendArgs pflash_off_args;
    if (pflash_auto) {
        pflash_off_args = bargs;
        pflash_off_args.kv_pool_reserve_bytes = 0;
        pflash_off_args.pflash_reserve_gpu = -1;   // no drafter to keep room for
        pflash_off_args.pflash_reserve_bytes = 0;
        pflash_off_args.pflash_reserve_bytes_per_token = 0;
        if (!model.draft_device_set && !model.pflash_drafter_device) {
            pflash_off_args.kvflash_drafter_gpu = -1;
        }
    }
    // Snapshot base KV bytes before prepare_backend() moves bargs so a failed
    // create_backend() hint never reads a moved-from model_path.
    const uint64_t base_hint_kv_bytes = model_kv_cache_bytes(model);
    BackendPreparation backend_preparation = [&]() -> BackendPreparation {
        BackendPreparation first = prepare_backend(std::move(bargs), backend_admission);
        const auto * failure = std::get_if<BackendPreparationFailure>(&first);
        if (!failure || !pflash_auto || failure->error != BackendPreparationError::FeatureCompatibility) {
            return first;
        }
        BackendAdmissionContext pflash_off = backend_admission;
        pflash_off.pflash_enabled = false;
        BackendPreparation retried = prepare_backend(std::move(pflash_off_args), pflash_off);
        if (std::holds_alternative<BackendPreparationFailure>(retried)) return first;
        std::fprintf(stderr, "[server] PFlash off: %s\n", failure->message.c_str());
        sconfig.pflash = false;
        backend_admission = pflash_off;
        return retried;
    }();
    if (const auto * failure =
            std::get_if<BackendPreparationFailure>(&backend_preparation)) {
        for (const std::string & warning : failure->warnings) {
            std::fprintf(stderr, "[server] warning: %s\n", warning.c_str());
        }
        std::fprintf(stderr, "[server] %s\n",
                     failure->message.c_str());
        return failure->error ==
                BackendPreparationError::FeatureCompatibility
            ? 2
            : 1;
    }
    BackendPlan backend_plan =
        std::get<BackendPlan>(std::move(backend_preparation));
    // Options that parsed cleanly but do nothing on this model. Reported up
    // front so they are visible before the backend's own startup chatter.
    for (const std::string & warning : backend_plan.warnings()) {
        std::fprintf(stderr, "[server] warning: %s\n", warning.c_str());
    }
    // All later reporting and serving setup reads the same grouped,
    // normalized snapshot that backend construction consumes.
    const BackendPlan::Model & backend_model = backend_plan.model();
    const BackendPlan::Placement & backend_placement =
        backend_plan.placement();
    const BackendPlan::Cache & backend_cache = backend_plan.cache();
    const BackendPlan::Speculation & backend_speculation =
        backend_plan.speculation();
    const BackendPlan::Execution & backend_execution =
        backend_plan.execution();
    const std::string & arch = backend_plan.arch();
    if (multi_model && !backend_cache.paged_attention && !arch_is_deepseek4_family(arch) && arch != "qwen35") {
        std::fprintf(stderr,
            "[server] model '%s': single-request routing currently supports Qwen and DeepSeek4; "
            "use --max-concurrency for a supported batched model\n", sconfig.model_name.c_str());
        return 2;
    }
    if (target_split_fast_rollback_cli && arch != "qwen35") {
        std::fprintf(stderr,
            "[server] --target-split-fast-rollback is only supported for "
            "qwen35 targets (detected '%s')\n", arch.c_str());
        return 2;
    }

    // Continuous Qwen serving supports copied in-memory prefix checkpoints:
    // restore allocates fresh pages and scatters logical K/V through the new
    // sequence's block table. Checkpoints that leave RAM go to the disk
    // session cache (the scheduler writes and reads them). Exact-prefill
    // snapshots still use the classic single-sequence format and remain
    // disabled in paged mode; single-sequence paged serving keeps no
    // snapshots at all, so it has no disk cache either.
    // This rewrites ServerConfig rather than rejecting the launch, which is
    // why it lives here and not in the gate.
    if (backend_cache.paged_attention) {
        if (backend_execution.max_concurrency > 1 && !model.prefix_cache_slots_set && sconfig.prefix_cache_cap > 0) {
            sconfig.prefix_cache_cap = std::clamp(backend_execution.max_concurrency * 3, sconfig.prefix_cache_cap, 64);
        }
        if (backend_execution.max_concurrency > 1 && sconfig.prefix_cache_cap > 0) {
            std::fprintf(stderr,
                "[server] concurrent paged serving enables copied in-memory "
                "prefix checkpoints and %s; the full-prefill cache stays disabled\n",
                sconfig.disk_cache_dir.empty() ? "no disk cache (off)"
                                               : "the disk session cache");
        } else {
            std::fprintf(stderr,
                "[server] %s: prefix checkpoints and the disk cache are "
                "disabled\n",
                backend_execution.max_concurrency > 1
                    ? "concurrent paged serving without prefix slots"
                    : "single-sequence --paged-attention");
            sconfig.prefix_cache_cap = 0;
            sconfig.disk_cache_dir.clear();
            sconfig.disk_cache_policy.mode = DiskPrefixCacheMode::Off;
        }
        sconfig.prefill_cache_cap = 0;
    }
    // Every concurrent engine takes its prefix checkpoints from the scheduler:
    // paged engines copy pages, qwen4exp/nemochonk copy per-slot snapshots.
    // NemoChonk always runs through NemochonkBatchEngine even at C=1.
    sconfig.concurrent_prefix_cache =
        (backend_execution.max_concurrency > 1 || arch == "nemochonk") &&
        sconfig.prefix_cache_cap > 0;

    const AgentTurnCacheChoice agent_turn = resolve_agent_turn_cache(
        model.agent_turn_cache,
        !backend_cache.paged_attention && backend_execution.max_concurrency <= 1 &&
            arch != "nemochonk",
        sconfig.prefix_cache_cap);
    if (agent_turn.error) {
        std::fprintf(stderr, "[server] %s\n", agent_turn.error);
        return 2;
    }
    sconfig.agent_turn_cache = agent_turn.enabled;

    // Sync max_ctx: if --max-ctx was not provided, use the backend's default.
    // This prevents the HTTP server from accepting prompts larger than the
    // KV cache the backend actually allocates.
    if (sconfig.max_ctx <= 0) {
        sconfig.max_ctx = backend_placement.target.max_ctx;
    }
    const PFlashDrafterPlacement pflash_placement =
        resolve_pflash_drafter_placement(
            backend_placement.target,
            pflash_drafter_device(backend_placement.draft, model.pflash_drafter_device),
            backend_placement.remote_draft,
            sconfig.pflash);
    sconfig.pflash_drafter_gpu = pflash_placement.drafter_gpu;
    {
        std::vector<int> target_gpus = backend_placement.target.is_multi_device()
            ? backend_placement.target.layer_split_gpus
            : std::vector<int>{backend_placement.target.gpu};
        if (backend_placement.expert) {
            target_gpus.push_back(backend_placement.expert->gpu);
        }
        sconfig.pflash_drafter_off_target =
            !pflash_placement.remote_drafter &&
            pflash_placement.drafter_gpu >= 0 &&
            std::find(target_gpus.begin(), target_gpus.end(),
                      pflash_placement.drafter_gpu) == target_gpus.end();
    }
    sconfig.pflash_remote_drafter = pflash_placement.remote_drafter;
    sconfig.pflash_remote = pflash_placement.remote;
    if (sconfig.pflash_remote_drafter &&
        ((backend_execution.max_concurrency > 1 &&
          (arch == "qwen35" || luce::common::arch_is_muse_glimmer_family(arch))) ||
         arch == "nemochonk")) {
        std::fprintf(stderr,
            "[server] PFlash with concurrent serving or NemoChonk needs an in-process drafter "
            "(the IPC drafter is single-request only)\n");
        return 2;
    }

    // ── Apply environment defaults ─────────────────────────────────────
    // --freq / --collect-routing: enable routing stats via env vars that
    // the backends already check. This ensures both laguna and qwen35moe
    // allocate their routing_stats_ so we can print freq analysis at shutdown.
    if (sconfig.freq_tracking || !sconfig.collect_routing_path.empty()) {
        // Enable routing stats on all MoE backends. An explicit CLI flag must
        // guarantee stats are allocated, but overwrite=false would leave a
        // pre-existing EMPTY env var in place — and the backends treat an empty
        // path as "disabled", so --freq/--collect-routing would silently no-op.
        // Force the value when unset or empty; preserve a non-empty user path.
        auto ensure_stats_env = [](const char * name, const char * val) {
            const char * cur = std::getenv(name);
            if (!cur || cur[0] == '\0') set_environment_variable(name, val, true);
        };
        ensure_stats_env("LUCE_QWEN35MOE_RUNTIME_STATS_OUT", "/dev/null");
        ensure_stats_env("LUCE_LAGUNA_NEXT_PLACEMENT_OUT", "/dev/null");
    }

    // Monolithic Qwen owns its KV overrides, including allocation/budgeting.
    // DS4 has a family-specific cache layout and never consumed these flags.
    if (arch == "qwen35" && !backend_placement.target.is_multi_device()) {
        cache_type_k = luce::kv_type_name(backend_cache.cache_type_k);
        cache_type_v = luce::kv_type_name(backend_cache.cache_type_v);
    } else if (arch_is_deepseek4_family(arch)) {
        if (!cache_type_k.empty() || !cache_type_v.empty()) {
            std::fprintf(stderr, "[server] model '%s': --cache-type-k/v are ignored by DeepSeek4's fixed cache layout\n", sconfig.model_name.c_str());
        }
        cache_type_k = cache_type_v = "fixed (deepseek4)";
    } else {
        // Preserve existing single-model architectures and remote-shard launches.
        // These paths cannot participate in multi-model paged serving.
        if (!cache_type_k.empty()) set_environment_variable("LUCE_KV_K", cache_type_k.c_str(), true);
        if (!cache_type_v.empty()) set_environment_variable("LUCE_KV_V", cache_type_v.c_str(), true);
    }

    // TQ3_0 KV auto-selection was removed (2026-07): tq3_0 saved ~40% VRAM on
    // large qwen contexts but is quality-risky and garbles laguna outright.
    // KV types now come from each family's default (q8_0 for laguna, q4_0
    // base) unless the user passes --cache-type-k/v explicitly.

    bool pflash_enabled = sconfig.pflash;

    if (sconfig.draft_residency == DraftResidencyPolicy::RequestScoped &&
        !(pflash_enabled || backend_speculation.draft_path)) {
        std::fprintf(stderr,
            "[server] --draft-residency=request-scoped ignored: requires "
            "--pflash on or --draft\n");
        sconfig.draft_residency = DraftResidencyPolicy::Auto;
        sconfig.lazy_draft = false;
    }

    // Load tokenizer.
    std::fprintf(
        stderr, "[server] loading tokenizer from %s\n",
        backend_model.path.c_str());
    Tokenizer & tokenizer = loaded.tokenizer;
    if (!tokenizer.load_from_gguf(backend_model.path.c_str())) {
        std::fprintf(stderr, "[server] tokenizer load failed\n");
        return 1;
    }

    // Muse Glimmer: give the backend the token sequences that open a tool
    // call so its loop/thinking-budget guard can disarm once the payload
    // begins (code edits legitimately repeat long blocks and used to trip
    // the loop detector, truncating the tool call).
    if (backend_plan.arch() == "muse_glimmer" || backend_plan.arch() == "muse-glimmer") {
        std::vector<std::vector<int32_t>> openers;
        for (const char * text : {"<atem:function_calls>", "<atem:invoke"}) {
            auto ids = tokenizer.encode(text);
            if (!ids.empty()) openers.push_back(std::move(ids));
        }
        std::fprintf(stderr, "[server] muse tool-openers:");
        for (const auto & ids : openers) {
            for (int32_t id : ids) std::fprintf(stderr, " %d", (int)id);
            std::fprintf(stderr, " |");
        }
        std::fprintf(stderr, "\n");
        set_muse_glimmer_tool_openers(openers);
    }

    // Load pflash drafter tokenizer (if pflash enabled).
    Tokenizer & drafter_tokenizer = loaded.drafter_tokenizer;
    if (pflash_enabled) {
        std::fprintf(stderr, "[server] loading pflash drafter tokenizer from %s\n",
                     sconfig.pflash_drafter_path.c_str());
        if (!drafter_tokenizer.load_from_gguf(sconfig.pflash_drafter_path.c_str())) {
            std::fprintf(stderr, "[server] drafter tokenizer load failed\n");
            return 1;
        }
        std::fprintf(stderr, "[server] pflash: threshold=%d keep=%.3f drafter_gpu=%d skip_park=%d\n",
                     sconfig.pflash_threshold, sconfig.pflash_keep_ratio,
                     sconfig.pflash_drafter_gpu,
                     (int)sconfig.pflash_skip_park);
        if (!sconfig.pflash_curve.empty()) {
            std::fprintf(stderr, "[server] pflash curve:");
            for (const auto & p : sconfig.pflash_curve)
                std::fprintf(stderr, " %d:%.3f", p.first, p.second);
            std::fprintf(stderr, "\n");
        }
        if (!sconfig.pflash_upstream_base.empty()) {
            std::fprintf(stderr, "[server] pflash upstream: %s  model=%s\n",
                         sconfig.pflash_upstream_base.c_str(),
                         sconfig.pflash_upstream_model.c_str());
        }
    }

    // Create backend.
    g_peer_access_opt_in = backend_placement.target.peer_access;
    std::fprintf(stderr, "[server] creating backend...\n");
    if (spark_autotune) {
        // Self-tuning hot/cold MoE residency: enable the bounded expert cache
        // (auto-tunes the working set at serve time), auto-load a learned
        // placement profile next to the model if present, and keep persisting it
        // from live traffic. One command; improves across restarts. Both laguna
        // and qwen35moe.
        const bool is_laguna = (arch == "laguna");
        if (arch_has_expert_offload(arch)) {
            const std::string pfx = is_laguna ? "LUCE_LAGUNA_" : "LUCE_QWEN35MOE_";
            const std::string profile =
                backend_model.path + ".spark.csv";
            std::FILE * pf = std::fopen(profile.c_str(), "rb");
            const bool have_profile = (pf != nullptr);
            if (pf) std::fclose(pf);
            // The backend auto-sizes the cache ring from the VRAM target.
            set_environment_variable("LUCE_SPARK", "1", true);
            if (spark_vram_gib > 0.0)
                set_environment_variable(
                    "LUCE_SPARK_VRAM_MB",
                    std::to_string((long long)(spark_vram_gib * 1024.0)).c_str(), true);
            if (spark_slots >= 0)               // explicit --spark-slots overrides auto-sizing
                set_environment_variable(
                    (pfx + "CACHE_SLOTS").c_str(),
                    std::to_string(spark_slots).c_str(), true);
            if (is_laguna) {
                set_environment_variable("LUCE_LAGUNA_EXPERT_CACHE", "1", true);
                set_environment_variable("LUCE_LAGUNA_GPU_REMAP", "1", true);
            }
            if (have_profile) {
                set_environment_variable(
                    (pfx + "HOTNESS").c_str(), profile.c_str(), true);
            }
            // Persist the learned routing profile after each request. laguna saves
            // via NEXT_PLACEMENT_OUT; qwen35moe via RUNTIME_STATS_OUT (that var is
            // what allocates its routing-stats accumulator).
            const char * save_var = is_laguna ? "LUCE_LAGUNA_NEXT_PLACEMENT_OUT"
                                              : "LUCE_QWEN35MOE_RUNTIME_STATS_OUT";
            set_environment_variable(save_var, profile.c_str(), true);
            if (spark_vram_gib > 0.0)
                std::fprintf(stderr, "[spark] autotune ON (%s): vram target %.1f GiB, profile=%s (%s)\n",
                    arch.c_str(), spark_vram_gib, profile.c_str(), have_profile ? "loaded" : "new");
            else
                std::fprintf(stderr, "[spark] autotune ON (%s): vram auto (use card), profile=%s (%s)\n",
                    arch.c_str(), profile.c_str(), have_profile ? "loaded" : "new");
        } else {
            std::fprintf(stderr,
                "[spark] --spark ignored: arch '%s' has no hot/cold MoE offload path\n",
                arch.c_str());
        }
    }
    if (model.expert_device && !apply_expert_device(*model.expert_device, backend_plan)) {
        return 2;
    }
    auto backend_owner = create_backend(backend_plan);
    if (!backend_owner) {
        std::fprintf(stderr, "[server] backend creation failed\n");
        if (!model.expert_device) {
            const uint64_t admitted_pflash_reserve =
                backend_cache.kv_pool_reserve_bytes > 0
                    ? (uint64_t) backend_cache.kv_pool_reserve_bytes
                    : (backend_cache.pflash_reserve_gpu >= 0 &&
                       backend_cache.pflash_reserve_gpu == backend_placement.target.gpu
                           ? (uint64_t) pflash_concurrent_reserve_bytes(
                                 backend_cache.pflash_reserve_bytes,
                                 backend_placement.target.fit_ctx
                                     ? std::min(backend_placement.target.max_ctx, 4096)
                                     : backend_placement.target.max_ctx)
                           : 0ULL);
            print_target_device_hint(
                backend_model.path, backend_placement.target,
                sat_add_u64(base_hint_kv_bytes, admitted_pflash_reserve),
                model.pflash_drafter_device.has_value());
        }
        return 1;
    }
    if (const auto ks = backend_owner->kvflash_status(); ks.active) {
        sconfig.kvflash_enabled = true;
        sconfig.kvflash_pool_tokens = ks.pool_tokens;
        sconfig.kvflash_per_slot_tokens = ks.per_slot_tokens;
        sconfig.kvflash_think_rewind = ks.think_rewind;
        sconfig.kvflash_scorer_gpu = ks.scorer_gpu;
        if (ks.mode > 0) {
            sconfig.kvflash_recall_mode = "prefill-reselect=" + std::to_string(ks.mode);
        }
    } else if (arch == "qwen35" && !backend_placement.target.is_layer_split()) {
        sconfig.kvflash_enabled = false;
        sconfig.kvflash_pool_tokens = 0;
        sconfig.kvflash_per_slot_tokens = 0;
    }
    if (cluster_cfg.is_worker()) {
        // Ranks >= 1 serve no HTTP: they replay what rank 0 broadcasts.
        return luce::cluster::run_cluster_worker(cluster_cfg, std::move(backend_owner),
                                                 backend_model.path,
                                                 backend_placement.target.gpu);
    }
    if (cluster_cfg.is_head()) {
        auto head = std::make_unique<luce::cluster::ClusterHeadBackend>(
            std::move(backend_owner), cluster_cfg, backend_model.path,
            backend_placement.target.gpu);
        if (!head->init()) {
            std::fprintf(stderr, "[server] cluster head init failed\n");
            return 1;
        }
        backend_owner = std::move(head);
    }
    ModelBackend * backend = backend_owner.get();
    // --pflash auto: a target whose drafter pass gives no per-candidate scores cannot run the view; PFlash stays off.
    if (sconfig.pflash && !model.pflash_set && !backend->pflash_gives_candidate_scores()) {
        sconfig.pflash = false;
        std::fprintf(stderr, "[server] PFlash off: this model's drafter pass gives no per-candidate scores\n");
    }
    // --max-ctx auto: serve the context the backend fitted to its devices.
    if (backend_placement.target.fit_ctx && backend->context_limit() > 0) {
        sconfig.max_ctx = backend->context_limit();
    }
    // Cross-check the capability table against the backend that was actually
    // built. arch_supports_remote_draft() admitted this launch from the arch
    // string alone; if the two ever disagree the table is stale, and failing
    // here beats routing draft work to a backend that cannot serve it.
    if (backend_placement.remote_draft.enabled() &&
        backend_speculation.draft_path &&
        !backend->supports_remote_draft()) {
        std::fprintf(stderr,
            "[server] internal: architecture '%s' is listed as supporting "
            "remote draft execution but the constructed backend does not\n",
            arch.c_str());
        backend->shutdown();
        return 2;
    }
    // ── Thinking-budget v2: resolve model card and apply to ServerConfig ──
    // Reuse the metadata captured during factory preparation instead of
    // opening the GGUF header again.
    const std::string & general_name = backend_model.metadata.name;
    const std::string & general_arch = backend_plan.arch();
    std::fprintf(stderr,
        "[server] gguf meta: general.name='%s' general.architecture='%s'\n",
        general_name.c_str(), general_arch.c_str());

    ModelCard card = resolve_model_card(
        backend_model.path,
        general_name,
        general_arch,
        /*repo_root_hint=*/"");

    // The model card names the codec of the model's official template; without one, the arch's codec applies.
    if (!card.chat_codec.empty() && make_chat_codec(card.chat_codec)) {
        sconfig.card_chat_codec = card.chat_codec;
    }
    if (!chat_codec_set && sconfig.chat_template_src.empty()) {
        std::string name = !card.chat_codec.empty() ? card.chat_codec : default_chat_codec_for_arch(general_arch);
        if (card.chat_codec.empty() && general_arch == "qwen4exp") {
            std::string lower_name = general_name;
            std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                           [](unsigned char c) { return (char)std::tolower(c); });
            if (lower_name.find("qwen4") != std::string::npos) {
                name = "qwen4";
            }
        }
        if (make_chat_codec(name)) {
            sconfig.chat_codec = name;
        } else if (!name.empty()) {
            std::fprintf(stderr, "[server] model card names unknown chat codec '%s'; ignoring it\n", name.c_str());
        }
    }
    if (!sconfig.chat_codec.empty() && !sconfig.chat_template_src.empty()) {
        std::fprintf(stderr, "[server] --chat-codec and --chat-template-file both set the prompt format; "
                             "pass one\n");
        return 1;
    }
    if (!sconfig.chat_codec.empty()) {
        std::fprintf(stderr, "[server] chat codec %s renders the prompt\n",
                     make_chat_codec(sconfig.chat_codec)->id().c_str());
    } else if (sconfig.chat_template_src.empty() && !chat_format_for_arch(general_arch)) {
        std::fprintf(stderr, "[server] %s has no built-in renderer: drop --chat-codec none, "
                             "or pass a Jinja template with --chat-template-file\n",
                     general_arch.c_str());
        return 1;
    }
    // PFlash maps the prompt (each message, the tool definitions) from the codec's render.
    if (sconfig.pflash && sconfig.chat_codec.empty() && arch_supports_pflash_compression(general_arch)) {
        std::fprintf(stderr, "[server] PFlash needs the model's chat codec: drop --chat-template-file and "
                             "--chat-codec none, or turn PFlash off\n");
        return 1;
    }

    // Apply each tunable to sconfig only if the operator did NOT set it
    // via CLI. CLI always wins (spec §3.1 source #1).
    //
    // --max-tokens is a documented legacy alias for --default-max-tokens
    // and beats the card; --default-max-tokens still wins over it when
    // both are passed (the more specific flag).
    if (!cli_set.default_max_tokens) {
        if (legacy_max_tokens_set) {
            sconfig.default_max_tokens = legacy_max_tokens_val;
            cli_set.default_max_tokens = true;
        } else {
            sconfig.default_max_tokens = card.max_tokens;
        }
    }
    if (!cli_set.hard_limit_reply_budget) {
        sconfig.hard_limit_reply_budget = card.hard_limit_reply_budget;
    }
    if (!cli_set.think_max_tokens) {
        // Recompute from possibly-updated combined cap + reply budget so
        // the invariant (think_max = default_max - hard_limit) holds when
        // the operator overrode one but not the other.
        sconfig.think_max_tokens = std::max(0,
            sconfig.default_max_tokens - sconfig.hard_limit_reply_budget);
        // But if the card itself specified a smaller think_max_tokens
        // (because complex tiers ride above default_max_tokens — see
        // spec §3.3), respect that as a floor on the ceiling.
        // Practically: card.think_max_tokens is just (max_tokens - reply),
        // so this collapses to the same value when neither was overridden.
        if (card.think_max_tokens > 0 &&
            card.think_max_tokens < sconfig.think_max_tokens) {
            sconfig.think_max_tokens = card.think_max_tokens;
        }
    }
    // Effort tiers: per-tier CLI override. We pre-stored the CLI value
    // into sconfig.effort_tiers above; for any tier the operator didn't
    // set, take the card's value.
    if (!cli_set.effort_low)    sconfig.effort_tiers.low    = card.effort_tiers.low;
    if (!cli_set.effort_medium) sconfig.effort_tiers.medium = card.effort_tiers.medium;
    if (!cli_set.effort_high)   sconfig.effort_tiers.high   = card.effort_tiers.high;
    if (!cli_set.effort_x_high) sconfig.effort_tiers.x_high = card.effort_tiers.x_high;
    if (!cli_set.effort_max)    sconfig.effort_tiers.max    = card.effort_tiers.max;

    // Sampler defaults — currently no CLI surface; always take from card.
    sconfig.sampler_defaults = card.sampling;
    // Instruct-mode (non-thinking) sampler defaults, if the card supplies
    // `sampling_no_thinking`; all has_* false otherwise, which is a no-op
    // at request time. See docs/specs/thinking-budget.md §3.3.
    sconfig.sampler_defaults_no_thinking = card.sampling_no_thinking;

    sconfig.model_card_source_label = card.source_label;
    // Stash the raw sidecar JSON (or null on family/hard fallback) so
    // /props.model_card can re-emit it verbatim. See
    // docs/specs/props-endpoint.md §4.9.
    sconfig.model_card_json = card.raw_json;

    // Spec §3.5 invariant: each effort tier must fit under the server's
    // absolute ceiling, which is `max_ctx - hard_limit_reply_budget` (the
    // most tokens any single request — including its phase-1 portion —
    // can occupy while still leaving the reply-reserve headroom).
    //
    // This is intentionally *not* clamped to think_max_tokens / default_
    // max_tokens: effort tiers are phase-1 budgets, and the card's
    // complex_problem_max_tokens can legitimately exceed default_max_tokens
    // (Qwen4-35B's card has max=73728 / complex=81920 with default=32768).
    // Requests selecting x-high/max without an explicit max_tokens expand up
    // to max_output_tokens_ceiling, while explicit smaller max_tokens narrow
    // the effective phase-1 cap (see spec §4.4).
    const int tier_ceiling = std::max(0,
        sconfig.max_ctx - sconfig.hard_limit_reply_budget);
    std::fprintf(stderr,
        "[server] effort-tier ceiling = max_ctx(%d) - hard_limit_reply_budget(%d) = %d\n",
        sconfig.max_ctx, sconfig.hard_limit_reply_budget, tier_ceiling);
    auto clamp_tier = [&](const char * name, int & v) {
        if (tier_ceiling > 0 && v > tier_ceiling) {
            std::fprintf(stderr,
                "[server] reasoning-effort %s=%d clamped to "
                "max_ctx - hard_limit_reply_budget = %d\n",
                name, v, tier_ceiling);
            v = tier_ceiling;
        }
        if (v < 0) v = 0;
    };
    clamp_tier("low",    sconfig.effort_tiers.low);
    clamp_tier("medium", sconfig.effort_tiers.medium);
    clamp_tier("high",   sconfig.effort_tiers.high);
    clamp_tier("x-high", sconfig.effort_tiers.x_high);
    clamp_tier("max",    sconfig.effort_tiers.max);

    // Combined output ceiling for request max_tokens clamping (spec §4.4):
    // when using the model card's default_max_tokens, admit up to the card's
    // complex_problem_max_tokens (bounded by max_ctx) so x-high/max tiers work
    // without overriding --default-max-tokens. Explicit CLI --default-max-tokens
    // (or --max-tokens) always stays a strict ceiling.
    sconfig.max_output_tokens_ceiling = resolve_max_output_tokens_ceiling(
        sconfig.default_max_tokens,
        card.complex_problem_max_tokens,
        sconfig.max_ctx,
        cli_set.default_max_tokens);

    // Spark day-one bootstrap: --spark with no profile yet -> warm the placement
    // from local agent history (Claude Code + Codex) before serving so the first
    // session is already calibrated. One-time; live traffic refines it afterward.
    // Backends without hybrid/routing support skip this (live calibration still
    // applies).
    if (spark_autotune && backend->spark_wants_bootstrap()) {
        const std::string spark_profile =
            backend_model.path + ".spark.csv";
        std::FILE * spf = std::fopen(spark_profile.c_str(), "rb");
        const bool spark_have_profile = (spf != nullptr);
        if (spf) std::fclose(spf);
        if (!spark_have_profile) {
            auto corpus = luce::common::spark_scrape_corpus(/*max_chunks=*/150,
                                                              /*chunk_chars=*/2000,
                                                              /*min_chars=*/400);
            if (corpus.empty()) {
                std::fprintf(stderr, "[spark] no local history found; will calibrate from live traffic\n");
            } else {
                std::fprintf(stderr, "[spark] bootstrapping placement from %zu local history chunks (one-time)...\n",
                             corpus.size());
                DaemonIO bootstrap_io;
                size_t fed = 0;
                for (const auto & chunk : corpus) {
                    GenerateRequest req;
                    req.prompt = tokenizer.encode(chunk);
                    if (req.prompt.size() < 8) continue;
                    req.n_gen = 1;
                    backend->generate(req, bootstrap_io);
                    if (++fed % 50 == 0)
                        std::fprintf(stderr, "[spark] bootstrap %zu/%zu chunks\n", fed, corpus.size());
                }
                if (backend->spark_bootstrap_finalize(spark_profile))
                    std::fprintf(stderr, "[spark] bootstrap done: placement calibrated from local history -> %s\n",
                                 spark_profile.c_str());
                else
                    std::fprintf(stderr, "[spark] bootstrap produced no profile; continuing on uniform\n");
            }
        }
    }

    // Start HTTP server.
    std::fprintf(stderr, "\n");
    std::fprintf(stderr, "[server] ╭─── Configuration ───────────────────────────────────╮\n");
    std::fprintf(stderr, "[server] │  host            = %s\n", sconfig.host.c_str());
    std::fprintf(stderr, "[server] │  port            = %d\n", sconfig.port);
    std::fprintf(
        stderr, "[server] │  model           = %s\n",
        backend_model.path.c_str());
    std::fprintf(
        stderr, "[server] │  draft           = %s\n",
        backend_speculation.draft_path
            ? backend_speculation.draft_path->c_str()
            : "(none)");
    for (size_t li = 0; li < backend_model.loras.size(); ++li) {
        std::fprintf(stderr, "[server] │  lora[%zu]         = %s (scale=%.4g)\n",
                     li, backend_model.loras[li].path.c_str(),
                     backend_model.loras[li].scale);
    }
    std::fprintf(stderr, "[server] │  model_name      = %s\n", sconfig.model_name.c_str());
    std::fprintf(stderr, "[server] │  max_ctx         = %d\n", sconfig.max_ctx);
    // max_tokens default for requests that omit the field. The request
    // parser reads default_max_tokens (16000), NOT sconfig.max_tokens
    // (legacy 4096). Print default_max_tokens so the banner doesn't lie.
    std::fprintf(stderr, "[server] │  model_card      = %s\n",
                 sconfig.model_card_source_label.empty()
                     ? "(unresolved)" : sconfig.model_card_source_label.c_str());
    auto src_of = [&](bool cli_overridden) {
        return cli_overridden ? "from CLI" : sconfig.model_card_source_label.c_str();
    };
    std::fprintf(stderr, "[server] │  max_tokens      = %d (%s)\n",
                 sconfig.default_max_tokens, src_of(cli_set.default_max_tokens));
    std::fprintf(stderr, "[server] │  think_max_tokens= %d (%s)\n",
                 sconfig.think_max_tokens, src_of(cli_set.think_max_tokens));
    std::fprintf(stderr, "[server] │  hard_limit_reply= %d (%s)\n",
                 sconfig.hard_limit_reply_budget,
                 src_of(cli_set.hard_limit_reply_budget));
    std::fprintf(stderr, "[server] │  effort tiers    = low=%d (%s)\n",
                 sconfig.effort_tiers.low, src_of(cli_set.effort_low));
    std::fprintf(stderr, "[server] │                    medium=%d (%s)\n",
                 sconfig.effort_tiers.medium, src_of(cli_set.effort_medium));
    std::fprintf(stderr, "[server] │                    high=%d (%s)\n",
                 sconfig.effort_tiers.high, src_of(cli_set.effort_high));
    std::fprintf(stderr, "[server] │                    x-high=%d (%s)\n",
                 sconfig.effort_tiers.x_high, src_of(cli_set.effort_x_high));
    std::fprintf(stderr, "[server] │                    max=%d (%s)\n",
                 sconfig.effort_tiers.max, src_of(cli_set.effort_max));
    std::fprintf(stderr, "[server] │  target_device   = %s\n",
                 placement_device_name(backend_placement.target).c_str());
    std::fprintf(stderr, "[server] │  target_split    = %s\n",
                 target_split_mode_name(backend_placement.target.split_mode));
    if (backend_placement.target.is_multi_device()) {
        std::fprintf(stderr, "[server] │  target_devices  =");
        for (size_t i = 0; i < backend_placement.target.layer_split_gpus.size(); ++i) {
            std::fprintf(stderr, " %s:%d",
                         placement_backend_name(
                             backend_placement.target.layer_split_backend(i)),
                         backend_placement.target.layer_split_gpus[i]);
        }
        std::fprintf(stderr, "\n");
        if (backend_placement.remote_target_shard.enabled()) {
            std::fprintf(stderr, "[server] │  target_shard_ipc= %s\n",
                         backend_placement.remote_target_shard.ipc_bin.c_str());
            if (!backend_placement.remote_target_shard.work_dir.empty()) {
                std::fprintf(stderr, "[server] │  target_shard_dir= %s\n",
                             backend_placement.remote_target_shard.work_dir.c_str());
            }
        }
    }
    std::fprintf(stderr, "[server] │  draft_device    = %s\n",
                 placement_device_name(backend_placement.draft).c_str());
    std::fprintf(stderr, "[server] │  draft_exec      = %s\n",
                 backend_placement.remote_draft.enabled() &&
                         backend_speculation.draft_path
                     ? "remote-ipc"
                     : "local");
    if (backend_placement.remote_draft.enabled()) {
        std::fprintf(stderr, "[server] │  draft_ipc_bin  = %s\n",
                     backend_placement.remote_draft.ipc_bin.c_str());
        if (!backend_placement.remote_draft.work_dir.empty()) {
            std::fprintf(stderr, "[server] │  draft_ipc_dir  = %s\n",
                         backend_placement.remote_draft.work_dir.c_str());
        }
        std::fprintf(stderr, "[server] │  draft_ipc_cap  = %d\n",
                     backend_placement.remote_draft.ring_cap);
    }
    std::fprintf(stderr, "[server] │  peer_access     = %s\n",
                 backend_placement.target.peer_access ? "ON" : "off");
    std::fprintf(stderr, "[server] │  chunk           = %d\n", backend->prefill_chunk_size() > 0 ? backend->prefill_chunk_size() : backend_execution.chunk);
    std::fprintf(stderr, "[server] │  admission_wait  = %d ms\n",
                 sconfig.admission_coalesce_ms);
    std::fprintf(stderr, "[server] │  prefix_wait_min = %d tokens\n",
                 sconfig.shared_prefix_wait_min_tokens);
    if (backend->supports_images()) {
        if (sconfig.max_request_images == 0) {
            std::fprintf(stderr, "[server] │  max_req_images  = unlimited\n");
        } else {
            std::fprintf(stderr, "[server] │  max_req_images  = %zu\n",
                         sconfig.max_request_images);
        }
    }
    if (arch_is_deepseek4_family(arch)) {
        std::fprintf(stderr, "[server] │  ds4_fused      = %s\n",
                     backend_execution.fused_decode ? "ON" : "off");
        std::fprintf(stderr, "[server] │  ds4_verify_f16kv= %s\n",
                     backend_execution.fused_verify_f16_kv ? "ON" : "off");
        if (backend_execution.expert_top_k > 0) {
            std::fprintf(stderr, "[server] │  ds4_expert_topk= %d\n",
                         backend_execution.expert_top_k);
        } else {
            std::fprintf(stderr, "[server] │  ds4_expert_topk= model default\n");
        }
        if (backend_execution.verify_expert_budget > 0) {
            std::fprintf(stderr, "[server] │  verify_exp_cap = %d\n",
                         backend_execution.verify_expert_budget);
        }
        std::fprintf(stderr, "[server] │  ds4_prefill     = %s\n",
                     prefill_attention_mode_name(
                         backend_execution.prefill_mode));
    }
    std::fprintf(stderr, "[server] │  fa_window       = %d\n", backend_cache.fa_window);
    if (backend_cache.fa_window > 0) {
        std::fprintf(stderr, "[server] │  ⚠  fa_window > 0 drops system prompt / "
                             "tool definitions from attention at long contexts.\n"
                             "[server] │     Use --fa-window 0 for tool-call workloads.\n");
    }
    std::fprintf(stderr, "[server] │  ddtree          = %s\n",
                 backend_speculation.ddtree_mode ? "ON" : "off");
    std::fprintf(stderr, "[server] │  specla          = %s\n",
                 backend_speculation.specla_mode ? "ON" : "off");
    if (backend_speculation.specla_mode) {
        std::fprintf(stderr, "[server] │  specla_top_k    = %d\n",
                     backend_speculation.specla_top_k);
        std::fprintf(stderr, "[server] │  ddtree_tau      = %.3g\n",
                     backend_speculation.ddtree_tau);
    }
    std::fprintf(stderr, "[server] │  fast_rollback   = %s\n",
                 backend_speculation.fast_rollback ? "ON" : "off");
    if (backend_placement.target.is_layer_split()) {
        std::fprintf(stderr, "[server] │  split_rollback  = %s\n",
                     split_chain_fast_rollback_enabled() ? "ON" : "off");
    }
    std::fprintf(stderr, "[server] │  ddtree_budget   = %d\n",
                 backend_speculation.ddtree_budget);
    if (backend_speculation.spec_verify_mode != ZeSpecMode::Off) {
        std::fprintf(stderr, "[server] │  spec_verify     = %s\n",
                     ze_spec_mode_name(backend_speculation.spec_verify_mode));
    }
    std::fprintf(stderr, "[server] │  prefix_cache    = %d slots\n", sconfig.prefix_cache_cap);
    const PrefixCacheBudget prefix_ram =
        resolve_prefix_cache_budget(sconfig, *backend);
    if (!prefix_ram.error.empty()) {
        std::fprintf(stderr, "[server] %s\n", prefix_ram.error.c_str());
        return 2;
    }
    if (sconfig.concurrent_prefix_cache &&
        sconfig.prefix_cache_max_bytes != ServerConfig::kPrefixCacheBudgetAuto) {
        std::fprintf(stderr,
            "[server] --prefix-cache-max-mib has no effect with concurrent "
            "serving; use --concurrent-prefix-cache-max-mib\n");
    }
    sconfig.prefix_cache_budget_auto = prefix_ram.automatic;
    // Store the pre-allowance ceiling for automatic mode so HttpServer enforces
    // the exact memory/4 budget logged at startup while still recovering up to
    // that ceiling (or to an explicit user limit) if backend allowance expands
    // after reinstatement. Never overwrite an explicit user budget with an
    // allowance-clamped value.
    if (!sconfig.concurrent_prefix_cache && prefix_ram.automatic &&
        prefix_ram.uncapped_bounded && prefix_ram.uncapped_bytes > 0) {
        sconfig.prefix_cache_max_bytes = prefix_ram.uncapped_bytes;
    }
    if (sconfig.prefix_cache_cap <= 0 && sconfig.prefill_cache_cap <= 0 && !prefix_ram.bounded) {
        std::fprintf(stderr, "[server] │  prefix_cache_ram= n/a (prefix cache off)\n");
    } else if (!prefix_ram.bounded) {
        std::fprintf(stderr, "[server] │  prefix_cache_ram= unlimited%s\n",
                     prefix_ram.sized ? "" : " (backend cannot size snapshots)");
    } else {
        std::fprintf(stderr,
            "[server] │  prefix_cache_ram= %zu MiB resident limit%s\n",
            prefix_ram.bytes / (1024 * 1024),
            prefix_ram.automatic ? " (auto)" : "");
    }
    std::fprintf(stderr, "[server] │  agent_turn_cache= %s\n",
                 sconfig.agent_turn_cache ? "ON" : "off");
    std::fprintf(stderr, "[server] │  prefill_cache   = %d slots\n", sconfig.prefill_cache_cap);
    std::fprintf(stderr, "[server] │  cors            = %s\n", sconfig.enable_cors ? "ON" : "off");
    std::fprintf(stderr, "[server] │  cache_type_k    = %s\n",
        cache_type_k.empty() ? "family default" : cache_type_k.c_str());
    std::fprintf(stderr, "[server] │  cache_type_v    = %s\n",
        cache_type_v.empty() ? "family default" : cache_type_v.c_str());
    std::fprintf(stderr, "[server] │  pflash          = %s\n",
        sconfig.pflash ? "on" : "off");
    if (pflash_enabled) {
        std::fprintf(stderr, "[server] │  pflash_threshold= %d\n", sconfig.pflash_threshold);
        if (sconfig.pflash_adaptive_keep) {
            std::fprintf(stderr, "[server] │  pflash_keep     = adaptive (curve, widen from eff %.2f, whole from %.2f;",
                         luce::common::kPFlashAdaptiveWidenEff, luce::common::kPFlashAdaptiveBypassEff);
            for (const auto & p : sconfig.pflash_curve) std::fprintf(stderr, " %d:%.3f", p.first, p.second);
            std::fprintf(stderr, ")\n");
        } else if (sconfig.pflash_curve.empty()) {
            std::fprintf(stderr, "[server] │  pflash_keep     = %.3f\n", sconfig.pflash_keep_ratio);
        } else {
            std::fprintf(stderr, "[server] │  pflash_keep     = curve");
            for (const auto & p : sconfig.pflash_curve) std::fprintf(stderr, " %d:%.3f", p.first, p.second);
            std::fprintf(stderr, "\n");
        }
        std::fprintf(stderr, "[server] │  pflash_drafter  = %s\n", sconfig.pflash_drafter_path.c_str());
        std::fprintf(stderr, "[server] │  pflash_drafter_gpu= %d\n", sconfig.pflash_drafter_gpu);
        std::fprintf(stderr, "[server] │  pflash_drafter_exec= %s\n",
                     sconfig.pflash_remote_drafter ? "remote-ipc" : "local");
        std::fprintf(stderr, "[server] │  pflash_skip_park= %s\n", sconfig.pflash_skip_park ? "ON" : "off");
    }
    std::fprintf(stderr, "[server] │  draft_residency = %s\n",
                 draft_residency_policy_name(sconfig.draft_residency));
    if (backend_speculation.draft_path) {
        std::fprintf(stderr, "[server] │  lazy_draft      = %s\n", sconfig.lazy_draft ? "ON" : "off");
    }
    std::fprintf(stderr, "[server] ╰─────────────────────────────────────────────────────╯\n\n");

    // Populate /props introspection fields. These are runtime config snaps
    // — the /props handler reads them lockless from config_ so they need to
    // be set BEFORE the HttpServer constructor copies sconfig.
    sconfig.arch         = arch;
    sconfig.model_path   = backend_model.path;
    sconfig.draft_path   = backend_speculation.draft_path.value_or("");
    sconfig.loras        = backend_model.loras;
    sconfig.lora_digests = backend->lora_content_digests();
    const std::string resolved_ple = backend->effective_ple_path();
    sconfig.ple_path     = (!resolved_ple.empty() && resolved_ple != sconfig.model_path)
        ? resolved_ple : backend_model.ple_path.value_or("");
    if (arch_is_deepseek4_family(arch)) {
        sconfig.ds4_router_bias_path       = backend_execution.router_bias;
        sconfig.ds4_protected_experts_path = backend_execution.protected_experts;
        std::array<uint8_t, 20> routing_digest{};
        if (backend->routing_content_digest(routing_digest)) {
            sconfig.ds4_routing_digest = routing_digest;
        }
    }
    sconfig.fa_window    = backend_cache.fa_window;
    sconfig.ddtree_budget = backend_speculation.ddtree_budget;
    sconfig.speculative_enabled = backend_speculation.ddtree_mode;
    sconfig.target_sharding     = backend_placement.target.is_layer_split();
    // KV type: report the operator's choice if set, else the family default
    // the backend resolves (the tq3_0 auto policy was removed; laguna uses
    // q8_0, base default q4_0). Matches the printed table above.
    sconfig.kv_cache_k = cache_type_k.empty() ? "family default" : cache_type_k;
    sconfig.kv_cache_v = cache_type_v.empty() ? "family default" : cache_type_v;
    sconfig.runtime_backend =
#ifdef GGML_USE_HIP
        "hip";
#else
        "cuda";
#endif
    sconfig.chunk         = backend->prefill_chunk_size() > 0
        ? backend->prefill_chunk_size() : backend_execution.chunk;
    sconfig.target_device = placement_device_name(backend_placement.target);
    sconfig.draft_device  = backend_speculation.draft_path
                                ? placement_device_name(backend_placement.draft)
                                : std::string();
    // Tokenizer ID: best-effort. The Tokenizer class doesn't currently
    // expose the GGUF metadata key it was loaded from, so leave empty
    // and let /props report null. (Add a getter on Tokenizer later.)

    // Resolve the Level 2 force-close sequence. Two concepts, both sourced
    // from the model card sidecar (see model_card.h for semantics):
    //   - marker: bytes that signal end-of-thinking to *us* (parsers).
    //     Arch default if sidecar doesn't override: `</think>` for qwen,
    //     `<channel|>` for gemma4, `</think>` for everything else.
    //   - hint: directive injected to tell the *model* to wrap up. Taken
    //     verbatim — the operator decides whether to include the marker
    //     at the end. Empty hint → inject just the marker (bare close).
    //
    // We do NOT auto-append the marker to the hint. Reasoning models have
    // varied trained pathways; some respond to a directive followed by the
    // marker (Qwen3.x: trained "Considering the limited time..." lead-in),
    // others to just a transition cue after the marker (gemma4: `<channel|>\n\n`
    // — see docs/experiments/gemma4-26b-thinking-control-2026-05-25.md
    // for the empirical finding that the `\n\n` mirrors Qwen3's no-think
    // template suffix and gives gemma4 the trained "now answer" cue, where
    // a bare `<channel|>` left it mid-derivation). For each arch ship the
    // right `thinking_terminator_hint` in its sidecar; for new arches the
    // bare-marker fallback is safe but suboptimal. See spec §5.3.
    // Resolve the natural thinking-close marker unconditionally so structured
    // output constraints (attach_output_constraint) know the architecture's
    // terminator even when --hard-limit-reply-budget 0 disables force-close.
    {
        const std::string close_text = http_detail::configure_thinking_markers(
            sconfig, tokenizer, card.thinking_marker, card.thinking_terminator_hint);
        if (sconfig.hard_limit_reply_budget > 0) {
            const auto & close_ids = sconfig.think_close_token_ids;
            if (!close_ids.empty()) {
                const char * src = card.thinking_terminator_hint.empty()
                                       ? "marker-only" : "sidecar-hint";
                std::fprintf(stderr,
                    "[server] level-2 force-close (%s, %zu chars → %zu tokens, "
                    "hard_limit_reply_budget = %d)\n",
                    src, close_text.size(), close_ids.size(),
                    sconfig.hard_limit_reply_budget);
                std::fprintf(stderr,
                    "[server] level-2 force-close token ids: ");
                for (size_t i = 0; i < std::min<size_t>(close_ids.size(), 16); ++i) {
                    std::fprintf(stderr, "%s%d", i ? "," : "", close_ids[i]);
                }
                if (close_ids.size() > 16) std::fprintf(stderr, ",...");
                std::fprintf(stderr, "\n");
            } else {
                std::fprintf(stderr,
                    "[server] level-2 force-close DISABLED: text %.40s... "
                    "tokenizes to empty.\n", close_text.c_str());
            }
        }
    }

    loaded.engine =
        std::make_unique<luce::engine::LuceEngine>(std::move(backend_owner));
    try {
        loaded.server = std::make_unique<HttpServer>(*loaded.engine, tokenizer, sconfig);
    } catch (const std::exception & e) {
        // The server's own startup checks (PFlash settings, tool lists) already printed why.
        std::fprintf(stderr, "[server] startup failed: %s\n", e.what());
        return 1;
    }
    HttpServer & server = *loaded.server;
    server.set_chat_format(chat_format_for_arch(arch));
    loaded.freq_tracking = sconfig.freq_tracking;
    if (pflash_enabled) {
        server.set_drafter_tokenizer(&drafter_tokenizer);
    }

    // Lazy-draft: park decode draft at startup to free VRAM (~3.3 GB).
    if (sconfig.lazy_draft && backend_speculation.draft_path) {
        backend->park(ParkTarget::DraftModel);
    }

    // Set up routing data collector (--collect-routing)
    auto & routing_collector = loaded.routing_collector;
    if (!sconfig.collect_routing_path.empty()) {
        if (!routing_collector.open(sconfig.collect_routing_path)) {
            std::fprintf(stderr, "[server] failed to open routing collector output\n");
            return 1;
        }
        if (!backend->set_routing_collector(&routing_collector)) {
            std::fprintf(stderr, "[server] --collect-routing: this backend does not "
                                 "support routing collection (model may not be MoE); "
                                 "no data will be written\n");
            routing_collector.close();
        }
    }

    return 0;
}

// The GPU architectures and memory in HIP device order, read from sysfs so
// that the HIP runtime starts after a profile's environment is installed.
// Unknown (false) on other backends and when a visibility list is not plain
// indices.
static bool visible_gpus(std::vector<luce::server::VisibleGpu> & gpus) {
    gpus.clear();
    if (compiled_placement_backend() != PlacementBackend::Hip) return false;
    const char * hip = std::getenv("HIP_VISIBLE_DEVICES");
    if (!hip || !*hip) hip = std::getenv("CUDA_VISIBLE_DEVICES");
    return luce::common::detail::kfd_visible_gpus(
        "/sys/class/kfd/kfd/topology/nodes", "/dev/dri", std::getenv("ROCR_VISIBLE_DEVICES"), hip,
        gpus);
}

// The profiles of a GGUF's model card (none without a card), and the card's
// file stem for messages.
static bool model_card_profiles(const std::string & cards_dir, const char * model_path,
                                luce::server::CardProfiles & card, std::string & stem) {
    card = {};
    stem = normalize_model_card_stem(inspect_gguf_model_info(model_path).name);
    if (cards_dir.empty() || stem.empty()) return true;
    std::string error;
    if (!luce::server::load_card_profiles(std::filesystem::path(cards_dir) / (stem + ".json"),
                                          card, error)) {
        std::fprintf(stderr, "[server] model card: %s\n", error.c_str());
        return false;
    }
    return true;
}

// The first of the card's default profiles whose GPUs, with the memory it
// needs, are the first visible ones.
static const luce::server::LaunchProfile * matching_default_profile(
    const luce::server::CardProfiles & card, const std::string & stem, bool log) {
    if (card.default_profiles.empty()) return nullptr;
    std::vector<luce::server::VisibleGpu> gpus;
    const bool known = visible_gpus(gpus);
    if (known) {
        if (const luce::server::LaunchProfile * profile = luce::server::default_profile_for(card, gpus)) {
            return profile;
        }
    }
    if (log) {
        std::string qualified;
        for (const std::string & name : card.default_profiles) {
            qualified += (qualified.empty() ? "" : "; ") + name + " on " +
                         luce::server::profile_gpus_text(*card.find(name));
        }
        std::fprintf(stderr,
            "[server] model card %s: no default profile applies (%s; visible GPUs: %s)\n",
            stem.c_str(), qualified.c_str(),
            known ? luce::server::visible_gpus_text(gpus).c_str() : "unknown");
    }
    return nullptr;
}

// `luce_server --list-devices [model.gguf]`: one line per GPU in the order
// backend:N refers to, then, for a model, its size, the model card's profile
// that applies on these GPUs (if any) and the auto choice. Lines are
// "<kind> key=value ...", with the free-text field last.
static int list_devices(const char * model_path) {
    const std::vector<GpuDeviceInfo> devices = enumerate_gpu_devices(/*query_free=*/true);
    const char * backend = placement_backend_name(compiled_placement_backend());
    for (const GpuDeviceInfo & device : devices) {
        std::printf("device %s:%d arch=%s type=%s total_mib=%llu free_mib=%llu busy=%s name=%s\n",
            backend, device.index, device.arch.empty() ? "unknown" : device.arch.c_str(),
            device.integrated ? "integrated" : "discrete",
            (unsigned long long) (device.total_bytes >> 20),
            (unsigned long long) (device.free_bytes >> 20),
            device.busy ? device.busy_by.c_str() : "no", device.name.c_str());
    }
    if (!model_path) return devices.empty() ? 1 : 0;

    const GgufModelMemory mem = gguf_model_memory(model_path);
    const uint64_t model_bytes = mem.total_bytes;
    if (model_bytes == 0) {
        std::fprintf(stderr, "[server] cannot read model %s\n", model_path);
        return 1;
    }
    const GgufModelInfo info = inspect_gguf_model_info(model_path);
    // The KV cache at the default --max-ctx, as a plain launch would size it.
    const uint64_t kv_bytes = gguf_kv_cache_bytes(model_path, DevicePlacement{}.max_ctx);
    std::printf("model arch=%s size_mib=%llu kv_mib=%llu path=%s\n",
        info.arch.empty() ? "unknown" : info.arch.c_str(),
        (unsigned long long) (model_bytes >> 20), (unsigned long long) (kv_bytes >> 20),
        model_path);
    // The model card's profile a launch of this model alone gets.
    luce::server::CardProfiles card;
    std::string stem;
    if (model_card_profiles(find_model_cards_dir("", /*log=*/false), model_path, card, stem)) {
        if (const luce::server::LaunchProfile * profile =
                matching_default_profile(card, stem, /*log=*/false)) {
            std::printf("profile name=%s gpus=%s\n", profile->name.c_str(),
                        luce::server::join_names(profile->gpus).c_str());
        }
    }
    BackendArgs args;
    args.model_path = model_path;
    const AutoPlacement placement = plan_auto_placement(
        devices, args, mem, kv_bytes, /*allow_multi_gpu=*/true);
    if (placement.gpus.empty()) {
        std::printf("auto none reason=%s\n", placement.reason.c_str());
        return 1;
    }
    std::printf("auto %s technique=%s fits=%s reason=%s\n",
        auto_placement_devices(placement).c_str(),
        placement.technique == MultiGpuTechnique::LayerSplit ? "layer-split"
        : placement.technique == MultiGpuTechnique::ExpertParallel ? "expert-parallel"
        : "single",
        placement.fits ? "yes" : "no", placement.reason.c_str());
    return 0;
}

// A profile data file (share/...) as installed: next to the binary
// (<bin>/../share, <bin>/share), else under the working directory
// (server/share from the repository root, then share).
static std::string resolve_profile_data_path(const std::string & rel, const char * argv0) {
    namespace fs = std::filesystem;
    std::vector<fs::path> roots;
    std::error_code ec;
    fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (ec && argv0) exe = fs::absolute(argv0, ec);
    if (!exe.empty()) {
        roots.push_back(exe.parent_path().parent_path());
        roots.push_back(exe.parent_path());
    }
    roots.push_back(fs::current_path(ec) / "server");
    roots.push_back(fs::current_path(ec));
    for (const fs::path & root : roots) {
        const fs::path p = root / rel;
        if (fs::exists(p, ec)) return p.string();
    }
    return rel;  // not found: the file flag check names it
}

// Pick the model block's profile and put its flags right after the model
// path. `--profile <name>` looks in the model's card, then in every card;
// without one a single model gets its card's default profile on the GPUs it
// was qualified on. Tokens the block already sets are left out, so explicit
// flags win in any order, and `--no-<flag>` leaves out a flag a profile of
// the card sets. The profile's environment is installed by load_model(), so
// a block that is never loaded changes nothing.
static bool expand_launch_profile(std::vector<char *> & block,
                                  std::vector<std::unique_ptr<std::string>> & storage,
                                  bool load_balancing, bool single_model,
                                  std::optional<luce::server::LaunchProfile> & profile,
                                  bool & profile_by_default,
                                  std::vector<std::string> & injected_flags) {
    profile.reset();
    profile_by_default = false;
    injected_flags.clear();
    std::vector<char *> kept;
    const char * requested = nullptr;
    for (size_t i = 0; i < block.size(); ++i) {
        if (std::strcmp(block[i], "--profile") != 0) {
            kept.push_back(block[i]);
            continue;
        }
        if (requested || i + 1 >= block.size()) {
            std::fprintf(stderr, "[server] --profile takes one profile name per model\n");
            return false;
        }
        requested = block[++i];
    }
    // kept[0] is argv[0]; the model path follows unless the block has none.
    const bool has_model = kept.size() > 1 && kept[1][0] != '-';
    const std::string cards_dir = find_model_cards_dir("", /*log=*/false);
    luce::server::CardProfiles card;
    std::string stem;
    if (has_model && !model_card_profiles(cards_dir, kept[1], card, stem)) return false;

    bool by_default = false;
    if (requested && std::strcmp(requested, "none") != 0) {
        if (const luce::server::LaunchProfile * own = card.find(requested)) profile = *own;
        std::vector<std::string> names;
        for (const std::filesystem::path & path : luce::server::model_card_files(cards_dir)) {
            if (profile) break;
            luce::server::CardProfiles other;
            std::string error;
            if (!luce::server::load_card_profiles(path, other, error)) {
                std::fprintf(stderr, "[server] model card: %s\n", error.c_str());
                return false;
            }
            if (const luce::server::LaunchProfile * found = other.find(requested)) profile = *found;
            for (const luce::server::LaunchProfile & entry : other.profiles) names.push_back(entry.name);
        }
        if (!profile) {
            std::fprintf(stderr, "[server] unknown --profile '%s' (model cards in %s: %s; or none)\n",
                         requested, cards_dir.empty() ? "no share/model_cards" : cards_dir.c_str(),
                         luce::server::join_names(names).c_str());
            return false;
        }
    } else if (!requested && single_model) {
        if (const luce::server::LaunchProfile * fallback =
                matching_default_profile(card, stem, /*log=*/true)) {
            profile = *fallback;
            by_default = true;
        }
    }

    // --no-<flag> belongs to the profiles; other --no- options to the parser.
    std::set<std::string> dropped;
    std::vector<char *> given_tokens{kept.front()};
    for (size_t i = 1; i < kept.size(); ++i) {
        const std::string flag = luce::server::dropped_profile_flag(kept[i]);
        const bool profile_sets = profile && std::any_of(profile->flags.begin(), profile->flags.end(),
            [&](const luce::server::LaunchProfileFlag & entry) {
                return luce::server::launch_flags_overlap(entry.flag, flag);
            });
        if (!flag.empty() && (card.sets(flag) || profile_sets)) {
            dropped.insert(flag);
            continue;
        }
        given_tokens.push_back(kept[i]);
    }
    kept = std::move(given_tokens);
    if (!profile) {
        block = std::move(kept);
        return true;
    }
    if (load_balancing && !profile->env.empty()) {
        std::fprintf(stderr, "[server] --profile %s sets process-wide environment and "
                             "cannot be scoped to a model\n", profile->name.c_str());
        return false;
    }
    std::vector<luce::server::VisibleGpu> gpus;
    if (!by_default && visible_gpus(gpus) && !profile->gpus.empty() &&
        !luce::server::profile_gpus_match(*profile, gpus)) {
        std::fprintf(stderr, "[server] warning: profile %s is qualified on %s; visible GPUs: %s\n",
                     profile->name.c_str(), luce::server::profile_gpus_text(*profile).c_str(),
                     luce::server::visible_gpus_text(gpus).c_str());
    }

    profile_by_default = by_default;
    const std::vector<std::string> given(kept.begin() + 1, kept.end());
    const std::vector<std::string> args =
        luce::server::launch_profile_args(*profile, given, dropped, by_default);
    if (by_default && luce::server::profile_is_multi_gpu(*profile) &&
        luce::server::launch_profile_drops_auto_split(*profile, given, by_default)) {
        profile->env.clear();
    }
    std::vector<char *> expanded(kept.begin(), kept.end());
    const size_t insert_at = has_model ? 2 : 1;
    std::vector<char *> inserted;
    std::string shown, left_out;
    for (const std::string & arg : args) {
        if (arg.rfind("--", 0) == 0) {
            injected_flags.push_back(std::string(luce::server::launch_flag_name(arg)));
        }
        const bool data = arg.rfind("share/", 0) == 0;
        storage.push_back(std::make_unique<std::string>(
            data ? resolve_profile_data_path(arg, kept.empty() ? nullptr : kept[0]) : arg));
        inserted.push_back(storage.back()->data());
        shown += " " + arg;
    }
    for (const std::string & flag : dropped) left_out += " " + flag;
    expanded.insert(expanded.begin() + insert_at, inserted.begin(), inserted.end());
    block = std::move(expanded);

    if (requested && profile->name != requested) {
        std::fprintf(stderr, "[server] profile %s: --profile %s is its earlier name\n",
                     profile->name.c_str(), requested);
    }
    if (by_default) {
        std::fprintf(stderr, "[server] profile %s: the %s card's default on %s "
                             "(--profile none turns it off)\n",
                     profile->name.c_str(), stem.c_str(),
                     luce::server::profile_gpus_text(*profile).c_str());
    }
    std::fprintf(stderr, "[server] profile %s: %s\n", profile->name.c_str(), profile->summary.c_str());
    std::fprintf(stderr, "[server] profile %s: flags%s%s%s\n", profile->name.c_str(),
                 shown.empty() ? " (all set explicitly)" : shown.c_str(),
                 left_out.empty() ? "" : "; left out", left_out.c_str());
    return true;
}

// A moss-image GGUF is a text-to-image model: the MOSS-Image engine serves it
// with the images API instead of the LLM loader.
static int run_moss_image(int argc, char ** argv) {
#ifdef LUCE_MOSS_IMAGE
    luce::moss_image::ImageServerConfig config;
    luce::moss_image::PipelineOptions   pipeline_options;
    pipeline_options.model_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--text-encoder") == 0 && i + 1 < argc) {
            pipeline_options.text_encoder_path = argv[++i];
        } else if (std::strcmp(argv[i], "--text-encoder-device") == 0 && i + 1 < argc) {
            DevicePlacement device;
            if (!parse_placement_device(argv[++i], device) || device.backend == PlacementBackend::Cuda) {
                std::fprintf(stderr, "[server] bad --text-encoder-device value (expected hip:gpu)\n");
                return 2;
            }
            pipeline_options.text_encoder_gpu = device.gpu;
        } else if (std::strcmp(argv[i], "--standby") == 0) {
            pipeline_options.standby = true;
        } else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            config.host = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            config.port = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--model-name") == 0 && i + 1 < argc) {
            config.model_id = argv[++i];
        } else {
            std::fprintf(stderr, "[server] %s does not apply to a moss-image model\n", argv[i]);
            return 2;
        }
    }
    if (pipeline_options.text_encoder_path.empty()) {
        std::fprintf(stderr, "[server] a moss-image model needs --text-encoder <Qwen3.5-9B.gguf>\n");
        return 2;
    }
    const std::string cache_dir = default_cache_dir();
    if (!cache_dir.empty()) {
        pipeline_options.tuning_path = (std::filesystem::path(cache_dir) / "moss-image-gemm.txt").string();
    }
    // load() returns once a request runs at full speed, so the port opens when the server is ready.
    luce::moss_image::Pipeline pipeline;
    std::string error;
    if (!pipeline.load(pipeline_options, error)) {
        std::fprintf(stderr, "[server] %s\n", error.c_str());
        return 1;
    }
    return luce::moss_image::run_image_server(config, pipeline);
#else
    (void)argc;
    std::fprintf(stderr, "[server] %s is a moss-image model; this build has no MOSS-Image engine (LUCE_MOSS_IMAGE)\n",
                 argv[1]);
    return 2;
#endif
}

int main(int argc, char ** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--list-devices") == 0) {
        if (argc > 3) {
            std::fprintf(stderr, "Usage: %s --list-devices [model.gguf]\n", argv[0]);
            return 2;
        }
        return list_devices(argc == 3 ? argv[2] : nullptr);
    }
    if (argc >= 2 && argv[1][0] != '-' && inspect_gguf_model_info(argv[1]).arch == "moss-image") {
        return run_moss_image(argc, argv);
    }

    // Reuse the existing per-model CLI and loader. Argument strings belong to
    // main's argv and outlive every backend, including factories borrowing paths.
    std::vector<std::vector<char *>> model_args(1, {argv[0]});
    bool load_balancing = false;
    std::string primary_gpu;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--load-balancing") == 0) {
            load_balancing = true;
        } else if (std::strcmp(argv[i], "--load-balancing-primary-gpu") == 0) {
            DevicePlacement device;
            if (!primary_gpu.empty() || i + 1 >= argc ||
                !parse_placement_device(argv[i + 1], device) ||
                device.backend == PlacementBackend::Auto) {
                std::fprintf(stderr, "[server] --load-balancing-primary-gpu requires one explicit backend:gpu value\n");
                return 2;
            }
            primary_gpu = placement_device_name(device);
            ++i;
        } else if (std::strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc || argv[i + 1][0] == '-') {
                std::fprintf(stderr, "[server] --model requires a model path\n");
                return 2;
            }
            if (model_args.back().size() > 1) model_args.push_back({argv[0]});
            model_args.back().push_back(argv[++i]);
        } else {
            model_args.back().push_back(argv[i]);
        }
    }
    const bool multi_model = model_args.size() > 1;
    if (load_balancing && !multi_model) {
        std::fprintf(stderr, "[server] --load-balancing requires at least two model blocks\n");
        return 2;
    }
    // Profile tokens are referenced by model_args for the process lifetime.
    static std::vector<std::unique_ptr<std::string>> profile_storage;
    std::vector<std::optional<luce::server::LaunchProfile>> profiles(model_args.size());
    std::vector<bool> profile_by_default(model_args.size(), false);
    std::vector<std::vector<std::string>> profile_injected_flags(model_args.size());
    for (size_t m = 0; m < model_args.size(); ++m) {
        bool by_default = false;
        if (!expand_launch_profile(model_args[m], profile_storage, load_balancing,
                                   /*single_model=*/!multi_model, profiles[m], by_default,
                                   profile_injected_flags[m])) {
            return 2;
        }
        profile_by_default[m] = by_default;
    }
    std::vector<ModelOptions> options(model_args.size());
    std::set<std::string> names;
    for (size_t m = 0; m < model_args.size(); ++m) {
        auto & args = model_args[m];
        const int count = (int)args.size();
        args.push_back(nullptr);
        const int ret = parse_model_options(count, args.data(), options[m], load_balancing, m == 0);
        if (ret != 0) {
            std::fprintf(stderr, "[server] invalid model block %zu (%s)\n", m + 1,
                options[m].sconfig.model_name.c_str());
            return ret;
        }
        options[m].profile = std::move(profiles[m]);
        options[m].profile_by_default = profile_by_default[m];
        options[m].profile_injected_flags = std::move(profile_injected_flags[m]);
        const auto & name = options[m].sconfig.model_name;
        if (load_balancing && (name.empty() || name == "auto" || !names.insert(name).second)) {
            std::fprintf(stderr, "[server] model block %zu: --model-name must be unique, nonempty and different from auto (got '%s')\n", m + 1, name.c_str());
            return 2;
        }
    }

    // Listener policy belongs to the first CLI block, independently of priority.
    const ServerConfig listener_config = options.front().sconfig;
    if (!primary_gpu.empty()) {
        size_t selected = options.size();
        for (size_t m = 0; m < options.size(); ++m) {
            if (placement_device_name(options[m].bargs.device) != primary_gpu) continue;
            if (selected != options.size()) {
                std::fprintf(stderr, "[server] --load-balancing-primary-gpu matches multiple model blocks\n");
                return 2;
            }
            selected = m;
        }
        if (selected == options.size()) {
            std::fprintf(stderr, "[server] --load-balancing-primary-gpu must match a configured --target-device\n");
            return 2;
        }
        std::rotate(options.begin(), options.begin() + selected, options.begin() + selected + 1);
    }
    // Disabled balancing loads only the selected primary, regardless of how
    // many placements were configured. No unused GPU worker is started.
    if (!load_balancing) options.resize(1);
    // Several GPU models in one process capture HIP/CUDA graphs from different
    // worker threads. Under relaxed capture, a blocking call from one worker
    // (prefix-cache checkpoint copies, host reads) invalidates the capture in
    // flight on the other, so replicas fail intermittently. Eager launches cost
    // ~4% on one R9700 and nothing measurable on the balanced aggregate.
    // LUCE_MULTI_MODEL_GRAPHS=1 keeps graphs on (ggml reads any value of
    // GGML_CUDA_DISABLE_GRAPHS as disabled, so it cannot be the opt-out).
    if (options.size() > 1) {
        const char * keep = std::getenv("LUCE_MULTI_MODEL_GRAPHS");
        const bool keep_graphs = keep && std::strcmp(keep, "1") == 0;
        if (!keep_graphs && set_environment_variable("GGML_CUDA_DISABLE_GRAPHS", "1", false) != 0) {
            std::fprintf(stderr, "[server] failed to set GGML_CUDA_DISABLE_GRAPHS for multi-model serving\n");
            return 2;
        }
        const bool disabled = std::getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr;
        std::fprintf(stderr, "[server] %zu models in one process: GPU graph capture %s\n", options.size(),
            !disabled ? "kept on (LUCE_MULTI_MODEL_GRAPHS=1)"
                      : keep_graphs ? "disabled (GGML_CUDA_DISABLE_GRAPHS is set, overriding LUCE_MULTI_MODEL_GRAPHS=1)"
                                    : "disabled");
    }
    for (auto & option : options) {
        option.sconfig.host = listener_config.host;
        option.sconfig.port = listener_config.port;
        option.sconfig.enable_cors = listener_config.enable_cors;
        option.sconfig.routing_queue_limit = listener_config.routing_queue_limit;
        option.sconfig.thermal_hint_file = listener_config.thermal_hint_file;
        option.sconfig.thermal_hint_interval_ms = listener_config.thermal_hint_interval_ms;
    }
    std::fprintf(stderr, "[server] load balancing %s; primary=%s target=%s\n",
        load_balancing ? "enabled" : "disabled", options.front().sconfig.model_name.c_str(),
        options.front().target_device_auto
            ? "auto" : placement_device_name(options.front().bargs.device).c_str());

    if (load_balancing) {
        const auto & listener = options.front().sconfig;
        std::fprintf(stderr, "[server] one listener at %s:%d; %zu independent models (environment settings are shared)\n",
            listener.host.c_str(), listener.port, options.size());
        for (size_t m = 0; m < options.size(); ++m) {
            auto & option = options[m];
            std::fprintf(stderr, "[server] model %zu: %s target=%s slots=%d execution=%s\n",
                m + 1, option.sconfig.model_name.c_str(),
                placement_device_name(option.bargs.device).c_str(), option.bargs.max_concurrency,
                option.bargs.paged_attention ? "batched" : "single-request");
        }
    }

    // --swap-group: join before loading, so the GPUs this model loads onto are
    // free; the group's lock is held until the server is ready.
    std::unique_ptr<luce::server::SwapGroup> swap_group;
    if (!options.front().sconfig.swap_group_dir.empty()) {
        const ModelOptions & option = options.front();
        if (load_balancing || options.size() > 1) {
            std::fprintf(stderr, "[server] --swap-group serves one model per server\n");
            return 2;
        }
        if (option.target_device_auto) {
            std::fprintf(stderr, "[server] --swap-group needs an explicit --target-device\n");
            return 2;
        }
        std::string error;
        swap_group = luce::server::SwapGroup::open(option.sconfig.swap_group_dir, option.sconfig.port, error);
        if (!swap_group || !swap_group->lock(nullptr, luce::server::kSwapLockTimeoutS, error)) {
            std::fprintf(stderr, "[server] swap group: %s\n", error.c_str());
            return 1;
        }
        std::vector<int> exclusive_gpus;
        std::vector<int> drafter_gpus;
        auto add_to = [](std::vector<int> & dst, const DevicePlacement & d) {
            const std::vector<int> ids = d.is_multi_device() ? d.layer_split_gpus : std::vector<int>{d.gpu};
            for (int g : ids) {
                if (std::find(dst.begin(), dst.end(), g) == dst.end()) dst.push_back(g);
            }
        };
        add_to(exclusive_gpus, option.bargs.device);
        if (option.draft_device_set) add_to(exclusive_gpus, option.bargs.draft_device);
        if (option.bargs.expert_device) add_to(exclusive_gpus, *option.bargs.expert_device);
        if (option.bargs.mmproj_device) add_to(exclusive_gpus, *option.bargs.mmproj_device);
        if (option.pflash_drafter_device) add_to(drafter_gpus, *option.pflash_drafter_device);
        for (const luce::server::SwapMember & peer : swap_group->peers()) {
            // Do not evict a peer's keepable tier (e.g. Flash-Next's 72 GiB UMA
            // experts on hip:1) solely for a small off-target PFlash drafter.
            std::vector<int> needed = exclusive_gpus;
            for (int g : drafter_gpus) {
                if (std::find(peer.keepable.begin(), peer.keepable.end(), g) == peer.keepable.end() &&
                    std::find(needed.begin(), needed.end(), g) == needed.end()) {
                    needed.push_back(g);
                }
            }
            const std::vector<int> overlap = luce::server::gpu_overlap(peer.held(), needed);
            if (overlap.empty()) continue;
            std::fprintf(stderr, "[swap] asking %s (port %d) to release GPU",
                         peer.model.c_str(), peer.port);
            for (int g : overlap) std::fprintf(stderr, " %d", g);
            std::fprintf(stderr, " before loading\n");
            if (!luce::server::SwapGroup::ask_release(peer, overlap, luce::server::kSwapReleaseTimeoutS, error)) {
                std::fprintf(stderr, "[server] swap group: %s\n", error.c_str());
                return 1;
            }
        }
    }

    std::vector<std::unique_ptr<LoadedModel>> loaded;
    std::vector<HttpServer *> servers;
    // All initialization (including backend environment defaults) finishes
    // before starting any scheduler. No worker observes model-loading mutations.
    for (auto & option : options) {
        auto model = std::make_unique<LoadedModel>();
        const int ret = load_model(option, *model, load_balancing);
        if (ret != 0) return ret;
        // A cluster worker (rank >= 1) has already run to completion inside
        // load_model and serves no HTTP: its exit code is the process's.
        if (!model->server) return ret;
        servers.push_back(model->server.get());
        loaded.push_back(std::move(model));
    }
    g_server = servers.front();
    if (swap_group) g_server->attach_swap_group(std::move(swap_group));
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGINT, signal_handler);
    const int ret = load_balancing ? g_server->run(servers) : g_server->run();
    g_server = nullptr;
    return ret;
}
