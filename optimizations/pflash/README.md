<p align="left">
  <a href="../../README.md">← lucebox</a>
</p>

<p align="center">
  <img src="hero.png" width="600" />
</p>

<h1 align="center">Luce PFlash</h1>

<p align="center">
  <strong>Speculative prefill in front of dflash. C++/CUDA only.</strong><br/>
  A drafter loaded in-process scores token importance; the heavy target only prefills the spans that matter.<br/>
  Qwen3.6-27B Q4_K_M at 128K on a single RTX 3090: <strong>24.8 s TTFT vs ~257 s llama.cpp</strong> = <strong>~10.4×</strong>, NIAH retrieval preserved.<br/><br/>
  <a href="https://lucebox.com/blog/pflash">Blog post</a> · <a href="https://discord.gg/yHfswqZmJQ">Discord</a> · <a href="https://lucebox.com">lucebox.com</a>
</p>

<p align="center">
  <img src="demo.gif" width="600" />
</p>

---

```
                       Cold TTFT (s)   Speedup   NIAH
llama.cpp pp131072         ~257           1.0x     ✓
dflash daemon @ 128K        24.8         10.4x     ✓
dflash daemon @  64K        13.5         10.0x     ✓
```

> Long context turns prefill into the dominant latency on quantized 27B targets. Speculative prefill scores token importance with a small drafter, then the heavy target only prefills the spans that matter. Quality preserved on NIAH at every measured context. The whole thing runs as a single C++/CUDA binary: no Python, no Triton, no PyTorch at runtime.

## The gap we filled

Long-context prefill is O(S²): vanilla llama.cpp on a single RTX 3090 takes **~257 s** to prefill 131,072 tokens of Qwen3.6-27B Q4_K_M (FA on, Q4_0 KV). Decode after that is fast (dflash spec decode runs at ~74 tok/s) but the user is staring at a blank screen for 4 minutes before the first token.

[Cross-Family Speculative Prefill (SambaNova ICLR 2026, Liu et al.)](https://arxiv.org/abs/2603.02631) showed a small drafter can score per-token importance over a long prompt and select a tiny fraction without losing the needle. The reference impl ([Jingyu6/speculative_prefill](https://github.com/Jingyu6/speculative_prefill)) wires this on top of vLLM with full BF16 targets on big GPUs.

**What was missing:** no implementation that sits in front of a quantized GGUF target on a 24 GB card without dragging Python+Triton into the runtime path. PFlash is that:

- C++/CUDA daemon-resident drafter + scoring + target generation, all in one process, one ggml allocator.
- Custom Qwen3.5-0.8B BF16 forward (`src/pflash/qwen35_loader.cpp` + the qwen35 target graph) — no libllama.
- Scoring runs the drafter's blocks 0–14 (Gated DeltaNet layers plus a few full-attention layers on ggml flash-attention), then block 15's NoPE Q/K attention mass from the query window, optionally through a trained scoring head. No sparse attention kernel is involved.
- 128K → 2.6K span selection at `keep_ratio=0.05`, NIAH retrieved at every measured context, decode ~74 tok/s downstream.

## Results

PFlash v1 (the Qwen3-0.6B drafter with a BSA sparse forward, replaced by the Qwen3.5-0.8B scorer in #746): NIAH single-needle, RTX 3090 24 GB, Qwen3.6-27B Q4_K_M target, `keep_ratio=0.05`.

| Source S | dflash TTFT | llama.cpp baseline | Speedup | NIAH |
|---|:---:|:---:|:---:|:---:|
| 64K  | **13.5 s** | 134.95 s (FA off, dense) | **10.0×** | ✅ |
| 128K | **24.8 s** | ~257 s (FA on, Q4_0 KV)  | **~10.4×** | ✅ |

Decode after prefill: ~74 tok/s (dflash spec decode + DDTree). The pipeline is the luce binary on its own — no Python in the inference loop.

## Quick start

PFlash is the algorithm. The implementation lives in [`../../server/`](../../server/) as part of `luce_server`; production deploys run `luce_server` directly with no Python in the inference path.

```bash
# 1. from the repo root, build luce_server
git submodule update --init --recursive
cmake -B server/build -S server -DCMAKE_BUILD_TYPE=Release \
                             -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build server/build --target luce_server -j

# 2. fetch weights (target + spec-decode draft + drafter scorer + PFlash assets)
uv run hf download unsloth/Qwen3.6-27B-GGUF Qwen3.6-27B-Q4_K_M.gguf --local-dir server/models/
uv run hf download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-BF16.gguf --local-dir server/models/
uv run hf download z-lab/Qwen3.6-27B-DFlash model.safetensors config.json --local-dir server/models/draft/
uv run hf download Lucebox/pflash --local-dir server/models/pflash/
```

## OpenAI server flags

For an OpenAI-compatible server with transparent compression on long prompts, run `luce_server` with these flags:

| Flag | Choices / type | Default | Effect |
|---|---|:---:|---|
| `--pflash` | `auto` / `on` / `off` | `auto` | Page eligible regions once their combined droppable tokens reach `--prefill-threshold`. `auto` is on when `--prefill-drafter` and all four PFlash files (below) are given; `on` refuses to start without them. |
| `--prefill-threshold` | int (tokens) | `8192` | Aggregate droppable-token threshold across eligible regions (each region with at least `min(threshold, 2048)` droppable tokens); `0` pages every eligible region. |
| `--prefill-keep-ratio` | float `(0, 1]` | release curve | Fraction of source tokens to keep. Without a ratio flag the release curve `8192:0.450 16384:0.350 32768:0.270 65536:0.260 120000:0.240` with the adaptive keep ratio applies. |
| `--prefill-drafter` | path to `.gguf` | required for PFlash | Drafter weights (published `Qwen3.5-0.8B-BF16.gguf`, checked against the PFlash asset SHA-256 contract). |

PFlash needs four files, all from [`Lucebox/pflash`](https://huggingface.co/Lucebox/pflash): the scoring head (`PFLASH_SCORING_HEAD_GGUF`, `seg-scoring-head.gguf`), the segment and request probes (`PFLASH_SEGMENT_PROBE_GGUF`, `PFLASH_REQUEST_PROBE_GGUF`) and the segment reranker (`PFLASH_SEG_RERANKER_GGUF`); an unset probe or reranker path is looked up beside the head. Every unset PFlash setting takes the measured release profile; see [PFlash configuration](../../server/docs/PFLASH_CONFIGURATION.md#quick-launch).

```bash
PFLASH_SCORING_HEAD_GGUF=server/models/pflash/seg-scoring-head.gguf \
./server/build/luce_server server/models/Qwen3.6-27B-Q4_K_M.gguf \
  --draft server/models/draft/model.safetensors \
  --prefill-drafter server/models/Qwen3.5-0.8B-BF16.gguf \
  --pflash on
```

`--pflash on` fails fast at startup if any of the four assets or drafter contracts is missing (with `--pflash auto`, the default, PFlash turns on automatically once they are present). Eligible regions with at least `min(--prefill-threshold, 2048)` droppable tokens are admitted individually once they reach `--prefill-threshold`, or in aggregate once the combined droppable tokens cross `--prefill-threshold` (for current-turn tool outputs, only the current turn's eligible tool outputs count toward that aggregate, so cold history does not force compression on a small active tool output). Shorter prompts are served as is, and the system prompt and tool definitions are always served whole. See the [server README](../../server/README.md#pflash) for how the view pages, recalls and continues a conversation.

Validated end-to-end at 64K and 128K source on RTX 3090 (Qwen3.6-27B Q4_K_M target + Qwen3.5-DFlash draft + Qwen3-0.6B BF16 drafter).

## `test_dflash --daemon` stdin protocol

For low-level benchmarking, build the test daemon with `cmake --build server/build --target test_dflash -j` and launch `test_dflash <target.gguf> <draft> --daemon --stream-fd=<fd>` (`luce_server` does not read stdin commands). It runs persistently, accepts newline-delimited commands on stdin, and writes int32 token-id streams (terminated by `-1`) to `--stream-fd`:

| Command | Effect |
|---|---|
| `compress <ids.bin> <keep_x1000> <drafter.gguf>` | Drafter scores the prompt and emits the compressed token-id stream to `--stream-fd` (terminated by `-1`). |
| `<prompt_ids.bin> <n_gen>` | Target spec-decode on the (already compressed) prompt. Streams committed token ids to `--stream-fd` (terminated by `-1`). |
| `park draft` / `park target` / `park` | Free draft / target / both weights from VRAM. |
| `unpark draft` / `unpark target` / `unpark` | Restore weights from disk to VRAM. |
| `free drafter` | Release the spec-prefill drafter context (drafter weights + KV). |

Typical flow at 128K on a 24 GB card: `park target` → `compress` → `free drafter` → `unpark target` → `unpark draft` → `generate` → `park draft`.

## Runtime tunables

PFlash's required assets and operational settings are listed in [PFlash configuration](../../server/docs/PFLASH_CONFIGURATION.md). For direct `luce_server` launches, attention windowing is controlled by `--fa-window <N>` (default `0`, full attention on the compressed prompt). On `test_dflash` (and the container entrypoint, which translates `LUCE_FA_WINDOW` to `--fa-window`):

| Env var | Default | Purpose |
|---|:---:|---|
| `LUCE_FA_WINDOW` | `2048` (`test_dflash`) | Sliding window of the target's full-attention layers; set `0` for full attention on the compressed prompt. Ignored by direct `luce_server` launches (use `--fa-window`). |
| `LUCE_KV_K` / `LUCE_KV_V` | (auto) | KV-cache quant types. `q4_0` / `q4_0` is the bench setting. `tq3_0` saves another ~4 GB at 128K. |

The `LUCE_FP_*` FlashPrefill switches do not affect PFlash: the scorer does not run the FlashPrefill kernels.

## How it works

```
prompt (≤ 128K tokens)
   │
   ▼
┌──────────────────────────────────────────────┐
│  drafter (in-process)                        │
│   custom Qwen3.5-0.8B BF16 forward in ggml   │
│   blocks 0-14 (GDN + full attention)         │
│   block 15 Q/K attention mass → score [S]    │
│   chunks + keep-ratio budget → kept spans    │
└──────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────┐
│  compressor (in-process)                     │
│   keep top keep_ratio of source tokens       │
│   re-emit compressed token-id stream         │
└──────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────┐
│  dflash spec decode (in-process)             │
│   target prefill of compressed prompt        │
│   DDTree spec decode + rollback              │
│   → answer tokens                            │
└──────────────────────────────────────────────┘
```

**Drafter forward.** The Qwen3.5-0.8B drafter (`src/pflash/qwen35_drafter.cpp` on the qwen35 target graph) runs blocks 0–15 and scores the context with block 15's NoPE Q/K attention-mass head.

**Scoring + selection.** Each token's score is the attention mass the query window puts on it at block 15 (or the trained head's score). Chunks are taken by relevance until the keep-ratio budget is spent, after the structurally required spans (instructions, the query, the generation prompt). The budget comes from `--prefill-keep-ratio` or the `--prefill-curve` keep-ratio curve.

**Memory budget on 24 GB.** Drafter scoring at 128K needs ~7-10 GB (drafter + KV + scratch). Target + draft idle is ~18 GB. They can't coexist. The daemon's `park` / `unpark` / `free drafter` commands sequence VRAM occupancy across the request:

```
1. park draft + target          # daemon idles at ~3 GB
2. drafter loaded + scored      # ~10 GB peak
3. free drafter                 # release drafter weights + KV
4. unpark target                # ~16 GB
5. unpark draft                 # +draft weights for spec decode
6. generate                     # spec decode the compressed prompt
7. park draft (idle)            # back to target only
```

## What's ours, what isn't

The algorithms are not ours:

- [**Cross-Family Speculative Prefill**](https://arxiv.org/abs/2603.02631) (SambaNova ICLR 2026): max-mean attention aggregation over a small drafter, lookahead-only attention.
- [**Speculative Prefill**](https://arxiv.org/abs/2502.02789) (Liu et al, 2025): the original Q-hook construction. Reference impl: [Jingyu6/speculative_prefill](https://github.com/Jingyu6/speculative_prefill).
- [**FlashPrefill**](https://arxiv.org/abs/2603.06199) (Fan et al, 2026): block-sparse attention with sink + window + dynamic top-K blocks. Original kernel: [qhfan/FlashPrefill](https://github.com/qhfan/FlashPrefill) (Triton).

What we built:

- C++/CUDA port of the FlashPrefill algorithm (4 kernels, `mean_K / score / select / sparse_fwd`, no Triton) and BSA ([mit-han-lab/Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)) wired without `libtorch`. They ran the v1 drafter forward; today Gemma 4's sliding-window prefill uses them, and the PFlash scorer does not.
- Custom Qwen3.5-0.8B BF16 forward so the drafter runs through the same ggml allocator as the 27B target.
- Daemon stdin protocol (`compress` / `generate` / `park` / `unpark` / `free drafter`) so target + drafter coexist on a 24 GB card.
- NIAH harness against `llama-bench` for end-to-end validation.

## Scope and limits

- **Single 24 GB GPU** target (RTX 3090 reference). On 32+ GB cards, drafter + target can coexist and the park/unpark dance disappears.
- **Qwen3.6-27B Q4_K_M target + Qwen3.5-0.8B drafter** is the validated pair. Other targets/drafters need keep-ratio re-calibration.
- **Supported target backends.** The in-process drafter scores the prompt on its own, and the server enables PFlash on backends that expose per-candidate scores (`pflash_gives_candidate_scores()`, plus a `server/src/pflash/pflash_window.h` memory window): Qwen3.5/3.6 (`qwen35`, also layer-split), Qwen3 (`qwen3`), Qwen3.8-Flash (`qwen4exp`), DeepSeek V4/V4.1 (`deepseek4`, `deepseek41`), and Inkling 2 (`inkling2`). Other backends (such as `laguna`) do not expose candidate scores and reject `--pflash on`. Qwen3.8-Flash sizes its context to its GPUs, so with PFlash on it keeps the drafter's room free (its weights plus 56 KiB per context token) on whichever of its GPUs (target or expert device) the drafter shares, and never parks.
- **Concurrent serving** (`--max-concurrency > 1`) with PFlash is dense Qwen3.5 only: its scheduler scores prompts on a thread of its own while the other slots decode. Other models compress one request at a time, and the engine refuses PFlash with more than one slot (`--pflash auto` turns PFlash off instead).
- **NIAH single-needle** is the only retrieval task validated end-to-end. Multi-doc QA, long-form code retrieval, etc. still TBD.

## Operator notes

These are small operational lessons collected while running PFlash
as the long-context lane of an OpenAI-compatible service in front
of Lucebox. Nothing here changes the published kernels or the
in-process daemon protocol — they are tuning hints for production
operators.

### Queue budget for long-context lanes

PFlash compress on a 64K prompt takes ~24 s end-to-end on a live
Qwen3.6 lane (RTX 6000 Ada sm_89, Q4_K_M target, Qwen3-0.6B
drafter). The default queue budget
(`max_queue_requests=4`, `queue_timeout_s=12.0`) was tuned for
shorter prompts and produced avoidable timeouts on bursts of long
prompts.

For PFlash long-context lanes, recommend tuning:

- `max_queue_requests=8`
- `queue_timeout_s=90.0`

These are operator-side flags on the launcher; they do not change
PFlash semantics. A short prompt lane should keep the original
defaults.

### Drafter selection: BF16 Qwen3.5-0.8B for compress

PFlash compress benefits from a small, fast drafter. The validated
choice is **Qwen3.5-0.8B** in **BF16 GGUF** (`Qwen3.5-0.8B-BF16.gguf`). The DFlash drafter for the same target works correctly
during decode-after-unpark but is heavier than ideal for compress.

Practical guidance:

- Use Qwen3.5-0.8B BF16 for `compress` (PFlash side).
- Reuse the larger DFlash drafter for `decode` after unpark
  (DFlash side).

This dual-drafter setup avoids loading two large drafters
simultaneously on a 24 GB GPU.

### Apples-to-apples long-context measurement

Reproducible comparison vs Ollama native `/api/chat` on the same
64K unique-prompt summary task, RTX 6000 Ada sm_89,
Qwen3.6-27B-Q4_K_M, FA_WINDOW=0. Drafter setup: Qwen3.5-0.8B BF16
GGUF for the PFlash compress path (see "Drafter selection" above);
the larger DFlash drafter on the luce daemon side ran as FP16
safetensors during decode-after-unpark on this run. Feel free to
substitute either drafter side with the format you have on disk —
the speedup comes from the compress path, not the dtype:

| Backend                                      | TTFT @ 64K |
|----------------------------------------------|------------|
| Ollama native, `qwen3.6:27b-q4_K_M`          | 68.614 s   |
| Lucebox + PFlash compress, OpenAI-compat lane| 23.748 s   |

Speedup ~2.89x measured 2026-05-07. Methodology: warm model, single
unique prompt (no prefix-cache reuse), `temperature=0`,
`max_tokens=160`. Ollama via native `/api/chat` (the OpenAI
endpoint of Ollama returned `content=""` and the response in
`message.reasoning`, so the comparison was done on the native
endpoint).

The speedup comes from the in-process compress path published in
[#70](https://github.com/Luce-Org/lucebox-hub/pull/70); this
section only documents how to reproduce it cleanly without prompt
caching artefacts.

## Citation

```bibtex
@software{luce_pflash_2026,
  title  = {Luce PFlash: speculative prefill compression for long-context spec decode on consumer GPUs},
  author = {Lucebox},
  url    = {https://github.com/Luce-Org/lucebox/tree/main/optimizations/pflash},
  year   = {2026}
}

@article{spec_prefill_xfamily_2026,
  title   = {Cross-Family Speculative Prefill},
  author  = {Liu and others},
  journal = {arXiv:2603.02631},
  year    = {2026}
}

@article{flashprefill_2026,
  title   = {FlashPrefill: Block-Sparse Attention for Long-Context Prefill},
  author  = {Fan and others},
  journal = {arXiv:2603.06199},
  year    = {2026}
}
```

---

Apache 2.0 · [Lucebox](https://lucebox.com) · [Discord](https://discord.gg/yHfswqZmJQ)

Inspired by [Jingyu6/speculative_prefill](https://github.com/Jingyu6/speculative_prefill), [qhfan/FlashPrefill](https://github.com/qhfan/FlashPrefill), [z-lab/DFlash](https://arxiv.org/abs/2602.06036).
