# Recommended server setups

These are starting configurations for the model and hardware combinations we test. Replace the model paths and device indexes for your machine. The [server parameter reference](../README.md#server-parameter-reference) explains every flag.

## Single GPU

Entries are `luce_server` arguments unless the cell contains another command. Pass the target as the first positional argument and add `--draft <path>` for rows that use speculative decode.

| Model | RTX 3090 | Strix Halo `gfx1151` | R9700 `gfx1201` |
|---|---|---|---|
| **Qwen 3.8 27B IQ4_XS + DFlash2** | `--target-device cuda:0`<br>`--draft-device cuda:0`<br>`--draft-block-size 16`<br>`--cache-type-k q8_0`<br>`--cache-type-v q8_0` | `--target-device hip:0`<br>`--draft-device hip:0`<br>`--draft-block-size 16`<br>`--cache-type-k q8_0`<br>`--cache-type-v q8_0` | Nothing to pass: the model card's default profile, `qwen38-r9700`, sets `--target-device hip:0`<br>`--draft-device hip:0`<br>`--draft-block-size 16`<br>`--max-ctx 204800`<br>`--cache-type-k q8_0`<br>`--cache-type-v q8_0`<br>Add `--paged-attention --max-concurrency 8 --kv-pool-tokens 204800` to serve eight at once.<br>[Measured profile](https://www.lucebox.com/blog/qwen38-r9700) |
| **Muse Glimmer 1.5 30B Q4_K + DFlash2** | `--target-device cuda:0`<br>`--draft-device cuda:0`<br>`--draft-block-size 16`<br>`--cache-type-k q8_0`<br>`--cache-type-v q8_0` | Nothing to pass: default profile `muse-strix` sets `--target-device hip:0 --draft-device hip:0 --draft-block-size 16 --max-ctx 65536 --cache-type-k q8_0 --cache-type-v q8_0`. On a Lucebox, use `--profile muse-halo` (`hip:1`) to leave the R9700 free. | Nothing to pass: default profile `muse-r9700` sets `--target-device hip:0 --draft-device hip:0 --draft-block-size 16 --max-ctx 65536 --chunk 2048 --cache-type-k q8_0 --cache-type-v q8_0`. Use `--profile muse-r9700-concurrent` to serve up to 8 streams with paged attention and batched DFlash2; add `--mmproj <path>` for vision. |
| **Qwen 3.6 35B-A3B Q4_K_M** | `--target-device cuda:0`<br>`--spark`<br>`--kvflash auto` | `--target-device hip:0`<br>`--kvflash auto` | `--target-device hip:0`<br>`--kvflash auto` |
| **Laguna XS 2.1 33B Q4_K_M** | `--target-device cuda:0`<br>`--draft <path>`<br>`--prefill-drafter <path>`<br>`--max-ctx 262144`<br>`--kvflash 8192`<br>`--chunk 1024`<br>[Measured profile](https://www.lucebox.com/blog/laguna-xs21) | `--target-device hip:0`<br>`--kvflash auto` | `--target-device hip:0`<br>`--kvflash auto` |
| **Gemma 4 26B-A4B or 31B** | `--target-device cuda:0`<br>`--draft-device cuda:0`<br>`--kvflash auto` | `--target-device hip:0`<br>`--draft-device hip:0`<br>`--kvflash auto` | `--target-device hip:0`<br>`--draft-device hip:0`<br>`--kvflash auto` |
| **Qwen 3.5 0.8B Megakernel** | `uv run --directory optimizations/megakernel python final_bench.py --backend bf16` | Not supported | Not supported |

`luce_server --list-devices [model.gguf]` prints each GPU with its `backend:N` index, architecture and memory. On a machine with both Strix Halo and an R9700, use it to pick the index for `--target-device` and `--draft-device`, or pass `--target-device auto` to place the model on the GPUs that are free at startup (see the [parameter reference](../README.md#server-parameter-reference)).
For long contexts on the 32 GB R9700, `--cache-type-k f16 --cache-type-v f16` decodes faster than `q8_0`. The verify batch's head-256 attention runs a kernel that reads f16, so a `q8_0` cache is converted to f16 in full on every verify step, a cost that grows with the context. Measured with the profile above on a 26.7K-token prompt: 73.3 ms per verify step with f16 versus 78.9 ms with `q8_0`, with no difference at short context (63.6 versus 63.4 ms; [measurement](https://github.com/Luce-Org/lucebox/pull/769)). f16 is also the more precise cache. It doubles KV memory; at `--max-ctx 131072` the f16 cache fits next to the model and drafter on the 32 GB card.

If a machine has both Strix Halo and an R9700, set `HIP_VISIBLE_DEVICES=<r9700-index>` before using an R9700-only profile. The selected card is then `hip:0` inside the process.

On the Lucebox (the R9700 as `hip:0`, Strix Halo as `hip:1`), `--profile qwen38-halo` serves Qwen 3.8 27B from the Strix Halo instead, with the Strix Halo column's settings at a 204,800-token context, and leaves the R9700 free.

## DeepSeek V4 on Strix Halo

`--profile ds4-strix` is the qualified launch: it sets `--max-ctx 131072 --chunk 8192 --ds4-fused-decode --ds4-fused-verify-f16-kv --ds4-expert-top-k 6 --ds4-prefill sparse`, and the `gfx1151` device profile installs every kernel and policy default at start (fused five-row verifier, verify width from the DSpark confidence head, sparse prefill kernels), so there is nothing to tune. Any flag you pass replaces the profile's value. Use the adaptive ROCmFPX artifact with all six routed experts on the 128 GB part. Measured this way: 42 tok/s decode and 320 tok/s prefill at 8K, 36 tok/s at 123K, 39 tok/s on code and math, 25 tok/s on prose ([PR #729](https://github.com/Luce-Org/lucebox/pull/729); details in the [DeepSeek V4 guide](DS4.md#experimental-amd-q5-verifier)).

```bash
# LUCE_DS4_SPARSE_DECODE_FLASH=1 stays an explicit experimental opt-in
# (single HIP target; may change generated tokens — see DS4.md).
luce_server /path/to/DeepSeek-V4-Flash-0731-ROCMFPX-MIX-STRIX.gguf \
  --draft /path/to/DeepSeek-V4-Flash-0731-DSpark-draft-Q4RMFP4-denseF16.gguf \
  --target-device auto \
  --profile ds4-strix
```

`--draft` loads the DSpark drafter; the older `LUCE_DS4_SPEC=1 LUCE_DS4_DRAFT=<path>` spelling still works. `--target-device auto` resolves to the Strix Halo when it is the only GPU that holds the model; on a Strix-only machine `hip:0` is the same device.

The earlier fixed-width recipe behind the [blog post](https://www.lucebox.com/blog/deepseek-v4-flash-0731) still runs, but it pins verify width 4 and exact prefill and misses the fast path.

## Multi-GPU

| Hardware and model | Configuration | Validation |
|---|---|---|
| **2x RTX 3090 + Qwen 3.8 27B** | `--target-devices cuda:0,cuda:1`<br>`--target-split-mode tensor`<br>`--peer-access`<br>`--cache-type-k q4_0`<br>`--cache-type-v q4_0`<br>`--verify-width 8`<br>Use the Qwen 3.8 DFlash2 drafter. | [PR #637](https://github.com/Luce-Org/lucebox/pull/637) |
| **R9700 + Strix Halo + DeepSeek V4** | `--profile ds4-r9700-strix`<br>`--draft <DSpark drafter>`<br>Dense work, hot experts and the drafter on the R9700 (`hip:0`); remaining experts on Strix Halo (`--expert-device hip:1`). | [DeepSeek V4 guide](DS4.md#in-process-heterogeneous-expert-parallel) |
| **R9700 + Strix Halo + SSD + DeepSeek V4.1** | `--draft <DSpark drafter>`<br>The model card's default profile, `ds41-halo`, applies with the R9700 as `hip:0` and Strix Halo as `hip:1`. Run from the repository root. Hot experts and the drafter on the R9700, a second expert stack on Strix Halo, the rest streamed from SSD. | [DeepSeek V4.1 guide](DS41.md#running-on-the-lucebox) |
| **R9700 + Ryzen AI Max+ PRO 495 (192 GB) + DeepSeek V4.1** | `--draft <DSpark drafter>`<br>`--ds4-expert-placement <placement.json>`<br>`--ds4-router-bias <router_bias.bin>`<br>The model card's default profile, `ds41-r9700-gorgon`, applies once the iGPU's GTT limit is raised past 160 GiB (`--profile ds41-r9700-gorgon` on any board). Dense work, hot experts and the drafter on the R9700, every other expert resident on the iGPU; nothing streams from the SSD. | [DeepSeek V4.1 guide](DS41.md#running-on-an-r9700-with-a-192-gb-ryzen-ai-max) |
| **R9700 + Strix Halo + Mistral 5 Nano 95B-A7B (NemoChonk)** | Nothing to pass: the model card's default profile, `nemochonk-r9700-strix`, sets `--target-device hip:0 --expert-device hip:1 --max-ctx 65536` and auto-discovers `MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` beside the model. Add `--mmproj <path>` for Pixtral vision; use `--profile nemochonk-halo` to run on Strix Halo alone while keeping the R9700 free. | [Lucebox/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/Lucebox/NemoChonk-Nano-95B-A7B-Preview-GGUF) |
| **R9700 + Strix Halo + Muse Glimmer 1.5 30B BF16** | `--target-devices hip:0,hip:1 --target-split-mode layer --draft <DFlash2> --draft-device hip:0 --max-ctx 32768`<br>Layer-splits BF16 target weights across the R9700 and Strix Halo with DFlash2 on `hip:0`. | [PR #1242](https://github.com/Luce-Org/lucebox/pull/1242) |
| **RX 7900 XT + Strix Halo + DeepSeek V4** | Build for `gfx1100;gfx1151`, then run [`serve_ds4_dual_rocm_128k.sh`](../scripts/serve_ds4_dual_rocm_128k.sh) with the target and DSpark paths. The checked-in profile uses all six routed experts. | [PR #604](https://github.com/Luce-Org/lucebox/pull/604) |

The original setup matrix was introduced in [PR #602](https://github.com/Luce-Org/lucebox/pull/602). Keep a setting here only when it is still a useful starting point; measured claims belong beside their exact benchmark or qualification link.
