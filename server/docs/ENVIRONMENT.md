# Server environment variables

Policy (2026-07): **new features ship as CLI flags or defaults, not env vars.**
Environment variables are reserved for two cases:

1. **Burn-in kill switches** for freshly landed defaults - documented here with
   the intent to delete them once the feature has soaked.
2. **Debug instrumentation** (profilers, stats) - zero-cost when unset, never
   required for correct serving.

Anything else in the inventory below is legacy surface: prefer the CLI flag
where one exists, and treat undocumented variables as internal. The
consolidation of this list into CLI flags is tracked as follow-up work.

PFlash's required model assets, operational environment variables and trace
switches are documented in [PFlash configuration](PFLASH_CONFIGURATION.md).

## Documented variables

| Variable | Default | Purpose |
|---|---|---|
| `LUCE_MUSE_TOOL_CHECKS` | unset (on for Muse Glimmer) | Legacy opt-in for Muse Glimmer (`muse_glimmer` / `muse-glimmer`) tool-use checks; the checks now run by default for that arch, so this variable is a no-op. Use `--no-tool-checks` or a per-request `"tool_checks": false` to turn them off. |
| `LUCE_FA_D128_Q8_BN32` | unset | KILL SWITCH (burn-in, remove-by: 2027-03-01): =1 forces the BN=32 RDNA WMMA FlashAttention tile for D=128 Q8_0 KV on RDNA4 instead of the default BN=64 tile. |
| `LUCE_FA_MAX_SPLITS` | auto (32/64/128 by KV len) | Override the maximum split-KV partition count in `fattn-rdna-wmma.cuh` (>=1). |
| `LUCE_FATTN_RDNA_GATE` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused RDNA WMMA FlashAttention + sigmoid output gating in `ggml-cuda.cu`. |
| `LUCE_MUSE_FUSED_QKV_WRITE` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused D=128 Q/K norm+RoPE and K/V `set_rows` cache write in `ggml-cuda.cu`. |
| `LUCE_SMQ_POST_ADD_PRE` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused split-K `small_m_qgemm` reduce + post-norm + residual add + pre-norm in `ggml-cuda.cu`. |
| `LUCE_SMQ_ARGMAX` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused `small_m_qgemm` + argmax on RDNA4 (`small-m-qgemm.cuh`). |
| `LUCE_SMQ_F16_WMMA` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 forces BF16 WMMA instead of F16 WMMA in `small-m-qgemm.cuh`. |
| `LUCE_SMQ_SOFTCAP` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused `small_m_qgemm` + logit softcap on RDNA4 (`small-m-qgemm.cuh`). |
| `LUCE_SMQ_SWIGLU` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused `small_m_qgemm` gate/up + SwiGLU on RDNA4 (`small-m-qgemm.cuh`). |
| `LUCE_SMQ_TARGET_BLOCKS` | 256 | Override the split-K target CTA count (64..512) for Q4_K `small_m_qgemm` (`small-m-qgemm.cuh`). |
| `LUCE_DRAFT_STACK_WEIGHTS` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables stacked Q+K+V and aliased K+V draft projection buffers in `draft_gguf_loader.cpp`. |
| `LUCE_MUSE_CONV_MODE` | 0 | A/B: control Muse Glimmer drafter dynamic-conv passes (`0` both, `1` skip finish, `2` skip prepare, `3` skip both). |
| `LUCE_MUSE_BLOCK_SIZE` | 16 | Override Muse Glimmer DFlash2 draft block size (valid range 1..32). |
| `LUCE_MUSE_CAPTURE_REVERSE` | unset | A/B: when set, reverse Muse Glimmer hidden-state feature capture order. |
| `LUCE_MUSE_CAPTURE_SHIFT` | -1 (auto) | A/B: shift Muse Glimmer feature capture layer indices by the given integer offset. |
| `LUCE_MUSE_DRAFT_NORMAL` | unset | A/B: when set, force NORMAL RoPE instead of NEOX RoPE on the Muse Glimmer DFlash2 drafter. |
| `LUCE_MUSE_FEAT_F32` | unset | A/B: when set, allocate the Muse Glimmer drafter target-feature ring in F32 instead of BF16. |
| `LUCE_MUSE_KV_HYBRID` | 1 when Q8_0 KV, else 0 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 stores Muse Glimmer SWA layers in the compute KV type instead of keeping them in F16 alongside Q8_0 full-attention layers. |
| `LUCE_MUSE_MASKLESS_CAUSAL` | 1 on eligible GPU configs | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables maskless causal attention on Muse Glimmer. |
| `LUCE_MUSE_NORM_FUSE` | 1 on CUDA/HIP | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables fused RMS_NORM + MUL / RoPE chains in Muse Glimmer. |
| `LUCE_MUSE_NO_CONV` | unset | A/B: when set, disables the Muse Glimmer drafter dynamic convolution (`conv_kernel_size = 0`). |
| `LUCE_MUSE_NO_GRAPHS` | unset | DEBUG: when set, disables CUDA/HIP graph capture for Muse Glimmer target and draft steps. |
| `LUCE_MUSE_NO_SELECTOR` | unset | A/B: when set, disables the DFlash2 top-K selector in Muse Glimmer speculative decoding. |
| `LUCE_MUSE_QKV_4WAY` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables 4-way stacked Q+K+V+gate projection in Muse Glimmer. |
| `LUCE_MUSE_SELECTOR_SCALED_LOGITS` | unset | A/B: when set, applies target `logit_scale` and softcap to Muse Glimmer DFlash2 selector logits instead of raw `lm_head` logits. |
| `LUCE_MUSE_SMQ_Q4K` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables scoped RDNA4 Q4_K `small_m_qgemm` in Muse Glimmer target/draft/selector steps. |
| `LUCE_MUSE_SPEC_DEBUG` | unset | DEBUG: when set, logs per-step Muse Glimmer speculative decoding acceptance and timing diagnostics to stderr. |
| `LUCE_MUSE_STEP_DEBUG` | unset | DEBUG: when set, logs Muse Glimmer `do_step()` timing diagnostics to stderr. |
| `LUCE_MUSE_SUFFIX_TREE` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables n-gram suffix continuation grafting into Muse Glimmer DDTree. |
| `LUCE_MUSE_TREE` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables DDTree verification in Muse Glimmer speculative decoding (reverts to chain verify). |
| `LUCE_MUSE_TREE_BUDGET` | 15 | Override Muse Glimmer DDTree node budget (clamped to 1..31). |
| `LUCE_MUSE_TREE_CHAIN_SEED` | unset | A/B: =1 seeds Muse Glimmer DDTree with the draft chain before branching. |
| `LUCE_MUSE_TREE_SCORE_TEMP` | 1.0 | Override temperature applied to Muse Glimmer DDTree branch scoring. |
| `LUCE_MUSE_VERIFY_WIDTH` | draft block size (16) | Cap Muse Glimmer speculative verification width. |
| `LUCE_MUSE_VISION_F32` | auto (0 on RDNA4/CDNA/Volta+, 1 elsewhere) | KILL SWITCH (burn-in, remove-by: 2027-03-01): =1 forces FP32 matmul accumulation in the Muse Glimmer vision tower; =0 forces FP16 matmul accumulation. |
| `LUCE_MUSE_WEIGHT_STACKS` | auto (1 on CUDA/HIP) | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables stacked target weight projections (`Q+gate`, `gate+up`) in Muse Glimmer; =1 forces them on. |
| `LUCE_RDNA4_Q4K_BLAS_MIN_N` | 1024 | Minimum dense batch size (`ne11`, `n_experts == 0`) where RDNA4 (`gfx1201`) routes `Q4_K` `MUL_MAT` through dequant + hipBLAS FP16 WMMA instead of MMQ INT8; `0` disables the hipBLAS FP16 route. |
| `LUCE_MMB_RDNA4` | 0 | A/B: =1 opts RDNA4 (`gfx1201`) into the general MMB BF16 WMMA quantized dense prefill path (default off on RDNA4 where MMQ/hipBLAS FP16 are faster; always enabled on RDNA3.5 `gfx1151`). |
| `LUCE_MMB_DENSE_GLU` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables the fused MMB dense SwiGLU (`gate+up -> silu(gate)*up`) prefill kernel on RDNA3.5 (`gfx1151`, and RDNA4 when `LUCE_MMB_RDNA4=1`). |
| `LUCE_ADAPTIVE_SPEC_WIDTH` | unset | BURN-IN: =1 enables the shared acceptance-feedback verify-width controller for single-request speculative decoding. Fixed width is the production default there; backend-specific overrides take precedence. In the Qwen3.5/3.6/3.8 concurrent engine (`--max-concurrency` > 1), DFlash2 chain speculation (fixed-chain rounds with a local drafter) uses the controller by default, choosing 4/6/8/block per round from per-depth acceptance and measured round cost; =0 restores the fixed block width there. Other drafters and non-speculative serving are unaffected. |
| `LUCE_FA256_MMA` | 1 on RDNA4 | KILL SWITCH (burn-in): =0 restores the generic tile kernel for head-256 attention on RDNA4. With the default 1, prefill-sized head-256 batches take the rocWMMA kernel below ~32K KV and the raw-MMA kernel beyond (rocWMMA requires a `GGML_HIP_ROCWMMA_FATTN` build; without it the raw-MMA kernel covers all shapes). |
| `LUCE_FA256_WMMA` | unset | A/B: =1 forces the rocWMMA kernel on head-256 RDNA4 shapes whose KV length is a multiple of 256, bypassing the KV-length crossover (requires a `GGML_HIP_ROCWMMA_FATTN` build). |
| `LUCE_FA256_WMMA_MAX_KV` | 32768 | KV length above which the head-256 tensor-core route switches from the rocWMMA kernel to the raw-MMA kernel in `GGML_HIP_ROCWMMA_FATTN` builds (measured crossover on gfx1201). |
| `LUCE_PAGED_WMMA` | 1 | KILL SWITCH: =0 returns paged attention layers (RDNA3.5/RDNA4 head 128/256, F16/Q8_0/Q4_0 KV, ragged/tree/SWA ring) from the WMMA kernel to the V_DOT2 decode kernel. Differential-tested against it; on the R9700 (Qwen 3.8 27B, 8 slots, q8_0 KV) a 31K prompt prefills in 33.8 s (was 54.1) and a 62K one in 82.4 s (was 167.4), and 8 streams decode 5% faster. Also accelerates Muse Glimmer D=128 full and sliding-window ring paged attention + speculative tree verify on RDNA3.5 and RDNA4. |
| `LUCE_MIX_WMMA_PREFILL` | 1 on RDNA3.5 | KILL SWITCH (burn-in): =0 returns prefill-sized ROCmFP2/FP3 MIX mul_mat_id batches to MMQ. By default they run on the F16 WMMA routed-expert GEMM (F16 operands, F32 accumulation, so not bit-identical to MMQ). |
| `LUCE_MIX_WMMA_MIN_TOKENS` | 64 | Smallest batch (tokens) that takes the MIX WMMA GEMM; a whole number >= 1, anything else keeps the default. |
| `LUCE_MIX_WMMA_BN` | auto (64 or 128) | A/B: force the MIX WMMA route-tile width (64, 96 or 128); by default it follows the mean routes per expert. |
| `LUCE_MIX_WMMA_GLU` | 1 | =0 keeps the separate SwiGLU-DS4 kernel instead of folding it into the MIX WMMA up launch. |
| `LUCE_LUTVQ_WMMA_PREFILL` | 1 on RDNA3/4 | KILL SWITCH (remove-by: 2027-02-01): =0 returns prefill-sized (`n_tokens >= 32`) `GGML_TYPE_LUCE_LUTVQ` `MUL_MAT_ID` batches from the RDNA3/4 INT8 WMMA kernel (`BN in {16, 32, 64}`, 0-ULP ROT Q8 + TW=8 exact) to the 16-row L0-cached ROT Q8 matmul kernel. Note: when the outer expert-major prefill path is entered (`moe_expert_major_prefill_enabled`, GPU owner, `n_tokens >= 32`), LUT-VQ stacks use grouped `MUL_MAT_ID` + fused combine unless `LUCE_MOE_GROUPED_MMID_PREFILL=0`. |
| `LUCE_DS4_PAGED_ASYNC_ENGRAM` | 1 | KILL SWITCH (burn-in, remove-by: 2027-03-01): =0 disables asynchronous in-graph Engram H2D upload during DeepSeek V4.1 paged gathered decode and speculative verify steps. |
| `LUCE_DS4_PAGED_WIDE_INVARIANT` | unset | A/B: =1 forces batch-invariant chunked MMVQ instead of single-pass MMQ on DeepSeek V4.1 paged gathered steps wider than 8 rows (strict bit-exact invariance across wide speculative/prefill batches at higher weight-read cost). |
| `GGML_CUDA_PAGED_ATTN_FORCE_PARTITIONS` | unset | DEBUG: force the paged-attention context partition count (both routes) to bisect partition-overlap and overhead behaviour. |
| `LUCE_QWEN35_MASK_FULL_WIDTH` | unset | KILL SWITCH (burn-in): =1 restores the full max_ctx-wide causal-mask upload on the Qwen3.5/3.6/3.8 prefill and verify paths. By default only the columns flash attention reads (the live window rounded up to 256, plus one 256 stride) are built and copied. |
| `LUCE_MMVQ_INVARIANT_ROWS` | `2` | Weight rows per wave on the batch-invariant Q8_0 multi-column MMVQ launch (the MTP verify rows' dense trunk). `1` keeps one row per wave, `2` / `4` share the activation loads across rows; each row keeps its single-column K traversal and reduction, so every column stays bit-identical to its one-column product. Only where the single-column shape runs as one wave and the row count divides evenly. |
| `LUCE_MMVQ_INVARIANT_LDS` | `16` | Waves per block that stage the activation columns' q8_1 blocks in LDS on the batch-invariant Q8_0 multi-column launch (see `LUCE_MMVQ_INVARIANT_ROWS`). `0` streams the activation per wave as before; `4` / `8` / `16` / `32` pick the block width (rows 1 supports 8, rows 4 supports 16; 32 needs 32-lane waves, so wave64 GPUs stream instead). Same per-row chain, so output columns stay bit-identical. |
| `LUCE_MMVQ_INVARIANT_LDS_BLOCKS` | two per multiprocessor | Persistent block count of the whole-K LDS-staged launch for up to 32768 weight rows; larger launches use one block per 16 row groups. |
| `LUCE_GDN_LEGACY` | unset | KILL SWITCH: =1 restores the tiled gated-delta-net prefill kernel on the qwen4exp S_v=128 chain path (RDNA3.5, T>=2). By default the row-split recurrence runs there; its output differs from the tiled kernel by float32 reassociation noise. |
| `LUCE_ATTN_PREFILL_LEGACY` | unset | KILL SWITCH: =1 restores the per-row sort and pairwise union of the qwen4exp QSA3 prefill attention and makes every M-RoPE node compute its own angles. By default one bitmap kernel builds the union of the selected blocks per query group and the cos/sin table is built once per forward (both bit-identical). |
| `LUCE_ATTN_FUSE_LEGACY` | unset | KILL SWITCH: =1 restores the separate kernels of the qwen4exp attention norm sites: RMS_NORM, MUL and ROPE (Q, K, indexer q) run as three launches instead of one, the QSA3 prefill attention and its sigmoid output gate run as two kernels, and the hc grouped norm is built with its gamma view between RMS_NORM and MUL. By default each fused form is bit-identical to the chain it replaces. |
| `LUCE_HC_BOUNDARY` | unset (on for single-GPU `gfx1151`/`gfx1201` `T<=8`) | Fused hyper-connection boundary op (`GGML_OP_HC_BOUNDARY`, K1/K2) on single-GPU `qwen4exp` decode and verify (`T <= 8`). Unset enables it on RDNA3.5 (`gfx1151`) and RDNA4 (`gfx1201`) by default; `=0` disables it and `=1` forces it on any supported CUDA/HIP device. |
| `LUCE_GDN_NORM_LEGACY` | unset | KILL SWITCH: =1 restores the block-per-row gated RMS norm and the separate q/k RMS norm + scale passes of the qwen4exp gated-delta-net layers. By default one wave owns a 128-column gated-norm row and the q/k norm is folded into the conv epilogue on gfx1151 (bit-identical). |
| `LUCE_CPY_VEC_LEGACY` | unset | KILL SWITCH: =1 keeps the one-element-per-thread kernel for strided same-type copies. By default a copy whose rows and bases are 16-byte aligned moves one 16-byte chunk per thread (the byte-identical K/V cache append on the qwen4exp graphs). |
| `LUCE_GPU_ARGMAX` | 1 | KILL SWITCH: =0 reads every logits row back to the host. By default a greedy request without penalties or grammar (Qwen3.5/3.6 decode, Qwen3.8-Flash-Next decode and verify) takes each row's pick from a device argmax, the lowest id on ties as the host scan picks, and reads back one id per row instead of the row (a 5-row verify is 5 MB of logits); on Qwen3.8-Flash-Next a sampled request with a top_k reads each row's top candidates (32 or 64 ids and logits, from a device top-k) and draws from them the token the whole row gives, reading the row only when they cannot settle the draw, and any other request reads only the verify rows it samples, one at a time. |
| `LUCE_QWEN4EXP_LOOKUP` | 1 | KILL SWITCH (burn-in): =0 verifies only the MTP drafter's tokens on Qwen3.8-Flash-Next. By default, beside adaptive MTP, a round verifies prompt-lookup drafts instead (the tokens that followed an earlier copy of the current suffix) when their expected tokens per millisecond beat the MTP's (`common/prompt_lookup.h`). Greedy output is the target's either way. |
| `LUCE_Q4_INDEXER_RECALL` | 2 under `--kvflash` on QSA models (else 0) | Use the QSA indexer as the KVFlash residency scorer (`qwen4exp_recall.h`) in both serial and concurrent (`--max-concurrency 2..10`, `Qwen4ExpBatchEngine`) serving. `1` = score only: after the prompt, scores every 64-token chunk by blending per-query max and mean top-k block picks for the last `LUCE_Q4_RECALL_QUERIES` prompt tokens (`0.5 * (max_q + mean_q)` of per-query layer sums) and logs one `[q4-recall]` line; works with or without a pool. `2` = recall: with `--kvflash` and a context longer than the pool, pages the top-scored chunks in (`reselect`, newest chunks protected) before the first decode step and performs bounded mid-decode QSA page-in (every 16 decoded tokens using per-query `max_q` votes, up to 8 missing high-ranked prompt chunks paged in without rewinding). A pool allocates F16 raw indexer rows at full `--max-ctx` (`max_ctx * 384` bytes per full-attention layer; `--kvflash auto` leaves room for it); with them prompt chunks, decode and verify attend the pool through QSA (`LUCE_Q4_POOL_QSA`). Mode 2 pins an adaptive `--verify-width` (0, the default) to 3 with one startup line for reproducibility; an explicit `--verify-width` is kept. Refused with a stderr line (and run as 0) with attention layers on the expert device or without a QSA indexer. |
| `LUCE_Q4_POOL_QSA` | 1 | With a KVFlash pool that has indexer rows (`LUCE_Q4_INDEXER_RECALL` 1 or 2): prompt chunks, T=1 decode and MTP verify rows attend through QSA over the pool, as without a pool, instead of densely over it. The replayed recall tail (`LUCE_Q4_RECALL_TAIL`, second pass) stays dense: those rows are the question's, and QSA there cost 4 of 40 P2 probes. The indexer scores the 4-token blocks of resident chunks only (by position; paged-out chunks are hidden from its top-k), the picks map through the pager's chunk table to pool rows, and the QSA kernels (packed prefill from 128 rows, per-query below) read them. One `[q4-recall]` startup line when on. `0` = dense over the pool. Needs the stable QSA graph (ratio 4, top-k 2048, `--max-ctx` up to 262144). |
| `LUCE_Q4_RECALL_QUERIES` | 256 | Number of trailing prompt tokens whose indexer queries `LUCE_Q4_INDEXER_RECALL` captures (2..256). A forward starts exactly that many tokens before the prompt's end, and every forward from there appends its queries (a trailing one-token forward is not captured). |
| `LUCE_Q4_RECALL_TAIL` | 2048 | With `LUCE_Q4_INDEXER_RECALL=2` and a prompt longer than the KVFlash pool: prefill to `P - tail`, snapshot, prefill the last `tail` tokens and recall from their queries, restore the snapshot and prefill the tail again with the recalled chunks resident; the decode keeps the recall. A tail that would start inside the pool is not run (single pass); a restored prefix past `P - tail` starts the tail there. `0` = recall after the whole prefill (no second pass). Ignored in modes 0 and 1. A value that is not a whole integer in 0..16777215 (or any of the three Q4 recall variables out of range) is refused with a `[q4-recall]` line and the default is used. |
| `LUCE_Q4_SNAPSHOT_DEVICE` | 0 (off) | EXPERIMENTAL (qwen4exp beside a GPU with its own memory): =1 keeps prefix snapshots on the target GPU instead of system memory, saving the host-link copy of each snapshot save and restore. Taken only with an automatic prompt chunk, when the planner's whole snapshot allowance fits beside the fitted context and the chunk stays as wide; otherwise (and on a refused value) snapshots stay in system memory, and the startup line says why. The allowance comes before the hot experts, so split-mode decode may lose hot slots. A model swap cannot release the target while snapshots are on it. gfx1151 keeps snapshots in its (system) memory either way. |
| `LUCE_PLE_FUSE_LEGACY` | unset | KILL SWITCH: =1 restores the unfused qwen4exp PLE prefill: the conv (concat, four transposed taps, mul, add, silu) runs as separate nodes instead of one fused launch, and the PLE grouped norm keeps its gamma view between RMS_NORM and MUL. By default both fused forms are bit-identical to the chain they replace. |
| `LUCE_PREFILL_UBATCH` | backend-dependent (512 in `qwen35_backend.cpp`; 16/384 in `layer_split_daemon.cpp`; `cfg_.chunk` in `qwen35_layer_split_adapter.cpp`) | Prefill ubatch. Under pooled kvflash prefill it is rounded down to a multiple of the pager chunk (never below one chunk) and clamped to the pool, instead of being forced to one chunk per ubatch. |
| `LUCE_FEAT_RING_CAP` | unset (= 40960 for qwen35moe only) | Memory valve for the Qwen 3.6 35B-A3B drafter feature history. Lowers its target ring and mirror together; the value is additionally clamped by `--max-ctx`. Dense Qwen 27B, Gemma, Laguna and DSpark retain their existing windows. Active draft compute remains bounded by `--draft-ctx-max` (8192 is the measured 35B-A3B sweet spot). |
| `LUCE_FEATURE_DTYPE` | f32 | Feature-mirror storage type. `q4_0` makes the deep (~40K) ring ~8x smaller but quantises the drafter's feature inputs; remote IPC drafting rejects non-F32 storage. |
| `LUCE_DRAFT_KV` | 1 | KILL SWITCH (remove after burn-in): =0 restores the legacy per-step drafter window recompute instead of the ring cache. |
| `LUCE_LAGUNA_SWA_RING` | 1 | KILL SWITCH (remove after burn-in): =0 keeps SWA layers on pool-sized caches under KVFlash. |
| `LUCE_PROF` | unset | DEBUG: comma list of profilers (step,verify,prefill). Replaces LUCE_LAGUNA_{STEP,VERIFY,PREFILL}_PROF. |
| `GGML_CUDA_DISABLE_COPY_BATCH` | unset | KILL SWITCH (burn-in): set to issue one device memcpy per plain CPY node again. By default ggml-cuda gathers runs of consecutive same-type contiguous CPY nodes with independent byte ranges into one batched copy launch. |
| `GGML_CUDA_GRAPH_STATS` | unset | DEBUG: per-graph CUDA-graph replay/capture/eager counters. |
| `GGML_CUDA_GRAPH_STATS_EVERY` | 200 | DEBUG: print period for the stats above (clamped to >=1). |
| `LUCE_HIP_NO_AUTO_UMA` | unset | Disables automatic unified-memory placement on integrated GPUs. The qwen4exp gfx1151 profile disables it through a scoped code setting, without changing the environment. |
| `LUCE_HIP_UMA_NO_RAM_CHECK` | unset | KILL SWITCH (burn-in, to be removed once the check has soaked): set to any value, even `0`, to let a managed (unified) buffer on an integrated GPU through even when it is larger than the available RAM (MemAvailable plus the pages the GPU driver holds for reuse) minus a reserve (1/16 of RAM, 1 to 8 GiB). By default such a buffer fails up front as out of memory: a managed allocation does not fail for lack of RAM, so a shortfall would otherwise end in the OOM killer. Inside a container, the room under its cgroup memory limit bounds the available RAM. It also turns off the bound of an integrated GPU's free memory by its own VRAM left plus the available RAM: `ggml_backend_cuda_get_device_memory` and `ggml_backend_cuda_get_device_room` (the bound with the reserve kept, which DeepSeek sizes its Strix expert stack, streamed expert cache, load check and prefill from) then report the runtime's figures, and `ggml_backend_cuda_get_uma_room`, which the Strix expert stack also reads, reports nothing. |
| `LUCE_ADAPTIVE_K_TAU` | 0 = off | Prefer the CLI: --adaptive-experts [tau]. Cumulative combine-weight threshold for per-token expert gating. |
| `LUCE_ADAPTIVE_K_DENSE` | per-model default | CSV of MoE layers kept dense under adaptive-K (DFlash capture layers). Warned-inert on families that do not thread layer indices yet. |
| `LUCE_MMID_GROUPED` | unset | Grouped MUL_MAT_ID kernel for small verify batches; candidate for CLI promotion. Unset: on for CUDA (the `LUCE_MMID_GROUPED_TYPES` formats); on HIP only for Q5_1 experts on RDNA3.5 (the Strix Halo expert owner of Qwen3.8-Flash-Next, bit-exact, split decode up to +3%). =0 turns it off everywhere, including the grouped products paged V4.1 steps ask for per node; =1 on for the mask on every eligible GPU (the arch and `LUCE_MMID_GROUPED_DEVICE` guards still apply; neither they nor `LUCE_MMID_GROUPED_TYPES` apply to the per-node request). With V4.1 `--paged-attention` only =0 is accepted. |
| `LUCE_MMID_GROUPED_TYPES` | 71 | Grouped-kernel type mask; bit 3 (`8`) opts ROCmFP2/ROCmFP3 into the path. Bit 6 (`64`) enables Q5_0 subject to its sm_86 and projection-shape guards; `7` disables Q5_0 while retaining the previously enabled formats. Bit 7 (`128`) opts Q4_1/Q5_1 in (off by default). |
| `LUCE_MMID_GROUPED_DEVICE` | -1 | Optional zero-based device restriction; unset/-1 applies to every eligible device. |
| `LUCE_DS4_MOE_TP` / `LUCE_DS4_MOE_TP_INPROC` | unset | BURN-IN: enable DeepSeek4 route-owner expert parallelism in one process. Prefer the CLI: `--expert-device <backend:gpu>` sets both with the device and backend. |
| `LUCE_DS4_MOE_TP_BACKEND` / `LUCE_MOE_TP_BACKEND` | peer runtime in a mixed build; compiled runtime otherwise | Select the in-process cold expert owner backend. |
| `LUCE_DS4_MOE_TP_GPU` | peer backend device 0 in a mixed build; other local device otherwise | Device index within the cold DeepSeek4 expert backend. |
| `LUCE_DS4_MOE_TP_CONCENTRATE_COLD` | unset | BURN-IN: use complete peer-owned expert layers to reduce cross-runtime joins; falls back when the placement would exceed the target budget. |
| `LUCE_DS4_MOE_TP_PEER_HOT` | unset | BURN-IN: with `LUCE_DS4_HOTNESS_CSV`, reserve the profile's hottest experts for the secondary owner. |
| `LUCE_DUMP_RESIDUALS` | unset | Debug/calibration: file or directory target; the deepseek41 hybrid prefill path dumps the per-layer last-token block-input activation (float32, header `LRSD`, then n_layers x n_embd) for each prompt it completes; a directory receives `residual_NNNNNN.bin`. Read by `server/scripts/residual_direction.py` and `server/scripts/lora_adapter.py`. |
| `LUCE_DS4_HOST_RESERVE_MB` | 5120 | Host RAM (MiB, 1024..1048576) the deepseek4 secondary expert owner keeps free when sizing its locked host tier (the layer-major span term is added on top). |
| `LUCE_DS4_SECONDARY_HEADROOM_MB` | 4096 | VRAM (MiB, 1024..1048576) headroom kept on an integrated deepseek4 secondary GPU. |
| `LUCE_DS4_CROSS_VENDOR_OWNER_SUMS` | unset | BURN-IN: reduce each mixed-vendor owner's routed outputs locally before the final owner add. This changes floating-point association and is not the byte-identity mode. |
| `LUCE_DS4_TP_SCHEDULE_BRANCHES` | unset | BURN-IN: expose independent mixed-vendor expert branches to the common multi-backend scheduler. |
| `LUCE_DS4_TP_TARGETED_JOIN_SPLIT` / `LUCE_MOE_TP_TARGETED_JOIN_SPLIT` | unset | BURN-IN: start a main-GPU split only at each peer-result join, avoiding an extra peer fence per MoE layer. |
| `LUCE_DS4_COMP_PAD_STRIDE` | 16, 128 on `gfx1151` DSpark | BURN-IN: compressed-KV padding bucket (`16`, `32`, `64`, or `128`); wider exact-masked buckets reduce verifier graph recapture churn. |
| `LUCE_DS4_DECODE_ATTN_CACHE_MB` | a quarter of the target GPU's free memory when the first decode attention graph is cached, 256 MiB floor | Byte budget of the per-layer decode attention graph cache (heterogeneous and token-wise paths); least recently used shapes are evicted across layers before a new one is built. A positive value is used as given. |
| `GGML_CUDA_GRAPH_MAX_KEYS` | 8192 | Cap on captured CUDA/HIP graph executables kept per backend context, keyed by graph node address; least recently used entries are retired in batches. It must exceed the number of live graphs (the heterogeneous DeepSeek4 verifier keeps up to 48 scheduler graphs of ~130 splits) or warm graphs stop replaying. `0` disables the cap. |
| `LUCE_DS4_MIX_MMQ_PREFILL` | enabled for DS4 approximate prefill on gfx1151 | BURN-IN KILL SWITCH: =0 disables registry-aware mixed ROCmFP MMQ; =1 explicitly enables it on supported HIP devices. Automatic selection is model/graph-local and never writes the process environment. Exact prefill retains its existing dispatch defaults, including the specialized paired FP2 path. |
| `LUCE_DS4_INCREMENTAL_VERIFY_MASK` | 1 for masks at least 4 MiB | BURN-IN KILL SWITCH: =0 rebuilds and transfers the complete fused-verifier attention mask from the host on every step. |
| `LUCE_DS4_INCREMENTAL_VERIFY_MASK_MIN_BYTES` | 4194304 | DEBUG/A-B: minimum fused-verifier mask size for GPU zeroing plus negative-range updates. |
| `LUCE_DS4_SPARSE_DECODE_FLASH` | 0 | Experimental single-HIP-target verifier attention. Opt in with =1; may change generated tokens. Uses model sparse top-k only when it removes more than half of the compressed rows. |
| `LUCE_DS4_DISABLE_GROUPED_OUTPUT_PROJECTION` | unset | DEBUG: restore the materialized output projection when diagnosing grouped-view copies across unlike runtimes. |
| `LUCE_DS4_DRAFT_BACKEND` / `LUCE_DS4_DRAFT_GPU` | compiled backend / target device | Select the in-process DSpark backend and device. |
| `LUCE_CUDA_BACKEND_PATH` / `LUCE_HIP_BACKEND_PATH` | auto-discovered beside the executable | Explicit peer module file path for a mixed CUDA+HIP build. |
| `LUCE_DS4_TP_GROUPED_MMVQ` / `LUCE_MOE_TP_GROUPED_MMVQ` | unset | OPT-IN: grouped expert MMVQ for `n_tokens > 1` instead of tokenwise ROCmFP2 gate/up dispatch. V4: qualified for paged R9700 + Strix at concurrency 1 to 4; the flag itself does not enforce topology or lane limits. Refused with V4.1 `--paged-attention`, whose paged split steps already run ROCmFP2 owners over all rows. The model-neutral name takes precedence. |
| `LUCE_CUDA_MMVQ_FP4_X4` | 1 for monolithic DS4 `gfx1151` paged serving and opt-in HIP DS4 q=5 verification; unset otherwise | Enable dense ROCmFP4 x4 dispatch. Set `0` to restore generic four- and five-column kernels. |
| `LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1` | 1 for monolithic DS4 `gfx1151` paged serving and opt-in DS4 q=5 verification on `gfx1201`; unset otherwise | Enable dense five-column x4+1 dispatch when `LUCE_CUDA_MMVQ_FP4_X4=1`. Set `0` to restore the generic five-column kernel. |
| `LUCE_CUDA_MMVQ_MOE_FP3_PACKED24` | 1 for monolithic DS4 `gfx1151` paged serving; unset otherwise | Enable packed 24-bit ROCmFP3 expert dispatch. Set `0` to restore generic expert dispatch. |
| `LUCE_DS4_TP_BATCH_SPLIT_COPIES` | unset | OPT-IN: establish destination readiness once per DS4 scheduler split while retaining each backend copy's dependency publication. The qualified dual-ROCm launcher enables it. |
| `GGML_BATCH_PEER_COPIES` | unset (on for qwen4exp graphs) | BURN-IN: additionally combine HIP peer-copy dependency publication. `GGML_CUDA_BATCH_PEER_COPIES` remains a compatibility alias. Unset, it is on for Qwen3.8-Flash-Next (qwen4exp) graphs and off for the others; `0` turns it off for every model. Keep these event-batching variables unset for the exact qualified profile. |
| `GGML_SCHED_PROFILE` / `GGML_SCHED_PROFILE_MIN_SPLITS` | unset / 1 | DEBUG: report scheduler splits, copy volume, submission time, and source/destination synchronization time. |
| `LUCE_DS4_TP_FUSED_CACHE_SLOTS` | 8, 24 with `LUCE_DS4_Q5_VERIFY` | BURN-IN: number of heterogeneous verifier schedulers retained; higher values retain substantially more scratch on both GPUs. |
| `LUCE_DS4_VERIFY_FORCE_GRAPH_REPLAY` | unset | OPT-IN: bypass graph property scans only after warmup; scheduler-generation checks remain mandatory. |
| `LUCE_DS4_DEVICE_ROLLBACK` | 1 | KILL SWITCH (burn-in): =0 restores the per-row DS4 speculative-rollback copies (blocking host copies by default, stream-ordered with `LUCE_DS4_ASYNC_ROLLBACK=1`, pinned host staging with `LUCE_DS4_PINNED_ROLLBACK=1`). By default, when the verifier runs on a CUDA/HIP backend that holds every rollback tensor, save and apply stage in device memory with one batched copy each (`ggml_backend_cuda_copy_batch_async`), whatever the async/pinned switches say. |
| `LUCE_DS4_ROCTX` | unset | DEBUG: on HIP builds, dynamically load ROCTX and emit semantic DS4 prefill, speculative-decode, and layer-range markers for external rocprof traces. No events, timing, or device synchronization are added. |
| `LUCE_QWEN35_ROCTX` | unset | DEBUG: on HIP builds, dynamically load ROCTX and mark Qwen concurrent steps, graph compute, and argmax readback with live, padded, and packed-prefill shape metadata. |
| `LUCE_CUDA_MMVF_NARROW_F16` | enabled on qualified gfx1151 narrow F16 matmuls | BURN-IN KILL SWITCH: =0 restores the generic dispatch decision for the narrow F16 projection optimization, unless an explicit `LUCE_MMVF_MAX_NCOLS_F16` ceiling overrides it. |
| `GGML_CUDA_MMQ_MOE_ADAPTIVE_X` | unset (MIX formats adapt) | On sparse-route gfx1151 grouped MoE MMQ, choose the measured output tile from routed rows per expert. Unset: only the shipped ROCmFP2/ROCmFP3 MIX expert formats adapt (tile 32). `=1` (BURN-IN): the plain ROCmFP2/3/4 formats adapt too. `=0`: none adapt. Ordinary matmuls and other devices are unchanged. |
| `GGML_CUDA_MMQ_MOE_PERSISTENT` | unset | EXPERIMENTAL: on prefill-sized (at least 256-token) sparse grouped ROCmFP2/3/4 MMQ on gfx1151, build a compact device-side expert-tile queue and consume it with bounded persistent workers. Short batches, ordinary matmuls, unmeasured formats, and other devices are unchanged. |
| `GGML_CUDA_MMQ_MOE_PERSISTENT_BLOCKS_PER_CU` | 32 | DEBUG: set the compact grouped-MoE worker budget per gfx1151 CU from 1–32. Invalid values use 32. |
| `GGML_CUDA_MLA_STREAM_TOPK` / `GGML_DS4_FA_STREAM_TOPK` | enabled for maskless ratio-4 sparse prefill; unset otherwise | Use wave32 selected-row D512 indexed attention for eligible long-prefill shapes: eight-head compact-order F32 on HIP, or the existing streaming path for F16 and CUDA. The first name takes precedence. Set `0` to restore the compact fallback, including for maskless prefill. |
| `GGML_CUDA_MLA_STREAM_F32_STAGE` | enabled for maskless ratio-4 sparse prefill; unset otherwise | With F16-input streaming D512 indexed attention, convert aligned F16 pairs once while staging them in shared memory instead of repeating conversion for every head. Applies only when streaming top-k is selected automatically or through `GGML_CUDA_MLA_STREAM_TOPK` / `GGML_DS4_FA_STREAM_TOPK`. Set `0` to restore F16 staging for F16 inputs. This override does not affect the compact-order HIP F32 path. |
| `GGML_CUDA_MLA_STREAM_FAST_EXP` | enabled for maskless ratio-4 sparse prefill; unset otherwise | With FP32-staged streaming D512 indexed attention, use the hardware exponential intrinsic for online softmax. Requires both streaming top-k selection and FP32 staging; setting this flag alone does not enable either. Set `0` to use `expf`. The compact-order HIP F32 path and other attention paths are unchanged. |
| `GGML_CUDA_MLA_SPLIT_KV` / `GGML_DS4_FA_SPLIT_KV` | 1 on gfx1151 indexed decode; unset elsewhere | BURN-IN: =1 forces the reusable split-KV MLA schedule. Unset, empty, or =0 does not force it (the device default still applies). Set `GGML_CUDA_MLA_NO_SPLIT_KV=1` (or legacy `GGML_DS4_FA_NO_SPLIT_KV=1`) to disable it; either kill switch overrides either force flag, while empty/=0 kill switches have no effect. |
| `GGML_DS4_TOPK_BLOCK_RADIX` | 1 on gfx1151 and RDNA4 | BURN-IN KILL SWITCH: =0 restores hipCUB full sort for every block radix top-k on HIP: the DS4-shaped k = 512 selection over 1025..32768 scores, and the tiled selection of a power-of-two k from 32 to 2048 over more than 4096 scores (the sampler's top candidates) or k = 512 over more than 32768. Both select the same ids in the same order; the full sort keeps four copies of the scores in the pool. |
| `GGML_DS4_FA_SERIAL_INDEX_SCAN` | unset | DEBUG/A-B: restore the serial indexed-attention mask scan instead of the long-context HIP parallel scan. |
| `LUCE_MOE_PREFILL_PERSISTENT_OWNER_ALLOC` | 1 for qualified long heterogeneous prefill | KILL SWITCH: =0 restores per-layer route/owner scratch allocation. |
| `LUCE_MOE_TP_*` / `LUCE_MOE_HYBRID_PREFILL_EAGER` | unset | BURN-IN: model-neutral names for common heterogeneous-MoE scheduling and kernel policy. Existing `LUCE_DS4_*` names remain compatibility aliases. |
| `LUCE_MMID_TELEMETRY` | unset | DEBUG: report MUL_MAT_ID dispatch, MMVQ variant, and per-node graph compatibility. |
| `LUCE_KVFLASH` | unset | Prefer the CLI: `--kvflash` (token count or `auto`). |
| `LUCE_KVFLASH_MAX_POOL` | `16384` | Overrides the `--kvflash auto` speed cap in tokens (floored at `256`, still bounded by VRAM budget and `max_ctx`). Raise it when `--kvflash auto` caps long-context prefix reuse too low on high-VRAM GPUs. |
| `LUCE_KVFLASH_SESSION` | on (unset or any value but `0`) | The one switch for KVFlash session restore on the Qwen3.5 backend: the DeltaNet state ladder, live restore from the running session and the turn checkpoints (at generation end and after the last assistant header). Set `0` to turn all of them off, so every request re-prefills from the last server snapshot (this is the cold arm of the Gate A test). Only has an effect when `--kvflash` is active. It does not gate the 512-token prefill grid or the turn cuts (batch boundaries after each assistant header), which always apply to pooled prefill so that both arms run the same batches. See [PREFIX_CACHE.md](PREFIX_CACHE.md#kvflash-session-restore). |
| `LUCE_KVFLASH_STATE_LADDER_MIB` | 3072 | Memory budget in MiB for the DeltaNet state ladder (the state-only checkpoints that make live restore possible); the least recently used checkpoints are evicted past it. Read once at first use. Lower it on small GPUs or when other buffers need the space; raise it for very long sessions that need more rungs. |
| `LUCE_KVFLASH_RESTORE_CONSUME` | unset (off) | OPT-IN: `1` saves pooled KVFlash snapshots in the prefix cache and restores them, so a repeat request prefills only the suffix after the cached prefix. Unset or `0` keeps the old behavior: pooled snapshots are refused and the request re-prefills. Pooled snapshots are never written to the disk cache. |
| `LUCE_KVFLASH_DEBUG_RESIDENT` | unset | DEBUG: when set, logs a `[kvflash-dbg]` line after each prefill with the resident chunk ranges and a hash of the score ledger. Leave unset in production. |
| `LUCE_PREFIX_CACHE_SLOTS` | 32 | Container-entrypoint equivalent of `--prefix-cache-slots`; not read directly by the native binary. |
| `LUCE_PREFIX_CACHE_MAX_MIB` | auto | Container-entrypoint equivalent of `--prefix-cache-max-mib`; not read directly by the native binary. |
| `LUCE_PREFILL_CACHE_SLOTS` | 0 | Container-entrypoint equivalent of `--prefill-cache-slots`; not read directly by the native binary. |
| `LUCE_QUEUE_LIMIT` | unset (no limit) | Container-entrypoint equivalent of `--queue-limit`; not read directly by the native binary. |
| `LUCE_MMPROJ` | unset | Container-entrypoint equivalent of `--mmproj` (vision projector path, enables image input); not read directly by the native binary. |
| `LUCE_TARGET_DEVICE` | unset (`auto` in the container) | Target device (`backend:gpu` or `auto`) used when neither `--target-device`, `--target-devices` nor a `--profile` names one. |
| `LUCE_PROFILE` / `LUCE_ARGS` | unset | Container entrypoint only: `--profile` name (unset: for a single model, the first of its card's default profiles whose GPUs, in HIP order, start the visible ones with the memory it needs; `none`: no profile), and extra `luce_server` flags split on whitespace. |
| `LUCE_PREFILL_POOL_TRIM_TOKENS` | 8192 | KILL SWITCH (burn-in, to be removed once the default has soaked): `0` turns off the trims of the legacy (non-VMM) CUDA/HIP device pools at completed Qwen3.5 prefill chunk boundaries; another whole number sets the interval between them in prompt tokens. Without the trims a long cold prefill keeps every flash-attention temporary it outgrows and can run out of VRAM. Each trim synchronizes the target backend and retires captured graphs. |
| `LUCE_SPLIT_FAST_ROLLBACK` | unset | OPT-IN: exact F32 checkpoints and replay-free rollback for local qwen35 target layer splits. Prefer `--target-split-fast-rollback`; adds checkpoint VRAM (~1.65 GiB for the measured Qwen3.6-27B q=16 split). |
| `LUCE_STALL_TOOL_PREFIX` | unset | OPT-IN: recover a stalled tool call by injecting the prepared tool prefix when generation stops after an action suffix. |
| `LUCE_DS4_SPEC` / `LUCE_DS4_DRAFT` / `LUCE_DS4_DRAFT_BACKEND` / `LUCE_DS4_DRAFT_GPU` | unset | OPT-IN: enable DeepSeek4 DSpark, select its draft GGUF, and optionally select the local drafter backend/device. See `DS4.md`. |
| `LUCE_DS4_SPEC_SAMPLING` | 1 | KILL SWITCH (burn-in): =0 decodes DeepSeek4 requests that sample (temperature > 0 or penalties) on the AR path. By default they keep DSpark with speculative sampling: greedy drafts kept with the target sampler's probability, so every token follows the request's sampler distribution. |
| `LUCE_DS4_SPEC_HOOK` | 1 | KILL SWITCH (burn-in): =0 routes DeepSeek4 requests with a thinking budget through AR. By default DSpark applies the budget hook inside speculative steps, emitting the same tokens as the AR rule. |
| `LUCE_DS4_CUDA_LAYERS` | auto | Override the DeepSeek4 heterogeneous layer-split heuristic. See `DS4.md`. |
| `LUCE_ROCMFP2_ROW4` | 1 on gfx1151 for q>2; legacy two-row kernel elsewhere | BURN-IN KILL SWITCH: =0 restores two-row-per-wave ROCmFP2 verification kernels. |
| `LUCE_MIX_DEDUP` | 1 on gfx1151 | KILL SWITCH (burn-in): =0 returns ROCmFP2/FP3 MIX verify matvecs (small DSpark verify batches on gfx1151) to the per-route kernel. By default the workgroup of an expert's first route serves every route to it, decoding each weight block once; output is bit-identical. Follows the row4 (FP2) and row3 (FP3) opt-outs. |
| `LUCE_CUDA_MMVQ_Q8_RDNA4` | 1 on RDNA4 | KILL SWITCH (burn-in): =0 returns one-column Q8_0 matvecs on RDNA4 (and batch-invariant ones up to eight columns) to the generic eight-wave MMVQ kernel. The default kernel packs rows per wave but keeps the reference accumulation order, so output is bit-identical. |
| `LUCE_NO_RDNA4_Q4_MMQ` | unset | KILL SWITCH (burn-in, remove-by: 2027-02-01): set to any non-empty value (other than `0`) to disable the RDNA4 multi-column Q4_K MMQ preference in `ggml_cuda_mul_mat_prefers_mmq`, falling back to MMVQ. |
| `LUCE_CUDA_MMVQ_RDNA4_MOE` | 1 on RDNA4 | KILL SWITCH (burn-in): =0 returns MUL_MAT_ID with short expert rows (fewer quant blocks than the eight-wave launch reads per K step, e.g. qwen4exp's experts) to the eight-wave single-column launch. By default they run on the one-wave MoE kernel at every width, decode included, so verify batches reproduce decode bit for bit; its sum order differs from the eight-wave launch. |
| `LUCE_CUDA_MMVQ_MOE_FP2_PREFETCH` | 1 on gfx1151 | KILL SWITCH (burn-in): =0 returns ROCmFP2 MoE matvecs on gfx1151 to the loop without next-block prefetch; =1 turns the prefetching loop on elsewhere. Same accumulation order, bit-identical. |
| `LUCE_MIX_DEDUP_MIN` | 3 | Smallest verify batch (tokens) that takes the dedup kernel; a whole number >= 1, anything else keeps the default. |
| `LUCE_MULTI_MODEL_GRAPHS` | unset | =1 keeps GPU graph capture on when one process serves several model blocks (`--load-balancing`). By default the server sets `GGML_CUDA_DISABLE_GRAPHS=1` there, because concurrent captures from different model workers invalidate each other. |
| `LUCE_PC_DEEP_FIRST_MIN` | 4096 | KILL SWITCH (burn-in): tail length, in tokens past a short system/tools head, at which a tool request's first turn is snapshotted whole instead of at the head, so the first follow-up only prefills the new turn. =0 keeps the head pin. Not applied when a forced pin is still ahead of the restored prefix or the whole prompt cannot fit the resident budget. |
| `LUCE_PC_DEEP_FIRST_MAX_HEAD` | 2048 | Longest system/tools head (tokens) that gives up its own pin for the whole-prompt snapshot above; longer heads keep the head pin. |
| `LUCE_PC_MIN_CAPTURE_TOKENS` | 512 (0 in embedded `HttpServer` unless configured) | Minimum captured prefix length (tokens) required before an unforced inline prefix snapshot is captured. `0` disables the floor; explicit forced pins bypass it. |
| `LUCE_KVFLASH_PREFILL_RESELECT` | 5 with `--kvflash` on qwen35, else 0 | Recall mode of the KVFlash pool. `0` off (recency pool only); `5` reselects by the PFlash v3 drafter scorer (requires `--prefill-drafter` and PFlash v3 assets). Standalone modes 1–4 are retired. Disabled by `--kvflash-policy lru` or tensor parallelism. |
| `LUCE_KVFLASH_RECALL_BLOCKS` | 6 with `--kvflash` on qwen35, else 0 | Recall budget in 10-chunk blocks (10 x N chunks) kept beside the newest chunks; `LUCE_KVFLASH_SELECT_UNIT` sets the size of each picked unit (default unit 2). A pool too small for the preamble pins, recall, and turn runs as a recency pool (logged). |
| `LUCE_KVFLASH_SELECT_UNIT` | 2 with `--kvflash` on qwen35, else 10 | Chunks per recall unit; total recall budget stays 10 x `LUCE_KVFLASH_RECALL_BLOCKS` chunks. |
| `LUCE_KVFLASH_PREAMBLE_ROWS` | 2048 with `--kvflash` on qwen35, else 0 | Pool rows (rounded up to a chunk) reserved inside `--kvflash N` for the pinned system+user[0] preamble, bounded dynamically to the actual preamble size. `0` turns the pin off. |
| `LUCE_KVFLASH_THINK_REWIND` | 64 under the qwen35 recall profile (0 otherwise; applies only with >1 slot) | Mode 5 Think-then-Rewind-to-R: number of buffered `<think>` queries captured before verifying residency with fused paged GPU exact attention mass over `prompt_tail + <think>` queries (e.g. `64`; `0` off). On trigger, restores the bit-exact snapshot at `R`, applies the Mode 5 union exact-mass plan, and re-prefills `[R..prompt_end)`. Requires `LUCE_KVFLASH_PREFILL_RESELECT=5`. |
| `LUCE_KVFLASH_MAX_HOST_MB` | `min(avail*3/4, 64 GiB)` | Hard cap (MiB) on the concurrent KVFlash host-RAM archive and CoW prefix snapshots (`KvSlotResidency::Config::max_host_bytes`). |

## Full inventory (generated)

`grep -rE 'getenv\("[A-Z0-9_]+"\)' server/src` - regenerate when adding or removing variables. Also include backend variables and helper-based reads (such as `ds4_env_flag_enabled`) under `server/deps/llama.cpp/ggml/src`.

- `LUCE_CHUNKED` - qwen35_target_graph.cpp
- `LUCE_DRAFT_FP16` - draft_safetensors_loader.cpp
- `LUCE_DRAFT_SWA` - server_main.cpp
- `LUCE_KVFLASH_MAX_HOST_MB` - qwen35/batching/qwen35_batch_engine.cpp
- `LUCE_KVFLASH_PREAMBLE_ROWS` - kvflash_prefill_reselect.h
- `LUCE_KVFLASH_PREFILL_RESELECT` - qwen35_backend.cpp
- `LUCE_KVFLASH_RECALL_BLOCKS` - qwen35_backend.cpp
- `LUCE_KVFLASH_SELECT_UNIT` - qwen35_backend.cpp
- `LUCE_KVFLASH_THINK_REWIND` - qwen35_backend.cpp, qwen35/batching/qwen35_batch_engine.cpp
- `LUCE_KV_F16` - kv_quant.cpp
- `LUCE_KV_K` - kv_quant.cpp, laguna_backend.cpp
- `LUCE_KV_Q4` - kv_quant.cpp
- `LUCE_KV_TQ3` - kv_quant.cpp, qwen3_drafter.cpp
- `LUCE_KV_V` - kv_quant.cpp, laguna_backend.cpp
- `LUCE_PAGED_WMMA` - paged-attn.cu, paged-attn-rdna-wmma.cuh (ggml-cuda) (default on: paged attention layers run the RDNA WMMA kernel for D=128/256, F16/Q8_0/Q4_0, ragged/tree/SWA ring; =0 returns them to V_DOT2)
- `LUCE_RDNA4_Q4K_BLAS_MIN_N` - ggml-cuda/mmq.cu (default 1024: RDNA4 dense Q4_K batch size threshold to route via dequant + hipBLAS FP16 instead of MMQ; 0 disables)
- `LUCE_MMB_RDNA4` - ggml-cuda/mmb.cu (default 0: =1 opts RDNA4 into general MMB quantized dense prefill)
- `LUCE_MMB_DENSE_GLU` - ggml-cuda/mmb.cu (default 1: =0 disables fused MMB dense SwiGLU prefill kernel)
- `LUCE_DS4_LATE_CONTEXT_BEGIN` - deepseek4/deepseek4_backend.cpp (hybrid prefill position where chunks shrink to 1K; default 32768)
- `LUCE_DS4_LONG_CONTEXT_CHUNK` - deepseek4/deepseek4_backend.cpp (hybrid prefill chunk cap for prompts ending above 4K; default 2048 on R9700 + Strix Halo, 1024 elsewhere)
- `LUCE_DS41_DECODER_BOUNDED_REPLAY` - deepseek4/deepseek4_backend.cpp (=1: the V4.1 decoder SWA bounded replay: prompt rows before the last n_swa run only the layers up to the last KV source; approximate by design, the model is trained for it; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_DRAFT_SWAP` - deepseek4/deepseek4_backend.cpp (=1: a prefill longer than 10K tokens moves the DSpark weights to pinned host memory and uses the larger chunk; opt-in, no profile sets it. A later request that restores a snapshot of such a prompt and prefills less than 10K tokens runs smaller chunks, so its answer can differ from the full prefill's; with the per-chunk pipeline bands it no longer speeds up prefill on an R9700 + Ryzen AI Max+ PRO 495)
- `LUCE_DS4_HYBRID_F16_VERIFY_KV` - deepseek4/deepseek4_backend.cpp (=1: two-GPU serving keeps verify K/V in F16, like `--ds4-fused-verify-f16-kv` on one GPU; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_ENGRAM_DEVICE` - deepseek4/deepseek4_graph.cpp (=1: layer-major prefill applies Engram on the device residual; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_EXPLICIT_SPLIT` - deepseek4/deepseek4_graph.cpp, deepseek4_fused_verify.inc (=1: V4.1 explicit verify lanes run the split-KV flash schedule on the F16 cache; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_MASK_F16_ONCE` - deepseek4/deepseek4_fused_verify.inc (=1: one F16 copy of the verify mask per step; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_F16_KV_LANES` - deepseek4/deepseek4_graph.cpp (=1: single-token verify lanes keep F16 K/V too, paged lanes excepted, which read their gathered rows; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_FUSE_ROUTER` - deepseek4/deepseek4_graph.cpp (=1: fused, bit-exact router select and weights ops for decode and verify; set by `--profile ds41-r9700-gorgon` and `ds41-gorgon`)
- `LUCE_DS4_FUSE_COLLAPSE` - deepseek4/deepseek4_graph.cpp (=1: fused, bit-exact HC collapse op; set by `--profile ds41-r9700-gorgon` and `ds41-gorgon`)
- `LUCE_DS4_DEVICE_TOPK` - deepseek4/deepseek4_graph.cpp (=1: hybrid prefill takes each token's top route candidates from the device; the host orders them exactly as before; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_PREFILL_ARENA_CHUNK_MB` - deepseek4/deepseek4_graph.cpp (chunk size of the shared prefill arena; 0 = one chunk that only grows; set to 0 by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL` - deepseek4/deepseek4_graph.cpp, deepseek4_backend.cpp (=1: layer-major prefill keeps the residual on the primary GPU, and a pass whose rows do not fit beside 1.5 GiB of free memory runs its leading bands that do, leaving the rest to the next pass; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_PREFILL_PIPELINE` - deepseek4/deepseek4_graph.cpp (N > 0: layer-major prefill runs each chunk as max(N, 2) parts and overlaps one part's cold-owner FFN with the next part's attention; set to 2 by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_SPLIT_DEVICE_JOIN` - moe_hybrid_ffn_eval.cpp (=1: both owners' prefill partials join on the device; set by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_GROUPED_HYBRID_PREFILL` - moe_hybrid_ffn_eval.cpp (1 = cold owner's ROCmFP2-down stacks, 2 = both owners', through the grouped MUL_MAT_ID prefill; set to 2 by `--profile ds41-r9700-gorgon` and `luceds41-128g`. Note: when the outer expert-major prefill path is entered for a GPU owner with `n_tokens >= 32` and `LUCE_MOE_GROUPED_MMID_PREFILL != 0`, `GGML_TYPE_LUCE_LUTVQ` stacks take grouped `MUL_MAT_ID` + fused combine on both owners independent of this ROCmFP2 selector)
- `LUCE_MOE_SIDE_COPY` - moe_hybrid_ffn_eval.cpp (=1: another device's owner input crosses on the producer's side stream, so the producer keeps computing; set by `--profile ds41-r9700-gorgon`)
- `LUCE_ROCMFP2_WMMA_PREFILL` - mix-wmma-moe.cu (ggml-cuda) (=1: plain ROCmFP2 prefill batches on gfx1151 take the WMMA routed-expert GEMM; set by `--profile ds41-r9700-gorgon` and `ds41-gorgon`)
- `GGML_CUDA_MLA_SPLIT_KV_COUNT` - fattn.cu (ggml-cuda) (4, 8 or 16 split-KV segments for the D=512 indexed decode kernel; default 4; set to 8 by `--profile ds41-r9700-gorgon`)
- `LUCE_DS4_LANE_BATCH` - deepseek4/deepseek4_graph.cpp (=1: the single-token lanes of a tokenwise verify layer attend in one split-KV flash op instead of one op chain per lane; off unless set; set by `--profile ds41-r9700-gorgon` and cluster mode)
- `LUCE_DS4_SCHED_DEDICATED_COPIES` - deepseek4/deepseek4_fused_verify.inc (=1: the verifier's split inputs own their storage, a few MiB, so the host never waits for a device to drain before queueing the next split; off unless set; set by `--profile ds41-r9700-gorgon` and cluster mode)
- `LUCE_DS4_HC_BOUNDARY_SPLIT` - ds4-hc.cu (ggml-cuda) (=1: the HC mix runs over several blocks per token while they all fit resident at once, else one block per token; off unless set; set by `--profile ds41-r9700-gorgon` and cluster mode)
- `GGML_CUDA_PEER_COPY_KERNEL` - ggml-cuda.cu (ggml-cuda) (=1: the peer copies of one handoff leave as one kernel on the producer stream instead of a runtime blit per tensor; unset: on for qwen4exp graphs, off for the others; =0: off for every model; set by `--profile ds41-r9700-gorgon` and cluster mode)
- `LUCE_PREFILL_UBATCH` - qwen35/prefill_helpers.h
- `LUCE_QWEN35_MASK_FULL_WIDTH` - qwen35/prefill_helpers.h
- `LUCE_ADAPTIVE_K_DENSE` - mmid_adaptive_k.h
- `LUCE_ADAPTIVE_K_TAU` - mmid_adaptive_k.h
- `LUCE_ADAPTIVE_SPEC_WIDTH` - adaptive_spec_width.h, qwen35_batch_engine.cpp
- `LUCE_ADAPTIVE_WIDTH_MIN` - adaptive_verify_width.h
- `LUCE_ADAPTIVE_WIDTH_THETA` - adaptive_verify_width.h
- `LUCE_ARGS` - scripts/entrypoint.sh (extra `luce_server` flags, split on whitespace)
- `LUCE_COLD_THREADS` - moe_expert_compute_cpu.cpp
- `LUCE_CUDA_BACKEND_PATH` - dynamic_backend.cpp
- `LUCE_CUDA_MMVF_NARROW_F16` - ggml-cuda/mmvf.cu
- `LUCE_MIX_WMMA_PREFILL` - ggml-cuda/mix-wmma-moe.cu
- `LUCE_MIX_WMMA_MIN_TOKENS` - ggml-cuda/mix-wmma-moe.cu
- `LUCE_MIX_WMMA_BN` - ggml-cuda/mix-wmma-moe.cu
- `LUCE_MIX_WMMA_GLU` - ggml-cuda/ggml-cuda.cu
- `LUCE_LUTVQ_WMMA_PREFILL` - ggml-cuda/lutvq.cu
- `LUCE_DS4_PAGED_ASYNC_ENGRAM` - deepseek4/deepseek4_graph.cpp
- `LUCE_DS4_PAGED_WIDE_INVARIANT` - deepseek4/deepseek4_graph.cpp
- `LUCE_HIP_UMA_NO_RAM_CHECK` - ggml-cuda/ggml-cuda.cu (KILL SWITCH: set to any value to skip the RAM check of managed buffers on integrated GPUs and the RAM bound of their free memory)
- `LUCE_HC_BOUNDARY` - qwen4exp/qwen4exp_graph.cpp (fused `GGML_OP_HC_BOUNDARY` single-GPU decode/verify; default on for `gfx1151` and `gfx1201`, `=0` off, `=1` force on CUDA/HIP)
- `LUCE_CUDA_MMVQ_FP4_X4` - deepseek4_backend.cpp, mmvq.cu
- `LUCE_CUDA_MMVQ_MOE_ALIGN_SHARED_IDS` - moe_hybrid_ffn_eval.cpp
- `LUCE_CUDA_MMVQ_MOE_FP3_PACKED24` - deepseek4_backend.cpp, mmvq.cu
- `LUCE_CUDA_MMVQ_MOE_KERNEL` - moe_hybrid_ffn_eval.cpp
- `LUCE_CUDA_MMVQ_MOE_ROWS_PER_BLOCK` - mmvq.cu
- `LUCE_CUDA_MMVQ_RDNA4_MOE` - mmvq.cu
- `LUCE_DISABLE_DRAFT_ATTN` - draft_graph.cpp
- `LUCE_DISABLE_DRAFT_ATTN_GATE` - draft_graph.cpp
- `LUCE_DISABLE_DRAFT_AUX_NORMS` - draft_graph.cpp
- `LUCE_DISABLE_DRAFT_FFN` - draft_graph.cpp
- `LUCE_DISABLE_DRAFT_SWA` - dflash_draft_kv.cpp, draft_graph.cpp
- `LUCE_DOMINO_ZERO_START` - domino_head.cpp
- `LUCE_DRAFT_IPC_SHARED_BYTES` - dflash_draft_ipc.cpp
- `LUCE_DRAFT_IPC_TRANSPORT` - dflash_draft_ipc.cpp
- `LUCE_DRAFT_KV` - laguna_backend.cpp, qwen35_backend.cpp
- `LUCE_DRAFT_PERSIST` - laguna_backend.cpp
- `LUCE_DROP_COLD` - qwen35moe_backend.cpp, qwen35moe_pipelined_decode.cpp
- `LUCE_DS4_ADAPTIVE_WIDTH` - deepseek4_dspark_spec.cpp
- `LUCE_DS4_CONFIDENCE_WIDTH` - deepseek4_dspark_spec.cpp (KILL SWITCH: =0 falls back from the drafter confidence head to the learned-acceptance width policy)
- `LUCE_DS4_DRAFT_CONTEXT_KV_CACHE` - deepseek4_dspark_spec.cpp (gfx1151 DSpark default =1: pinned drafter context window; =0 restores pageable copies)
- `LUCE_DS4_FUSED_HYBRID_DECODE` - deepseek4_graph.cpp
- `LUCE_DS4_GPU_ARGMAX_VERIFY` - deepseek4_dspark_spec.cpp, deepseek4_fused_verify.inc (gfx1151 DSpark default =1: on-device argmax of verifier logits; =0 copies the logits back)
- `LUCE_DS4_HYBRID_PREFILL_EAGER` - deepseek4_graph.cpp, moe_hybrid_ffn_eval.cpp
- `LUCE_DS4_HYBRID_PREFILL_GPU_HC` - deepseek4_graph.cpp
- `LUCE_DS4_Q5_VERIFY` - deepseek4_backend.cpp, deepseek4_dspark_spec.cpp, deepseek4_fused_verify.inc, deepseek4_graph.cpp (gfx1151 DSpark default =1: five-row fused verifier and the 24-slot cache; =0 restores the q<=4 verifier)
- `LUCE_DS4_PINNED_ROLLBACK` - deepseek4_dspark_spec.cpp (gfx1151 DSpark default =1: pinned host rollback state; =0 restores pageable copies)
- `LUCE_DS4_DEVICE_ROLLBACK` - deepseek4/deepseek4_dspark_spec.cpp
- `LUCE_DS4_ASYNC_ROLLBACK` - deepseek4_dspark_spec.cpp (=1: stream-ordered per-row rollback copies when device staging is off)
- `LUCE_DS4_COMP_PAD_STRIDE` - deepseek4_graph.cpp
- `LUCE_DS4_CROSS_VENDOR_OWNER_SUMS` - deepseek4_fused_verify.inc
- `LUCE_DS4_CUDA_LAYERS` - deepseek4_layer_split_adapter.cpp
- `LUCE_DS4_DECODE_ATTN_CACHE_MB` - deepseek4_graph.cpp
- `LUCE_DS4_DENSE_TP_MASK` - deepseek4_loader.cpp
- `LUCE_DS4_DENSE_TP_STRIX_FRACTION` - deepseek4_loader.cpp
- `LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL` - deepseek4_backend.cpp, deepseek4_graph.cpp (gfx1151 sparse-prefill default; KILL SWITCH: =0 restores the explicit causal mask)
- `LUCE_DS4_DISABLE_BOUNDARY_CHECKPOINT` - deepseek4_dspark_spec.cpp (KILL SWITCH: =1 replays a two-boundary q5 rejection from a full snapshot instead of the boundary checkpoint)
- `LUCE_DS4_DISABLE_GROUPED_OUTPUT_PROJECTION` - deepseek4_graph.cpp
- `LUCE_DS4_DIRECT_INDEXER_TOPK` - deepseek4_graph.cpp
- `LUCE_DS4_DRAFT` - deepseek4_backend.cpp
- `LUCE_DS4_DRAFT_BACKEND` - deepseek4_backend.cpp
- `LUCE_DS4_DRAFT_GPU` - deepseek4_backend.cpp
- `LUCE_DS4_DSPARK_DEBUG` - deepseek4_graph.cpp
- `LUCE_DS4_FUSED_VERIFY` - deepseek4_dspark_spec.cpp, deepseek4_loader.cpp
- `LUCE_DS4_HOTNESS_CSV` - deepseek4_backend.cpp
- `LUCE_DS4_INCREMENTAL_VERIFY_MASK` - deepseek4_fused_verify.inc
- `LUCE_DS4_INCREMENTAL_VERIFY_MASK_MIN_BYTES` - deepseek4_fused_verify.inc
- `LUCE_DS4_INDEXER_F16_Q` - deepseek4_backend.cpp, deepseek4_graph.cpp (gfx1151 sparse-prefill default; KILL SWITCH: =0 restores F32 indexer queries)
- `LUCE_DS4_MIX_MMQ_PREFILL` - deepseek4_backend.cpp, ggml-cuda/mmq.cu
- `LUCE_DS4_MOE_TP` - deepseek4_backend.cpp
- `LUCE_DS4_MOE_TP_BACKEND` - deepseek4_backend.cpp
- `LUCE_DS4_MOE_TP_CONCENTRATE_COLD` - deepseek4_backend.cpp
- `LUCE_DS4_MOE_TP_GPU` - deepseek4_backend.cpp
- `LUCE_DS4_MOE_TP_INPROC` - deepseek4_backend.cpp
- `LUCE_DS4_MOE_TP_PEER_HOT` - deepseek4_backend.cpp
- `LUCE_DS4_PREFILL_F16_KV_ALL` - deepseek4_backend.cpp, deepseek4_graph.cpp (gfx1151 sparse-prefill default; KILL SWITCH: =0 restores F32 selected-KV transport)
- `LUCE_DS4_ROUTING_STATS_OUT` - deepseek4_backend.cpp
- `LUCE_DS4_ROCTX` - deepseek4_roctx.cpp
- `LUCE_DS4_TOKEN_TRACE` - deepseek4_dspark_spec.cpp (DIAGNOSTIC: per-token speculative trace on stderr)
- `LUCE_DS4_TP_COARSE_OWNER` - moe_hybrid_ffn_eval.cpp
- `LUCE_DS4_TP_DEVICE_JOIN` - moe_hybrid_ffn_eval.cpp
- `LUCE_DS4_TP_DEVICE_JOIN_SPLIT` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_FUSED_HC_JOIN` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_MAIN_ROUTE_WEIGHTS` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_MASKED_ROUTES` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_NATIVE_ROUTE_WIDTH` - deepseek4_fused_verify.inc (=1: steps of more than one row keep the six routed experts in one owner graph; verify lanes and paged steps always do)
- `LUCE_DS4_TP_ROUTE_PREFORK` - moe_hybrid_ffn_eval.cpp
- `LUCE_DS4_VERIFY_BUILD_TIMING` - deepseek4_fused_verify.inc (DIAGNOSTIC: fused-verify graph build timing)
- `LUCE_DSPARK_NO_CHAIN_GRAPH_CACHE` - dspark_head.cpp (KILL SWITCH: =1 rebuilds the DSpark Markov chain graph on every call)
- `LUCE_MMID_GROUPED` - deepseek4_backend.cpp, mmvq.cu
- `LUCE_MMID_GROUPED_DEVICE` - mmvq.cu
- `LUCE_MMID_GROUPED_TYPES` - deepseek4_backend.cpp, mmvq.cu
- `LUCE_MOE_TP_DYNAMIC_MAIN_SLOTS_X4` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_TP_DYNAMIC_ROUTE_BALANCE` - moe_hybrid_ffn_eval.cpp
- `LUCE_Q4_INDEXER_RECALL` - qwen4exp_backend.cpp
- `LUCE_Q4_RECALL_QUERIES` - qwen4exp_backend.cpp
- `LUCE_Q4_RECALL_TAIL` - qwen4exp_backend.cpp
- `LUCE_Q4_SNAPSHOT_DEVICE` - qwen4exp_backend.cpp
- `LUCE_QWEN35_ROCTX` - qwen35_roctx.cpp
- `LUCE_QWEN4EXP_LOOKUP` - qwen4exp_backend.cpp
- `LUCE_DS4_SEQ_VERIFY` - deepseek4_dspark_spec.cpp
- `LUCE_ROCMFP2_ROW4` - rocmfp2_mix.cu
- `LUCE_MIX_DEDUP` - rocmfp2_mix.cu, rocmfp3_mix.cu
- `LUCE_MIX_DEDUP_MIN` - rocmfp2_mix.cu, rocmfp3_mix.cu
- `LUCE_DS4_SPEC` - deepseek4_backend.cpp
- `LUCE_DS4_SPEC_REFERENCE_EXACT` - deepseek4_dspark_spec.cpp
- `LUCE_DS4_SPEC_Q` - deepseek4_dspark_spec.cpp
- `LUCE_DS4_SPEC_SAMPLING` - deepseek4_backend.cpp
- `LUCE_DS4_SPEC_HOOK` - deepseek4_backend.cpp
- `LUCE_DS4_SPARSE_DECODE_FLASH` - deepseek4_fused_verify.inc, deepseek4_graph.cpp
- `LUCE_DS4_TIMING` - deepseek4_backend.cpp, deepseek4_target_shard_ipc_daemon.cpp
- `LUCE_DS4_TP_CAPTURE_CACHE_SLOTS` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_FUSED_CACHE_SLOTS` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_SCHEDULE_BRANCHES` - deepseek4_fused_verify.inc
- `LUCE_DS4_TP_TARGETED_JOIN_SPLIT` - moe_hybrid_ffn_eval.cpp
- `LUCE_DS4_VERIFY_FORCE_GRAPH_REPLAY` - deepseek4_fused_verify.inc
- `LUCE_DS4_TOPK` - deepseek4_graph.cpp
- `LUCE_DYN_CONV_FUSED` - draft_graph.cpp (=0 expands the DFlash2 dynamic convs instead of the fused kernel)
- `LUCE_EXPERT_BUDGET_MB` - deepseek4_backend.cpp, laguna_backend.cpp, qwen35moe_backend.cpp, qwen4exp_backend.cpp (expert_budget_bytes_from_env)
- `LUCE_EXPERT_BUDGET_PCT` - laguna_backend.cpp
- `LUCE_FAST_ROLLBACK_THRESHOLD` - chain_rollback_policy.h
- `LUCE_FEAT_RING_CAP` - dflash_feature_ring.h
- `LUCE_FEATURE_DTYPE` - dflash_feature_ring.cpp
- `LUCE_KV_ROTATE` - qwen35_target_graph.cpp (set to 1 to force FWHT K rotation on; off by default for f16/q8_0 caches, on for narrower types)
- `LUCE_GEMMA4_LAYER_SPLIT_UBATCH` - gemma4_layer_split_adapter.cpp
- `LUCE_GEMMA4_NO_KVPAD` - gemma4_graph.cpp
- `LUCE_GPU_ARGMAX` - sampler.cpp (gpu_argmax_enabled)
- `LUCE_GPU_DRAFT_TOPK` - qwen35_dflash_target.cpp
- `LUCE_GPU_SAMPLE` - geometric_sampler_cuda.cu
- `LUCE_GPU_VERIFY_ARGMAX` - qwen35_dflash_target.cpp
- `LUCE_HIP_BACKEND_PATH` - dynamic_backend.cpp
- `LUCE_IGNORE_EOS` - laguna_backend.cpp
- `LUCE_KVFLASH` - gemma4_backend.cpp, gemma4_layer_split_adapter.cpp, kvflash_pager.h, laguna_backend.cpp, laguna_layer_split_adapter.cpp, qwen35_backend.cpp, qwen35_layer_split_adapter.cpp, qwen4exp_backend.cpp, server_main.cpp
- `LUCE_KVFLASH_DEBUG_RESIDENT` - qwen35_backend.cpp
- `LUCE_KVFLASH_DRAFTER` - kvflash_pager.h
- `LUCE_KVFLASH_MAX_POOL` - kvflash_pager.h
- `LUCE_KVFLASH_POLICY` - kvflash_pager.h
- `LUCE_KVFLASH_RESTORE_CONSUME` - prefill_helpers.h
- `LUCE_KVFLASH_SESSION` - prefill_helpers.h
- `LUCE_KVFLASH_STATE_LADDER_MIB` - qwen35_backend.cpp
- `LUCE_KVFLASH_TAU` - gemma4_backend.cpp, gemma4_layer_split_adapter.cpp, laguna_backend.cpp, laguna_layer_split_adapter.cpp, qwen35_layer_split_adapter.cpp
- `LUCE_LAGUNA_AUTO_HEAD_MAJOR` - laguna_backend.cpp
- `LUCE_LAGUNA_CACHE_SLOTS` - laguna_backend.cpp
- `LUCE_LAGUNA_DRAFT_PAD` - laguna_backend.cpp
- `LUCE_LAGUNA_DSPARK` - laguna_backend.cpp
- `LUCE_LAGUNA_DSPARK_CONFIDENCE_THRESHOLD` - laguna_backend.cpp
- `LUCE_LAGUNA_DSPARK_TREE` - laguna_backend.cpp
- `LUCE_LAGUNA_EXPERT_CACHE` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_TP_TARGETED_JOIN_SPLIT` - moe_hybrid_ffn_eval.cpp
- `LUCE_LAGUNA_FUSED_DOMINO` - laguna_backend.cpp
- `LUCE_LAGUNA_FUSED_DSPARK` - laguna_backend.cpp
- `LUCE_LAGUNA_FUSED_QK` - laguna_target_loader.cpp
- `LUCE_LAGUNA_FUSE_FFN` - laguna_backend.cpp
- `LUCE_LAGUNA_GPU_ARGMAX` - laguna_backend.cpp
- `LUCE_LAGUNA_GPU_REMAP` - moe_hybrid_ffn_eval.cpp
- `LUCE_LAGUNA_HOTNESS` - laguna_backend.cpp
- `LUCE_LAGUNA_KV_HEAD_MAJOR` - laguna_backend.cpp, laguna_target_graph.cpp
- `LUCE_LAGUNA_LAYER_SPLIT_UBATCH` - laguna_layer_split_adapter.cpp
- `LUCE_LAGUNA_MOE_FUSED_COMBINE` - laguna_target_graph.cpp
- `LUCE_LAGUNA_MOE_STUB` - laguna_target_graph.cpp
- `LUCE_LAGUNA_NEXT_PLACEMENT_OUT` - laguna_backend.cpp
- `LUCE_LAGUNA_NO_KVPAD` - laguna_dflash_target.cpp, laguna_target_graph.cpp
- `LUCE_LAGUNA_NO_SINGLE_GRAPH` - laguna_backend.cpp
- `LUCE_LAGUNA_PAD_CPY` - laguna_dflash_target.cpp, laguna_target_graph.cpp
- `LUCE_LAGUNA_PERSIST_VERIFY` - laguna_target_graph.cpp
- `LUCE_LAGUNA_PREGATE_MAX` - laguna_backend.cpp
- `LUCE_LAGUNA_PREGATE_TRACE` - laguna_backend.cpp
- `LUCE_LAGUNA_PROFILE` - laguna_backend.cpp
- `LUCE_LAGUNA_SWAP_MAX` - laguna_backend.cpp
- `LUCE_LAGUNA_SWAP_MIN_GAIN` - laguna_backend.cpp
- `LUCE_LAGUNA_SWA_RING` - laguna_backend.cpp
- `LUCE_LAGUNA_TELEMETRY` - laguna_backend.cpp
- `LUCE_LAGUNA_VERIFY_WIDTH` - laguna_backend.cpp
- `LUCE_LAGUNA_VERIFY_WIDTH_MAX` - laguna_backend.cpp
- `LUCE_MAX_CONTEXT` - laguna_backend.cpp, qwen35moe_backend.cpp
- `LUCE_MMID_TELEMETRY` - ggml-cuda.cu, mmvq.cu
- `LUCE_MMQ_FULL_BATCH_MIN` - moe_hybrid_ffn_eval.cpp
- `LUCE_MMQ_SUB_BATCH` - moe_hybrid_ffn_eval.cpp
- `LUCE_MMVF_MAX_NCOLS_F16` - ggml-cuda/mmvf.cu
- `LUCE_MODEL_CARDS_DIR` - model_card.cpp
- `LUCE_MOE_COLD_BACKEND` - deepseek4_loader.cpp
- `LUCE_MOE_COMBINE_VEC4` - ggml-cuda/moe-fused.cu
- `LUCE_MOE_COMPACT_MATERIALIZED` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_DUPLICATE_HOT_ON_COLD` - moe_hybrid_storage.cpp
- `LUCE_MOE_EXPERT_COMPUTE_DAEMON_TOKEN_LOOP` - moe_expert_compute_ipc.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_BATCH_CAPACITY` - moe_expert_compute_ipc.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_BIN` - moe_expert_compute.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_DTYPE` - moe_expert_compute_ipc.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_GPU` - deepseek4_backend.cpp, moe_expert_compute.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_MODE` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_PROFILE` - moe_expert_compute_ipc.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_REQUIRED` - moe_expert_compute.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_SHARED_BYTES` - moe_expert_compute_ipc.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_TRANSPORT` - moe_expert_compute_ipc.cpp
- `LUCE_MOE_EXPERT_COMPUTE_IPC_WORK_DIR` - moe_expert_compute.cpp
- `LUCE_MOE_EXPERT_COMPUTE_THREADS` - moe_expert_compute_cpu.cpp
- `LUCE_MOE_EXPERT_MAJOR_GPU_REDUCE` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_EXPERT_MAJOR_PREFILL` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_FIXED_SLOT_GRAPHS` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_FIXED_SLOT_MAX` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_FULL_COLD_PARALLEL` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_FUSED_COMBINE` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_PREFILL_DEVICE_INPUT` - deepseek4_graph.cpp
- `LUCE_MOE_PREFILL_HOT_SUB_BATCH` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_PREFILL_MASKED_COLD` - moe_hybrid_ffn_eval.cpp
- `LUCE_MOE_PREFILL_PERSISTENT_OWNER_ALLOC` - deepseek4_graph.cpp
- `LUCE_MOE_TP_BACKEND` - deepseek4_backend.cpp
- `LUCE_MULTI_MODEL_GRAPHS` - server_main.cpp
- `LUCE_NO_MASK` - laguna_backend.cpp
- `LUCE_NO_MOE_ROUTER_FUSE` - qwen35moe_ffn.cpp
- `LUCE_NO_MOE_SWIGLU_FUSE` - qwen35moe_ffn.cpp
- `LUCE_NO_PREAD` - tensor_file_reader.cpp (KILL SWITCH: any non-empty value other than `0` makes loaders copy weights out of the mapping instead of reading the file on several threads; `=0` leaves the threaded reads on)
- `LUCE_PROF` - prof_env.h
- `LUCE_MMPROJ` - scripts/entrypoint.sh (maps to `--mmproj`)
- `LUCE_PREFILL_CACHE_SLOTS` - scripts/entrypoint.sh (maps to `--prefill-cache-slots`)
- `LUCE_PREFILL_POOL_TRIM_TOKENS` - prefill_helpers.h, qwen35_backend.cpp (KILL SWITCH: =0 turns off the legacy device-pool trims during long prefills; another value sets their interval)
- `LUCE_PREFILL_TIMING` - qwen35_backend.cpp (DEBUG: per-ubatch prefill build/alloc/compute timing)
- `LUCE_PREFIX_CACHE_SLOTS` - scripts/entrypoint.sh (maps to `--prefix-cache-slots`)
- `LUCE_PREFIX_CACHE_MAX_MIB` - scripts/entrypoint.sh (maps to `--prefix-cache-max-mib`)
- `LUCE_PROFILE` - scripts/entrypoint.sh (maps to `--profile`)
- `LUCE_QUEUE_LIMIT` - scripts/entrypoint.sh (maps to `--queue-limit`)
- `LUCE_QWEN35MOE_CACHE_SLOTS` - qwen35moe_backend.cpp
- `LUCE_QWEN35MOE_HOTNESS` - qwen35moe_backend.cpp
- `LUCE_QWEN35MOE_NEXT_PLACEMENT_OUT` - qwen35moe_backend.cpp
- `LUCE_QWEN35MOE_NO_KVPAD` - qwen35moe_pipelined_decode.cpp
- `LUCE_QWEN35MOE_NO_ROUTED` - qwen35moe_pipelined_decode.cpp
- `LUCE_QWEN35MOE_RUNTIME_STATS_OUT` - qwen35moe_backend.cpp
- `LUCE_QWEN35MOE_SWAP_MAX` - qwen35moe_backend.cpp
- `LUCE_QWEN35MOE_SWAP_MIN_GAIN` - qwen35moe_backend.cpp
- `LUCE_QWEN35MOE_TELEMETRY` - qwen35moe_backend.cpp
- `LUCE_QWEN35_NO_KVPAD` - graph_builders.cpp
- `LUCE_QWEN35_AR_BURST` - qwen35_backend.cpp (adaptive plain-decode burst length; default 40)
- `LUCE_QWEN35_DFLASH2_TREE` - qwen35_backend.cpp (=0 uses raw top-k tree scoring instead of the selector under --ddtree)
- `LUCE_QWEN35_DSPARK` - qwen35_backend.cpp (=0 disables the DSpark drafter head path)
- `LUCE_QWEN35_DSPARK_CONF_DEBUG` - qwen35_backend.cpp (DEBUG: print confidence-gate scores)
- `LUCE_QWEN35_DSPARK_CONFIDENCE_THRESHOLD` - qwen35_backend.cpp (adaptive block-length confidence gate)
- `LUCE_QWEN35_DSPARK_TREE` - qwen35_backend.cpp (DSpark tree drafting toggle)
- `LUCE_QWEN35_FUSED_DSPARK` - qwen35_backend.cpp (=0 keeps the DSpark heads off the fused graph)
- `LUCE_QWEN35_NO_FUSED_KERNELS` - qwen35_target_graph.cpp (KILL SWITCH: =1 rebuilds the pre-fusion decode graph)
- `LUCE_QWEN35_NO_STACK` - gguf_target_loader.cpp (KILL SWITCH: =1 disables zero-copy stacked weight aliases)
- `LUCE_QWEN35_SPEC_STEP_RATIO` - qwen35_backend.cpp (adaptive policy spec/plain step-time ratio override)
- `LUCE_ROCMFP3_WIDE_TWO_PASS` - rocmfp3_mix.cu
- `LUCE_ROCMFP3_ROW3` - rocmfp3_mix.cu (KILL SWITCH: =0 restores two-row tiles on gfx1151)
- `LUCE_SAMPLED_VERIFY` - sampled_verify.h, laguna_backend.cpp, qwen35_backend.cpp, qwen35_batch_engine.cpp (KILL SWITCH: =0 sends sampled qwen35 requests back to AR decode; =1 opts Laguna in)
- `LUCE_SHARE_DIR` - http_server.cpp
- `LUCE_SINGLE_CHAIN_CHECKPOINT_F32` - chain_rollback_policy.h
- `LUCE_SINGLE_CHAIN_ROLLBACK_DIAG` - chain_rollback_policy.h
- `LUCE_SPARK` - laguna_backend.cpp, qwen35moe_backend.cpp
- `LUCE_SPARK_VRAM_MB` - laguna_backend.cpp, qwen35moe_backend.cpp
- `LUCE_SPLIT_CAPTURE_SELFTEST` - qwen35_layer_split_dflash_target.cpp
- `LUCE_SPLIT_CHAIN_ROLLBACK_DIAG` - qwen35_layer_split_dflash_target.cpp, qwen35_target_graph.cpp
- `LUCE_SPLIT_FAST_ROLLBACK` - chain_rollback_policy.h
- `LUCE_STALL_TOOL_PREFIX` - http_server.cpp
- `LUCE_SV_DEBUG` - qwen35_backend.cpp
- `LUCE_TARGET_DEVICE` - server_main.cpp (default for `--target-device`)
- `LUCE_TARGET_SHARD_IPC_SHARED_BYTES` - target_shard_ipc.cpp
- `LUCE_TARGET_SHARD_IPC_TRANSPORT` - target_shard_ipc.cpp
- `LUCE_TOPK_PROFILE` - geometric_draft_topk_cuda.cu
- `LUCE_TOPK_SPLIT` - geometric_draft_topk_cuda.cu
- `LUCE_VERIFY_WIDTH` - qwen35moe_backend.cpp
- `FAST_ROLLBACK_DIAG` - qwen35_dflash_target.cpp
- `LUCE_FA256_MMA` - fattn.cu (ggml-cuda) (=0 restores the tile kernel for head-256 on RDNA4)
- `LUCE_FA256_WMMA` - fattn.cu (ggml-cuda) (=1 forces the rocWMMA kernel on every head-256 RDNA4 shape)
- `LUCE_FA256_WMMA_MAX_KV` - fattn.cu (ggml-cuda) (rocWMMA/raw-MMA crossover KV length in flag builds)
- `GGML_HIP_ROCWMMA_FATTN` - server/CMakeLists.txt (BUILD OPTION, not an env var: compiles the rocWMMA fattn kernel; required by `LUCE_FA256_WMMA` and the sub-32K head-256 prefill route)
- `GGML_CUDA_BATCH_PEER_COPIES` - ggml-cuda.cu (ggml-cuda), deepseek4_fused_verify.inc, moe_hybrid_ffn_eval.cpp
- `GGML_CUDA_DISABLE_COPY_BATCH` - ggml-cuda.cu (ggml-cuda)
- `GGML_CUDA_GRAPH_MAX_KEYS` - common.cuh (ggml-cuda)
- `GGML_CUDA_DISABLE_GRAPHS` - common.cuh (ggml-cuda), server_main.cpp (any value disables CUDA/HIP graph capture; the server sets it to 1 when one process serves more than one model block, see `LUCE_MULTI_MODEL_GRAPHS`)
- `GGML_CUDA_MLA_DENSE_HIGH_RATIO` - fattn.cu, deepseek4_backend.cpp, deepseek4_graph.cpp
- `GGML_CUDA_MLA_DENSE_WMMA` - fattn.cu, deepseek4_backend.cpp, deepseek4_graph.cpp
- `GGML_CUDA_MLA_NO_SPLIT_KV` - ds4-env.cuh (fattn.cu)
- `GGML_CUDA_MLA_SEGMENTED_KV` - deepseek4_graph.cpp
- `GGML_CUDA_MLA_SPARSE_VALUE_SKIP` - fattn.cu
- `GGML_CUDA_MLA_STREAM_WMMA` - fattn.cu, deepseek4_backend.cpp
- `GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS` - fattn.cu, deepseek4_backend.cpp
- `GGML_DS4_INDEXER_M32` - ds4-indexer.cu (KILL SWITCH: =0 disables the rocWMMA m32 indexer kernel on RDNA 3.5)
- `GGML_DS4_INDEXER_M32_CACHE_B` - ds4-indexer.cu, deepseek4_backend.cpp (gfx1151 default: cached B operand)
- `GGML_DS4_INDEXER_M32_PREFILL` - ds4-indexer.cu (DIAGNOSTIC: m32 prefill crossover override)
- `GGML_DS4_INDEXER_M32_DIRECT_B` - ds4-indexer.cu (DIAGNOSTIC: m32 direct-B crossover override)
- `GGML_CUDA_MMQ_MOE_ADAPTIVE_X` - ggml-cuda/mmq.cuh
- `GGML_CUDA_MMQ_MOE_PERSISTENT` - ggml-cuda/mmq.cuh
- `GGML_CUDA_MMQ_MOE_PERSISTENT_BLOCKS_PER_CU` - ggml-cuda/mmq.cuh
- `GGML_CUDA_MLA_STREAM_TOPK` - ggml-cuda/fattn.cu
- `GGML_DS4_FA_STREAM_TOPK` - ggml-cuda/fattn.cu (compatibility alias)
- `GGML_CUDA_MLA_STREAM_F32_STAGE` - ggml-cuda/fattn.cu
- `GGML_CUDA_PAGED_ATTN_FORCE_PARTITIONS` - ggml-cuda/paged-attn.cu (DIAGNOSTIC: force the paged-attention partition count on both routes)
- `GGML_CUDA_MLA_STREAM_FAST_EXP` - ggml-cuda/fattn.cu
- `GGML_CUDA_MLA_SPLIT_KV` - ds4-env.cuh (fattn.cu)
- `GGML_DS4_FA_NO_SPLIT_KV` - ds4-env.cuh (fattn.cu)
- `GGML_DS4_FA_SPLIT_KV` - ds4-env.cuh (fattn.cu)
- `GGML_DS4_TOPK_BLOCK_RADIX` - top-k.cu
- `HOME` - spark_corpus.cpp
- `LUCE_CUDA_I32_REPEAT` - ggml-cuda.cu (ggml-cuda)
- `LUCE_Q8_MEMO` - mmvq.cu (set to 0 to disable q8_1 activation memoisation; on by default)
- `LUCE_MMQ_BIG_PREFILL` - mmq.cu (=0 disables the RDNA4 128-wide MMQ tiles for large prefill batches)
- `LUCE_NO_RDNA4_Q4_MMQ` - ggml-cuda.cu (ggml-cuda) (KILL SWITCH, remove-by: 2027-02-01: disables the RDNA4 multi-column Q4_K MMQ preference in `ggml_cuda_mul_mat_prefers_mmq`, falling back to MMVQ)
- `LUCE_MMVQ_MAX_NCOLS` - deepseek4_backend.cpp
- `LUCE_PC_DEEP_FIRST_MAX_HEAD` - prefix_cache.cpp
- `LUCE_PC_DEEP_FIRST_MIN` - prefix_cache.cpp
- `LUCE_PC_MIN_CAPTURE_TOKENS` - http_server.cpp
- `LUCE_QK_FUSE_LAYERS` - laguna_target_graph.cpp
- `LUCE_QK_FUSE_MODE` - laguna_target_graph.cpp
- `TMPDIR` - backend_ipc.cpp, moe_expert_compute_ipc.cpp
