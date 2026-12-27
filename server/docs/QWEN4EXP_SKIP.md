# Confidence-based verifier skipping for Qwen4Exp MTP

**Experimental and off by default.** Direct acceptance can change any later
token, including whether the answer ends correctly. There is no quality bound
or measured speedup. Keep exact MTP for parity or constrained generation.

## Enable on a supported server

Use [Qwen3.8-Flash-Next and its MTP sidecar](QWEN4EXP.md). For example, on a
compatible ROCm machine with both files already available, run

```bash
LUCE_QWEN4EXP_SKIP_THRESHOLD=0.99 LUCE_QWEN4EXP_SKIP_MAX=2 \
  server/build-hip/luce_server "$MODEL" --draft "$MTP" \
  --host 127.0.0.1 --max-concurrency 1 --verify-width 4
```

- Unset `LUCE_QWEN4EXP_SKIP_THRESHOLD` and restart to restore exact decoding.
  A threshold in `(0, 1]` enables the experiment. Even 1 can match rounded scores.
- `LUCE_QWEN4EXP_SKIP_MAX` is a positive integer, default 2. Invalid settings
  disable skipping. For fixed width `W` (2 through 7 including the seed), the
  effective maximum is `min(max, W - 1, 8 - W)`, at most three tokens. It also
  shrinks to fit the remaining context and output budget.
- Only text requests with one slot and the device greedy path qualify. Sampling, penalties
  that affect argmax, grammar constraints, an unsettled thinking budget,
  debug row checks and `LUCE_GPU_ARGMAX=0` keep normal verification. Adaptive
  width (0, even when recall pins a width internally), AR (1), width 8, missing MTP or
  unsupported rollback keep their usual behavior. Control tokens, including
  EOS, always need a target decision. A low or invalid score ends the prefix.

## Where the work goes

Qwen3.5 DFlash2 conditions new blocks on features in the target hidden-state
ring. DeepSeek DSpark also needs fresh target features and commits alongside
the target's compressed and sliding-window caches. Its optional confidence
head is model-specific. Neither path here has a validated way to feed another
independent block from unverified states. Qwen4Exp already chains up to seven
MTP ranks using the previous draft residual and token on the device.

1. Draft `W - 1` tokens. Compute the top-1 softmax probability for each eligible
   leading rank on device and read the scores with the token IDs. These are
   probabilities over the MTP vocabulary subset (normally 64,000), with no
   calibration to target agreement. Apply the threshold at **every** rank of
   a contiguous prefix. No training or extra weights are required.
2. With `s` direct accepts, continue the same MTP chain by `s` ranks. One
   target call consumes the seed and all drafts. At `W=4, s=2` the inputs are
   `seed d1 d2 d3 d4 d5`. The head only projects rows `d2 d3 d4 d5` to score
   `d3 d4 d5` and the bonus. The target never predicts or vetoes `d1 d2`.
   The next target decision ends the run of unchecked tokens, including on
   first suffix rejection. With no skip the step stays at its original width.
3. The trunk still computes all input rows to advance attention KV, QSA,
   Gated DeltaNet, convolution, PLE and hidden states. Retain one input per
   emitted token and roll back the rejected tail. The last emitted token is
   the next input. The following draft replaces speculative MTP KV with
   retained target hidden/token pairs. The end-of-request catch-up finishes
   the checkpoint. A failed checkpoint cannot be reused. A failed forward or
   rollback aborts the request through the existing cache invalidation path.

A longer accepted block can amortize a target call across more output tokens.
There is no standalone target pass for skipped tokens and no way to omit
their trunk work here. The softmax, extra ranks, second draft readback on
extension, larger rollback buffers and wider graphs can outweigh any savings.
A skip rate alone says little about speed.

## Evidence behind the experiment

- [Luo, Sandler and Fioretto](https://arxiv.org/abs/2608.14787) compare raw
  confidence, marginal agreement and conditional prefix survival using a
  diffusion drafter. They combine position and span confidence with length
  and staleness guards. Better ranking did not ensure faster decoding.
  Raw confidence reduced calls per token by 13.4% at one matched observed
  pass@1 point on 164 HumanEval tasks. Their target recomputed prefixes
  without KV caching. That observation does not predict Lucebox latency or
  establish quality equivalence. Here each extension buys extra proposals
  and a target decision bounds the gap, even with a one-token prefix.
- [Zhong, Teku and Tandon, SPRINTER](https://arxiv.org/abs/2502.04557)
  train a sequential classifier on draft representations and consult the
  target on predicted rejection. False positives change the output law.
  Their short generations and analytical cost assumptions motivate measuring
  real cache and dispatch costs. This experiment drops the trained classifier.
- [Feng et al.](https://arxiv.org/abs/2608.03447) relax acceptance using
  target-logit regret with local and request budgets after block scoring.
  Their task-dependent gains and losses motivate reporting paired outcomes.
  Target-logit gates would still require the projections this change omits.
- [Gu et al., DLoop](https://arxiv.org/abs/2610.07659) extend drafting from
  draft hidden states under a confidence rule and verify all predictions.
  Their training for looped parallel drafts motivates an exact wider control
  and cautions against feeding synthetic features into DFlash2 or DSpark.

## Remote validation

Use an existing, dedicated Linux GPU host. The following Bash commands
assume ROCm, gfx1151 with 128 GB unified memory, Python 3.12 and the usual
[Lucebox build prerequisites](QWEN4EXP.md). Run from the repository root
on that host with the branch checked out. Keep model shards, sidecar, power
limit, placement, driver, build flags, chunk, context and warmups fixed.
Use a fresh results directory and a directory containing only the target's
shards. Set the paths to existing files.

```bash
set -euo pipefail
export MODEL=/data/flash/target/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
export MTP=/data/flash/MTP/mtp.gguf
export CASES=/data/eval/gsm8k-test.jsonl
export RUN="$HOME/luce-mtp-$(git rev-parse --short HEAD)-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$RUN"
unset LUCE_QWEN4EXP_SKIP_THRESHOLD LUCE_QWEN4EXP_SKIP_MAX LUCE_QWEN4EXP_MTP_STATS
unset LUCE_GPU_ARGMAX LUCE_QWEN4EXP_LOOKUP
unset LUCE_KVFLASH LUCE_Q4_INDEXER_RECALL
cmake -S server -B server/build-hip -DCMAKE_BUILD_TYPE=Release \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DLUCE_TESTS=ON
cmake --build server/build-hip -j4 --target luce_server smoke_qwen4exp_forward check-cpu
{
  git rev-parse HEAD
  git status --short
  uname -a
  python3 --version
  hipcc --version
  rocminfo
  sha256sum "$(dirname "$MODEL")"/*.gguf "$MTP" "$CASES" server/build-hip/luce_server
} > "$RUN/host.txt"
cp server/build-hip/CMakeCache.txt "$RUN/"
smoke=server/build-hip/smoke_qwen4exp_forward
"$smoke" "$MODEL" 2200 --draft "$MTP" --mtp 128 --mtp-all --chunk 2048 2>&1 | tee "$RUN/exact.log"
for n in 16 2048; do
  "$smoke" "$MODEL" "$n" --draft "$MTP" --mtp-skip-check 2>&1 | tee "$RUN/replay-$n.log"
done
```

Record the device power limit, actual clocks, temperature and any other
overrides with the logs. The exact smoke exercises rollback and parity.
The skip smoke uses a deliberately low test threshold and alternates eligible
and exact steps. It teacher-forces the emitted history through a separate
one-token target cache, checks the retained trunk state, hidden rows and
refreshed MTP KV, and compares every projected pick on that history. It also
compares the first rank's score to a host softmax over the same subset of
full-head logits. It must observe a skip.
Stop on discrepancies. Also test cancellation, stops, context exhaustion and
snapshot restore with a shared prompt before deployment.

### Paired runs

For an independent default-path check, build the PR base with matching flags.
Use a checkout with the upstream main ref available. If benchmarking an
archived patch, set `BASE` to the exact commit the patch was applied to.

```bash
BASE=${BASE:-$(git merge-base HEAD origin/main)}
git worktree add --detach ../lucebox-verifier-base "$BASE"
cmake -S ../lucebox-verifier-base/server -B ../lucebox-verifier-base/server/build-hip \
  -DCMAKE_BUILD_TYPE=Release -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DLUCE_TESTS=ON
cmake --build ../lucebox-verifier-base/server/build-hip -j4 --target luce_server
echo "$BASE" >> "$RUN/host.txt"
sha256sum ../lucebox-verifier-base/server/build-hip/luce_server >> "$RUN/host.txt"
```

The first command using `--base-server` below compares both binaries at
adaptive width with skipping and telemetry disabled. It uses public HTTP
usage and timings, checks identical fixed-length output and records throughput
and latency. It cannot count target calls on the unmodified binary.

The script controls a fresh loopback server per configuration, disables
prefix caching and uses greedy, non-thinking requests. Exact width 4 is the
reference. Exact width 6 controls for wider drafting. Adaptive exact MTP is
the normal default. The other six runs use width 4, cap 2 and thresholds
90%, 95%, 97%, 99%, 99.5% and 99.9%. Adjust `--width` and `--cap` together.
The script refuses a clipped cap, wrong width, inactive gate, cache hit,
failed checkpoint, missing telemetry or divergence between exact controls.

```bash
bench=(python3 server/scripts/bench_qwen4exp_skip.py --server server/build-hip/luce_server
       --model "$MODEL" --draft "$MTP" --width 4 --cap 2 --context 8192 --chunk 1024
       --max-tokens 512 --warmups 2)
"${bench[@]}" --base-server ../lucebox-verifier-base/server/build-hip/luce_server \
  --fixed-work --repeats 12 --output "$RUN/default"
"${bench[@]}" --repeats 1 --output "$RUN/smoke"
"${bench[@]}" --fixed-work --repeats 12 --output "$RUN/speed"
"${bench[@]}" --cases "$CASES" --repeats 1 --output "$RUN/quality"
"${bench[@]}" --fixed-work --repeats 12 --profile-sync --output "$RUN/sync"
cat "$RUN/quality/summary.json" "$RUN/quality/frontier.json"
```

The four built-in arithmetic questions exercise the harness only. Fixed work
requires a full-length counting completion. For quality, supply one JSON
object per line such as `{"question":"What is 3 + 4?","answer":"... #### 7"}`.
The scorer compares the last boxed number against the reference using
exact decimal equality. It accepts signed integers, decimals and grouped
thousands. Missing or malformed answers, expressions, fractions and units
count as wrong. Inspect truncation and the raw completions.
Use a separate development split to choose a policy and a held-out test split
to evaluate it. Recheck after changing quantization, sidecar or domain.

Each directory contains configuration, tasks, server logs, per-request JSONL
and a summary. Keep prompt and completion files private as needed.

| Metric | Interpretation |
| --- | --- |
| `decode_tok_s` | Total tokens after the prefill seed divided by summed backend decode time, including final catch-up |
| `wall_p50_ms`, `wall_p95_ms` | Client latency including prefill, generation and HTTP |
| `target_forwards`, `forwards_per_token` | Actual successful decode steps, including AR tails, excluding prefill and MTP-only calls |
| `trunk_rows_per_token`, `head_rows_per_token` | (Forwards + proposals) per output token, subtracting direct accepts for head rows |
| `skip_rate`, `extended_step_rate` | Direct accepts per proposed token and extended calls per target call |
| `draft_ms_per_token`, `fused_forward_ms_per_token` | Drafting including inline MTP catch-up, and entire extended target forwards, respectively |
| `sync_ms_per_token` | Separate barrier-timed pending updates, verify rollback and final checkpoint. Null without profiling |
| `accuracy`, `lost`, `gained`, `output_agreement` | Boxed accuracy, paired regressions and recoveries, and identical response text versus exact width 4 |

`LUCE_QWEN4EXP_MTP_STATS=1` emits counters to stderr. Mode 2 adds barriers
that perturb throughput. Fused trunk catch-up cannot be timed separately.
Compare sync costs across policies only in profile runs. Compare unprofiled
throughput, calls and rows at fixed work.

`frontier.json` lists nondominated throughput/accuracy points **on the same
quality workload**. Repeat independent runs to check order and thermal
effects. Report run-to-run spread, paired losses and gains, and confidence
intervals resampled by distinct prompt. Repeats of one prompt do not increase
the quality sample size. An apparent tie on one dataset cannot establish
negligible degradation.
