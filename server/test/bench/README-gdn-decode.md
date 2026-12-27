# GDN decode geometry qualification

This is an **unqualified experiment** with four wave32 waves per block for a
bounded AMD grouped GDN decode path. No AMD compilation, correctness result,
dispatch trace, or performance improvement is established by the Mac host tests.
Do not enable this change in a production release without those checks.

`bench_gdn_decode` invokes the actual GGML GDN operator. It checks scalar and
grouped GPU output and full state against a CPU oracle over repeated steps,
checks adjacent guards and untouched state, and optionally compares the grouped
output and full state byte for byte against a baseline reference. Raw gates are
precomputed for the CPU oracle because the CPU backend rejects raw-gate mode.
Shared GPU gates have a separate contiguous CPU equivalent.

## Build on AMD

Use two clean checkouts and separate Release build directories with the same
ROCm version, compiler, architecture, and flags. The baseline needs the shared
harness commit, not the original engine commit. Verify the benchmark source and
support header are identical across revisions. Configure each checkout afresh
so the reported configure-time revision and dirty state are correct.

From each checkout root, following the repository's HIP build setup:

```sh
cmake -S server -B server/build-gdn -DCMAKE_BUILD_TYPE=Release \
  -DLUCE_GPU_BACKEND=hip -DLUCE_HIP_ARCHITECTURES="gfx1201;gfx1151" \
  -DLUCE_TESTS=ON
cmake --build server/build-gdn --target \
  bench_gdn_decode test_gdn_decode_support test_gdn_decode_launch -j
```

Use the appropriate installed GPU architecture and established build flags for
the machine. The baseline harness commit does not contain `test_gdn_decode_launch`;
omit that target there. This build procedure still requires verification with
an AMD toolchain. The full server CMake project requires a GPU SDK even for its
CPU-labeled unit targets.

## Correctness before timing

Example baseline invocation (use an absolute path for the reference file):

```sh
server/build-gdn/bench_gdn_decode --heads 48 --key-heads 16 \
  --sequences 4 --state-mode mapped_inplace --gates raw --seed 1729 \
  --steps 3 --check-only --write-reference /tmp/gdn-baseline.bin
```

Run the identical case in the candidate checkout, replacing
`--write-reference` with `--compare-reference`. A mismatch returns failure.
Reference files are native-endian and intended for equivalent hosts/toolchains;
inputs, options, and the CPU-only/GPU distinction are checked. Reference files
can be large because full state is retained for every step.

Before drawing conclusions, cover the Cartesian product of:

- `(heads,key-heads)`: `(4,4)`, `(32,8)`, `(48,16)`;
- sequences: `1,2,4,8,10`;
- state mode: `direct_inplace`, `direct_out_of_place`, `mapped_inplace`;
- gates: `raw`, `plain`;
- seeds: `1729,4242,8675309`, with three repeated steps each.

Also exercise `--shared-gates`, mapped `--padding`, and the existing GDN
capture/tree/replay regression suites for paths excluded by the policy. These
are requirements for AMD validation, not assertions that it has happened.
CPU tolerances are absolute error `5e-5` for output and `2e-4` for state;
baseline/candidate reference comparison is exact. Missing GPU or unsupported
grouped route returns 77; a present device that fails initialization returns 1.

## Timing and dispatch evidence

After correctness passes, omit `--check-only` and reference flags. Defaults are
20 warmups and 100 samples. Each sample copies a device-resident seed to the
state and synchronizes **before** the timer. The timed synchronous graph call
includes host dispatch and synchronization; the JSON metric is
`operator_host_compute_plus_sync_us`, not pure kernel time. No model-level
throughput claim follows from this microbenchmark.

Collect six independent paired A/B sessions, alternating AB/BA, with identical
inputs, clock/power settings, and no competing work. Retain raw JSON, session
medians, p95, device/driver/compiler/flags, and baseline-control pairs before and
after. Reject noisy or regressing results rather than selecting a favorable run.

Use a separate untimed AMD dispatch trace to establish `(32,8,1)` with Z=2
versus `(32,4,1)` with Z=4 for an eligible case. The harness verifies exported
scalar/grouped counters only; its `geometry_verified:false` deliberately makes
no geometry claim. Check excluded cases retain the baseline launch.

## Host checks

The launch-policy and reference/CLI tests use standard C++ and no GPU runtime.
A manually built benchmark with `LUCE_GDN_BENCH_CPU_ONLY` requires `--cpu-only`.
It validates CPU fixture plumbing and references, produces no timing samples,
and emits `cpu_checked_not_gpu_validation`. In that mode shared gates use the
contiguous CPU equivalent, so it does not test strided GPU loads.
