# Optimizations

This directory holds write-ups, benchmark results, and standalone experiments for Lucebox's engine optimizations.

**Production implementations live in [`../server/src/`](../server/src/)** (C++/CUDA/HIP inside `luce_server`) — not here.

| Directory | Status | What's here |
|---|---|---|
| [`pflash/`](pflash/README.md) | Docs | Algorithm overview, results, and `luce_server --pflash` flags. Runtime lives in [`server/src/pflash/`](../server/src/pflash/) and [`server/src/server/pflash_unified.cpp`](../server/src/server/pflash_unified.cpp). |
| [`spark/`](spark/README.md) | Docs | Hot/cold MoE expert residency write-up, results, and `luce_server --spark` flags. Runtime lives in [`server/src/common/`](../server/src/common/), [`server/src/server/`](../server/src/server/), [`server/src/laguna/`](../server/src/laguna/), and [`server/src/qwen35moe/`](../server/src/qwen35moe/). |
| [`paged_attention/`](paged_attention/README.md) | Docs | Fixed-block K/V paging design and experiments for `luce_server --paged-attention`. |
| [`kvflash/`](kvflash/README.md) | Docs + live gate scripts | Bounded KV residency design, results, and manual `luce_server --kvflash` gate scripts. Runtime lives in `server/src/`. |
| [`image_gen/`](image_gen/README.md) | Docs + fetch/bench scripts | MOSS-Image docs, model fetcher (`fetch_models.sh`), and bench harness for `luce_server`. Runtime lives in [`server/src/moss_image/`](../server/src/moss_image/). |
| [`megakernel/`](megakernel/README.md) | Standalone CUDA extension | Fused single-kernel Qwen 3.5-0.8B PyTorch CUDA extension (built separately via `uv sync --extra megakernel`; not linked into `luce_server`). |
