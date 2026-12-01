# syntax=docker/dockerfile:1.7

# ─── Stage 1: builder ───────────────────────────────────────────────────────
# CUDA_VERSION / UBUNTU_VERSION / LUCE_CUDA_ARCHES are build args so the
# same Dockerfile can be repinned later. The prebuilt image is the
# CUDA 12.8 path:
#   • lucebox-hub:cuda12  — CUDA 12.8.1, Ubuntu 24.04, sm_75;80;86;89;90;120
# See docker-bake.hcl for the canonical invocation.
ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG DEBIAN_FRONTEND=noninteractive

# Fat-binary CUDA arch list, semicolon-separated. Defaults cover the CUDA 12.8
# image. Supported arches in this image:
#   75  Turing      RTX 2080 Ti
#   80  Ampere      A100
#   86  Ampere      RTX 3090, A40, A10
#   89  Ada         RTX 4090, L40
#   90  Hopper      H100
#   120 Blackwell   RTX 5090, RTX 5090 Laptop
# Thor and GB10 prebuilt-image coverage is intentionally omitted.
# Pre-Turing arches (sm_60/61/70/72) are intentionally excluded — luce's
# BF16/WMMA paths have no fallback below sm_75. Each arch adds ~50-200 MB
# of fat-binary kernel code and nvcc compile time per .cu translation unit.
ARG LUCE_CUDA_ARCHES="75;80;86;89;90;120"
# Parallel nvcc threads per .cu compile. Ninja jobs are automatically scaled to
# floor(nproc / LUCE_NVCC_THREADS) so total concurrent compiler threads stay
# <= nproc and peak memory stays safe on 16 GB hosted runners.
ARG LUCE_NVCC_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        ccache \
        cmake \
        curl \
        git \
        git-lfs \
        libcurl4-openssl-dev \
        ninja-build \
        pkg-config \
        python3 \
    && rm -rf /var/lib/apt/lists/*

# CUDA driver stub. nvidia/cuda:*-devel images ship the driver stub at
# /usr/local/cuda/lib64/stubs/libcuda.so but not as libcuda.so.1. ld follows
# the NEEDED reference inside libggml-cuda.so by SONAME (libcuda.so.1) when
# linking executables, so without this symlink + ld.so.conf entry the
# luce_server link step fails with `undefined reference to cuMem*`.
# At runtime the host driver provides the real libcuda.so.1 via
# --gpus all; the stub is only for build-time symbol resolution.
RUN ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && echo "/usr/local/cuda/lib64/stubs" > /etc/ld.so.conf.d/cuda-stubs.conf \
    && ldconfig

WORKDIR /src

# C++ build inputs only — sources, headers, submodules, runtime share assets.
# Test sources are excluded (-DLUCE_TESTS=OFF) so test-only edits do not
# invalidate the CUDA compilation layer.
COPY server/CMakeLists.txt /src/server/CMakeLists.txt
COPY server/cmake /src/server/cmake
COPY server/include /src/server/include
COPY server/src /src/server/src
COPY server/hip_compat /src/server/hip_compat
COPY server/deps /src/server/deps
# server/share holds status.html and deepseek41/ profile data copied by
# luce_server's POST_BUILD and shipped into the runtime stage.
COPY server/share /src/server/share

# Vendored ggml sources and server/share assets must already be present in
# the build context before `docker build` — `.git/` is excluded by
# .dockerignore so we cannot re-fetch submodules inside the image.
RUN test -f /src/server/deps/llama.cpp/ggml/CMakeLists.txt \
    || (echo "ERROR: missing vendored ggml sources at server/deps/llama.cpp/ggml in the docker build context." >&2 \
        && exit 1) \
    && test -f /src/server/share/status.html \
    && test -f /src/server/share/deepseek41/router_bias_lucebox_40x384_f32.bin

# Configure + build luce_server.
# - LUCE_USER_CUDA_ARCHITECTURES + CMAKE_CUDA_ARCHITECTURES pin the fat-binary
#   arch list across both luce and vendored ggml-cuda.
# - LUCE_FA_ALL_QUANTS=OFF keeps all symmetric KV quants (f16, bf16, q8_0,
#   q4_0, tq3_0) while avoiding ~3x slower asymmetric fattn template bloat,
#   matching Dockerfile.rocm and ci.yml.
# - CMAKE_BUILD_WITH_INSTALL_RPATH=ON embeds CMakeLists.txt's $ORIGIN-relative
#   rpath so luce_server finds its ggml shared libs after COPY to runtime.
RUN --mount=type=cache,id=lucebox-ccache-cuda12,target=/root/.ccache \
    export CCACHE_DIR=/root/.ccache \
           CCACHE_MAXSIZE=2G \
           CCACHE_COMPRESS=1 \
           CCACHE_NOHASHDIR=true \
           CCACHE_SLOPPINESS=time_macros,include_file_mtime \
    && nvcc_threads="${LUCE_NVCC_THREADS}" \
    && jobs=1 \
    && if [ "$nvcc_threads" -gt 0 ] 2>/dev/null; then \
           jobs=$(( $(nproc) / nvcc_threads )); \
           if [ "$jobs" -lt 1 ]; then jobs=1; fi; \
       fi \
    && cmake -S /src/server -B /src/server/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DGGML_CCACHE=OFF \
        -DLUCE_TESTS=OFF \
        -DLUCE_FA_ALL_QUANTS=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_FLAGS="--threads=${nvcc_threads}" \
        -DLUCE_USER_CUDA_ARCHITECTURES="${LUCE_CUDA_ARCHES}" \
        -DCMAKE_CUDA_ARCHITECTURES="${LUCE_CUDA_ARCHES}" \
    && cmake --build /src/server/build --target luce_server -j "$jobs" \
    && ccache -s

# Prune the build tree to only what the runtime stage needs: luce_server and
# the ggml shared libs its embedded rpath ($ORIGIN/deps/...) looks up. Drops
# CMakeFiles/, libluce_common.a, ninja state, and .o trees.
RUN cd /src/server/build \
    && find . -mindepth 1 -maxdepth 1 \
            ! -name luce_server ! -name deps -exec rm -rf {} + \
    && find deps -mindepth 1 -type f ! -name 'lib*.so*' -delete \
    && find deps -depth -type d -empty -delete

# ─── Stage 2: runtime ───────────────────────────────────────────────────────
# Runtime image: ships NVIDIA runtime libs and native C++ luce_server only
# (no nvcc, dev headers, Python, or PyTorch). Matches the builder's CUDA
# version so libcudart SONAME resolves against the same major.minor.
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG DEBIAN_FRONTEND=noninteractive

# Image identity baked in at build time and read by luce_server at startup
# to populate /props.build (git_sha / image_tag / build_time). All three are
# wired from docker-bake.hcl, which sources them from CI metadata or local
# `git`. Missing args leave the corresponding fields empty in IMAGE_INFO,
# which luce_server surfaces as JSON null at /props.build.* — that's the
# expected behavior on a `docker build` run without bake.
ARG GIT_SHA=""
ARG IMAGE_TAG=""
ARG BUILD_TIME=""

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        pciutils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/lucebox-hub

# Native server binary + ggml shared libraries from builder.
COPY --from=builder /src/server/build /opt/lucebox-hub/server/build
COPY server/scripts/entrypoint.sh /opt/lucebox-hub/server/scripts/entrypoint.sh

# Runtime static assets: status.html, deepseek41/ profile data, and
# model_cards/. Symlinks wire both <exe_dir>/share and <exe_dir>/../share
# to the same files so discovery works regardless of working directory.
COPY server/share /opt/lucebox-hub/server/share
COPY share/model_cards /opt/lucebox-hub/share/model_cards
RUN ln -s /opt/lucebox-hub/share/model_cards \
          /opt/lucebox-hub/server/share/model_cards \
    && ln -s ../share /opt/lucebox-hub/server/build/share

RUN test -x /opt/lucebox-hub/server/build/luce_server \
    && test -f /opt/lucebox-hub/server/share/status.html \
    && test -f /opt/lucebox-hub/server/share/deepseek41/placement_lucebox.json \
    && test -f /opt/lucebox-hub/server/share/deepseek41/router_bias_lucebox_40x384_f32.bin \
    && test -f /opt/lucebox-hub/server/share/deepseek41/massive_experts.json \
    && test -f /opt/lucebox-hub/server/share/model_cards/qwen3.6-27b.json \
    && chmod +x /opt/lucebox-hub/server/scripts/entrypoint.sh

# Image identity for /props.build. luce_server reads this file at startup
# (path: /opt/lucebox-hub/IMAGE_INFO, three lines: git_sha, image_tag,
# build_time). Override the path with $LUCE_IMAGE_INFO_PATH for tests.
RUN printf '%s\n%s\n%s\n' "$GIT_SHA" "$IMAGE_TAG" "$BUILD_TIME" \
        > /opt/lucebox-hub/IMAGE_INFO

# Register the ggml lib dir with ld.so so libggml-cpu.so (loaded transitively
# by libggml.so) resolves. CMakeLists.txt sets a `$ORIGIN/deps/...` RUNPATH
# uniformly across all linked artefacts — correct for luce_server in
# server/build/, broken for the .so files in deps/llama.cpp/ggml/src/ which
# would need a plain `$ORIGIN`. ld.so.conf side-steps the RPATH bug without
# patching every shared lib.
RUN printf '%s\n%s\n' \
        /opt/lucebox-hub/server/build/deps/llama.cpp/ggml/src \
        /opt/lucebox-hub/server/build/deps/llama.cpp/ggml/src/ggml-cuda \
        > /etc/ld.so.conf.d/lucebox-ggml.conf \
    && ldconfig

# Allow running as an arbitrary host UID (-u uid:gid) while keeping the
# on-disk KV session cache writable when mounted or backed by an anonymous
# volume.
RUN mkdir -p /opt/lucebox-hub/kv-cache \
    && chmod -R a+rX /opt/lucebox-hub \
    && chmod 1777 /opt/lucebox-hub/kv-cache

# Models live in server/models/; disk KV session cache lives in kv-cache/.
# Example:
#   docker run --rm --gpus all -p 8080:8080 \
#       -v "$PWD/server/models:/opt/lucebox-hub/server/models" \
#       -v "$HOME/.cache/lucebox/kv-cache:/opt/lucebox-hub/kv-cache" \
#       ghcr.io/luce-org/lucebox-hub:cuda12
VOLUME ["/opt/lucebox-hub/server/models", "/opt/lucebox-hub/kv-cache"]

ENV LUCE_HOST=0.0.0.0 \
    LUCE_PORT=8080 \
    LUCE_SERVER_BIN=/opt/lucebox-hub/server/build/luce_server \
    LUCE_KV_CACHE_DIR=/opt/lucebox-hub/kv-cache

EXPOSE 8080

ENTRYPOINT ["/opt/lucebox-hub/server/scripts/entrypoint.sh"]
