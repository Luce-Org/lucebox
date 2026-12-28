# syntax=docker/dockerfile:1.7

# ─── Stage 1: builder ───────────────────────────────────────────────────────
# CUDA_VERSION / UBUNTU_VERSION / LUCE_CUDA_ARCHES are build args so the
# same Dockerfile can be repinned later. The prebuilt image is the
# CUDA 12.8 path:
#   • lucebox-hub:cuda12  — CUDA 12.8.1, sm_75;80;86;89;90;120
# See docker-bake.hcl for the canonical invocation.
ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=22.04
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG DEBIAN_FRONTEND=noninteractive

# Fat-binary CUDA arch list, semicolon-separated. Defaults cover the CUDA 12.8
# image. dflash-supported arches in this image:
#   75  Turing      RTX 2080 Ti
#   80  Ampere      A100
#   86  Ampere      RTX 3090, A40, A10
#   89  Ada         RTX 4090, L40
#   90  Hopper      H100
#   120 Blackwell   RTX 5090, RTX 5090 Laptop
# Thor and GB10 prebuilt-image coverage is intentionally omitted.
# Pre-Turing arches (sm_60/61/70/72) are intentionally excluded — dflash's
# BF16/WMMA paths have no fallback below sm_75. Each arch adds ~50-200 MB
# of fat-binary kernel code and ~3-5 min of nvcc time per .cu translation
# unit.
ARG LUCE_CUDA_ARCHES="75;80;86;89;90;120"
# Parallel nvcc threads per .cu compile. Ninja jobs are automatically scaled to
# floor(nproc / LUCE_NVCC_THREADS) unless LUCE_BUILD_JOBS overrides it so total
# concurrent compiler threads stay <= nproc and peak memory stays safe.
ARG LUCE_NVCC_THREADS=2
ARG LUCE_BUILD_JOBS=0
# Set to OFF for fast local server-only builds (skips test_dflash + test_server_unit).
ARG LUCE_BUILD_TESTS=ON
# Multi-arch CUDA fat-binary .o trees easily exceed 2 GB; 6G prevents mid-build eviction.
ARG LUCE_CCACHE_MAXSIZE=6G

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
# test_dflash link step fails with `undefined reference to cuMem*`.
# At runtime the host driver provides the real libcuda.so.1 via
# --gpus all; the stub is only for build-time symbol resolution.
RUN ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && echo "/usr/local/cuda/lib64/stubs" > /etc/ld.so.conf.d/cuda-stubs.conf \
    && ldconfig

WORKDIR /src

# COPY ordering is structured to keep the CUDA build cached across
# Python-only edits. The cmake build only depends on server/{CMakeLists,
# cmake, include, src, test, hip_compat, deps}. Everything else (Python scripts,
# workspace pyproject manifests, lockfile, READMEs) is copied later so
# editing server.py / bench_*.py / lucebox sources doesn't invalidate the
# ~25-minute CUDA template-instantiation layer below.

# C++ build inputs only — sources, headers, submodules, build script.
# Note: upstream rename (PR #281) moved dflash/ → server/. Source layout
# uses server/; submodule binding names still write `dflash/deps/...`
# inside .gitmodules (arbitrary identifiers; only paths matter).
COPY server/CMakeLists.txt /src/server/CMakeLists.txt
COPY server/cmake /src/server/cmake
COPY server/include /src/server/include
COPY server/src /src/server/src
COPY server/test /src/server/test
COPY server/hip_compat /src/server/hip_compat
COPY server/deps /src/server/deps
# status.html: luce_server's POST_BUILD copies server/share/status.html into
# build/share/ (server/CMakeLists.txt). Without this COPY the build links the
# server then dies on the missing source file.
COPY server/share /src/server/share

# Vendored ggml sources and the Block-Sparse-Attention submodule must already
# be present in the build context before `docker build` — `.git/` is excluded
# by .dockerignore so we cannot re-fetch submodules inside the image. ggml's
# own CMakeLists also asserts this, but failing here gives a clearer message
# before nvcc spins up.
RUN test -f /src/server/deps/llama.cpp/ggml/CMakeLists.txt \
    || (echo "ERROR: missing vendored ggml sources at server/deps/llama.cpp/ggml in the docker build context." >&2 \
        && exit 1)

# Configure + build. `LUCE_USER_CUDA_ARCHITECTURES` pins the arch list
# through dflash's own logic (skips its auto-extend rules that depend on
# nvcc version inspection); `CMAKE_CUDA_ARCHITECTURES` also gets set so the
# vendored ggml-cuda subproject picks up the same list.
# CMAKE_BUILD_WITH_INSTALL_RPATH=ON embeds CMakeLists.txt's $ORIGIN-relative
# CMAKE_INSTALL_RPATH (`$ORIGIN/deps/llama.cpp/ggml/src`, etc.) into the
# binary at link time, instead of the default absolute build-tree paths.
# Without this the binary loses its ggml shared libs after COPY to the
# runtime stage (`libggml.so.0: cannot open shared object file`).
RUN --mount=type=cache,id=lucebox-ccache-cuda12,target=/root/.ccache \
    export CCACHE_DIR=/root/.ccache \
           CCACHE_MAXSIZE="${LUCE_CCACHE_MAXSIZE:-6G}" \
           CCACHE_COMPRESS=1 \
           CCACHE_NOHASHDIR=true \
           CCACHE_SLOPPINESS=time_macros,include_file_mtime \
    && nvcc_threads="${LUCE_NVCC_THREADS}" \
    && jobs="${LUCE_BUILD_JOBS:-0}" \
    && if ! [ "$jobs" -gt 0 ] 2>/dev/null; then \
           jobs=1; \
           if [ "$nvcc_threads" -gt 0 ] 2>/dev/null; then \
               jobs=$(( $(nproc) / nvcc_threads )); \
               if [ "$jobs" -lt 1 ]; then jobs=1; fi; \
           fi; \
       fi \
    && targets="luce_server" \
    && if [ "${LUCE_BUILD_TESTS}" = "ON" ]; then \
           targets="test_dflash luce_server test_server_unit"; \
       fi \
    && cmake -S /src/server -B /src/server/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DGGML_CCACHE=OFF \
        -DLUCE_TESTS="${LUCE_BUILD_TESTS}" \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_FLAGS="--threads=${nvcc_threads}" \
        -DLUCE_USER_CUDA_ARCHITECTURES="${LUCE_CUDA_ARCHES}" \
        -DCMAKE_CUDA_ARCHITECTURES="${LUCE_CUDA_ARCHES}" \
    && cmake --build /src/server/build --target $targets -j "$jobs" \
    && ccache -s

# Prune the build tree to only what the runtime stage needs: the native server,
# optional test binaries, and the ggml shared libs their embedded rpath
# ($ORIGIN/deps/...) looks up. Drops ~1 GB per image of CMakeFiles/,
# libluce_common.a (statically linked into the binaries), ninja state,
# compile_commands.json, and the template-instance .o tree from ggml-cuda.
RUN cd /src/server/build \
    && find . -mindepth 1 -maxdepth 1 \
            ! -name test_dflash ! -name luce_server ! -name test_server_unit ! -name deps ! -name share -exec rm -rf {} + \
    && find deps -mindepth 1 -type f ! -name 'lib*.so*' -delete \
    && find deps -depth -type d -empty -delete

# ─── Stage 2: runtime ───────────────────────────────────────────────────────
# Runtime image: ships nvidia driver libs but no nvcc / dev headers. Matches
# the builder's CUDA version so the server binary's libcudart SONAME
# resolves at runtime against the same major.minor.
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG DEBIAN_FRONTEND=noninteractive
ARG LUCE_BUILD_TESTS=ON

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        pciutils \
    && rm -rf /var/lib/apt/lists/*

# uv manages Python 3.12 (required by the workspace) and resolves the
# luce member declared in pyproject.toml.
# uv (pinned) copied from the official image rather than `curl | sh`, so the
# version is fixed and no remote installer script runs at build time.
COPY --from=ghcr.io/astral-sh/uv:0.11.2 /uv /uvx /usr/local/bin/

# Install Python to a world-readable location, not /root/.local/share/uv/
# (the default). The container runs as the host UID for bind-mount sanity
# (so config.toml files in $HOME are user-owned, not root-owned), and a
# non-root UID cannot traverse into root's home to exec python.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_TOOL_DIR=/opt/uv/tools \
    UV_LINK_MODE=hardlink \
    UV_NO_CACHE=1

WORKDIR /opt/lucebox-hub

# Workspace manifests copied directly from build context BEFORE C++ binaries and
# build-metadata ARGs so BuildKit runs `uv sync` in parallel with cmake on cold
# builds and reuses the multi-GB `.venv` layer across every C++/script/card edit.
COPY pyproject.toml uv.lock README.md /opt/lucebox-hub/
COPY optimizations/megakernel/pyproject.toml \
     optimizations/megakernel/README.md \
     /opt/lucebox-hub/optimizations/megakernel/
COPY server/pyproject.toml server/README.md /opt/lucebox-hub/server/

# Resolve Python deps for the server scripts (megakernel skipped — needs nvcc).
# --no-editable keeps the venv self-contained for non-root UIDs.
RUN (uv sync --no-dev --frozen --no-editable 2>/dev/null \
     || uv sync --no-dev --frozen --no-editable) \
    && chmod -R a+rX /opt/lucebox-hub/.venv /opt/uv

# Model-card sidecars resolved at startup (<binary>/../share/model_cards).
COPY share/model_cards /opt/lucebox-hub/share/model_cards
RUN mkdir -p /opt/lucebox-hub/server/share \
    && ln -s /opt/lucebox-hub/share/model_cards \
             /opt/lucebox-hub/server/share/model_cards

# Entrypoint + helper scripts and pruned C++ build tree (binaries + .so libs).
COPY server/scripts /opt/lucebox-hub/server/scripts
COPY --from=builder /src/server/build /opt/lucebox-hub/server/build

# Register the ggml lib dir with ld.so so libggml-cpu.so resolves cleanly.
RUN printf '%s\n%s\n' \
        /opt/lucebox-hub/server/build/deps/llama.cpp/ggml/src \
        /opt/lucebox-hub/server/build/deps/llama.cpp/ggml/src/ggml-cuda \
        > /etc/ld.so.conf.d/lucebox-ggml.conf \
    && ldconfig

RUN test -x /opt/lucebox-hub/server/build/luce_server \
    && { [ "${LUCE_BUILD_TESTS}" != "ON" ] || (test -x /opt/lucebox-hub/server/build/test_dflash && test -x /opt/lucebox-hub/server/build/test_server_unit); } \
    && test -f /opt/lucebox-hub/server/share/model_cards/qwen3.6-27b.json \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/placement_luceds41_128g.json \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/router_bias_luceds41_128g_40x384_f32.bin \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/massive_experts_luceds41_128g.json \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/router_bias_lucebox_40x384_f32.bin \
    && chmod +x /opt/lucebox-hub/server/scripts/entrypoint.sh

# Image identity for /props.build placed last so changing GIT_SHA / BUILD_TIME
# never invalidates the .venv or binary layers above.
ARG GIT_SHA=""
ARG IMAGE_TAG=""
ARG BUILD_TIME=""
RUN printf '%s\n%s\n%s\n' "$GIT_SHA" "$IMAGE_TAG" "$BUILD_TIME" \
        > /opt/lucebox-hub/IMAGE_INFO \
    && chmod -R a+rX /opt/lucebox-hub/server /opt/lucebox-hub/share /opt/lucebox-hub/IMAGE_INFO

# Models live in server/models/ — bind-mount or volume them in.
# Example:
#   docker run --rm --gpus all -p 8080:8080 \
#       -v "$PWD/server/models:/opt/lucebox-hub/server/models" \
#       lucebox-hub
# The VOLUME declaration keeps the path out of the image layer cache; the
# bind mount above replaces it with the host directory at run time.
VOLUME ["/opt/lucebox-hub/server/models"]

ENV LUCE_HOST=0.0.0.0 \
    LUCE_PORT=8080 \
    LUCE_BIN=/opt/lucebox-hub/server/build/test_dflash \
    LUCE_SERVER_BIN=/opt/lucebox-hub/server/build/luce_server

EXPOSE 8080

ENTRYPOINT ["/opt/lucebox-hub/server/scripts/entrypoint.sh"]
