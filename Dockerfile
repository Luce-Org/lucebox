# syntax=docker/dockerfile:1.7

# ─── Stage 1: builder ───────────────────────────────────────────────────────
# Lean native CUDA 12.8 serving image for luce_server (zero Python / PyTorch).
#   • lucebox-hub:cuda12  — CUDA 12.8.1, sm_75;80;86;89;90;120
# See docker-bake.hcl and scripts/build_image.sh for canonical invocations.
ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=22.04
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG DEBIAN_FRONTEND=noninteractive

# Fat-binary CUDA arch list, semicolon-separated. Pre-Turing arches (sm_60/61/70)
# are excluded because luce_server's BF16/WMMA kernels require sm_75+.
# All published arches keep PTX compatibility (notably sm_90 PTX for SM 10.x
# Blackwell datacenter GPUs and sm_120 PTX for consumer Blackwell+).
ARG LUCE_CUDA_ARCHES="75;80;86;89;90;120"
# Full KV-cache FlashAttention quantization matrix (including asymmetric pairs
# and q4_1/q5_0/q5_1) stays ON by default for published images; reduced smoke
# builds may override with --build-arg LUCE_FA_ALL_QUANTS=OFF.
ARG LUCE_FA_ALL_QUANTS=ON
# Parallel nvcc threads per .cu compile; ninja jobs default to floor(nproc / threads)
# unless LUCE_BUILD_JOBS overrides it. Defaulting threads=1 lets ninja use all
# host cores across both C++ and split CUDA translation units.
ARG LUCE_NVCC_THREADS=1
ARG LUCE_BUILD_JOBS=0
# Compressed ccache limit; keep bounded so rolling Docker caches fit comfortably
# alongside hosted CI caches inside the 10 GB GHA repo cache quota.
ARG LUCE_CCACHE_MAXSIZE=3.5G

RUN printf 'force-unsafe-io\n' > /etc/dpkg/dpkg.cfg.d/99-unsafe-io \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        ccache \
        cmake \
        curl \
        git \
        git-lfs \
        libcurl4-openssl-dev \
        lld \
        ninja-build \
        pkg-config \
        xz-utils \
    && rm -rf /var/lib/apt/lists/* \
    && if [ "$(uname -m)" = "x86_64" ]; then \
           url="https://github.com/ccache/ccache/releases/download/v4.14.3/ccache-4.14.3-linux-x86_64-musl-static.tar.xz"; \
           sha="d553fac006ed93a37342cee9228cf4e13dd66690fa1a8075c54c7bace9b72ae6"; \
           curl --fail --silent --show-error --location --retry 3 "$url" -o /tmp/ccache.tar.xz; \
           echo "$sha  /tmp/ccache.tar.xz" | sha256sum -c -; \
           tar -xJf /tmp/ccache.tar.xz -C /tmp; \
           install -m 0755 /tmp/ccache-4.14.3-linux-x86_64-musl-static/ccache /usr/local/bin/ccache; \
           rm -rf /tmp/ccache.tar.xz /tmp/ccache-4.14.3-linux-x86_64-musl-static; \
       fi \
    && mkdir -p /opt/luce-deps/nlohmann-json-3.11.3 \
    && curl --fail --silent --show-error --location --retry 3 \
        https://codeload.github.com/nlohmann/json/tar.gz/9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03 \
        -o /tmp/nlohmann-json.tar.gz \
    && echo "0dbc5e40a01ff142e7e68c03e85247a4dcede2f592d12d3677dee3664d17975a  /tmp/nlohmann-json.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nlohmann-json.tar.gz --strip-components=1 -C /opt/luce-deps/nlohmann-json-3.11.3 \
    && rm -f /tmp/nlohmann-json.tar.gz \
    && ccache --version | head -n 1

# CUDA driver stub so libggml-cuda.so links against libcuda.so.1 at build time;
# at runtime the host NVIDIA driver supplies the real libcuda.so.1 via --gpus.
RUN ln -sf libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && echo "/usr/local/cuda/lib64/stubs" > /etc/ld.so.conf.d/cuda-stubs.conf \
    && ldconfig

WORKDIR /src

# Copy only C++ build inputs needed for luce_server (no server/test or Python
# sources, so unit-test and script edits never invalidate the CUDA build layer).
COPY server/CMakeLists.txt /src/server/CMakeLists.txt
COPY server/cmake /src/server/cmake
COPY server/include /src/server/include
COPY server/src /src/server/src
COPY server/hip_compat /src/server/hip_compat
COPY server/deps /src/server/deps
COPY server/share /src/server/share

RUN test -f /src/server/deps/llama.cpp/ggml/CMakeLists.txt \
    || (echo "ERROR: missing vendored ggml sources at server/deps/llama.cpp/ggml in the docker build context." >&2 \
        && exit 1)

# Build only luce_server (unit tests run natively in CI). CMAKE_BUILD_WITH_INSTALL_RPATH=ON
# embeds $ORIGIN-relative rpaths so the binary finds its ggml .so files in runtime.
RUN --mount=type=cache,id=lucebox-ccache-cuda12,target=/root/.ccache \
    export CCACHE_DIR=/root/.ccache \
           CCACHE_MAXSIZE="${LUCE_CCACHE_MAXSIZE:-3.5G}" \
           CCACHE_COMPRESS=1 \
           CCACHE_NOHASHDIR=true \
           CCACHE_COMPILERCHECK=content \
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
    && cmake -S /src/server -B /src/server/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld \
        -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld \
        -DFETCHCONTENT_SOURCE_DIR_JSON=/opt/luce-deps/nlohmann-json-3.11.3 \
        -DCMAKE_DISABLE_FIND_PACKAGE_nlohmann_json=ON \
        -DGGML_CCACHE=OFF \
        -DLUCE_TESTS=OFF \
        -DLUCE_SERVER=ON \
        -DLUCE_FA_ALL_QUANTS="${LUCE_FA_ALL_QUANTS}" \
        -DLUCE_ENABLE_BSA=OFF \
        -DCMAKE_C_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
        -DCMAKE_CUDA_FLAGS="--threads=${nvcc_threads}" \
        -DLUCE_USER_CUDA_ARCHITECTURES="${LUCE_CUDA_ARCHES}" \
        -DCMAKE_CUDA_ARCHITECTURES="${LUCE_CUDA_ARCHES}" \
    && cmake --build /src/server/build --target luce_server -j "$jobs" \
    && ccache -s

# Keep only luce_server, runtime ggml shared libs, and server/share assets.
RUN cd /src/server/build \
    && find . -mindepth 1 -maxdepth 1 \
            ! -name luce_server ! -name deps ! -name share -exec rm -rf {} + \
    && find deps -mindepth 1 -type f ! -name 'lib*.so*' -delete \
    && find deps -depth -type d -empty -delete

# ─── Stage 2: runtime ───────────────────────────────────────────────────────
# Lean CUDA runtime: native luce_server + bash entrypoint + model cards only.
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        pciutils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/lucebox-hub

# Model-card sidecars (<binary>/../share/model_cards -> /opt/lucebox-hub/share/model_cards).
COPY share/model_cards /opt/lucebox-hub/share/model_cards
RUN mkdir -p /opt/lucebox-hub/server/share \
    && ln -s /opt/lucebox-hub/share/model_cards \
             /opt/lucebox-hub/server/share/model_cards

# Entrypoint script and pruned native server build tree.
COPY server/scripts/entrypoint.sh /opt/lucebox-hub/server/scripts/entrypoint.sh
COPY --from=builder /src/server/build /opt/lucebox-hub/server/build

# Register ggml lib dirs with ld.so so transitive libggml-*.so resolve cleanly.
RUN printf '%s\n%s\n' \
        /opt/lucebox-hub/server/build/deps/llama.cpp/ggml/src \
        /opt/lucebox-hub/server/build/deps/llama.cpp/ggml/src/ggml-cuda \
        > /etc/ld.so.conf.d/lucebox-ggml.conf \
    && ldconfig

# Verify server binary, shared libraries (libcuda.so.1 comes from host --gpus),
# model cards, and DS4.1 placement assets.
RUN test -x /opt/lucebox-hub/server/build/luce_server \
    && ! ldd /opt/lucebox-hub/server/build/luce_server | grep "not found" | grep -v "libcuda.so.1" \
    && test -f /opt/lucebox-hub/server/share/model_cards/qwen3.6-27b.json \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/placement_luceds41_128g.json \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/router_bias_luceds41_128g_40x384_f32.bin \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/massive_experts_luceds41_128g.json \
    && test -f /opt/lucebox-hub/server/build/share/deepseek41/router_bias_lucebox_40x384_f32.bin \
    && chmod +x /opt/lucebox-hub/server/scripts/entrypoint.sh

# Image identity for /props.build placed last so changing GIT_SHA / BUILD_TIME
# never invalidates any layer above.
ARG GIT_SHA=""
ARG IMAGE_TAG=""
ARG BUILD_TIME=""
RUN printf '%s\n%s\n%s\n' "$GIT_SHA" "$IMAGE_TAG" "$BUILD_TIME" \
        > /opt/lucebox-hub/IMAGE_INFO \
    && chmod -R a+rX /opt/lucebox-hub

# Models live in server/models/ — bind-mount or volume them in.
VOLUME ["/opt/lucebox-hub/server/models"]

ENV LUCE_HOST=0.0.0.0 \
    LUCE_PORT=8080 \
    LUCE_SERVER_BIN=/opt/lucebox-hub/server/build/luce_server

EXPOSE 8080

ENTRYPOINT ["/opt/lucebox-hub/server/scripts/entrypoint.sh"]
