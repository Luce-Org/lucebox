#!/usr/bin/env bash
# scripts/build_image.sh — Fast, one-command local Docker build for CUDA or ROCm.
#
# Auto-detects the host GPU backend (NVIDIA CUDA vs AMD ROCm) and exact local GPU
# architecture(s) so compiling locally targets only your card(s) instead of a
# multi-arch fat binary (5-6x faster). Pass --all-arches for release fat binaries.
#
# Usage:
#   scripts/build_image.sh --load               # auto-detect GPU & arch, load locally
#   scripts/build_image.sh --rocm --fast --load # ROCm LLM-only (skips MOSS-Image)
#   scripts/build_image.sh --rocm --load        # force ROCm image (auto-detects gfx*)
#   scripts/build_image.sh --cuda --all-arches  # full multi-arch CUDA fat binary
#   scripts/build_image.sh --push               # push to $REGISTRY (must end in /)
#
# Env overrides:
#   LUCE_VARIANT=cuda12|rocm     override backend auto-detection
#   REGISTRY=ghcr.io/luce-org/   override image registry prefix
#   LUCE_CUDA_ARCHES=120         explicit CUDA arch list (semicolon-separated)
#   LUCE_HIP_ARCHES=gfx1201;gfx1151  explicit HIP arch list (semicolon-separated)
#   LUCE_BUILD_JOBS=8            override ninja parallelism (0 = auto)

set -euo pipefail

cd "$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/.." && pwd))"

VARIANT="${LUCE_VARIANT:-}"
FAST=0
ALL_ARCHES=0
BAKE_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --cuda|--cuda12) VARIANT="cuda12" ;;
        --rocm|--hip)    VARIANT="rocm" ;;
        --fast|--llm-only)  FAST=1 ;;
        --all-arches|--fat) ALL_ARCHES=1 ;;
        --jobs|-j)
            if [ $# -lt 2 ] || ! printf '%s' "$2" | grep -Eq '^[1-9][0-9]*$'; then
                echo "[build_image] ERROR: $1 requires a positive integer (got '${2:-}')" >&2
                exit 2
            fi
            shift
            export LUCE_BUILD_JOBS="$1" ;;
        -h|--help)
            sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) BAKE_ARGS+=("$1") ;;
    esac
    shift
done

detect_cuda_arches() {
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
        | awk -F. 'NF == 2 { cap = $1 * 10 + $2; if (cap >= 75 && !seen[cap]++) out = (out ? out ";" : "") cap } END { if (out) print out }'
}

detect_hip_arches() {
    local raw=""
    if command -v rocm_agent_enumerator >/dev/null 2>&1; then
        raw="$(rocm_agent_enumerator 2>/dev/null || true)"
    elif [ -x /opt/rocm/bin/rocm_agent_enumerator ]; then
        raw="$(/opt/rocm/bin/rocm_agent_enumerator 2>/dev/null || true)"
    elif command -v rocminfo >/dev/null 2>&1; then
        raw="$(rocminfo 2>/dev/null | awk '/Name:[[:space:]]+gfx[0-9a-f]+/ { print $2 }' || true)"
    elif [ -x /opt/rocm/bin/rocminfo ]; then
        raw="$(/opt/rocm/bin/rocminfo 2>/dev/null | awk '/Name:[[:space:]]+gfx[0-9a-f]+/ { print $2 }' || true)"
    fi
    printf '%s\n' "$raw" | awk '
        /^gfx(90a|942|1100|1151|1200|1201)$/ && !seen[$0]++ {
            out = (out ? out ";" : "") $0
        }
        END { if (out) print out }'
}

if [ -z "$VARIANT" ]; then
    if [ -n "${LUCE_HIP_ARCHES:-}" ] && [ -z "${LUCE_CUDA_ARCHES:-}" ]; then
        VARIANT="rocm"
    elif [ -n "${LUCE_CUDA_ARCHES:-}" ]; then
        VARIANT="cuda12"
    elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        VARIANT="cuda12"
    elif [ -e /dev/kfd ] || command -v rocm_agent_enumerator >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
        VARIANT="rocm"
    else
        VARIANT="cuda12"
    fi
fi

if [ "$VARIANT" = "rocm" ]; then
    if [ -z "${LUCE_HIP_ARCHES:-}" ]; then
        if [ "$ALL_ARCHES" = 1 ]; then
            # Consumer RDNA set matching .github/workflows/docker.yml;
            # pass LUCE_HIP_ARCHES explicitly to include CDNA (gfx90a;gfx942).
            LUCE_HIP_ARCHES="gfx1151;gfx1100;gfx1200;gfx1201"
        else
            detected="$(detect_hip_arches || true)"
            if [ -z "$detected" ]; then
                echo "[build_image] ERROR: could not detect a supported AMD GPU via rocm_agent_enumerator/rocminfo." >&2
                echo "[build_image] Set LUCE_HIP_ARCHES=<gfx...> (e.g. gfx1201;gfx1151) or pass --all-arches." >&2
                exit 1
            fi
            LUCE_HIP_ARCHES="$detected"
        fi
    fi
    export LUCE_HIP_ARCHES
    ARCH_SUMMARY="hip=${LUCE_HIP_ARCHES}"
else
    VARIANT="cuda12"
    if [ -z "${LUCE_CUDA_ARCHES:-}" ]; then
        if [ "$ALL_ARCHES" = 1 ]; then
            LUCE_CUDA_ARCHES="75-real;80-real;86-real;89-real;90-real;120"
        else
            detected="$(detect_cuda_arches || true)"
            LUCE_CUDA_ARCHES="${detected:-75-real;80-real;86-real;89-real;90-real;120}"
        fi
    fi
    export LUCE_CUDA_ARCHES
    ARCH_SUMMARY="cuda=${LUCE_CUDA_ARCHES}"
fi

# Derive git version tag matching hatch-vcs (`lucebox-v*` tags).
raw=$(git describe --tags --match 'lucebox-v*' --always --dirty 2>/dev/null || true)
VERSION="${raw#lucebox-v}"
export VERSION

REGISTRY="${REGISTRY:-}"
if [ -n "$REGISTRY" ] && [ "${REGISTRY: -1}" != "/" ]; then
    REGISTRY="${REGISTRY}/"
fi
export REGISTRY

export GIT_SHA="${GIT_SHA:-$(git rev-parse HEAD 2>/dev/null || true)}"
export BUILD_TIME="${BUILD_TIME:-$(date -u +%Y-%m-%dT%H:%M:%SZ)}"
export IMAGE_TAG="${IMAGE_TAG:-${VERSION:+${VERSION}-}${VARIANT}}"

TARGET="${VARIANT}-local"
if [ "$FAST" = 1 ] && [ "$VARIANT" = "rocm" ]; then
    TARGET="rocm-fast"
fi

echo "[build_image] target=${TARGET} ${ARCH_SUMMARY} version=${VERSION:-untagged}"
exec docker buildx bake "$TARGET" "${BAKE_ARGS[@]}"
