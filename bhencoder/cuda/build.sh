#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
NVCC="${NVCC:-}"
if [[ -z "$NVCC" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC="/usr/local/cuda/bin/nvcc"
  else
    echo "nvcc was not found" >&2
    exit 1
  fi
fi

ARCH="${CUDA_ARCH:-}"
if [[ -z "$ARCH" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
    if [[ "$CAP" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
      ARCH="sm_${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
    fi
  fi
fi
if [[ -z "$ARCH" ]]; then
  echo "CUDA architecture could not be detected" >&2
  exit 1
fi

"$NVCC" -O3 -shared -Xcompiler -fPIC -arch="$ARCH" \
  "$ROOT/kerr_geodesic.cu" -o "$ROOT/libkerr_geodesic.so"
printf '%s\n' "$ARCH" > "$ROOT/libkerr_geodesic.arch"
echo "built $ROOT/libkerr_geodesic.so for $ARCH"
