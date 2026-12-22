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

skip_cuda() {
  echo "$1"
  echo "Preview tracing will fall back to Gyoto."
  rm -f "$ROOT/libkerr_geodesic.so" "$ROOT/libkerr_geodesic.arch"
  exit 0
}

gpu_code=""
if command -v nvidia-smi >/dev/null 2>&1; then
  CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '[:space:]')"
  if [[ "$CAP" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
    gpu_code="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
  fi
fi

mapfile -t supported_codes < <("$NVCC" --list-gpu-code 2>/dev/null | sed -n 's/^sm_//p')
arch_supported() {
  local code="$1"
  local item
  for item in "${supported_codes[@]+"${supported_codes[@]}"}"; do
    if [[ "$item" == "$code" ]]; then
      return 0
    fi
  done
  return 1
}

newest_supported=""
for item in "${supported_codes[@]+"${supported_codes[@]}"}"; do
  if [[ -z "$newest_supported" || "$item" -gt "$newest_supported" ]]; then
    newest_supported="$item"
  fi
done
oldest_supported=""
for item in "${supported_codes[@]+"${supported_codes[@]}"}"; do
  if [[ -z "$oldest_supported" || "$item" -lt "$oldest_supported" ]]; then
    oldest_supported="$item"
  fi
done

ARCH="${CUDA_ARCH:-}"
NVCC_ARCH=""
if [[ -n "$ARCH" ]]; then
  requested="${ARCH#sm_}"
  requested="${requested#compute_}"
  if [[ ${#supported_codes[@]} -eq 0 ]] || arch_supported "$requested"; then
    NVCC_ARCH="sm_${requested}"
  else
    echo "CUDA_ARCH=$ARCH is not supported by this nvcc."
    ARCH=""
  fi
fi

if [[ -z "$NVCC_ARCH" ]]; then
  if [[ -z "$gpu_code" ]]; then
    echo "CUDA architecture could not be detected" >&2
    exit 1
  fi
  if [[ ${#supported_codes[@]} -eq 0 ]] || arch_supported "$gpu_code"; then
    NVCC_ARCH="sm_${gpu_code}"
  elif [[ -n "$newest_supported" && "$gpu_code" -gt "$newest_supported" ]]; then
    # Newer GPU than this toolkit: emit PTX and let the driver JIT it.
    NVCC_ARCH="compute_${newest_supported}"
  else
    skip_cuda "This nvcc cannot target GPU architecture sm_${gpu_code} (supported: sm_${oldest_supported} through sm_${newest_supported})."
  fi
fi

"$NVCC" -O3 -shared -Xcompiler -fPIC -arch="$NVCC_ARCH" \
  "$ROOT/kerr_geodesic.cu" -o "$ROOT/libkerr_geodesic.so"
printf '%s\n' "$NVCC_ARCH" > "$ROOT/libkerr_geodesic.arch"
echo "built $ROOT/libkerr_geodesic.so for $NVCC_ARCH"
