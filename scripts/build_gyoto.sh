#!/usr/bin/env bash
# Build the local Gyoto tree and install it into the active conda/micromamba environment.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYOTO="$ROOT/Gyoto"
PREFIX="${CONDA_PREFIX:-}"

if [[ -z "$PREFIX" ]]; then
  echo "Activate the Game-BHEncoder environment before building Gyoto." >&2
  exit 1
fi
if [[ ! -x "$GYOTO/configure" ]]; then
  echo "Gyoto source is missing at $GYOTO" >&2
  exit 1
fi

if [[ -x /usr/bin/gcc && -x /usr/bin/g++ ]]; then
  CC=/usr/bin/gcc
  CXX=/usr/bin/g++
else
  CC="${CC:-gcc}"
  CXX="${CXX:-g++}"
fi

PYTHON="$PREFIX/bin/python"
PYTHON_CONFIG="$PREFIX/bin/python3-config"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 2)}"

export CC CXX
export CPPFLAGS="-I$PREFIX/include ${CPPFLAGS:-}"
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib ${LDFLAGS:-}"
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export PATH="$PREFIX/bin:$PATH"

cd "$GYOTO"
if ! "$PYTHON" -c "import gyoto" >/dev/null 2>&1; then
  make -C python clean >/dev/null 2>&1 || true
fi
./configure \
  --prefix="$PREFIX" \
  --without-lorene \
  --without-mpi \
  --disable-yorick \
  PYTHON="$PYTHON" \
  PYTHON_CONFIG="$PYTHON_CONFIG"

make -j"$JOBS"
make install

"$PYTHON" -c "import gyoto; print('Gyoto installed in', gyoto.__file__)"
