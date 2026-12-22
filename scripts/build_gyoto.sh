#!/usr/bin/env bash
# Build the local Gyoto tree and install it into the active conda/micromamba environment.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GYOTO="$ROOT/Gyoto"
PREFIX="${CONDA_PREFIX:-}"

if [[ -z "$PREFIX" ]] && command -v python >/dev/null 2>&1; then
  PREFIX="$(python -c 'import sys; print(sys.prefix)')"
fi
if [[ -z "$PREFIX" ]]; then
  echo "Activate the Game-BHEncoder environment before building Gyoto." >&2
  echo "Run make env, then make build." >&2
  exit 1
fi
if [[ ! -x "$GYOTO/configure" ]]; then
  echo "Gyoto source is missing at $GYOTO" >&2
  exit 1
fi
if [[ ! -f "$PREFIX/include/boost/version.hpp" ]]; then
  echo "Boost headers were not found in $PREFIX/include." >&2
  echo "Gyoto needs Boost >= 1.65.0 from the Game-BHEncoder environment." >&2
  echo "Run make env, then make build." >&2
  exit 1
fi

# git clone does not preserve timestamps. If configure.ac or an m4 file
# looks newer than aclocal.m4, make tries to rerun aclocal-1.17.
touch_generated_autotools() {
  find "$GYOTO" \( \
    -name Makefile.in -o \
    -name aclocal.m4 -o \
    -name configure -o \
    -name config.h.in -o \
    -name ltmain.sh \
  \) -exec touch {} +
}
touch_generated_autotools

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
export BOOST_ROOT="$PREFIX"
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
  --with-boost="$PREFIX" \
  --without-lorene \
  --without-mpi \
  --disable-yorick \
  PYTHON="$PYTHON" \
  PYTHON_CONFIG="$PYTHON_CONFIG"

make -j"$JOBS"
make install

"$PYTHON" -c "import gyoto; print('Gyoto installed in', gyoto.__file__)"
