#!/usr/bin/env bash
# Run all algorithm .py targets in this directory, or a single named one.
#
# Usage:
#     ./src/runall.sh            # run every algorithm
#     ./src/runall.sh grover     # run just src/grover.py
#
# The algorithms import via "from src.lib import ...", so they must be run as
# modules (python -m src.<name>) from the repo root, with src/lib on
# PYTHONPATH so that "import libxgates" resolves to the compiled extension.
#
# This script does not use Bazel. On first run it builds the accelerated
# library src/lib/libxgates.so via ../make_libxgates.sh. All code also runs
# without the library, just about 10x+ slower.

set -u

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SRC_DIR}/.." && pwd)"

# Choose the interpreter: $PYTHON if set, else the active virtualenv, else a
# .venv in the repo or in its parent directory, else python3 on PATH. Export
# PYTHON so make_libxgates.sh uses the same interpreter.
PY="${PYTHON:-}"
if [[ -z "${PY}" && -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PY="${VIRTUAL_ENV}/bin/python"
fi
for venv in "${REPO_ROOT}/.venv" "${REPO_ROOT}/../.venv"; do
    if [[ -z "${PY}" && -x "${venv}/bin/python" ]]; then
        PY="${venv}/bin/python"
    fi
done
if [[ -z "${PY}" ]]; then
    PY="$(command -v python3)"
fi
export PYTHON="${PY}"
echo "Python : ${PY}"

if ! "${PY}" -c 'import absl, numpy, scipy' 2>/dev/null; then
    echo "error: ${PY} lacks absl-py, numpy or scipy. Set up a virtualenv:" >&2
    echo "    python3 -m venv .venv && .venv/bin/pip install absl-py numpy scipy" >&2
    exit 1
fi

# Make "import libxgates" work; harmless if the .so is absent.
export PYTHONPATH="${SRC_DIR}/lib${PYTHONPATH:+:${PYTHONPATH}}"

# Threads used by libxgates per gate application (see src/lib/xgates.cc).
# Defaults to 4; override with e.g. XGATES_PARALLEL=8 ./src/runall.sh.
export XGATES_PARALLEL="${XGATES_PARALLEL:-4}"
echo "Threads: ${XGATES_PARALLEL} (XGATES_PARALLEL)"

# Build the accelerated library on first run (best effort). Algorithms still
# run via the Python fallback if the build fails.
if [[ ! -f "${SRC_DIR}/lib/libxgates.so" ]]; then
    echo "Building accelerated library (src/lib/libxgates.so) ..."
    if ! "${REPO_ROOT}/make_libxgates.sh"; then
        echo "*** NOTE: could not build libxgates.so.                    ***"
        echo "*** Algorithms will use the slower Python fallback.        ***"
    fi
fi

# An optional argument runs just that one algorithm, e.g.
#     ./src/runall.sh grover
# The argument is the algorithm name without the .py extension or 'src.' prefix.
TARGET="${1:-}"
if [[ -n "${TARGET}" ]]; then
    TARGET="$(basename "${TARGET}" .py)"   # tolerate 'grover.py' too
    if [[ ! -f "${SRC_DIR}/${TARGET}.py" ]]; then
        echo "*** No such algorithm: '${TARGET}' (expected ${SRC_DIR}/${TARGET}.py)" >&2
        exit 1
    fi
    echo
    echo "--- [${TARGET}.py] ------------------------"
    ( cd "${REPO_ROOT}" && "${PY}" -m "src.${TARGET}" )
    exit $?
fi

#
# With no argument, iterate over all algorithm files (sorted), skipping unit
# tests, and run each as a module from the repo root.
#
for path in $(ls -1 "${SRC_DIR}"/*.py | sort); do
    base="$(basename "${path}" .py)"
    [[ "${base}" == *_test ]] && continue
    echo
    echo "--- [${base}.py] ------------------------"
    ( cd "${REPO_ROOT}" && "${PY}" -m "src.${base}" ) || exit 1
done
