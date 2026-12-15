#!/bin/bash
# About:
#     End-to-end check of the artifact without a GPU: makes a virtual environment with the pinned packages, runs the unit
#     tests of the harness, then rebuilds the reported tables and checks every poster number (scripts/verify_artifact.py).
# Run Instructions (Linux, Python 3.11 or 3.12, internet for pip; about 2 cores and 4 GB of memory):
#     bash verify.sh
#     PYTHON=python3.12 bash verify.sh      # choose the interpreter for the virtual environment
#     NO_VENV=1 bash verify.sh              # use the active environment as it is
# Generates:
#     .venv-verify/, verify_out/. Exit status 0 only if every check passes.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ -z "${NO_VENV:-}" ]; then
    "$PY" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 or newer is needed, set PYTHON=..."'
    [ -x .venv-verify/bin/python ] || "$PY" -m venv .venv-verify
    PY="$PWD/.venv-verify/bin/python"
    "$PY" -m pip install --quiet --disable-pip-version-check -r environment/requirements-verify.txt
fi
"$PY" --version
echo "== unit tests"
tests=0; "$PY" -m pytest -q || tests=$?
results=0; "$PY" scripts/verify_artifact.py || results=$?   # the results check runs even if a unit test fails
echo "unit tests: $([ $tests = 0 ] && echo PASS || echo FAIL), results: $([ $results = 0 ] && echo PASS || echo FAIL)"
[ $tests = 0 ] && [ $results = 0 ]
