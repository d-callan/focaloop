#!/usr/bin/env bash
set -euxo pipefail

export FOCALOOP_PORTABLE_ISA=1

"${PYTHON}" scripts/build_native.py \
    --prefix "${PREFIX}" \
    --target-platform "${target_platform:-}"

"${PYTHON}" -m pip install . --no-deps --no-build-isolation --no-cache-dir -vv
