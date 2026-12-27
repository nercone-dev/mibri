#!/bin/sh
# Runs the tests twice: once to note the kernels they use, and once with these
# kernels compiled into the tests. The second run fails for each kernel that is
# missing. MIBRI_BACKEND limits both to one backend.
#
#     tests/precompiled.sh [directory for the kernels and the second build]
set -eu
directory=${1:-target/precompiled}
mkdir -p "$directory"
directory=$(cd "$directory" && pwd)
MIBRI_TEST_RECORD="$directory/kernels" cargo test --tests
# Kernels are a part of the tests here, and slow without optimization.
MIBRI_TEST_KERNELS="$directory/kernels" \
RUSTFLAGS="${RUSTFLAGS:-} --cfg mibri_precompiled" \
CARGO_TARGET_DIR="$directory/target" \
CARGO_PROFILE_TEST_OPT_LEVEL=2 \
CARGO_PROFILE_TEST_DEBUG=0 \
    cargo test --tests --no-fail-fast
