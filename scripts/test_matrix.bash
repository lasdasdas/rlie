#!/usr/bin/env bash
set -euo pipefail

# CPU validation matrix for rlie.
#
# Environment:
#   CARGO_BUILD_JOBS  cargo parallelism (default: 1)
#   CARGO_JOBS_FLAG   cargo -j value (default: ${CARGO_BUILD_JOBS})

export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-1}"
JOBS="${CARGO_JOBS_FLAG:-${CARGO_BUILD_JOBS}}"

run() {
  echo
  echo "==> $*"
  "$@"
}

run cargo fmt --all -- --check

for args in \
  "--lib" \
  "--lib --no-default-features" \
  "--lib --features par-factors" \
  "--lib --features par-scatter" \
  "--lib --features parallel"; do
  # shellcheck disable=SC2086
  run cargo test ${args} -j "$JOBS"
done

run cargo test --features integration --tests -j "$JOBS"
run cargo clippy --all-targets --features integration -- -D warnings

echo
echo "ok: test matrix passed"
