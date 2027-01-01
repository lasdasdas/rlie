#!/usr/bin/env bash
set -euo pipefail

# Profile the multithreaded (`parallel`) sparse solver benchmark.
# Requires: cargo-flamegraph + perf.
# Uses the `profiling` Cargo profile (release + debug symbols).
# Optional: RAYON_NUM_THREADS=8 ./scripts/run_flamegraph_mt.bash
cargo flamegraph --profile profiling --features parallel --bench mt_solver -- \
  --warm-up-time 1 --measurement-time 2 --sample-size 10 --noplot
