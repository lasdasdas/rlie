#!/usr/bin/env bash
set -euo pipefail

# Profile a representative workload (requires: cargo-flamegraph + perf).
# Uses the `profiling` Cargo profile (release + debug symbols).
cargo flamegraph --profile profiling --bench solver_step -- --bench
