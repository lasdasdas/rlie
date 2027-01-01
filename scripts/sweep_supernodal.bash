#!/usr/bin/env bash
set -euo pipefail

# Sweep faer supernodal relaxation schedules on the sparse batch solver.
# Build first: cargo build --release --features parallel --example parallel_bench
# Override dataset/ordering/iterations as needed.
BIN="${CARGO_TARGET_DIR:-target}/release/examples/parallel_bench"
DATASET="${1:-testdata/g2o/torus3D.g2o}"
ALGORITHM="${2:-lm}"
ORDERING="${3:-blockcolamd}"
ITERATIONS="${4:-2}"

for preset in default tight loose none all1; do
  echo "=== relax=$preset dataset=$DATASET ordering=$ORDERING ==="
  RLIE_PROFILE=1 RLIE_SUPERNODAL_RELAX="$preset" \
    RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-8}" \
    "$BIN" --dataset "$DATASET" --algorithm "$ALGORITHM" \
      --ordering "$ORDERING" --repeats 2 --max-iterations "$ITERATIONS" 2>&1 \
    | grep -E 'faer solve: factorize|median_ms:|status:'
done
