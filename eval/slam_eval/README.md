# slam_eval (retired)

This directory previously held an experimental monocular BA comparison harness
(`slamkit_run` + `ba_compare`) that compared rsophus against `slamkit-rs` on a
slamkit-produced map.

## Status: retired

The harness was removed (formally retired) because it:

- drifted from current rsophus graph/edge/solver APIs,
- depended on a pinned external `slamkit-rs` version and local map artifacts,
- was not wired into CI and had no reproducible, in-repo benchmark input.

The last implementation is available in git history if a revival is needed.

## Revival notes

If this comparison is revived, do it as an explicit, maintained benchmark:

1. Restore the harness from git history (or reimplement it) against current
   rsophus APIs (`edges`, vertex/solver construction, and LM solve path).
2. Pin/verify the `slamkit-rs` dependency and document the required map/input
   artifact.
3. Add a runnable manual/nightly command and record expected results.
4. Do **not** keep a separate `eval/slam_eval/Cargo.lock` in the repository;
   this retired directory intentionally contains no lockfile.

There is currently no BA comparison command shipped from this repository.
