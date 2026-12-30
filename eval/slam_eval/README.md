# slam_eval (archived harness)

`ba_compare.rs` was an experimental rsophus-vs-slamkit BA comparison harness.
It is currently archived (`src/bin/ba_compare.rs.archived`) because it is not
wired into CI and drifted from current rsophus APIs.

To revive it, update imports to current rsophus edge/solver paths and verify
against the pinned `slamkit-rs` version.
