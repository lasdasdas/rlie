# rlie

A Rust factor-graph / nonlinear least-squares library for Lie-group SLAM: Lie types, sparse batch and incremental solvers, analytic + autodiff edges, g2o I/O, optional Python bindings.

## Quick start

Runnable minimal SE2 pose-graph solve (source of truth: `examples/simple_se2_solver/main.rs`):

```bash
cargo run --example simple_se2_solver
```

More examples: `examples/custom_lie_group/main.rs` (custom additive group), `examples/custom_analytic_edge/main.rs` (analytic edge), `examples/ridiculous_between/main.rs` (binary edge).

## Features

`SO3`/`SE2`/`SE3` scalar-generic Lie types with `DualN` autodiff; typed vertices/edges and robust kernels; `SparseSolver` (batch GN/LM/Dogleg; `Ordering::Auto` default selecting METIS for large regular grid-like graphs and AMD otherwise, plus explicit `Amd`/`Metis`/`BlockMetis`/`BlockAmd`/`BlockColamd`); `BayesSolver` (incremental/Bayes-tree, supports linear separator factors); g2o parsing via `parse_to_solver`.

## Extension points

### Lie groups

```rust
use rlie::lie_types::lie::{ManifoldW, TangentW};
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::lie_types::groups::se3::SE3;

// Identity element (group manifold value)
let x = ManifoldW::<SE3>::identity();

// Minimal tangent vector [tx, ty, tz, rx, ry, rz] (optimization coordinates)
let delta = TangentW::<SE3>::na_new([0.1, 0.0, 0.0, 0.0, 0.0, 0.1]);

// Exponential map: tangent -> manifold (retraction step)
let dx = delta.eexp();

// Apply an on-manifold update: x <- x * Exp(delta)
let mut y = x;
y.delta_update(delta);

// Log map back to tangent coordinates
let y_log = y.llog();

// Algebra (hat/vee) representation
let omega = delta.hat();      // Tangent -> Algebra
let v = omega.vee();          // Algebra -> Tangent

// Jacobians / adjoint
let jl = delta.left_jacobian();
let jr = delta.right_jacobian();
let ad = y.adjoint();
let _ = (dx, y_log, v, jl, jr, ad);
```

Full custom group: `examples/custom_lie_group/main.rs`; built-in groups: `src/lie_types/groups/`.

### Vertices

```rust
use rlie::vertices::vertex::{
    SE2PtVertex, SE2Vertex, SE3PtVertex, SE3Vertex, SO3PtVertex, SO3Vertex,
};
```

`LieVertex<T>` is a Lie-manifold vertex; `PointLieVertex<T>` is a point vertex.

### Edges

`BaseEdge<...>` lives in `src/edges/edge.rs`, built-ins are in `src/edges/impls/`.

## Build and test

Rust 1.101 (edition 2024).

```bash
cargo build
cargo test --lib
cargo test --all-targets --features integration
cargo fmt --all --check
cargo clippy --all-targets --features integration
```

Docs use [KaTeX](https://docs.rs/rustdoc-katex-demo/0.1.5/rustdoc_katex_demo/) via `markdown.html`:

```bash
RUSTDOCFLAGS="--html-in-header markdown.html -D warnings" cargo doc --lib --no-deps
```

Python bindings (`pymodule` feature):

```bash
python3 -m venv .venv && source .venv/bin/activate
maturin develop
```

Notes: graph/solver APIs are fallible (`Result`) and validate inputs; robust-kernel `chi2` uses un-halved `r^T S r`.

## Acknowledgements

- Benchmarking framework and harness: [factrs](https://github.com/rpl-cmu/factrs) / `factrs-bench` by Easton Potokar and contributors.
- The `testdata/g2o/` datasets are not mine, most come from Luca Carlone's g2o/SLAM benchmark corpus. Thanks to Luca Carlone and the dataset authors.

## References

- [A micro Lie theory for state estimation in robotics](https://arxiv.org/abs/1812.01537) — Joan Solà, Jeremie Deray, Dinesh Atchuthan (2021), arXiv:1812.01537 [cs.RO]
- [A tutorial on $\mathbf{SE}(3)$ transformation parameterizations and on-manifold optimization](https://arxiv.org/abs/2103.15980) — José Luis Blanco-Claraco (2022), arXiv:2103.15980 [cs.RO]
- [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508) — Joan Solà (2017), arXiv:1711.02508 [cs.RO]
- [Notes on Various Errors and Jacobian Derivations for SLAM](https://arxiv.org/abs/2406.06422) — Gyubeom Im (2024), arXiv:2406.06422 [cs.RO]
- [A Tutorial on Graph-Based SLAM](http://ais.informatik.uni-freiburg.de/teaching/ws11/robotics2/pdfs/ls-slam-tutorial.pdf) — Giorgio Grisetti, Rainer Kümmerle, Cyrill Stachniss, Wolfram Burgard
- [State Estimation for Robotics: Second Edition](https://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser24.pdf) — T. D. Barfoot (2024), Cambridge University Press
- [Lecture 13: Variable Elimination Algorithm](https://cs.uwaterloo.ca/~a23gao/cs486686_f21/lecture_notes/Lecture_13_on_Variable_Elimination_Algorithm.pdf) — Alice Gao
- [Factor Graphs for Robot Perception](https://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf) — Frank Dellaert, Michael Kaess
- [SLAM Handbook: From Localization and Mapping to Spatial Intelligence](https://asrl.utias.utoronto.ca/~tdb/slam/slamhandbook.pdf) — Luca Carlone, Ayoung Kim, Timothy Barfoot, Daniel Cremers, Frank Dellaert
- [A brief introduction to Factor Graphs](https://ingmec.ual.es/~jlblanco/papers/2020-introduction-factor-graphs_JLBlanco.pdf) — José Luis Blanco Claraco
- [g2o: A General Framework for Graph Optimization](https://mengwenhe-cmu.github.io/Reading-Reports/Research/Localization/Graph_Optimization/g2o_A_General_Framework_for_Graph_Optimization/paper.pdf) — Rainer Kümmerle, Giorgio Grisetti, Hauke Strasdat, Kurt Konolige, Wolfram Burgard
- [The Bayes Tree: An Algorithmic Foundation for Probabilistic Robot Mapping](https://dellaert.github.io/files/Kaess10wafr.pdf) — Michael Kaess, Viorela Ila, Richard Roberts, Frank Dellaert

## Related Projects

- [GTSAM](https://github.com/borglab/gtsam)
- [g2o](https://github.com/RainerKuemmerle/g2o)
- [Sophus](https://github.com/strasdat/sophus)
