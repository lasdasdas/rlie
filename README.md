# RLIE

A Rust factor-graph / nonlinear least-squares library for Lie-group SLAM: Lie types, sparse batch and incremental solvers, analytic + autodiff edges, g2o I/O, optional Python bindings.

## Quick start

Minimal SE2 pose-graph solve (`examples/simple_se2_solver/main.rs`):

```rust
use rlie::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
use rlie::lie_types::lie::{LieTrait, TangentW};
use rlie::lie_types::se2::SE2;
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{LM, SolverTraits};
use rlie::solvers::sparse_solver::SparseSolver;
use rlie::vertices::vertex::SE2Vertex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::default();

    // Two poses: anchor at identity, second is a noisy estimate.
    let v0 = graph.add_vertex(SE2Vertex::new(
        TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
        false, // fixed anchor
    ))?;
    let v1 = graph.add_vertex(SE2Vertex::new(
        TangentW::<SE2>::na_new([0.8, 0.2, 0.1]).eexp(),
        true,
    ))?;

    // Relative measurement: x1 relative to x0 is (1, 0, 0).
    let measurement = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    graph.add_edge(BetweenSE2EdgeAnalytic::try_new(
        measurement,
        (v0, v1),
        info,
    )?)?;

    let mut solver = SparseSolver::new(&mut graph)?;
    let _result = <SparseSolver<'_> as SolverTraits<LM>>::solve_default(&mut solver)?;
    println!("chi2 after: {:.6}", graph.chi2()?);
    Ok(())
}
```

More examples: `examples/custom_lie_group/main.rs` (custom additive group), `examples/custom_analytic_edge/main.rs` (analytic edge), `examples/ridiculous_between/main.rs` (binary edge).

## Features

`SO3`/`SE2`/`SE3` scalar-generic Lie types with `DualN` autodiff; typed vertices/edges and robust kernels; `SparseSolver` (batch GN/LM/Dogleg; `Ordering::AutoSelect` default, explicit `Amd`/`Metis`/`BlockMetis`); `BayesSolver` (incremental/Bayes-tree, supports linear separator factors); g2o parsing via `parse_to_solver`.

## Extension points

### Lie groups

```rust
use rlie::lie_types::lie::{ManifoldW, TangentW};
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::lie_types::se3::SE3;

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

Rust 1.85 (edition 2024).

```bash
cargo build
cargo test --lib
cargo fmt --all --check
cargo clippy --all-targets --locked
scripts/check_layering.bash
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
