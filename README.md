# RSOPHUS

A Rust graph-based nonlinear least-squares / SLAM library with Lie-group variables, sparse and incremental solvers, and optional Python bindings.

## Overview

RSOPHUS provides building blocks for factor-graph optimization on manifolds:

- **Lie groups / manifolds:** `SO2`, `SO3`, `SE2`, `SE3` types with exp/log, adjoint, and Jacobian utilities.
- **Graph optimization:** typed vertices and edges, residual/Jacobian evaluation, robust kernels.
- **Solvers:** sparse batch solver and Bayes-tree/iSAM2-style incremental solver (Gauss-Newton, Levenberg-Marquardt, Dogleg).
- **Autodiff + analytic edges:** dual-number autodiff support and analytic Jacobian implementations for built-in edge types.
- **I/O:** g2o-style graph parsing (`parse_to_solver` / options for unknown-tag handling).
- **Python bindings (optional):** `pymodule` feature for Lie/Jacobian testing surface via PyO3/maturin.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for module/layer structure and data flow.

## Quick start

A minimal SE2 pose-graph solve (based on `examples/simple_se2_solver/main.rs`):

```rust
use rsophus::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
use rsophus::lie_types::lie::{LieTrait, TangentW};
use rsophus::lie_types::se2::SE2;
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{LM, SolverTraits};
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::vertices::vertex::SE2Vertex;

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

More examples:

- `examples/simple_se2_solver/main.rs` — small SE2 graph solve
- `examples/custom_lie_group/main.rs` — custom additive Lie group (`R^6`) implementation

## Build

```bash
cargo build
```

The build is self-contained (no external system probing/linking in `build.rs`).

### MSRV

- **MSRV:** Rust **1.85** (edition 2024).
- CI includes a pinned Rust 1.85.0 job (`msrv (pinned)`).
- Newer stable Rust toolchains are also used in CI.

## Test

```bash
cargo test --lib
```

## Lint / checks

```bash
cargo fmt --all --check
cargo clippy --all-targets --locked
scripts/check_layering.bash
```

## Documentation

The documentation uses
[KaTeX](https://docs.rs/rustdoc-katex-demo/0.1.5/rustdoc_katex_demo/)
to render math equations. The HTML header is generated from `markdown.html`.

```bash
RUSTDOCFLAGS="--html-in-header markdown.html -D warnings" cargo doc --lib --no-deps
```

## Feature overview

| Feature | Default | Description |
|---|---:|---|
| *(default)* | yes | Core Rust library (Lie types, graph, edges, solvers, I/O). |
| `pymodule` | no | Python bindings via PyO3/maturin (`cdylib` support). Currently scoped as a Lie/Jacobian testing surface; requires a Python environment for build/use. |

## Python bindings (optional)

Python bindings are behind the `pymodule` feature.

```bash
python3 -m venv .venv
source .venv/bin/activate
maturin develop
```

## Notes

- Solver/graph APIs are fallible (`Result`-returning) and use validated constructors where applicable.
- Robust kernels use edge convention `chi2 = r^T * S * r` (un-halved) as kernel input.

## Solvers

Two solver backends are available:

| Capability | `SparseSolver` (`rsophus::solvers::sparse_solver`) | `BayesSolver` (`rsophus::solvers::bayes_solver`) |
|---|---|---|
| Algorithms | Gauss-Newton, Levenberg-Marquardt, Dogleg (`SolverTraits`) | Gauss-Newton, Levenberg-Marquardt, Dogleg (`SolverTraits`) |
| Factor kinds | Ordinary nonlinear factors only (linear/separator factors rejected) | Nonlinear factors + linear separator/marginal factors (iSAM2-style) |
| Ordering | METIS (default) / AMD (2D convenience) | Bayes-tree elimination order (incremental) |
| Best for | Batch/global solves on standard factor graphs | Incremental updates / relinearization |

**Enforcement:** `SparseSolver` validates the graph and rejects unsupported linear factors at construction (`new`/`with_ordering`), not only at solve time. `BayesSolver` validates graph structure at construction and manages linear separator factors internally.

## Extension points

### Using existing Lie groups

Use the wrapper API (`ManifoldW`, `TangentW`, `AlgebraW`) for ergonomic operations:

```rust
use rsophus::lie_types::lie::{ManifoldW, TangentW};
use rsophus::lie_types::matrix::SqMatrixTrait;
use rsophus::lie_types::se3::SE3;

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

### Adding a custom Lie group

To add a custom group, implement `LieTrait` for a scalar-generic type and choose a composition strategy:

- Define the manifold/tangent/algebra/point/jacobian associated types and dimension markers (`ODim`, `UDim`, `PtDim`, `PtODim`).
- Implement core maps: `log`, `exp`, `vee`, `hat`, Jacobians, and `adjoint`.
- Pick `CompositionT` (e.g. `CompositionAdditive` for Euclidean/additive groups; rigid groups use dedicated composition types).

For a complete, runnable example, see [`examples/custom_lie_group/main.rs`](examples/custom_lie_group/main.rs). For real implementations, see `src/lie_types/groups/` (`so3.rs`, `se2.rs`, `se3.rs`).

### Building a vertex

Vertices store an optimizable manifold value (and optional cached delta/storage depending on vertex type).

Common type aliases (from `rsophus::vertices::vertex` / prelude):

```rust
use rsophus::vertices::vertex::{
    SE2PtVertex, SE2Vertex, SE3PtVertex, SE3Vertex, SO3PtVertex, SO3Vertex,
};
```

- `LieVertex<T>`: Lie-manifold vertex type.
- `PointLieVertex<T>`: point vertex type for Lie-point factors.

### Building an edge

Edges connect one or more vertices and provide:

- a residual function,
- an analytic Jacobian (optional; autodiff can be used where supported).

The core edge type is `BaseEdge<...>` (`src/edges/edge.rs`). Built-in implementations live under `src/edges/impls/` (for example `binary_lie_between`, `unary_lie`, `pt_lie`, camera edges).

When implementing/using edges, keep vertex order consistent across residual blocks, Jacobian blocks, and vertex tuple types.
