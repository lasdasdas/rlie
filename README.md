# RSOPHUS

A Rust graph SLAM library.

## Build

```bash
cargo build
```

The build is self-contained (no external system probing/linking in `build.rs`).

## Test

```bash
cargo test --lib
```

## Lint / checks

```bash
cargo fmt --check
cargo clippy --lib
scripts/check_layering.bash
```

## Documentation

The documentation uses
[katex](https://docs.rs/rustdoc-katex-demo/0.1.5/rustdoc_katex_demo/)
to render math equations. The HTML header is generated from `markdown.html`.

```bash
RUSTDOCFLAGS="--html-in-header markdown.html" cargo doc --lib --no-deps
```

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

# Building your first Lie Group

To define a new Lie Group you need to define the subcomponents.

```
ManifoldT : Group element in manifold space. 
TangentT  : Tangent vector on this group in tangent space.
AlgebraT  : Lie algebra matrix of the group in tangent space.
PointT    : The point element on which the group can perform an action.
```

Jacobians are also defined here:

```
JacobianT               : Jacobian of a perturbation in tangent space w.r.t. another tangent space.
ActJacobianManifoldT    : Jacobian of the group action w.r.t. a tangent-space perturbation of the manifold.
ActJacobianPointT       : Jacobian of the group action w.r.t. a perturbation of the point.
```

Once your types are assigned you pick a composition strategy for the group action.
For additive/Euclidean groups use `CompositionAdditive`; rigid groups use their
dedicated composition types (e.g. `CompositionSE3`).

```rust
type CompositionT = CompositionAdditive;
```

Now, although it is already inferred, you need to specify some extra constants for computation purposes:

```

    type ODim: na::DimName;  /// Optimization/tangent dimension marker.
    type UDim: na::DimName; /// Underlying parameterization dimension marker.
    type PtDim: na::DimName; /// Point storage dimension marker.
    type PtODim: na::DimName; /// Optimizable point dimension marker.
```

Now we can start defining the core transformations by implementing the critical functions of the trait.

```
    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self>;
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self>;
    fn right_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(&-*a)
    }
    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self>;
    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self>;
    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self>;
    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self>;
    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self>;
```

These functions are not the most ergonomic to use. The wrapper method API is therefore recommended when using this library:

## Example: creating and using Lie group values (SE3)

```rust
use rsophus::lie_types::lie::{ManifoldW, TangentW};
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

# Building a vertex from scratch

Build a vertex with:

```
T         : Manifold type of internal optimization.
Q         : Delta cache, used in solver. Will update T.delta_update(Q).
StorageT  : Optional non-optimizable information storage.
MarkerT   : Mandatory marker type. Must be unique; define your own.
```

And some helpers:

```
 LieVertex<T: LieTrait>       : Automatically defines Lie Manifold vertex type.
 PointLieVertex<T:  LieTrait> : Automatically defines a Lie Point Vertex type.

e.g.



pub type SE2Vertex = LieVertex<SE2>;
pub type SE3Vertex = LieVertex<SE3>;
pub type SO3Vertex = LieVertex<SO3>;

pub type SE2PtVertex = PointLieVertex<SE2>;
pub type SE3PtVertex = PointLieVertex<SE3>;
pub type SO3PtVertex = PointLieVertex<SO3>;


```

# Building an edge from scratch

Edges join multiple vertices and must provide:

- A residual function.
- Optionally an analytic Jacobian method (otherwise autodiff is used).

```rust
pub struct BaseEdge<
    T,
    I,
    const ARITY: usize,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY>,
    Mode: JacobianMode,
    KindMarker: Copy + Send + Sync + 'static,
> { /* ... */ }
```

- `T`: edge measurement/data.
- `I`: information matrix type.
- `ARITY`: number of vertices connected by this edge.
- `JacobianTypes`: tuple of Jacobian block types (one per vertex), in vertex order.
- `VertexTypes`: tuple of expected vertex types (one per vertex slot), in vertex order.
- `Mode`: Jacobian mode (`Analytic` or `Autodiff`).
- `KindMarker`: edge-family marker type.

# Solvers

Two solver backends are available:

| Capability | `SparseSolver` (`rsophus::solvers::sparse_solver`) | `BayesSolver` (`rsophus::solvers::bayes_solver`) |
|---|---|---|
| Algorithms | Gauss-Newton, Levenberg-Marquardt, Dogleg (`SolverTraits`) | Gauss-Newton, Levenberg-Marquardt, Dogleg (`SolverTraits`) |
| Factor kinds | Ordinary nonlinear factors only (linear/separator factors rejected) | Nonlinear factors + linear separator/marginal factors (iSAM2-style) |
| Ordering | METIS (default) / AMD (2D convenience) | Bayes-tree elimination order (incremental) |
| Best for | Batch/global solves on standard factor graphs | Incremental updates / relinearization |

**Enforcement:** `SparseSolver` validates the graph and rejects unsupported linear factors at construction (`new`/`with_ordering`), not only at solve time. `BayesSolver` validates graph structure at construction and manages linear separator factors internally.

There are also several optimization methods:

- Gauss-Newton
- Levenberg-Maruadt.
