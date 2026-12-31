# Architecture

## Overview

RSOPHUS is organized as a small set of layers: Lie/math primitives at the bottom, graph/edge abstractions in the middle, and solver/I/O surfaces on top.

## Module/layer diagram

```text
                          +----------------------+
                          |      User code       |
                          | examples / tests /   |
                          |      Python API      |
                          +----------+-----------+
                                     |
          +--------------------------+--------------------------+
          |                          |                          |
+---------v---------+     +----------v-----------+    +---------v----------+
|    io/ (g2o)      |     |   prelude / lib.rs   |    |   py.rs (optional) |
| parse_to_solver   |     |   public re-exports  |    |  pymodule feature  |
+---------+---------+     +----------+-----------+    +---------+----------+
          |                          |                          |
          +-------------+------------+--------------------------+
                        |
              +---------v----------+
              |  solvers/graph/    |
              | graph storage,     |
              | validation, eval   |
              +----+----------+----+
                   |          |
      +------------v--+    +--v----------------+
      | solvers/      |    | solvers/          |
      | sparse/       |    | bayes/            |
      | batch GN/LM/  |    | incremental GN/LM/|
      | Dogleg        |    | Dogleg            |
      +-------+-------+    +---------+---------+
              \                    /
               \                  /
                +--------v-------+
                |  edges/        |
                | residuals,     |
                | analytic/dual  |
                | jacobians      |
                +---+--------+---+
                    |        |
         +----------v--+  +--v-----------+
         | vertices/   |  | kernels/     |
         | typed IDs,  |  | L2/Huber/... |
         | vertex state|  | robust costs |
         +------+------+  +--------------+
                |
       +--------v---------+
       | lie_types/       |
       | scalar/dual,     |
       | Lie groups,      |
       | wrappers         |
       +------------------+
```

## Layers

- `lie_types/`: scalar/dual math, Lie groups, wrappers (`ManifoldW`, `TangentW`, etc.).
- `vertices/`: vertex storage and typed vertex IDs (`VertexId<V>`), point/camera vertices.
- `edges/`: edge traits, Jacobian tuples/vertex tuples, analytic/autodiff edge impls.
- `kernels/`: robust kernel implementations (e.g. L2, Huber) and robust cost weighting.
- `solvers/graph/`: factor graph storage, validation, topology, evaluation.
- `solvers/sparse/`: sparse assembly/workspace and GN/LM/Dogleg batch solver.
- `solvers/bayes/`: Bayes-tree/iSAM2-style incremental solver.
- `io/`: g2o-like parsing (registry + typed handlers).
- `prelude.rs`: convenience re-exports for common types.
- `py.rs` (feature `pymodule`): Python Lie/Jacobian testing surface.

## Data flow

1. Build a graph with typed vertices and edges.
2. Linearize factors (analytic or dual autodiff) to residual/Jacobian blocks.
3. Solve with the sparse batch backend or the Bayes incremental backend.
4. Apply manifold updates (`delta_update`) to vertices.

## Notes

- Graph owns vertices/edges as trait objects; typed IDs/handles are used at API boundaries.
- Sparse and Bayes share solver traits/options but have different factor support.
- `SparseSolver` rejects unsupported linear/separator factors at construction; `BayesSolver` supports nonlinear + linear separator/marginal factors used internally.

## D5 note: `BaseEdge` generic-parameter reduction (stable Rust)

`BaseEdge` currently has six generic parameters:

`BaseEdge<T, I, const ARITY: usize, JacobianTypes, VertexTypes, Marker>`

where `Marker = (Mode, Kind)` already bundles the Jacobian mode and edge kind
(previous reduction), and the remaining bounds are:
- `JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>`
- `VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>`

### Prototype / evaluation (stable Rust)

- **Collapse `ARITY` into an associated const on `VertexTuple`**: blocked on
  stable because associated consts cannot be used as const-generic arguments in
  the positions required here (`JacobianArity<ARITY>`, `[usize; ARITY]`, and
  tuple impl bounds). This needs `generic_const_exprs` / stronger const-generic
  support (unstable).
- **Derive `JacobianTypes` from `VertexTypes`**: blocked because Jacobian block
  types depend on residual dimension as well as per-vertex tangent sizes
  (`ResidualJacobianT<S, V>` is a per-vertex associated type), so there is no
  stable way to compute a heterogeneous tuple type from `(Residual, VertexTuple)`
  without naming it.
- **Move `I`/`T` to associated types**: possible in isolation, but it harms the
  current constructor/alias ergonomics (call sites would need trait-object or
  fully qualified associated-type selection) and does not remove the
  arity/Jacobian/Vertex tuple parameters that dominate the signature.
- **Wrapper struct / type alias**: can hide parameters behind family aliases
  (`BinaryEdge`, `UnaryEdge`, etc.), but does not reduce the underlying
  `BaseEdge` parameter list.

### Decision

Keep the current `BaseEdge<T, I, const ARITY, JacobianTypes, VertexTypes, Marker>`
shape on stable Rust. The `(Mode, Kind)` marker bundling is the low-risk
reduction already applied; further reduction should be revisited when Rust
supports associated consts in const-generic positions or when a breaking API
redesign of edge aliases is scheduled.

### D7 — Unsafe escape hatch decision (keep `ForceInto` / `ForceIntoRef`, documented and tested)

`src/lie_types/force_into.rs` (re-exported at `src/lie_types/lie.rs`) stays
public as a low-level marker re-tagging escape hatch: there are no internal
callers, but external users defining custom Lie markers may need to reuse an
existing payload across markers without copying, so removal would break that
use case without improving internal safety.

Decision details:

- There is no public `unsafe fn`. The single `unsafe` operation in the public
  API is the layout-preserving pointer cast inside `ForceIntoRef::finto`, with
  `# Safety` documentation on the trait and method plus a full `SAFETY` proof
  at the cast (`#[repr(transparent)]` over `T`, zero-sized `PhantomData`,
  identical layout/alignment/valid bit patterns, preserved pointer provenance
  and lifetime `'a`, shared-reference-only aliasing).
- The *semantic* contract — target marker invariants (e.g. rotation
  orthogonality, unit quaternion, homogeneous padding) must hold for the
  stored value — belongs to the caller and is documented on `ForceIntoRef`.
- Dedicated unit tests in `src/lie_types/force_into.rs` cover the transparent
  layout, owned/ref `ForceInto`, shared-allocation identity of `ForceIntoRef`,
  and dual-number payload preservation.
- `cargo geiger` could not produce a full report in this offline environment
  (`portable-atomic-util v0.2.6` unavailable for `--all-targets` deps; full run
  aborted on a missing `integration/ridiculous_between.rs` path). Manual audit
  of all 8 `unsafe` blocks in `src/` found 1 in the documented/tested escape
  hatch, 1 in `F64View for DualN<N>` (`src/lie_types/scalar.rs`, guarded by
  `#[repr(C)]` layout const assertions and a `SAFETY` comment), and 6 private
  faer/METIS/AMD FFI blocks in `src/solvers/sparse/workspace.rs` with local
  `SAFETY` justifications. None expose an unproven public unsafe API.

### D8 — Scalar boundary contract and `f64`-only solver/IO decision

Boundary architecture:

1. **Generic Lie math** (`src/lie_types/scalar.rs`, `matrix.rs`, `lie.rs`):
   `LieScalar` (arithmetic + transcendental), `RealLift`, `RealPart`,
   `ScalarMatrix::With<S>`, `LieTrait::Of<S>`, and `SHAPE_CONTRACT` define
   scalar-generic formulas with no strided-f64 layout requirement. Implemented
   for `f64` and `DualN<N>`; `TypedEdge::eval<S>` is scalar-generic over
   `LieScalar + RealLift + RealPart`.
2. **f64 interop boundary**: `F64View` gives borrowed strided f64 views
   (stride 1 for `f64`, `1 + N` for `DualN<N>`); `ToDMatrix` /
   `FromDMatrix` / `DMatrixViewF64Dyn` / `RealNorm` convert or observe storage
   at the solver and IO edge. `DualN<N>` layout is guarded by compile-time
   size/align/offset assertions.
3. **Solver / IO boundary (f64-only)**: `EdgeTraitBase`, `EdgeEvaluateTrait`,
   and `ComputeJacobianTrait` are object-safe and return `DVector<f64>`,
   `DMatrix<f64>`, and `DMatrixViewF64Dyn<'_>`; `Graph`, `Kernel`,
   `SparseSolver`, `BayesSolver`, GN/LM/Dogleg options, and g2o parsing/workspace
   storage are `f64`-typed. Residual evaluation lifts to `f64`, autodiff
   linearization projects `DualN<DEFAULT_DUAL_LANES>` Jacobians to `f64` views,
   and `faer` performs `f64` sparse Cholesky.

Known residual coupling: `LieTrait` storage still bounds `FromDMatrix +
RealNorm`. These are f64 construction/observation traits used by vertex
storage (`src/vertices/vertex.rs`), `JacobianEntry`, and IO handlers; fully
removing them from `LieTrait` requires propagating explicit bounds through
those consumers and is left for a broader refactor rather than this
documentation pass.

**Decision:** keep the solver and IO stack `f64`-only; scalar-genericity is
retained for Lie algebra and autodiff. Rationale: the object-safe
`dyn EdgeTrait` boundary relies on one concrete dynamic f64 view type for
zero-copy heterogeneous factor assembly; the sparse Cholesky/ordering backend,
robust kernels, solver tolerances, and g2o format are f64-based; `DualN<N>`
derivative lanes are f64, so the AD Jacobian path is f64 anyway; and f64
precision is important for ill-conditioned SLAM/BA linear systems. A working
`f32` solver would require an `f32` `LieScalar`/`RealLift`/`RealPart`/`F64View`
family, generic `ToDMatrix`/`FromDMatrix`, generic kernels and edge/vertex
trait objects (or a duplicated solver stack), and generic IO — a broad API
break out of proportion to the benefit. Re-evaluate if a concrete non-f64
consumer requirement appears.

## Migration notes

- **`ScalarMatrix` breaking change (shape bounds):** `ScalarMatrix` now requires associated types `Rows` and `Cols` (type-level dimensions used to tie storage shapes to `LieTrait` size markers). Downstream implementations must define them, for example:

  ```rust
  type Rows = na::Const<3>;
  type Cols = na::Const<1>;
  ```

- `ScalarMatrix::NROWS`/`NCOLS` are derived from `Rows`/`Cols` (`<Rows as DimName>::DIM` / `<Cols as DimName>::DIM`). `MatrixTrait::nrows()`/`ncols()` remain independent runtime methods, so custom implementations should keep runtime dimensions consistent with the type-level `Rows`/`Cols`.
