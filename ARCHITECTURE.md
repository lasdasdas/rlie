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
