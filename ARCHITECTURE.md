# Architecture

## Layers
- `lie_types/`: scalar/dual math, Lie groups, wrappers (`ManifoldW`, `TangentW`, etc.).
- `vertices/`: vertex storage and typed vertex IDs (`VertexId<V>`), point/camera vertices.
- `edges/`: edge traits, Jacobian tuples/vertex tuples, analytic/autodiff edge impls.
- `solvers/graph/`: factor graph storage, validation, topology, evaluation.
- `solvers/sparse/`: sparse assembly/workspace and GN/LM/Dogleg batch solver.
- `solvers/bayes/`: Bayes-tree/iSAM2-style incremental solver.
- `io/`: g2o-like parsing (registry + typed handlers).
- `py.rs` (feature `pymodule`): Python Lie/Jacobian testing surface.

## Data flow
1. Build graph with typed vertices and edges.
2. Linearize factors (analytic or dual autodiff) to residual/Jacobian blocks.
3. Solve with sparse batch backend or Bayes incremental backend.
4. Apply manifold updates (`delta_update`) to vertices.

## Notes
- Graph owns vertices/edges as trait objects; typed IDs/handles are used at API boundaries.
- Sparse and Bayes share solver traits/options but have different factor support.
