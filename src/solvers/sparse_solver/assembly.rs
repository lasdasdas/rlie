use std::collections::{HashMap, HashSet};

use faer::sparse::SymbolicSparseColMat;
use nalgebra as na;
#[cfg(feature = "par-factors")]
use rayon::prelude::*;

use crate::edges::edge::EdgeTrait;
use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::sparse_solver::driver::SparseAssemblerOps;
use crate::solvers::sparse_solver::error::SparseSolverError;
use crate::solvers::sparse_solver::workspace::{
    BlockGraph, BlockIncidence, Ordering, SparseWorkspace,
};
use crate::vertices::vertex::VertexTrait;

#[derive(Clone, Copy, Debug)]
struct Interval {
    col: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LayoutSignature {
    pub(crate) total_dof: usize,
    /// (vertex id, offset, dof, optimizable) in ascending vertex-id order.
    pub(crate) entries: Vec<(usize, usize, usize, bool)>,
}

impl LayoutSignature {
    pub(crate) fn from_graph(graph: &Graph) -> Result<Self, SparseSolverError> {
        let layout = graph.vertex_layout()?;
        let mut entries = Vec::with_capacity(layout.ids.len());
        for id in &layout.ids {
            let vertex = graph
                .vertex_raw(*id)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("vertex {id} missing while building layout signature"),
                })?;
            let offset = *layout
                .offsets
                .get(id)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("vertex {id} missing offset while building layout signature"),
                })?;
            let dim = *layout
                .dims
                .get(id)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("vertex {id} missing dim while building layout signature"),
                })?;
            entries.push((*id, offset, dim, vertex.is_optimizable()));
        }
        Ok(Self {
            total_dof: layout.total_dof,
            entries,
        })
    }
}

/// Workspace and graph-to-matrix assembly for the sparse solver.
///
/// The assembler owns the symbolic pattern, the sparsity lookup tables, and
/// the pure numeric [`SparseWorkspace`]. It does not drive iterations; the
/// caller decides when to linearize, damp, and solve.
pub(crate) struct SparseAssembler {
    vertex_map: HashMap<usize, usize>,
    jacobian_ws: JacobianWorkspace,
    workspace: SparseWorkspace,
    generation: u64,
    ordering: Ordering,
    layout_sig: LayoutSignature,
    scratch: LinearizerScratch,
    // Precomputed factored-ordering CSC positions for vertex diagonal entries.
    optimizable_diag: Vec<usize>,
    fixed_diag: Vec<usize>,
    // Reused damping/pinning backup buffer (no per-solve allocation).
    diag_backup: Vec<f64>,
    /// Robust chi2 accumulated during the most recent successful `linearize`.
    last_chi2: f64,
    /// Squared raw residual norm accumulated during the most recent successful `linearize`.
    last_residual_norm_sq: f64,
}

/// Reusable scratch/target state for linearizing factors into a workspace's
/// gradient and CSC value buffers.
///
/// Shared by the CPU sparse assembler (which linearizes into `SparseWorkspace`)
/// and the GPU sparse assembler (which linearizes into original-order buffers
/// for cuDSS).
pub(crate) struct LinearizerScratch {
    // Reused linearize scratch (resized only when max block/residual grows).
    #[cfg(not(feature = "par-factors"))]
    jt_info: na::DMatrix<f64>,
    #[cfg(not(feature = "par-factors"))]
    h: na::DMatrix<f64>,
    #[cfg(not(feature = "par-factors"))]
    info_r: na::DVector<f64>,
    #[cfg(not(feature = "par-factors"))]
    jt_r: na::DVector<f64>,
    /// Per-factor linearization metadata for the parallel assembly path.
    #[cfg(feature = "par-factors")]
    contributions: Vec<FactorContribution>,
    /// Flattened per-factor gradient contributions (parallel assembly path).
    #[cfg(feature = "par-factors")]
    contribution_grad: Vec<f64>,
    /// Flattened per-factor Hessian block contributions (parallel assembly path).
    #[cfg(feature = "par-factors")]
    contribution_hess: Vec<f64>,
    /// Inverted factor-to-entry scatter plan for the parallel scatter path.
    #[cfg(feature = "par-scatter")]
    scatter_index: ScatterIndex,
    /// Set whenever `jacobian_ws.plans` or the CSC pattern changes.
    #[cfg(feature = "par-scatter")]
    scatter_index_dirty: bool,
}

impl Default for LinearizerScratch {
    fn default() -> Self {
        Self {
            #[cfg(not(feature = "par-factors"))]
            jt_info: na::DMatrix::<f64>::zeros(0, 0),
            #[cfg(not(feature = "par-factors"))]
            h: na::DMatrix::<f64>::zeros(0, 0),
            #[cfg(not(feature = "par-factors"))]
            info_r: na::DVector::<f64>::zeros(0),
            #[cfg(not(feature = "par-factors"))]
            jt_r: na::DVector::<f64>::zeros(0),
            #[cfg(feature = "par-factors")]
            contributions: Vec::new(),
            #[cfg(feature = "par-factors")]
            contribution_grad: Vec::new(),
            #[cfg(feature = "par-factors")]
            contribution_hess: Vec::new(),
            #[cfg(feature = "par-scatter")]
            scatter_index: ScatterIndex::default(),
            #[cfg(feature = "par-scatter")]
            scatter_index_dirty: true,
        }
    }
}

/// Builds the vertex-block metadata used by block-level ordering.
///
/// The block graph skips fixed-fixed factor connections, matching the symbolic
/// Hessian pattern. The factor-by-block incidence matrix used by COLAMD keeps
/// every vertex block (including fixed ones, which remain pinned matrix
/// columns) and every factor row. Repeated vertices within one factor record a
/// single incidence for that block.
fn build_block_graph(
    graph: &Graph,
    layout_ids: &[usize],
    vertex_map: &HashMap<usize, usize>,
    layout_dims: &HashMap<usize, usize>,
    factor_ids: &[usize],
    build_incidence: bool,
) -> Result<(BlockGraph, Option<BlockIncidence>), SparseSolverError> {
    let nblocks = layout_ids.len();
    let mut id_to_block = HashMap::with_capacity(nblocks);
    let mut offsets = Vec::with_capacity(nblocks);
    let mut dims = Vec::with_capacity(nblocks);
    let mut optimizable = Vec::with_capacity(nblocks);
    for (block, &id) in layout_ids.iter().enumerate() {
        id_to_block.insert(id, block);
        let offset = *vertex_map
            .get(&id)
            .ok_or_else(|| SparseSolverError::Invariant {
                message: format!("vertex {id} missing from vertex map during block graph build"),
            })?;
        let dim = *layout_dims
            .get(&id)
            .ok_or_else(|| SparseSolverError::Invariant {
                message: format!("vertex {id} missing dimension during block graph build"),
            })?;
        let vertex = graph
            .vertex_raw(id)
            .ok_or_else(|| SparseSolverError::Invariant {
                message: format!("vertex {id} missing during block graph build"),
            })?;
        offsets.push(offset);
        dims.push(dim);
        optimizable.push(vertex.is_optimizable());
    }

    let mut neighbors = vec![Vec::<usize>::new(); nblocks];
    let mut incidence_cols = build_incidence.then(|| vec![Vec::<usize>::new(); nblocks]);
    for (factor_row, &edge_id) in factor_ids.iter().enumerate() {
        let edge = graph
            .factor_raw(edge_id)
            .ok_or(SparseSolverError::MissingFactor { edge: edge_id })?;
        let verts = edge.vertices();
        let mut factor_blocks = if build_incidence {
            Vec::with_capacity(verts.len())
        } else {
            Vec::new()
        };
        for i in 0..verts.len() {
            let bi = *id_to_block
                .get(&verts[i])
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!(
                        "vertex {} missing from block map while building block graph",
                        verts[i]
                    ),
                })?;
            if build_incidence {
                factor_blocks.push(bi);
            }
            for &vj in &verts[i + 1..] {
                let bj = *id_to_block
                    .get(&vj)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!(
                            "vertex {vj} missing from block map while building block graph"
                        ),
                    })?;
                if bi == bj || (!optimizable[bi] && !optimizable[bj]) {
                    continue;
                }
                neighbors[bi].push(bj);
                neighbors[bj].push(bi);
            }
        }
        if let Some(incidence_cols) = incidence_cols.as_mut() {
            factor_blocks.sort_unstable();
            factor_blocks.dedup();
            for block in factor_blocks {
                incidence_cols[block].push(factor_row);
            }
        }
    }
    for nbrs in &mut neighbors {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let incidence = incidence_cols.map(|incidence_cols| {
        let mut col_ptrs = Vec::with_capacity(nblocks + 1);
        col_ptrs.push(0);
        let mut row_idx = Vec::new();
        for col in incidence_cols {
            row_idx.extend(col);
            col_ptrs.push(row_idx.len());
        }
        BlockIncidence {
            nrows: factor_ids.len(),
            col_ptrs,
            row_idx,
        }
    });
    Ok((
        BlockGraph {
            offsets,
            dims,
            neighbors,
        },
        incidence,
    ))
}

/// Minimum vertex-block count eligible for grid-like automatic METIS selection.
const AUTO_METIS_MIN_BLOCKS: usize = 4_096;
/// Minimum average block-graph degree for a regular 3-D-grid-like graph.
const AUTO_METIS_MIN_AVG_DEGREE: f64 = 4.5;
/// Maximum block-graph degree still considered bounded/regular.
const AUTO_METIS_MAX_DEGREE: usize = 8;
/// Maximum global clustering (transitivity) for a grid-like graph.
const AUTO_METIS_MAX_CLUSTERING: f64 = 0.05;

/// Cheap structural summary used by the automatic ordering selector.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AutoOrderingStats {
    blocks: usize,
    avg_degree: f64,
    max_degree: usize,
    clustering: f64,
}

impl AutoOrderingStats {
    fn from_neighbors(neighbors: &[Vec<usize>]) -> Self {
        let blocks = neighbors.len();
        if blocks == 0 {
            return Self {
                blocks: 0,
                avg_degree: 0.0,
                max_degree: 0,
                clustering: 0.0,
            };
        }
        let degree_sum: usize = neighbors.iter().map(Vec::len).sum();
        let max_degree = neighbors.iter().map(Vec::len).max().unwrap_or(0);
        let avg_degree = degree_sum as f64 / blocks as f64;
        // Global clustering/transitivity: closed neighbor-pair wedges over all
        // neighbor-pair wedges. Regular grids have no triangles (0); sensor
        // graphs with local loops have substantially higher values.
        let mut wedges = 0usize;
        let mut closed_wedges = 0usize;
        for nbrs in neighbors {
            let degree = nbrs.len();
            if degree < 2 {
                continue;
            }
            wedges += degree * (degree - 1) / 2;
            for i in 0..degree {
                let a = nbrs[i];
                for &b in &nbrs[i + 1..] {
                    if neighbors
                        .get(a)
                        .is_some_and(|a_nbrs| a_nbrs.binary_search(&b).is_ok())
                    {
                        closed_wedges += 1;
                    }
                }
            }
        }
        let clustering = if wedges == 0 {
            0.0
        } else {
            closed_wedges as f64 / wedges as f64
        };
        Self {
            blocks,
            avg_degree,
            max_degree,
            clustering,
        }
    }
}

/// Conservative graph-only automatic ordering heuristic.
///
/// METIS/BlockMetis is a clear win on large regular low-clustering bounded-
/// degree 3-D-grid-like graphs, primarily because it cuts fill substantially
/// enough to outweigh its extra small supernodes and setup cost. Everywhere
/// else (small graphs, irregular chains/trees, dense or high-degree hubs, and
/// clustered sphere-like graphs) AMD stays the safer default: its lower
/// supernode overhead dominates small solves and its fill is competitive with
/// or better than METIS on the irregular/clustered shapes tested.
fn select_auto_ordering(stats: AutoOrderingStats) -> Ordering {
    let grid_like = stats.blocks >= AUTO_METIS_MIN_BLOCKS
        && stats.max_degree >= 5
        && stats.max_degree <= AUTO_METIS_MAX_DEGREE
        && stats.avg_degree >= AUTO_METIS_MIN_AVG_DEGREE
        && stats.clustering <= AUTO_METIS_MAX_CLUSTERING;
    if grid_like {
        Ordering::Metis
    } else {
        Ordering::Amd
    }
}

fn resolve_auto_ordering(
    graph: &Graph,
    layout_ids: &[usize],
    vertex_map: &HashMap<usize, usize>,
    layout_dims: &HashMap<usize, usize>,
    factor_ids: &[usize],
    potential_degree_sum: usize,
) -> Result<Ordering, SparseSolverError> {
    let blocks = layout_ids.len();
    if blocks < AUTO_METIS_MIN_BLOCKS
        || (potential_degree_sum as f64) < AUTO_METIS_MIN_AVG_DEGREE * blocks as f64
    {
        // Fast path: too small or too sparse to qualify as grid-like without
        // paying for block adjacency construction.
        return Ok(Ordering::Amd);
    }
    let (block_graph, _) = build_block_graph(
        graph,
        layout_ids,
        vertex_map,
        layout_dims,
        factor_ids,
        false,
    )?;
    Ok(select_auto_ordering(AutoOrderingStats::from_neighbors(
        &block_graph.neighbors,
    )))
}

/// Maximum arity/residual/block dimensions covered by the fixed-size binary
/// assembly fast path.
#[cfg(feature = "fast-assembly")]
const FAST_MAX_SLOTS: usize = 2;
#[cfg(feature = "fast-assembly")]
const FAST_MAX_RESIDUAL: usize = 6;
#[cfg(feature = "fast-assembly")]
const FAST_MAX_BLOCK: usize = 6;
#[cfg(all(feature = "fast-assembly", not(feature = "par-factors")))]
const FAST_MAX_GRAD: usize = FAST_MAX_SLOTS * FAST_MAX_BLOCK;
#[cfg(all(feature = "fast-assembly", not(feature = "par-factors")))]
const FAST_MAX_HESS: usize = FAST_MAX_SLOTS * FAST_MAX_SLOTS * FAST_MAX_BLOCK * FAST_MAX_BLOCK;

#[cfg(feature = "fast-assembly")]
fn fast_binary_plan_candidate(plan: &FactorPlan) -> bool {
    plan.slots.len() == FAST_MAX_SLOTS && plan.slots.iter().all(|slot| slot.cols <= FAST_MAX_BLOCK)
}

#[cfg(feature = "fast-assembly")]
enum FastBinaryOutcome {
    Done {
        edge_chi2: f64,
        residual_norm_sq: f64,
    },
    Fallback,
}

/// Safe fixed-size binary-factor contribution path.
///
/// Covers the common 2-vertex case (SE2/SE3 between factors and other small
/// binary edges) with stack buffers and plain loops, avoiding dynamic nalgebra
/// `gemm` dispatch and scratch matrix metadata. Produces the same gradient /
/// Hessian block layout and robust-cost semantics as the dynamic path. Returns
/// [`FastBinaryOutcome::Fallback`] whenever the factor falls outside the fixed
/// bounds so the caller can run the general dynamic path unchanged.
#[cfg(feature = "fast-assembly")]
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn compute_binary_contribution_fast(
    key: usize,
    edge: &dyn EdgeTrait,
    vvec: &[&dyn VertexTrait],
    plan: &FactorPlan,
    grad_out: &mut [f64],
    hess_out: &mut [f64],
) -> Result<FastBinaryOutcome, SparseSolverError> {
    let slots = &plan.slots;
    if slots.len() != edge.vertices().len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian plan slot count mismatch for edge {key}: expected {}, got {}",
                slots.len(),
                edge.vertices().len()
            ),
        });
    }
    if slots
        .iter()
        .zip(edge.vertices())
        .any(|(slot, &vertex_id)| slot.vertex_id != vertex_id)
    {
        return Err(SparseSolverError::Invariant {
            message: format!("jacobian plan vertex mismatch for edge {key}"),
        });
    }
    if !fast_binary_plan_candidate(plan) {
        return Ok(FastBinaryOutcome::Fallback);
    }

    let info_view = edge.get_info();
    let info_rows = info_view.nrows();
    let info_cols = info_view.ncols();
    if info_rows != info_cols || info_rows > FAST_MAX_RESIDUAL {
        return Ok(FastBinaryOutcome::Fallback);
    }

    let residual_owned;
    let residual: &na::DVector<f64> = if let Some(r) = edge.cached_residual() {
        r
    } else {
        residual_owned = edge
            .try_get_residual(vvec)
            .map_err(|source| SparseSolverError::Graph(GraphError::from_edge_error(key, source)))?;
        &residual_owned
    };
    let m = residual.len();
    if m != info_rows || m > FAST_MAX_RESIDUAL {
        return Ok(FastBinaryOutcome::Fallback);
    }

    let mut r_buf = [0.0f64; FAST_MAX_RESIDUAL];
    let mut residual_norm_sq = 0.0;
    let residual_slice = residual.as_slice();
    for i in 0..m {
        let x = residual_slice[i];
        r_buf[i] = x;
        residual_norm_sq += x * x;
    }

    let mut info_buf = [0.0f64; FAST_MAX_RESIDUAL * FAST_MAX_RESIDUAL];
    for c in 0..m {
        for r in 0..m {
            info_buf[r + c * FAST_MAX_RESIDUAL] = info_view[(r, c)];
        }
    }

    let mut info_r = [0.0f64; FAST_MAX_RESIDUAL];
    for i in 0..m {
        let mut acc = 0.0;
        for j in 0..m {
            acc += info_buf[i + j * FAST_MAX_RESIDUAL] * r_buf[j];
        }
        info_r[i] = acc;
    }
    let mut chi2_unhalved = 0.0;
    for i in 0..m {
        chi2_unhalved += r_buf[i] * info_r[i];
    }
    let edge_chi2 = 0.5 * edge.robust_rho(chi2_unhalved);
    if !edge_chi2.is_finite() {
        return Err(SparseSolverError::Graph(GraphError::NonFinite {
            message: format!("edge {key} produced non-finite chi2"),
        }));
    }
    let w = edge.robust_weight(chi2_unhalved);

    // Fetch each optimizable Jacobian once, copying into a stack buffer with a
    // fixed stride so the inner loops stay contiguous and stride-metadata free.
    let mut jac_bufs = [[0.0f64; FAST_MAX_BLOCK * FAST_MAX_RESIDUAL]; FAST_MAX_SLOTS];
    let mut n_cols = [0usize; FAST_MAX_SLOTS];
    for i in 0..FAST_MAX_SLOTS {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        let j_at_i = edge
            .try_get_jacobian(i)
            .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?;
        if j_at_i.nrows() != m || j_at_i.ncols() != slot_i.cols {
            return Ok(FastBinaryOutcome::Fallback);
        }
        let n_i = j_at_i.ncols();
        for c in 0..n_i {
            for r in 0..m {
                jac_bufs[i][c * FAST_MAX_RESIDUAL + r] = j_at_i[(r, c)];
            }
        }
        n_cols[i] = n_i;
    }

    // Specialized square kernels for the canonical SE2 (3x3) and SE3 (6x6)
    // binary pose factors. Const dimensions let the compiler unroll the tiny
    // inner loops.
    if slots.iter().all(|slot| slot.cols == 3) && m == 3 {
        compute_binary_square_blocks::<3>(
            key, slots, &jac_bufs, &r_buf, &info_buf, w, plan, grad_out, hess_out,
        )?;
        return Ok(FastBinaryOutcome::Done {
            edge_chi2,
            residual_norm_sq,
        });
    }
    if slots.iter().all(|slot| slot.cols == 6) && m == 6 {
        compute_binary_square_blocks::<6>(
            key, slots, &jac_bufs, &r_buf, &info_buf, w, plan, grad_out, hess_out,
        )?;
        return Ok(FastBinaryOutcome::Done {
            edge_chi2,
            residual_norm_sq,
        });
    }

    let mut grad_cursor = 0usize;
    let mut hess_cursor = 0usize;
    let mut block_count = 0usize;
    let mut jt = [0.0f64; FAST_MAX_BLOCK * FAST_MAX_RESIDUAL];
    for i in 0..FAST_MAX_SLOTS {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        let n_i = n_cols[i];

        // jt = w * J_i^T * info
        for r in 0..n_i {
            for c in 0..m {
                let mut acc = 0.0;
                for p in 0..m {
                    acc += jac_bufs[i][r * FAST_MAX_RESIDUAL + p]
                        * info_buf[p + c * FAST_MAX_RESIDUAL];
                }
                jt[r + c * FAST_MAX_BLOCK] = w * acc;
            }
        }

        let grad_end = grad_cursor + n_i;
        let grad_slice = grad_out.get_mut(grad_cursor..grad_end).ok_or_else(|| {
            SparseSolverError::Invariant {
                message: format!("jacobian gradient buffer too small for edge {key}"),
            }
        })?;
        for r in 0..n_i {
            let mut acc = 0.0;
            for c in 0..m {
                acc += jt[r + c * FAST_MAX_BLOCK] * r_buf[c];
            }
            grad_slice[r] = acc;
        }
        grad_cursor = grad_end;

        let offset_i = slot_i.offset;
        for j in 0..FAST_MAX_SLOTS {
            let slot_j = &slots[j];
            if !slot_j.optimizable || slot_j.offset > offset_i {
                continue;
            }
            let n_j = n_cols[j];
            let block_len = n_i * n_j;
            let hess_end = hess_cursor + block_len;
            let block_slice = hess_out.get_mut(hess_cursor..hess_end).ok_or_else(|| {
                SparseSolverError::Invariant {
                    message: format!("jacobian Hessian buffer too small for edge {key}"),
                }
            })?;
            let is_diag_block = slot_i.offset == slot_j.offset;
            for c in 0..n_j {
                let r_start = if is_diag_block { c } else { 0 };
                for r in r_start..n_i {
                    let mut acc = 0.0;
                    for k in 0..m {
                        acc += jt[r + k * FAST_MAX_BLOCK] * jac_bufs[j][c * FAST_MAX_RESIDUAL + k];
                    }
                    block_slice[r + c * n_i] = acc;
                }
            }
            hess_cursor = hess_end;
            block_count += 1;
        }
    }
    if block_count != plan.lut_blocks.len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian LUT count mismatch for edge {key}: wrote {block_count}, expected {}",
                plan.lut_blocks.len()
            ),
        });
    }
    Ok(FastBinaryOutcome::Done {
        edge_chi2,
        residual_norm_sq,
    })
}

/// Compute local gradient/Hessian blocks for binary factors whose residual and
/// both slot dimensions all equal `D` (SE2: 3, SE3: 6).
#[cfg(feature = "fast-assembly")]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn compute_binary_square_blocks<const D: usize>(
    key: usize,
    slots: &[SlotPlan],
    jac_bufs: &[[f64; FAST_MAX_BLOCK * FAST_MAX_RESIDUAL]; FAST_MAX_SLOTS],
    r_buf: &[f64; FAST_MAX_RESIDUAL],
    info_buf: &[f64; FAST_MAX_RESIDUAL * FAST_MAX_RESIDUAL],
    w: f64,
    plan: &FactorPlan,
    grad_out: &mut [f64],
    hess_out: &mut [f64],
) -> Result<(), SparseSolverError> {
    let mut grad_cursor = 0usize;
    let mut hess_cursor = 0usize;
    let mut block_count = 0usize;
    let mut jt = [0.0f64; FAST_MAX_BLOCK * FAST_MAX_RESIDUAL];
    for i in 0..FAST_MAX_SLOTS {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        for r in 0..D {
            for c in 0..D {
                let mut acc = 0.0;
                for p in 0..D {
                    acc += jac_bufs[i][r * FAST_MAX_RESIDUAL + p]
                        * info_buf[p + c * FAST_MAX_RESIDUAL];
                }
                jt[r + c * D] = w * acc;
            }
        }

        let grad_end = grad_cursor + D;
        let grad_slice = grad_out.get_mut(grad_cursor..grad_end).ok_or_else(|| {
            SparseSolverError::Invariant {
                message: format!("jacobian gradient buffer too small for edge {key}"),
            }
        })?;
        for r in 0..D {
            let mut acc = 0.0;
            for c in 0..D {
                acc += jt[r + c * D] * r_buf[c];
            }
            grad_slice[r] = acc;
        }
        grad_cursor = grad_end;

        let offset_i = slot_i.offset;
        for j in 0..FAST_MAX_SLOTS {
            let slot_j = &slots[j];
            if !slot_j.optimizable || slot_j.offset > offset_i {
                continue;
            }
            let hess_end = hess_cursor + D * D;
            let block_slice = hess_out.get_mut(hess_cursor..hess_end).ok_or_else(|| {
                SparseSolverError::Invariant {
                    message: format!("jacobian Hessian buffer too small for edge {key}"),
                }
            })?;
            let is_diag_block = slot_i.offset == slot_j.offset;
            for c in 0..D {
                let r_start = if is_diag_block { c } else { 0 };
                for r in r_start..D {
                    let mut acc = 0.0;
                    for k in 0..D {
                        acc += jt[r + k * D] * jac_bufs[j][c * FAST_MAX_RESIDUAL + k];
                    }
                    block_slice[r + c * D] = acc;
                }
            }
            hess_cursor = hess_end;
            block_count += 1;
        }
    }
    if block_count != plan.lut_blocks.len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian LUT count mismatch for edge {key}: wrote {block_count}, expected {}",
                plan.lut_blocks.len()
            ),
        });
    }
    Ok(())
}

/// Scatter local gradient/Hessian slices into the workspace in deterministic
/// factor/block order, mirroring the dynamic scatter path.
#[cfg(feature = "fast-assembly")]
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn scatter_contribution_slices(
    key: usize,
    plan: &FactorPlan,
    grad: &[f64],
    hess: &[f64],
    neg_grad: &mut na::DVector<f64>,
    values: &mut [f64],
) -> Result<(), SparseSolverError> {
    let slots = &plan.slots;
    let mut grad_cursor = 0usize;
    let mut hess_cursor = 0usize;
    let mut block_count = 0usize;
    for i in 0..slots.len() {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        let n_i = slot_i.cols;
        let grad_end = grad_cursor + n_i;
        let grad_slice =
            grad.get(grad_cursor..grad_end)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("jacobian gradient buffer too small for edge {key}"),
                })?;
        let offset_i = slot_i.offset;
        for (k, &g) in grad_slice.iter().enumerate() {
            neg_grad[offset_i + k] -= g;
        }
        grad_cursor = grad_end;

        for j in 0..slots.len() {
            let slot_j = &slots[j];
            if !slot_j.optimizable || slot_j.offset > offset_i {
                continue;
            }
            let n_j = slot_j.cols;
            let lut =
                plan.lut_blocks
                    .get(block_count)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!(
                            "jacobian LUT count mismatch for edge {key}: wrote {}, expected {}",
                            block_count + 1,
                            plan.lut_blocks.len()
                        ),
                    })?;
            let end = lut.start + lut.len;
            let indices = plan.lut_indices.get(lut.start..end).ok_or_else(|| {
                SparseSolverError::Invariant {
                    message: format!("jacobian LUT indices out of range for edge {key}"),
                }
            })?;
            let block_len = n_i * n_j;
            let hess_end = hess_cursor + block_len;
            let block =
                hess.get(hess_cursor..hess_end)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!("jacobian Hessian buffer too small for edge {key}"),
                    })?;
            crate::solvers::sparse_solver::workspace::insert_matrix_lut_slice_into(
                values,
                block,
                n_i,
                n_j,
                lut.is_diag,
                indices,
            );
            hess_cursor = hess_end;
            block_count += 1;
        }
    }
    if block_count != plan.lut_blocks.len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian LUT count mismatch for edge {key}: wrote {block_count}, expected {}",
                plan.lut_blocks.len()
            ),
        });
    }
    Ok(())
}

/// Linearize one factor's contribution into the sparse workspace using its
/// precomputed plan.
#[cfg(not(feature = "par-factors"))]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
fn assemble_factor(
    key: usize,
    edge: &dyn EdgeTrait,
    vvec: &[&dyn VertexTrait],
    plan: &FactorPlan,
    neg_grad: &mut na::DVector<f64>,
    values: &mut [f64],
    jt_info: &mut na::DMatrix<f64>,
    h: &mut na::DMatrix<f64>,
    info_r: &mut na::DVector<f64>,
    jt_r: &mut na::DVector<f64>,
    chi2_acc: &mut f64,
    residual_norm_sq: &mut f64,
) -> Result<(), SparseSolverError> {
    #[cfg(feature = "fast-assembly")]
    if fast_binary_plan_candidate(plan) {
        let mut grad = [0.0f64; FAST_MAX_GRAD];
        let mut hess = [0.0f64; FAST_MAX_HESS];
        if let FastBinaryOutcome::Done {
            edge_chi2,
            residual_norm_sq: factor_norm_sq,
        } = compute_binary_contribution_fast(key, edge, vvec, plan, &mut grad, &mut hess)?
        {
            scatter_contribution_slices(key, plan, &grad, &hess, neg_grad, values)?;
            *chi2_acc += 2.0 * edge_chi2;
            *residual_norm_sq += factor_norm_sq;
            return Ok(());
        }
    }

    let slots = &plan.slots;
    if slots.len() != edge.vertices().len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian plan slot count mismatch for edge {key}: expected {}, got {}",
                slots.len(),
                edge.vertices().len()
            ),
        });
    }
    if slots
        .iter()
        .zip(edge.vertices())
        .any(|(slot, &vertex_id)| slot.vertex_id != vertex_id)
    {
        return Err(SparseSolverError::Invariant {
            message: format!("jacobian plan vertex mismatch for edge {key}"),
        });
    }

    let residual_owned;
    let residual: &na::DVector<f64> = if let Some(r) = edge.cached_residual() {
        r
    } else {
        residual_owned = edge
            .try_get_residual(vvec)
            .map_err(|source| SparseSolverError::Graph(GraphError::from_edge_error(key, source)))?;
        &residual_owned
    };
    for &x in residual.iter() {
        *residual_norm_sq += x * x;
    }
    let info_view = edge.get_info();
    let m = residual.len();
    info_r.rows_mut(0, m).gemv(1.0, &info_view, residual, 0.0);
    let chi2_unhalved = residual.dot(&info_r.rows(0, m));
    let edge_chi2 = 0.5 * edge.robust_rho(chi2_unhalved);
    if !edge_chi2.is_finite() {
        return Err(SparseSolverError::Graph(GraphError::NonFinite {
            message: format!("edge {key} produced non-finite chi2"),
        }));
    }
    *chi2_acc += 2.0 * edge_chi2;
    let w = edge.robust_weight(chi2_unhalved);

    let mut count = 0usize;
    for i in 0..slots.len() {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        let j_at_i = edge
            .try_get_jacobian(i)
            .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?;

        // jt_info = J_i^T * (w * Sigma), in place (fold robust weight into alpha).
        let n_i = j_at_i.ncols();
        jt_info
            .view_mut((0, 0), (n_i, m))
            .gemm(w, &j_at_i.transpose(), &info_view, 0.0);
        let jt_view = jt_info.view((0, 0), (n_i, m));

        jt_r.rows_mut(0, n_i).gemv(1.0, &jt_view, residual, 0.0);

        let offset_i = slot_i.offset;
        let mut grad_view = neg_grad.view_mut((offset_i, 0), (n_i, 1));
        grad_view -= &jt_r.rows(0, n_i);

        for j in 0..slots.len() {
            let slot_j = &slots[j];
            if !slot_j.optimizable || slot_j.offset > offset_i {
                continue;
            }
            let j_at_j = if j == i {
                j_at_i
            } else {
                edge.try_get_jacobian(j)
                    .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?
            };
            // h = jt_info * J_j, in place.
            let n_j = j_at_j.ncols();
            let mut h_view = h.view_mut((0, 0), (n_i, n_j));
            h_view.gemm(1.0, &jt_view, &j_at_j, 0.0);

            let lut = plan
                .lut_blocks
                .get(count)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!(
                        "jacobian LUT count mismatch for edge {key}: wrote {}, expected {}",
                        count + 1,
                        plan.lut_blocks.len()
                    ),
                })?;
            let end = lut.start + lut.len;
            let indices = plan.lut_indices.get(lut.start..end).ok_or_else(|| {
                SparseSolverError::Invariant {
                    message: format!("jacobian LUT indices out of range for edge {key}"),
                }
            })?;
            crate::solvers::sparse_solver::workspace::insert_matrix_lut_into(
                values,
                &h_view,
                lut.is_diag,
                indices,
            );
            count += 1;
        }
    }
    if count != plan.lut_blocks.len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian LUT count mismatch for edge {key}: wrote {count}, expected {}",
                plan.lut_blocks.len()
            ),
        });
    }
    Ok(())
}

/// Per-factor linearization metadata for the parallel assembly path.
///
/// The gradient/Hessian values live in the assembler's flat `contribution_grad`
/// and `contribution_hess` buffers at `[grad_start..grad_end]` and
/// `[hess_start..hess_end]`. `scratch` holds `info_r` and `jt_info` scratch for
/// the dynamic (non-fast) path. Metadata and scratch are reused across
/// iterations.
#[cfg(feature = "par-factors")]
struct FactorContribution {
    edge_id: usize,
    grad_start: usize,
    grad_len: usize,
    hess_start: usize,
    hess_len: usize,
    scratch: Vec<f64>,
    edge_chi2: f64,
    residual_norm_sq: f64,
    error: Option<SparseSolverError>,
}

#[cfg(feature = "par-factors")]
impl Default for FactorContribution {
    fn default() -> Self {
        Self {
            edge_id: usize::MAX,
            grad_start: 0,
            grad_len: 0,
            hess_start: 0,
            hess_len: 0,
            scratch: Vec::new(),
            edge_chi2: 0.0,
            residual_norm_sq: 0.0,
            error: None,
        }
    }
}

/// Per-factor output slot handed to the parallel linearization pass.
#[cfg(feature = "par-factors")]
struct FactorOutput<'a> {
    grad: &'a mut [f64],
    hess: &'a mut [f64],
    meta: &'a mut FactorContribution,
}

#[cfg(feature = "par-factors")]
fn contribution_sizes(plan: &FactorPlan) -> (usize, usize, usize) {
    let slots = &plan.slots;
    let mut grad_len = 0usize;
    let mut max_cols = 0usize;
    for slot in slots {
        if slot.optimizable {
            grad_len += slot.cols;
            max_cols = max_cols.max(slot.cols);
        }
    }
    let mut hess_len = 0usize;
    for i in 0..slots.len() {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        for j in 0..slots.len() {
            let slot_j = &slots[j];
            if !slot_j.optimizable || slot_j.offset > slot_i.offset {
                continue;
            }
            hess_len += slot_i.cols * slot_j.cols;
        }
    }
    (grad_len, hess_len, max_cols)
}

/// Compute one factor's local gradient/Hessian contributions into `out` without
/// touching shared solver state. Math and operation order mirror the serial
/// `assemble_factor` path.
#[cfg(feature = "par-factors")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
fn compute_factor_contribution(
    key: usize,
    edge: &dyn EdgeTrait,
    vvec: &[&dyn VertexTrait],
    plan: &FactorPlan,
    grad_out: &mut [f64],
    hess_out: &mut [f64],
    out: &mut FactorContribution,
) -> Result<(), SparseSolverError> {
    #[cfg(feature = "fast-assembly")]
    if fast_binary_plan_candidate(plan)
        && let FastBinaryOutcome::Done {
            edge_chi2,
            residual_norm_sq,
        } = compute_binary_contribution_fast(key, edge, vvec, plan, grad_out, hess_out)?
    {
        out.edge_chi2 = edge_chi2;
        out.residual_norm_sq = residual_norm_sq;
        return Ok(());
    }

    let slots = &plan.slots;
    if slots.len() != edge.vertices().len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian plan slot count mismatch for edge {key}: expected {}, got {}",
                slots.len(),
                edge.vertices().len()
            ),
        });
    }
    if slots
        .iter()
        .zip(edge.vertices())
        .any(|(slot, &vertex_id)| slot.vertex_id != vertex_id)
    {
        return Err(SparseSolverError::Invariant {
            message: format!("jacobian plan vertex mismatch for edge {key}"),
        });
    }

    let residual_owned;
    let residual: &na::DVector<f64> = if let Some(r) = edge.cached_residual() {
        r
    } else {
        residual_owned = edge
            .try_get_residual(vvec)
            .map_err(|source| SparseSolverError::Graph(GraphError::from_edge_error(key, source)))?;
        &residual_owned
    };
    let info_view = edge.get_info();
    let m = residual.len();
    let (grad_len, hess_len, max_cols) = contribution_sizes(plan);
    if grad_out.len() != grad_len || hess_out.len() != hess_len {
        return Err(SparseSolverError::Invariant {
            message: format!("jacobian contribution buffer size mismatch for edge {key}"),
        });
    }

    let FactorContribution {
        scratch,
        edge_chi2,
        residual_norm_sq,
        ..
    } = out;
    *edge_chi2 = 0.0;
    *residual_norm_sq = 0.0;

    let mut local_residual_norm_sq = 0.0;
    for &x in residual.iter() {
        local_residual_norm_sq += x * x;
    }
    *residual_norm_sq = local_residual_norm_sq;

    // Always reserve at least a 1-row `jt_info` so zero-column factors still have
    // valid scratch views while keeping shape-dependent work out of the inner loop.
    let scratch_cols = max_cols.max(1);
    let scratch_len = m + scratch_cols * m;
    if scratch.len() < scratch_len {
        scratch.resize(scratch_len, 0.0);
    }
    let (info_r_slice, jt_info_slice) = scratch[..scratch_len].split_at_mut(m);
    {
        let mut info_r_view = na::DVectorViewMut::from(&mut *info_r_slice);
        info_r_view.gemv(1.0, &info_view, residual, 0.0);
    }
    let chi2_unhalved = {
        let info_r_view = na::DVectorView::from(&info_r_slice[..m]);
        residual.dot(&info_r_view)
    };
    let edge_chi2_value = 0.5 * edge.robust_rho(chi2_unhalved);
    if !edge_chi2_value.is_finite() {
        return Err(SparseSolverError::Graph(GraphError::NonFinite {
            message: format!("edge {key} produced non-finite chi2"),
        }));
    }
    *edge_chi2 = edge_chi2_value;
    let w = edge.robust_weight(chi2_unhalved);

    let mut jt_info_mat = na::DMatrixViewMut::from_slice(jt_info_slice, scratch_cols, m);
    let mut grad_cursor = 0usize;
    let mut hess_cursor = 0usize;
    let mut block_count = 0usize;
    for i in 0..slots.len() {
        let slot_i = &slots[i];
        if !slot_i.optimizable {
            continue;
        }
        let j_at_i = edge
            .try_get_jacobian(i)
            .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?;
        let n_i = j_at_i.ncols();
        if n_i != slot_i.cols {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "jacobian column count mismatch for edge {key} slot {i}: plan {}, actual {n_i}",
                    slot_i.cols
                ),
            });
        }

        {
            let mut jt_info_view = jt_info_mat.view_mut((0, 0), (n_i, m));
            jt_info_view.gemm(w, &j_at_i.transpose(), &info_view, 0.0);
        }
        let jt_view = jt_info_mat.view((0, 0), (n_i, m));

        {
            let grad_end = grad_cursor + n_i;
            let grad_slice = &mut grad_out[grad_cursor..grad_end];
            let mut grad_view = na::DVectorViewMut::from(grad_slice);
            grad_view.gemv(1.0, &jt_view, residual, 0.0);
            grad_cursor = grad_end;
        }

        let offset_i = slot_i.offset;
        for j in 0..slots.len() {
            let slot_j = &slots[j];
            if !slot_j.optimizable || slot_j.offset > offset_i {
                continue;
            }
            let j_at_j = if j == i {
                j_at_i
            } else {
                edge.try_get_jacobian(j)
                    .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?
            };
            let n_j = j_at_j.ncols();
            if n_j != slot_j.cols {
                return Err(SparseSolverError::Invariant {
                    message: format!(
                        "jacobian column count mismatch for edge {key} slot {j}: plan {}, actual {n_j}",
                        slot_j.cols
                    ),
                });
            }
            let block_len = n_i * n_j;
            let hess_end = hess_cursor + block_len;
            let block_slice = &mut hess_out[hess_cursor..hess_end];
            {
                let mut h_view = na::DMatrixViewMut::from_slice(block_slice, n_i, n_j);
                h_view.gemm(1.0, &jt_view, &j_at_j, 0.0);
            }
            hess_cursor = hess_end;
            block_count += 1;
        }
    }
    if block_count != plan.lut_blocks.len() {
        return Err(SparseSolverError::Invariant {
            message: format!(
                "jacobian LUT count mismatch for edge {key}: wrote {block_count}, expected {}",
                plan.lut_blocks.len()
            ),
        });
    }
    Ok(())
}

/// One scalar contribution to a workspace entry from the flat factor buffer.
#[cfg(feature = "par-scatter")]
#[derive(Clone, Copy, Debug, Default)]
struct ScatterTerm {
    offset: u32,
}

/// Inverted scatter plan: for every workspace entry, the flat gradient/Hessian
/// buffer offsets contributing to it in deterministic factor/block order.
///
/// Parallel scatter sums each entry's terms in that fixed order, so the result
/// is bitwise identical to the serial `scatter_factor_contribution` path while
/// parallelizing across output entries.
#[cfg(feature = "par-scatter")]
#[derive(Default)]
struct ScatterIndex {
    nnz: usize,
    dim: usize,
    hess_offsets: Vec<u32>,
    hess_terms: Vec<ScatterTerm>,
    grad_offsets: Vec<u32>,
    grad_terms: Vec<ScatterTerm>,
}

#[cfg(feature = "par-scatter")]
#[allow(clippy::cast_possible_truncation, clippy::checked_conversions)]
fn for_each_hess_term<F>(plans: &[FactorPlan], mut emit: F)
where
    F: FnMut(usize, ScatterTerm),
{
    let mut hess_base = 0usize;
    for plan in plans {
        let slots = &plan.slots;
        let mut hess_cursor = 0usize;
        let mut block_count = 0usize;
        for i in 0..slots.len() {
            let slot_i = &slots[i];
            if !slot_i.optimizable {
                continue;
            }
            let n_i = slot_i.cols;
            let offset_i = slot_i.offset;
            for j in 0..slots.len() {
                let slot_j = &slots[j];
                if !slot_j.optimizable || slot_j.offset > offset_i {
                    continue;
                }
                let n_j = slot_j.cols;
                let lut = &plan.lut_blocks[block_count];
                let end = lut.start + lut.len;
                let indices = &plan.lut_indices[lut.start..end];
                let mut flat = 0usize;
                if lut.is_diag {
                    for j_idx in 0..n_j {
                        for i_idx in j_idx..n_i {
                            let entry = indices[flat];
                            let offset = (hess_base + hess_cursor + j_idx * n_i + i_idx) as u32;
                            emit(entry, ScatterTerm { offset });
                            flat += 1;
                        }
                    }
                } else {
                    for j_idx in 0..n_j {
                        for i_idx in 0..n_i {
                            let entry = indices[flat];
                            let offset = (hess_base + hess_cursor + j_idx * n_i + i_idx) as u32;
                            emit(entry, ScatterTerm { offset });
                            flat += 1;
                        }
                    }
                }
                debug_assert_eq!(flat, indices.len());
                hess_cursor += n_i * n_j;
                block_count += 1;
            }
        }
        debug_assert_eq!(block_count, plan.lut_blocks.len());
        hess_base += hess_cursor;
    }
}

#[cfg(feature = "par-scatter")]
#[allow(clippy::cast_possible_truncation, clippy::checked_conversions)]
fn for_each_grad_term<F>(plans: &[FactorPlan], mut emit: F)
where
    F: FnMut(usize, ScatterTerm),
{
    let mut grad_base = 0usize;
    for plan in plans {
        let mut grad_cursor = 0usize;
        for slot in &plan.slots {
            if !slot.optimizable {
                continue;
            }
            for k in 0..slot.cols {
                let entry = slot.offset + k;
                let offset = (grad_base + grad_cursor + k) as u32;
                emit(entry, ScatterTerm { offset });
            }
            grad_cursor += slot.cols;
        }
        grad_base += grad_cursor;
    }
}

/// Reinterprets a fully initialized `MaybeUninit<T>` vector as `Vec<T>`.
///
/// # Safety
///
/// Every element must have been initialized.
#[cfg(feature = "par-scatter")]
unsafe fn assume_init_vec<T>(mut values: Vec<std::mem::MaybeUninit<T>>) -> Vec<T> {
    let ptr = values.as_mut_ptr().cast::<T>();
    let len = values.len();
    let cap = values.capacity();
    std::mem::forget(values);
    // Safety: layout of `MaybeUninit<T>` matches `T`, the allocation came
    // from the same global allocator, and the caller guarantees init.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[cfg(feature = "par-scatter")]
fn build_scatter_index(plans: &[FactorPlan], nnz: usize, dim: usize) -> ScatterIndex {
    let mut hess_pos = vec![0u32; nnz];
    for_each_hess_term(plans, |entry, _| {
        debug_assert!(entry < nnz);
        hess_pos[entry] += 1;
    });
    let mut hess_offsets = Vec::with_capacity(nnz + 1);
    hess_offsets.push(0);
    let mut hess_total = 0u32;
    for &count in &hess_pos {
        hess_total = hess_total
            .checked_add(count)
            .expect("scatter Hessian term count exceeds u32 capacity");
        hess_offsets.push(hess_total);
    }
    let mut hess_terms: Vec<std::mem::MaybeUninit<ScatterTerm>> =
        Vec::with_capacity(hess_total as usize);
    hess_terms.resize_with(hess_total as usize, std::mem::MaybeUninit::uninit);
    for (entry, cursor) in hess_pos.iter_mut().enumerate() {
        *cursor = hess_offsets[entry];
    }
    for_each_hess_term(plans, |entry, term| {
        let pos = hess_pos[entry] as usize;
        hess_pos[entry] += 1;
        hess_terms[pos].write(term);
    });
    debug_assert!(
        hess_pos
            .iter()
            .zip(hess_offsets[1..].iter())
            .all(|(cursor, &end)| *cursor == end)
    );
    // Safety: the count and fill traversals walk identical term streams, so
    // every slot in `hess_terms` is initialized exactly once.
    let hess_terms = unsafe { assume_init_vec(hess_terms) };

    let mut grad_pos = vec![0u32; dim];
    for_each_grad_term(plans, |entry, _| {
        debug_assert!(entry < dim);
        grad_pos[entry] += 1;
    });
    let mut grad_offsets = Vec::with_capacity(dim + 1);
    grad_offsets.push(0);
    let mut grad_total = 0u32;
    for &count in &grad_pos {
        grad_total = grad_total
            .checked_add(count)
            .expect("scatter gradient term count exceeds u32 capacity");
        grad_offsets.push(grad_total);
    }
    let mut grad_terms: Vec<std::mem::MaybeUninit<ScatterTerm>> =
        Vec::with_capacity(grad_total as usize);
    grad_terms.resize_with(grad_total as usize, std::mem::MaybeUninit::uninit);
    for (entry, cursor) in grad_pos.iter_mut().enumerate() {
        *cursor = grad_offsets[entry];
    }
    for_each_grad_term(plans, |entry, term| {
        let pos = grad_pos[entry] as usize;
        grad_pos[entry] += 1;
        grad_terms[pos].write(term);
    });
    debug_assert!(
        grad_pos
            .iter()
            .zip(grad_offsets[1..].iter())
            .all(|(cursor, &end)| *cursor == end)
    );
    // Safety: the count and fill traversals walk identical term streams, so
    // every slot in `grad_terms` is initialized exactly once.
    let grad_terms = unsafe { assume_init_vec(grad_terms) };

    ScatterIndex {
        nnz,
        dim,
        hess_offsets,
        hess_terms,
        grad_offsets,
        grad_terms,
    }
}

#[cfg(feature = "par-scatter")]
const SCATTER_PARALLEL_BLOCK: usize = 512;

/// Deterministically scatter precomputed factor contributions in parallel.
///
/// Each workspace entry is reduced from its inverted term list in fixed
/// factor/block order, so results match the serial scatter path bitwise while
/// independent entries are processed concurrently.
#[cfg(feature = "par-scatter")]
fn scatter_contributions_parallel(
    grad_data: &[f64],
    hess_data: &[f64],
    index: &ScatterIndex,
    neg_grad: &mut na::DVector<f64>,
    values: &mut [f64],
) {
    debug_assert_eq!(index.hess_offsets.len(), values.len() + 1);
    debug_assert_eq!(index.grad_offsets.len(), neg_grad.len() + 1);
    debug_assert_eq!(index.nnz, values.len());
    debug_assert_eq!(index.dim, neg_grad.len());

    let hess_offsets = &index.hess_offsets;
    let hess_terms = &index.hess_terms;
    let hess_vals = values;
    hess_vals
        .par_chunks_mut(SCATTER_PARALLEL_BLOCK)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let base = chunk_idx * SCATTER_PARALLEL_BLOCK;
            for (local, out) in chunk.iter_mut().enumerate() {
                let entry = base + local;
                let start = hess_offsets[entry] as usize;
                let end = hess_offsets[entry + 1] as usize;
                let mut acc = 0.0;
                for term in &hess_terms[start..end] {
                    acc += hess_data[term.offset as usize];
                }
                *out = acc;
            }
        });

    let grad_offsets = &index.grad_offsets;
    let grad_terms = &index.grad_terms;
    let neg_grad = neg_grad.as_mut_slice();
    neg_grad
        .par_chunks_mut(SCATTER_PARALLEL_BLOCK)
        .enumerate()
        .for_each(|(chunk_idx, chunk)| {
            let base = chunk_idx * SCATTER_PARALLEL_BLOCK;
            for (local, out) in chunk.iter_mut().enumerate() {
                let entry = base + local;
                let start = grad_offsets[entry] as usize;
                let end = grad_offsets[entry + 1] as usize;
                let mut acc = 0.0;
                for term in &grad_terms[start..end] {
                    acc -= grad_data[term.offset as usize];
                }
                *out = acc;
            }
        });
}

/// Scatter one precomputed factor contribution into the sparse workspace.
/// Runs serially in deterministic factor/block order and mirrors the additions
/// performed by the serial `assemble_factor` path.
#[cfg(feature = "par-factors")]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
fn scatter_factor_contribution(
    key: usize,
    plan: &FactorPlan,
    contrib: &FactorContribution,
    grad_data: &[f64],
    hess_data: &[f64],
    neg_grad: &mut na::DVector<f64>,
    values: &mut [f64],
    chi2_acc: &mut f64,
    residual_norm_sq: &mut f64,
) -> Result<(), SparseSolverError> {
    *chi2_acc += 2.0 * contrib.edge_chi2;
    *residual_norm_sq += contrib.residual_norm_sq;

    let grad = grad_data
        .get(contrib.grad_start..contrib.grad_start + contrib.grad_len)
        .ok_or_else(|| SparseSolverError::Invariant {
            message: format!("jacobian gradient buffer too small for edge {key}"),
        })?;
    let hess = hess_data
        .get(contrib.hess_start..contrib.hess_start + contrib.hess_len)
        .ok_or_else(|| SparseSolverError::Invariant {
            message: format!("jacobian Hessian buffer too small for edge {key}"),
        })?;

    #[cfg(feature = "fast-assembly")]
    return scatter_contribution_slices(key, plan, grad, hess, neg_grad, values);

    #[cfg(not(feature = "fast-assembly"))]
    {
        let slots = &plan.slots;
        let mut grad_cursor = 0usize;
        let mut hess_cursor = 0usize;
        let mut block_count = 0usize;
        for i in 0..slots.len() {
            let slot_i = &slots[i];
            if !slot_i.optimizable {
                continue;
            }
            let n_i = slot_i.cols;
            let grad_end = grad_cursor + n_i;
            let grad_slice =
                grad.get(grad_cursor..grad_end)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!("jacobian gradient buffer too small for edge {key}"),
                    })?;
            let offset_i = slot_i.offset;
            for (k, &g) in grad_slice.iter().enumerate() {
                neg_grad[offset_i + k] -= g;
            }
            grad_cursor = grad_end;

            for j in 0..slots.len() {
                let slot_j = &slots[j];
                if !slot_j.optimizable || slot_j.offset > offset_i {
                    continue;
                }
                let n_j = slot_j.cols;
                let lut = plan.lut_blocks.get(block_count).ok_or_else(|| {
                    SparseSolverError::Invariant {
                        message: format!(
                            "jacobian LUT count mismatch for edge {key}: wrote {}, expected {}",
                            block_count + 1,
                            plan.lut_blocks.len()
                        ),
                    }
                })?;
                let end = lut.start + lut.len;
                let indices = plan.lut_indices.get(lut.start..end).ok_or_else(|| {
                    SparseSolverError::Invariant {
                        message: format!("jacobian LUT indices out of range for edge {key}"),
                    }
                })?;
                let block_len = n_i * n_j;
                let hess_end = hess_cursor + block_len;
                let block = hess.get(hess_cursor..hess_end).ok_or_else(|| {
                    SparseSolverError::Invariant {
                        message: format!("jacobian Hessian buffer too small for edge {key}"),
                    }
                })?;
                let h_view = na::DMatrixView::from_slice(block, n_i, n_j);
                crate::solvers::sparse_solver::workspace::insert_matrix_lut_into(
                    values,
                    &h_view,
                    lut.is_diag,
                    indices,
                );
                hess_cursor = hess_end;
                block_count += 1;
            }
        }
        if block_count != plan.lut_blocks.len() {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "jacobian LUT count mismatch for edge {key}: wrote {block_count}, expected {}",
                    plan.lut_blocks.len()
                ),
            });
        }
        Ok(())
    }
}

impl SparseAssembler {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn try_new(graph: &Graph, ordering: Ordering) -> Result<Self, SparseSolverError> {
        let layout = graph.vertex_layout()?;
        let vertex_map = layout.offsets;
        let cols = layout.total_dof;
        let factor_ids = graph.factor_ids();

        // Upper bound on the block-graph degree sum from factor arities. Used
        // only as a cheap prefilter before building the block adjacency for
        // automatic ordering selection.
        let mut potential_degree_sum = 0usize;
        for &edge_id in &factor_ids {
            let Some(edge) = graph.factor_raw(edge_id) else {
                return Err(SparseSolverError::MissingFactor { edge: edge_id });
            };
            let slots = edge.vertices().len();
            potential_degree_sum =
                potential_degree_sum.saturating_add(slots.saturating_mul(slots.saturating_sub(1)));
            for (slot, &v_id) in edge.vertices().iter().enumerate() {
                let Some(&offset) = vertex_map.get(&v_id) else {
                    return Err(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                    });
                };
                let dof = edge.jacobian_cols(slot).map_err(|source| {
                    SparseSolverError::EdgeEvaluation {
                        edge: edge_id,
                        source,
                    }
                })?;
                if offset + dof > cols {
                    return Err(SparseSolverError::Topology {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                        offset,
                        dof,
                        vertex_acc: cols,
                    });
                }
            }
        }

        let SymbolicBuild {
            symbolic,
            mut jacobian_ws,
        } = Self::build_symbolic(graph, &vertex_map, cols, &factor_ids)?;
        let resolved_ordering = match ordering {
            Ordering::Auto => resolve_auto_ordering(
                graph,
                &layout.ids,
                &vertex_map,
                &layout.dims,
                &factor_ids,
                potential_degree_sum,
            )?,
            other => other,
        };
        let (block_graph, block_incidence) = match resolved_ordering {
            Ordering::Amd | Ordering::Metis => (None, None),
            Ordering::BlockMetis | Ordering::BlockAmd => {
                let (block_graph, _) = build_block_graph(
                    graph,
                    &layout.ids,
                    &vertex_map,
                    &layout.dims,
                    &factor_ids,
                    false,
                )?;
                (Some(block_graph), None)
            }
            Ordering::BlockColamd => {
                let (block_graph, block_incidence) = build_block_graph(
                    graph,
                    &layout.ids,
                    &vertex_map,
                    &layout.dims,
                    &factor_ids,
                    true,
                )?;
                (Some(block_graph), block_incidence)
            }
            Ordering::Auto => unreachable!("automatic ordering must resolve to a concrete variant"),
        };
        let (workspace, orig_to_factored) = SparseWorkspace::new_with_ordering(
            symbolic,
            resolved_ordering,
            block_graph.as_ref(),
            block_incidence.as_ref(),
        )?;
        Self::remap_plan_indices(&mut jacobian_ws, &orig_to_factored)?;
        let layout_sig = LayoutSignature::from_graph(graph)?;
        let (optimizable_diag, fixed_diag) = build_diag_plan(&layout_sig, |row, col| {
            workspace.try_get_value_index_k(row, col)
        })?;
        Ok(Self {
            vertex_map,
            jacobian_ws,
            workspace,
            generation: graph.generation(),
            ordering: resolved_ordering,
            layout_sig,
            scratch: LinearizerScratch::default(),
            optimizable_diag,
            fixed_diag,
            diag_backup: Vec::new(),
            last_chi2: 0.0,
            last_residual_norm_sq: 0.0,
        })
    }

    pub(crate) fn ensure_current(&mut self, graph: &Graph) -> Result<(), SparseSolverError> {
        if self.generation == graph.generation() {
            return Ok(());
        }

        let new_layout = LayoutSignature::from_graph(graph)?;
        let layout_changed = new_layout != self.layout_sig;

        if layout_changed {
            // Append-only layout edits can extend the existing permutation.
            if Self::is_layout_append_compatible(&self.layout_sig, &new_layout)
                && self.rebuild_keeping_perm(graph, new_layout)?
            {
                return Ok(());
            }
            // Unsupported layout change: full rebuild.
            *self = Self::try_new(graph, self.ordering)?;
            return Ok(());
        }

        // Layout unchanged: edge add/remove (or equivalent).
        #[cfg(feature = "par-scatter")]
        self.scratch.invalidate_scatter();
        let outcome = {
            let Self {
                jacobian_ws,
                workspace,
                vertex_map,
                ..
            } = self;
            update_plans_incremental(graph, jacobian_ws, vertex_map, |row, col| {
                workspace.try_get_value_index_k(row, col)
            })?
        };
        match outcome {
            PlanUpdateOutcome::SameFactorIds => {
                // Same layout/edge ids but generation changed (e.g. unchecked replacement): rebuild.
                *self = Self::try_new(graph, self.ordering)?;
            }
            PlanUpdateOutcome::NeedsSymbolicRebuild => {
                // New blocks outside the symbolic pattern: rebuild pattern/factorization, keep permutation.
                if !self.rebuild_keeping_perm(graph, new_layout)? {
                    *self = Self::try_new(graph, self.ordering)?;
                }
                return Ok(());
            }
            PlanUpdateOutcome::Updated => {
                // Removals may leave max_block/max_residual overestimated; harmless.
                self.generation = graph.generation();
                self.layout_sig = new_layout;
            }
        }
        Ok(())
    }

    fn is_layout_append_compatible(old: &LayoutSignature, new: &LayoutSignature) -> bool {
        if new.total_dof < old.total_dof || new.entries.len() < old.entries.len() {
            return false;
        }
        let new_map: HashMap<usize, (usize, usize, bool)> =
            new.entries.iter().map(|e| (e.0, (e.1, e.2, e.3))).collect();
        for (id, off, dof, opt) in &old.entries {
            match new_map.get(id) {
                Some(&(no, nd, nopt)) if no == *off && nd == *dof && nopt == *opt => {}
                _ => return false,
            }
        }
        for (id, off, _dof, _opt) in &new.entries {
            if old.entries.binary_search_by_key(id, |e| e.0).is_ok() {
                continue;
            }
            // New vertex must be appended at/after old total_dof.
            if *off < old.total_dof {
                return false;
            }
        }
        true
    }

    fn rebuild_keeping_perm(
        &mut self,
        graph: &Graph,
        new_layout: LayoutSignature,
    ) -> Result<bool, SparseSolverError> {
        let layout = graph.vertex_layout()?;
        let vertex_map = layout.offsets.clone();
        let cols = layout.total_dof;
        let factor_ids = graph.factor_ids();
        let SymbolicBuild {
            symbolic,
            mut jacobian_ws,
        } = Self::build_symbolic(graph, &vertex_map, cols, &factor_ids)?;
        let Some((workspace, orig_to_factored)) =
            SparseWorkspace::new_reusing_perm(symbolic, self.workspace.perm())?
        else {
            return Ok(false);
        };
        Self::remap_plan_indices(&mut jacobian_ws, &orig_to_factored)?;
        let (optimizable_diag, fixed_diag) = build_diag_plan(&new_layout, |row, col| {
            workspace.try_get_value_index_k(row, col)
        })?;
        self.workspace = workspace;
        self.vertex_map = vertex_map;
        self.layout_sig = new_layout;
        self.generation = graph.generation();
        self.jacobian_ws = jacobian_ws;
        self.optimizable_diag = optimizable_diag;
        self.fixed_diag = fixed_diag;
        #[cfg(feature = "par-scatter")]
        self.scratch.invalidate_scatter();
        Ok(true)
    }

    /// Remaps one factor plan's original-order CSC indices into factored order.
    fn remap_plan_indices_in_plan(
        plan: &mut FactorPlan,
        orig_to_factored: &[usize],
    ) -> Result<(), SparseSolverError> {
        for idx in &mut plan.lut_indices {
            let Some(&mapped) = orig_to_factored.get(*idx) else {
                return Err(SparseSolverError::Invariant {
                    message: format!(
                        "symbolic index {idx} out of range while mapping factored LUT indices"
                    ),
                });
            };
            *idx = mapped;
        }
        Ok(())
    }

    /// Maps original-order CSC indices carried by freshly built plans into the
    /// workspace's factored-order CSC value array.
    fn remap_plan_indices(
        jacobian_ws: &mut JacobianWorkspace,
        orig_to_factored: &[usize],
    ) -> Result<(), SparseSolverError> {
        #[cfg(feature = "par-factors")]
        {
            const PARALLEL_REMAP_THRESHOLD: usize = 16 * 1024;
            let total_indices: usize = jacobian_ws
                .plans
                .iter()
                .map(|plan| plan.lut_indices.len())
                .sum();
            if total_indices >= PARALLEL_REMAP_THRESHOLD {
                jacobian_ws.plans.par_iter_mut().try_for_each(|plan| {
                    Self::remap_plan_indices_in_plan(plan, orig_to_factored)
                })?;
                return Ok(());
            }
        }
        for plan in &mut jacobian_ws.plans {
            Self::remap_plan_indices_in_plan(plan, orig_to_factored)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)] // Symbolic assembly is a single cohesive scan.
    pub(crate) fn build_symbolic(
        graph: &Graph,
        vertex_map: &HashMap<usize, usize>,
        cols: usize,
        factor_ids: &[usize],
    ) -> Result<SymbolicBuild, SparseSolverError> {
        // Capacity estimate: factor blocks + per-vertex diagonal blocks.
        let mut intervals = Vec::with_capacity(factor_ids.len().saturating_mul(16) + cols);
        let mut pending_plans: Vec<PendingFactorPlan> = Vec::with_capacity(factor_ids.len());

        // Reused per-edge slot scratch.
        let mut offsets = Vec::<usize>::new();
        let mut widths = Vec::<usize>::new();
        let mut optimizable = Vec::<bool>::new();

        for &edge_id in factor_ids {
            let Some(edge) = graph.factor_raw(edge_id) else {
                return Err(SparseSolverError::MissingFactor { edge: edge_id });
            };
            let ii = edge.vertices();
            let nslots = ii.len();
            offsets.clear();
            widths.clear();
            optimizable.clear();
            offsets.reserve(nslots);
            widths.reserve(nslots);
            optimizable.reserve(nslots);

            for (slot, &v_id) in ii.iter().enumerate() {
                let Some(vertex) = graph.vertex_raw(v_id) else {
                    return Err(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                    });
                };
                let offset = *vertex_map
                    .get(&v_id)
                    .ok_or(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                    })?;
                let width = edge.jacobian_cols(slot).map_err(|source| {
                    SparseSolverError::EdgeEvaluation {
                        edge: edge_id,
                        source,
                    }
                })?;
                offsets.push(offset);
                widths.push(width);
                optimizable.push(vertex.is_optimizable());
            }

            let max_residual = edge.get_info().ncols();
            let mut max_block = 0usize;
            for &width in &widths {
                max_block = max_block.max(width);
            }

            // Build column intervals directly from the block layout, hoisting
            // per-slot vertex/offset/width lookups out of the slot-pair loop.
            for i in 0..nslots {
                let offset_i = offsets[i];
                let width_i = widths[i];
                let i_optimizable = optimizable[i];
                for j in 0..nslots {
                    // Only include blocks that touch at least one optimizable
                    // variable. Fixed-fixed blocks are irrelevant to the solve.
                    if !i_optimizable && !optimizable[j] {
                        continue;
                    }
                    let normal_start = offsets[j];
                    let normal_end = normal_start + widths[j];
                    for c in 0..width_i {
                        let col_idx = offset_i + c;
                        if col_idx >= cols {
                            continue;
                        }
                        let start = normal_start.max(col_idx);
                        if start < normal_end {
                            intervals.push(Interval {
                                col: col_idx,
                                start,
                                end: normal_end,
                            });
                        }
                    }
                }
            }

            // Record the flat factor plan with block descriptors. Its explicit
            // LUT indices are resolved from the symbolic pattern below.
            let mut slots = Vec::with_capacity(nslots);
            for (slot, &v_id) in ii.iter().enumerate() {
                slots.push(SlotPlan {
                    vertex_id: v_id,
                    offset: if optimizable[slot] { offsets[slot] } else { 0 },
                    optimizable: optimizable[slot],
                    cols: widths[slot],
                });
            }
            let mut blocks = Vec::new();
            for i in 0..nslots {
                if !optimizable[i] {
                    continue;
                }
                let offset_i = offsets[i];
                let rows_i = widths[i];
                for j in 0..nslots {
                    if !optimizable[j] {
                        continue;
                    }
                    let offset_j = offsets[j];
                    let cols_j = widths[j];
                    let is_diag = match offset_i.cmp(&offset_j) {
                        std::cmp::Ordering::Equal => true,
                        std::cmp::Ordering::Greater => false,
                        std::cmp::Ordering::Less => continue,
                    };
                    blocks.push(PendingLutBlock {
                        is_diag,
                        row_offset: offset_i,
                        col_offset: offset_j,
                        rows: rows_i,
                        cols: cols_j,
                    });
                }
            }
            let mut lut_len = 0usize;
            for block in &blocks {
                if block.is_diag {
                    let k = block.rows.min(block.cols);
                    lut_len += k * block.rows - k * (k - 1) / 2;
                } else {
                    lut_len += block.rows * block.cols;
                }
            }
            pending_plans.push(PendingFactorPlan {
                edge_id,
                slots,
                blocks,
                lut_len,
                max_block,
                max_residual,
            });
        }

        // Every vertex needs its diagonal block in the pattern even when no factor
        // touches it: LM adds damping there, GN pins fixed vertices there, and a
        // missing entry leaves a structurally zero pivot.
        for (&v_id, &offset) in vertex_map {
            let Some(vertex) = graph.vertex_raw(v_id) else {
                return Err(SparseSolverError::Invariant {
                    message: format!("vertex {v_id} missing from graph during sparse assembly"),
                });
            };
            let dof = vertex.get_optim_size();
            for c in 0..dof {
                intervals.push(Interval {
                    col: offset + c,
                    start: offset + c,
                    end: offset + dof,
                });
            }
        }

        // Counting-sort intervals into per-column runs; each column's intervals
        // then only need a small local sort before merging.
        let mut col_offsets = vec![0usize; cols + 1];
        for interval in &intervals {
            col_offsets[interval.col + 1] += 1;
        }
        for col in 0..cols {
            col_offsets[col + 1] += col_offsets[col];
        }
        let mut col_cursor = col_offsets[..cols].to_vec();
        let mut sorted_intervals = vec![
            Interval {
                col: 0,
                start: 0,
                end: 0,
            };
            intervals.len()
        ];
        for interval in &intervals {
            let pos = col_cursor[interval.col];
            sorted_intervals[pos] = *interval;
            col_cursor[interval.col] += 1;
        }

        let mut row_i = Vec::with_capacity(intervals.len() * 4);
        let mut col_i = Vec::with_capacity(cols + 1);
        col_i.push(0);
        // Merged row ranges per column, used to resolve off-diagonal LUT block
        // starts directly from the symbolic pattern.
        let mut merged_ranges: Vec<MergedRange> = Vec::new();
        let mut range_col_offsets = Vec::with_capacity(cols + 1);
        range_col_offsets.push(0);

        for col in 0..cols {
            let start_idx = col_offsets[col];
            let end_idx = col_offsets[col + 1];
            if end_idx > start_idx {
                let col_intervals = &mut sorted_intervals[start_idx..end_idx];
                if col_intervals.len() > 1 {
                    col_intervals.sort_unstable_by_key(|a| a.start);
                }
                let first = col_intervals[0];
                let mut curr_start = first.start;
                let mut curr_end = first.end;
                for next in col_intervals.iter().skip(1) {
                    if next.start < curr_end {
                        curr_end = curr_end.max(next.end);
                    } else {
                        merged_ranges.push(MergedRange {
                            start: curr_start,
                            end: curr_end,
                            index: row_i.len(),
                        });
                        row_i.extend(curr_start..curr_end);
                        curr_start = next.start;
                        curr_end = next.end;
                    }
                }
                merged_ranges.push(MergedRange {
                    start: curr_start,
                    end: curr_end,
                    index: row_i.len(),
                });
                row_i.extend(curr_start..curr_end);
            }
            col_i.push(row_i.len());
            range_col_offsets.push(merged_ranges.len());
        }

        let mut jacobian_ws = JacobianWorkspace {
            plans: Vec::with_capacity(pending_plans.len()),
            max_block: 0,
            max_residual: 0,
        };
        for pending in pending_plans {
            jacobian_ws.max_block = jacobian_ws.max_block.max(pending.max_block);
            jacobian_ws.max_residual = jacobian_ws.max_residual.max(pending.max_residual);
            let mut lut_blocks = Vec::with_capacity(pending.blocks.len());
            let mut lut_indices = Vec::with_capacity(pending.lut_len);
            for block in pending.blocks {
                let start = lut_indices.len();
                if block.is_diag {
                    for j_idx in 0..block.cols {
                        if j_idx >= block.rows {
                            continue;
                        }
                        let col = block.col_offset + j_idx;
                        if col >= cols {
                            return Err(missing_sparse_index(block.row_offset + j_idx, col));
                        }
                        let base = col_i[col];
                        let row_start = block.row_offset + j_idx;
                        let row_end = block.row_offset + block.rows - 1;
                        if row_i.get(base) != Some(&row_start)
                            || row_i.get(base + (block.rows - j_idx - 1)) != Some(&row_end)
                        {
                            let missing_row = if row_i.get(base) == Some(&row_start) {
                                row_end
                            } else {
                                row_start
                            };
                            return Err(missing_sparse_index(missing_row, col));
                        }
                        lut_indices.extend(base..base + (block.rows - j_idx));
                    }
                } else if block.rows != 0 {
                    for j_idx in 0..block.cols {
                        let col = block.col_offset + j_idx;
                        if col >= cols {
                            return Err(missing_sparse_index(block.row_offset, col));
                        }
                        let Some(base) = lookup_merged_range_index(
                            &merged_ranges,
                            &range_col_offsets,
                            col,
                            block.row_offset,
                        ) else {
                            return Err(missing_sparse_index(block.row_offset, col));
                        };
                        let row_end = block.row_offset + block.rows - 1;
                        if row_i.get(base) != Some(&block.row_offset)
                            || row_i.get(base + block.rows - 1) != Some(&row_end)
                        {
                            let missing_row = if row_i.get(base) == Some(&block.row_offset) {
                                row_end
                            } else {
                                block.row_offset
                            };
                            return Err(missing_sparse_index(missing_row, col));
                        }
                        lut_indices.extend(base..base + block.rows);
                    }
                }
                lut_blocks.push(LutBlock {
                    is_diag: block.is_diag,
                    len: lut_indices.len() - start,
                    start,
                });
            }
            jacobian_ws.plans.push(FactorPlan {
                edge_id: pending.edge_id,
                slots: pending.slots,
                lut_blocks,
                lut_indices,
            });
        }

        let symbolic = SymbolicSparseColMat::<usize>::new_checked(cols, cols, col_i, None, row_i);
        Ok(SymbolicBuild {
            symbolic,
            jacobian_ws,
        })
    }
}

impl LinearizerScratch {
    pub(crate) fn linearize(
        &mut self,
        graph: &mut Graph,
        jacobian_ws: &JacobianWorkspace,
        neg_grad: &mut na::DVector<f64>,
        values: &mut [f64],
    ) -> Result<(f64, f64), SparseSolverError> {
        #[cfg(feature = "par-factors")]
        {
            self.linearize_parallel(graph, jacobian_ws, neg_grad, values)
        }
        #[cfg(not(feature = "par-factors"))]
        {
            self.linearize_serial(graph, jacobian_ws, neg_grad, values)
        }
    }

    #[cfg(feature = "par-scatter")]
    pub(crate) const fn invalidate_scatter(&mut self) {
        self.scatter_index_dirty = true;
    }

    /// Serial reference path used when `par-factors` is disabled.
    #[cfg(not(feature = "par-factors"))]
    fn linearize_serial(
        &mut self,
        graph: &mut Graph,
        jacobian_ws: &JacobianWorkspace,
        neg_grad: &mut na::DVector<f64>,
        values: &mut [f64],
    ) -> Result<(f64, f64), SparseSolverError> {
        self.ensure_scratch(jacobian_ws);

        let Self {
            jt_info,
            h,
            info_r,
            jt_r,
            ..
        } = self;
        let plans = &jacobian_ws.plans;
        let mut plan_idx = 0usize;
        let mut deferred_error: Option<SparseSolverError> = None;
        let mut chi2_acc = 0.0;
        let mut residual_norm_sq = 0.0;

        let mut visit = |key: usize,
                         edge: &dyn EdgeTrait,
                         vvec: &[&dyn VertexTrait]|
         -> Result<(), SparseSolverError> {
            let plan = plans
                .get(plan_idx)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("symbolic pattern missing factor {key}"),
                })?;
            if plan.edge_id != key {
                return Err(SparseSolverError::Invariant {
                    message: format!(
                        "jacobian plan out of order: expected factor {}, got {key}",
                        plan.edge_id
                    ),
                });
            }
            plan_idx += 1;

            // Preserve error precedence from the former two-pass path: finish
            // linearizing remaining edges before surfacing an assembly error.
            if deferred_error.is_some() {
                return Ok(());
            }
            if let Err(err) = assemble_factor(
                key,
                edge,
                vvec,
                plan,
                neg_grad,
                values,
                jt_info,
                h,
                info_r,
                jt_r,
                &mut chi2_acc,
                &mut residual_norm_sq,
            ) {
                deferred_error = Some(err);
            }
            Ok(())
        };

        graph.for_each_linearized_factor::<SparseSolverError, _>(&mut visit)?;

        if let Some(err) = deferred_error {
            return Err(err);
        }
        if plan_idx != plans.len() {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "jacobian plan has {} factors but graph has {plan_idx}",
                    plans.len()
                ),
            });
        }

        Ok((chi2_acc / 2.0, residual_norm_sq))
    }

    #[cfg(not(feature = "par-factors"))]
    fn ensure_scratch(&mut self, jacobian_ws: &JacobianWorkspace) {
        let (max_block, max_residual) = (jacobian_ws.max_block, jacobian_ws.max_residual);
        if self.jt_info.nrows() < max_block || self.jt_info.ncols() < max_residual {
            self.jt_info = na::DMatrix::<f64>::zeros(max_block, max_residual);
        }
        if self.h.nrows() < max_block || self.h.ncols() < max_block {
            self.h = na::DMatrix::<f64>::zeros(max_block, max_block);
        }
        if self.info_r.len() < max_residual {
            self.info_r = na::DVector::<f64>::zeros(max_residual);
        }
        if self.jt_r.len() < max_block {
            self.jt_r = na::DVector::<f64>::zeros(max_block);
        }
    }

    #[cfg(feature = "par-factors")]
    fn ensure_contributions(&mut self, jacobian_ws: &JacobianWorkspace) {
        let Self {
            contributions,
            contribution_grad,
            contribution_hess,
            ..
        } = self;
        let plans_len = jacobian_ws.plans.len();
        if contributions.len() != plans_len {
            contributions.resize_with(plans_len, FactorContribution::default);
        }
        let mut grad_total = 0usize;
        let mut hess_total = 0usize;
        for (idx, plan) in jacobian_ws.plans.iter().enumerate() {
            let (grad_len, hess_len, _) = contribution_sizes(plan);
            let contrib = &mut contributions[idx];
            if contrib.edge_id != plan.edge_id {
                *contrib = FactorContribution {
                    edge_id: plan.edge_id,
                    ..FactorContribution::default()
                };
            }
            contrib.grad_start = grad_total;
            contrib.grad_len = grad_len;
            contrib.hess_start = hess_total;
            contrib.hess_len = hess_len;
            grad_total += grad_len;
            hess_total += hess_len;
        }
        if contribution_grad.len() != grad_total {
            contribution_grad.resize(grad_total, 0.0);
        }
        if contribution_hess.len() != hess_total {
            contribution_hess.resize(hess_total, 0.0);
        }
    }

    #[cfg(feature = "par-scatter")]
    fn ensure_scatter_index(&mut self, jacobian_ws: &JacobianWorkspace, nnz: usize, dim: usize) {
        if !self.scatter_index_dirty
            && self.scatter_index.nnz == nnz
            && self.scatter_index.dim == dim
        {
            return;
        }
        let profile = std::env::var_os("RLIE_PROFILE")
            .is_some_and(|value| value != std::ffi::OsStr::new("0"));
        let start = profile.then(std::time::Instant::now);
        self.scatter_index = build_scatter_index(&jacobian_ws.plans, nnz, dim);
        self.scatter_index_dirty = false;
        if let Some(start) = start {
            let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[rlie:profile] scatter index build: {elapsed_ms:.3}ms nnz={nnz} dim={dim} factors={} hess_terms={} grad_terms={}",
                jacobian_ws.plans.len(),
                self.scatter_index.hess_terms.len(),
                self.scatter_index.grad_terms.len(),
            );
        }
    }

    /// Parallel local-contribution path used when `par-factors` is enabled.
    ///
    /// Jacobians/residuals are evaluated in parallel, each factor's local
    /// gradient/Hessian blocks are computed in parallel into reusable per-factor
    /// buffers, and the contributions are scattered into the workspace. With
    /// `par-scatter` the scatter is parallel and reduces each workspace entry in
    /// deterministic factor/block order; otherwise it runs serially.
    #[cfg(feature = "par-factors")]
    fn linearize_parallel(
        &mut self,
        graph: &mut Graph,
        jacobian_ws: &JacobianWorkspace,
        neg_grad: &mut na::DVector<f64>,
        values: &mut [f64],
    ) -> Result<(f64, f64), SparseSolverError> {
        let profile = std::env::var_os("RLIE_PROFILE")
            .is_some_and(|value| value != std::ffi::OsStr::new("0"));
        let start = profile.then(std::time::Instant::now);

        self.ensure_contributions(jacobian_ws);
        #[cfg(feature = "par-scatter")]
        {
            let nnz = values.len();
            let dim = neg_grad.len();
            self.ensure_scatter_index(jacobian_ws, nnz, dim);
        }

        let factor_count = graph.factor_count();
        let Self {
            contributions,
            contribution_grad,
            contribution_hess,
            #[cfg(feature = "par-scatter")]
            scatter_index,
            ..
        } = self;
        let plans = &jacobian_ws.plans;
        if factor_count > plans.len() {
            let missing_key = graph
                .factor_ids()
                .get(plans.len())
                .copied()
                .unwrap_or_default();
            return Err(SparseSolverError::Invariant {
                message: format!("symbolic pattern missing factor {missing_key}"),
            });
        }
        if factor_count < plans.len() {
            return Err(SparseSolverError::Invariant {
                message: format!(
                    "jacobian plan has {} factors but graph has {factor_count}",
                    plans.len()
                ),
            });
        }

        let mut outputs: Vec<FactorOutput<'_>> = Vec::with_capacity(plans.len());
        let mut grad_rest = contribution_grad.as_mut_slice();
        let mut hess_rest = contribution_hess.as_mut_slice();
        for (plan, contrib) in plans.iter().zip(contributions.iter_mut()) {
            debug_assert_eq!(contrib.grad_len, contribution_sizes(plan).0);
            debug_assert_eq!(contrib.hess_len, contribution_sizes(plan).1);
            let (grad_slice, rest) = grad_rest.split_at_mut(contrib.grad_len);
            grad_rest = rest;
            let (hess_slice, rest) = hess_rest.split_at_mut(contrib.hess_len);
            hess_rest = rest;
            outputs.push(FactorOutput {
                grad: grad_slice,
                hess: hess_slice,
                meta: contrib,
            });
        }
        debug_assert!(grad_rest.is_empty() && hess_rest.is_empty());

        graph.par_linearize_and_for_each_factor::<FactorOutput<'_>, SparseSolverError, _>(
            &mut outputs,
            |idx, key, edge, vvec, out| {
                let plan = plans.get(idx).ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("symbolic pattern missing factor {key}"),
                })?;
                if plan.edge_id != key {
                    return Err(SparseSolverError::Invariant {
                        message: format!(
                            "jacobian plan out of order: expected factor {}, got {key}",
                            plan.edge_id
                        ),
                    });
                }
                let FactorOutput { grad, hess, meta } = out;
                meta.error = None;
                if let Err(err) =
                    compute_factor_contribution(key, edge, vvec, plan, grad, hess, meta)
                {
                    meta.error = Some(err);
                }
                Ok(())
            },
        )?;
        drop(outputs);
        let compute_done = profile.then(std::time::Instant::now);

        let mut chi2_acc = 0.0;
        let mut residual_norm_sq = 0.0;
        let mut deferred_error: Option<SparseSolverError> = None;
        #[cfg(not(feature = "par-scatter"))]
        for (plan, contrib) in plans.iter().zip(contributions.iter()) {
            if deferred_error.is_some() {
                continue;
            }
            if let Some(err) = &contrib.error {
                deferred_error = Some(err.clone());
                continue;
            }
            if let Err(err) = scatter_factor_contribution(
                plan.edge_id,
                plan,
                contrib,
                contribution_grad.as_slice(),
                contribution_hess.as_slice(),
                neg_grad,
                values,
                &mut chi2_acc,
                &mut residual_norm_sq,
            ) {
                deferred_error = Some(err);
            }
        }
        #[cfg(feature = "par-scatter")]
        {
            let has_contrib_error = contributions.iter().any(|c| c.error.is_some());
            if has_contrib_error {
                // Preserve exact first-error precedence and partial-scatter
                // semantics on the rare failure path.
                for (plan, contrib) in plans.iter().zip(contributions.iter()) {
                    if deferred_error.is_some() {
                        continue;
                    }
                    if let Some(err) = &contrib.error {
                        deferred_error = Some(err.clone());
                        continue;
                    }
                    if let Err(err) = scatter_factor_contribution(
                        plan.edge_id,
                        plan,
                        contrib,
                        contribution_grad.as_slice(),
                        contribution_hess.as_slice(),
                        neg_grad,
                        values,
                        &mut chi2_acc,
                        &mut residual_norm_sq,
                    ) {
                        deferred_error = Some(err);
                    }
                }
            } else {
                for contrib in contributions.iter() {
                    chi2_acc += 2.0 * contrib.edge_chi2;
                    residual_norm_sq += contrib.residual_norm_sq;
                }
                scatter_contributions_parallel(
                    contribution_grad.as_slice(),
                    contribution_hess.as_slice(),
                    scatter_index,
                    neg_grad,
                    values,
                );
            }
        }
        let scatter_done = profile.then(std::time::Instant::now);

        if let (Some(start), Some(compute_done), Some(scatter_done)) =
            (start, compute_done, scatter_done)
        {
            let compute_ms = compute_done.duration_since(start).as_secs_f64() * 1e3;
            let scatter_ms = scatter_done.duration_since(compute_done).as_secs_f64() * 1e3;
            let total_ms = scatter_done.duration_since(start).as_secs_f64() * 1e3;
            eprintln!(
                "[rlie:profile] linearize: fused={compute_ms:.3}ms scatter={scatter_ms:.3}ms total={total_ms:.3}ms factors={}",
                plans.len()
            );
        }

        if let Some(err) = deferred_error {
            return Err(err);
        }
        Ok((chi2_acc / 2.0, residual_norm_sq))
    }
}

impl SparseAssembler {
    /// Linearize all factors and assemble the sparse normal equations.
    /// Returns the largest absolute gradient component.
    ///
    /// Jacobian computation and sparse assembly are fused into a single
    /// factor-order pass: each edge is linearized and immediately scattered into
    /// the workspace using its precomputed [`FactorPlan`]. With `par-factors`,
    /// Jacobian computation and per-factor local contribution assembly run in
    /// parallel, followed by a deterministic scatter into the workspace (serial
    /// by default, parallel with `par-scatter`).
    pub(crate) fn linearize(&mut self, graph: &mut Graph) -> Result<f64, SparseSolverError> {
        self.ensure_current(graph)?;
        self.workspace.reset_val();

        let (total_chi2, residual_norm_sq) = {
            let Self {
                jacobian_ws,
                workspace,
                scratch,
                ..
            } = self;
            scratch.linearize(
                graph,
                jacobian_ws,
                &mut workspace.neg_grad,
                workspace.mat.val_mut(),
            )?
        };

        if !total_chi2.is_finite() {
            return Err(SparseSolverError::Graph(GraphError::NonFinite {
                message: "graph chi2 is non-finite".to_owned(),
            }));
        }
        self.last_chi2 = total_chi2;
        self.last_residual_norm_sq = residual_norm_sq;

        Ok(self
            .workspace
            .neg_grad
            .iter()
            .map(|t| t.abs())
            .fold(0.0, f64::max))
    }

    pub(crate) const fn chi2(&self) -> f64 {
        self.last_chi2
    }

    pub(crate) fn residual_norm(&self) -> f64 {
        self.last_residual_norm_sq.sqrt()
    }

    pub(crate) const fn gradient(&self) -> &na::DVector<f64> {
        &self.workspace.neg_grad
    }

    #[cfg(test)]
    pub(crate) fn workspace_values_ptr(&self) -> *const f64 {
        self.workspace.mat.val().as_ptr()
    }

    pub(crate) fn hessian_mul(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        self.workspace.sym_mul_lower(x)
    }

    /// Solve the assembled normal equations. `None` pins fixed vertices for a
    /// Gauss-Newton step; `Some(lambda)` adds Marquardt-style damping
    /// (`lambda * max(|H_ii|, 1e-6)`) to optimizable vertices and pins fixed ones.
    ///
    /// Diagonal modifications are restored after the solve so repeated solves do
    /// not double-damp/pin the assembled Hessian.
    pub(crate) fn solve(
        &mut self,
        graph: &Graph,
        damping: Option<f64>,
    ) -> Result<na::DVector<f64>, SparseSolverError> {
        self.ensure_current(graph)?;
        let Self {
            workspace,
            optimizable_diag,
            fixed_diag,
            diag_backup,
            ..
        } = self;

        let state = apply_diagonal_adjustment(
            workspace.mat.val_mut(),
            optimizable_diag,
            fixed_diag,
            diag_backup,
            damping,
        );
        // Preserve the assembled gradient so a repeated solve at the same linearization
        // can solve from the same right-hand side without re-linearizing.
        let grad = workspace.neg_grad.clone();
        let solve_res = workspace.solve();
        let sol = std::mem::replace(&mut workspace.neg_grad, grad);
        restore_diagonal_adjustment(
            workspace.mat.val_mut(),
            optimizable_diag,
            fixed_diag,
            diag_backup,
            state,
        );
        solve_res?;
        Ok(sol)
    }
}

#[allow(clippy::use_self)]
impl SparseAssemblerOps for SparseAssembler {
    type Error = SparseSolverError;

    fn linearize(&mut self, graph: &mut Graph) -> Result<f64, Self::Error> {
        Self::linearize(self, graph)
    }

    fn solve(
        &mut self,
        graph: &Graph,
        damping: Option<f64>,
    ) -> Result<na::DVector<f64>, Self::Error> {
        Self::solve(self, graph, damping)
    }

    fn chi2(&self) -> f64 {
        Self::chi2(self)
    }

    fn residual_norm(&self) -> f64 {
        Self::residual_norm(self)
    }

    fn gradient(&self) -> &na::DVector<f64> {
        Self::gradient(self)
    }

    fn hessian_mul(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        Self::hessian_mul(self, x)
    }
}

pub(crate) struct SymbolicBuild {
    pub(crate) symbolic: SymbolicSparseColMat<usize>,
    /// Plans carry original-order symbolic CSC indices until
    /// [`SparseAssembler::remap_plan_indices`] maps them to factored order.
    pub(crate) jacobian_ws: JacobianWorkspace,
}

struct PendingFactorPlan {
    edge_id: usize,
    slots: Vec<SlotPlan>,
    blocks: Vec<PendingLutBlock>,
    lut_len: usize,
    max_block: usize,
    max_residual: usize,
}

struct PendingLutBlock {
    is_diag: bool,
    row_offset: usize,
    col_offset: usize,
    rows: usize,
    cols: usize,
}

#[derive(Clone, Copy)]
struct MergedRange {
    start: usize,
    end: usize,
    index: usize,
}

fn missing_sparse_index(row: usize, col: usize) -> SparseSolverError {
    SparseSolverError::Invariant {
        message: format!("missing sparse index ({row}, {col}) in symbolic pattern"),
    }
}

fn lookup_merged_range_index(
    merged_ranges: &[MergedRange],
    range_col_offsets: &[usize],
    col: usize,
    row: usize,
) -> Option<usize> {
    let start = *range_col_offsets.get(col)?;
    let end = *range_col_offsets.get(col + 1)?;
    let ranges = merged_ranges.get(start..end)?;
    let pos = ranges.partition_point(|r| r.start <= row);
    let range = ranges.get(pos.checked_sub(1)?)?;
    (row < range.end).then_some(range.index + (row - range.start))
}

enum FactorPlanBuild {
    Ready {
        plan: FactorPlan,
        max_block: usize,
        max_residual: usize,
    },
    /// A new edge requires sparse entries not present in the current symbolic pattern.
    MissingIndex,
}

#[derive(Default, Debug, Clone)]
pub(crate) struct JacobianWorkspace {
    /// Flat per-factor plans in ascending factor-id order.
    pub(crate) plans: Vec<FactorPlan>,
    /// Largest vertex block and residual dimension over all edges. The
    /// linearize scratch is allocated from these once, so it does not assume
    /// a particular Lie group or `DoF` count.
    pub(crate) max_block: usize,
    pub(crate) max_residual: usize,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct FactorPlan {
    pub(crate) edge_id: usize,
    pub(crate) slots: Vec<SlotPlan>,
    pub(crate) lut_blocks: Vec<LutBlock>,
    /// Flattened scatter indices referenced by `lut_blocks`.
    pub(crate) lut_indices: Vec<usize>,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlotPlan {
    pub(crate) vertex_id: usize,
    /// Column offset in the sparse Hessian (valid for optimizable slots).
    pub(crate) offset: usize,
    pub(crate) optimizable: bool,
    pub(crate) cols: usize,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct LutBlock {
    pub(crate) is_diag: bool,
    /// Number of flattened indices used by this block.
    pub(crate) len: usize,
    /// Start offset into `FactorPlan::lut_indices`.
    pub(crate) start: usize,
}

/// State returned by [`apply_diagonal_adjustment`] so the caller can restore
/// the Hessian diagonal after solving.
#[derive(Clone, Copy)]
pub(crate) enum DiagonalAdjustment {
    Damped { optimizable_len: usize },
    PinnedOnly,
}

/// Adds LM damping and pins fixed diagonals for one solve attempt.
///
/// The caller must call [`restore_diagonal_adjustment`] even when the solve
/// fails so repeated damped retries start from the true assembled Hessian.
pub(crate) fn apply_diagonal_adjustment(
    values: &mut [f64],
    optimizable_diag: &[usize],
    fixed_diag: &[usize],
    diag_backup: &mut Vec<f64>,
    damping: Option<f64>,
) -> DiagonalAdjustment {
    match damping {
        Some(lambda) => {
            let optimizable_len = optimizable_diag.len();
            let total = optimizable_len + fixed_diag.len();
            diag_backup.resize(total, 0.0);
            for (slot, &idx) in optimizable_diag.iter().enumerate() {
                let value = &mut values[idx];
                diag_backup[slot] = *value;
                let scale = value.abs().max(1e-6);
                *value += lambda * scale;
            }
            for (k, &idx) in fixed_diag.iter().enumerate() {
                let value = &mut values[idx];
                diag_backup[optimizable_len + k] = *value;
                *value = 1.0;
            }
            DiagonalAdjustment::Damped { optimizable_len }
        }
        None => {
            diag_backup.resize(fixed_diag.len(), 0.0);
            for (slot, &idx) in fixed_diag.iter().enumerate() {
                let value = &mut values[idx];
                diag_backup[slot] = *value;
                *value = 1.0;
            }
            DiagonalAdjustment::PinnedOnly
        }
    }
}

/// Restores the original Hessian diagonal after [`apply_diagonal_adjustment`].
pub(crate) fn restore_diagonal_adjustment(
    values: &mut [f64],
    optimizable_diag: &[usize],
    fixed_diag: &[usize],
    diag_backup: &[f64],
    adjustment: DiagonalAdjustment,
) {
    match adjustment {
        DiagonalAdjustment::Damped { optimizable_len } => {
            for (slot, &idx) in optimizable_diag.iter().enumerate() {
                values[idx] = diag_backup[slot];
            }
            for (k, &idx) in fixed_diag.iter().enumerate() {
                values[idx] = diag_backup[optimizable_len + k];
            }
        }
        DiagonalAdjustment::PinnedOnly => {
            for (slot, &idx) in fixed_diag.iter().enumerate() {
                values[idx] = diag_backup[slot];
            }
        }
    }
}

/// Builds the optimizable/fixed diagonal CSC index plans for a vertex layout.
pub(crate) fn build_diag_plan(
    layout_sig: &LayoutSignature,
    lookup: impl Fn(usize, usize) -> Option<usize>,
) -> Result<(Vec<usize>, Vec<usize>), SparseSolverError> {
    let mut optimizable_diag = Vec::new();
    let mut fixed_diag = Vec::new();
    for (id, offset, dof, is_optimizable) in &layout_sig.entries {
        let target = if *is_optimizable {
            &mut optimizable_diag
        } else {
            &mut fixed_diag
        };
        for k in 0..*dof {
            let idx = offset + k;
            let pos = lookup(idx, idx).ok_or_else(|| SparseSolverError::Invariant {
                message: format!(
                    "missing diagonal entry for vertex {id} dof {k} in symbolic pattern"
                ),
            })?;
            target.push(pos);
        }
    }
    Ok((optimizable_diag, fixed_diag))
}

/// Result of incrementally updating factor plans after edge add/remove edits.
pub(crate) enum PlanUpdateOutcome {
    /// Generation changed without any factor-id set change; caller rebuilds.
    SameFactorIds,
    /// Plans were updated in place; symbolic pattern/workspace stays valid.
    Updated,
    /// A new factor needs sparse entries outside the current symbolic pattern.
    NeedsSymbolicRebuild,
}

/// Updates `jacobian_ws.plans` for edge removals/additions when the vertex
/// layout is unchanged. `lookup` resolves original-order `(row, col)` entries
/// in the caller's numeric workspace.
pub(crate) fn update_plans_incremental(
    graph: &Graph,
    jacobian_ws: &mut JacobianWorkspace,
    vertex_map: &HashMap<usize, usize>,
    lookup: impl Fn(usize, usize) -> Option<usize>,
) -> Result<PlanUpdateOutcome, SparseSolverError> {
    let new_factor_ids: HashSet<usize> = graph.factor_ids().into_iter().collect();
    let old_factor_ids: HashSet<usize> =
        jacobian_ws.plans.iter().map(|plan| plan.edge_id).collect();
    if new_factor_ids == old_factor_ids {
        return Ok(PlanUpdateOutcome::SameFactorIds);
    }

    // Removals: drop plan entries. Existing symbolic pattern is a safe superset.
    jacobian_ws
        .plans
        .retain(|plan| new_factor_ids.contains(&plan.edge_id));

    let mut added: Vec<usize> = new_factor_ids
        .iter()
        .copied()
        .filter(|id| !old_factor_ids.contains(id))
        .collect();
    added.sort_unstable();

    if !added.is_empty() {
        let mut new_entries = Vec::with_capacity(added.len());
        let mut needs_pattern_rebuild = false;
        for edge_id in added {
            let Some(edge) = graph.factor_raw(edge_id) else {
                return Err(SparseSolverError::MissingFactor { edge: edge_id });
            };
            match build_factor_plan_with_lookup(graph, edge_id, edge, vertex_map, &lookup)? {
                FactorPlanBuild::Ready {
                    plan,
                    max_block,
                    max_residual,
                } => new_entries.push((plan, max_block, max_residual)),
                FactorPlanBuild::MissingIndex => {
                    needs_pattern_rebuild = true;
                    break;
                }
            }
        }
        if needs_pattern_rebuild {
            return Ok(PlanUpdateOutcome::NeedsSymbolicRebuild);
        }
        for (plan, max_block, max_residual) in new_entries {
            jacobian_ws.max_block = jacobian_ws.max_block.max(max_block);
            jacobian_ws.max_residual = jacobian_ws.max_residual.max(max_residual);
            jacobian_ws.plans.push(plan);
        }
        // Keep plans aligned with ascending factor-id iteration.
        jacobian_ws.plans.sort_unstable_by_key(|plan| plan.edge_id);
    }

    Ok(PlanUpdateOutcome::Updated)
}

/// Build a flat assembly plan for one factor: per-slot offsets/optimizability
/// and the flattened Hessian scatter LUT.
fn build_factor_plan_with_lookup(
    graph: &Graph,
    edge_id: usize,
    edge: &dyn EdgeTrait,
    vertex_map: &HashMap<usize, usize>,
    lookup: &impl Fn(usize, usize) -> Option<usize>,
) -> Result<FactorPlanBuild, SparseSolverError> {
    let ii = edge.vertices();
    let mut slots = Vec::with_capacity(ii.len());
    let mut optimizable = Vec::with_capacity(ii.len());
    for &v_id in ii {
        let Some(vertex) = graph.vertex_raw(v_id) else {
            return Err(GraphError::UnknownVertex { id: v_id }.into());
        };
        optimizable.push(vertex.is_optimizable());
    }

    let max_residual = edge.get_info().ncols();
    let mut max_block = 0usize;
    for (slot, &is_opt) in optimizable.iter().enumerate() {
        let cols =
            edge.jacobian_cols(slot)
                .map_err(|source| SparseSolverError::EdgeEvaluation {
                    edge: edge_id,
                    source,
                })?;
        max_block = max_block.max(cols);
        slots.push(SlotPlan {
            vertex_id: ii[slot],
            offset: 0,
            optimizable: is_opt,
            cols,
        });
    }

    let mut plan = FactorPlan {
        edge_id,
        slots,
        lut_blocks: Vec::new(),
        lut_indices: Vec::new(),
    };
    for i in 0..ii.len() {
        if !plan.slots[i].optimizable {
            continue;
        }
        let offset_i = *vertex_map
            .get(&ii[i])
            .ok_or(SparseSolverError::MissingVertexMap {
                edge: edge_id,
                slot: i,
                vertex: ii[i],
            })?;
        let rows_i = plan.slots[i].cols;
        plan.slots[i].offset = offset_i;

        for j in 0..ii.len() {
            if !plan.slots[j].optimizable {
                continue;
            }
            let cols_j = plan.slots[j].cols;
            let offset_j = *vertex_map
                .get(&ii[j])
                .ok_or(SparseSolverError::MissingVertexMap {
                    edge: edge_id,
                    slot: j,
                    vertex: ii[j],
                })?;
            plan.slots[j].offset = offset_j;

            if offset_i == offset_j {
                let start = plan.lut_indices.len();
                for j_idx in 0..cols_j {
                    for i_idx in j_idx..rows_i {
                        let row = offset_i + i_idx;
                        let col = offset_j + j_idx;
                        let Some(idx) = lookup(row, col) else {
                            return Ok(FactorPlanBuild::MissingIndex);
                        };
                        plan.lut_indices.push(idx);
                    }
                }
                plan.lut_blocks.push(LutBlock {
                    is_diag: true,
                    len: plan.lut_indices.len() - start,
                    start,
                });
            } else if offset_j < offset_i {
                let start = plan.lut_indices.len();
                for j_idx in 0..cols_j {
                    for i_idx in 0..rows_i {
                        let row = offset_i + i_idx;
                        let col = offset_j + j_idx;
                        let Some(idx) = lookup(row, col) else {
                            return Ok(FactorPlanBuild::MissingIndex);
                        };
                        plan.lut_indices.push(idx);
                    }
                }
                plan.lut_blocks.push(LutBlock {
                    is_diag: false,
                    len: plan.lut_indices.len() - start,
                    start,
                });
            }
        }
    }

    Ok(FactorPlanBuild::Ready {
        plan,
        max_block,
        max_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::SqMatrixTrait;
    use crate::vertices::vertex::{SE2Vertex, VertexId};
    use nalgebra as na;

    fn add_between(g: &mut Graph, a: usize, b: usize, dx: f64, dy: f64, dtheta: f64) -> usize {
        let e = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([dx, dy, dtheta]).eexp(),
            [a, b],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.add_edge(e).unwrap().as_usize()
    }

    fn perm_fwd(a: &SparseAssembler) -> Vec<usize> {
        a.workspace.perm().as_ref().arrays().0.to_vec()
    }

    fn build_chain3() -> (Graph, usize, usize, usize) {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
            .unwrap()
            .as_usize();
        let v1 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.1, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        let v2 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.2, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v0, v1, 1.0, 0.0, 0.0);
        add_between(&mut g, v1, v2, 1.0, 0.0, 0.0);
        (g, v0, v1, v2)
    }

    fn solve_delta(g: &mut Graph, a: &mut SparseAssembler) -> na::DVector<f64> {
        let _ = a.linearize(g).unwrap();
        let delta = a.solve(g, None).unwrap();
        assert!(delta.iter().all(|v| v.is_finite()));
        delta
    }

    fn reference_symbolic(
        graph: &Graph,
        vertex_map: &HashMap<usize, usize>,
        cols: usize,
        factor_ids: &[usize],
    ) -> (Vec<usize>, Vec<usize>) {
        let mut intervals = Vec::new();
        for &edge_id in factor_ids {
            let edge = graph.factor_raw(edge_id).unwrap();
            let ii = edge.vertices();
            for i in 0..ii.len() {
                let vtx_i = graph.vertex_raw(ii[i]).unwrap();
                let offset_i = vertex_map[&ii[i]];
                let width = edge.jacobian_cols(i).unwrap();
                let i_optimizable = vtx_i.is_optimizable();
                for j in 0..ii.len() {
                    let vtx_j = graph.vertex_raw(ii[j]).unwrap();
                    if !i_optimizable && !vtx_j.is_optimizable() {
                        continue;
                    }
                    let offset_j = vertex_map[&ii[j]];
                    let height = edge.jacobian_cols(j).unwrap();
                    let normal_start = offset_j;
                    let normal_end = offset_j + height;
                    for c in 0..width {
                        let col_idx = offset_i + c;
                        if col_idx >= cols {
                            continue;
                        }
                        let clamped_start = normal_start.max(col_idx);
                        if clamped_start <= normal_end {
                            intervals.push(Interval {
                                col: col_idx,
                                start: clamped_start,
                                end: normal_end,
                            });
                        }
                    }
                }
            }
        }
        for (&v_id, &offset) in vertex_map {
            let vertex = graph.vertex_raw(v_id).unwrap();
            let dof = vertex.get_optim_size();
            for c in 0..dof {
                intervals.push(Interval {
                    col: offset + c,
                    start: offset + c,
                    end: offset + dof,
                });
            }
        }
        intervals.sort_unstable_by_key(|k| k.col);
        let mut row_i = Vec::new();
        let mut col_i = vec![0];
        let mut end_idx = 0;
        while end_idx < intervals.len() {
            let current_col = intervals[end_idx].col;
            while col_i.len() < current_col + 1 {
                col_i.push(row_i.len());
            }
            let start_idx = end_idx;
            while end_idx < intervals.len() && intervals[end_idx].col == current_col {
                end_idx += 1;
            }
            let col_intervals = &mut intervals[start_idx..end_idx];
            col_intervals.sort_unstable_by_key(|a| a.start);
            if let Some(first) = col_intervals.first() {
                let mut curr_start = first.start;
                let mut curr_end = first.end;
                for next in col_intervals.iter().skip(1) {
                    if next.start < curr_end {
                        curr_end = curr_end.max(next.end);
                    } else {
                        row_i.extend(curr_start..curr_end);
                        curr_start = next.start;
                        curr_end = next.end;
                    }
                }
                row_i.extend(curr_start..curr_end);
            }
        }
        while col_i.len() < cols + 1 {
            col_i.push(row_i.len());
        }
        (col_i, row_i)
    }

    fn reference_plan_for_edge(
        graph: &Graph,
        edge_id: usize,
        vertex_map: &HashMap<usize, usize>,
        workspace: &SparseWorkspace,
    ) -> FactorPlan {
        let edge = graph.factor_raw(edge_id).unwrap();
        let ii = edge.vertices();
        let mut slots = Vec::with_capacity(ii.len());
        let mut optimizable = Vec::with_capacity(ii.len());
        for &v_id in ii {
            let vertex = graph.vertex_raw(v_id).unwrap();
            optimizable.push(vertex.is_optimizable());
        }
        for (slot, &is_opt) in optimizable.iter().enumerate() {
            let cols = edge.jacobian_cols(slot).unwrap();
            slots.push(SlotPlan {
                vertex_id: ii[slot],
                offset: 0,
                optimizable: is_opt,
                cols,
            });
        }
        let mut plan = FactorPlan {
            edge_id,
            slots,
            lut_blocks: Vec::new(),
            lut_indices: Vec::new(),
        };
        for i in 0..ii.len() {
            if !plan.slots[i].optimizable {
                continue;
            }
            let offset_i = vertex_map[&ii[i]];
            let rows_i = plan.slots[i].cols;
            plan.slots[i].offset = offset_i;
            for j in 0..ii.len() {
                if !plan.slots[j].optimizable {
                    continue;
                }
                let cols_j = plan.slots[j].cols;
                let offset_j = vertex_map[&ii[j]];
                plan.slots[j].offset = offset_j;
                if offset_i == offset_j {
                    let start = plan.lut_indices.len();
                    for j_idx in 0..cols_j {
                        for i_idx in j_idx..rows_i {
                            let row = offset_i + i_idx;
                            let col = offset_j + j_idx;
                            plan.lut_indices
                                .push(workspace.try_get_value_index_k(row, col).unwrap());
                        }
                    }
                    plan.lut_blocks.push(LutBlock {
                        is_diag: true,
                        len: plan.lut_indices.len() - start,
                        start,
                    });
                } else if offset_j < offset_i {
                    let start = plan.lut_indices.len();
                    for j_idx in 0..cols_j {
                        for i_idx in 0..rows_i {
                            let row = offset_i + i_idx;
                            let col = offset_j + j_idx;
                            plan.lut_indices
                                .push(workspace.try_get_value_index_k(row, col).unwrap());
                        }
                    }
                    plan.lut_blocks.push(LutBlock {
                        is_diag: false,
                        len: plan.lut_indices.len() - start,
                        start,
                    });
                }
            }
        }
        plan
    }

    fn assert_plans_match_reference(graph: &Graph, assembler: &SparseAssembler) {
        let layout = graph.vertex_layout().unwrap();
        let factor_ids = graph.factor_ids();
        assert_eq!(assembler.jacobian_ws.plans.len(), factor_ids.len());
        let mut max_block = 0usize;
        let mut max_residual = 0usize;
        for (plan, edge_id) in assembler.jacobian_ws.plans.iter().zip(factor_ids.iter()) {
            let edge = graph.factor_raw(*edge_id).unwrap();
            max_residual = max_residual.max(edge.get_info().ncols());
            for slot in 0..edge.vertices().len() {
                max_block = max_block.max(edge.jacobian_cols(slot).unwrap());
            }
            let expected =
                reference_plan_for_edge(graph, *edge_id, &layout.offsets, &assembler.workspace);
            assert_eq!(
                plan, &expected,
                "factored LUT plan mismatch for edge {edge_id}"
            );
        }
        assert_eq!(assembler.jacobian_ws.max_block, max_block);
        assert_eq!(assembler.jacobian_ws.max_residual, max_residual);
    }

    fn assert_symbolic_pattern_matches_reference(graph: &Graph) {
        let layout = graph.vertex_layout().unwrap();
        let factor_ids = graph.factor_ids();
        let expected = reference_symbolic(graph, &layout.offsets, layout.total_dof, &factor_ids);
        let SymbolicBuild { symbolic, .. } =
            SparseAssembler::build_symbolic(graph, &layout.offsets, layout.total_dof, &factor_ids)
                .unwrap();
        assert_eq!(symbolic.col_ptr(), expected.0.as_slice());
        assert_eq!(symbolic.row_idx(), expected.1.as_slice());
    }

    fn build_mixed_graph() -> Graph {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
            .unwrap()
            .as_usize();
        let v1 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.1, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        let v2 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.2, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        let v3 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.3, 0.0, 0.0]).eexp(),
                false,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v0, v1, 1.0, 0.0, 0.0);
        add_between(&mut g, v1, v2, 1.0, 0.0, 0.0);
        add_between(&mut g, v2, v3, 1.0, 0.0, 0.0);
        // Fixed-fixed edge: its blocks are absent from the pattern, but it still
        // gets an (empty) plan entry and determines max_residual/max_block.
        add_between(&mut g, v0, v3, 2.0, 0.0, 0.0);
        g
    }

    #[test]
    fn symbolic_pattern_and_factored_luts_match_reference_setup() {
        let g = build_mixed_graph();
        assert_symbolic_pattern_matches_reference(&g);
        let assembler = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        assert_plans_match_reference(&g, &assembler);
        let nnz = assembler.workspace.mat.compute_nnz();
        for plan in &assembler.jacobian_ws.plans {
            assert!(plan.lut_indices.iter().all(|&idx| idx < nnz));
        }
    }

    #[test]
    fn factored_luts_match_reference_after_incremental_edits() {
        let mut g = build_mixed_graph();
        let layout = g.vertex_layout().unwrap();
        let v0 = layout.ids[0];
        let v1 = layout.ids[1];
        let v2 = layout.ids[2];
        let v4 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.4, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v0, v4, 1.4, 0.0, 0.0);
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        assert_symbolic_pattern_matches_reference(&g);
        let mut assembler = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        assert_plans_match_reference(&g, &assembler);

        // Removal: plan entry is dropped while remaining plans stay valid. The
        // symbolic pattern intentionally remains a superset.
        g.remove_edge_raw(e02).unwrap();
        assembler.ensure_current(&g).unwrap();
        assert_plans_match_reference(&g, &assembler);

        // Covered edge add: plan resolved directly against existing pattern.
        add_between(&mut g, v1, v0, 0.5, 0.1, 0.0);
        assembler.ensure_current(&g).unwrap();
        assert_plans_match_reference(&g, &assembler);

        // New optimizable-optimizable block add: pattern + plan LUT rebuilt
        // while reusing the permutation.
        add_between(&mut g, v2, v4, 2.1, 0.0, 0.0);
        assembler.ensure_current(&g).unwrap();
        assert_symbolic_pattern_matches_reference(&g);
        assert_plans_match_reference(&g, &assembler);

        let delta = solve_delta(&mut g, &mut assembler);
        assert_eq!(delta.len(), assembler.workspace.dim());
    }

    #[test]
    fn repeated_damped_solves_reuse_same_linearization() {
        let (mut g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let _ = a.linearize(&mut g).unwrap();
        let grad_before = a.gradient().clone();
        let d1 = a.solve(&g, Some(1e-3)).unwrap();
        let d2 = a.solve(&g, Some(1e-3)).unwrap();
        let d3 = a.solve(&g, Some(1.0)).unwrap();
        let grad_after = a.gradient().clone();
        assert!(d1.iter().all(|v| v.is_finite()));
        assert_eq!(
            grad_before, grad_after,
            "damped solve must preserve the assembled gradient for retries"
        );
        assert!(
            (&d1 - &d2).norm() < 1e-12,
            "same damping on the same linearization should reproduce the delta"
        );
        assert!(
            (&d1 - &d3).norm() > 1e-6,
            "changing damping should change the retried delta"
        );
    }

    #[test]
    fn edge_removal_is_incremental_and_keeps_solution() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let perm_before = perm_fwd(&a);
        solve_delta(&mut g, &mut a);

        g.remove_edge_raw(e02).unwrap();
        a.ensure_current(&g).unwrap();
        assert_eq!(
            perm_before,
            perm_fwd(&a),
            "removal should keep perm/symbolic"
        );
        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn edge_add_covered_by_existing_pattern_is_incremental() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        g.remove_edge_raw(e02).unwrap();
        a.ensure_current(&g).unwrap();
        let perm_before = perm_fwd(&a);

        let _e02b = add_between(&mut g, v0, v2, 2.1, 0.0, 0.0);
        a.ensure_current(&g).unwrap();
        assert_eq!(
            perm_before,
            perm_fwd(&a),
            "covered edge add should not rebuild perm"
        );
        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn edge_add_new_block_reuses_perm_without_metis() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let perm_before = perm_fwd(&a);
        let dim_before = a.workspace.dim();

        // Adds a new 0-2 block not present before: pattern grows, but perm can be reused.
        let _e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        a.ensure_current(&g).unwrap();
        assert_eq!(dim_before, a.workspace.dim());
        assert_eq!(
            perm_before,
            perm_fwd(&a),
            "same-dim new block should reuse perm"
        );

        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), dim_before);
    }

    #[test]
    fn append_vertex_layout_reuses_perm_prefix() {
        let (mut g, _v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let perm_before = perm_fwd(&a);
        let dim_before = a.workspace.dim();

        let v3 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.3, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v2, v3, 1.0, 0.0, 0.0);

        a.ensure_current(&g).unwrap();
        let perm_after = perm_fwd(&a);
        assert!(a.workspace.dim() > dim_before);
        assert_eq!(
            &perm_after[..perm_before.len()],
            &perm_before[..],
            "prefix perm preserved"
        );
        assert_eq!(
            perm_after[perm_before.len()..].to_vec(),
            (dim_before..a.workspace.dim()).collect::<Vec<_>>(),
            "new dims appended in identity order"
        );

        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn block_metis_incremental_structural_edits_keep_results() {
        let (mut g, _v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::BlockMetis).unwrap();
        let perm_before = perm_fwd(&a);
        let _delta = solve_delta(&mut g, &mut a);

        let v3 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.3, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v2, v3, 1.0, 0.0, 0.0);

        a.ensure_current(&g).unwrap();
        let perm_after = perm_fwd(&a);
        assert_eq!(
            &perm_after[..perm_before.len()],
            &perm_before[..],
            "block-derived prefix perm preserved"
        );
        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn layout_change_not_append_compatible_rebuilds_but_is_correct() {
        let (mut g, v0, v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        solve_delta(&mut g, &mut a);

        // Toggle optimizability (layout entry changes, not append-compatible).
        if let Some(v) = g.vertex_mut(VertexId::<()>::from_raw(v1)) {
            v.optimizable(false);
        }
        // toggle doesn't bump generation; force a structural bump so ensure_current runs.
        let e_tmp = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        g.remove_edge_raw(e_tmp).unwrap();
        a.ensure_current(&g).unwrap();

        let delta = solve_delta(&mut g, &mut a);
        assert!(delta.iter().all(|v| v.is_finite()));
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn generation_guard_skips_when_unchanged() {
        let (g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let generation = g.generation();
        let perm_before = perm_fwd(&a);
        let dim_before = a.workspace.dim();
        a.ensure_current(&g).unwrap();
        assert_eq!(a.generation, generation);
        assert_eq!(g.generation(), generation);
        assert_eq!(perm_before, perm_fwd(&a));
        assert_eq!(dim_before, a.workspace.dim());
    }

    #[test]
    fn incremental_plan_order_matches_fresh_assembler() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        assert_eq!(
            a.jacobian_ws
                .plans
                .iter()
                .map(|p| p.edge_id)
                .collect::<Vec<_>>(),
            g.factor_ids()
        );
        let _ = solve_delta(&mut g, &mut a);

        // Removal drops the plan entry without disturbing the symbolic pattern.
        g.remove_edge_raw(e02).unwrap();
        a.ensure_current(&g).unwrap();
        assert_eq!(
            a.jacobian_ws
                .plans
                .iter()
                .map(|p| p.edge_id)
                .collect::<Vec<_>>(),
            g.factor_ids()
        );

        // Covered addition with an id lower than the existing edges must be
        // merged into sorted plan order.
        let edge_low = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([2.0, 0.0, 0.0]).eexp(),
            [v0, v2],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.insert_edge(
            crate::vertices::vertex::EdgeId::<()>::from_raw(0),
            Box::new(edge_low),
        )
        .unwrap();
        a.ensure_current(&g).unwrap();
        let plan_ids: Vec<usize> = a.jacobian_ws.plans.iter().map(|p| p.edge_id).collect();
        assert_eq!(plan_ids, vec![0, 1, 2]);
        for plan in &a.jacobian_ws.plans {
            for slot in &plan.slots {
                if slot.optimizable {
                    assert_eq!(Some(&slot.offset), a.vertex_map.get(&slot.vertex_id));
                }
            }
        }

        let delta_inc = solve_delta(&mut g, &mut a);

        let mut g_fresh = g.clone();
        let mut fresh = SparseAssembler::try_new(&g_fresh, Ordering::Amd).unwrap();
        let delta_fresh = solve_delta(&mut g_fresh, &mut fresh);
        assert_eq!(delta_inc.len(), delta_fresh.len());
        for (a_val, b_val) in delta_inc.iter().zip(delta_fresh.iter()) {
            assert!(
                (a_val - b_val).abs() < 1e-10,
                "incremental delta mismatch: {a_val} vs {b_val}"
            );
        }
    }

    #[test]
    fn damping_and_pinning_restore_hessian_with_precomputed_diagonal_plan() {
        let (mut g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let _ = a.linearize(&mut g).unwrap();

        assert!(!a.optimizable_diag.is_empty());
        assert!(!a.fixed_diag.is_empty());
        let hessian_before = a.workspace.mat.val().to_vec();
        let gradient_before = a.gradient().clone();

        let damped = a.solve(&g, Some(0.25)).unwrap();
        assert_eq!(a.workspace.mat.val(), hessian_before.as_slice());
        assert_eq!(a.gradient(), &gradient_before);
        assert!(damped.iter().all(|v| v.is_finite()));

        let damped_again = a.solve(&g, Some(0.25)).unwrap();
        assert_eq!(damped, damped_again);
        assert_eq!(a.workspace.mat.val(), hessian_before.as_slice());
        assert_eq!(a.gradient(), &gradient_before);

        let pinned = a.solve(&g, None).unwrap();
        assert_eq!(a.workspace.mat.val(), hessian_before.as_slice());
        assert_eq!(a.gradient(), &gradient_before);
        assert!(pinned.iter().all(|v| v.is_finite()));
        assert_ne!(damped, pinned);
    }

    #[test]
    fn diagonal_plan_refreshes_after_layout_append() {
        let (mut g, _v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let opt_before = a.optimizable_diag.len();
        let fixed_before = a.fixed_diag.len();
        let _ = a.linearize(&mut g).unwrap();

        let v3 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.3, 0.0, 0.0]).eexp(),
                false,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v2, v3, 1.0, 0.0, 0.0);
        let _ = a.linearize(&mut g).unwrap();

        assert_eq!(a.optimizable_diag.len(), opt_before);
        assert_eq!(a.fixed_diag.len(), fixed_before + 3);

        let hessian_before = a.workspace.mat.val().to_vec();
        let damped = a.solve(&g, Some(0.1)).unwrap();
        assert_eq!(a.workspace.mat.val(), hessian_before.as_slice());
        assert!(damped.iter().all(|v| v.is_finite()));

        let damped_again = a.solve(&g, Some(0.1)).unwrap();
        assert_eq!(damped, damped_again);
    }

    #[test]
    fn same_edge_ids_generation_desync_forces_safe_rebuild() {
        let (mut g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        solve_delta(&mut g, &mut a);
        // Simulate desynced generation (e.g. unchecked replacement): generation differs but ids same.
        a.generation = a.generation.wrapping_sub(1);
        let old_gen = a.generation;
        a.ensure_current(&g).unwrap();
        assert_eq!(a.generation, g.generation());
        assert_ne!(old_gen, a.generation);
        let delta = solve_delta(&mut g, &mut a);
        assert!(delta.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn block_incidence_tracks_factor_rows_and_dedups_repeated_vertices() {
        let (mut g, _v0, v1, _v2) = build_chain3();
        // Factor referencing the same vertex twice: one incidence for that block.
        add_between(&mut g, v1, v1, 0.0, 0.0, 0.0);
        let layout = g.vertex_layout().unwrap();
        let factor_ids = g.factor_ids();
        let (block_graph, incidence) = build_block_graph(
            &g,
            &layout.ids,
            &layout.offsets,
            &layout.dims,
            &factor_ids,
            true,
        )
        .unwrap();
        let incidence = incidence.expect("incidence requested");
        let id_to_block: HashMap<usize, usize> = layout
            .ids
            .iter()
            .enumerate()
            .map(|(block, &id)| (id, block))
            .collect();

        assert_eq!(incidence.nrows, factor_ids.len());
        assert_eq!(incidence.col_ptrs.len(), layout.ids.len() + 1);
        assert_eq!(incidence.col_ptrs[0], 0);
        assert_eq!(*incidence.col_ptrs.last().unwrap(), incidence.row_idx.len());
        for col in 0..layout.ids.len() {
            let rows = &incidence.row_idx[incidence.col_ptrs[col]..incidence.col_ptrs[col + 1]];
            assert!(rows.windows(2).all(|window| window[0] < window[1]));
        }
        for (row, &edge_id) in factor_ids.iter().enumerate() {
            let edge = g.factor_raw(edge_id).unwrap();
            let mut blocks: Vec<usize> = edge
                .vertices()
                .iter()
                .map(|vertex| id_to_block[vertex])
                .collect();
            blocks.sort_unstable();
            blocks.dedup();
            for block in blocks {
                let rows =
                    &incidence.row_idx[incidence.col_ptrs[block]..incidence.col_ptrs[block + 1]];
                assert_eq!(
                    rows.iter().filter(|&&r| r == row).count(),
                    1,
                    "factor row {row} should appear exactly once in block {block}"
                );
            }
        }
        // The duplicate-vertex factor contributes no block-graph self edge.
        assert_eq!(block_graph.neighbors, vec![vec![1], vec![0, 2], vec![1]]);
    }

    fn grid_like_neighbors(side: usize) -> Vec<Vec<usize>> {
        let n = side * side * side;
        let index = |x: usize, y: usize, z: usize| (z * side + y) * side + x;
        let mut neighbors = vec![Vec::new(); n];
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let u = index(x, y, z);
                    let mut push = |v: usize| {
                        neighbors[u].push(v);
                        neighbors[v].push(u);
                    };
                    if x + 1 < side {
                        push(index(x + 1, y, z));
                    }
                    if y + 1 < side {
                        push(index(x, y + 1, z));
                    }
                    if z + 1 < side {
                        push(index(x, y, z + 1));
                    }
                }
            }
        }
        for nbrs in &mut neighbors {
            nbrs.sort_unstable();
        }
        neighbors
    }

    fn clustered_neighbors(blocks: usize) -> Vec<Vec<usize>> {
        // Disjoint 8-cliques: regular degree 7 with maximal clustering.
        const CLIQUE: usize = 8;
        let mut neighbors = vec![Vec::new(); blocks];
        for start in (0..blocks).step_by(CLIQUE) {
            for i in 0..CLIQUE {
                for j in 0..CLIQUE {
                    if i != j {
                        neighbors[start + i].push(start + j);
                    }
                }
            }
        }
        for nbrs in &mut neighbors {
            nbrs.sort_unstable();
        }
        neighbors
    }

    #[test]
    fn auto_ordering_selects_metis_for_large_grid_like_graph() {
        // 16^3 regular grid: 4096 blocks, low clustering, bounded degree ~5.6.
        let stats = AutoOrderingStats::from_neighbors(&grid_like_neighbors(16));
        assert!(stats.blocks >= AUTO_METIS_MIN_BLOCKS);
        assert!(stats.avg_degree >= AUTO_METIS_MIN_AVG_DEGREE);
        assert!(stats.max_degree <= AUTO_METIS_MAX_DEGREE);
        assert_eq!(stats.clustering, 0.0);
        assert_eq!(select_auto_ordering(stats), Ordering::Metis);
    }

    #[test]
    fn auto_ordering_defaults_to_amd_for_small_and_irregular_graphs() {
        // Small regular grid (8^3): below the size threshold, METIS setup and
        // extra supernodes do not pay off.
        let small = AutoOrderingStats::from_neighbors(&grid_like_neighbors(8));
        assert_eq!(select_auto_ordering(small), Ordering::Amd);

        // Large but clustered (disjoint 8-cliques): high-degree dense clusters.
        let clustered = AutoOrderingStats::from_neighbors(&clustered_neighbors(4096));
        assert!(clustered.blocks >= AUTO_METIS_MIN_BLOCKS);
        assert!(clustered.clustering > AUTO_METIS_MAX_CLUSTERING);
        assert_eq!(select_auto_ordering(clustered), Ordering::Amd);

        // Large irregular chain: bounded degree 2, below average-degree floor.
        let chain: Vec<Vec<usize>> = (0..4096)
            .map(|i| {
                let mut nbrs = Vec::new();
                if i > 0 {
                    nbrs.push(i - 1);
                }
                if i + 1 < 4096 {
                    nbrs.push(i + 1);
                }
                nbrs
            })
            .collect();
        let chain_stats = AutoOrderingStats::from_neighbors(&chain);
        assert_eq!(select_auto_ordering(chain_stats), Ordering::Amd);

        // Large regular 4-neighbor torus-like graph: max degree below the
        // grid-like band, where AMD is faster on tested torus graphs.
        let side = 64usize;
        let n = side * side;
        let mut torus = vec![Vec::new(); n];
        for y in 0..side {
            for x in 0..side {
                let u = y * side + x;
                let right = y * side + (x + 1) % side;
                let down = ((y + 1) % side) * side + x;
                torus[u].push(right);
                torus[right].push(u);
                torus[u].push(down);
                torus[down].push(u);
            }
        }
        for nbrs in &mut torus {
            nbrs.sort_unstable();
            nbrs.dedup();
        }
        let torus_stats = AutoOrderingStats::from_neighbors(&torus);
        assert_eq!(select_auto_ordering(torus_stats), Ordering::Amd);
    }

    #[test]
    fn auto_ordering_resolves_inside_assembler() {
        let (g, _v0, _v1, _v2) = build_chain3();
        let a = SparseAssembler::try_new(&g, Ordering::Auto).unwrap();
        assert_eq!(a.ordering, Ordering::Amd);
    }

    #[test]
    fn block_colamd_agrees_with_amd_on_chain_solve() {
        let (g, _v0, _v1, _v2) = build_chain3();
        let mut g_amd = g.clone();
        let mut amd = SparseAssembler::try_new(&g_amd, Ordering::Amd).unwrap();
        let delta_amd = solve_delta(&mut g_amd, &mut amd);

        let mut g_colamd = g;
        let mut colamd = SparseAssembler::try_new(&g_colamd, Ordering::BlockColamd).unwrap();
        let delta_colamd = solve_delta(&mut g_colamd, &mut colamd);
        assert_eq!(delta_amd.len(), delta_colamd.len());
        for (amd_v, colamd_v) in delta_amd.iter().zip(delta_colamd.iter()) {
            assert!((amd_v - colamd_v).abs() < 1e-10);
        }

        let (fwd, inv) = colamd.workspace.perm().as_ref().arrays();
        assert_eq!(fwd.len(), inv.len());
        for (old, &new) in inv.iter().enumerate() {
            assert_eq!(fwd[new], old);
        }
        for block in 0..3 {
            let base = block * 3;
            let mut positions: Vec<usize> = (base..base + 3).map(|old| inv[old]).collect();
            positions.sort_unstable();
            assert_eq!(positions.last().unwrap() - positions[0] + 1, 3);
        }
    }
}
