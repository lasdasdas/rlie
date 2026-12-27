use std::collections::HashMap;

use faer::sparse::SymbolicSparseColMat;
use nalgebra as na;

use crate::solvers::graph::{Graph, eval};
use crate::solvers::sparse::solver::SparseSolverError;
use crate::solvers::sparse::workspace::{Ordering, SparseWorkspace};
use crate::utils::SillyTimer;

#[derive(Clone, Copy, Debug)]
struct Interval {
    col: usize,
    start: usize,
    end: usize,
}

/// Workspace and graph-to-matrix assembly for the sparse solver.
///
/// The assembler owns the symbolic pattern, the sparsity lookup tables, and
/// the pure numeric [`SparseWorkspace`]. It does not drive iterations; the
/// caller decides when to reset, linearize, damp, and solve.
pub(crate) struct SparseAssembler {
    vertex_map: HashMap<usize, usize>,
    jacobian_ws: JacobianWorkspace,
    workspace: SparseWorkspace,
}

impl SparseAssembler {
    pub(crate) fn try_new(graph: &Graph, ordering: Ordering) -> Result<Self, SparseSolverError> {
        validate_topology(graph)?;
        let (vertex_map, vertex_acc) = graph.vertex_layout();
        let symbolic = create_symbolic(graph, &vertex_map, vertex_acc);
        let workspace = SparseWorkspace::new_with_ordering(symbolic, ordering);
        let jacobian_ws = new_jacobian_ws(graph, &vertex_map, &workspace);
        Ok(Self {
            vertex_map,
            jacobian_ws,
            workspace,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.workspace.reset_val();
    }

    pub(crate) fn linearize(&mut self, graph: &mut Graph) {
        eval::compute_all_jacobians(graph);

        let Self {
            vertex_map,
            jacobian_ws,
            workspace,
        } = self;

        // Scratch for the two per-block products, sized from the largest block
        // in this graph and allocated once: the inner loop only writes views.
        let (max_block, max_residual) = (jacobian_ws.max_block, jacobian_ws.max_residual);
        let mut jt_info = na::DMatrix::<f64>::zeros(max_block, max_residual);
        let mut h = na::DMatrix::<f64>::zeros(max_block, max_block);

        for key in graph.factor_ids() {
            let Some(edge) = graph.factor(key) else {
                continue;
            };
            let ii = edge.get_vertices();
            let vvec = graph.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            let info = edge.get_info();

            let jac_lut = jacobian_ws
                .data
                .get(&key)
                .expect("symbolic pattern must match graph factors");

            let mut count = 0;
            for i in 0..ii.len() {
                if !vvec[i].is_optimizable() {
                    continue;
                }
                let j_at_i = edge.get_jacobian(i);

                // jt_info = J_i^T * Sigma, in place.
                let (n_i, m) = (j_at_i.ncols(), info.ncols());
                jt_info
                    .view_mut((0, 0), (n_i, m))
                    .gemm(1.0, &j_at_i.transpose(), &info, 0.0);
                let jt_view = jt_info.view((0, 0), (n_i, m));

                let r = jt_view * &residual;

                let offset_i = vertex_map.get(&ii[i]).expect("validated vertex layout");
                let mut grad_view = workspace.neg_grad.view_mut((*offset_i, 0), (r.nrows(), 1));
                grad_view -= r;

                #[allow(clippy::needless_range_loop)]
                for j in 0..ii.len() {
                    if !vvec[j].is_optimizable() {
                        continue;
                    }
                    let offset_j = vertex_map.get(&ii[j]).expect("validated vertex layout");

                    if offset_j > offset_i {
                        continue;
                    }
                    let j_at_j = edge.get_jacobian(j);
                    // h = jt_info * J_j, in place.
                    let mut h_view = h.view_mut((0, 0), (n_i, j_at_j.ncols()));
                    h_view.gemm(1.0, &jt_view, &j_at_j, 0.0);

                    workspace.insert_matrix_lut(&h_view, &jac_lut.data_j_v[count]);
                    count += 1;
                }
            }
            debug_assert_eq!(count, jac_lut.data_j_v.len());
        }
    }

    pub(crate) fn max_abs_gradient(&self) -> f64 {
        self.workspace
            .neg_grad
            .iter()
            .map(|t| t.abs())
            .fold(0.0, f64::max)
    }

    pub(crate) fn add_damping(&mut self, lambda: f64) {
        let hessian = &mut self.workspace.mat;
        for i in 0..hessian.nrows() {
            if let Some(element) = hessian.get_mut(i, i) {
                *element += lambda;
            }
        }
    }

    /// Keep fixed vertices from creating singular pivots in the Gauss-Newton
    /// normal equations by placing a unit diagonal where the pattern has one.
    pub(crate) fn pin_fixed_vertices(&mut self, graph: &Graph) {
        for id in graph.variable_ids() {
            let Some(vertex) = graph.vertex(id) else {
                continue;
            };
            if vertex.is_optimizable() {
                continue;
            }
            let offset = *self
                .vertex_map
                .get(&id)
                .expect("vertex must have a layout offset");
            for k in 0..vertex.get_optim_size() {
                if let Some(v) = self.workspace.mat.get_mut(offset + k, offset + k) {
                    *v = 1.0;
                }
            }
        }
    }

    pub(crate) fn solve(&mut self) -> na::DVector<f64> {
        self.workspace.solve();
        self.workspace.neg_grad.clone()
    }
}

fn validate_topology(graph: &Graph) -> Result<(), SparseSolverError> {
    let (vertex_map, vertex_acc) = graph.vertex_layout();
    let cols = vertex_acc;
    for edge_id in graph.factor_ids() {
        let Some(edge) = graph.factor(edge_id) else {
            continue;
        };
        let ii = edge.get_vertices();
        for (slot, &v_id) in ii.iter().enumerate() {
            let Some(&offset) = vertex_map.get(&v_id) else {
                return Err(SparseSolverError::MissingVertexMap {
                    edge: edge_id,
                    slot,
                    vertex: v_id,
                });
            };
            let dof = edge.get_jacobian(slot).ncols();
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
    Ok(())
}

fn create_symbolic(
    graph: &Graph,
    vertex_map: &HashMap<usize, usize>,
    cols: usize,
) -> SymbolicSparseColMat<usize> {
    let mut t = SillyTimer::new("create_symbolic");
    let rows = cols;
    for edge_key in graph.factor_ids() {
        let Some(edge) = graph.factor(edge_key) else {
            continue;
        };
        let ii = edge.get_vertices();
        for (local_idx, v_id) in ii.iter().enumerate() {
            let offset = *vertex_map
                .get(v_id)
                .unwrap_or_else(|| panic!("Edge {edge_key:?} refers to unknown vertex {v_id:?}"));

            let dof = edge.get_jacobian(local_idx).ncols();

            if offset + dof > cols {
                panic!(
                    "TOPOLOGY ERROR: Edge {edge_key:?} connects to vertex {v_id:?}.\n\
                     Vertex starts at offset {offset}, Jacobian width is {dof}.\n\
                     Implied max index is {}, but matrix total cols is {cols}.\n\
                     This implies the vertex DoF in the map < DoF in the edge.",
                    offset + dof
                );
            }
        }
    }
    // TODO: FIXME: hardcoded values here. performance hit
    let mut intervals = Vec::with_capacity(graph.factor_ids().len() * 6 * 4);

    for edge_id in graph.factor_ids() {
        let Some(edge) = graph.factor(edge_id) else {
            continue;
        };
        let ii = edge.get_vertices();
        for i in 0..ii.len() {
            let offset_i = *vertex_map.get(&ii[i]).unwrap();
            let width = edge.get_jacobian(i).ncols();

            #[allow(clippy::needless_range_loop)]
            for j in 0..ii.len() {
                let offset_j = *vertex_map.get(&ii[j]).unwrap();
                let height = edge.get_jacobian(j).ncols();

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
    // Every optimizable vertex needs its diagonal block in the pattern even
    // when no factor touches it: LM adds damping there, and a missing entry
    // leaves a structurally zero pivot that the factorization cannot handle.
    for (&v_id, &offset) in vertex_map {
        let Some(vertex) = graph.vertex(v_id) else {
            continue;
        };
        if !vertex.is_optimizable() {
            continue;
        }
        let dof = vertex.get_optim_size();
        for c in 0..dof {
            intervals.push(Interval {
                col: offset + c,
                start: offset + c,
                end: offset + dof,
            });
        }
    }
    t.now_and_reset("pt1: intervals generated");

    intervals.sort_unstable_by_key(|k| k.col);
    t.now_and_reset("pt2: global sort");

    let mut row_i = Vec::with_capacity(intervals.len() * 4);

    let add_row_i = |curr_start: usize, curr_end: usize, vec: &mut Vec<usize>| {
        vec.extend(curr_start..curr_end);
    };

    let mut col_i = Vec::with_capacity(cols + 1);
    col_i.push(0);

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

        if let Some(first_interval) = col_intervals.first() {
            let mut curr_start = first_interval.start;
            let mut curr_end = first_interval.end;

            for next in col_intervals.iter().skip(1) {
                let next_int = next;
                if next_int.start < curr_end {
                    curr_end = curr_end.max(next_int.end);
                } else {
                    add_row_i(curr_start, curr_end, &mut row_i);
                    curr_start = next_int.start;
                    curr_end = next_int.end;
                }
            }

            add_row_i(curr_start, curr_end, &mut row_i);
        }
    }

    while col_i.len() < cols + 1 {
        col_i.push(row_i.len());
    }
    t.now_and_reset("pt3: merge and emit");

    SymbolicSparseColMat::<usize>::new_checked(cols, rows, col_i, None, row_i)
}

fn new_jacobian_ws(
    graph: &Graph,
    vertex_map: &HashMap<usize, usize>,
    workspace: &SparseWorkspace,
) -> JacobianWorkspace {
    let mut jws = JacobianWorkspace::default();

    for key in graph.factor_ids() {
        let Some(edge) = graph.factor(key) else {
            continue;
        };
        let ii = edge.get_vertices();

        let vvec = graph.query_vertices(&ii);
        let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
        jws.max_residual = jws.max_residual.max(edge.get_info().ncols());
        for i in 0..ii.len() {
            jws.max_block = jws.max_block.max(edge.get_jacobian(i).ncols());
        }

        let mut j_v_v = Vec::<(bool, Vec<usize>)>::default();
        for i in 0..ii.len() {
            if !is_optimizable[i] {
                continue;
            }

            let offset_i = vertex_map.get(&ii[i]).unwrap();

            for j in 0..ii.len() {
                if !is_optimizable[j] {
                    continue;
                }
                let j_at_j = edge.get_jacobian(j);

                let offset_j = vertex_map.get(&ii[j]).unwrap();

                let hessian_cols = j_at_j.ncols();

                if offset_i == offset_j {
                    let indices = (0..hessian_cols)
                        .map(|j_idx| {
                            workspace.get_value_index_k(*offset_i + j_idx, *offset_j + j_idx)
                        })
                        .collect();
                    j_v_v.push((true, indices));
                } else if offset_j < offset_i {
                    let indices = (0..hessian_cols)
                        .map(|j_idx| workspace.get_value_index_k(*offset_i, *offset_j + j_idx))
                        .collect();
                    j_v_v.push((false, indices));
                }
            }
        }
        let jcv = JacobianElement { data_j_v: j_v_v };
        jws.data.insert(key, jcv);
    }
    jws
}

#[derive(Default, Debug, Clone)]
struct JacobianWorkspace {
    data: HashMap<usize, JacobianElement>,
    /// Largest vertex block and residual dimension over all edges. The
    /// linearize scratch is allocated from these once, so it does not assume
    /// a particular Lie group or DoF count.
    max_block: usize,
    max_residual: usize,
}

#[derive(Default, Debug, Clone)]
struct JacobianElement {
    data_j_v: Vec<(bool, Vec<usize>)>,
}
