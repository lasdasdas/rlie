#![allow(clippy::redundant_pub_crate)]
use std::collections::HashSet;

use nalgebra as na;

use crate::assert_no_nan;
use crate::vertices::vertex::VertexTrait;

use super::{Graph, layout};

/// Linear contributions of one factor, assembled over its own variables.
///
/// `offsets[i]` / `dims[i]` describe where variable `i` starts in the stacked
/// representation and how wide its block is. A fixed (non-optimized) variable
/// keeps its columns in the layout but is flagged in `optimized`, so callers
/// skip copying it while offsets stay valid.
pub(crate) struct FactorBlocks {
    pub(crate) hessian: na::DMatrix<f64>,
    pub(crate) gradient: na::DVector<f64>,
    pub(crate) offsets: Vec<usize>,
    #[allow(dead_code)]
    pub(crate) dims: Vec<usize>,
    pub(crate) optimized: Vec<bool>,
}

/// Recompute every edge's Jacobians at the current vertex states.
pub(crate) fn compute_all_jacobians(graph: &mut Graph) {
    let vertices = &graph.vertices;
    let mut edge_ids: Vec<usize> = graph.edges.keys().copied().collect();
    edge_ids.sort_unstable();
    for key in edge_ids {
        let edge = graph.edges.get_mut(&key).unwrap();
        let ii = edge.get_vertices();
        let vvec: Vec<&dyn VertexTrait> = ii
            .iter()
            .map(|id| vertices.get(id).unwrap().as_ref())
            .collect();
        edge.compute_jacobians(&vvec);
        assert!(
            edge.is_linearized(),
            "edge {key} was not linearized after compute_jacobians"
        );
    }
}

pub(crate) fn chi2(graph: &Graph) -> f64 {
    let mut absorbed_ids: HashSet<usize> = HashSet::new();
    for (_, edge) in graph.factors() {
        if edge.is_linear_factor() {
            absorbed_ids.extend(edge.subsumed_factors().iter().copied());
        }
    }

    let mut acc = 0.0;
    for (fid, edge) in graph.factors() {
        if edge.is_linear_factor() {
            let mut marg_acc = 0.0;
            for &af in edge.subsumed_factors() {
                if let Some(f) = graph.factor(af) {
                    let f_ids = f.get_vertices();
                    let fv = graph.query_vertices(&f_ids);
                    marg_acc += 2.0 * f.get_chi2(fv.as_slice());
                }
            }
            acc += marg_acc;
            continue;
        }
        if absorbed_ids.contains(&fid) {
            continue;
        }
        let ii = edge.get_vertices();
        let vvec = graph.query_vertices(&ii);
        acc += 2.0 * edge.get_chi2(vvec.as_slice());
    }
    acc / 2.0
}

pub(crate) fn update_delta(graph: &mut Graph, delta: &na::DVector<f64>) {
    let mut ids: Vec<usize> = graph.vertices.keys().copied().collect();
    ids.sort_unstable();
    let mut offset = 0usize;
    for id in ids {
        let vertex = graph.vertices.get_mut(&id).unwrap();
        let vtx_size = vertex.get_optim_size();
        if vertex.is_optimizable() {
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
        offset += vtx_size;
    }
}

#[allow(dead_code)]
pub(crate) fn weighted_residual(graph: &Graph) -> na::DVector<f64> {
    let (ids, total) = layout::edge_layout(graph);
    let mut ret = na::DVector::<f64>::zeros(total);
    let mut offset = 0usize;
    for id in ids {
        let edge = graph.edges.get(&id).unwrap();
        let vvec = graph.query_vertices(&edge.get_vertices());
        let residual = edge.get_weighted_residual(vvec.as_slice());
        assert_no_nan!(residual);
        let n = residual.len();
        ret.view_mut((offset, 0), (n, 1)).copy_from(&residual);
        offset += n;
    }
    ret
}

pub(crate) fn residual(graph: &Graph) -> na::DVector<f64> {
    let (ids, total) = layout::edge_layout(graph);
    let mut ret = na::DVector::<f64>::zeros(total);
    let mut offset = 0usize;
    for id in ids {
        let edge = graph.edges.get(&id).unwrap();
        let vvec = graph.query_vertices(&edge.get_vertices());
        let residual = edge.get_residual(vvec.as_slice());
        assert_no_nan!(residual);
        let n = residual.len();
        ret.view_mut((offset, 0), (n, 1)).copy_from(&residual);
        offset += n;
    }
    ret
}

pub(crate) fn factor_blocks(graph: &Graph, fid: usize) -> FactorBlocks {
    let f = graph.factor(fid).expect("factor id must exist");
    let vars = f.get_vertices();
    let vvec = graph.query_vertices(&vars);
    let hessian = f.get_hessian();
    let gradient = f.get_linear_term(vvec.as_slice());
    let linear = f.is_linear_factor();

    let n = vars.len();
    let mut offsets = Vec::with_capacity(n);
    let mut dims = Vec::with_capacity(n);
    let mut optimized = Vec::with_capacity(n);
    let mut acc = 0usize;
    for (i, &vid) in vars.iter().enumerate() {
        let vertex = graph.vertex(vid).expect("factor vertex must exist");
        let dim = if linear {
            vertex.get_optim_size()
        } else {
            f.get_jacobian(i).ncols()
        };
        offsets.push(acc);
        dims.push(dim);
        optimized.push(vertex.is_optimizable());
        acc += dim;
    }

    assert!(
        hessian.is_square(),
        "factor hessian must be square, got {}x{}",
        hessian.nrows(),
        hessian.ncols()
    );
    assert_eq!(hessian.nrows(), acc, "factor hessian dimension mismatch");
    assert_eq!(gradient.nrows(), acc, "factor gradient dimension mismatch");

    FactorBlocks {
        hessian,
        gradient,
        offsets,
        dims,
        optimized,
    }
}
