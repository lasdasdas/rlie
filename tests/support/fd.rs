#![allow(dead_code)]

use nalgebra as na;
use rlie::edges::edge::{EdgeEvaluateTrait, EdgeTraitBase};
use rlie::vertices::vertex::{BoxedVertex, VertexTrait};

pub fn vertex_refs(vertices: &[BoxedVertex]) -> Vec<&dyn VertexTrait> {
    vertices
        .iter()
        .map(|v| v.as_ref() as &dyn VertexTrait)
        .collect()
}

pub fn clone_vertices(vertices: &[BoxedVertex]) -> Vec<BoxedVertex> {
    vertices.iter().map(|v| v.clone_as_box()).collect()
}

pub fn eval_residual<E: EdgeEvaluateTrait + ?Sized>(
    edge: &E,
    vertices: &[BoxedVertex],
) -> na::DVector<f64> {
    let refs = vertex_refs(vertices);
    edge.get_residual(&refs)
}

fn perturb_vertex(base: &BoxedVertex, delta: &na::DVector<f64>) -> BoxedVertex {
    let mut v = base.clone_as_box();
    v.delta_update(delta);
    v
}

/// Central-difference Jacobian blocks for every vertex slot of `edge`.
pub fn numerical_jacobian<E: EdgeEvaluateTrait + EdgeTraitBase + ?Sized>(
    edge: &E,
    vertices: &[BoxedVertex],
    eps: f64,
) -> Vec<na::DMatrix<f64>> {
    let mut blocks = Vec::with_capacity(vertices.len());
    for slot in 0..vertices.len() {
        let dim = vertices[slot].get_optim_size();
        let rows = edge.get_residual_size();
        let mut block = na::DMatrix::<f64>::zeros(rows, dim);
        for k in 0..dim {
            let mut dp = na::DVector::<f64>::zeros(dim);
            let mut dm = na::DVector::<f64>::zeros(dim);
            dp[k] = eps;
            dm[k] = -eps;
            let mut vp = clone_vertices(vertices);
            let mut vm = clone_vertices(vertices);
            vp[slot] = perturb_vertex(&vertices[slot], &dp);
            vm[slot] = perturb_vertex(&vertices[slot], &dm);
            let rp = eval_residual(edge, &vp);
            let rm = eval_residual(edge, &vm);
            let col = (&rp - &rm) / (2.0 * eps);
            block.set_column(k, &col);
        }
        blocks.push(block);
    }
    blocks
}
