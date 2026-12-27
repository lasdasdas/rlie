#![allow(clippy::redundant_pub_crate)]
use std::collections::HashMap;

use nalgebra as na;

use crate::vertices::vertex::VertexTrait;

use super::Graph;

/// Apply a delta to one vertex and report how far it moved.
pub(crate) fn apply_delta(graph: &mut Graph, id: usize, delta: &na::DVector<f64>) -> f64 {
    let Some(vertex) = graph.vertices.get_mut(&id) else {
        return 0.0;
    };
    if !vertex.is_optimizable() {
        return 0.0;
    }
    let before = vertex.clone_as_box();
    vertex.delta_update(delta);
    before.as_ref().cmp(vertex.as_ref())
}

/// Distance between a vertex's current state and a stored linearization point.
pub(crate) fn drift_from(graph: &Graph, id: usize, linpoint: &dyn VertexTrait) -> f64 {
    let Some(v) = graph.vertices.get(&id) else {
        return 0.0;
    };
    v.as_ref().cmp(linpoint)
}

/// Cheap copy of the vertex states, for LM rollback.
pub(crate) fn snapshot_vars(graph: &Graph) -> HashMap<usize, Box<dyn VertexTrait>> {
    graph
        .vertices
        .iter()
        .map(|(k, v)| (*k, v.clone_as_box()))
        .collect()
}

pub(crate) fn restore_vars(graph: &mut Graph, vars: &HashMap<usize, Box<dyn VertexTrait>>) {
    for (id, v) in vars {
        if let Some(slot) = graph.vertices.get_mut(id) {
            *slot = v.clone_as_box();
        }
    }
}
