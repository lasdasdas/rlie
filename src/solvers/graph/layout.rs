#![allow(clippy::redundant_pub_crate)]
use std::collections::HashMap;

use super::Graph;

/// Column layout of the optimized variables in a graph.
#[derive(Debug, Clone)]
pub(crate) struct VertexLayout {
    pub(crate) offsets: HashMap<usize, usize>,
    pub(crate) total_dof: usize,
}

pub(crate) fn vertex_layout(graph: &Graph) -> VertexLayout {
    let mut offsets = HashMap::<usize, usize>::new();
    let mut total_dof = 0usize;
    let mut sorted_keys: Vec<usize> = graph.vertices.keys().copied().collect();
    sorted_keys.sort_unstable();
    for key in sorted_keys {
        let vertex = graph
            .vertices
            .get(&key)
            .expect("Key not found in vertex map");
        offsets.insert(key, total_dof);
        total_dof += vertex.get_optim_size();
    }
    VertexLayout { offsets, total_dof }
}

pub(crate) fn edge_layout(graph: &Graph) -> (Vec<usize>, usize) {
    let mut ids: Vec<usize> = graph.edges.keys().copied().collect();
    ids.sort_unstable();
    let total = ids
        .iter()
        .map(|id| graph.edges.get(id).unwrap().get_residual_size())
        .sum();
    (ids, total)
}
