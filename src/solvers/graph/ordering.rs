#![allow(clippy::redundant_pub_crate)]
use std::collections::{HashMap, HashSet};

use super::Graph;

pub(crate) fn elimination_order(graph: &Graph) -> Vec<usize> {
    let mut order: Vec<usize> = Vec::new();
    let mut remaining: HashSet<usize> = graph
        .vertices
        .iter()
        .filter(|(_, v)| v.is_optimizable())
        .map(|(id, _)| *id)
        .collect();

    let mut degrees: HashMap<usize, usize> = remaining
        .iter()
        .map(|&id| (id, count_neighbors(graph, id)))
        .collect();

    while !remaining.is_empty() {
        let mut best_var = *remaining.iter().next().unwrap();
        let mut min_degree = usize::MAX;

        for &v_id in &remaining {
            let degree = *degrees.get(&v_id).unwrap_or(&0);
            if degree < min_degree || (degree == min_degree && v_id < best_var) {
                min_degree = degree;
                best_var = v_id;
            }
        }

        order.push(best_var);
        remaining.remove(&best_var);

        // Neighbors live in the adjacency cache; the eliminations inside
        // this loop never mutate the graph, so no rebuild is needed.
        let eliminated_neighbors: HashSet<usize> = {
            let mut neighbors = HashSet::new();
            for edge_id in graph.edges_by_vertex.get(&best_var).into_iter().flatten() {
                let Some(edge) = graph.edges.get(edge_id) else {
                    continue;
                };
                for v in edge.get_vertices() {
                    if v != best_var && remaining.contains(&v) {
                        neighbors.insert(v);
                    }
                }
            }
            neighbors
        };

        for v_id in eliminated_neighbors {
            if let Some(d) = degrees.get_mut(&v_id) {
                *d -= 1;
            }
        }
    }

    order
}

fn count_neighbors(graph: &Graph, v_id: usize) -> usize {
    let mut neighbors = HashSet::new();
    for edge_id in graph.edges_by_vertex.get(&v_id).into_iter().flatten() {
        let Some(edge) = graph.edges.get(edge_id) else {
            continue;
        };
        for v in edge.get_vertices() {
            if v != v_id {
                neighbors.insert(v);
            }
        }
    }
    neighbors.len()
}
