#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

use nalgebra as na;

use crate::assert_no_nan;
use crate::edges::edge::EdgeTrait;
use crate::edges::marginal_edge::MarginalEdge;
use crate::utils::CastAsAny;
use crate::vertices::vertex::VertexTrait;

/// Error returned when a [`Graph`] insertion or structural validation fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphError {
    /// A vertex with this id already exists.
    DuplicateVertex { id: usize },
    /// An edge with this id already exists.
    DuplicateEdge { id: usize },
    /// The edge's declared vertex count disagrees with its vertex list.
    EdgeVertexCount {
        edge: usize,
        expected: usize,
        actual: usize,
    },
    /// The edge references a vertex id that is not in the graph.
    MissingVertex {
        edge: usize,
        slot: usize,
        vertex: usize,
    },
    /// The vertex stored at the edge slot has an unexpected concrete type.
    VertexTypeMismatch {
        edge: usize,
        slot: usize,
        vertex: usize,
        expected: &'static str,
        actual: &'static str,
    },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateVertex { id } => write!(f, "vertex id {id} is already present"),
            Self::DuplicateEdge { id } => write!(f, "edge id {id} is already present"),
            Self::EdgeVertexCount {
                edge,
                expected,
                actual,
            } => write!(
                f,
                "edge {edge} declares {expected} vertices but its vertex list has length {actual}"
            ),
            Self::MissingVertex { edge, slot, vertex } => write!(
                f,
                "edge {edge} vertex slot {slot} references missing vertex {vertex}"
            ),
            Self::VertexTypeMismatch {
                edge,
                slot,
                vertex,
                expected,
                actual,
            } => write!(
                f,
                "edge {edge} vertex slot {slot} (id {vertex}) has type {actual}, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Default, Clone)]
pub struct Graph {
    pub edges: HashMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: HashMap<usize, Box<dyn VertexTrait>>,
    edge_offsets: std::cell::RefCell<Option<(HashMap<usize, usize>, usize)>>,
    vertex_offsets: std::cell::RefCell<Option<(HashMap<usize, usize>, usize)>>,
    edges_by_vertex: HashMap<usize, Vec<usize>>,
}

impl Graph {
    #[must_use]
    #[allow(clippy::option_if_let_else)]
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        if let Some(v) = self.vertices.get_mut(&id) {
            Some(v.as_mut())
        } else {
            None
        }
    }

    pub fn compute_vertex_map(&mut self) {
        self.recompute_vertex_map();
    }

    fn recompute_vertex_map(&self) {
        let mut vertex_map = HashMap::<usize, usize>::new();
        let mut vertex_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.vertices.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let vertex = self.vertices.get(key).expect("Key not found in vertex map");
            vertex_map.insert(*key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }
        *self.vertex_offsets.borrow_mut() = Some((vertex_map, vertex_acc));
    }

    fn vertex_map_ready(&self) -> std::cell::Ref<'_, (HashMap<usize, usize>, usize)> {
        if self.vertex_offsets.borrow().is_none() {
            self.recompute_vertex_map();
        }
        std::cell::Ref::map(self.vertex_offsets.borrow(), |o| o.as_ref().unwrap())
    }

    pub fn vertex_map(&self) -> std::cell::Ref<'_, (HashMap<usize, usize>, usize)> {
        self.vertex_map_ready()
    }

    pub fn graph_vertex_cmp(&self, g: &Self) -> Option<f64> {
        if self.vertices.len() != g.vertices.len() {
            return None;
        }

        let mut total_diff = 0.0;
        for (&id, vertex) in &self.vertices {
            let other_vertex = g.vertices.get(&id)?;

            if !vertex.is_same_type(other_vertex.as_ref()) {
                return None;
            }

            total_diff += vertex.cmp(other_vertex.as_ref());
        }

        Some(total_diff)
    }

    pub fn compute_edge_map(&mut self) {
        self.recompute_edge_map();
    }

    pub fn refresh_edge_map(&mut self) {
        *self.edge_offsets.borrow_mut() = None;
        self.recompute_edge_map();
    }

    fn recompute_edge_map(&self) {
        let mut edge_map = HashMap::<usize, usize>::new();
        let mut edge_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.edges.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let edge = self.edges.get(key).unwrap();
            edge_map.insert(*key, edge_acc);
            edge_acc += edge.get_residual_size();
        }
        *self.edge_offsets.borrow_mut() = Some((edge_map, edge_acc));
    }

    fn edge_map_ready(&self) -> std::cell::Ref<'_, (HashMap<usize, usize>, usize)> {
        if self.edge_offsets.borrow().is_none() {
            self.recompute_edge_map();
        }
        std::cell::Ref::map(self.edge_offsets.borrow(), |o| o.as_ref().unwrap())
    }
}

impl Graph {
    /// Validates every edge's vertex references, arity marker, and concrete
    /// vertex types without evaluating residuals or mutating the graph.
    ///
    /// This is the same structural check used by fallible insertion and by the
    /// solver `try_*` constructors. It is useful after mutating the public
    /// `edges`/`vertices` maps directly.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for the first invalid edge, in ascending edge
    /// id order, when an edge references a missing vertex, its declared vertex
    /// count disagrees with its vertex list, or a referenced vertex has the
    /// wrong concrete type.
    pub fn validate(&self) -> Result<(), GraphError> {
        let mut edge_ids: Vec<usize> = self.edges.keys().copied().collect();
        edge_ids.sort_unstable();
        for edge_id in edge_ids {
            let edge = self
                .edges
                .get(&edge_id)
                .unwrap_or_else(|| crate::utils::fatal("edge id disappeared during validation"));
            Self::validate_edge_vertices(edge_id, edge.as_ref(), &self.vertices)?;
        }
        Ok(())
    }

    fn validate_edge_vertices(
        edge_id: usize,
        edge: &dyn EdgeTrait,
        vertices: &HashMap<usize, Box<dyn VertexTrait>>,
    ) -> Result<(), GraphError> {
        let edge_vertices = edge.get_vertices();
        let expected_count = edge.get_vertices_size();
        if edge_vertices.len() != expected_count {
            return Err(GraphError::EdgeVertexCount {
                edge: edge_id,
                expected: expected_count,
                actual: edge_vertices.len(),
            });
        }
        for (slot, &vertex_id) in edge_vertices.iter().enumerate() {
            let Some(vertex) = vertices.get(&vertex_id) else {
                return Err(GraphError::MissingVertex {
                    edge: edge_id,
                    slot,
                    vertex: vertex_id,
                });
            };
            if let Some(expected) = edge.vertex_type_id(slot) {
                let actual = vertex.as_ref().as_any().type_id();
                if actual != expected {
                    return Err(GraphError::VertexTypeMismatch {
                        edge: edge_id,
                        slot,
                        vertex: vertex_id,
                        expected: edge.vertex_type_name(slot).unwrap_or("<unknown>"),
                        actual: vertex.as_ref().type_name(),
                    });
                }
            }
        }
        Ok(())
    }
}

impl Graph {
    /// Inserts a vertex at an explicit id, returning an error instead of
    /// panicking when the id is already occupied.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DuplicateVertex`] if `i` already exists; the graph
    /// is left unchanged in that case.
    pub fn try_add_vertex_i(
        &mut self,
        i: usize,
        in_: Box<dyn VertexTrait>,
    ) -> Result<usize, GraphError> {
        if self.vertices.contains_key(&i) {
            return Err(GraphError::DuplicateVertex { id: i });
        }
        self.vertices.insert(i, in_);
        *self.vertex_offsets.borrow_mut() = None;
        Ok(i)
    }

    /// Inserts a vertex at an explicit id, panicking with the validation error
    /// on failure.
    ///
    /// # Panics
    ///
    /// Panics if a vertex with id `i` already exists.
    #[allow(clippy::missing_panics_doc)]
    pub fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.try_add_vertex_i(i, in_)
            .unwrap_or_else(|err| crate::utils::fatal(format!("add_vertex_i: {err}")))
    }

    /// Inserts an edge at an explicit id after validating every referenced
    /// vertex exists and has the concrete type expected by the edge.
    ///
    /// Validation runs before any mutation, so on error the edge and adjacency
    /// cache are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DuplicateEdge`],
    /// [`GraphError::EdgeVertexCount`], [`GraphError::MissingVertex`], or
    /// [`GraphError::VertexTypeMismatch`].
    pub fn try_add_edge_i(
        &mut self,
        i: usize,
        in_: Box<dyn EdgeTrait>,
    ) -> Result<usize, GraphError> {
        if self.edges.contains_key(&i) {
            return Err(GraphError::DuplicateEdge { id: i });
        }
        Self::validate_edge_vertices(i, in_.as_ref(), &self.vertices)?;
        for v_id in in_.get_vertices() {
            self.edges_by_vertex.entry(v_id).or_default().push(i);
        }
        self.edges.insert(i, in_);
        *self.edge_offsets.borrow_mut() = None;
        Ok(i)
    }

    /// Inserts an edge at an explicit id, panicking with the validation error
    /// on failure.
    ///
    /// # Panics
    ///
    /// Panics if `i` already exists, the edge references a missing vertex, or
    /// a referenced vertex has the wrong concrete type.
    #[allow(clippy::missing_panics_doc)]
    pub fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.try_add_edge_i(i, in_)
            .unwrap_or_else(|err| crate::utils::fatal(format!("add_edge_i: {err}")))
    }

    /// Rebuilds the vertex -> edge cache from scratch. Only needed when edges
    /// are mutated behind the incremental helpers' backs (retains, clones).
    pub fn compute_adjacency(&mut self) {
        let mut map = HashMap::<usize, Vec<usize>>::new();
        for (&id, edge) in &self.edges {
            for v_id in edge.get_vertices() {
                map.entry(v_id).or_default().push(id);
            }
        }
        self.edges_by_vertex = map;
    }

    /// Inserts a vertex with the next generated id.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the generated id collides with an existing
    /// vertex (only possible after manual id counter mutation).
    pub fn try_add_vertex<T: VertexTrait + 'static>(
        &mut self,
        in_: T,
    ) -> Result<usize, GraphError> {
        let newid = self.get_vertex_id();
        self.try_add_vertex_i(newid, Box::new(in_))
    }

    /// Inserts a vertex with the next generated id, panicking on failure.
    ///
    /// # Panics
    ///
    /// Panics if the generated id already exists.
    pub fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.try_add_vertex(in_)
            .unwrap_or_else(|err| crate::utils::fatal(format!("add_vertex: {err}")))
    }

    /// Inserts an edge with the next generated id after validation.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the generated edge id is occupied or the edge
    /// references a missing/mistyped vertex.
    pub fn try_add_edge<T: EdgeTrait>(&mut self, in_: T) -> Result<usize, GraphError> {
        let newid = self.get_edge_id();
        self.try_add_edge_i(newid, Box::new(in_))
    }

    /// Inserts an edge with the next generated id, panicking on failure.
    ///
    /// # Panics
    ///
    /// Panics if the edge references a missing/mistyped vertex or the generated
    /// edge id is occupied.
    pub fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.try_add_edge(in_)
            .unwrap_or_else(|err| crate::utils::fatal(format!("add_edge: {err}")))
    }

    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub(crate) fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        indices
            .iter()
            .map(|x| vertices.get(x).unwrap().as_ref())
            .collect()
    }

    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        indices
            .iter()
            .map(|x| self.vertices.get(x).unwrap().as_ref())
            .collect()
    }

    #[must_use]
    pub fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.edges_by_vertex
            .get(&vertex_id)
            .map(|ids| {
                ids.iter()
                    .copied()
                    .filter(|id| self.edges.contains_key(id))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn remove_edge(&mut self, e_id: usize) {
        let var_ids = self
            .edges
            .get(&e_id)
            .map(|edge| edge.get_vertices())
            .unwrap_or_default();
        for v_id in var_ids {
            if let Some(list) = self.edges_by_vertex.get_mut(&v_id) {
                list.retain(|&id| id != e_id);
            }
        }
        self.edges.remove(&e_id);
        *self.edge_offsets.borrow_mut() = None;
    }

    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for vertex in self.vertices.values() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }

    pub fn compute_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = Vec::new();
        let mut remaining: HashSet<usize> = self
            .vertices
            .iter()
            .filter(|(_, v)| v.is_optimizable())
            .map(|(id, _)| *id)
            .collect();

        let mut degrees: HashMap<usize, usize> = remaining
            .iter()
            .map(|&id| (id, self.count_neighbors(id)))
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
                for edge_id in self.edges_by_vertex.get(&best_var).into_iter().flatten() {
                    let Some(edge) = self.edges.get(edge_id) else {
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

    fn count_neighbors(&self, v_id: usize) -> usize {
        let mut neighbors = HashSet::new();
        for edge_id in self.edges_by_vertex.get(&v_id).into_iter().flatten() {
            let Some(edge) = self.edges.get(edge_id) else {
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
}

impl Graph {
    pub fn get_chi2(&self) -> f64 {
        let mut absorbed_ids: HashSet<usize> = HashSet::new();
        for edge in self.edges.values() {
            if let Some(marg) = edge.as_any().downcast_ref::<MarginalEdge>() {
                for &af in &marg.absorbed {
                    absorbed_ids.insert(af);
                }
            }
        }

        let mut acc = 0.0;
        for (fid, edge) in self.edges.iter() {
            if let Some(marg) = edge.as_any().downcast_ref::<MarginalEdge>() {
                let mut marg_acc = 0.0;
                for &af in &marg.absorbed {
                    if let Some(f) = self.edges.get(&af) {
                        let f_ids = f.get_vertices();
                        let fv = self.query_vertices(&f_ids);
                        marg_acc += 2.0 * f.get_chi2(fv.as_slice());
                    }
                }
                acc += marg_acc;
                continue;
            }
            if absorbed_ids.contains(fid) {
                continue;
            }
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            acc += 2.0 * edge.get_chi2(vvec.as_slice());
        }
        acc / 2.0
    }

    pub fn get_vertex_id(&self) -> usize {
        self.vertices.keys().max().copied().unwrap_or(0) + 1
    }

    pub fn get_edge_id(&self) -> usize {
        self.edges.keys().max().copied().unwrap_or(0) + 1
    }

    pub fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.recompute_vertex_map();
        let offsets = self.vertex_offsets.borrow();
        let vertex_map = &offsets.as_ref().unwrap().0;

        for (key, vertex) in &mut self.vertices {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    pub fn get_weighted_residual(&self) -> na::DVector<f64> {
        let edge_map = self.edge_map_ready();
        let edge_acc = edge_map.1;
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (key, edge) in &self.edges {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_weighted_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.0.get(key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    pub fn get_residual(&self) -> na::DVector<f64> {
        let edge_map = self.edge_map_ready();
        let edge_acc = edge_map.1;
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (key, edge) in &self.edges {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.0.get(key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    pub fn compute_all_jacobians(&mut self) {
        let vertices = &self.vertices;

        self.edges.iter_mut().for_each(|(_key, edge)| {
            let ii = edge.get_vertices();
            let vvec = Self::query_vertices_static(vertices, &ii);
            edge.compute_jacobians(&vvec);
            assert!(
                edge.is_linearized(),
                "edge {_key} was not linearized after compute_jacobians"
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::edges::unary_lie::UnaryEdgeAnalytic;
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::SqMatrixTrait;
    use crate::lie_types::se2::SE2;
    use crate::lie_types::se3::SE3;
    use crate::vertices::vertex::{LieVertex, SE2Vertex};

    #[test]
    fn try_add_vertex_rejects_duplicate_id() {
        let mut g = Graph::default();
        g.try_add_vertex_i(
            1,
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
        let err = g
            .try_add_vertex_i(
                1,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap_err();
        assert_eq!(err, GraphError::DuplicateVertex { id: 1 });
    }

    #[test]
    fn try_add_edge_rejects_missing_vertex() {
        let mut g = Graph::default();
        let v0 = g.add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false));
        let edge = BetweenSE2EdgeAnalytic::new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [v0, 99],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
        let err = g.try_add_edge_i(7, Box::new(edge)).unwrap_err();
        assert_eq!(
            err,
            GraphError::MissingVertex {
                edge: 7,
                slot: 1,
                vertex: 99
            }
        );
    }

    #[test]
    fn try_add_edge_rejects_wrong_vertex_type() {
        let mut g = Graph::default();
        let v0 = g.add_vertex(LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), false));
        let _v1 = g.add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true));
        let edge = UnaryEdgeAnalytic::<SE2>::new(
            ManifoldW::<SE2>::identity(),
            [v0],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
        let err = g.try_add_edge(edge).unwrap_err();
        match err {
            GraphError::VertexTypeMismatch {
                edge: 1,
                slot: 0,
                vertex,
                ..
            } if vertex == v0 => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn validate_reports_missing_vertex() {
        let mut g = Graph::default();
        let edge = UnaryEdgeAnalytic::<SE2>::new(
            ManifoldW::<SE2>::identity(),
            [42],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
        g.edges.insert(5, Box::new(edge));
        let err = g.validate().unwrap_err();
        assert_eq!(
            err,
            GraphError::MissingVertex {
                edge: 5,
                slot: 0,
                vertex: 42
            }
        );
    }
}
