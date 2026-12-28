//! Core factor-graph storage, topology, validation, and shared evaluation.
//!
//! This module only depends on the edge/vertex/lie-type layer; solvers build
//! their own logic on top of [`Graph`].

#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

use nalgebra as na;

use crate::assert_no_nan;
use crate::edges::edge::EdgeTrait;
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
    /// A requested vertex id does not exist.
    UnknownVertex { id: usize },
    /// A requested edge id does not exist.
    UnknownEdge { id: usize },
    /// An edge evaluated with vertices that do not match its typed tuple.
    EdgeVertexTuple {
        edge: usize,
        source: crate::edges::vertex_tuple::VertexTupleError,
    },
    /// An edge failed structural/state validation during evaluation.
    EdgeEvaluation {
        edge: usize,
        source: crate::edges::edge::EdgeError,
    },
    /// An internal graph invariant was violated.
    Invariant { message: String },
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
            Self::UnknownVertex { id } => write!(f, "vertex id {id} does not exist"),
            Self::UnknownEdge { id } => write!(f, "edge id {id} does not exist"),
            Self::EdgeVertexTuple { edge, source } => {
                write!(f, "edge {edge} vertex tuple mismatch: {source}")
            }
            Self::EdgeEvaluation { edge, source } => {
                write!(f, "edge {edge} evaluation failed: {source}")
            }
            Self::Invariant { message } => write!(f, "graph invariant violated: {message}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// Deterministic variable layout for linearization/assembly.
#[derive(Clone, Debug, Default)]
pub(crate) struct VertexLayout {
    pub ids: Vec<usize>,
    pub offsets: HashMap<usize, usize>,
    pub dims: HashMap<usize, usize>,
    pub total_dof: usize,
}

impl VertexLayout {
    #[must_use]
    pub(crate) fn offset(&self, id: usize) -> Option<usize> {
        self.offsets.get(&id).copied()
    }

    #[must_use]
    pub(crate) fn dim(&self, id: usize) -> Option<usize> {
        self.dims.get(&id).copied()
    }
}

#[derive(Clone)]
pub struct Graph {
    edges: HashMap<usize, Box<dyn EdgeTrait>>,
    vertices: HashMap<usize, Box<dyn VertexTrait>>,
    edges_by_vertex: HashMap<usize, Vec<usize>>,
    next_vertex_id: usize,
    next_edge_id: usize,
    generation: u64,
}

impl Default for Graph {
    fn default() -> Self {
        Self {
            edges: HashMap::new(),
            vertices: HashMap::new(),
            edges_by_vertex: HashMap::new(),
            next_vertex_id: 1,
            next_edge_id: 1,
            generation: 0,
        }
    }
}

impl Graph {
    /// Monotonic topology/state generation counter (incremented on structural mutations).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// Read access to a vertex by id.
    #[must_use]
    pub fn vertex(&self, id: usize) -> Option<&dyn VertexTrait> {
        self.vertices.get(&id).map(AsRef::as_ref)
    }

    /// Mutable access to a vertex by id.
    #[must_use]
    #[allow(clippy::option_if_let_else)]
    pub fn vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        if let Some(vertex) = self.vertices.get_mut(&id) {
            Some(vertex.as_mut())
        } else {
            None
        }
    }

    /// Iterate over every vertex id and vertex.
    pub fn vertices(&self) -> impl Iterator<Item = (usize, &dyn VertexTrait)> + '_ {
        self.vertices.iter().map(|(&id, v)| (id, v.as_ref()))
    }

    /// Iterate over every factor id and factor.
    pub fn factors(&self) -> impl Iterator<Item = (usize, &dyn EdgeTrait)> + '_ {
        self.edges.iter().map(|(&id, e)| (id, e.as_ref()))
    }

    pub fn add_vertex<T: VertexTrait + 'static>(&mut self, vertex: T) -> Result<usize, GraphError> {
        let id = self.next_vertex_id;
        self.insert_vertex(id, Box::new(vertex))
    }

    pub fn add_edge<T: EdgeTrait>(&mut self, edge: T) -> Result<usize, GraphError> {
        self.insert_edge_boxed(Box::new(edge))
    }

    pub(crate) fn insert_edge_boxed(
        &mut self,
        edge: Box<dyn EdgeTrait>,
    ) -> Result<usize, GraphError> {
        let id = self.next_edge_id;
        self.insert_edge(id, edge)
    }

    pub(crate) fn insert_vertex(
        &mut self,
        id: usize,
        vertex: Box<dyn VertexTrait>,
    ) -> Result<usize, GraphError> {
        if self.vertices.contains_key(&id) {
            return Err(GraphError::DuplicateVertex { id });
        }
        self.vertices.insert(id, vertex);
        self.next_vertex_id = self.next_vertex_id.max(id + 1);
        Ok(id)
    }

    pub(crate) fn insert_edge(
        &mut self,
        id: usize,
        edge: Box<dyn EdgeTrait>,
    ) -> Result<usize, GraphError> {
        if self.edges.contains_key(&id) {
            return Err(GraphError::DuplicateEdge { id });
        }
        self.validate_edge_vertices(id, edge.as_ref())?;
        for v_id in edge.get_vertices() {
            self.edges_by_vertex.entry(v_id).or_default().push(id);
        }
        self.edges.insert(id, edge);
        self.next_edge_id = self.next_edge_id.max(id + 1);
        Ok(id)
    }

    pub(crate) fn remove_edge(&mut self, e_id: usize) -> Result<(), GraphError> {
        let Some(edge) = self.edges.get(&e_id) else {
            return Err(GraphError::UnknownEdge { id: e_id });
        };
        let var_ids = edge.get_vertices();
        for v_id in var_ids {
            if let Some(list) = self.edges_by_vertex.get_mut(&v_id) {
                list.retain(|&id| id != e_id);
            }
        }
        self.edges.remove(&e_id);
        Ok(())
    }

    #[must_use]
    pub(crate) fn factor(&self, id: usize) -> Option<&dyn EdgeTrait> {
        self.edges.get(&id).map(AsRef::as_ref)
    }

    #[must_use]
    pub(crate) fn variable_ids(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.vertices.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    #[must_use]
    pub(crate) fn factor_ids(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.edges.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    #[must_use]
    pub(crate) fn factor_ids_touching(&self, vertex_id: usize) -> Vec<usize> {
        let mut ids = self
            .edges_by_vertex
            .get(&vertex_id)
            .map(|ids| {
                ids.iter()
                    .copied()
                    .filter(|id| self.edges.contains_key(id))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub(crate) fn query_vertices(
        &self,
        indices: &[usize],
    ) -> Result<Vec<&dyn VertexTrait>, GraphError> {
        let mut out = Vec::with_capacity(indices.len());
        for &id in indices {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(GraphError::UnknownVertex { id })?;
            out.push(vertex.as_ref());
        }
        Ok(out)
    }

    /// Validates every edge's vertex references, arity marker, and concrete
    /// vertex types without evaluating residuals or mutating the graph.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] for the first invalid edge, in ascending edge
    /// id order.
    pub(crate) fn validate(&self) -> Result<(), GraphError> {
        for edge_id in self.factor_ids() {
            let edge = self
                .factor(edge_id)
                .expect("edge id disappeared during validation");
            self.validate_edge_vertices(edge_id, edge)?;
        }
        Ok(())
    }

    fn validate_edge_vertices(
        &self,
        edge_id: usize,
        edge: &dyn EdgeTrait,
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
            let Some(vertex) = self.vertices.get(&vertex_id) else {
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

    /// Column layout for the given vertex ids, in the provided order.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownVertex`] when an id is missing.
    pub(crate) fn layout_for_ids(
        &self,
        ids: impl IntoIterator<Item = usize>,
    ) -> Result<VertexLayout, GraphError> {
        let mut layout = VertexLayout::default();
        let mut total_dof = 0usize;
        for id in ids {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(GraphError::UnknownVertex { id })?;
            let dim = vertex.get_optim_size();
            layout.ids.push(id);
            layout.offsets.insert(id, total_dof);
            layout.dims.insert(id, dim);
            total_dof += dim;
        }
        layout.total_dof = total_dof;
        Ok(layout)
    }

    /// Column layout of all vertices in ascending id order.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if an internal vertex id is missing (should not
    /// happen for a valid graph).
    pub(crate) fn vertex_layout(&self) -> Result<VertexLayout, GraphError> {
        self.layout_for_ids(self.variable_ids())
    }

    /// Minimum-degree elimination order over optimizable variables.
    #[must_use]
    pub(crate) fn elimination_order(&self) -> Vec<usize> {
        let mut order = Vec::new();
        let mut remaining: HashSet<usize> = self
            .vertices
            .iter()
            .filter(|(_, vertex)| vertex.is_optimizable())
            .map(|(id, _)| *id)
            .collect();

        let count_neighbors = |v_id: usize| {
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
        };
        let mut degrees: HashMap<usize, usize> = remaining
            .iter()
            .map(|&id| (id, count_neighbors(id)))
            .collect();

        while !remaining.is_empty() {
            let mut best_var = *remaining.iter().next().expect("remaining is non-empty");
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
                if let Some(degree) = degrees.get_mut(&v_id) {
                    *degree -= 1;
                }
            }
        }
        order
    }

    /// Copy the graph without linear separator factors.
    pub(crate) fn without_linear_factors(&self) -> Result<Self, GraphError> {
        let mut copy = Self::default();
        for id in self.variable_ids() {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(GraphError::UnknownVertex { id })?;
            copy.insert_vertex(id, vertex.clone_as_box())?;
        }
        for id in self.factor_ids() {
            let edge = self.edges.get(&id).ok_or(GraphError::UnknownEdge { id })?;
            if edge.is_linear_factor() {
                continue;
            }
            copy.insert_edge(id, edge.clone_as_box_edge())?;
        }
        Ok(copy)
    }

    /// Copy the vertices in `vars` plus every non-linear factor whose
    /// optimized variables are all inside `vars`, plus extra factor ids.
    pub(crate) fn subgraph(
        &self,
        vars: &HashSet<usize>,
        extra_factors: &[usize],
    ) -> Result<Self, GraphError> {
        let mut ids = extra_factors.to_vec();
        for &v in vars {
            for fid in self.factor_ids_touching(v) {
                if extra_factors.contains(&fid) {
                    continue;
                }
                let factor = self
                    .factor(fid)
                    .ok_or(GraphError::UnknownEdge { id: fid })?;
                if factor.is_linear_factor() {
                    continue;
                }
                let mut inside = true;
                for &x in factor.get_vertices().iter() {
                    let vx = self
                        .vertices
                        .get(&x)
                        .ok_or(GraphError::UnknownVertex { id: x })?;
                    if vx.is_optimizable() && !vars.contains(&x) {
                        inside = false;
                        break;
                    }
                }
                if inside {
                    ids.push(fid);
                }
            }
        }
        ids.sort_unstable();
        ids.dedup();

        let mut sub = Self::default();
        let mut vertices: HashSet<usize> = vars.clone();
        for fid in &ids {
            let factor = self
                .factor(*fid)
                .ok_or(GraphError::UnknownEdge { id: *fid })?;
            vertices.extend(factor.get_vertices());
        }
        let mut vertex_ids: Vec<usize> = vertices.into_iter().collect();
        vertex_ids.sort_unstable();
        for v in vertex_ids {
            let vertex = self
                .vertices
                .get(&v)
                .ok_or(GraphError::UnknownVertex { id: v })?;
            sub.insert_vertex(v, vertex.clone_as_box())?;
        }
        for fid in ids {
            let edge = self
                .edges
                .get(&fid)
                .ok_or(GraphError::UnknownEdge { id: fid })?;
            sub.insert_edge(fid, edge.clone_as_box_edge())?;
        }
        Ok(sub)
    }

    /// Recompute every edge's Jacobians at the current vertex states.
    pub(crate) fn compute_all_jacobians(&mut self) -> Result<(), GraphError> {
        let mut edge_ids: Vec<usize> = self.edges.keys().copied().collect();
        edge_ids.sort_unstable();
        for key in edge_ids {
            let edge_vertices = self
                .edges
                .get(&key)
                .ok_or(GraphError::UnknownEdge { id: key })?
                .get_vertices();
            let mut vvec: Vec<&dyn VertexTrait> = Vec::with_capacity(edge_vertices.len());
            for id in edge_vertices {
                let vertex = self
                    .vertices
                    .get(&id)
                    .ok_or(GraphError::UnknownVertex { id })?;
                vvec.push(vertex.as_ref());
            }
            let edge = self
                .edges
                .get_mut(&key)
                .ok_or(GraphError::UnknownEdge { id: key })?;
            edge.try_compute_jacobians(&vvec)
                .map_err(|source| GraphError::EdgeVertexTuple { edge: key, source })?;
            if !edge.is_linearized() {
                return Err(GraphError::Invariant {
                    message: format!("edge {key} was not linearized after compute_jacobians"),
                });
            }
        }
        Ok(())
    }

    /// Sum of factor costs, skipping factors already covered by a linear factor.
    pub fn chi2(&self) -> Result<f64, GraphError> {
        let ids = self.factor_ids();
        let mut absorbed_ids: HashSet<usize> = HashSet::new();
        for &fid in &ids {
            let edge = self
                .factor(fid)
                .ok_or(GraphError::UnknownEdge { id: fid })?;
            if edge.is_linear_factor() {
                absorbed_ids.extend(edge.subsumed_factors().iter().copied());
            }
        }

        let mut acc = 0.0;
        for &fid in &ids {
            let edge = self
                .factor(fid)
                .ok_or(GraphError::UnknownEdge { id: fid })?;
            if edge.is_linear_factor() {
                let mut marg_acc = 0.0;
                for &af in edge.subsumed_factors() {
                    let factor = self.factor(af).ok_or(GraphError::UnknownEdge { id: af })?;
                    let fv = self.query_vertices(&factor.get_vertices())?;
                    let chi2 = factor
                        .try_get_chi2(fv.as_slice())
                        .map_err(|source| GraphError::EdgeVertexTuple { edge: af, source })?;
                    marg_acc += 2.0 * chi2;
                }
                acc += marg_acc;
                continue;
            }
            if absorbed_ids.contains(&fid) {
                continue;
            }
            let vvec = self.query_vertices(&edge.get_vertices())?;
            let chi2 = edge
                .try_get_chi2(vvec.as_slice())
                .map_err(|source| GraphError::EdgeVertexTuple { edge: fid, source })?;
            acc += 2.0 * chi2;
        }
        Ok(acc / 2.0)
    }

    /// Stacked residuals of all factors in ascending factor-id order.
    pub(crate) fn residual(&self) -> Result<na::DVector<f64>, GraphError> {
        let ids = self.factor_ids();
        let mut total = 0usize;
        for &id in &ids {
            let edge = self.factor(id).ok_or(GraphError::UnknownEdge { id })?;
            total += edge.get_residual_size();
        }
        let mut ret = na::DVector::<f64>::zeros(total);
        let mut offset = 0usize;
        for id in ids {
            let edge = self.factor(id).ok_or(GraphError::UnknownEdge { id })?;
            let vvec = self.query_vertices(&edge.get_vertices())?;
            let residual = edge
                .try_get_residual(vvec.as_slice())
                .map_err(|source| GraphError::EdgeVertexTuple { edge: id, source })?;
            assert_no_nan!(residual);
            let n = residual.len();
            ret.view_mut((offset, 0), (n, 1)).copy_from(&residual);
            offset += n;
        }
        Ok(ret)
    }

    /// Apply a flat delta vector to all optimizable vertices in id order.
    pub(crate) fn update_delta(&mut self, delta: &na::DVector<f64>) {
        let mut ids: Vec<usize> = self.vertices.keys().copied().collect();
        ids.sort_unstable();
        let mut offset = 0usize;
        for id in ids {
            let vertex = self.vertices.get_mut(&id).expect("vertex id must exist");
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

    /// Apply per-variable increments and return the largest displacement.
    pub(crate) fn apply_deltas(&mut self, deltas: &HashMap<usize, na::DVector<f64>>) -> f64 {
        let mut maxd: f64 = 0.0;
        for (id, delta) in deltas {
            let Some(vertex) = self.vertices.get_mut(id) else {
                continue;
            };
            if !vertex.is_optimizable() {
                continue;
            }
            let before = vertex.clone_as_box();
            vertex.delta_update(delta);
            maxd = maxd.max(before.as_ref().cmp(vertex.as_ref()));
        }
        maxd
    }

    /// Cheap copy of every vertex state, for LM rollback.
    #[must_use]
    pub(crate) fn snapshot(&self) -> HashMap<usize, Box<dyn VertexTrait>> {
        self.vertices
            .iter()
            .map(|(&id, vertex)| (id, vertex.clone_as_box()))
            .collect()
    }

    /// Restore vertex states from a [`Self::snapshot`].
    pub(crate) fn restore(&mut self, snapshot: &HashMap<usize, Box<dyn VertexTrait>>) {
        for (id, vertex) in snapshot {
            if let Some(slot) = self.vertices.get_mut(id) {
                *slot = vertex.clone_as_box();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn insert_edge_unchecked(&mut self, id: usize, edge: Box<dyn EdgeTrait>) {
        self.edges.insert(id, edge);
        self.next_edge_id = self.next_edge_id.max(id + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::edges::unary_lie::UnaryEdgeAnalytic;
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::{DMatrixViewF64Dyn, SqMatrixTrait};
    use crate::lie_types::se2::SE2;
    use crate::lie_types::se3::SE3;
    use crate::vertices::vertex::{LieVertex, SE2Vertex, VertexTrait};

    #[test]
    fn add_vertex_rejects_duplicate_id() {
        let mut g = Graph::default();
        g.insert_vertex(
            1,
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
        let err = g
            .insert_vertex(
                1,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap_err();
        assert_eq!(err, GraphError::DuplicateVertex { id: 1 });
    }

    #[test]
    fn add_edge_rejects_missing_vertex() {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
            .unwrap();
        let edge = BetweenSE2EdgeAnalytic::try_new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [v0, 99],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let err = g.insert_edge(7, Box::new(edge)).unwrap_err();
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
    fn add_edge_rejects_wrong_vertex_type() {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), false))
            .unwrap();
        let _v1 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
            .unwrap();
        let edge = UnaryEdgeAnalytic::<SE2>::try_new(
            ManifoldW::<SE2>::identity(),
            [v0],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let err = g.add_edge(edge).unwrap_err();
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
        let edge = UnaryEdgeAnalytic::<SE2>::try_new(
            ManifoldW::<SE2>::identity(),
            [42],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.insert_edge_unchecked(5, Box::new(edge));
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

    #[test]
    fn vertex_layout_is_canonical_and_includes_dims() {
        let mut g = Graph::default();
        let v10 = g
            .insert_vertex(
                10,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let v20 = g
            .insert_vertex(
                20,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), false)),
            )
            .unwrap();
        let v30 = g
            .insert_vertex(
                30,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let layout = g.vertex_layout().unwrap();
        assert_eq!(layout.ids, vec![v10, v20, v30]);
        assert_eq!(layout.dim(v10), Some(3));
        assert_eq!(layout.dim(v20), Some(3));
        assert_eq!(layout.dim(v30), Some(3));
        assert_eq!(layout.offset(v10), Some(0));
        assert_eq!(layout.offset(v20), Some(3));
        assert_eq!(layout.offset(v30), Some(6));
        assert_eq!(layout.total_dof, 9);
        let sub = g.layout_for_ids([v30, v10]).unwrap();
        assert_eq!(sub.ids, vec![v30, v10]);
        assert_eq!(sub.offset(v30), Some(0));
        assert_eq!(sub.offset(v10), Some(3));
    }

    #[test]
    fn remove_edge_and_clone_keep_adjacency_consistent() {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
            .unwrap();
        let v1 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
            .unwrap();
        let e0 = g
            .add_edge(
                BetweenSE2EdgeAnalytic::try_new(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    [v0, v1],
                    <SE2 as LieTrait>::JacobianT::identity(),
                )
                .unwrap(),
            )
            .unwrap();
        let e1 = g
            .add_edge(
                BetweenSE2EdgeAnalytic::try_new(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    [v0, v1],
                    <SE2 as LieTrait>::JacobianT::identity(),
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(g.factor_ids_touching(v0), vec![e0, e1]);
        g.remove_edge(e0);
        assert_eq!(g.factor_ids_touching(v0), vec![e1]);
        let copy = g.clone();
        assert_eq!(copy.factor_ids_touching(v1), vec![e1]);
    }

    #[derive(Clone)]
    struct LinearTestFactor {
        vertices: Vec<usize>,
        hessian: na::DMatrix<f64>,
        identity: na::DMatrix<f64>,
    }

    impl EdgeEvaluateTrait for LinearTestFactor {
        fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
            na::DVector::zeros(self.hessian.nrows())
        }
    }

    impl ComputeJacobianTrait for LinearTestFactor {
        fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {}
    }

    impl EdgeTraitBase for LinearTestFactor {
        fn get_vertices(&self) -> Vec<usize> {
            self.vertices.clone()
        }

        fn get_vertices_size(&self) -> usize {
            self.vertices.len()
        }

        fn get_residual_size(&self) -> usize {
            self.identity.nrows()
        }

        fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
            self.identity.as_view()
        }

        fn get_jacobian(&self, _idx: usize) -> DMatrixViewF64Dyn<'_> {
            self.identity.as_view()
        }

        fn try_get_jacobian(
            &self,
            _idx: usize,
        ) -> Result<DMatrixViewF64Dyn<'_>, crate::edges::edge::EdgeError> {
            Ok(self.identity.as_view())
        }

        fn get_hessian(&self) -> na::DMatrix<f64> {
            self.hessian.clone()
        }

        fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, crate::edges::edge::EdgeError> {
            Ok(self.hessian.clone())
        }

        fn is_linear_factor(&self) -> bool {
            true
        }

        fn is_linearized(&self) -> bool {
            true
        }
    }

    #[test]
    fn subgraph_and_without_linear_factors_preserve_sparse_ids_and_adjacency() {
        let mut g = Graph::default();
        let v0 = g
            .insert_vertex(
                10,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let v1 = g
            .insert_vertex(
                20,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let v2 = g
            .insert_vertex(
                30,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let e0 = g
            .insert_edge(
                5,
                Box::new(
                    BetweenSE2EdgeAnalytic::try_new(
                        TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                        [v0, v1],
                        <SE2 as LieTrait>::JacobianT::identity(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let e1 = g
            .insert_edge(
                9,
                Box::new(
                    BetweenSE2EdgeAnalytic::try_new(
                        TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                        [v1, v2],
                        <SE2 as LieTrait>::JacobianT::identity(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let lin = g
            .insert_edge(
                11,
                Box::new(LinearTestFactor {
                    vertices: vec![v0],
                    hessian: na::DMatrix::identity(3, 3),
                    identity: na::DMatrix::identity(3, 3),
                }),
            )
            .unwrap();

        let without_linear = g.without_linear_factors().unwrap();
        assert_eq!(without_linear.factor_ids(), vec![e0, e1]);
        assert_eq!(without_linear.factor_ids_touching(v0), vec![e0]);
        assert_eq!(without_linear.factor_ids_touching(v1), vec![e0, e1]);
        assert!(without_linear.factor(lin).is_none());

        let vars: HashSet<usize> = [v0, v1].into_iter().collect();
        let sub = g.subgraph(&vars, &[]).unwrap();
        assert_eq!(sub.variable_ids(), vec![v0, v1]);
        assert_eq!(sub.factor_ids(), vec![e0]);
        assert_eq!(sub.factor_ids_touching(v0), vec![e0]);
        assert_eq!(sub.factor_ids_touching(v1), vec![e0]);

        let sub_with_extra = g.subgraph(&vars, &[lin]).unwrap();
        assert_eq!(sub_with_extra.factor_ids(), vec![e0, lin]);
        assert_eq!(sub_with_extra.factor_ids_touching(v0), vec![e0, lin]);
    }
}
