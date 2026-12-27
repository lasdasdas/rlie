//! Core factor-graph storage, topology, validation, and shared evaluation.
//!
//! This module only depends on the edge/vertex/lie-type layer; solvers build
//! their own logic on top of [`Graph`] and its crate-internal helpers.

#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::vertices::vertex::VertexTrait;

pub(crate) mod eval;
pub(crate) mod layout;
pub(crate) mod ordering;
pub(crate) mod state;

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

#[derive(Clone)]
pub struct Graph {
    edges: HashMap<usize, Box<dyn EdgeTrait>>,
    vertices: HashMap<usize, Box<dyn VertexTrait>>,
    edges_by_vertex: HashMap<usize, Vec<usize>>,
    next_vertex_id: usize,
    next_edge_id: usize,
}

impl Default for Graph {
    fn default() -> Self {
        Self {
            edges: HashMap::new(),
            vertices: HashMap::new(),
            edges_by_vertex: HashMap::new(),
            next_vertex_id: 1,
            next_edge_id: 1,
        }
    }
}

impl Graph {
    /// Read access to a vertex by id.
    #[must_use]
    pub fn vertex(&self, id: usize) -> Option<&dyn VertexTrait> {
        self.vertices.get(&id).map(AsRef::as_ref)
    }

    /// Mutable access to a vertex by id.
    #[must_use]
    #[allow(clippy::option_if_let_else)]
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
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

    #[must_use]
    pub(crate) fn factor(&self, id: usize) -> Option<&dyn EdgeTrait> {
        self.edges.get(&id).map(AsRef::as_ref)
    }

    #[must_use]
    pub(crate) fn has_vertex(&self, id: usize) -> bool {
        self.vertices.contains_key(&id)
    }

    #[must_use]
    pub(crate) fn var_dim(&self, id: usize) -> usize {
        self.vertices[&id].get_optim_size()
    }

    #[must_use]
    pub(crate) fn is_optimizable(&self, id: usize) -> bool {
        self.vertices[&id].is_optimizable()
    }

    #[must_use]
    pub(crate) fn var_clone(&self, id: usize) -> Option<Box<dyn VertexTrait>> {
        self.vertices.get(&id).map(|v| v.clone_as_box())
    }

    #[must_use]
    pub(crate) fn variable_ids(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self.vertices.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    #[must_use]
    pub(crate) fn variable_ids_not_in(&self, known: &HashSet<usize>) -> Vec<usize> {
        self.vertices
            .iter()
            .filter(|(id, v)| v.is_optimizable() && !known.contains(*id))
            .map(|(id, _)| *id)
            .collect()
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

    pub(crate) fn add_factor_boxed(&mut self, factor: Box<dyn EdgeTrait>) -> usize {
        let id = self.get_edge_id();
        self.add_edge_i(id, factor)
            .unwrap_or_else(|err| crate::utils::fatal(format!("add_factor: {err}")));
        id
    }

    pub(crate) fn add_vertex_boxed(&mut self, id: usize, vertex: Box<dyn VertexTrait>) {
        self.add_vertex_i(id, vertex)
            .unwrap_or_else(|err| crate::utils::fatal(format!("add_vertex: {err}")));
    }

    pub(crate) fn vertex_layout(&self) -> (HashMap<usize, usize>, usize) {
        let layout = layout::vertex_layout(self);
        (layout.offsets, layout.total_dof)
    }

    #[cfg(test)]
    pub(crate) fn graph_vertex_cmp(&self, g: &Self) -> Option<f64> {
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
}

impl Graph {
    /// Validates every edge's vertex references, arity marker, and concrete
    /// vertex types without evaluating residuals or mutating the graph.
    ///
    /// This is the same structural check used by fallible insertion and by the
    /// solver `try_*` constructors.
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
    pub fn add_vertex_i(
        &mut self,
        i: usize,
        in_: Box<dyn VertexTrait>,
    ) -> Result<usize, GraphError> {
        if self.vertices.contains_key(&i) {
            return Err(GraphError::DuplicateVertex { id: i });
        }
        self.vertices.insert(i, in_);
        self.next_vertex_id = self.next_vertex_id.max(i + 1);
        Ok(i)
    }

    pub fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> Result<usize, GraphError> {
        if self.edges.contains_key(&i) {
            return Err(GraphError::DuplicateEdge { id: i });
        }
        Self::validate_edge_vertices(i, in_.as_ref(), &self.vertices)?;
        for v_id in in_.get_vertices() {
            self.edges_by_vertex.entry(v_id).or_default().push(i);
        }
        self.edges.insert(i, in_);
        self.next_edge_id = self.next_edge_id.max(i + 1);
        Ok(i)
    }

    pub fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> Result<usize, GraphError> {
        let newid = self.get_vertex_id();
        self.add_vertex_i(newid, Box::new(in_))
    }

    pub fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> Result<usize, GraphError> {
        let newid = self.get_edge_id();
        self.add_edge_i(newid, Box::new(in_))
    }

    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub(crate) fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        indices
            .iter()
            .map(|x| self.vertices.get(x).unwrap().as_ref())
            .collect()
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
    }

    #[must_use]
    pub(crate) fn compute_order(&self) -> Vec<usize> {
        ordering::elimination_order(self)
    }

    /// Copy the graph without linear separator factors.
    #[must_use]
    pub(crate) fn without_linear_factors(&self) -> Self {
        let mut copy = Self::default();
        for id in self.variable_ids() {
            if let Some(v) = self.vertices.get(&id) {
                copy.add_vertex_i(id, v.clone_as_box())
                    .unwrap_or_else(|err| {
                        crate::utils::fatal(format!("without_linear_factors: {err}"))
                    });
            }
        }
        for id in self.factor_ids() {
            if let Some(e) = self.edges.get(&id)
                && !e.is_linear_factor()
            {
                copy.add_edge_i(id, e.clone_as_box_edge())
                    .unwrap_or_else(|err| {
                        crate::utils::fatal(format!("without_linear_factors: {err}"))
                    });
            }
        }
        copy
    }

    /// Copy the vertices in `vars` plus every non-linear factor whose
    /// optimized variables are all inside `vars`, plus any explicitly requested
    /// extra factor ids.
    #[must_use]
    pub(crate) fn subgraph(&self, vars: &HashSet<usize>, extra_factors: &[usize]) -> Self {
        let mut ids: Vec<usize> = extra_factors.to_vec();
        for &v in vars {
            for fid in self.factor_ids_touching(v) {
                if extra_factors.contains(&fid) {
                    continue;
                }
                let Some(factor) = self.factor(fid) else {
                    continue;
                };
                if factor.is_linear_factor() {
                    continue;
                }
                let inside = factor
                    .get_vertices()
                    .iter()
                    .all(|x| !self.is_optimizable(*x) || vars.contains(x));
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
            if let Some(factor) = self.factor(*fid) {
                vertices.extend(factor.get_vertices());
            }
        }
        let mut vertex_ids: Vec<usize> = vertices.into_iter().collect();
        vertex_ids.sort_unstable();
        for v in vertex_ids {
            if let Some(vertex) = self.vertices.get(&v) {
                sub.add_vertex_i(v, vertex.clone_as_box())
                    .unwrap_or_else(|err| {
                        crate::utils::fatal(format!("subgraph vertex insertion: {err}"))
                    });
            }
        }
        for fid in ids {
            if let Some(e) = self.edges.get(&fid) {
                sub.add_edge_i(fid, e.clone_as_box_edge())
                    .unwrap_or_else(|err| {
                        crate::utils::fatal(format!("subgraph factor insertion: {err}"))
                    });
            }
        }
        sub
    }

    pub(crate) const fn get_vertex_id(&self) -> usize {
        self.next_vertex_id
    }

    pub(crate) const fn get_edge_id(&self) -> usize {
        self.next_edge_id
    }

    pub fn get_chi2(&self) -> f64 {
        eval::chi2(self)
    }

    pub(crate) fn update_delta(&mut self, delta: &na::DVector<f64>) {
        eval::update_delta(self, delta);
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn get_weighted_residual(&self) -> na::DVector<f64> {
        eval::weighted_residual(self)
    }

    #[must_use]
    pub fn get_residual(&self) -> na::DVector<f64> {
        eval::residual(self)
    }

    pub(crate) fn compute_all_jacobians(&mut self) {
        eval::compute_all_jacobians(self);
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
        g.add_vertex_i(
            1,
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
        let err = g
            .add_vertex_i(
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
        let edge = BetweenSE2EdgeAnalytic::new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [v0, 99],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
        let err = g.add_edge_i(7, Box::new(edge)).unwrap_err();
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
        let edge = UnaryEdgeAnalytic::<SE2>::new(
            ManifoldW::<SE2>::identity(),
            [v0],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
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
        let edge = UnaryEdgeAnalytic::<SE2>::new(
            ManifoldW::<SE2>::identity(),
            [42],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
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
    fn remove_edge_and_clone_keep_adjacency_consistent() {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
            .unwrap();
        let v1 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
            .unwrap();
        let e0 = g
            .add_edge(BetweenSE2EdgeAnalytic::new(
                TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                [v0, v1],
                <SE2 as LieTrait>::JacobianT::identity(),
            ))
            .unwrap();
        let e1 = g
            .add_edge(BetweenSE2EdgeAnalytic::new(
                TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                [v0, v1],
                <SE2 as LieTrait>::JacobianT::identity(),
            ))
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

        fn get_hessian(&self) -> na::DMatrix<f64> {
            self.hessian.clone()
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
            .add_vertex_i(
                10,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let v1 = g
            .add_vertex_i(
                20,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let v2 = g
            .add_vertex_i(
                30,
                Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
            )
            .unwrap();
        let e0 = g
            .add_edge_i(
                5,
                Box::new(BetweenSE2EdgeAnalytic::new(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    [v0, v1],
                    <SE2 as LieTrait>::JacobianT::identity(),
                )),
            )
            .unwrap();
        let e1 = g
            .add_edge_i(
                9,
                Box::new(BetweenSE2EdgeAnalytic::new(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    [v1, v2],
                    <SE2 as LieTrait>::JacobianT::identity(),
                )),
            )
            .unwrap();
        let lin = g
            .add_edge_i(
                11,
                Box::new(LinearTestFactor {
                    vertices: vec![v0],
                    hessian: na::DMatrix::identity(3, 3),
                    identity: na::DMatrix::identity(3, 3),
                }),
            )
            .unwrap();

        let without_linear = g.without_linear_factors();
        assert_eq!(without_linear.factor_ids(), vec![e0, e1]);
        assert_eq!(without_linear.factor_ids_touching(v0), vec![e0]);
        assert_eq!(without_linear.factor_ids_touching(v1), vec![e0, e1]);
        assert!(without_linear.factor(lin).is_none());

        let vars: HashSet<usize> = [v0, v1].into_iter().collect();
        let sub = g.subgraph(&vars, &[]);
        assert_eq!(sub.variable_ids(), vec![v0, v1]);
        assert_eq!(sub.factor_ids(), vec![e0]);
        assert_eq!(sub.factor_ids_touching(v0), vec![e0]);
        assert_eq!(sub.factor_ids_touching(v1), vec![e0]);

        let sub_with_extra = g.subgraph(&vars, &[lin]);
        assert_eq!(sub_with_extra.factor_ids(), vec![e0, lin]);
        assert_eq!(sub_with_extra.factor_ids_touching(v0), vec![e0, lin]);
    }
}
