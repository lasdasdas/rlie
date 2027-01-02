//! Core factor-graph storage, topology, validation, and shared evaluation.
//!
//! This module only depends on the edge/vertex/lie-type layer; solvers build
//! their own logic on top of [`Graph`].

// Targeted allows: graph APIs intentionally return boxed trait objects; variable names follow math notation.
#![allow(clippy::similar_names)]
#![allow(clippy::unnecessary_box_returns)]

mod error;
mod layout;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use nalgebra as na;
#[cfg(feature = "par-factors")]
use rayon::prelude::*;

use crate::edges::edge::{BoxedEdge, EdgeTrait, GraphEdge};
use crate::vertices::vertex::{
    BoxedVertex, DynEdgeId, DynVertexId, EdgeId, GraphVertex, VertexId, VertexTrait,
};

pub use error::GraphError;
pub(crate) use layout::VertexLayout;

/// Reusable flat backup of vertex mutable states for trial rollback.
#[derive(Default)]
pub(crate) struct VertexStateBackup {
    /// (`vertex_id`, start, len) into `data` for flat-backed entries.
    entries: Vec<(usize, usize, usize)>,
    data: Vec<f64>,
    /// Fallback for vertex types that don't support flat backup.
    boxed: BTreeMap<usize, BoxedVertex>,
}

impl VertexStateBackup {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.data.clear();
        self.boxed.clear();
    }

    fn push_vertex(&mut self, id: usize, vertex: &dyn GraphVertex) {
        let start = self.data.len();
        if vertex.backup_into(&mut self.data) {
            let len = self.data.len() - start;
            self.entries.push((id, start, len));
        } else {
            self.data.truncate(start);
            self.boxed.insert(id, vertex.clone_as_box());
        }
    }
}

/// Factor graph storage.
///
/// # Thread safety (parallel Jacobian boundary)
///
/// `Graph` stores graph-facing trait objects ([`BoxedVertex`] / [`BoxedEdge`]),
/// which require `Send + Sync`. This keeps `Graph: Send + Sync` so a future
/// parallel Jacobian pass can share graph/edge/vertex state across threads.
/// Pure math/edge/vertex traits remain free of `Send + Sync`; the bound is
/// enforced at graph insertion/storage APIs.
#[derive(Clone)]
pub struct Graph {
    edges: BTreeMap<usize, BoxedEdge>,
    vertices: BTreeMap<usize, BoxedVertex>,
    edges_by_vertex: BTreeMap<usize, Vec<usize>>,
    /// Number of linear separator/marginal factors currently stored.
    /// Kept as metadata so `chi2` can skip its linear-factor prepass when zero.
    linear_factor_count: usize,
    next_vertex_id: usize,
    next_edge_id: usize,
    generation: u64,
}

impl Default for Graph {
    fn default() -> Self {
        Self {
            edges: BTreeMap::new(),
            vertices: BTreeMap::new(),
            edges_by_vertex: BTreeMap::new(),
            linear_factor_count: 0,
            next_vertex_id: 1,
            next_edge_id: 1,
            generation: 0,
        }
    }
}

/// Compact vertex-id lookup table reused across a graph traversal.
enum VertexLookup<'g> {
    Dense {
        base: usize,
        slots: Vec<Option<&'g dyn GraphVertex>>,
    },
    Sparse {
        ids: Vec<usize>,
        refs: Vec<&'g dyn GraphVertex>,
    },
}

impl<'g> VertexLookup<'g> {
    fn new(vertices: &'g BTreeMap<usize, BoxedVertex>) -> Self {
        let Some((&first, _)) = vertices.iter().next() else {
            return Self::Dense {
                base: 0,
                slots: Vec::new(),
            };
        };
        let last = *vertices.keys().next_back().unwrap_or(&first);
        let range = last.saturating_sub(first).saturating_add(1);
        if range <= vertices.len().saturating_mul(4).max(64) {
            let mut slots: Vec<Option<&'g dyn GraphVertex>> = vec![None; range];
            for (&id, vertex) in vertices {
                slots[id - first] = Some(vertex.as_ref() as &dyn GraphVertex);
            }
            Self::Dense { base: first, slots }
        } else {
            let mut ids = Vec::with_capacity(vertices.len());
            let mut refs = Vec::with_capacity(vertices.len());
            for (&id, vertex) in vertices {
                ids.push(id);
                refs.push(vertex.as_ref() as &dyn GraphVertex);
            }
            Self::Sparse { ids, refs }
        }
    }

    #[inline]
    fn get(&self, id: usize) -> Option<&'g dyn GraphVertex> {
        match self {
            Self::Dense { base, slots } => {
                let idx = id.checked_sub(*base)?;
                slots.get(idx).copied().flatten()
            }
            Self::Sparse { ids, refs } => {
                let idx = ids.binary_search(&id).ok()?;
                refs.get(idx).copied()
            }
        }
    }
}

impl Graph {
    /// Monotonic structural generation counter.
    ///
    /// Incremented on structural mutations (vertex/edge insertion or removal).
    /// Value-only changes (linpoint/delta updates, snapshot restore) intentionally
    /// do not bump this counter, so solvers can avoid rebuilding symbolic structure
    /// when only numeric state changed.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    const fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    /// Read access to a vertex by typed handle.
    ///
    /// Returns `None` if the id is missing, or if `V` is a concrete vertex type
    /// and the stored payload is a different type. Use [`VertexId::<()>`] as an
    /// explicit erased escape hatch.
    #[must_use]
    pub fn vertex<V: 'static>(&self, id: VertexId<V>) -> Option<&dyn VertexTrait> {
        let v = self.vertices.get(&id.as_usize())?;
        let expected = std::any::TypeId::of::<V>();
        if expected != std::any::TypeId::of::<()>() && v.as_ref().as_any().type_id() != expected {
            return None;
        }
        Some(v.as_ref() as &dyn VertexTrait)
    }

    /// Read access by raw usize (explicit escape hatch).
    #[must_use]
    pub(crate) fn vertex_raw(&self, id: usize) -> Option<&dyn GraphVertex> {
        self.vertices
            .get(&id)
            .map(|v| v.as_ref() as &dyn GraphVertex)
    }

    /// Mutable access to a vertex by typed handle.
    ///
    /// Returns `None` if the id is missing, or if `V` is a concrete vertex type
    /// and the stored payload is a different type. Use [`VertexId::<()>`] as an
    /// explicit erased escape hatch.
    #[must_use]
    #[allow(clippy::option_if_let_else)]
    pub fn vertex_mut<V: 'static>(&mut self, id: VertexId<V>) -> Option<&mut dyn VertexTrait> {
        let v = self.vertices.get_mut(&id.as_usize())?;
        let expected = std::any::TypeId::of::<V>();
        if expected != std::any::TypeId::of::<()>() && v.as_ref().as_any().type_id() != expected {
            return None;
        }
        Some(v.as_mut() as &mut dyn VertexTrait)
    }

    /// Typed read access to a vertex.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownVertex`] when the id is missing, or
    /// [`GraphError::VertexPayloadTypeMismatch`] when the stored payload type
    /// does not match `V`.
    pub fn try_vertex<V: VertexTrait + 'static>(&self, id: VertexId<V>) -> Result<&V, GraphError> {
        let raw = id.as_usize();
        let v = self
            .vertices
            .get(&raw)
            .ok_or(GraphError::UnknownVertex { id: raw })?;
        v.as_ref().as_any().downcast_ref::<V>().ok_or_else(|| {
            GraphError::VertexPayloadTypeMismatch {
                id: raw,
                expected: std::any::type_name::<V>(),
                actual: v.as_ref().type_name(),
            }
        })
    }

    /// Typed mutable access to a vertex.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownVertex`] when the id is missing, or
    /// [`GraphError::VertexPayloadTypeMismatch`] when the stored payload type
    /// does not match `V`.
    pub fn try_vertex_mut<V: VertexTrait + 'static>(
        &mut self,
        id: VertexId<V>,
    ) -> Result<&mut V, GraphError> {
        let raw = id.as_usize();
        let actual_name = {
            let v = self
                .vertices
                .get(&raw)
                .ok_or(GraphError::UnknownVertex { id: raw })?;
            if v.as_ref().as_any().is::<V>() {
                None
            } else {
                Some(v.as_ref().type_name())
            }
        };
        if let Some(actual) = actual_name {
            return Err(GraphError::VertexPayloadTypeMismatch {
                id: raw,
                expected: std::any::type_name::<V>(),
                actual,
            });
        }
        let v = self
            .vertices
            .get_mut(&raw)
            .ok_or(GraphError::UnknownVertex { id: raw })?;
        v.as_mut().as_any_mut().downcast_mut::<V>().ok_or_else(|| {
            GraphError::VertexPayloadTypeMismatch {
                id: raw,
                expected: std::any::type_name::<V>(),
                actual: "<unknown>",
            }
        })
    }

    /// Iterate over every vertex id and vertex.
    pub fn vertices(&self) -> impl Iterator<Item = (DynVertexId, &dyn GraphVertex)> + '_ {
        self.vertices
            .iter()
            .map(|(&id, v)| (VertexId::from_raw(id), v.as_ref() as &dyn GraphVertex))
    }

    /// Iterate over every factor id and factor.
    pub fn factors(&self) -> impl Iterator<Item = (DynEdgeId, &dyn GraphEdge)> + '_ {
        self.edges
            .iter()
            .map(|(&id, e)| (EdgeId::from_raw(id), e.as_ref() as &dyn GraphEdge))
    }

    /// Adds a vertex and returns its typed handle.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the id is invalid, duplicate, or payload type mismatches.
    pub fn add_vertex<T>(&mut self, vertex: T) -> Result<VertexId<T>, GraphError>
    where
        T: Clone + VertexTrait + Send + Sync + 'static,
    {
        let id = self.next_vertex_id;
        self.insert_vertex_raw(VertexId::<T>::from_raw(id), Box::new(vertex))
    }

    /// Adds an edge/factor and returns its typed handle.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the id is invalid, duplicate, or payload type mismatches.
    pub fn add_edge<T>(&mut self, edge: T) -> Result<EdgeId<T>, GraphError>
    where
        T: Clone + EdgeTrait + Send + Sync + 'static,
    {
        let id = self.next_edge_id;
        self.insert_edge_raw(EdgeId::<T>::from_raw(id), Box::new(edge))
    }

    pub(crate) fn insert_edge_boxed(&mut self, edge: BoxedEdge) -> Result<DynEdgeId, GraphError> {
        let id = self.next_edge_id;
        self.insert_edge_raw(EdgeId::from_raw(id), edge)
    }

    /// Insert a vertex with an explicit typed handle.
    ///
    /// This is primarily for I/O / graph reconstruction. Prefer [`Self::add_vertex`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the id is invalid, duplicate, or payload type mismatches.
    pub fn insert_vertex<V: 'static>(
        &mut self,
        id: VertexId<V>,
        vertex: BoxedVertex,
    ) -> Result<VertexId<V>, GraphError> {
        self.insert_vertex_raw(id, vertex)
    }

    pub(crate) fn insert_vertex_raw<V: 'static>(
        &mut self,
        id: VertexId<V>,
        vertex: BoxedVertex,
    ) -> Result<VertexId<V>, GraphError> {
        let raw = id.as_usize();
        if self.vertices.contains_key(&raw) {
            return Err(GraphError::DuplicateVertex { id: raw });
        }
        let expected = std::any::TypeId::of::<V>();
        if expected != std::any::TypeId::of::<()>() {
            let actual = vertex.as_ref().as_any().type_id();
            if actual != expected {
                return Err(GraphError::VertexPayloadTypeMismatch {
                    id: raw,
                    expected: std::any::type_name::<V>(),
                    actual: vertex.as_ref().type_name(),
                });
            }
        }
        let next = raw
            .checked_add(1)
            .ok_or(GraphError::IdOverflow { id: raw })?;
        self.vertices.insert(raw, vertex);
        self.next_vertex_id = self.next_vertex_id.max(next);
        self.bump_generation();
        Ok(id)
    }

    /// Insert an edge with an explicit typed handle.
    ///
    /// This is primarily for I/O / graph reconstruction. Prefer [`Self::add_edge`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the id is invalid, duplicate, or payload type mismatches.
    pub fn insert_edge<E: ?Sized>(
        &mut self,
        id: EdgeId<E>,
        edge: BoxedEdge,
    ) -> Result<EdgeId<E>, GraphError> {
        self.insert_edge_raw(id, edge)
    }

    pub(crate) fn insert_edge_raw<E: ?Sized>(
        &mut self,
        id: EdgeId<E>,
        edge: BoxedEdge,
    ) -> Result<EdgeId<E>, GraphError> {
        let raw = id.as_usize();
        if self.edges.contains_key(&raw) {
            return Err(GraphError::DuplicateEdge { id: raw });
        }
        self.validate_edge_vertices(raw, edge.as_ref())?;
        let next = raw
            .checked_add(1)
            .ok_or(GraphError::IdOverflow { id: raw })?;
        for &v_id in edge.vertices() {
            self.edges_by_vertex.entry(v_id).or_default().push(raw);
        }
        if edge.as_ref().is_linear_factor() {
            self.linear_factor_count += 1;
        }
        self.edges.insert(raw, edge);
        self.next_edge_id = self.next_edge_id.max(next);
        self.bump_generation();
        Ok(id)
    }

    pub(crate) fn remove_edge<E: ?Sized>(&mut self, e_id: EdgeId<E>) -> Result<(), GraphError> {
        let raw = e_id.as_usize();
        let Some(edge) = self.edges.get(&raw) else {
            return Err(GraphError::UnknownEdge { id: raw });
        };
        let is_linear = edge.is_linear_factor();
        let var_ids = edge.vertices().to_vec();
        for v_id in var_ids {
            if let Some(list) = self.edges_by_vertex.get_mut(&v_id) {
                list.retain(|&id| id != raw);
            }
        }
        self.edges.remove(&raw);
        if is_linear {
            self.linear_factor_count -= 1;
        }
        self.bump_generation();
        Ok(())
    }

    /// Remove edge by raw usize (explicit escape hatch).
    pub(crate) fn remove_edge_raw(&mut self, e_id: usize) -> Result<(), GraphError> {
        self.remove_edge(EdgeId::<()>::from_raw(e_id))
    }

    #[must_use]
    pub(crate) fn factor<E: ?Sized>(&self, id: EdgeId<E>) -> Option<&dyn EdgeTrait> {
        self.edges
            .get(&id.as_usize())
            .map(|e| e.as_ref() as &dyn EdgeTrait)
    }

    /// Factor access by raw usize (explicit escape hatch).
    #[must_use]
    pub(crate) fn factor_raw(&self, id: usize) -> Option<&dyn EdgeTrait> {
        self.factor(EdgeId::<()>::from_raw(id))
    }

    #[must_use]
    pub(crate) fn variable_ids(&self) -> Vec<usize> {
        self.vertices.keys().copied().collect()
    }

    #[must_use]
    pub(crate) fn factor_ids(&self) -> Vec<usize> {
        self.edges.keys().copied().collect()
    }

    #[cfg(feature = "par-factors")]
    #[must_use]
    pub(crate) fn factor_count(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    pub(crate) fn factor_ids_touching<V>(&self, vertex_id: VertexId<V>) -> Vec<usize> {
        let mut ids = self
            .edges_by_vertex
            .get(&vertex_id.as_usize())
            .map(|ids| {
                ids.iter()
                    .copied()
                    .filter(|id| self.edges.contains_key(id))
                    .collect::<Vec<usize>>()
            })
            .unwrap_or_default();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    #[must_use]
    pub(crate) fn factor_ids_touching_raw(&self, vertex_id: usize) -> Vec<usize> {
        self.factor_ids_touching(VertexId::<()>::from_raw(vertex_id))
    }

    pub(crate) fn query_vertices(
        &self,
        indices: &[usize],
    ) -> Result<Vec<&dyn VertexTrait>, GraphError> {
        let mut out = Vec::with_capacity(indices.len());
        self.query_vertices_into(indices, &mut out)?;
        Ok(out)
    }

    pub(crate) fn query_vertices_into<'g>(
        &'g self,
        indices: &[usize],
        out: &mut Vec<&'g dyn VertexTrait>,
    ) -> Result<(), GraphError> {
        out.clear();
        out.reserve(indices.len());
        for &id in indices {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(GraphError::UnknownVertex { id })?;
            out.push(vertex.as_ref() as &dyn VertexTrait);
        }
        Ok(())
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
                .factor_raw(edge_id)
                .ok_or_else(|| GraphError::Invariant {
                    message: format!("edge id {edge_id} disappeared during validation"),
                })?;
            self.validate_edge_vertices(edge_id, edge)?;
        }
        Ok(())
    }

    fn validate_edge_vertices(
        &self,
        edge_id: usize,
        edge: &dyn EdgeTrait,
    ) -> Result<(), GraphError> {
        let edge_vertices = edge.vertices();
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
    ///
    /// Builds the filled (elimination) graph over optimizable variables only and
    /// selects the minimum-degree variable at each step, adding fill-in edges among
    /// its remaining neighbors. Tie-breaks by smallest variable id for determinism.
    #[must_use]
    pub(crate) fn elimination_order(&self) -> Vec<usize> {
        let optimizable: BTreeSet<usize> = self
            .vertices
            .iter()
            .filter(|(_, vertex)| vertex.is_optimizable())
            .map(|(id, _)| *id)
            .collect();
        if optimizable.is_empty() {
            return Vec::new();
        }

        // Build adjacency over optimizable variables from current factor connectivity.
        let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for &v in &optimizable {
            adj.entry(v).or_default();
        }
        for edge in self.edges.values() {
            let vars: Vec<usize> = edge
                .vertices()
                .iter()
                .copied()
                .filter(|v| optimizable.contains(v))
                .collect();
            for i in 0..vars.len() {
                for j in (i + 1)..vars.len() {
                    let a = vars[i];
                    let b = vars[j];
                    adj.entry(a).or_default().insert(b);
                    adj.entry(b).or_default().insert(a);
                }
            }
        }

        let mut remaining = optimizable;
        let mut order = Vec::with_capacity(remaining.len());

        while !remaining.is_empty() {
            // Pick minimum-degree variable among remaining (degree in filled graph).
            let mut best_var = *remaining.iter().next().expect("remaining is non-empty");
            let mut min_degree = usize::MAX;
            for &v_id in &remaining {
                let degree = adj.get(&v_id).map_or(0, |nbrs| {
                    nbrs.iter().filter(|n| remaining.contains(*n)).count()
                });
                if degree < min_degree || (degree == min_degree && v_id < best_var) {
                    min_degree = degree;
                    best_var = v_id;
                }
            }

            // Eliminate best_var: connect its remaining neighbors (fill-in), then remove it.
            let neighbors: Vec<usize> = adj
                .get(&best_var)
                .into_iter()
                .flat_map(|nbrs| nbrs.iter().copied())
                .filter(|n| remaining.contains(n))
                .collect();
            for i in 0..neighbors.len() {
                for j in (i + 1)..neighbors.len() {
                    let a = neighbors[i];
                    let b = neighbors[j];
                    adj.entry(a).or_default().insert(b);
                    adj.entry(b).or_default().insert(a);
                }
            }
            if let Some(nbrs) = adj.get_mut(&best_var) {
                nbrs.clear();
            }
            for &n in &neighbors {
                if let Some(nbrs) = adj.get_mut(&n) {
                    nbrs.remove(&best_var);
                }
            }

            remaining.remove(&best_var);
            order.push(best_var);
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
            copy.insert_vertex(VertexId::<()>::from_raw(id), vertex.clone_as_box())?;
        }
        for id in self.factor_ids() {
            let edge = self.edges.get(&id).ok_or(GraphError::UnknownEdge { id })?;
            if edge.is_linear_factor() {
                continue;
            }
            copy.insert_edge(EdgeId::<()>::from_raw(id), edge.clone_as_box_edge())?;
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
            for fid in self.factor_ids_touching_raw(v) {
                if extra_factors.contains(&fid) {
                    continue;
                }
                let factor = self
                    .factor_raw(fid)
                    .ok_or(GraphError::UnknownEdge { id: fid })?;
                if factor.is_linear_factor() {
                    continue;
                }
                let mut inside = true;
                for &x in factor.vertices() {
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
                .factor_raw(*fid)
                .ok_or(GraphError::UnknownEdge { id: *fid })?;
            vertices.extend(factor.vertices().iter().copied());
        }
        let mut vertex_ids: Vec<usize> = vertices.into_iter().collect();
        vertex_ids.sort_unstable();
        for v in vertex_ids {
            let vertex = self
                .vertices
                .get(&v)
                .ok_or(GraphError::UnknownVertex { id: v })?;
            sub.insert_vertex(VertexId::<()>::from_raw(v), vertex.clone_as_box())?;
        }
        for fid in ids {
            let edge = self
                .edges
                .get(&fid)
                .ok_or(GraphError::UnknownEdge { id: fid })?;
            sub.insert_edge(EdgeId::<()>::from_raw(fid), edge.clone_as_box_edge())?;
        }
        Ok(sub)
    }

    /// Recompute every edge's Jacobians at the current vertex states.
    pub(crate) fn compute_all_jacobians(&mut self) -> Result<(), GraphError> {
        self.for_each_linearized_factor(|_, _, _| Ok(()))
    }

    /// Recompute every edge's Jacobians in ascending factor-id order and invoke
    /// `visit` with each freshly linearized edge and its vertex references.
    ///
    /// The visitor may return an error to stop the traversal. Graph and edge
    /// evaluation errors are converted into `E` via `From<GraphError>`.
    pub(crate) fn for_each_linearized_factor<E, F>(&mut self, mut visit: F) -> Result<(), E>
    where
        E: From<GraphError>,
        F: FnMut(usize, &dyn EdgeTrait, &[&dyn VertexTrait]) -> Result<(), E>,
    {
        let Self {
            edges, vertices, ..
        } = self;
        let lookup = VertexLookup::new(vertices);
        let mut vvec: Vec<&dyn VertexTrait> = Vec::with_capacity(4);
        for (&key, edge) in edges.iter_mut() {
            vvec.clear();
            vvec.reserve(edge.vertices().len());
            for &id in edge.vertices() {
                let vertex = lookup
                    .get(id)
                    .ok_or_else(|| E::from(GraphError::UnknownVertex { id }))?;
                vvec.push(vertex as &dyn VertexTrait);
            }
            edge.try_compute_jacobians(&vvec)
                .map_err(|source| E::from(GraphError::from_edge_error(key, source)))?;
            if !edge.is_linearized() {
                return Err(E::from(GraphError::Invariant {
                    message: format!("edge {key} was not linearized after compute_jacobians"),
                }));
            }
            visit(key, edge.as_ref(), &vvec)?;
        }
        Ok(())
    }

    /// Recompute every edge's residual/Jacobians in parallel at the current
    /// vertex states, populating each edge's linearization cache.
    ///
    /// Errors are reported deterministically in ascending factor-id order even
    /// though edges are evaluated concurrently.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownVertex`] if an edge references a missing
    /// vertex, [`GraphError`] wrapping the first edge evaluation failure in
    /// factor-id order, or [`GraphError::Invariant`] if an edge fails to report
    /// itself linearized after a successful Jacobian computation.
    #[cfg(feature = "par-factors")]
    #[allow(dead_code)] // Retained as the split parallel precompute reference path.
    pub(crate) fn precompute_jacobians_parallel(&mut self) -> Result<(), GraphError> {
        let Self {
            edges, vertices, ..
        } = self;
        let lookup = VertexLookup::new(vertices);
        let mut entries: Vec<(&usize, &mut BoxedEdge)> = edges.iter_mut().collect();
        let results: Vec<Result<(), GraphError>> = entries
            .par_iter_mut()
            .map_init(
                || Vec::<&dyn VertexTrait>::with_capacity(4),
                |vvec, entry| {
                    let key = *entry.0;
                    let edge = entry.1.as_mut();
                    vvec.clear();
                    vvec.reserve(edge.vertices().len());
                    for &id in edge.vertices() {
                        let vertex = lookup.get(id).ok_or(GraphError::UnknownVertex { id })?;
                        vvec.push(vertex as &dyn VertexTrait);
                    }
                    edge.try_compute_jacobians(vvec)
                        .map_err(|source| GraphError::from_edge_error(key, source))?;
                    if !edge.is_linearized() {
                        return Err(GraphError::Invariant {
                            message: format!(
                                "edge {key} was not linearized after compute_jacobians"
                            ),
                        });
                    }
                    Ok(())
                },
            )
            .collect();
        for result in results {
            result?;
        }
        Ok(())
    }

    /// Visit every edge in ascending factor-id order without recomputing
    /// Jacobians, assuming [`Self::precompute_jacobians_parallel`] has already
    /// populated each edge's linearization cache.
    ///
    /// The visitor may return an error to stop the traversal. Graph and edge
    /// evaluation errors are converted into `E` via `From<GraphError>`.
    #[cfg(feature = "par-factors")]
    #[allow(dead_code)] // Retained as the serial precomputed traversal reference path.
    pub(crate) fn for_each_precomputed_factor<E, F>(&self, mut visit: F) -> Result<(), E>
    where
        E: From<GraphError>,
        F: FnMut(usize, &dyn EdgeTrait, &[&dyn VertexTrait]) -> Result<(), E>,
    {
        let lookup = VertexLookup::new(&self.vertices);
        let mut vvec: Vec<&dyn VertexTrait> = Vec::with_capacity(4);
        for (&key, edge) in &self.edges {
            vvec.clear();
            vvec.reserve(edge.vertices().len());
            for &id in edge.vertices() {
                let vertex = lookup
                    .get(id)
                    .ok_or_else(|| E::from(GraphError::UnknownVertex { id }))?;
                vvec.push(vertex as &dyn VertexTrait);
            }
            if !edge.is_linearized() {
                return Err(E::from(GraphError::Invariant {
                    message: format!("edge {key} was not linearized before assembly"),
                }));
            }
            visit(key, edge.as_ref(), &vvec)?;
        }
        Ok(())
    }

    /// Recompute Jacobians and visit each factor in one parallel pass.
    ///
    /// This fuses [`Self::precompute_jacobians_parallel`] with
    /// [`Self::par_for_each_precomputed_factor`], avoiding a second parallel
    /// scheduling barrier and reusing the freshly resolved vertex slice. Errors
    /// are still returned deterministically in ascending factor-id order.
    ///
    /// # Errors
    ///
    /// Returns the first edge/graph error in ascending factor-id order, or the
    /// first error returned by `visit` in that same order.
    #[cfg(feature = "par-factors")]
    pub(crate) fn par_linearize_and_for_each_factor<T, E, F>(
        &mut self,
        outputs: &mut [T],
        visit: F,
    ) -> Result<(), E>
    where
        T: Send,
        E: From<GraphError> + Send,
        F: Fn(usize, usize, &dyn EdgeTrait, &[&dyn VertexTrait], &mut T) -> Result<(), E>
            + Sync
            + Send,
    {
        let Self {
            edges, vertices, ..
        } = self;
        let lookup = VertexLookup::new(vertices);
        let mut entries: Vec<(&usize, &mut BoxedEdge)> = edges.iter_mut().collect();
        debug_assert_eq!(entries.len(), outputs.len());
        let results: Vec<Result<(), E>> = entries
            .par_iter_mut()
            .zip(outputs.par_iter_mut())
            .enumerate()
            .map_init(
                || Vec::<&dyn VertexTrait>::with_capacity(4),
                |vvec, (idx, (entry, out))| {
                    let key = *entry.0;
                    let edge = entry.1.as_mut();
                    vvec.clear();
                    vvec.reserve(edge.vertices().len());
                    for &id in edge.vertices() {
                        let vertex = lookup
                            .get(id)
                            .ok_or_else(|| E::from(GraphError::UnknownVertex { id }))?;
                        vvec.push(vertex as &dyn VertexTrait);
                    }
                    edge.try_compute_jacobians(vvec)
                        .map_err(|source| E::from(GraphError::from_edge_error(key, source)))?;
                    if !edge.is_linearized() {
                        return Err(E::from(GraphError::Invariant {
                            message: format!(
                                "edge {key} was not linearized after compute_jacobians"
                            ),
                        }));
                    }
                    let edge_ref: &dyn EdgeTrait = &*edge;
                    visit(idx, key, edge_ref, vvec.as_slice(), out)
                },
            )
            .collect();
        for result in results {
            result?;
        }
        Ok(())
    }

    /// Parallel counterpart to [`Self::for_each_precomputed_factor`] for
    /// per-factor outputs.
    ///
    /// Each edge is paired with the output slot at the same ascending factor-id
    /// position and visited concurrently. Structural graph errors are collected
    /// deterministically in ascending factor-id order; per-factor evaluation
    /// results are written into the corresponding output slot.
    ///
    /// # Errors
    ///
    /// Returns the first graph/edge-structure error in ascending factor-id order,
    /// or the first error returned by `visit` in that same order.
    #[cfg(feature = "par-factors")]
    #[allow(dead_code)] // Retained as the split parallel assembly reference path.
    pub(crate) fn par_for_each_precomputed_factor<T, E, F>(
        &self,
        outputs: &mut [T],
        visit: F,
    ) -> Result<(), E>
    where
        T: Send,
        E: From<GraphError> + Send,
        F: Fn(usize, usize, &dyn EdgeTrait, &[&dyn VertexTrait], &mut T) -> Result<(), E>
            + Sync
            + Send,
    {
        let lookup = VertexLookup::new(&self.vertices);
        let Self { edges, .. } = self;
        let entries: Vec<(&usize, &BoxedEdge)> = edges.iter().collect();
        debug_assert_eq!(entries.len(), outputs.len());
        let results: Vec<Result<(), E>> = entries
            .par_iter()
            .zip(outputs.par_iter_mut())
            .enumerate()
            .map_init(
                || Vec::<&dyn VertexTrait>::with_capacity(4),
                |vvec, (idx, (entry, out))| {
                    let key = *entry.0;
                    let edge = entry.1;
                    vvec.clear();
                    vvec.reserve(edge.vertices().len());
                    for &id in edge.vertices() {
                        let vertex = lookup
                            .get(id)
                            .ok_or_else(|| E::from(GraphError::UnknownVertex { id }))?;
                        vvec.push(vertex as &dyn VertexTrait);
                    }
                    if !edge.is_linearized() {
                        return Err(E::from(GraphError::Invariant {
                            message: format!("edge {key} was not linearized before assembly"),
                        }));
                    }
                    let edge_ref: &dyn EdgeTrait = &**edge;
                    visit(idx, key, edge_ref, vvec.as_slice(), out)
                },
            )
            .collect();
        for result in results {
            result?;
        }
        Ok(())
    }

    /// Sum of factor costs, skipping factors already covered by a linear factor.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if referenced vertices/edges are missing or edge evaluation fails.
    pub fn chi2(&self) -> Result<f64, GraphError> {
        #[cfg(feature = "par-factors")]
        if self.linear_factor_count == 0 {
            let lookup = VertexLookup::new(&self.vertices);
            let Self { edges, .. } = self;
            let entries: Vec<(&usize, &BoxedEdge)> = edges.iter().collect();
            let results: Vec<Result<f64, GraphError>> = entries
                .par_iter()
                .map_init(
                    || Vec::<&dyn VertexTrait>::with_capacity(4),
                    |vvec, &(fid, edge)| {
                        vvec.clear();
                        vvec.reserve(edge.vertices().len());
                        for &id in edge.vertices() {
                            let v = lookup.get(id).ok_or(GraphError::UnknownVertex { id })?;
                            vvec.push(v as &dyn VertexTrait);
                        }
                        let chi2 = edge
                            .try_get_chi2(vvec.as_slice())
                            .map_err(|source| GraphError::from_edge_error(*fid, source))?;
                        if !chi2.is_finite() {
                            return Err(GraphError::NonFinite {
                                message: format!("edge {fid} produced non-finite chi2"),
                            });
                        }
                        Ok(chi2)
                    },
                )
                .collect();
            let mut acc = 0.0;
            for result in results {
                acc += 2.0 * result?;
            }
            let total = acc / 2.0;
            if !total.is_finite() {
                return Err(GraphError::NonFinite {
                    message: "graph chi2 is non-finite".to_owned(),
                });
            }
            return Ok(total);
        }

        let mut absorbed_ids: Option<HashSet<usize>> = None;
        if self.linear_factor_count != 0 {
            for edge in self.edges.values() {
                if edge.is_linear_factor() {
                    absorbed_ids
                        .get_or_insert_with(HashSet::new)
                        .extend(edge.subsumed_factors().iter().copied());
                }
            }
        }

        let mut acc = 0.0;
        let mut vvec: Vec<&dyn VertexTrait> = Vec::with_capacity(4);
        for (&fid, edge) in &self.edges {
            if edge.is_linear_factor() {
                let mut marg_acc = 0.0;
                for &af in edge.subsumed_factors() {
                    let factor = self
                        .factor_raw(af)
                        .ok_or(GraphError::UnknownEdge { id: af })?;
                    vvec.clear();
                    for &id in factor.vertices() {
                        let v = self
                            .vertices
                            .get(&id)
                            .ok_or(GraphError::UnknownVertex { id })?;
                        vvec.push(v.as_ref());
                    }
                    let chi2 = factor
                        .try_get_chi2(vvec.as_slice())
                        .map_err(|source| GraphError::from_edge_error(af, source))?;
                    if !chi2.is_finite() {
                        return Err(GraphError::NonFinite {
                            message: format!("edge {af} produced non-finite chi2"),
                        });
                    }
                    marg_acc += 2.0 * chi2;
                }
                if !marg_acc.is_finite() {
                    return Err(GraphError::NonFinite {
                        message: format!("factor {fid} accumulated non-finite chi2"),
                    });
                }
                acc += marg_acc;
                continue;
            }
            if absorbed_ids.as_ref().is_some_and(|ids| ids.contains(&fid)) {
                continue;
            }
            vvec.clear();
            for &id in edge.vertices() {
                let v = self
                    .vertices
                    .get(&id)
                    .ok_or(GraphError::UnknownVertex { id })?;
                vvec.push(v.as_ref());
            }
            let chi2 = edge
                .try_get_chi2(vvec.as_slice())
                .map_err(|source| GraphError::from_edge_error(fid, source))?;
            if !chi2.is_finite() {
                return Err(GraphError::NonFinite {
                    message: format!("edge {fid} produced non-finite chi2"),
                });
            }
            acc += 2.0 * chi2;
        }
        let total = acc / 2.0;
        if !total.is_finite() {
            return Err(GraphError::NonFinite {
                message: "graph chi2 is non-finite".to_owned(),
            });
        }
        Ok(total)
    }

    /// Robust graph chi2 and raw residual norm from one pass over the factors.
    ///
    /// This mirrors [`Self::chi2`] and [`Self::residual`] for ordinary sparse
    /// solver graphs. Graphs carrying linear/marginal factors fall back to the
    /// separate passes because their chi2 and residual traversals differ.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if referenced vertices/edges are missing, edge
    /// evaluation fails, or a chi2 value is non-finite.
    pub(crate) fn chi2_and_residual_norm(&self) -> Result<(f64, f64), GraphError> {
        if self.linear_factor_count != 0 {
            return Ok((self.chi2()?, self.residual()?.norm()));
        }

        #[cfg(feature = "par-factors")]
        {
            let lookup = VertexLookup::new(&self.vertices);
            let Self { edges, .. } = self;
            let entries: Vec<(&usize, &BoxedEdge)> = edges.iter().collect();
            let results: Vec<Result<(f64, f64), GraphError>> = entries
                .par_iter()
                .map_init(
                    || Vec::<&dyn VertexTrait>::with_capacity(4),
                    |vvec, &(fid, edge)| {
                        vvec.clear();
                        vvec.reserve(edge.vertices().len());
                        for &id in edge.vertices() {
                            let v = lookup.get(id).ok_or(GraphError::UnknownVertex { id })?;
                            vvec.push(v as &dyn VertexTrait);
                        }
                        let cost = edge
                            .try_get_cost(vvec.as_slice())
                            .map_err(|source| GraphError::from_edge_error(*fid, source))?;
                        if !cost.chi2.is_finite() {
                            return Err(GraphError::NonFinite {
                                message: format!("edge {fid} produced non-finite chi2"),
                            });
                        }
                        if !cost.residual_norm_sq.is_finite() {
                            return Err(GraphError::NonFinite {
                                message: format!("edge {fid} produced non-finite residual"),
                            });
                        }
                        Ok((cost.chi2, cost.residual_norm_sq))
                    },
                )
                .collect();
            let mut acc = 0.0;
            let mut residual_norm_sq = 0.0;
            for result in results {
                let (edge_chi2, edge_residual_norm_sq) = result?;
                acc += 2.0 * edge_chi2;
                residual_norm_sq += edge_residual_norm_sq;
            }
            let total = acc / 2.0;
            if !total.is_finite() {
                return Err(GraphError::NonFinite {
                    message: "graph chi2 is non-finite".to_owned(),
                });
            }
            let residual_norm = residual_norm_sq.sqrt();
            if !residual_norm.is_finite() {
                return Err(GraphError::NonFinite {
                    message: "graph residual norm is non-finite".to_owned(),
                });
            }
            Ok((total, residual_norm))
        }

        #[cfg(not(feature = "par-factors"))]
        {
            let mut acc = 0.0;
            let mut residual_norm_sq = 0.0;
            let mut vvec: Vec<&dyn VertexTrait> = Vec::with_capacity(4);
            for (&fid, edge) in &self.edges {
                vvec.clear();
                for &id in edge.vertices() {
                    let v = self
                        .vertices
                        .get(&id)
                        .ok_or(GraphError::UnknownVertex { id })?;
                    vvec.push(v.as_ref());
                }
                let cost = edge
                    .try_get_cost(vvec.as_slice())
                    .map_err(|source| GraphError::from_edge_error(fid, source))?;
                if !cost.chi2.is_finite() {
                    return Err(GraphError::NonFinite {
                        message: format!("edge {fid} produced non-finite chi2"),
                    });
                }
                if !cost.residual_norm_sq.is_finite() {
                    return Err(GraphError::NonFinite {
                        message: format!("edge {fid} produced non-finite residual"),
                    });
                }
                acc += 2.0 * cost.chi2;
                residual_norm_sq += cost.residual_norm_sq;
            }
            let total = acc / 2.0;
            if !total.is_finite() {
                return Err(GraphError::NonFinite {
                    message: "graph chi2 is non-finite".to_owned(),
                });
            }
            let residual_norm = residual_norm_sq.sqrt();
            if !residual_norm.is_finite() {
                return Err(GraphError::NonFinite {
                    message: "graph residual norm is non-finite".to_owned(),
                });
            }
            Ok((total, residual_norm))
        }
    }

    /// Stacked residuals of all factors in ascending factor-id order.
    ///
    /// This is the raw (unweighted, unrobustified) residual vector; it is
    /// intentionally distinct from [`Self::chi2`], which returns the robust
    /// weighted cost.
    pub(crate) fn residual(&self) -> Result<na::DVector<f64>, GraphError> {
        let ids = self.factor_ids();
        let mut total = 0usize;
        for &id in &ids {
            let edge = self.factor_raw(id).ok_or(GraphError::UnknownEdge { id })?;
            total += edge.get_residual_size();
        }
        let mut ret = na::DVector::<f64>::zeros(total);
        let mut offset = 0usize;
        let mut vvec: Vec<&dyn VertexTrait> = Vec::with_capacity(4);
        for id in ids {
            let edge = self.factor_raw(id).ok_or(GraphError::UnknownEdge { id })?;
            self.query_vertices_into(edge.vertices(), &mut vvec)?;
            let residual = edge
                .try_get_residual(vvec.as_slice())
                .map_err(|source| GraphError::from_edge_error(id, source))?;
            if residual.iter().any(|v| !v.is_finite()) {
                return Err(GraphError::NonFinite {
                    message: format!("edge {id} produced non-finite residual"),
                });
            }
            let n = residual.len();
            ret.view_mut((offset, 0), (n, 1)).copy_from(&residual);
            offset += n;
        }
        Ok(ret)
    }

    /// Apply a flat delta vector to all optimizable vertices in id order.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DimensionMismatch`] when `delta.len()` does not match
    /// the graph's total vertex DOF, or [`GraphError::NonFinite`] when a delta
    /// applied to an optimizable vertex contains non-finite values.
    #[cfg_attr(not(test), allow(dead_code))] // Used by tests/dense parity; solvers use fused backup+update.
    pub(crate) fn update_delta(&mut self, delta: &na::DVector<f64>) -> Result<(), GraphError> {
        let expected: usize = self.vertices.values().map(|v| v.get_optim_size()).sum();
        if delta.len() != expected {
            return Err(GraphError::DimensionMismatch {
                expected,
                actual: delta.len(),
            });
        }

        // Prevalidate before mutating any vertex so failures leave the graph unchanged.
        let mut offset = 0usize;
        for (&id, vertex) in &self.vertices {
            let vtx_size = vertex.get_optim_size();
            if vertex.is_optimizable() {
                let d = delta.rows(offset, vtx_size);
                if d.iter().any(|v| !v.is_finite()) {
                    return Err(GraphError::NonFinite {
                        message: format!("non-finite delta for vertex {id}"),
                    });
                }
            }
            offset += vtx_size;
        }

        let mut offset = 0usize;
        for vertex in self.vertices.values_mut() {
            let vtx_size = vertex.get_optim_size();
            if vertex.is_optimizable() {
                let d = delta.rows(offset, vtx_size);
                vertex.delta_update_view(d);
            }
            offset += vtx_size;
        }
        Ok(())
    }

    /// Back up every vertex and apply a flat delta in one mutation traversal.
    ///
    /// Validation happens before backup capture and mutation, so invalid deltas
    /// leave the graph and any previous backup cleared. On success, `backup`
    /// holds the pre-update state for rollback with
    /// [`Self::restore_from_backup`].
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::DimensionMismatch`] when `delta.len()` does not match
    /// the graph's total vertex DOF, or [`GraphError::NonFinite`] when a delta
    /// applied to an optimizable vertex contains non-finite values.
    pub(crate) fn backup_and_update_delta(
        &mut self,
        delta: &na::DVector<f64>,
        backup: &mut VertexStateBackup,
    ) -> Result<(), GraphError> {
        backup.clear();
        let expected: usize = self.vertices.values().map(|v| v.get_optim_size()).sum();
        if delta.len() != expected {
            return Err(GraphError::DimensionMismatch {
                expected,
                actual: delta.len(),
            });
        }

        // Prevalidate before capturing backup or mutating any vertex.
        let mut offset = 0usize;
        for (&id, vertex) in &self.vertices {
            let vtx_size = vertex.get_optim_size();
            if vertex.is_optimizable() {
                let d = delta.rows(offset, vtx_size);
                if d.iter().any(|v| !v.is_finite()) {
                    return Err(GraphError::NonFinite {
                        message: format!("non-finite delta for vertex {id}"),
                    });
                }
            }
            offset += vtx_size;
        }

        let mut offset = 0usize;
        for (&id, vertex) in &mut self.vertices {
            let vtx_size = vertex.get_optim_size();
            backup.push_vertex(id, vertex.as_ref());
            if vertex.is_optimizable() {
                let d = delta.rows(offset, vtx_size);
                vertex.delta_update_view(d);
            }
            offset += vtx_size;
        }
        Ok(())
    }

    /// Apply per-variable increments and return the largest displacement.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::UnknownVertex`] when a delta targets a missing vertex,
    /// [`GraphError::DimensionMismatch`] when a delta length does not match the
    /// vertex optimization size, and [`GraphError::NonFinite`] when a delta
    /// contains non-finite values. Non-optimizable vertices are skipped.
    pub(crate) fn apply_deltas(
        &mut self,
        deltas: &HashMap<usize, na::DVector<f64>>,
    ) -> Result<f64, GraphError> {
        // Prevalidate all entries before mutating so failures leave the graph unchanged.
        for (id, delta) in deltas {
            let Some(vertex) = self.vertices.get(id) else {
                return Err(GraphError::UnknownVertex { id: *id });
            };
            if !vertex.is_optimizable() {
                continue;
            }
            let expected = vertex.get_optim_size();
            if delta.len() != expected {
                return Err(GraphError::DimensionMismatch {
                    expected,
                    actual: delta.len(),
                });
            }
            if delta.iter().any(|v| !v.is_finite()) {
                return Err(GraphError::NonFinite {
                    message: format!("non-finite delta for vertex {id}"),
                });
            }
        }

        let mut maxd: f64 = 0.0;
        for (id, delta) in deltas {
            let Some(vertex) = self.vertices.get_mut(id) else {
                return Err(GraphError::UnknownVertex { id: *id });
            };
            if !vertex.is_optimizable() {
                continue;
            }
            let before = vertex.clone_as_box();
            vertex.delta_update(delta);
            maxd = maxd.max(before.as_ref().cmp(vertex.as_ref()));
        }
        Ok(maxd)
    }

    /// Copy every vertex state for LM/Dogleg rollback.
    #[must_use]
    pub fn snapshot(&self) -> BTreeMap<usize, BoxedVertex> {
        self.vertices
            .iter()
            .map(|(&id, vertex)| (id, vertex.clone()))
            .collect()
    }

    /// Restore vertex states from a [`Self::snapshot`].
    ///
    /// This is a value-only mutation (structure unchanged), so it does not bump
    /// the structural generation counter. Takes ownership to avoid a second clone.
    pub(crate) fn restore(&mut self, snapshot: BTreeMap<usize, BoxedVertex>) {
        for (id, vertex) in snapshot {
            if let Some(slot) = self.vertices.get_mut(&id) {
                *slot = vertex;
            }
        }
    }

    /// Backup all vertex states into a reusable buffer.
    ///
    /// Uses flat numeric backup when supported by the vertex type; falls back
    /// to boxed cloning for unsupported vertex types.
    #[cfg_attr(not(test), allow(dead_code))] // Solver steps use fused backup+update.
    pub(crate) fn backup_into(&self, backup: &mut VertexStateBackup) {
        backup.clear();
        for (&id, vertex) in &self.vertices {
            backup.push_vertex(id, vertex.as_ref());
        }
    }

    /// Restore vertex states from a backup created by [`Self::backup_into`] or
    /// [`Self::backup_and_update_delta`].
    pub(crate) fn restore_from_backup(&mut self, backup: &VertexStateBackup) {
        for &(id, start, len) in &backup.entries {
            if let Some(slot) = self.vertices.get_mut(&id) {
                slot.restore_from(&backup.data[start..start + len], 0);
            }
        }
        for (id, vertex) in &backup.boxed {
            if let Some(slot) = self.vertices.get_mut(id) {
                *slot = vertex.clone_as_box();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn insert_edge_unchecked(&mut self, id: usize, edge: BoxedEdge) {
        if edge.as_ref().is_linear_factor() {
            self.linear_factor_count += 1;
        }
        self.edges.insert(id, edge);
        self.next_edge_id = self.next_edge_id.max(id + 1);
        self.bump_generation();
    }
}

#[cfg(test)]
mod tests;
