#![allow(dead_code)]

use nalgebra as na;
use rlie::edges::edge::{EdgeEvaluateTrait, EdgeTrait, EdgeTraitBase, GraphEdge};
use rlie::kernels::{SharedKernel, huber::Huber, l2::L2};
use rlie::solvers::graph::{Graph, GraphError};
use rlie::vertices::vertex::{BoxedVertex, DynVertexId, VertexTrait};

use crate::assertions;

#[derive(Clone, Copy, Debug)]
pub struct EdgeTolerances {
    pub residual: f64,
    pub jacobian_fd: f64,
    pub jacobian_dual: f64,
    pub hessian: f64,
    pub linear_term: f64,
    pub cost: f64,
}

impl Default for EdgeTolerances {
    fn default() -> Self {
        Self {
            residual: 1e-10,
            jacobian_fd: 1e-5,
            jacobian_dual: 1e-6,
            hessian: 1e-8,
            linear_term: 1e-8,
            cost: 1e-10,
        }
    }
}

pub struct EdgeFixture<E> {
    pub edge: E,
    pub vertices: Vec<BoxedVertex>,
    pub tol: EdgeTolerances,
    pub mutate_meas: Box<dyn Fn(&mut E)>,
    pub mutate_info: Box<dyn Fn(&mut E) -> Result<(), rlie::edges::edge::EdgeError>>,
    pub set_vertex_ids: Box<dyn Fn(&mut E, &[usize])>,
    pub set_kernel: Box<dyn Fn(&mut E, Option<SharedKernel>)>,
}

impl<E> EdgeFixture<E> {
    pub fn new(
        edge: E,
        vertices: Vec<BoxedVertex>,
        tol: EdgeTolerances,
        mutate_meas: Box<dyn Fn(&mut E)>,
        mutate_info: Box<dyn Fn(&mut E) -> Result<(), rlie::edges::edge::EdgeError>>,
        set_vertex_ids: Box<dyn Fn(&mut E, &[usize])>,
        set_kernel: Box<dyn Fn(&mut E, Option<SharedKernel>)>,
    ) -> Self {
        Self {
            edge,
            vertices,
            tol,
            mutate_meas,
            mutate_info,
            set_vertex_ids,
            set_kernel,
        }
    }
}

fn vertex_refs(vertices: &[BoxedVertex]) -> Vec<&dyn VertexTrait> {
    vertices
        .iter()
        .map(|v| v.as_ref() as &dyn VertexTrait)
        .collect()
}

fn clone_vertices(vertices: &[BoxedVertex]) -> Vec<BoxedVertex> {
    vertices.iter().map(|v| v.clone_as_box()).collect()
}

fn eval_residual<E: EdgeEvaluateTrait>(edge: &E, vertices: &[BoxedVertex]) -> na::DVector<f64> {
    let refs = vertex_refs(vertices);
    edge.get_residual(&refs)
}

fn perturb_vertex(base: &BoxedVertex, delta: &na::DVector<f64>) -> BoxedVertex {
    let mut v = base.clone_as_box();
    v.delta_update(delta);
    v
}

pub fn numerical_jacobian<E: EdgeEvaluateTrait + EdgeTraitBase>(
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

fn expected_hessian<E: EdgeTraitBase>(edge: &E) -> na::DMatrix<f64> {
    let info = edge.get_info().clone_owned();
    let n = edge.get_vertices_size();
    let mut dims = Vec::with_capacity(n);
    let mut total = 0usize;
    for i in 0..n {
        let d = edge.jacobian_cols(i).unwrap();
        dims.push(d);
        total += d;
    }
    let mut h = na::DMatrix::<f64>::zeros(total, total);
    let mut row_off = 0usize;
    for i in 0..n {
        let ji = edge.get_jacobian(i).clone_owned();
        let mut col_off = 0usize;
        for j in 0..n {
            let jj = edge.get_jacobian(j).clone_owned();
            let block = ji.transpose() * &info * jj;
            h.view_mut((row_off, col_off), (dims[i], dims[j]))
                .copy_from(&block);
            col_off += dims[j];
        }
        row_off += dims[i];
    }
    h
}

fn expected_linear_term<E: EdgeTraitBase + EdgeEvaluateTrait>(
    edge: &E,
    vertices: &[BoxedVertex],
) -> na::DVector<f64> {
    let residual = edge
        .cached_residual()
        .cloned()
        .unwrap_or_else(|| eval_residual(edge, vertices));
    let info = edge.get_info().clone_owned();
    let chi2 = residual.dot(&(&info * &residual));
    let w = edge.robust_weight(chi2);
    let weighted = &info * (residual * w);
    let mut total = 0usize;
    for i in 0..edge.get_vertices_size() {
        total += edge.jacobian_cols(i).unwrap();
    }
    let mut b = na::DVector::<f64>::zeros(total);
    let mut off = 0usize;
    for i in 0..edge.get_vertices_size() {
        let j = edge.get_jacobian(i).clone_owned();
        let dim = j.ncols();
        let seg = -(j.transpose() * &weighted);
        b.rows_mut(off, dim).copy_from(&seg);
        off += dim;
    }
    b
}

pub fn check_edge_contract<E>(mut make: impl FnMut() -> EdgeFixture<E>)
where
    E: EdgeTrait + GraphEdge + Clone + 'static,
{
    // Structure / pre-linearization
    let mut f = make();
    let n = f.vertices.len();
    let refs = vertex_refs(&f.vertices);
    assert_eq!(f.edge.get_vertices_size(), n);
    assert_eq!(f.edge.vertices().len(), n);
    let residual = f.edge.try_get_residual(&refs).unwrap();
    assert_eq!(residual.len(), f.edge.get_residual_size());
    let info = f.edge.get_info().clone_owned();
    assert_eq!(info.nrows(), info.ncols());
    assert_eq!(info.nrows(), f.edge.get_residual_size());
    for r in 0..info.nrows() {
        for c in 0..info.ncols() {
            assert!((info[(r, c)] - info[(c, r)]).abs() <= 1e-12);
            assert!(info[(r, c)].is_finite());
        }
    }
    for slot in 0..n {
        let dim = f.edge.jacobian_cols(slot).unwrap();
        assert_eq!(dim, f.vertices[slot].get_optim_size());
        assert!(f.edge.vertex_type_id(slot).is_some());
        assert!(f.edge.vertex_type_name(slot).is_some());
    }
    let err = f.edge.jacobian_cols(n).unwrap_err();
    assert!(matches!(
        err,
        rlie::edges::edge::EdgeError::JacobianSlotOutOfRange { slot, expected } if slot == n && expected == n
    ));
    assert!(matches!(
        f.edge.try_get_jacobian(0).unwrap_err(),
        rlie::edges::edge::EdgeError::NotLinearized
    ));
    assert!(matches!(
        f.edge.try_get_hessian().unwrap_err(),
        rlie::edges::edge::EdgeError::NotLinearized
    ));
    assert!(matches!(
        f.edge.try_get_linear_term(&refs).unwrap_err(),
        rlie::edges::edge::EdgeError::NotLinearized
    ));
    assert!(f.edge.cached_residual().is_none());

    // Cost / residual consistency (L2)
    let mut f = make();
    let refs = vertex_refs(&f.vertices);
    let r = f.edge.try_get_residual(&refs).unwrap();
    let info = f.edge.get_info().clone_owned();
    let chi2_expected = 0.5 * r.dot(&(&info * &r));
    let chi2 = f.edge.try_get_chi2(&refs).unwrap();
    let cost = f.edge.try_get_cost(&refs).unwrap();
    assert!((chi2 - chi2_expected).abs() <= f.tol.cost, "chi2 mismatch");
    assert!((cost.chi2 - chi2).abs() <= f.tol.cost, "cost chi2 mismatch");
    assert!(
        (cost.residual_norm_sq - r.norm_squared()).abs() <= f.tol.cost,
        "residual norm mismatch"
    );
    let wr = f.edge.get_weighted_residual(&refs);
    let wr_expected = &info * &r;
    assertions::assert_vector_close(
        "weighted residual L2",
        &wr.as_view(),
        &wr_expected.as_view(),
        f.tol.cost,
        0.0,
    );

    // Robust kernel weighting
    let mut f = make();
    (f.set_kernel)(
        &mut f.edge,
        Some(std::sync::Arc::new(Huber::try_new(0.1).unwrap())),
    );
    let refs = vertex_refs(&f.vertices);
    let r = f.edge.try_get_residual(&refs).unwrap();
    let info = f.edge.get_info().clone_owned();
    let raw_chi2 = r.dot(&(&info * &r));
    let rho = f.edge.robust_rho(raw_chi2);
    let w = f.edge.robust_weight(raw_chi2);
    let chi2 = f.edge.try_get_chi2(&refs).unwrap();
    assert!((chi2 - 0.5 * rho).abs() <= f.tol.cost);
    let wr = f.edge.get_weighted_residual(&refs);
    let wr_expected = &info * (r * w);
    assertions::assert_vector_close(
        "weighted residual robust",
        &wr.as_view(),
        &wr_expected.as_view(),
        f.tol.cost,
        0.0,
    );

    // Linearization / cache / Hessian / linear term
    let mut f = make();
    let refs = vertex_refs(&f.vertices);
    f.edge.compute_jacobians(&refs);
    assert!(f.edge.is_linearized());
    let cached = f.edge.cached_residual().unwrap().clone();
    let standalone = f.edge.get_residual(&refs);
    assertions::assert_vector_close(
        "cached residual",
        &cached.as_view(),
        &standalone.as_view(),
        f.tol.residual,
        0.0,
    );
    for slot in 0..f.edge.get_vertices_size() {
        let j = f.edge.get_jacobian(slot).clone_owned();
        assert_eq!(j.nrows(), f.edge.get_residual_size());
        assert_eq!(j.ncols(), f.vertices[slot].get_optim_size());
        assert!(j.iter().all(|x| x.is_finite()));
    }
    let h = f.edge.try_get_hessian().unwrap();
    let h_exp = expected_hessian(&f.edge);
    assertions::assert_matrix_close(
        "hessian",
        &h.as_view(),
        &h_exp.as_view(),
        f.tol.hessian,
        0.0,
    );
    let b = f.edge.try_get_linear_term(&refs).unwrap();
    let b_exp = expected_linear_term(&f.edge, &f.vertices);
    assertions::assert_vector_close(
        "linear term",
        &b.as_view(),
        &b_exp.as_view(),
        f.tol.linear_term,
        0.0,
    );
    let (r2, b2) = f.edge.try_get_residual_and_linear_term(&refs).unwrap();
    assertions::assert_vector_close(
        "fused residual",
        &r2.as_view(),
        &standalone.as_view(),
        f.tol.residual,
        0.0,
    );
    assertions::assert_vector_close(
        "fused linear term",
        &b2.as_view(),
        &b.as_view(),
        f.tol.linear_term,
        0.0,
    );

    // Mutation / invalidation
    let mut f = make();
    let refs = vertex_refs(&f.vertices);
    f.edge.compute_jacobians(&refs);
    assert!(f.edge.is_linearized());
    (f.mutate_meas)(&mut f.edge);
    assert!(!f.edge.is_linearized());
    let refs = vertex_refs(&f.vertices);
    f.edge.compute_jacobians(&refs);
    assert!(f.edge.is_linearized());
    let ids: Vec<usize> = f.edge.vertices().to_vec();
    (f.set_vertex_ids)(&mut f.edge, &ids);
    assert!(!f.edge.is_linearized());
    f.edge.compute_jacobians(&refs);
    (f.mutate_info)(&mut f.edge).unwrap();
    assert!(!f.edge.is_linearized());
    f.edge.compute_jacobians(&refs);
    (f.set_kernel)(&mut f.edge, Some(std::sync::Arc::new(L2)));
    assert!(f.edge.is_linearized());
    f.edge.compute_jacobians(&refs);
    let boxed = f.edge.clone_as_box_edge();
    assert_eq!(boxed.get_vertices_size(), n);

    // Error paths
    let f = make();
    let refs = vertex_refs(&f.vertices);
    if n > 0 {
        let wrong_len: Vec<&dyn VertexTrait> = refs.iter().copied().take(n - 1).collect();
        let err = f.edge.try_get_residual(&wrong_len).unwrap_err();
        assert!(matches!(
            err,
            rlie::edges::edge::EdgeError::VertexTuple(
                rlie::edges::edge::VertexTupleError::LengthMismatch {
                    expected,
                    actual
                }
            ) if expected == n && actual == n - 1
        ));
    }
    if n >= 2 {
        let t0 = f.vertices[0].as_ref().as_any().type_id();
        let t1 = f.vertices[1].as_ref().as_any().type_id();
        if t0 != t1 {
            let mut swapped = clone_vertices(&f.vertices);
            swapped.swap(0, 1);
            let refs_swapped = vertex_refs(&swapped);
            let err = f.edge.try_get_residual(&refs_swapped).unwrap_err();
            assert!(matches!(
                err,
                rlie::edges::edge::EdgeError::VertexTuple(
                    rlie::edges::edge::VertexTupleError::TypeMismatch { slot: 0, .. }
                )
            ));
        }
    }
    let err = f.edge.jacobian_cols(n + 10).unwrap_err();
    assert!(matches!(
        err,
        rlie::edges::edge::EdgeError::JacobianSlotOutOfRange { slot, expected } if slot == n + 10 && expected == n
    ));

    // Graph integration
    let f = make();
    let mut graph = Graph::default();
    let mut ids = Vec::new();
    for (i, v) in f.vertices.iter().enumerate() {
        let id = graph
            .insert_vertex(DynVertexId::from_raw(100 + i), v.clone_as_box())
            .unwrap();
        ids.push(id.as_usize());
    }
    let mut edge = f.edge.clone();
    (f.set_vertex_ids)(&mut edge, &ids);
    graph.add_edge(edge.clone()).unwrap();
    let refs = vertex_refs(&f.vertices);
    let direct = edge.try_get_cost(&refs).unwrap();
    let g_chi2 = graph.chi2().unwrap();
    assert!((g_chi2 - direct.chi2).abs() <= f.tol.cost);
}

pub fn check_edge_finite_difference<E>(mut make: impl FnMut() -> EdgeFixture<E>)
where
    E: EdgeTrait + GraphEdge + Clone + 'static,
{
    let mut f = make();
    let refs = vertex_refs(&f.vertices);
    f.edge.compute_jacobians(&refs);
    let numeric = numerical_jacobian(&f.edge, &f.vertices, 1e-6);
    for slot in 0..f.edge.get_vertices_size() {
        let analytic = f.edge.get_jacobian(slot).clone_owned();
        assertions::assert_matrix_close(
            &format!("fd slot {slot}"),
            &analytic.as_view(),
            &numeric[slot].as_view(),
            f.tol.jacobian_fd,
            0.0,
        );
    }
    let _ = refs;
}

pub fn check_edge_parity<A, D>(
    mut make_analytic: impl FnMut() -> EdgeFixture<A>,
    mut make_dual: impl FnMut() -> EdgeFixture<D>,
) where
    A: EdgeTrait + GraphEdge + Clone + 'static,
    D: EdgeTrait + GraphEdge + Clone + 'static,
{
    let mut fa = make_analytic();
    let mut fd = make_dual();
    let refs_a = vertex_refs(&fa.vertices);
    let refs_d = vertex_refs(&fd.vertices);
    fa.edge.compute_jacobians(&refs_a);
    fd.edge.compute_jacobians(&refs_d);
    let ra = fa.edge.get_residual(&refs_a);
    let rd = fd.edge.get_residual(&refs_d);
    assertions::assert_vector_close(
        "parity residual",
        &ra.as_view(),
        &rd.as_view(),
        fa.tol.jacobian_dual,
        0.0,
    );
    assert_eq!(fa.edge.get_vertices_size(), fd.edge.get_vertices_size());
    for slot in 0..fa.edge.get_vertices_size() {
        let ja = fa.edge.get_jacobian(slot).clone_owned();
        let jd = fd.edge.get_jacobian(slot).clone_owned();
        assertions::assert_matrix_close(
            &format!("parity jacobian {slot}"),
            &ja.as_view(),
            &jd.as_view(),
            fa.tol.jacobian_dual,
            0.0,
        );
    }
}

pub fn check_edge_graph_integration<E>(mut make: impl FnMut() -> EdgeFixture<E>)
where
    E: EdgeTrait + GraphEdge + Clone + 'static,
{
    let mut f = make();
    let mut graph = Graph::default();
    let mut ids = Vec::new();
    for (i, v) in f.vertices.iter().enumerate() {
        let id = graph
            .insert_vertex(DynVertexId::from_raw(200 + i), v.clone_as_box())
            .unwrap();
        ids.push(id.as_usize());
    }
    let mut edge = f.edge.clone();
    (f.set_vertex_ids)(&mut edge, &ids);
    graph.add_edge(edge).unwrap();

    // swapped/incorrect type should fail when types differ
    if ids.len() >= 2 {
        let t0 = f.vertices[0].as_ref().as_any().type_id();
        let t1 = f.vertices[1].as_ref().as_any().type_id();
        if t0 != t1 {
            let mut bad_graph = Graph::default();
            let mut bad_ids = Vec::new();
            for (i, v) in f.vertices.iter().enumerate() {
                let id = bad_graph
                    .insert_vertex(DynVertexId::from_raw(300 + i), v.clone_as_box())
                    .unwrap();
                bad_ids.push(id.as_usize());
            }
            let mut bad_edge = f.edge.clone();
            let mut swapped = bad_ids.clone();
            swapped.swap(0, 1);
            (f.set_vertex_ids)(&mut bad_edge, &swapped);
            let err = bad_graph.add_edge(bad_edge).unwrap_err();
            assert!(matches!(err, GraphError::VertexTypeMismatch { .. }));
        }
    }
}

#[macro_export]
macro_rules! edge_contract_tests {
    (
        $name:ident,
        analytic = $analytic:ty,
        dual = $dual:ty,
        fixture = $fixture:expr,
        dual_fixture = $dual_fixture:expr
    ) => {
        mod $name {
            use super::*;

            #[test]
            fn contract() {
                $crate::edge_contract::check_edge_contract::<$analytic>($fixture);
            }

            #[test]
            fn finite_difference() {
                $crate::edge_contract::check_edge_finite_difference::<$analytic>($fixture);
            }

            #[test]
            fn analytic_vs_dual() {
                $crate::edge_contract::check_edge_parity::<$analytic, $dual>(
                    $fixture,
                    $dual_fixture,
                );
            }

            #[test]
            fn graph_integration() {
                $crate::edge_contract::check_edge_graph_integration::<$analytic>($fixture);
            }
        }
    };
    (
        $name:ident,
        analytic = $analytic:ty,
        fixture = $fixture:expr
    ) => {
        mod $name {
            use super::*;

            #[test]
            fn contract() {
                $crate::edge_contract::check_edge_contract::<$analytic>($fixture);
            }

            #[test]
            fn finite_difference() {
                $crate::edge_contract::check_edge_finite_difference::<$analytic>($fixture);
            }

            #[test]
            fn graph_integration() {
                $crate::edge_contract::check_edge_graph_integration::<$analytic>($fixture);
            }
        }
    };
}
