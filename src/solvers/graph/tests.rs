use super::*;
use crate::edges::edge::{ComputeJacobianTrait, EdgeError, EdgeEvaluateTrait, EdgeTraitBase};
use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
use crate::edges::impls::unary_lie::UnaryEdgeAnalytic;
use crate::kernels::Kernel;
use crate::lie_types::groups::se2::SE2;
use crate::lie_types::groups::se3::SE3;
use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use crate::lie_types::matrix::{DMatrixViewF64Dyn, RealNorm, SqMatrixTrait};
use crate::vertices::vertex::{LieVertex, SE2Vertex, VertexMeta, VertexTrait};

#[test]
fn add_vertex_rejects_duplicate_id() {
    let mut g = Graph::default();
    g.insert_vertex(
        VertexId::<SE2Vertex>::from_raw(1),
        Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
    )
    .unwrap();
    let err = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(1),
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
        (v0, VertexId::from_raw(99usize)),
        <SE2 as LieTrait>::JacobianT::identity(),
    )
    .unwrap();
    let err = g
        .insert_edge(EdgeId::<()>::from_raw(7), Box::new(edge))
        .unwrap_err();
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
    // Use raw constructor to intentionally build a wrong-typed edge for graph validation.
    let edge = UnaryEdgeAnalytic::<SE2>::try_new_raw(
        ManifoldW::<SE2>::identity(),
        [v0.into()],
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
        } if vertex == {
            let id: usize = v0.into();
            id
        } => {}
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn insert_vertex_rejects_payload_type_mismatch() {
    let mut g = Graph::default();
    let err = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(1),
            Box::new(LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), true)),
        )
        .unwrap_err();
    match err {
        GraphError::VertexPayloadTypeMismatch {
            id,
            expected,
            actual,
        } => {
            assert_eq!(id, 1);
            assert!(!expected.is_empty());
            assert!(
                actual.contains("SE3")
                    || actual.contains("LieVertex")
                    || actual.contains("BaseVertex")
            );
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn vertex_typed_access_returns_none_on_type_mismatch_but_erased_works() {
    let mut g = Graph::default();
    let id = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let wrong: VertexId<LieVertex<SE3>> = VertexId::from_raw(id.as_usize());
    assert!(g.vertex(wrong).is_none());
    assert!(g.vertex_mut(wrong).is_none());
    assert!(g.vertex(VertexId::<()>::from_raw(id.as_usize())).is_some());
    assert!(g.vertex_raw(id.as_usize()).is_some());
}

#[test]
fn try_vertex_reports_missing_and_type_mismatch() {
    let mut g = Graph::default();
    let id = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let missing: VertexId<SE2Vertex> = VertexId::from_raw(999);
    let err = match g.try_vertex(missing) {
        Ok(_) => panic!("expected missing vertex"),
        Err(err) => err,
    };
    assert_eq!(err, GraphError::UnknownVertex { id: 999 });

    let wrong: VertexId<LieVertex<SE3>> = VertexId::from_raw(id.as_usize());
    let err = match g.try_vertex(wrong) {
        Ok(_) => panic!("expected type mismatch"),
        Err(err) => err,
    };
    match err {
        GraphError::VertexPayloadTypeMismatch { id: got, .. } => assert_eq!(got, id.as_usize()),
        other => panic!("unexpected error: {other:?}"),
    }

    let err = match g.try_vertex_mut(wrong) {
        Ok(_) => panic!("expected type mismatch"),
        Err(err) => err,
    };
    match err {
        GraphError::VertexPayloadTypeMismatch { id: got, .. } => assert_eq!(got, id.as_usize()),
        other => panic!("unexpected error: {other:?}"),
    }

    let v = g.try_vertex(id).unwrap();
    assert!(v.is_optimizable());
    let v = g.try_vertex_mut(id).unwrap();
    assert!(v.is_optimizable());
}

#[test]
fn try_vertex_mut_reports_missing_and_mutates() {
    let mut g = Graph::default();
    let id = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();

    let missing: VertexId<SE2Vertex> = VertexId::from_raw(999);
    let err = match g.try_vertex_mut(missing) {
        Ok(_) => panic!("expected missing vertex"),
        Err(err) => err,
    };
    assert_eq!(err, GraphError::UnknownVertex { id: 999 });
    assert!(g.vertex(missing).is_none());
    assert!(g.vertex_mut(missing).is_none());

    let wrong: VertexId<LieVertex<SE3>> = VertexId::from_raw(id.as_usize());
    assert!(g.vertex(wrong).is_none());
    assert!(g.vertex_mut(wrong).is_none());

    g.try_vertex_mut(id).unwrap().optimizable(false);
    assert!(!g.try_vertex(id).unwrap().is_optimizable());
}

#[test]
fn update_delta_validates_length_and_nonfinite() {
    let mut g = Graph::default();
    g.add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let err = g
        .update_delta(&nalgebra::DVector::from_vec(vec![0.0, 0.0]))
        .unwrap_err();
    assert_eq!(
        err,
        GraphError::DimensionMismatch {
            expected: 3,
            actual: 2
        }
    );

    let err = g
        .update_delta(&nalgebra::DVector::from_vec(vec![0.0, f64::NAN, 0.0]))
        .unwrap_err();
    match err {
        GraphError::NonFinite { message } => assert!(message.contains("non-finite delta")),
        other => panic!("unexpected error: {other:?}"),
    }
}

fn se2_state(g: &Graph, id: VertexId<SE2Vertex>) -> na::Matrix3<f64> {
    g.try_vertex(id).unwrap().data.as_inner().clone()
}

#[test]
fn update_delta_failure_leaves_all_vertices_unchanged() {
    let mut g = Graph::default();
    let id0 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let id1 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let before = (se2_state(&g, id0), se2_state(&g, id1));

    let err = g
        .update_delta(&nalgebra::DVector::from_vec(vec![
            0.0,
            0.0,
            0.0,
            f64::NAN,
            0.0,
            0.0,
        ]))
        .unwrap_err();
    match err {
        GraphError::NonFinite { message } => assert!(message.contains("vertex 2")),
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(se2_state(&g, id0), before.0);
    assert_eq!(se2_state(&g, id1), before.1);
}

#[test]
fn update_delta_skips_fixed_vertex_values_but_keeps_layout_offset() {
    let mut g = Graph::default();
    let fixed = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
        .unwrap();
    let free = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();

    g.update_delta(&nalgebra::DVector::from_vec(vec![
        f64::NAN,
        0.0,
        0.0,
        0.1,
        0.2,
        0.3,
    ]))
    .unwrap();

    assert_eq!(
        se2_state(&g, fixed),
        ManifoldW::<SE2>::identity().as_inner().clone()
    );
    let expected = ManifoldW::<SE2>::identity() * TangentW::<SE2>::na_new([0.1, 0.2, 0.3]).eexp();
    assert!(
        (g.try_vertex(free).unwrap().data * expected.inverse())
            .log()
            .norm_f64()
            < 1e-12
    );
}

#[test]
fn backup_into_and_update_delta_roundtrip_rollback() {
    let mut g = Graph::default();
    let id = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let before = se2_state(&g, id);
    let mut backup = VertexStateBackup::default();
    g.backup_into(&mut backup);
    g.update_delta(&nalgebra::DVector::from_vec(vec![0.1, -0.2, 0.3]))
        .unwrap();
    assert_ne!(se2_state(&g, id), before);
    g.restore_from_backup(&backup);
    assert_eq!(se2_state(&g, id), before);
}

#[test]
fn backup_and_update_delta_roundtrips_rollback_and_invalid_delta() {
    let mut g = Graph::default();
    let id0 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let id1 = g
        .add_vertex(SE2Vertex::new(
            TangentW::<SE2>::na_new([0.2, -0.1, 0.05]).eexp(),
            true,
        ))
        .unwrap();
    let before = (se2_state(&g, id0), se2_state(&g, id1));

    let mut backup = VertexStateBackup::default();
    g.backup_and_update_delta(
        &nalgebra::DVector::from_vec(vec![0.1, 0.0, 0.0, -0.2, 0.3, 0.0]),
        &mut backup,
    )
    .unwrap();
    assert_ne!(se2_state(&g, id0), before.0);
    assert_ne!(se2_state(&g, id1), before.1);

    g.restore_from_backup(&backup);
    assert_eq!(se2_state(&g, id0), before.0);
    assert_eq!(se2_state(&g, id1), before.1);

    // Invalid deltas must leave vertices unchanged and clear any stale backup.
    let err = g
        .backup_and_update_delta(
            &nalgebra::DVector::from_vec(vec![0.0, 0.0, 0.0, f64::INFINITY, 0.0, 0.0]),
            &mut backup,
        )
        .unwrap_err();
    assert!(matches!(err, GraphError::NonFinite { .. }));
    g.restore_from_backup(&backup);
    assert_eq!(se2_state(&g, id0), before.0);
    assert_eq!(se2_state(&g, id1), before.1);

    let err = g
        .backup_and_update_delta(&nalgebra::DVector::from_vec(vec![0.0]), &mut backup)
        .unwrap_err();
    assert!(matches!(err, GraphError::DimensionMismatch { .. }));
    assert_eq!(se2_state(&g, id0), before.0);
    assert_eq!(se2_state(&g, id1), before.1);
}

#[test]
fn apply_deltas_reports_missing_vertex() {
    let mut g = Graph::default();
    let mut deltas = std::collections::HashMap::new();
    deltas.insert(42usize, nalgebra::DVector::from_vec(vec![0.0, 0.0, 0.0]));
    let err = g.apply_deltas(&deltas).unwrap_err();
    assert_eq!(err, GraphError::UnknownVertex { id: 42 });
}

#[test]
fn apply_deltas_reports_dimension_mismatch_and_nonfinite() {
    let mut g = Graph::default();
    let id = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let mut deltas = std::collections::HashMap::new();
    deltas.insert(id.as_usize(), nalgebra::DVector::from_vec(vec![0.0, 1.0]));
    let err = g.apply_deltas(&deltas).unwrap_err();
    assert_eq!(
        err,
        GraphError::DimensionMismatch {
            expected: 3,
            actual: 2
        }
    );

    let mut deltas = std::collections::HashMap::new();
    deltas.insert(
        id.as_usize(),
        nalgebra::DVector::from_vec(vec![f64::INFINITY, 0.0, 0.0]),
    );
    let err = g.apply_deltas(&deltas).unwrap_err();
    match err {
        GraphError::NonFinite { message } => assert!(message.contains("non-finite delta")),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn insert_raw_reports_id_overflow() {
    let mut g = Graph::default();
    let err = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(usize::MAX),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap_err();
    assert_eq!(err, GraphError::IdOverflow { id: usize::MAX });

    let v0 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
        .unwrap();
    let edge = UnaryEdgeAnalytic::<SE2>::try_new(
        ManifoldW::<SE2>::identity(),
        (v0,),
        <SE2 as LieTrait>::JacobianT::identity(),
    )
    .unwrap();
    let err = g
        .insert_edge(EdgeId::<()>::from_raw(usize::MAX), Box::new(edge))
        .unwrap_err();
    assert_eq!(err, GraphError::IdOverflow { id: usize::MAX });
}

#[test]
fn validate_reports_missing_vertex() {
    let mut g = Graph::default();
    let edge = UnaryEdgeAnalytic::<SE2>::try_new(
        ManifoldW::<SE2>::identity(),
        (VertexId::from_raw(42usize),),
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
            VertexId::<SE2Vertex>::from_raw(10),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
    let v20 = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(20),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), false)),
        )
        .unwrap();
    let v30 = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(30),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
    let layout = g.vertex_layout().unwrap();
    assert_eq!(
        layout.ids,
        vec![v10.as_usize(), v20.as_usize(), v30.as_usize()]
    );
    assert_eq!(layout.dim(v10.as_usize()), Some(3));
    assert_eq!(layout.dim(v20.as_usize()), Some(3));
    assert_eq!(layout.dim(v30.as_usize()), Some(3));
    assert_eq!(layout.offset(v10.as_usize()), Some(0));
    assert_eq!(layout.offset(v20.as_usize()), Some(3));
    assert_eq!(layout.offset(v30.as_usize()), Some(6));
    assert_eq!(layout.total_dof, 9);
    let sub = g.layout_for_ids([v30.as_usize(), v10.as_usize()]).unwrap();
    assert_eq!(sub.ids, vec![v30.as_usize(), v10.as_usize()]);
    assert_eq!(sub.offset(v30.as_usize()), Some(0));
    assert_eq!(sub.offset(v10.as_usize()), Some(3));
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
                (v0, v1),
                <SE2 as LieTrait>::JacobianT::identity(),
            )
            .unwrap(),
        )
        .unwrap();
    let e1 = g
        .add_edge(
            BetweenSE2EdgeAnalytic::try_new(
                TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                (v0, v1),
                <SE2 as LieTrait>::JacobianT::identity(),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(
        g.factor_ids_touching(v0),
        vec![e0.as_usize(), e1.as_usize()]
    );
    g.remove_edge(e0).unwrap();
    assert_eq!(g.factor_ids_touching(v0), vec![e1.as_usize()]);
    let copy = g.clone();
    assert_eq!(copy.factor_ids_touching(v1), vec![e1.as_usize()]);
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

    fn get_linear_term(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        na::DVector::zeros(self.hessian.nrows())
    }
}

impl ComputeJacobianTrait for LinearTestFactor {
    fn try_compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) -> Result<(), EdgeError> {
        Ok(())
    }
}

impl EdgeTraitBase for LinearTestFactor {
    fn vertices(&self) -> &[usize] {
        &self.vertices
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

    fn try_get_jacobian(&self, _idx: usize) -> Result<DMatrixViewF64Dyn<'_>, EdgeError> {
        Ok(self.identity.as_view())
    }

    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.hessian.clone()
    }

    fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, EdgeError> {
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
            VertexId::<SE2Vertex>::from_raw(10),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
    let v1 = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(20),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
    let v2 = g
        .insert_vertex(
            VertexId::<SE2Vertex>::from_raw(30),
            Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), true)),
        )
        .unwrap();
    let e0 = g
        .insert_edge(
            EdgeId::<()>::from_raw(5),
            Box::new(
                BetweenSE2EdgeAnalytic::try_new(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    (v0, v1),
                    <SE2 as LieTrait>::JacobianT::identity(),
                )
                .unwrap(),
            ),
        )
        .unwrap();
    let e1 = g
        .insert_edge(
            EdgeId::<()>::from_raw(9),
            Box::new(
                BetweenSE2EdgeAnalytic::try_new(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    (v1, v2),
                    <SE2 as LieTrait>::JacobianT::identity(),
                )
                .unwrap(),
            ),
        )
        .unwrap();
    let lin = g
        .insert_edge(
            EdgeId::<()>::from_raw(11),
            Box::new(LinearTestFactor {
                vertices: vec![v0.as_usize()],
                hessian: na::DMatrix::identity(3, 3),
                identity: na::DMatrix::identity(3, 3),
            }),
        )
        .unwrap();

    let without_linear = g.without_linear_factors().unwrap();
    assert_eq!(
        without_linear.factor_ids(),
        vec![e0.as_usize(), e1.as_usize()]
    );
    assert_eq!(without_linear.factor_ids_touching(v0), vec![e0.as_usize()]);
    assert_eq!(
        without_linear.factor_ids_touching(v1),
        vec![e0.as_usize(), e1.as_usize()]
    );
    assert!(without_linear.factor(lin).is_none());

    let vars: HashSet<usize> = [v0.as_usize(), v1.as_usize()].into_iter().collect();
    let sub = g.subgraph(&vars, &[]).unwrap();
    assert_eq!(sub.variable_ids(), vec![v0.as_usize(), v1.as_usize()]);
    assert_eq!(sub.factor_ids(), vec![e0.as_usize()]);
    assert_eq!(sub.factor_ids_touching(v0), vec![e0.as_usize()]);
    assert_eq!(sub.factor_ids_touching(v1), vec![e0.as_usize()]);

    let sub_with_extra = g.subgraph(&vars, &[lin.as_usize()]).unwrap();
    assert_eq!(
        sub_with_extra.factor_ids(),
        vec![e0.as_usize(), lin.as_usize()]
    );
    assert_eq!(
        sub_with_extra.factor_ids_touching(v0),
        vec![e0.as_usize(), lin.as_usize()]
    );
}

#[test]
fn graph_is_send_sync_for_parallel_jacobian_boundary() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<super::Graph>();
}

#[test]
fn non_send_sync_kernel_can_be_used_outside_graph_storage() {
    use std::rc::Rc;
    struct LocalKernel {
        _marker: Rc<()>,
    }
    impl Kernel for LocalKernel {
        fn weight(&self, chi2: f64) -> f64 {
            1.0 / (1.0 + chi2)
        }
        fn rho(&self, chi2: f64) -> f64 {
            chi2
        }
    }
    let k = LocalKernel {
        _marker: Rc::new(()),
    };
    assert_eq!(Kernel::weight(&k, 0.0), 1.0);
}

#[test]
fn bayes_solver_dogleg_handles_linear_marginal_factors() {
    use crate::edges::edge::BoxedEdge;
    use crate::solvers::bayes_solver::solver::BayesSolver;
    use crate::solvers::solver_traits::DoglegOpts;
    use crate::vertices::vertex::BoxedVertex;

    let mut g = Graph::default();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    let m1 = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let m2 = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let loop_meas = TangentW::<SE2>::na_new([2.0, 0.0, 0.0]).eexp();

    let mut solver = BayesSolver::new(&mut g).unwrap();
    solver
        .update(
            vec![
                (
                    1,
                    Box::new(SE2Vertex::new(ManifoldW::<SE2>::identity(), false)) as BoxedVertex,
                ),
                (
                    2,
                    Box::new(SE2Vertex::new(
                        TangentW::<SE2>::na_new([0.1, -0.05, 0.02]).eexp(),
                        true,
                    )),
                ),
            ],
            vec![
                Box::new(BetweenSE2EdgeAnalytic::try_new_raw(m1, [1, 2], info).unwrap())
                    as BoxedEdge,
            ],
        )
        .unwrap();
    solver
        .update(
            vec![(
                3,
                Box::new(SE2Vertex::new(
                    TangentW::<SE2>::na_new([2.1, 0.2, -0.1]).eexp(),
                    true,
                )),
            )],
            vec![
                Box::new(BetweenSE2EdgeAnalytic::try_new_raw(m2, [2, 3], info).unwrap())
                    as BoxedEdge,
                Box::new(BetweenSE2EdgeAnalytic::try_new_raw(loop_meas, [1, 3], info).unwrap())
                    as BoxedEdge,
            ],
        )
        .unwrap();

    let has_linear = solver.graph().factor_ids().into_iter().any(|id| {
        solver
            .graph()
            .factor_raw(id)
            .is_some_and(|e| e.is_linear_factor())
    });
    assert!(
        has_linear,
        "test setup should produce linear/marginal factors in Bayes graph"
    );

    let chi_before = solver.graph().chi2().unwrap();
    let res = solver.solve_dogleg(DoglegOpts::default()).unwrap();
    assert!(res.chi.is_finite());
    assert!(res.err.is_finite());
    assert!(res.chi <= chi_before + 1e-6);
    assert!(solver.graph().chi2().unwrap().is_finite());
}

#[test]
fn for_each_linearized_factor_visits_in_id_order_and_stops_on_error() {
    let mut g = Graph::default();
    let v0 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
        .unwrap();
    let v1 = g
        .add_vertex(SE2Vertex::new(
            TangentW::<SE2>::na_new([0.2, 0.0, 0.0]).eexp(),
            true,
        ))
        .unwrap();
    let v2 = g
        .add_vertex(SE2Vertex::new(
            TangentW::<SE2>::na_new([0.4, 0.0, 0.0]).eexp(),
            true,
        ))
        .unwrap();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    let meas = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let edge_a = BetweenSE2EdgeAnalytic::try_new(meas, (v1, v2), info).unwrap();
    let edge_b = BetweenSE2EdgeAnalytic::try_new(meas, (v0, v1), info).unwrap();
    // Insert out of id order: 9 first, then 3.
    g.insert_edge(EdgeId::<()>::from_raw(9), Box::new(edge_a))
        .unwrap();
    g.insert_edge(EdgeId::<()>::from_raw(3), Box::new(edge_b))
        .unwrap();

    let mut visited = Vec::new();
    let result: Result<(), GraphError> = g.for_each_linearized_factor(|id, edge, verts| {
        assert!(edge.is_linearized());
        assert_eq!(verts.len(), edge.vertices().len());
        visited.push(id);
        Ok(())
    });
    result.unwrap();
    assert_eq!(visited, vec![3, 9]);
    g.compute_all_jacobians().unwrap();

    let mut seen = Vec::new();
    let stopped: Result<(), GraphError> = g.for_each_linearized_factor(|id, _, _| {
        seen.push(id);
        if id == 3 {
            Err(GraphError::Invariant {
                message: "stop".to_string(),
            })
        } else {
            Ok(())
        }
    });
    assert!(stopped.is_err());
    assert_eq!(seen, vec![3]);
}

#[test]
fn chi2_and_residual_norm_match_separate_passes_with_robust_kernel() {
    use crate::kernels::huber::Huber;

    let mut g = Graph::default();
    let v0 = g
        .add_vertex(LieVertex::<SE2>::new(ManifoldW::<SE2>::identity(), false))
        .unwrap();
    let v1 = g
        .add_vertex(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.8, -0.2, 0.1]).eexp(),
            true,
        ))
        .unwrap();
    let v2 = g
        .add_vertex(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([1.7, 0.3, -0.2]).eexp(),
            true,
        ))
        .unwrap();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    let mut e1 = BetweenSE2EdgeAnalytic::try_new_raw(
        TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
        [v0.as_usize(), v1.as_usize()],
        info,
    )
    .unwrap();
    e1.set_kernel(Some(std::sync::Arc::new(Huber::try_new(0.5).unwrap())));
    g.add_edge(e1).unwrap();
    g.add_edge(
        BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([1.0, 0.1, 0.0]).eexp(),
            [v1.as_usize(), v2.as_usize()],
            info,
        )
        .unwrap(),
    )
    .unwrap();

    let chi2 = g.chi2().unwrap();
    let err = g.residual().unwrap().norm();
    let (combined_chi2, combined_err) = g.chi2_and_residual_norm().unwrap();
    assert!((combined_chi2 - chi2).abs() <= 1e-12);
    assert!((combined_err - err).abs() <= 1e-12);
}

#[test]
fn linear_factor_count_tracks_insert_remove_clone_and_filtering() {
    let mut g = Graph::default();
    let v0 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let v1 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
        .unwrap();
    let e = g
        .add_edge(
            BetweenSE2EdgeAnalytic::try_new(
                TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                (v0, v1),
                <SE2 as LieTrait>::JacobianT::identity(),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(g.linear_factor_count, 0);

    let linear = g
        .insert_edge(
            EdgeId::<()>::from_raw(99),
            Box::new(LinearTestFactor {
                vertices: vec![v0.as_usize()],
                hessian: na::DMatrix::identity(3, 3),
                identity: na::DMatrix::identity(3, 3),
            }),
        )
        .unwrap();
    assert_eq!(g.linear_factor_count, 1);
    assert_eq!(g.clone().linear_factor_count, 1);
    assert_eq!(g.without_linear_factors().unwrap().linear_factor_count, 0);

    let chi2 = g.chi2().unwrap();
    let residual_norm = g.residual().unwrap().norm();
    let (combined_chi2, combined_err) = g.chi2_and_residual_norm().unwrap();
    assert!((combined_chi2 - chi2).abs() <= 1e-12);
    assert!((combined_err - residual_norm).abs() <= 1e-12);

    g.remove_edge(linear).unwrap();
    assert_eq!(g.linear_factor_count, 0);
    assert!(g.factor(e).is_some());
    let (combined_chi2, combined_err) = g.chi2_and_residual_norm().unwrap();
    assert!((combined_chi2 - g.chi2().unwrap()).abs() <= 1e-12);
    assert!((combined_err - g.residual().unwrap().norm()).abs() <= 1e-12);
}
