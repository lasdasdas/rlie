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
    fn try_compute_jacobians(
        &mut self,
        _v: &[&dyn VertexTrait],
    ) -> Result<(), crate::edges::edge::EdgeError> {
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
