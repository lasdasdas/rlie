#![allow(dead_code)]

use std::collections::BTreeMap;
use std::marker::PhantomData;

use rand::RngExt;
use rand_distr::num_traits::Inv;

use super::robot_sim_scope::rlie::edges::edge::BoxedEdge;
use super::robot_sim_scope::rlie::edges::impls::binary_lie_between::BetweenEdgeAnalytic;
use super::robot_sim_scope::rlie::edges::impls::pt_lie::*;
use super::robot_sim_scope::rlie::edges::impls::unary_lie::*;
use super::robot_sim_scope::rlie::lie_types::groups::se2::SE2;
use super::robot_sim_scope::rlie::lie_types::groups::se3::SE3;
use super::robot_sim_scope::rlie::lie_types::groups::so3::SO3;
use super::robot_sim_scope::rlie::lie_types::lie::*;
use super::robot_sim_scope::rlie::lie_types::matrix::*;
use super::robot_sim_scope::rlie::na::types::*;
use super::robot_sim_scope::rlie::solvers::graph::Graph;
use super::robot_sim_scope::rlie::solvers::noise::try_sample_normal;
use super::robot_sim_scope::rlie::vertices::vertex::{
    BoxedVertex, DynVertexId, EdgeId, LieVertex, PointLieVertex, VertexId,
};

#[path = "gauge.rs"]
pub mod gauge;
#[path = "graph_build.rs"]
pub mod graph_build;

#[allow(unused_imports)]
pub use gauge::{min_gauge_vertex_id, pin_min_vertex_gauge};
#[allow(unused_imports)]
pub use graph_build::build_graph;

pub trait RandTangentProvider<T: LieTrait> {
    #[must_use]
    fn rand_tangent_0(sigma_t: f64, sigma_r: f64) -> TangentW<T> {
        Self::rand_tangent(0.0, 0.0, sigma_t, sigma_r)
    }
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<T>;
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<T>;
    fn info(mean_t: f64, sigma_t: f64) -> <T as LieTrait>::JacobianT;
    fn info_pt(mean_t: f64, sigma_t: f64) -> ActJacobianPointW<T>;
}
impl RandTangentProvider<Self> for SE3 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        TangentW::<Self>::new(OMatrixf::<f64, 6, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
        ))
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        PointW::<Self>::new(OMatrixf::<f64, 3, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
        ))
    }

    fn info(sigma_t: f64, sigma_r: f64) -> <Self as LieTrait>::JacobianT {
        let diagonal_elements = OVectorf::<f64, 6>::new(
            sigma_t.inv(),
            sigma_t.inv(),
            sigma_t.inv(),
            sigma_r.inv(),
            sigma_r.inv(),
            sigma_r.inv(),
        );
        OMatrixf::<f64, 6, 6>::from_diagonal(&diagonal_elements)
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        ActJacobianPointW::<Self>::new(diagonal_matrix)
    }
}

impl RandTangentProvider<Self> for SE2 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        TangentW::<Self>::new(OMatrixf::<f64, 3, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
        ))
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        PointW::<Self>::new(OMatrixf::<f64, 2, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
        ))
    }
    fn info(sigma_t: f64, sigma_r: f64) -> <Self as LieTrait>::JacobianT {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_r.inv());
        OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements)
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements = OVectorf::<f64, 2>::new(sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 2, 2>::from_diagonal(&diagonal_elements);
        ActJacobianPointW::<Self>::new(diagonal_matrix)
    }
}

impl RandTangentProvider<Self> for SO3 {
    fn rand_tangent(_mean_t: f64, mean_r: f64, _sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        TangentW::<Self>::new(OMatrixf::<f64, 3, 1>::new(
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
            try_sample_normal(mean_r, sigma_r).unwrap(),
        ))
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        PointW::<Self>::new(OMatrixf::<f64, 4, 1>::new(
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            try_sample_normal(mean_t, sigma_t).unwrap(),
            1.0,
        ))
    }
    fn info(_sigma_t: f64, sigma_r: f64) -> <Self as LieTrait>::JacobianT {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_r.inv(), sigma_r.inv(), sigma_r.inv());
        OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements)
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        ActJacobianPointW::<Self>::new(diagonal_matrix)
    }
}

pub struct SolverContainer {
    pub s: Graph,
    pub sbr: Graph,
}

pub struct SolverFactory<T: LieTrait> {
    pub sc: SolverContainer,
    _ph: PhantomData<T>,
}

impl<LieType> SolverFactory<LieType>
where
    LieType: LieTrait + RandTangentProvider<LieType> + Send + Sync + 'static,
    ManifoldW<LieType>: FromDMatrix + Send + Sync,
    PointW<LieType>: FromDMatrix + Send + Sync,
    TangentW<LieType>: FromDMatrix + Send + Sync,
    <LieType as LieTrait>::ManifoldT: SqMatrixTrait + Send + Sync + 'static,
    <LieType as LieTrait>::TangentT: Send + Sync + 'static,
    <LieType as LieTrait>::AlgebraT: Send + Sync + 'static,
    <LieType as LieTrait>::PointT: Send + Sync + 'static,
    <LieType as LieTrait>::JacobianT: ToDMatrix + Send + Sync + 'static,
    <LieType as LieTrait>::ActJacobianManifoldT: ToDMatrix + Send + Sync + 'static,
    <LieType as LieTrait>::ActJacobianPointT: ToDMatrix + Send + Sync + 'static,
    rlie::vertices::vertex::LieVertex<LieType>:
        rlie::edges::edge::VertexSpec + Clone + Send + Sync + 'static,
    rlie::vertices::vertex::PointLieVertex<LieType>:
        rlie::edges::edge::VertexSpec + Clone + Send + Sync + 'static,
    BetweenEdgeAnalytic<LieType>: rlie::edges::edge::EdgeTrait + Clone + Send + Sync + 'static,
    rlie::edges::impls::unary_lie::UnaryEdgeAnalytic<LieType>:
        rlie::edges::edge::EdgeTrait + Clone + Send + Sync + 'static,
    rlie::edges::impls::pt_lie::PointLieEdgeAnalytic<LieType>:
        rlie::edges::edge::EdgeTrait + Clone + Send + Sync + 'static,
{
    pub fn new_trajectory(num_poses: usize) -> Self {
        let mut s = Graph::default();
        let mut sbr = Graph::default();

        let x0 = ManifoldW::<LieType>::identity();

        let mut state_s = x0;
        let mut state_sbr = x0;
        let start = s.add_vertex(LieVertex::new(x0, false)).unwrap().as_usize() + 1;
        sbr.add_vertex(LieVertex::new(x0, false)).unwrap();
        for i in start..(num_poses + start) {
            let x_true = LieType::rand_tangent_0(1.4, 1e-1).eexp();
            state_sbr *= x_true;
            sbr.add_vertex(LieVertex::new(state_sbr, true)).unwrap();

            let x_meas = x_true * LieType::rand_tangent_0(1e-10, 1e-10).eexp();

            state_s *= x_meas;
            s.add_vertex(LieVertex::new(state_s, true)).unwrap();
            let be = BetweenEdgeAnalytic::<LieType>::try_new(
                x_meas,
                (VertexId::from_raw(i - 1), VertexId::from_raw(i)),
                LieType::JacobianT::identity(),
            )
            .unwrap();
            s.add_edge(be).unwrap();
        }

        Self {
            sc: SolverContainer { s, sbr },
            _ph: PhantomData::<LieType>,
        }
    }

    pub fn add_random_loop_closures(&mut self, num_loop_closures: usize) {
        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

        let mut rng = rand::rng();

        let vertex_ids: Vec<usize> = self
            .sc
            .sbr
            .vertices()
            .map(|(id, _)| id.as_usize())
            .collect();
        let n_vertices = vertex_ids.len();

        assert!(n_vertices > 2 * num_loop_closures);

        let mut inserted_lp_edges = 0;
        let max_attempts = num_loop_closures * 10;

        for _ in 0..max_attempts {
            if inserted_lp_edges >= num_loop_closures {
                break;
            }

            let idx_a = vertex_ids[rng.random_range(0..n_vertices)];
            let idx_b = vertex_ids[rng.random_range(0..n_vertices)];

            if idx_a.abs_diff(idx_b) < 5 {
                continue;
            }

            let pose_a = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx_a))
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to cast lie vertex")
                .data;
            let pose_b = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx_b))
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to cast lie vertex")
                .data;

            let relative_pose_true = pose_a.inverse() * pose_b;

            let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();
            let measurement = relative_pose_true * noise_exp;
            let information = LieType::info(sigma_t, sigma_r);

            let edge = BetweenEdgeAnalytic::try_new(
                measurement,
                (VertexId::from_raw(idx_a), VertexId::from_raw(idx_b)),
                information,
            )
            .unwrap();

            self.sc.s.add_edge(edge).unwrap();
            inserted_lp_edges += 1;
        }
    }
    pub fn add_unary_for_all(&mut self) {
        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

        let vertex_ids: Vec<usize> = self
            .sc
            .sbr
            .vertices()
            .map(|(id, _)| id.as_usize())
            .collect();

        for idx in vertex_ids {
            let true_pose = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx))
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to downcast vertex to SE3 type")
                .data;

            let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).eexp();

            let measurement = true_pose * noise_exp;

            let information = LieType::info(sigma_t, sigma_r);
            let edge =
                UnaryEdgeAnalytic::try_new(measurement, (VertexId::from_raw(idx),), information)
                    .unwrap();

            self.sc.s.add_edge(edge).unwrap();
        }
    }
    pub fn get_pose_vertices(&self) -> Vec<usize> {
        let all_vertices: Vec<usize> = self
            .sc
            .sbr
            .vertices()
            .map(|(id, _)| id.as_usize())
            .collect();
        let mut pose_vertices = Vec::<usize>::default();
        for idx in all_vertices {
            let v = self
                .sc
                .sbr
                .vertex(VertexId::<LieVertex<LieType>>::from_raw(idx))
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<LieType>>();

            if v.is_some() {
                pose_vertices.push(idx);
            }
        }
        pose_vertices
    }
    pub fn get_manifold(&self, id: usize) -> ManifoldW<LieType> {
        self.sc
            .sbr
            .vertex(VertexId::<LieVertex<LieType>>::from_raw(id))
            .expect("Vertex ID from keys must exist")
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .expect("Failed to downcast vertex to SE3 type")
            .data
    }
    pub fn add_vertex_observations(&mut self, n_landmarks: usize) {
        let sigma_t = 1e-1;
        let sigma_r = 1e-2;

        let pose_vertices = self.get_pose_vertices();
        let mut rng = rand::rng();

        for _ in 0..n_landmarks {
            let rand_i = rng.random_range(0..pose_vertices.len());
            let idx = pose_vertices[rand_i];

            let pt = LieType::rand_pt(10.0, 0.01);
            let pose = self.get_manifold(idx);
            let pt_global = pose * pt;

            let pt_global_meas = pt_global + LieType::rand_pt(sigma_t, sigma_r);

            self.sc
                .sbr
                .add_vertex(PointLieVertex::new(pt_global, true))
                .unwrap();
            let vertex_id = self
                .sc
                .s
                .add_vertex(PointLieVertex::new(pt_global_meas, true))
                .unwrap();

            #[allow(clippy::needless_range_loop)] // I am not doing iterator magic for this
            for j in rand_i.saturating_sub(5)..(rand_i + 5).min(pose_vertices.len()) {
                let local_idx = pose_vertices[j];

                let pose_neighbor = self.get_manifold(local_idx);
                //TODO insert local measurement to base reference
                let pt_local = pose_neighbor.inverse() * pt_global;
                let pt_local_meas = pt_local + LieType::rand_pt(sigma_t, sigma_r);
                let information = LieType::info_pt(sigma_t, sigma_r);

                let be = PointLieEdgeAnalytic::<LieType>::try_new(
                    pt_local_meas,
                    (VertexId::from_raw(local_idx), vertex_id),
                    information,
                )
                .unwrap();

                self.sc.s.add_edge(be).unwrap();
            }
        }
    }
}

pub fn build_pinned_graph(
    vertices: impl IntoIterator<Item = (DynVertexId, BoxedVertex)>,
    edges: impl IntoIterator<Item = (EdgeId<()>, BoxedEdge)>,
) -> Graph {
    let mut graph = build_graph(vertices, edges);
    pin_min_vertex_gauge(&mut graph).unwrap();
    graph
}

pub fn rebuild_graph_with_solved_vertices(
    template: &Graph,
    solved_vertices: &BTreeMap<usize, BoxedVertex>,
    gauge_vertex: usize,
) -> Graph {
    let mut rebuilt = Graph::default();
    for (id, v) in template.vertices() {
        let id_usize = id.as_usize();
        let mut new_v = solved_vertices
            .get(&id_usize)
            .map_or_else(|| v.clone_as_box(), |solved| (*solved).clone());
        if id_usize == gauge_vertex {
            new_v.optimizable(false);
        }
        rebuilt.insert_vertex(id, new_v).unwrap();
    }
    for (id, e) in template.factors() {
        rebuilt.insert_edge(id, e.clone_as_box_edge()).unwrap();
    }
    rebuilt
}
