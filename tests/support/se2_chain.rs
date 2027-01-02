#![allow(dead_code)]

use super::se2_chain_scope::rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
use super::se2_chain_scope::rlie::lie_types::groups::se2::SE2;
use super::se2_chain_scope::rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use super::se2_chain_scope::rlie::lie_types::matrix::SqMatrixTrait;
use super::se2_chain_scope::rlie::solvers::graph::Graph;
use super::se2_chain_scope::rlie::vertices::vertex::{LieVertex, VertexId};

#[derive(Clone, Copy, Debug)]
pub enum Se2PoseMode {
    /// Pose i is accumulated from identity by applying `step` i times.
    AccumulatedStep,
    /// Pose i is `exp([i, 0.1 * (i % 3), 0.02])`.
    IndexFormula,
}

#[derive(Clone, Copy, Debug)]
pub enum Se2MeasurementMode {
    /// Measurement is the true relative pose between consecutive truth poses.
    TruthRelative,
    /// Measurement is identity.
    Identity,
}

#[derive(Clone, Copy, Debug)]
pub struct Se2LoopClosure {
    pub info_scale: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Se2ChainOptions {
    pub n: usize,
    pub step: [f64; 3],
    pub pose_mode: Se2PoseMode,
    pub init_noise: Option<[f64; 3]>,
    pub measurement: Se2MeasurementMode,
    pub loop_closure: Option<Se2LoopClosure>,
    pub fixed_first: bool,
}

impl Se2ChainOptions {
    pub const fn new(n: usize) -> Self {
        Self {
            n,
            step: [1.0, 0.1, 0.05],
            pose_mode: Se2PoseMode::AccumulatedStep,
            init_noise: None,
            measurement: Se2MeasurementMode::TruthRelative,
            loop_closure: None,
            fixed_first: true,
        }
    }
}

pub const fn se2_problem_options() -> Se2ChainOptions {
    let mut opts = Se2ChainOptions::new(5);
    opts.init_noise = Some([0.2, -0.1, 0.15]);
    opts.loop_closure = Some(Se2LoopClosure { info_scale: 10.0 });
    opts
}

pub fn se2_chain_truth_and_odometry(
    opts: Se2ChainOptions,
) -> (Vec<ManifoldW<SE2>>, Vec<ManifoldW<SE2>>) {
    assert!(opts.n >= 2, "se2 chain needs at least 2 poses");
    let mut truth = Vec::with_capacity(opts.n);
    let mut p = ManifoldW::<SE2>::identity();
    for i in 0..opts.n {
        let pose = match opts.pose_mode {
            Se2PoseMode::AccumulatedStep => {
                if i > 0 {
                    p *= TangentW::<SE2>::na_new(opts.step).eexp();
                }
                p
            }
            Se2PoseMode::IndexFormula => {
                TangentW::<SE2>::na_new([i as f64, 0.1 * (i % 3) as f64, 0.02]).eexp()
            }
        };
        truth.push(pose);
    }
    let mut odom = Vec::with_capacity(opts.n - 1);
    for i in 1..opts.n {
        let meas = match opts.measurement {
            Se2MeasurementMode::TruthRelative => truth[i - 1].inverse() * truth[i],
            Se2MeasurementMode::Identity => ManifoldW::<SE2>::identity(),
        };
        odom.push(meas);
    }
    (truth, odom)
}

pub fn build_se2_chain_graph(opts: Se2ChainOptions) -> Graph {
    let (truth, odom) = se2_chain_truth_and_odometry(opts);
    let mut graph = Graph::default();

    for (i, &t) in truth.iter().enumerate().take(opts.n) {
        let fixed = opts.fixed_first && i == 0;
        let init = if fixed {
            t
        } else if let Some(noise) = opts.init_noise {
            t * TangentW::<SE2>::na_new(noise).eexp()
        } else {
            t
        };
        graph
            .insert_vertex(
                VertexId::<()>::from_raw(i),
                Box::new(LieVertex::<SE2>::new(init, !fixed)),
            )
            .unwrap();
    }

    let info = <SE2 as LieTrait>::JacobianT::identity();
    for (k, &meas) in odom.iter().enumerate() {
        let i = k + 1;
        graph
            .add_edge(BetweenSE2EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
            .unwrap();
    }

    if let Some(lc) = opts.loop_closure {
        let last = opts.n - 1;
        let meas = truth[0].inverse() * truth[last];
        graph
            .add_edge(
                BetweenSE2EdgeAnalytic::try_new_raw(meas, [0, last], info * lc.info_scale).unwrap(),
            )
            .unwrap();
    }

    graph
}

pub fn build_se2_problem() -> Graph {
    build_se2_chain_graph(se2_problem_options())
}
