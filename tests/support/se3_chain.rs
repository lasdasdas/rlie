#![allow(dead_code)]

use super::se3_chain_scope::rlie::edges::impls::binary_lie_between::BetweenSE3EdgeAnalytic;
use super::se3_chain_scope::rlie::lie_types::groups::se3::SE3;
use super::se3_chain_scope::rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use super::se3_chain_scope::rlie::lie_types::matrix::SqMatrixTrait;
use super::se3_chain_scope::rlie::solvers::graph::Graph;
use super::se3_chain_scope::rlie::vertices::vertex::{LieVertex, VertexId};

#[derive(Clone, Copy, Debug)]
pub struct Se3LoopClosure {
    pub info_scale: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Se3ChainOptions {
    pub n: usize,
    pub step: [f64; 6],
    pub init_noise: Option<[f64; 6]>,
    pub loop_closure: Option<Se3LoopClosure>,
    pub fixed_first: bool,
}

impl Se3ChainOptions {
    pub const fn new(n: usize) -> Self {
        Self {
            n,
            step: [0.2, -0.1, 0.3, 0.05, 0.02, -0.03],
            init_noise: None,
            loop_closure: None,
            fixed_first: true,
        }
    }
}

pub fn build_se3_chain_graph(opts: Se3ChainOptions) -> Graph {
    assert!(opts.n >= 2, "se3 chain needs at least 2 poses");
    let mut graph = Graph::default();
    let mut truth = Vec::with_capacity(opts.n);

    let mut p = ManifoldW::<SE3>::identity();
    truth.push(p);
    for _ in 1..opts.n {
        p *= TangentW::<SE3>::na_new(opts.step).eexp();
        truth.push(p);
    }

    for (i, &t) in truth.iter().enumerate().take(opts.n) {
        let fixed = opts.fixed_first && i == 0;
        let init = if fixed {
            t
        } else if let Some(noise) = opts.init_noise {
            t * TangentW::<SE3>::na_new(noise).eexp()
        } else {
            t
        };
        graph
            .insert_vertex(
                VertexId::<()>::from_raw(i),
                Box::new(LieVertex::<SE3>::new(init, !fixed)),
            )
            .unwrap();
    }

    let info = <SE3 as LieTrait>::JacobianT::identity();
    for i in 1..opts.n {
        let meas = truth[i - 1].inverse() * truth[i];
        graph
            .add_edge(BetweenSE3EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
            .unwrap();
    }

    if let Some(lc) = opts.loop_closure {
        let last = opts.n - 1;
        let meas = truth[0].inverse() * truth[last];
        graph
            .add_edge(
                BetweenSE3EdgeAnalytic::try_new_raw(meas, [0, last], info * lc.info_scale).unwrap(),
            )
            .unwrap();
    }

    graph
}

pub fn build_se3_problem() -> Graph {
    let mut opts = Se3ChainOptions::new(4);
    opts.init_noise = Some([0.05, -0.02, 0.03, 0.01, -0.01, 0.02]);
    opts.loop_closure = Some(Se3LoopClosure { info_scale: 1.0 });
    build_se3_chain_graph(opts)
}
