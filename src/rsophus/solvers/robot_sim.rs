#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use core::f64;
use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

use nalgebra as na;

use crate::assert_no_nan;
use crate::rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::edge::BaseEdge;
use crate::rsophus::io::io::*;
use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::solvers::solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use rand::Rng;
use rand::prelude::*;

pub fn get_rand_point() -> PointW<SE3> {
    let mut rng = StdRng::seed_from_u64(0);
    <SE3 as LieTrait>::PointT::new(
        rng.random_range(0.0..10.0),
        rng.random_range(0.0..10.0),
        rng.random_range(0.0..10.0),
        1.0,
    )
    .into()
}

struct WorldModel3d {
    poses: Vec<(usize, ManifoldW<SE3>)>,
    landmark_points: Vec<PointW<SE3>>,
}

impl WorldModel3d {
    fn new() -> Self {
        let mut poses = Vec::<(usize, ManifoldW<SE3>)>::new();
        let mut x = TangentW::<SE3>::zeros().Exp();

        for i in 0..50 {
            poses.push((i, x));

            let t_delta: TangentW<SE3> = produceNoise(0.1, 0.1).transpose().into();
            let x_delta = t_delta.Exp();

            x *= x_delta;
        }

        let mut landmark_points = Vec::<(usize, PointW<SE3>)>::new();

        for i in 0..50 {
            let pt = get_rand_point();
            landmark_points.push((i, pt));
        }

        unimplemented!();
    }
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        rsophus::utils::{is_symetric, is_symetric_d},
    };

    use super::*;
    #[test]
    fn __() {}
}
