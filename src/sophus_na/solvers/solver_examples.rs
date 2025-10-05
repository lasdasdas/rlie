#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
extern crate nalgebra;
use crate::sophus::sophus_base::*;
use crate::sophus_na::lie_types::se3::SE3;

use crate::sophus_na::lie_types::se3::*;
use crate::sophus_na::solvers::solver_base::*;
use crate::sophus_na::utils::produceNoise;
use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};
use nalgebra as na;
use rand::prelude::*;

#[cfg(test)]
mod test2 {

    use crate::sophus_na::lie_types::se3::SE3;

    use crate::sophus_na::lie_types::se3::*;
    use crate::sophus_na::solvers::dense_traits::*;
    use crate::sophus_na::solvers::solver_base::*;
    use crate::sophus_na::solvers::sparse_traits::*;
    use crate::sophus_na::utils::produceNoiseGen;
    use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};
    use nalgebra as na;

    #[ignore = "expensive to run"]
    #[test]
    fn solversample_all() {
        solversample_na();
        solversample_h_na();
        solversample_faer();
    }
}
