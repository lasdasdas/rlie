extern crate nalgebra;

mod nalgebra_lie;
mod se3example;
mod sophus;
mod sophus_functor;
mod sophus_na;
mod sophus_solver;
mod testing;

use crate::nalgebra_lie::generic_log;
use crate::sophus::LieCommon;

use nalgebra as na;

fn main() {
    let mut _ppt = na::SMatrix::<f64, 2, 2>::zeros().exp();
    let mut _qq = _ppt * 2.0;

    let prt = sophus_na::SE3 {
        data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
    };
    let _mat = prt.get_x();
    let _mat_adj = prt.adjoint_matrix();
    let mat = prt.get_x();
    let _inv = generic_log(na::convert(mat));
}
