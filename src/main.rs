extern crate ferris_says;
extern crate nalgebra;

mod sophus;
mod nalgebra_lie;
mod testing;
mod sophus_na;
mod sophus_functor;

use crate::sophus::LieCommon;
use crate::nalgebra_lie::generic_log;

use nalgebra as na;
use ferris_says::say;
use std::io::{ stdout, BufWriter };

fn main() {
    let out = b"Hello fellow Rustaceans!";
    let width = 24;

    let mut writer = BufWriter::new(stdout());
    say(out, width, &mut writer).unwrap();
    let mut _ppt = na::SMatrix::<f64,2,2>::zeros().exp();
    let mut _qq = _ppt*2.0;


    let mut _prt = sophus_na::SE3::default();
    _prt.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();

    let mat_adj  = _prt.adjoint_matrix();
    let mat  = _prt.get_x();
    eprintln!("mat_adj{mat_adj:.4}");
    eprintln!("mat {mat:.4}");

    let inv = generic_log( na::convert(mat));
    eprintln!("inv {inv:.4}");

    //sophus_na::fnas2();






    

}

