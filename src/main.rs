extern crate ferris_says;

//extern crate nalgebra;
//use crate::sophus::SBase;

extern crate nalgebra;
use nalgebra as na;
use crate::sophus::LieCommonS;
use crate::sophus::LieCommon;
use crate::sophus::matrixsqroot;
use crate::sophus::inverseScalingSquaring;

mod sophus;

//use crate::sophus::A;

mod testing;

use ferris_says::say;
use std::io::{ stdout, BufWriter };
fn main() {
    let out = b"Hello fellow Rustaceans!";
    let width = 24;

    let mut writer = BufWriter::new(stdout());
    say(out, width, &mut writer).unwrap();
    let mut _ppt = na::SMatrix::<f64,2,2>::zeros().exp();
    let mut _qq = _ppt*2.0;
    //ppt.exp();
    let mut _prt = sophus::SE3::default();
    _prt.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();

    let mut mat_that  = _prt.get_that();
    let mut mat  = _prt.get_x();
    eprintln!("mat_that{mat_that:.4}");
    eprintln!("mat {mat:.4}");

    let inv = inverseScalingSquaring( na::convert(mat));
    eprintln!("inv {inv:.4}");

}

