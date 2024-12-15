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
    let mut _ppt = na::SMatrix::<f32,2,2>::zeros().exp();
    let mut _qq = _ppt*2.0;
    //ppt.exp();
    let mut _prt = sophus::SE3::default();
    _prt.data = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0].into();
    //_prt.set([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    println!("{}", _prt.get());
    //println!("{}", sophus::SE3::hat(_prt.get()));
    //println!("{}", sophus::SE3::hat(_prt.get()));

    let mut mat  = _prt.get_x();
    println!("original{}", mat);

    inverseScalingSquaring( mat);

    //let mat2 = matrixsroot(mat);
    //println!("{}", mat2);
    //println!("resquared{}", mat2*mat2);
    //println!("diff{}", mat2*mat2 - mat);









    //println!("{}", sophus::SE3::exp(sophus::SE3::hat(_prt.get())));
    //println!("{}", sophus::SE3::log(sophus::SE3::exp(sophus::SE3::hat(_prt.get()))));


    //let _b = na::OMatrix::<f32, na::Const<4>,na::Const<4>>::zeros();
    //let mut a = na::OMatrix::<f32, na::Const<4>,na::Const<1>>::zeros();
    //a[(0,0)] = 1.0;
    //a[(1,0)] = 0.0;
    //a[(2,0)] = 0.0;
    //a[(3,0)] = 1.0;

    //println!("{}", _prt.apply(a));

    //prt.exp(na::SMatrix::<f32, 4,4>::identity());
    

}

