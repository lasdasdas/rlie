extern crate ferris_says;

//extern crate nalgebra;
//use crate::sophus::SBase;

extern crate nalgebra;
use nalgebra as na;


mod sophus;
use crate::sophus::LieCommon;

//use crate::sophus::A;

mod testing;

use ferris_says::say;
use std::io::{ stdout, BufWriter };
fn main() {
    let out = b"Hello fellow Rustaceans!";
    let width = 24;

    let mut writer = BufWriter::new(stdout());
    say(out, width, &mut writer).unwrap();
    let _pp = sophus::A::default();
    let mut prt = sophus::PP::default();
    prt.exp(na::SMatrix::<f32, 4,4>::identity());
    

}

