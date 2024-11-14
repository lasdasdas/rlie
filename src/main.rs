extern crate ferris_says;

extern crate nalgebra;

use nalgebra as na;

mod sophus;

use ferris_says::say;
use std::io::{ stdout, BufWriter };
struct P{}
fn main() {
    let out = b"Hello fellow Rustaceans!";
    let width = 24;

    let mut writer = BufWriter::new(stdout());
    say(out, width, &mut writer).unwrap();
    sophus::fizzbuzz(50);
    let sph : sophus::LieStruct::<f32, 2,2,2> ;

}

