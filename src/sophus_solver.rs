#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use nalgebra as na;

use crate::sophus::{LieCommon, LieEdge, LieVertex};
use crate::sophus_na::SE3;

#[derive(Default)]
struct Solver {
    data: na::SMatrix<f64, 4, 4>,
    edges: Vec<Box<dyn LieEdge>>,
    vertices: Vec<Box<dyn LieVertex>>,
}

impl Solver {
    pub fn addVertex<T: LieVertex + 'static>(&mut self, in_: T) {
        let v = in_;
        self.vertices.push(Box::new(v));
    }
    pub fn addEdge<T: LieEdge + 'static>(&mut self, in_: T) {
        self.edges.push(Box::new(in_));
    }
    pub fn solve(&mut self) {}
}

fn useSE3(a: SE3) {
    println!("{:4}", a.get_x());
}

#[cfg(test)]
mod test2 {
    use super::*;

    #[test]
    fn ownershiptest() {
        let mut sol = Solver::default();

        let prt = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        };
        //Should not work?
        sol.addEdge(prt);
        useSE3(prt);
    }
}
