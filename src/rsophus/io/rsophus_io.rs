#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use std::env::current_dir;
use std::fs::{File, write};
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

extern crate nalgebra;
use nalgebra as na;

use crate::assert_no_nan;
use crate::rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::rsophus_edge::BaseEdge;
use crate::rsophus::lie_types::rsophus_lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::solvers::rsophus_solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::SillyTimer;
use crate::rsophus::vertices::rsophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

#[derive(Debug, PartialEq)]
pub enum ParseError {
    InvalidFormat,
    InvalidId(std::num::ParseIntError),
    InvalidFloat(std::num::ParseFloatError),
    IncorrectNumberOfFields,
    IncorrectFileParse,
}

pub trait Iter {
    // fn into_iterator(self) -> impl Iterator<Item = f64>;
    fn from_iterator(i: &[f64]) -> Self;
}

fn wrap_to_pi(angle: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
    const PI: f64 = std::f64::consts::PI;
    let mut result = angle.rem_euclid(TWO_PI);
    if result > PI {
        result -= TWO_PI;
    }
    result
}
impl Iter for ManifoldW<SE2> {
    #[rustfmt::skip]
    fn from_iterator(i: &[f64]) -> Self {

        let theta = wrap_to_pi(i[2]);
        let t = na::geometry::Translation2::new(i[0], i[1]);
        let r = na::geometry::UnitComplex::from_angle(theta);

        println!("homo");
        println!("costheea{}", theta.cos());
        println!("sintheta{}", theta.sin());
        let g = na::geometry::Isometry2::from_parts(t, r);
        println!("{}", g.to_matrix());
        ManifoldW::<SE2>::new(g.into())

    }
}

fn read_lines<P>(filename: P) -> io::Result<io::Lines<io::BufReader<File>>>
where
    P: AsRef<Path>,
{
    let file = File::open(filename)?;
    Ok(io::BufReader::new(file).lines())
}

pub trait IO {
    fn write(&self, index: &usize) -> String;
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError>;
}

pub fn parse_to_solver(path: String) -> Result<SolverBase, ParseError> {
    let mut s = SolverBase::default();
    println!("lines pre");
    let lines = match read_lines(path) {
        Ok(lines) => lines,
        Err(_e) => return Err(ParseError::IncorrectFileParse),
    };
    println!("lines post");

    let se3_re = Regex::new(r"^VERTEX_SE3:QUAT").unwrap();
    let se3se3edge_re = Regex::new(r"^EDGE_SE3:QUAT").unwrap();
    let se2_re = Regex::new(r"^VERTEX_SE2").unwrap();
    let se2se2edge_re = Regex::new(r"^EDGE_SE2").unwrap();

    let mut count = 0;

    for line in lines.into_iter() {
        count += 1;

        if count % 1000 == 0 {
            println!("{count}");
        }
        let line_v = match line {
            Ok(line_v) => line_v,
            Err(_e) => {
                println!("Failed at line: {count}");
                return Err(ParseError::IncorrectFileParse);
            }
        };

        if se3_re.is_match(&line_v) {
            let (i, v) = SE3Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        } else if se2_re.is_match(&line_v) {
            let (i, v) = SE2Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
            // if (i == 1) {
            //     println!("vdata {}", v.data.as_inner());
            //     panic!();
            // }
        } else if se3se3edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE3SE3::read(line_v.as_str())?;
            s.add_edge(*e);
        } else if se2se2edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE2SE2::read(line_v.as_str())?;
            s.add_edge(*e);
        } else {
            println!("In line:{} {}", count, line_v.as_str());
            // panic!(
            //     "if you see this, probably there are types that are uncovered and your program will fail"
            // );
        }
    }

    Ok(s)
}

impl<T, MarkerT> IO for BaseVertex<ManifoldW<T>, MarkerT>
where
    T: LieTrait,
    ManifoldW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let id = c.next().unwrap().parse::<usize>().unwrap();

        let floats: Vec<f64> = (0..<T as LieTrait>::USIZE)
            .map(|_i| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        Ok((
            id,
            Box::<Self>::new(Self::new(ManifoldW::<T>::from_iterator(&floats), true)),
        ))
    }
}

impl<T, const V: usize, const R: usize, const S: usize, MarkerT> IO
    for BaseEdge<ManifoldW<T>, JacobianW<T>, V, MarkerT>
where
    T: LieTrait<ManifoldT = na::SMatrix<f64, S, S>, JacobianT = na::SMatrix<f64, R, R>> + Copy,
    ManifoldW<T>: Iter,
    T::TangentT: std::fmt::Display,
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }
    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let vertices: [usize; V] = (0..V)
            .map(|_| c.next().unwrap().parse::<usize>().unwrap())
            .collect::<Vec<usize>>()
            .try_into()
            .unwrap();

        let meas_f: Vec<f64> = (0..T::USIZE)
            .map(|_| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        let liemeas = ManifoldW::<T>::from_iterator(&meas_f);

        let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        let mut info_f = (0..info_size).map(|_| c.next().unwrap().parse::<f64>().expect(_s));

        let mut info = T::JacobianT::zeros();
        for i in 0..T::OSIZE {
            for j in i..T::OSIZE {
                let local = info_f.next().unwrap();
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        Ok((
            1,
            Box::<Self>::new(Self::new(liemeas, vertices, info.into())),
        ))
    }
}

impl<const V: usize, MarkerT> IO for BaseEdge<ManifoldW<SE2>, JacobianW<SE2>, V, MarkerT>
where
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }
    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let vertices: [usize; V] = (0..V)
            .map(|_| c.next().unwrap().parse::<usize>().unwrap())
            .collect::<Vec<usize>>()
            .try_into()
            .unwrap();

        let meas_f: Vec<f64> = (0..SE2::USIZE)
            .map(|_| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        let liemeas = ManifoldW::<SE2>::from_iterator(&meas_f);

        let info_size = (SE2::OSIZE * (SE2::OSIZE + 1)) / 2;
        let mut info_f = (0..info_size).map(|_| c.next().unwrap().parse::<f64>().expect(_s));

        let mut info = <SE2 as LieTrait>::JacobianT::zeros();
        for i in 0..SE2::OSIZE {
            for j in i..SE2::OSIZE {
                let local = info_f.next().unwrap();
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        Ok((
            1,
            Box::<Self>::new(Self::new(liemeas, vertices, info.into())),
        ))
    }
}
