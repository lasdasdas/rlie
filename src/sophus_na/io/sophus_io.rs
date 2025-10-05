#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

extern crate nalgebra;
use nalgebra as na;

use crate::assert_no_nan;

use crate::sophus::sophus_base::{LieCommon, LieTypes};

use crate::sophus_na::lie_types::core::LieTrait;
use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use crate::sophus_na::edges::se2_se2::EdgeSE2SE2;
use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
use crate::sophus_na::edges::sophus_edge::BaseEdge;

use crate::sophus_na::lie_types::core::*;
use crate::sophus_na::lie_types::se2::SE2;
use crate::sophus_na::lie_types::se3::SE3;

use crate::sophus_na::solvers::solver_base::*;
use crate::sophus_na::utils::SillyTimer;

#[derive(Debug, PartialEq)]
pub enum ParseError {
    InvalidFormat,
    InvalidId(std::num::ParseIntError),
    InvalidFloat(std::num::ParseFloatError),
    IncorrectNumberOfFields,
    IncorrectFileParse,
}

trait Iter {
    // fn into_iterator(self) -> impl Iterator<Item = f64>;
    fn from_iterator(i: &[f64]) -> Self;
}

impl Iter for ManifoldW<SE2> {
    fn from_iterator(i: &[f64]) -> Self {
        TangentW::<SE2>::new(<SE2 as LieTrait>::TangentT::from_column_slice(i)).Exp()
    }
}

impl Iter for ManifoldW<SE3> {
    fn from_iterator(i: &[f64]) -> Self {
        <SE3 as LieTrait>::TangentT::from_column_slice(i)
            .to_tangent::<SE3>()
            .Exp()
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
    let lines = match read_lines(path) {
        Ok(lines) => lines,
        Err(_e) => return Err(ParseError::IncorrectFileParse),
    };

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
        } else if se3se3edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE3SE3::read(line_v.as_str())?;
            s.add_edge(*e);
        } else if se2se2edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE2SE2::read(line_v.as_str())?;
            s.add_edge(*e);
        } else {
            println!("In line:{} {}", count, line_v.as_str());
            panic!(
                "if you see this, probably there are types that are uncovered and your program will fail"
            );
        }
    }

    Ok(s)
}

impl<T, const RSIZE: usize, const USIZE: usize, MarkerT> IO
    for BaseVertex<ManifoldW<T>, RSIZE, USIZE, MarkerT>
where
    T: LieTrait + 'static,
    ManifoldW<T>: Iter,
    MarkerT: 'static + Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let id = c.next().unwrap().parse::<usize>().unwrap();

        let floats: Vec<f64> = (0..USIZE)
            .map(|_i| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        println!("Floats: {}", floats.len());

        Ok((
            id,
            Box::<Self>::new(Self::new(ManifoldW::<T>::from_iterator(&floats), true)),
        ))
    }
}

impl<T, const RSIZE: usize, const N: usize, const V: usize, MarkerT> IO
    for BaseEdge<ManifoldW<T>, RSIZE, N, V, MarkerT>
where
    T: LieTrait + Copy + 'static,
    ManifoldW<T>: Iter,
    T::TangentT: std::fmt::Display,
    MarkerT: 'static + Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }
    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let vertices: Vec<usize> = (0..V)
            .map(|_| c.next().unwrap().parse::<usize>().unwrap())
            .collect();

        let meas_f: Vec<f64> = (0..N)
            .map(|_| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        println!("meas_f size: {}", meas_f.len());

        let liemeas = ManifoldW::<T>::from_iterator(&meas_f);
        println!("liemeas:{}", liemeas.as_inner());

        let info_size = (RSIZE * (RSIZE + 1)) / 2;
        let mut info_f = (0..info_size).map(|_| c.next().unwrap().parse::<f64>().expect(_s));

        let mut info = na::SMatrix::<f64, RSIZE, RSIZE>::zeros();
        for i in 0..RSIZE {
            for j in i..RSIZE {
                let local = info_f.next().unwrap();
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        println!("{}", info);
        assert_no_nan!(info);
        Ok((1, Box::<Self>::new(Self::new(liemeas, vertices, info))))
    }
}
