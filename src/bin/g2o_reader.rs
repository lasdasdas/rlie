#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use std::env;

use rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use rsophus::edges::edge::BaseEdge;
use rsophus::io::*;
use rsophus::lie_types::se3::SE3;
use rsophus::solvers::bayes_solver::BayesGN;
use rsophus::solvers::graph_solver::*;
use rsophus::solvers::solver_traits::*;
use rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

fn main() {
    let args: Vec<String> = env::args().collect();

    let mut path = "./src/io/data/sphere.g2o".to_string();
    let mut solver = "LM".to_string();
    let mut chi_target = 64500.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-f" | "--file" => {
                if i + 1 < args.len() {
                    path = args[i + 1].clone();
                    i += 1;
                }
            }
            "-s" | "--solver" => {
                if i + 1 < args.len() {
                    solver = args[i + 1].clone();
                    i += 1;
                }
            }
            "-h" | "--help" => {
                println!("Usage: g2o_reader [OPTIONS]");
                println!("Options:");
                println!(
                    "  -f, --file <path>    Path to g2o file (default: ./src/io/data/sphere.g2o)"
                );
                println!("  -s, --solver <name>  Solver: LM, GN, or BayesGN (default: LM)");
                println!("  -h, --help           Show this help message");
                return;
            }
            _ => {}
        }
        i += 1;
    }

    println!("Parsing: {}", path);
    println!("Solver: {}", solver);
    println!("Target chi: {}", chi_target);

    match solver.as_str() {
        "LM" => run_solver::<LM>(path),
        "GN" => run_solver::<GN>(path),
        "Bayes" | "BayesGN" => run_solver::<BayesGN>(path),
        _ => {
            println!("Unknown solver: {}. Using LM.", solver);
            run_solver::<LM>(path);
        }
    }
}

fn run_solver<T: SolverAlgTrait>(path: String)
where
    GraphSolver: SolverTraits<T>,
{
    let mut s: GraphSolver = parse_to_solver(path).unwrap().into();
    let v = s.base.vertices.get_mut(&0).unwrap();
    v.optimizable(false);

    let opt_res = <GraphSolver as SolverTraits<T>>::solve_default(&mut s);

    println!("Result: {:?}", opt_res);
}
