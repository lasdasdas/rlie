#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use std::env;

use rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use rsophus::edges::edge::BaseEdge;
use rsophus::io::*;
use rsophus::lie_types::se3::SE3;
use rsophus::solvers::bayes_solver::{BayesNet, BayesSolver};
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::*;
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

fn main() {
    let args: Vec<String> = env::args().collect();

    let mut path = "./src/io/data/sphere.g2o".to_string();
    let mut solver = "LM".to_string();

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
                println!("  -s, --solver <name>  Solver: LM, GN (default: LM)");
                println!("  -h, --help           Show this help message");
                return;
            }
            _ => {}
        }
        i += 1;
    }

    println!("Parsing: {}", path);
    println!("Solver: {}", solver);

    match solver.as_str() {
        "LM" => run_solver::<LM>(path),
        "GN" => run_solver::<GN>(path),
        "BayesGN" => run_bayes_gn(path),
        "BayesLM" => run_bayes_lm(path),
        _ => {
            println!("Unknown solver: {}. Using LM.", solver);
            run_solver::<LM>(path);
        }
    }
}

fn run_solver<T: SolverAlgTrait>(path: String)
where
    for<'a> SparseSolver<'a>: SolverTraits<T>,
{
    let mut graph: Graph = parse_to_solver(path).unwrap();
    let v = graph.vertices.get_mut(&0).unwrap();
    v.optimizable(false);

    let mut s = SparseSolver::new(&mut graph);
    let opt_res = <SparseSolver as SolverTraits<T>>::solve_default(&mut s);

    println!("Result: {:?}", opt_res);
}

fn run_bayes_gn(path: String) {
    let mut graph: Graph = parse_to_solver(path).unwrap();
    let v = graph.vertices.get_mut(&0).unwrap();
    v.optimizable(false);

    let solver = SparseSolver::new(&mut graph);
    let mut bayes_solver = BayesSolver {
        base: solver.base,
        net: BayesNet::default(),
    };
    let opts = GNOpts::default();
    let result = SolverTraits::<GN>::solve(&mut bayes_solver, opts);

    println!("GN: final chi2 = {}", result.chi);
}

fn run_bayes_lm(path: String) {
    let mut graph: Graph = parse_to_solver(path).unwrap();
    let v = graph.vertices.get_mut(&0).unwrap();
    v.optimizable(false);

    let solver = SparseSolver::new(&mut graph);
    let mut bayes_solver = BayesSolver {
        base: solver.base,
        net: BayesNet::default(),
    };
    let opts = LMOpts::default();
    let result = SolverTraits::<LM>::solve(&mut bayes_solver, opts);

    println!("LM: {:?}", result);
}
