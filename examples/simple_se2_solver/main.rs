use rsophus::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
use rsophus::lie_types::lie::{LieTrait, TangentW};
use rsophus::lie_types::se2::SE2;
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{LM, SolverTraits};
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::vertices::vertex::SE2Vertex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::default();

    // Two poses: start at identity, second is a noisy estimate.
    let v0 = graph.add_vertex(SE2Vertex::new(
        TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
        false, // fixed anchor
    ))?;
    let v1 = graph.add_vertex(SE2Vertex::new(
        TangentW::<SE2>::na_new([0.8, 0.2, 0.1]).eexp(),
        true,
    ))?;

    // Prior / odometry-like measurement: x1 relative to x0 is (1, 0, 0).
    let measurement = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    graph.add_edge(BetweenSE2EdgeAnalytic::try_new(
        measurement,
        (v0, v1),
        info,
    )?)?;

    println!("chi2 before: {:.6}", graph.chi2()?);
    let mut solver = SparseSolver::new(&mut graph)?;
    let result = <SparseSolver<'_> as SolverTraits<LM>>::solve_default(&mut solver)?;
    println!("chi2 after:  {:.6}", graph.chi2()?);
    println!("result: {:?}", result);

    Ok(())
}
