#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::vertices::vertex::VertexTrait;

/// Describes the reason for stopping on the Graph optimizers
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    IterReached,
    GradientThresh,
    MaxLambda,
    ChiThresh,
}

/// Describes return summary of the optimization
#[derive(Debug, PartialEq)]
pub struct SolveResult {
    pub chi: f64,
    pub err: f64,
    pub stop_reason: StopReason,
}

/// `SolverAlgTrait` is a getter-like type for the options of the
/// graph solver
pub trait SolverAlgTrait {
    type Opts: Default;
}

pub trait FactorGraph {
    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize>;
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize;
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    fn update_delta(&mut self, delta: &na::DVector<f64>);
    fn get_residual(&self) -> na::DVector<f64>;
    fn get_weighted_residual(&self) -> na::DVector<f64>;
    fn get_chi2(&self) -> f64;
    fn prune_graph_less_than(&mut self, max_vertex: usize);
    fn compute_all_jacobians(&mut self);
    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> SolveResult;
}

pub trait SolverTraits<SolverType: SolverAlgTrait> {
    fn solve(&mut self, param: SolverType::Opts) -> SolveResult;
    fn solve_default(&mut self) -> SolveResult {
        self.solve(SolverType::Opts::default())
    }
}

/// True when the chi2 decrease between two iterates is negligible.
///
/// The decrease is negligible when it is below `chi2_tol` in absolute terms, or
/// below `chi2_tol` relative to the previous iterate; the relative reading is the
/// operative one once `chi2_tol` means a *relative* tolerance and the absolute
/// floor is unreachable near convergence (large chi2, tiny absolute floor).
#[must_use]
pub fn chi2_decrease_below(chi2_prev: f64, chi2_new: f64, chi2_tol: f64) -> bool {
    let dec = (chi2_prev - chi2_new).abs();
    dec < chi2_tol || dec < chi2_tol * chi2_prev.abs().max(f64::MIN_POSITIVE)
}

/// Options for Levenberg–Marquardt optimization.
///
/// All fields are honoured by both `SparseSolver` and `BayesSolver`, except
/// `grad_tol`, which only `SparseSolver` can measure (the Bayes solver stops on
/// `step_tol` instead). `chi2_tol` is honoured as an absolute decrease and as a
/// relative one.
pub struct LMOpts {
    pub max_iter: usize,
    pub lambda_init: f64,
    pub lambda_factor: f64,
    pub lambda_max: f64,
    pub lambda_min: f64,
    pub chi2_tol: f64,
    pub step_tol: f64,
    pub grad_tol: f64,
}

impl Default for LMOpts {
    fn default() -> Self {
        Self {
            max_iter: 100,
            lambda_init: 1e-4,
            lambda_factor: 10.0,
            lambda_max: 1e10,
            lambda_min: 1e-10,
            chi2_tol: 1e-8,
            step_tol: 1e-10,
            grad_tol: 1e-8,
        }
    }
}

/// Options for Gauss–Newton optimization
pub struct GNOpts {
    pub max_iter: usize,
    pub grad_tol: f64,
    pub chi2_tol: f64,
}

impl Default for GNOpts {
    fn default() -> Self {
        Self {
            max_iter: 20,
            grad_tol: 1e-8,
            chi2_tol: 1e-8,
        }
    }
}

/// Gauss–Newton solver marker
#[derive(Default, Debug, Copy, Clone)]
pub struct GN;

/// Levenberg–Marquardt solver marker
#[derive(Default, Debug, Copy, Clone)]
pub struct LM;

impl SolverAlgTrait for GN {
    type Opts = GNOpts;
}

impl SolverAlgTrait for LM {
    type Opts = LMOpts;
}
