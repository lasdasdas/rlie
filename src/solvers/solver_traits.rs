#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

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

pub trait SolverTraits<SolverType: SolverAlgTrait> {
    type Error;
    /// Runs the solver with the given options.
    ///
    /// # Errors
    ///
    /// Returns the solver's error type when graph evaluation/assembly fails.
    fn solve(&mut self, param: SolverType::Opts) -> Result<SolveResult, Self::Error>;
    /// Runs the solver with default options.
    ///
    /// # Errors
    ///
    /// Returns the solver's error type when graph evaluation/assembly fails.
    fn solve_default(&mut self) -> Result<SolveResult, Self::Error> {
        self.solve(SolverType::Opts::default())
    }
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
