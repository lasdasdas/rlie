/// Describes the reason for stopping on the Graph optimizers
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    IterReached,
    GradientThresh,
    MaxLambda,
    ChiThresh,
    StepThresh,
    NoImprovement,
    TrustRegionTooSmall,
}

/// Describes return summary of the optimization.
#[derive(Debug, PartialEq)]
pub struct SolveResult {
    /// Total robust cost: `sum 0.5 * rho(r_i^T * S_i * r_i)` over factors.
    pub chi: f64,
    /// Unweighted L2 norm of the stacked residual vector (`||r||_2`), not the robust/weighted cost.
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
#[derive(Clone, Debug)]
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

impl LMOpts {
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        if self.lambda_factor <= 1.0 || !self.lambda_factor.is_finite() {
            self.lambda_factor = 10.0;
        }
        if !self.lambda_init.is_finite() || self.lambda_init < 0.0 {
            self.lambda_init = 1e-4;
        }
        if !self.lambda_min.is_finite() || self.lambda_min <= 0.0 {
            self.lambda_min = 1e-10;
        }
        if !self.lambda_max.is_finite() || self.lambda_max < self.lambda_min {
            self.lambda_max = 1e10_f64.max(self.lambda_min);
        }
        if !self.chi2_tol.is_finite() || self.chi2_tol < 0.0 {
            self.chi2_tol = 1e-8;
        }
        if !self.step_tol.is_finite() || self.step_tol < 0.0 {
            self.step_tol = 1e-10;
        }
        if !self.grad_tol.is_finite() || self.grad_tol < 0.0 {
            self.grad_tol = 1e-8;
        }
        self
    }
}

impl GNOpts {
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        if !self.grad_tol.is_finite() || self.grad_tol < 0.0 {
            self.grad_tol = 1e-8;
        }
        if !self.chi2_tol.is_finite() || self.chi2_tol < 0.0 {
            self.chi2_tol = 1e-8;
        }
        self
    }
}

/// Options for Gauss–Newton optimization
#[derive(Clone, Debug)]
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

/// Powell dogleg trust-region solver marker.
#[derive(Default, Debug, Copy, Clone)]
pub struct Dogleg;

/// Options for Powell dogleg optimization.
#[derive(Clone, Debug)]
pub struct DoglegOpts {
    pub max_iter: usize,
    pub radius_init: f64,
    pub radius_min: f64,
    pub radius_max: f64,
    /// Accept step when rho = actual/predicted >= eta.
    pub eta: f64,
    pub shrink: f64,
    pub grow: f64,
    pub chi2_tol: f64,
    pub step_tol: f64,
    pub grad_tol: f64,
}

impl Default for DoglegOpts {
    fn default() -> Self {
        Self {
            max_iter: 100,
            radius_init: 1.0,
            radius_min: 1e-12,
            radius_max: 1e12,
            eta: 0.125,
            shrink: 0.25,
            grow: 2.0,
            chi2_tol: 1e-8,
            step_tol: 1e-10,
            grad_tol: 1e-8,
        }
    }
}

impl DoglegOpts {
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        if !self.radius_init.is_finite() || self.radius_init <= 0.0 {
            self.radius_init = 1.0;
        }
        if !self.radius_min.is_finite() || self.radius_min <= 0.0 {
            self.radius_min = 1e-12;
        }
        if !self.radius_max.is_finite() || self.radius_max < self.radius_min {
            self.radius_max = self.radius_min.max(1e12);
        }
        self.radius_init = self.radius_init.clamp(self.radius_min, self.radius_max);
        if !self.eta.is_finite() || !(0.0..1.0).contains(&self.eta) {
            self.eta = 0.125;
        }
        if !self.shrink.is_finite() || self.shrink <= 0.0 || self.shrink >= 1.0 {
            self.shrink = 0.25;
        }
        if !self.grow.is_finite() || self.grow <= 1.0 {
            self.grow = 2.0;
        }
        if !self.chi2_tol.is_finite() || self.chi2_tol < 0.0 {
            self.chi2_tol = 1e-8;
        }
        if !self.step_tol.is_finite() || self.step_tol < 0.0 {
            self.step_tol = 1e-10;
        }
        if !self.grad_tol.is_finite() || self.grad_tol < 0.0 {
            self.grad_tol = 1e-8;
        }
        self
    }
}

impl SolverAlgTrait for GN {
    type Opts = GNOpts;
}

impl SolverAlgTrait for LM {
    type Opts = LMOpts;
}

impl SolverAlgTrait for Dogleg {
    type Opts = DoglegOpts;
}
