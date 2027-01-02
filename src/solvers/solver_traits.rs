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

/// Validation error for solver options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptValidationError {
    pub message: String,
}

impl std::fmt::Display for OptValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid solver options: {}", self.message)
    }
}

impl std::error::Error for OptValidationError {}

/// `SolverAlgTrait` is a getter-like type for the options of the
/// graph solver
pub trait SolverAlgTrait {
    type Opts: Default;
}

pub trait SolverTraits<SolverType: SolverAlgTrait> {
    type Error: std::error::Error;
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

/// Convenience methods for solvers implementing GN, LM, and dogleg.
///
/// Import this trait to call `solve_gn`, `solve_lm`, or `solve_dogleg` directly
/// on solver values.
pub trait SolverExt: SolverTraits<GN> + SolverTraits<LM> + SolverTraits<Dogleg> {
    /// Runs Gauss-Newton optimization.
    ///
    /// # Errors
    ///
    /// Returns the solver's error type when option validation, graph evaluation,
    /// or assembly fails.
    fn solve_gn(&mut self, opts: GNOpts) -> Result<SolveResult, <Self as SolverTraits<GN>>::Error> {
        <Self as SolverTraits<GN>>::solve(self, opts)
    }

    /// Runs Levenberg-Marquardt optimization.
    ///
    /// # Errors
    ///
    /// Returns the solver's error type when option validation, graph evaluation,
    /// or assembly fails.
    fn solve_lm(&mut self, opts: LMOpts) -> Result<SolveResult, <Self as SolverTraits<LM>>::Error> {
        <Self as SolverTraits<LM>>::solve(self, opts)
    }

    /// Runs Powell dogleg optimization.
    ///
    /// # Errors
    ///
    /// Returns the solver's error type when option validation, graph evaluation,
    /// or assembly fails.
    fn solve_dogleg(
        &mut self,
        opts: DoglegOpts,
    ) -> Result<SolveResult, <Self as SolverTraits<Dogleg>>::Error> {
        <Self as SolverTraits<Dogleg>>::solve(self, opts)
    }
}

impl<T> SolverExt for T where T: SolverTraits<GN> + SolverTraits<LM> + SolverTraits<Dogleg> {}

macro_rules! impl_solver_ext_inherent {
    ($solver:ident, $lt:lifetime) => {
        impl<$lt> $solver<$lt> {
            /// Runs Gauss-Newton optimization.
            ///
            /// # Errors
            ///
            /// Returns the solver's error type when option validation, graph evaluation,
            /// or assembly fails.
            pub fn solve_gn(
                &mut self,
                opts: $crate::solvers::solver_traits::GNOpts,
            ) -> Result<
                $crate::solvers::solver_traits::SolveResult,
                <Self as $crate::solvers::solver_traits::SolverTraits<
                    $crate::solvers::solver_traits::GN,
                >>::Error,
            > {
                <Self as $crate::solvers::solver_traits::SolverTraits<
                    $crate::solvers::solver_traits::GN,
                >>::solve(self, opts)
            }

            /// Runs Levenberg-Marquardt optimization.
            ///
            /// # Errors
            ///
            /// Returns the solver's error type when option validation, graph evaluation,
            /// or assembly fails.
            pub fn solve_lm(
                &mut self,
                opts: $crate::solvers::solver_traits::LMOpts,
            ) -> Result<
                $crate::solvers::solver_traits::SolveResult,
                <Self as $crate::solvers::solver_traits::SolverTraits<
                    $crate::solvers::solver_traits::LM,
                >>::Error,
            > {
                <Self as $crate::solvers::solver_traits::SolverTraits<
                    $crate::solvers::solver_traits::LM,
                >>::solve(self, opts)
            }

            /// Runs Powell dogleg optimization.
            ///
            /// # Errors
            ///
            /// Returns the solver's error type when option validation, graph evaluation,
            /// or assembly fails.
            pub fn solve_dogleg(
                &mut self,
                opts: $crate::solvers::solver_traits::DoglegOpts,
            ) -> Result<
                $crate::solvers::solver_traits::SolveResult,
                <Self as $crate::solvers::solver_traits::SolverTraits<
                    $crate::solvers::solver_traits::Dogleg,
                >>::Error,
            > {
                <Self as $crate::solvers::solver_traits::SolverTraits<
                    $crate::solvers::solver_traits::Dogleg,
                >>::solve(self, opts)
            }
        }
    };
}
pub(crate) use impl_solver_ext_inherent;

const LM_DEFAULT_MAX_ITER: usize = 100;
const LM_DEFAULT_LAMBDA_INIT: f64 = 1e-4;
const LM_DEFAULT_LAMBDA_FACTOR: f64 = 10.0;
const LM_DEFAULT_LAMBDA_MAX: f64 = 1e10;
const LM_DEFAULT_LAMBDA_MIN: f64 = 1e-10;
const GN_DEFAULT_MAX_ITER: usize = 20;
const DOGLEG_DEFAULT_MAX_ITER: usize = 100;
const DOGLEG_DEFAULT_RADIUS_INIT: f64 = 1.0;
const DOGLEG_DEFAULT_RADIUS_MIN: f64 = 1e-12;
const DOGLEG_DEFAULT_RADIUS_MAX: f64 = 1e12;
const DOGLEG_DEFAULT_ETA: f64 = 0.125;
const DOGLEG_DEFAULT_SHRINK: f64 = 0.25;
const DOGLEG_DEFAULT_GROW: f64 = 2.0;
const DEFAULT_CHI2_TOL: f64 = 1e-8;
const DEFAULT_STEP_TOL: f64 = 1e-10;
const DEFAULT_GRAD_TOL: f64 = 1e-8;

fn is_finite_positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

fn is_finite_non_negative(v: f64) -> bool {
    v.is_finite() && v >= 0.0
}

fn is_finite_gt_one(v: f64) -> bool {
    v.is_finite() && v > 1.0
}

fn sanitize_finite_positive(v: f64, default: f64) -> f64 {
    if is_finite_positive(v) { v } else { default }
}

fn sanitize_finite_non_negative(v: f64, default: f64) -> f64 {
    if is_finite_non_negative(v) {
        v
    } else {
        default
    }
}

fn sanitize_finite_gt_one(v: f64, default: f64) -> f64 {
    if is_finite_gt_one(v) { v } else { default }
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
            max_iter: LM_DEFAULT_MAX_ITER,
            lambda_init: LM_DEFAULT_LAMBDA_INIT,
            lambda_factor: LM_DEFAULT_LAMBDA_FACTOR,
            lambda_max: LM_DEFAULT_LAMBDA_MAX,
            lambda_min: LM_DEFAULT_LAMBDA_MIN,
            chi2_tol: DEFAULT_CHI2_TOL,
            step_tol: DEFAULT_STEP_TOL,
            grad_tol: DEFAULT_GRAD_TOL,
        }
    }
}

impl LMOpts {
    /// Validates solver options.
    ///
    /// # Errors
    ///
    /// Returns [`OptValidationError`] when any option is non-finite or out of range.
    pub fn validate(&self) -> Result<(), OptValidationError> {
        if !is_finite_gt_one(self.lambda_factor) {
            return Err(OptValidationError {
                message: "lambda_factor must be finite and > 1.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.lambda_init) {
            return Err(OptValidationError {
                message: "lambda_init must be finite and >= 0.0".to_string(),
            });
        }
        if !is_finite_positive(self.lambda_min) {
            return Err(OptValidationError {
                message: "lambda_min must be finite and > 0.0".to_string(),
            });
        }
        if !self.lambda_max.is_finite() || self.lambda_max < self.lambda_min {
            return Err(OptValidationError {
                message: "lambda_max must be finite and >= lambda_min".to_string(),
            });
        }
        if !is_finite_non_negative(self.chi2_tol) {
            return Err(OptValidationError {
                message: "chi2_tol must be finite and >= 0.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.step_tol) {
            return Err(OptValidationError {
                message: "step_tol must be finite and >= 0.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.grad_tol) {
            return Err(OptValidationError {
                message: "grad_tol must be finite and >= 0.0".to_string(),
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.lambda_factor = sanitize_finite_gt_one(self.lambda_factor, LM_DEFAULT_LAMBDA_FACTOR);
        self.lambda_init = sanitize_finite_non_negative(self.lambda_init, LM_DEFAULT_LAMBDA_INIT);
        self.lambda_min = sanitize_finite_positive(self.lambda_min, LM_DEFAULT_LAMBDA_MIN);
        if !self.lambda_max.is_finite() || self.lambda_max < self.lambda_min {
            self.lambda_max = LM_DEFAULT_LAMBDA_MAX.max(self.lambda_min);
        }
        self.chi2_tol = sanitize_finite_non_negative(self.chi2_tol, DEFAULT_CHI2_TOL);
        self.step_tol = sanitize_finite_non_negative(self.step_tol, DEFAULT_STEP_TOL);
        self.grad_tol = sanitize_finite_non_negative(self.grad_tol, DEFAULT_GRAD_TOL);
        self
    }
}

impl GNOpts {
    /// Validates solver options.
    ///
    /// # Errors
    ///
    /// Returns [`OptValidationError`] when any option is non-finite or out of range.
    pub fn validate(&self) -> Result<(), OptValidationError> {
        if !is_finite_non_negative(self.grad_tol) {
            return Err(OptValidationError {
                message: "grad_tol must be finite and >= 0.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.chi2_tol) {
            return Err(OptValidationError {
                message: "chi2_tol must be finite and >= 0.0".to_string(),
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.grad_tol = sanitize_finite_non_negative(self.grad_tol, DEFAULT_GRAD_TOL);
        self.chi2_tol = sanitize_finite_non_negative(self.chi2_tol, DEFAULT_CHI2_TOL);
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
            max_iter: GN_DEFAULT_MAX_ITER,
            grad_tol: DEFAULT_GRAD_TOL,
            chi2_tol: DEFAULT_CHI2_TOL,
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
            max_iter: DOGLEG_DEFAULT_MAX_ITER,
            radius_init: DOGLEG_DEFAULT_RADIUS_INIT,
            radius_min: DOGLEG_DEFAULT_RADIUS_MIN,
            radius_max: DOGLEG_DEFAULT_RADIUS_MAX,
            eta: DOGLEG_DEFAULT_ETA,
            shrink: DOGLEG_DEFAULT_SHRINK,
            grow: DOGLEG_DEFAULT_GROW,
            chi2_tol: DEFAULT_CHI2_TOL,
            step_tol: DEFAULT_STEP_TOL,
            grad_tol: DEFAULT_GRAD_TOL,
        }
    }
}

impl DoglegOpts {
    /// Validates solver options.
    ///
    /// # Errors
    ///
    /// Returns [`OptValidationError`] when any option is non-finite or out of range.
    pub fn validate(&self) -> Result<(), OptValidationError> {
        if !is_finite_positive(self.radius_init) {
            return Err(OptValidationError {
                message: "radius_init must be finite and > 0.0".to_string(),
            });
        }
        if !is_finite_positive(self.radius_min) {
            return Err(OptValidationError {
                message: "radius_min must be finite and > 0.0".to_string(),
            });
        }
        if !self.radius_max.is_finite() || self.radius_max < self.radius_min {
            return Err(OptValidationError {
                message: "radius_max must be finite and >= radius_min".to_string(),
            });
        }
        if self.radius_init < self.radius_min || self.radius_init > self.radius_max {
            return Err(OptValidationError {
                message: "radius_init must be within [radius_min, radius_max]".to_string(),
            });
        }
        if !self.eta.is_finite() || !(0.0..1.0).contains(&self.eta) {
            return Err(OptValidationError {
                message: "eta must be finite and in [0.0, 1.0)".to_string(),
            });
        }
        if !self.shrink.is_finite() || self.shrink <= 0.0 || self.shrink >= 1.0 {
            return Err(OptValidationError {
                message: "shrink must be finite and in (0.0, 1.0)".to_string(),
            });
        }
        if !is_finite_gt_one(self.grow) {
            return Err(OptValidationError {
                message: "grow must be finite and > 1.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.chi2_tol) {
            return Err(OptValidationError {
                message: "chi2_tol must be finite and >= 0.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.step_tol) {
            return Err(OptValidationError {
                message: "step_tol must be finite and >= 0.0".to_string(),
            });
        }
        if !is_finite_non_negative(self.grad_tol) {
            return Err(OptValidationError {
                message: "grad_tol must be finite and >= 0.0".to_string(),
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn sanitized(mut self) -> Self {
        self.radius_init = sanitize_finite_positive(self.radius_init, DOGLEG_DEFAULT_RADIUS_INIT);
        self.radius_min = sanitize_finite_positive(self.radius_min, DOGLEG_DEFAULT_RADIUS_MIN);
        if !self.radius_max.is_finite() || self.radius_max < self.radius_min {
            self.radius_max = self.radius_min.max(DOGLEG_DEFAULT_RADIUS_MAX);
        }
        self.radius_init = self.radius_init.clamp(self.radius_min, self.radius_max);
        if !self.eta.is_finite() || !(0.0..1.0).contains(&self.eta) {
            self.eta = DOGLEG_DEFAULT_ETA;
        }
        if !self.shrink.is_finite() || self.shrink <= 0.0 || self.shrink >= 1.0 {
            self.shrink = DOGLEG_DEFAULT_SHRINK;
        }
        self.grow = sanitize_finite_gt_one(self.grow, DOGLEG_DEFAULT_GROW);
        self.chi2_tol = sanitize_finite_non_negative(self.chi2_tol, DEFAULT_CHI2_TOL);
        self.step_tol = sanitize_finite_non_negative(self.step_tol, DEFAULT_STEP_TOL);
        self.grad_tol = sanitize_finite_non_negative(self.grad_tol, DEFAULT_GRAD_TOL);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate_and_sanitize() {
        let lm = LMOpts::default();
        lm.validate().unwrap();
        let lm2 = lm.clone().sanitized();
        assert_eq!(lm2.lambda_init, lm.lambda_init);
        assert_eq!(lm2.lambda_factor, lm.lambda_factor);
        assert_eq!(lm2.lambda_max, lm.lambda_max);
        assert_eq!(lm2.lambda_min, lm.lambda_min);
        assert_eq!(lm2.chi2_tol, lm.chi2_tol);
        assert_eq!(lm2.step_tol, lm.step_tol);
        assert_eq!(lm2.grad_tol, lm.grad_tol);

        let gn = GNOpts::default();
        gn.validate().unwrap();
        let gn2 = gn.clone().sanitized();
        assert_eq!(gn2.max_iter, gn.max_iter);
        assert_eq!(gn2.grad_tol, gn.grad_tol);
        assert_eq!(gn2.chi2_tol, gn.chi2_tol);

        let dl = DoglegOpts::default();
        dl.validate().unwrap();
        let dl2 = dl.clone().sanitized();
        assert_eq!(dl2.radius_init, dl.radius_init);
        assert_eq!(dl2.radius_min, dl.radius_min);
        assert_eq!(dl2.radius_max, dl.radius_max);
        assert_eq!(dl2.eta, dl.eta);
        assert_eq!(dl2.shrink, dl.shrink);
        assert_eq!(dl2.grow, dl.grow);
    }

    #[test]
    fn lm_invalid_values_are_sanitized() {
        let opts = LMOpts {
            lambda_factor: 0.5,
            lambda_init: -1.0,
            lambda_min: 0.0,
            lambda_max: f64::NAN,
            chi2_tol: f64::INFINITY,
            step_tol: -1e-9,
            grad_tol: f64::NAN,
            ..LMOpts::default()
        };
        let s = opts.sanitized();
        let d = LMOpts::default();
        assert_eq!(s.lambda_factor, d.lambda_factor);
        assert_eq!(s.lambda_init, d.lambda_init);
        assert_eq!(s.lambda_min, d.lambda_min);
        assert_eq!(s.lambda_max, LM_DEFAULT_LAMBDA_MAX.max(s.lambda_min));
        assert_eq!(s.chi2_tol, d.chi2_tol);
        assert_eq!(s.step_tol, d.step_tol);
        assert_eq!(s.grad_tol, d.grad_tol);
        s.validate().unwrap();
    }

    #[test]
    fn lm_lambda_max_below_min_rejected_and_sanitized() {
        let opts = LMOpts {
            lambda_min: 1.0,
            lambda_max: 0.5,
            ..LMOpts::default()
        };
        let err = opts.clone().validate().unwrap_err();
        assert_eq!(err.message, "lambda_max must be finite and >= lambda_min");
        let s = opts.sanitized();
        assert_eq!(s.lambda_min, 1.0);
        assert_eq!(s.lambda_max, LM_DEFAULT_LAMBDA_MAX.max(1.0));
        s.validate().unwrap();
    }

    #[test]
    fn dogleg_radius_init_out_of_range_is_clamped_by_sanitize() {
        let opts = DoglegOpts {
            radius_init: 10.0,
            radius_min: 1.0,
            radius_max: 2.0,
            ..DoglegOpts::default()
        };
        let err = opts.clone().validate().unwrap_err();
        assert_eq!(
            err.message,
            "radius_init must be within [radius_min, radius_max]"
        );
        let s = opts.sanitized();
        assert_eq!(s.radius_min, 1.0);
        assert_eq!(s.radius_max, 2.0);
        assert_eq!(s.radius_init, 2.0);
        s.validate().unwrap();
    }

    #[test]
    fn dogleg_invalid_values_are_sanitized() {
        let opts = DoglegOpts {
            radius_init: f64::NAN,
            radius_min: -1.0,
            radius_max: f64::NAN,
            eta: 1.0,
            shrink: 1.0,
            grow: 1.0,
            chi2_tol: -1.0,
            step_tol: f64::NAN,
            grad_tol: -1.0,
            ..DoglegOpts::default()
        };
        let s = opts.sanitized();
        let d = DoglegOpts::default();
        assert_eq!(s.radius_init, d.radius_init);
        assert_eq!(s.radius_min, d.radius_min);
        assert_eq!(s.radius_max, d.radius_max);
        assert_eq!(s.eta, d.eta);
        assert_eq!(s.shrink, d.shrink);
        assert_eq!(s.grow, d.grow);
        assert_eq!(s.chi2_tol, d.chi2_tol);
        assert_eq!(s.step_tol, d.step_tol);
        assert_eq!(s.grad_tol, d.grad_tol);
        s.validate().unwrap();
    }

    #[test]
    fn gn_invalid_tols_are_sanitized() {
        let opts = GNOpts {
            grad_tol: -1.0,
            chi2_tol: f64::NAN,
            ..GNOpts::default()
        };
        let err = opts.clone().validate().unwrap_err();
        assert_eq!(err.message, "grad_tol must be finite and >= 0.0");
        let s = opts.sanitized();
        let d = GNOpts::default();
        assert_eq!(s.grad_tol, d.grad_tol);
        assert_eq!(s.chi2_tol, d.chi2_tol);
        s.validate().unwrap();
    }
}
