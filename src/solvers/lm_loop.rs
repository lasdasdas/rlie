//! Backend-agnostic Gauss-Newton / Levenberg-Marquardt iteration loop.
#![allow(clippy::redundant_pub_crate)]

use crate::solvers::lm_policy::{StepDecision, decide_lm_step, gradient_converged};
use crate::solvers::solver_traits::{LMOpts, SolveResult, StopReason};

/// Information gathered while preparing a linearization point.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Linearization {
    /// Largest absolute gradient component, when the backend can measure it.
    pub max_abs_gradient: Option<f64>,
}

/// Candidate evaluation returned by [`LmBackend::apply`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrialEvaluation {
    pub chi2: f64,
    /// Step size metric passed to [`decide_lm_step`].
    pub max_step: f64,
    /// Residual norm when evaluated together with chi2 (e.g. fused graph pass).
    pub residual_norm: Option<f64>,
}

/// Failure while solving/eliminating at the current linearization.
#[derive(Debug)]
pub(crate) enum SolveFailure<E> {
    /// Damping may recover by retrying the solve at the same linearization.
    FactorizationFailed(E),
    Fatal(E),
}

/// Hooks for the shared GN/LM state machine.
pub(crate) trait LmBackend {
    type Error;
    type Step;

    /// Prepare the linearization point; may cache the initial chi2 for
    /// [`Self::current_chi2`].
    fn linearize(&mut self) -> Result<Linearization, Self::Error>;

    /// Current accepted chi2.
    fn current_chi2(&self) -> f64;

    /// Solve/eliminate the system at the current linearization.
    fn solve(&mut self, damping: Option<f64>) -> Result<Self::Step, SolveFailure<Self::Error>>;

    /// Apply a candidate step. On error the loop calls [`Self::rollback`].
    fn apply(&mut self, step: Self::Step) -> Result<TrialEvaluation, Self::Error>;

    /// Roll back the applied candidate step.
    fn rollback(&mut self);

    /// Commit an accepted candidate (e.g. refresh cached residual and linpoints).
    fn commit(&mut self, trial: TrialEvaluation);

    /// Construct the backend-specific error for a non-finite trial chi2.
    fn non_finite_chi2_error(&self, chi2: f64) -> Self::Error;

    /// Cleanup hook invoked before returning an error from the loop.
    fn abort(&mut self, error: Self::Error) -> Self::Error;

    /// Build the final result for a stop reason.
    fn finish(&mut self, stop_reason: StopReason) -> Result<SolveResult, Self::Error>;

    /// Whether a rejected (but not stopped) step keeps the current linearization.
    fn relinearize_after_reject(&self) -> bool;
}

/// Runs the shared GN/LM iteration state machine.
pub(crate) fn run_lm_loop<B: LmBackend>(
    backend: &mut B,
    opts: &LMOpts,
    gn: bool,
) -> Result<SolveResult, B::Error> {
    let mut lambda = if gn {
        0.0
    } else {
        opts.lambda_init.max(opts.lambda_min)
    };
    let mut needs_linearize = true;

    for _ in 0..opts.max_iter {
        if needs_linearize {
            let lin = match backend.linearize() {
                Ok(v) => v,
                Err(err) => return Err(backend.abort(err)),
            };
            if lin
                .max_abs_gradient
                .is_some_and(|g| gradient_converged(g, opts.grad_tol))
            {
                return backend.finish(StopReason::GradientThresh);
            }
            needs_linearize = false;
        }

        let damping = if gn { None } else { Some(lambda) };
        let step = match backend.solve(damping) {
            Ok(step) => step,
            Err(SolveFailure::Fatal(err)) => return Err(backend.abort(err)),
            Err(SolveFailure::FactorizationFailed(err)) => {
                if gn {
                    return Err(backend.abort(err));
                }
                lambda *= opts.lambda_factor.max(2.0);
                if !lambda.is_finite() || lambda > opts.lambda_max {
                    return backend.finish(StopReason::MaxLambda);
                }
                continue;
            }
        };

        let trial = match backend.apply(step) {
            Ok(trial) => trial,
            Err(err) => {
                backend.rollback();
                return Err(backend.abort(err));
            }
        };
        if !trial.chi2.is_finite() {
            backend.rollback();
            let err = backend.non_finite_chi2_error(trial.chi2);
            return Err(backend.abort(err));
        }

        let prev_chi2 = backend.current_chi2();
        match decide_lm_step(
            prev_chi2,
            trial.chi2,
            Some(trial.max_step),
            lambda,
            opts,
            gn,
            None,
        ) {
            StepDecision::Accept {
                converged,
                stop_reason,
                lambda: lambda_next,
            } => {
                lambda = lambda_next;
                backend.commit(trial);
                if converged {
                    return backend.finish(stop_reason);
                }
                needs_linearize = true;
            }
            StepDecision::Reject {
                stop_reason,
                lambda: lambda_next,
            } => {
                backend.rollback();
                lambda = lambda_next;
                if let Some(stop_reason) = stop_reason {
                    return backend.finish(stop_reason);
                }
                needs_linearize = backend.relinearize_after_reject();
            }
        }
    }

    backend.finish(StopReason::IterReached)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct FakeBackend {
        chi2: f64,
        linearizations: usize,
        solves: usize,
        rolls: usize,
        commits: usize,
        aborts: usize,
        fail_solve: bool,
        gradient: Option<f64>,
        next_chi2: f64,
        max_step: f64,
        apply_ok: bool,
        relinearize_after_reject: bool,
    }

    impl LmBackend for FakeBackend {
        type Error = &'static str;
        type Step = ();

        fn linearize(&mut self) -> Result<Linearization, Self::Error> {
            self.linearizations += 1;
            Ok(Linearization {
                max_abs_gradient: self.gradient,
            })
        }

        fn current_chi2(&self) -> f64 {
            self.chi2
        }

        fn solve(&mut self, _damping: Option<f64>) -> Result<(), SolveFailure<Self::Error>> {
            self.solves += 1;
            if self.fail_solve {
                Err(SolveFailure::FactorizationFailed("factor"))
            } else {
                Ok(())
            }
        }

        fn apply(&mut self, _step: ()) -> Result<TrialEvaluation, Self::Error> {
            if !self.apply_ok {
                return Err("apply");
            }
            Ok(TrialEvaluation {
                chi2: self.next_chi2,
                max_step: self.max_step,
                residual_norm: None,
            })
        }

        fn rollback(&mut self) {
            self.rolls += 1;
        }

        fn commit(&mut self, trial: TrialEvaluation) {
            self.commits += 1;
            self.chi2 = trial.chi2;
        }

        fn non_finite_chi2_error(&self, _chi2: f64) -> Self::Error {
            "non-finite"
        }

        fn abort(&mut self, error: Self::Error) -> Self::Error {
            self.aborts += 1;
            error
        }

        fn finish(&mut self, stop_reason: StopReason) -> Result<SolveResult, Self::Error> {
            Ok(SolveResult {
                chi: self.chi2,
                err: 0.0,
                stop_reason,
            })
        }

        fn relinearize_after_reject(&self) -> bool {
            self.relinearize_after_reject
        }
    }

    #[test]
    fn gradient_stop_skips_solve() {
        let mut b = FakeBackend {
            chi2: 1.0,
            gradient: Some(0.0),
            ..FakeBackend::default()
        };
        let res = run_lm_loop(&mut b, &LMOpts::default(), false).unwrap();
        assert_eq!(res.stop_reason, StopReason::GradientThresh);
        assert_eq!(b.solves, 0);
    }

    #[test]
    fn rejected_step_retries_without_relinearizing() {
        let mut b = FakeBackend {
            chi2: 1.0,
            next_chi2: 2.0,
            max_step: 1.0,
            apply_ok: true,
            relinearize_after_reject: false,
            ..FakeBackend::default()
        };
        let res = run_lm_loop(
            &mut b,
            &LMOpts {
                max_iter: 2,
                ..LMOpts::default()
            },
            false,
        )
        .unwrap();
        assert_eq!(res.stop_reason, StopReason::IterReached);
        assert_eq!(b.linearizations, 1);
        assert_eq!(b.solves, 2);
        assert_eq!(b.rolls, 2);
        assert_eq!(b.commits, 0);
    }

    #[test]
    fn reject_can_request_relinearization() {
        let mut b = FakeBackend {
            chi2: 1.0,
            next_chi2: 2.0,
            max_step: 1.0,
            apply_ok: true,
            relinearize_after_reject: true,
            ..FakeBackend::default()
        };
        let _ = run_lm_loop(
            &mut b,
            &LMOpts {
                max_iter: 2,
                ..LMOpts::default()
            },
            false,
        )
        .unwrap();
        assert_eq!(b.linearizations, 2);
        assert_eq!(b.solves, 2);
    }

    #[test]
    fn factorization_failure_raises_lambda_then_stops_at_max() {
        let mut b = FakeBackend {
            chi2: 1.0,
            fail_solve: true,
            ..FakeBackend::default()
        };
        let res = run_lm_loop(
            &mut b,
            &LMOpts {
                max_iter: 5,
                lambda_init: 1.0,
                lambda_max: 10.0,
                lambda_factor: 10.0,
                ..LMOpts::default()
            },
            false,
        )
        .unwrap();
        assert_eq!(res.stop_reason, StopReason::MaxLambda);
        assert_eq!(b.solves, 2);
        assert_eq!(b.linearizations, 1);
    }

    #[test]
    fn non_finite_trial_rolls_back_and_errors() {
        let mut b = FakeBackend {
            chi2: 1.0,
            next_chi2: f64::NAN,
            apply_ok: true,
            ..FakeBackend::default()
        };
        assert_eq!(
            run_lm_loop(&mut b, &LMOpts::default(), false),
            Err("non-finite")
        );
        assert_eq!(b.rolls, 1);
        assert_eq!(b.aborts, 1);
    }

    #[test]
    fn apply_error_rolls_back_and_aborts() {
        let mut b = FakeBackend {
            chi2: 1.0,
            ..FakeBackend::default()
        };
        assert_eq!(run_lm_loop(&mut b, &LMOpts::default(), false), Err("apply"));
        assert_eq!(b.rolls, 1);
        assert_eq!(b.aborts, 1);
    }
}
