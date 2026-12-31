use crate::solvers::solver_traits::{LMOpts, StopReason};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepDecision {
    Accept {
        converged: bool,
        stop_reason: StopReason,
        lambda: f64,
    },
    Reject {
        stop_reason: Option<StopReason>,
        lambda: f64,
    },
}

#[must_use]
pub fn chi2_converged(prev: f64, new: f64, tol: f64) -> bool {
    let change = (prev - new).abs();
    change < tol || change < tol * prev.abs().max(f64::MIN_POSITIVE)
}

#[must_use]
pub fn gradient_converged(max_abs_gradient: f64, grad_tol: f64) -> bool {
    max_abs_gradient < grad_tol
}

#[must_use]
pub fn lm_accept_lambda(lambda: f64, opts: &LMOpts) -> f64 {
    (lambda / opts.lambda_factor).max(opts.lambda_min)
}

#[must_use]
pub fn lm_reject_lambda(lambda: f64, opts: &LMOpts) -> f64 {
    lambda * opts.lambda_factor
}

#[must_use]
pub fn decide_lm_step(
    prev_chi2: f64,
    new_chi2: f64,
    max_step: Option<f64>,
    lambda: f64,
    opts: &LMOpts,
    gn_mode: bool,
    predicted_reduction: Option<f64>,
) -> StepDecision {
    let chi2_conv = chi2_converged(prev_chi2, new_chi2, opts.chi2_tol);
    let step_conv = max_step.is_some_and(|s| s.is_finite() && s < opts.step_tol);
    let numerical_failure = !prev_chi2.is_finite() || !new_chi2.is_finite();
    let actual = prev_chi2 - new_chi2;

    // C5: when a model-predicted reduction is available, require a positive
    // gain ratio (rho) for acceptance, not just any tiny chi2 decrease.
    let rho_ok = match predicted_reduction {
        Some(pred) if pred.is_finite() && pred > 0.0 && actual.is_finite() => {
            (actual / pred) > 1e-3
        }
        _ => true,
    };

    if !numerical_failure && new_chi2 < prev_chi2 && rho_ok {
        let lambda_next = if gn_mode {
            0.0
        } else {
            lm_accept_lambda(lambda, opts)
        };
        let converged = chi2_conv || step_conv;
        let stop_reason = if step_conv && !chi2_conv {
            StopReason::StepThresh
        } else {
            StopReason::ChiThresh
        };
        StepDecision::Accept {
            converged,
            stop_reason,
            lambda: lambda_next,
        }
    } else if !numerical_failure && chi2_conv {
        StepDecision::Reject {
            stop_reason: Some(if step_conv {
                StopReason::StepThresh
            } else {
                StopReason::ChiThresh
            }),
            lambda,
        }
    } else if gn_mode {
        StepDecision::Reject {
            stop_reason: Some(StopReason::NoImprovement),
            lambda,
        }
    } else {
        let lambda_next = lm_reject_lambda(lambda, opts);
        let stop = if numerical_failure || lambda_next > opts.lambda_max || !lambda_next.is_finite()
        {
            Some(StopReason::MaxLambda)
        } else {
            None
        };
        StepDecision::Reject {
            stop_reason: stop,
            lambda: lambda_next,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;

    fn opts() -> LMOpts {
        LMOpts::default()
    }

    #[test]
    fn accepts_improving_step() {
        let d = decide_lm_step(10.0, 9.0, None, 1e-3, &opts(), false, None);
        match d {
            StepDecision::Accept { converged, .. } => assert!(!converged),
            other @ StepDecision::Reject { .. } => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn accepts_and_converges_on_small_chi2_change() {
        let d = decide_lm_step(1.0, 1.0 - 1e-12, None, 1e-3, &opts(), false, None);
        match d {
            StepDecision::Accept { converged, .. } => assert!(converged),
            other @ StepDecision::Reject { .. } => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn rejects_non_improving_and_increases_lambda() {
        let d = decide_lm_step(1.0, 2.0, None, 1e-3, &opts(), false, None);
        match d {
            StepDecision::Reject {
                stop_reason: None,
                lambda,
            } => assert!(lambda > 1e-3),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn rejects_with_max_lambda() {
        let mut o = opts();
        o.lambda_max = 1e-2;
        let d = decide_lm_step(1.0, 2.0, None, 1e-2, &o, false, None);
        match d {
            StepDecision::Reject {
                stop_reason: Some(StopReason::MaxLambda),
                ..
            } => {}
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn gn_rejects_without_improvement() {
        let d = decide_lm_step(1.0, 2.0, None, 0.0, &opts(), true, None);
        match d {
            StepDecision::Reject {
                stop_reason: Some(StopReason::NoImprovement),
                lambda,
            } => assert_eq!(lambda, 0.0),
            other => panic!("unexpected {other:?}"),
        }
    }
}
