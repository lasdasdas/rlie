use super::Kernel;

/// Huber robust kernel parameterized by threshold `k` on residual norm
/// (`sqrt(chi2)`), where `chi2 = r^T*S*r` (edge convention).
#[derive(Clone, Debug, PartialEq)]
pub struct Huber {
    pub k: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InvalidKernelParam {
    pub name: &'static str,
    pub value: f64,
}

impl std::fmt::Display for InvalidKernelParam {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid kernel parameter {}={}", self.name, self.value)
    }
}

impl std::error::Error for InvalidKernelParam {}

impl Huber {
    /// Creates a Huber kernel after validating `k`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidKernelParam`] when `k` is not finite or not positive.
    pub fn new(k: f64) -> Result<Self, InvalidKernelParam> {
        Self::try_new(k)
    }

    /// Creates a Huber kernel without validating `k`.
    ///
    /// Invalid values are kept as-is; [`Kernel::weight`] falls back to L2
    /// (weight 1.0) for non-finite/non-positive `k`. Prefer [`Self::new`].
    #[must_use]
    pub const fn new_unchecked(k: f64) -> Self {
        Self { k }
    }

    /// Strict Huber kernel constructor (alias for [`Self::new`]).
    ///
    /// # Errors
    ///
    /// Returns [`InvalidKernelParam`] when `k` is not finite or not positive.
    pub fn try_new(k: f64) -> Result<Self, InvalidKernelParam> {
        if Self::is_valid_k(k) {
            Ok(Self { k })
        } else {
            Err(InvalidKernelParam {
                name: "k",
                value: k,
            })
        }
    }

    #[must_use]
    fn is_valid_k(k: f64) -> bool {
        k.is_finite() && k > 0.0
    }
}

impl Kernel for Huber {
    fn weight(&self, chi2: f64) -> f64 {
        if !Self::is_valid_k(self.k) || !chi2.is_finite() || chi2 < 0.0 {
            return 1.0;
        }
        let e = chi2.sqrt();
        if e <= self.k { 1.0 } else { self.k / e }
    }

    fn rho(&self, chi2: f64) -> f64 {
        if !Self::is_valid_k(self.k) || !chi2.is_finite() || chi2 < 0.0 {
            return 0.0;
        }
        let e = chi2.sqrt();
        if e <= self.k {
            chi2
        } else {
            (2.0 * self.k).mul_add(e, -(self.k * self.k))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value assertions in kernel tests.
    use super::*;

    #[test]
    fn huber_invalid_k_falls_back_to_l2_weight() {
        let h = Huber::new_unchecked(0.0);
        assert_eq!(h.weight(10.0), 1.0);
        let h = Huber::new_unchecked(f64::NAN);
        assert_eq!(h.weight(10.0), 1.0);
    }

    #[test]
    fn huber_new_validates_k() {
        assert_eq!(Huber::new(1.5).unwrap().k, 1.5);
        assert!(Huber::new(0.0).is_err());
        assert_eq!(Huber::new_unchecked(0.0).k, 0.0);
    }

    #[test]
    fn huber_try_new_rejects_invalid_k() {
        assert!(Huber::try_new(0.0).is_err());
        assert!(Huber::try_new(-1.0).is_err());
        assert!(Huber::try_new(f64::NAN).is_err());
        assert!(Huber::try_new(f64::INFINITY).is_err());
        assert_eq!(Huber::try_new(1.5).unwrap().k, 1.5);
    }

    #[test]
    fn huber_weight_contract_and_boundaries() {
        let h = Huber::try_new(2.0).unwrap();
        assert_eq!(h.weight(0.0), 1.0);
        assert_eq!(h.weight(4.0), 1.0); // chi2 == k^2 boundary
        let w = h.weight(16.0); // sqrt=4, k/sqrt=0.5
        assert!((w - 0.5).abs() < 1e-12);
        assert!(h.weight(100.0) < h.weight(16.0));
        assert!(h.weight(16.0) <= h.weight(4.0));
    }

    #[test]
    fn huber_invalid_chi2_falls_back_to_neutral_weight() {
        let h = Huber::try_new(1.0).unwrap();
        assert_eq!(h.weight(f64::NAN), 1.0);
        assert_eq!(h.weight(f64::INFINITY), 1.0);
        assert_eq!(h.weight(f64::NEG_INFINITY), 1.0);
        assert_eq!(h.weight(-1.0), 1.0);
    }

    #[test]
    fn arc_kernel_clone_preserves_huber_behavior() {
        let k: std::sync::Arc<dyn Kernel> = std::sync::Arc::new(Huber::try_new(1.0).unwrap());
        let k2 = k.clone();
        assert_eq!(k2.weight(0.25), 1.0);
        assert!((k2.weight(9.0) - (1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn huber_rho_invalid_falls_back_to_zero() {
        let h = Huber::try_new(1.0).unwrap();
        for chi2 in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            assert_eq!(h.rho(chi2), 0.0);
        }
        assert_eq!(h.rho(0.0), 0.0);
        assert_eq!(h.rho(0.25), 0.25);
        assert_eq!(h.rho(1.0), 1.0);
        // Above k^2=1: rho(chi2) = 2*k*sqrt(chi2) - k^2.
        assert_eq!(h.rho(4.0), 3.0);
        let e = 4.0;
        let expected = 2.0 * 1.0 * e - 1.0;
        assert!((h.rho(16.0) - expected).abs() < 1e-12);
    }
}
