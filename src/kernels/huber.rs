use super::Kernel;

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
    /// Creates a Huber kernel.
    ///
    /// Invalid values are kept as-is; [`Kernel::weight`] falls back to L2
    /// (weight 1.0) for non-finite/non-positive `k`. Use [`Self::try_new`] for
    /// strict validation.
    #[must_use]
    pub fn new(k: f64) -> Self {
        Self { k }
    }

    /// Strict Huber kernel constructor.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidKernelParam`] when `k` is not finite or not positive.
    pub fn try_new(k: f64) -> Result<Self, InvalidKernelParam> {
        if k.is_finite() && k > 0.0 {
            Ok(Self { k })
        } else {
            Err(InvalidKernelParam {
                name: "k",
                value: k,
            })
        }
    }
}

impl Kernel for Huber {
    fn weight(&self, chi2: f64) -> f64 {
        let e = chi2.sqrt();
        if self.k <= 0.0 || !self.k.is_finite() {
            return 1.0;
        }
        if e <= self.k { 1.0 } else { self.k / e }
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huber_invalid_k_falls_back_to_l2_weight() {
        let h = Huber::new(0.0);
        assert_eq!(h.weight(10.0), 1.0);
        let h = Huber::new(f64::NAN);
        assert_eq!(h.weight(10.0), 1.0);
    }

    #[test]
    fn huber_try_new_rejects_invalid_k() {
        assert!(Huber::try_new(0.0).is_err());
        assert!(Huber::try_new(-1.0).is_err());
        assert!(Huber::try_new(f64::NAN).is_err());
        assert!(Huber::try_new(f64::INFINITY).is_err());
        assert_eq!(Huber::try_new(1.5).unwrap().k, 1.5);
    }
}
