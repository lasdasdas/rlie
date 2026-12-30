use super::Kernel;

/// Standard least-squares kernel (no robust downweighting).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct L2;

impl Kernel for L2 {
    fn weight(&self, chi2: f64) -> f64 {
        // Contract: non-finite/negative chi2 falls back to neutral weight.
        let _ = chi2;
        1.0
    }

    fn rho(&self, chi2: f64) -> f64 {
        if !chi2.is_finite() || chi2 < 0.0 {
            0.0
        } else {
            chi2
        }
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_weight_is_constant() {
        let k = L2;
        for chi2 in [0.0, 1e-12, 1.0, 1e6, f64::INFINITY, f64::NAN, -1.0] {
            assert_eq!(k.weight(chi2), 1.0);
        }
    }
}
