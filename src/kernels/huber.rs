use super::Kernel;

#[derive(Clone, Debug)]
pub struct Huber {
    pub k: f64,
}

impl Huber {
    pub fn new(k: f64) -> Self {
        Self { k }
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
}
