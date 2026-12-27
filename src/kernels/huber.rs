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
        if e <= self.k { 1.0 } else { self.k / e }
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}
