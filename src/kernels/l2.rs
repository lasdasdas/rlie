use super::Kernel;

#[derive(Clone, Debug, Default)]
pub struct L2;

impl Kernel for L2 {
    fn weight(&self, _chi2: f64) -> f64 {
        1.0
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}
