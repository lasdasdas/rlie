pub mod huber;
pub mod l2;

pub trait Kernel: Send + Sync {
    fn weight(&self, chi2: f64) -> f64;
    fn clone_box(&self) -> Box<dyn Kernel>;
}

impl Clone for Box<dyn Kernel> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}
