use rand_distr::{Distribution, Normal};

use crate::utils::OrFatal;

pub fn sample_normal(mean: f64, sigma: f64) -> f64 {
    let mut rng = rand::rng();
    let normal = Normal::new(mean, sigma).or_fatal("invalid normal params");
    normal.sample(&mut rng)
}
