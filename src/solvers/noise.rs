use rand_distr::{Distribution, Normal};

/// Samples from a normal distribution.
///
/// # Panics
///
/// Panics if `sigma` is not finite or is negative.
pub fn sample_normal(mean: f64, sigma: f64) -> f64 {
    let mut rng = rand::rng();
    let normal = Normal::new(mean, sigma).expect("sample_normal: sigma must be finite and >= 0");
    normal.sample(&mut rng)
}
