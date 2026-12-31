use rand_distr::{Distribution, Normal};

/// Error returned when a noise parameter is invalid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoiseError {
    pub message: String,
}

impl std::fmt::Display for NoiseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NoiseError {}

/// Samples from a normal distribution using thread-local RNG.
///
/// # Errors
///
/// Returns [`NoiseError`] if `sigma` is not finite or is negative.
pub fn try_sample_normal(mean: f64, sigma: f64) -> Result<f64, NoiseError> {
    let mut rng = rand::rng();
    try_sample_normal_with_rng(mean, sigma, &mut rng)
}

/// Samples from a normal distribution using the provided RNG (deterministic/seedable).
///
/// # Errors
///
/// Returns [`NoiseError`] if `sigma` is not finite or is negative.
pub fn try_sample_normal_with_rng<R: rand::Rng + ?Sized>(
    mean: f64,
    sigma: f64,
    rng: &mut R,
) -> Result<f64, NoiseError> {
    let normal = Normal::new(mean, sigma).map_err(|e| NoiseError {
        message: format!("sample_normal: invalid sigma {sigma}: {e}"),
    })?;
    Ok(normal.sample(rng))
}
