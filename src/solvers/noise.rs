use rand_distr::{Distribution, Normal};

/// Error returned when a noise parameter is invalid.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseError {
    pub message: String,
}

impl std::fmt::Display for NoiseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NoiseError {}

/// Samples from a normal distribution.
///
/// # Errors
///
/// Returns [`NoiseError`] if `sigma` is not finite or is negative.
pub fn try_sample_normal(mean: f64, sigma: f64) -> Result<f64, NoiseError> {
    let normal = Normal::new(mean, sigma).map_err(|e| NoiseError {
        message: format!("sample_normal: invalid sigma {sigma}: {e}"),
    })?;
    let mut rng = rand::rng();
    Ok(normal.sample(&mut rng))
}
