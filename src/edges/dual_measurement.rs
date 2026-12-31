//! Measurement wrapper with a lazily cached inverse.

use std::sync::OnceLock;

/// A measurement paired with a lazily initialized cache of its inverse.
///
/// The inverse is computed on first use through [`Self::meas_inv`] and reused
/// for later evaluations. Replacing the measurement with [`Self::set_meas`]
/// clears the cache.
#[derive(Clone)]
pub struct DualMeasurement<T> {
    meas: T,
    meas_inv: OnceLock<T>,
}

impl<T> DualMeasurement<T> {
    /// Wrap a measurement with an empty inverse cache.
    #[must_use]
    pub const fn new(meas: T) -> Self {
        Self {
            meas,
            meas_inv: OnceLock::new(),
        }
    }

    /// Return the underlying measurement.
    #[must_use]
    pub const fn meas(&self) -> &T {
        &self.meas
    }

    /// Consume the wrapper and return the underlying measurement.
    #[must_use]
    pub fn into_meas(self) -> T {
        self.meas
    }

    /// Replace the measurement and invalidate the cached inverse.
    pub fn set_meas(&mut self, meas: T) {
        self.meas = meas;
        self.meas_inv = OnceLock::new();
    }

    /// Return the cached inverse, computing it with `invert` on first use.
    pub fn meas_inv(&self, invert: impl FnOnce(&T) -> T) -> &T {
        self.meas_inv.get_or_init(|| invert(&self.meas))
    }

    /// Return the cached inverse if it has already been computed.
    #[must_use]
    pub fn cached_meas_inv(&self) -> Option<&T> {
        self.meas_inv.get()
    }
}

impl<T> From<T> for DualMeasurement<T> {
    fn from(meas: T) -> Self {
        Self::new(meas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn meas_inv_is_lazy_cached_and_reset_on_set() {
        let calls = Cell::new(0);
        let mut measurement = DualMeasurement::new(3_i32);
        assert_eq!(*measurement.meas(), 3);
        assert!(measurement.cached_meas_inv().is_none());

        let inv = *measurement.meas_inv(|value| {
            calls.set(calls.get() + 1);
            -value
        });
        assert_eq!(inv, -3);
        assert_eq!(measurement.cached_meas_inv().copied(), Some(-3));

        // A cached inverse is returned without invoking the closure again.
        let cached = *measurement.meas_inv(|_| {
            calls.set(calls.get() + 1);
            99
        });
        assert_eq!(cached, -3);
        assert_eq!(calls.get(), 1);

        measurement.set_meas(5);
        assert_eq!(*measurement.meas(), 5);
        assert!(measurement.cached_meas_inv().is_none());
        assert_eq!(*measurement.meas_inv(|value| -value), -5);
        assert_eq!(DualMeasurement::from(7).into_meas(), 7);
    }
}
