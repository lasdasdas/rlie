//! Measurement wrapper with a lazily cached inverse.

use std::sync::OnceLock;

/// A measurement paired with lazily initialized caches derived from it.
///
/// The inverse is computed on first use through [`Self::meas_inv`] and reused
/// for later evaluations. An additional measurement-derived value (for example
/// a cached adjoint of the inverse) can be stored through [`Self::derived`].
/// Replacing the measurement with [`Self::set_meas`] clears both caches.
#[derive(Clone)]
pub struct DualMeasurement<T, D = ()> {
    meas: T,
    meas_inv: OnceLock<T>,
    derived: OnceLock<D>,
}

impl<T> DualMeasurement<T> {
    /// Wrap a measurement with empty caches.
    #[must_use]
    pub const fn new(meas: T) -> Self {
        Self::new_with_derived(meas)
    }
}

impl<T, D> DualMeasurement<T, D> {
    /// Wrap a measurement with empty caches and an explicit derived cache type.
    #[must_use]
    pub(crate) const fn new_with_derived(meas: T) -> Self {
        Self {
            meas,
            meas_inv: OnceLock::new(),
            derived: OnceLock::new(),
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

    /// Replace the measurement and invalidate all cached derived values.
    pub fn set_meas(&mut self, meas: T) {
        self.meas = meas;
        self.meas_inv = OnceLock::new();
        self.derived = OnceLock::new();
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

    /// Return a cached measurement-derived value, computing it with `derive` on first use.
    pub fn derived(&self, derive: impl FnOnce(&T) -> D) -> &D {
        self.derived.get_or_init(|| derive(&self.meas))
    }

    /// Return the cached derived value if it has already been computed.
    #[must_use]
    pub fn cached_derived(&self) -> Option<&D> {
        self.derived.get()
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

    #[test]
    fn derived_cache_is_lazy_and_reset_on_set() {
        let mut measurement: DualMeasurement<i32, i32> = DualMeasurement::new_with_derived(3);
        assert!(measurement.cached_derived().is_none());
        assert_eq!(*measurement.derived(|value| value * value), 9);
        assert_eq!(measurement.cached_derived().copied(), Some(9));
        // Cached value is reused without invoking the closure again.
        assert_eq!(*measurement.derived(|_| 0), 9);
        measurement.set_meas(5);
        assert!(measurement.cached_derived().is_none());
        assert_eq!(*measurement.derived(|value| value * value), 25);
    }
}
