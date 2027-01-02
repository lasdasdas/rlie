#![allow(clippy::float_cmp)]

use std::sync::Arc;

use rlie::kernels::Kernel;
use rlie::kernels::huber::Huber;
use rlie::kernels::l2::L2;

fn assert_finite(x: f64, ctx: &str) {
    assert!(x.is_finite(), "{ctx}: expected finite, got {x}");
}

fn check_kernel_contract<K>(name: &str, kernel: &K, valid_k: Option<f64>)
where
    K: Kernel + Clone + Send + Sync + 'static,
{
    let invalid_chi2 = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -1e-12];
    for &chi2 in &invalid_chi2 {
        assert_eq!(
            kernel.weight(chi2),
            1.0,
            "{name}: invalid chi2 weight fallback"
        );
        assert_eq!(kernel.rho(chi2), 0.0, "{name}: invalid chi2 rho fallback");
    }

    let samples = [0.0, 1e-12, 1e-6, 0.1, 1.0, 4.0, 100.0, 1e6];
    for &chi2 in &samples {
        let w = kernel.weight(chi2);
        let rho = kernel.rho(chi2);
        assert_finite(w, &format!("{name} weight chi2={chi2}"));
        assert_finite(rho, &format!("{name} rho chi2={chi2}"));
        assert!(
            w > 0.0,
            "{name}: weight should be positive for valid chi2={chi2}"
        );
        assert!(
            rho >= 0.0,
            "{name}: rho should be non-negative for valid chi2={chi2}"
        );
    }

    // rho/weight relationship: d/dchi2 rho(chi2) == weight(chi2) for valid inputs.
    for &chi2 in &[1e-6, 0.1, 1.0, 4.0, 9.0, 100.0] {
        let w = kernel.weight(chi2);
        let h = (chi2.abs() * 1e-6).max(1e-8);
        let rho_plus = kernel.rho(chi2 + h);
        let rho_minus = kernel.rho((chi2 - h).max(0.0));
        let denom = if chi2 - h >= 0.0 { 2.0 * h } else { chi2 + h };
        let numerical = (rho_plus - rho_minus) / denom;
        assert!(
            (numerical - w).abs() <= 1e-4 * (1.0 + w.abs()),
            "{name}: rho/weight mismatch at chi2={chi2}: numerical={numerical} weight={w}"
        );
    }

    // boundary/large behavior
    assert_eq!(kernel.weight(0.0), 1.0, "{name}: zero weight");
    assert_finite(kernel.rho(0.0), &format!("{name} zero rho"));
    let w_large = kernel.weight(1e12);
    assert_finite(w_large, &format!("{name} large weight"));
    assert!(
        w_large > 0.0 && w_large <= 1.0,
        "{name}: large chi2 weight in (0,1]"
    );

    // clone/shared behavior
    let cloned = kernel.clone();
    for &chi2 in &[0.0, 0.25, 4.0, 100.0] {
        assert_eq!(
            cloned.weight(chi2),
            kernel.weight(chi2),
            "{name}: clone weight"
        );
        assert_eq!(cloned.rho(chi2), kernel.rho(chi2), "{name}: clone rho");
    }
    let arc: Arc<dyn Kernel + Send + Sync> = Arc::new(kernel.clone());
    let arc2 = arc.clone();
    for &chi2 in &[0.0, 0.25, 4.0, 100.0] {
        assert_eq!(
            arc2.weight(chi2),
            kernel.weight(chi2),
            "{name}: shared weight"
        );
        assert_eq!(arc2.rho(chi2), kernel.rho(chi2), "{name}: shared rho");
    }

    if let Some(k) = valid_k {
        // boundary at chi2 == k^2
        let boundary = k * k;
        assert_eq!(kernel.weight(boundary), 1.0, "{name}: boundary weight");
        assert!(
            (kernel.rho(boundary) - boundary).abs() < 1e-10,
            "{name}: boundary rho"
        );
        let just_above = boundary * (1.0 + 1e-9);
        assert!(
            kernel.weight(just_above) <= 1.0,
            "{name}: just above boundary"
        );
    }
}

#[test]
fn l2_kernel_contract() {
    let k = L2;
    check_kernel_contract("L2", &k, None);
    // L2-specific: constant weight and identity rho
    for &chi2 in &[0.0, 1e-12, 1.0, 1e6] {
        assert_eq!(k.weight(chi2), 1.0);
        assert_eq!(k.rho(chi2), chi2);
    }
}

#[test]
fn huber_kernel_contract() {
    let k = Huber::try_new(1.5).unwrap();
    check_kernel_contract("Huber(k=1.5)", &k, Some(1.5));

    // boundary / regime-specific checks
    assert_eq!(k.weight(0.0), 1.0);
    assert_eq!(k.rho(0.0), 0.0);
    let k2 = 1.5 * 1.5;
    assert_eq!(k.weight(k2), 1.0);
    assert!((k.rho(k2) - k2).abs() < 1e-10);
    let above = 16.0_f64;
    let expected_w = 1.5 / above.sqrt();
    assert!((k.weight(above) - expected_w).abs() < 1e-12);
    assert!(k.weight(above) < k.weight(k2));

    // tiny value
    let tiny = 1e-18;
    assert_eq!(k.weight(tiny), 1.0);
    assert!((k.rho(tiny) - tiny).abs() < 1e-30);
}

#[test]
fn huber_invalid_k_fallback_contract() {
    // Invalid k falls back to L2-like neutral behavior as documented by implementation.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let k = Huber::new_unchecked(bad);
        assert_eq!(k.weight(10.0), 1.0, "bad k={bad} weight fallback");
        assert_eq!(k.rho(10.0), 0.0, "bad k={bad} rho fallback");
        // also check normal chi2 values
        assert_eq!(k.weight(0.0), 1.0);
        assert_eq!(k.rho(0.0), 0.0);
    }
}
