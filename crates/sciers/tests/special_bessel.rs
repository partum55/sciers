//! Bessel and related functions of `sciers::special` against values of mpmath and identities.

use faer::c64;
use sciers::Array;
use sciers::special::{self as sp, BesselZeros, Function};

#[track_caller]
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * y.abs(), "{x} is not {y}");
}

#[track_caller]
fn close(x: c64, y: c64, tol: f64) {
    assert!((x - y).norm() <= tol * y.norm(), "{x} is not {y}");
}

#[test]
fn bessel() {
    // The Wronskian `J H' - J' H = 2i / (pi z)`, on both sides of the plane.
    for z in [
        c64::new(2.5, 1.0),
        c64::new(-30.0, 4.0),
        c64::new(0.1, -0.2),
    ] {
        let (v, w) = (1.3, c64::new(0.0, 2.0 / std::f64::consts::PI) / z);
        let j = |v| sp::cjv(v, z);
        let h = |v| sp::hankel1(v, z);
        close(j(v + 1.0) * h(v) - j(v) * h(v + 1.0), w, 1e-12);
    }
    close(
        sp::cyv(2.5, c64::new(3.0, 0.0)),
        c64::new(sp::yv(2.5, 3.0), 0.0),
        1e-13,
    );
    // SciPy gives 0 and worse for scaled functions of large order far from the origin.
    close(
        sp::cyve(100.0, c64::new(-776.7665321196724, 191.39946337118593)),
        c64::new(-0.000_247_051_449_321_258_1, -0.003_146_262_773_618_769),
        1e-12,
    );
    let [ai, aip, bi, bip] = sp::airy(1.5);
    near(ai * bip - aip * bi, std::f64::consts::FRAC_1_PI, 1e-13);
    near(sp::spherical_jn(0, 2.0), 2f64.sin() / 2.0, 1e-15);
    near(sp::spherical_in(2, 1e-100), 1e-200 / 15.0, 1e-13);
}

#[test]
fn integrals() {
    near(sp::itairy(8.7)[0], 0.333_333_331_326_371_2, 1e-13);
    near(sp::itstruve0(40.0), 3.148_417_627_447_185_6, 1e-13);
    near(sp::it2i0k0(600.0).1, 2.254_089_112_030_146_9e-265, 1e-12);
    near(sp::ber(10.0), 138.840_465_941_632_66, 1e-13);
    close(
        sp::modfresnelp(-1.8).0,
        c64::new(1.262_022_499_780_026_5, 1.520_137_738_436_284_2),
        1e-13,
    );
    // Away from the origin the complex Fresnel integrals are the real ones.
    let (s, c) = sp::cfresnel(c64::new(4.0, 0.0));
    let (rs, rc) = sp::fresnel(4.0);
    assert_eq!((s.re, c.re), (rs, rc));
}

#[test]
fn zeros_and_dispatch() {
    for z in sp::bessel_zeros(BesselZeros::J, 2.0, 5) {
        assert!(sp::jv(2.0, z).abs() < 1e-14);
    }
    for z in sp::complex_y_zeros(0, 3) {
        assert!(sp::cyv(0.0, z).norm() < 1e-14);
    }
    for z in sp::erf_zeros(3) {
        assert!(sp::cerf(z).norm() < 1e-13);
    }
    // A function of complex arguments by name, and of real ones with a complex result.
    let x = Array::from_vec(vec![1.0], &[1]).unwrap();
    let wofz = Function::named("wofz").unwrap().call_all(&[&x]).unwrap();
    assert!(wofz[0].dtype().is_complex());
    let airy = Function::named("airy").unwrap().call_all(&[&x]).unwrap();
    assert_eq!(airy.len(), 4);
    assert!(Function::named_complex("struve").is_none());
}
