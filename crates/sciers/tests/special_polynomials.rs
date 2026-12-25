//! Hypergeometric functions and the functions built on them, against identities.

use faer::c64;
use sciers::special as sp;

#[track_caller]
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * y.abs(), "{x} is not {y}");
}

#[test]
fn hypergeometric() {
    // Elementary cases: DLMF 13.6.1, 15.4.1 and 15.4.2.
    for x in [-30.0, -2.0, -0.3, 0.4, 7.0, 45.0] {
        near(sp::hyp1f1(1.0, 2.0, x), x.exp_m1() / x, 1e-13);
        near(sp::hyp0f1(0.5, -x * x / 4.0), x.cos(), 1e-12);
    }
    for x in [-1e6, -5.0, -0.9, 0.3, 0.99, 1.0 - 1e-9] {
        near(sp::hyp2f1(1.0, 1.0, 2.0, x), -(-x).ln_1p() / x, 1e-12);
    }
    let z = c64::new(0.5, 0.866);
    let f = sp::chyp2f1(1.0, 1.0, 2.0, z);
    assert!((f + (c64::new(1.0, 0.0) - z).ln() / z).norm() < 1e-13);
    // `U(a, a + 1, x) = x^-a`, DLMF 13.6.4.
    for a in [-7.3, -0.5, 0.2, 2.5, 30.0] {
        for x in [1e-3, 0.7, 4.0, 60.0] {
            near(sp::hyperu(a, a + 1.0, x), x.powf(-a), 1e-12);
        }
    }
}

#[test]
fn wright() {
    // `wright_bessel(0, b, x) = e^x / gamma(b)`, and the omega function solves its equation.
    near(sp::wright_bessel(0.0, 3.0, 2.0), 2f64.exp() / 2.0, 1e-14);
    near(
        sp::log_wright_bessel(1.0, 1.0, 1e8),
        sp::i0e(2e4).ln() + 2e4,
        1e-12,
    );
    for x in [-30.0, -2.5, 0.5, 1.0, 50.0, 1e10] {
        let w = sp::wrightomega(x);
        near(w + w.ln(), x, 1e-14);
    }
    for z in [
        c64::new(-1.0, 3.14),
        c64::new(3.0, -9.0),
        c64::new(-1.001, 3.1416),
    ] {
        let w = sp::cwrightomega(z);
        let r = w + w.ln() - z;
        let turns = r.im / std::f64::consts::TAU;
        assert!(
            r.re.abs() < 1e-14 && (turns - turns.round()).abs() < 1e-14,
            "{z}"
        );
    }
}

#[test]
fn fractional_degrees() {
    // `P_{1/2}(1) = 1`, `T_{1/2}(cos t) = cos(t / 2)`.
    near(sp::eval_legendre(0.5, 1.0), 1.0, 1e-15);
    near(sp::eval_chebyt(0.5, 0.3f64.cos()), 0.15f64.cos(), 1e-14);
}

#[test]
fn legendre() {
    // `P_2`, the addition theorem of the spherical harmonics and the Wronskian of `P` and `Q`.
    let p = sp::legendre_p(2, 0.5);
    assert_eq!((p.0, p.1, p.2), (-0.125, 1.5, 3.0));
    let sum: f64 = (-6..=6)
        .map(|m| sp::sph_legendre_p(6, m, 0.7).0.powi(2))
        .sum();
    near(sum, 13.0 / (4.0 * std::f64::consts::PI), 1e-13);
    let x = 0.4;
    let (q, dq) = sp::legendre_q(0, 3, c64::new(x, 0.0), true);
    let p = sp::legendre_p(3, x);
    near(p.0 * dq[3].re - p.1 * q[3].re, 1.0 / (1.0 - x * x), 1e-13);
    near(sp::lpmv(1.0, 1.0, x), -(1.0 - x * x).sqrt(), 1e-15);
}

#[test]
fn parabolic_cylinder() {
    // `D_2(x) = (x^2 - 1) e^{-x^2/4}`, and the Wronskians of DLMF 12.2.
    for x in [-6.0, -0.5, 1.5, 7.0] {
        near(
            sp::pbdv(2.0, x).0,
            (x * x - 1.0) * (-x * x / 4.0).exp(),
            1e-12,
        );
        let (d, dd) = sp::pbdv(0.3, x);
        let (v, dv) = sp::pbvv(0.3, x);
        near(d * dv - dd * v, (2.0 / std::f64::consts::PI).sqrt(), 1e-9);
    }
    // The solutions `W(a, x)` and `W(a, -x)` have the Wronskian 1.
    let (w, dw) = sp::pbwa(1.5, 2.0);
    let (m, dm) = sp::pbwa(1.5, -2.0);
    near(-w * dm - dw * m, 1.0, 1e-12);
}

#[test]
fn mathieu() {
    // At `q = 0` they are sines and cosines.
    assert_eq!(sp::mathieu_a(3.0, 0.0), 9.0);
    let (value, slope) = sp::mathieu_sem(2.0, 0.0, 30.0);
    near(value, 3f64.sqrt() / 2.0, 1e-14);
    near(slope, 1.0, 1e-14);
    // The Wronskian of the two kinds of the modified functions is `2 / pi`.
    for x in [0.0, 0.7, 2.0] {
        let (a, ad) = sp::mathieu_modcem1(3.0, 40.0, x);
        let (b, bd) = sp::mathieu_modcem2(3.0, 40.0, x);
        near(a * bd - ad * b, 2.0 / std::f64::consts::PI, 1e-9);
    }
}

#[test]
fn spheroidal_and_ellipsoidal() {
    // At `c = 0` the functions are those of Legendre, of the characteristic value `n (n + 1)`.
    near(sp::pro_cv(1.0, 3.0, 0.0), 12.0, 1e-14);
    near(sp::pro_ang1(0.0, 2.0, 0.0, 0.5).0, -0.125, 1e-13);
    // The Wronskians of the radial functions, `1 / (c (x^2 -+ 1))`.
    let (a, ad) = sp::pro_rad1(1.0, 3.0, 2.0, 1.2);
    let (b, bd) = sp::pro_rad2(1.0, 3.0, 2.0, 1.2);
    near(a * bd - ad * b, 1.0 / (2.0 * (1.2 * 1.2 - 1.0)), 1e-10);
    let (a, ad) = sp::obl_rad1(2.0, 3.0, 4.0, 0.3);
    let (b, bd) = sp::obl_rad2(2.0, 3.0, 4.0, 0.3);
    near(a * bd - ad * b, 1.0 / (4.0 * (0.3 * 0.3 + 1.0)), 1e-10);
    // `E^1_0 = 1`, and its integrals.
    assert_eq!(sp::ellip_harm(5.0, 8.0, 0.0, 1.0, 2.5, 1.0, 1.0), 1.0);
    near(
        sp::ellip_normal(5.0, 8.0, 0.0, 1.0),
        4.0 * std::f64::consts::PI,
        1e-12,
    );
}
