//! `sciers::special` against values of higher precision and against identities.

use sciers::special::{self as sp, Family, Function};
use sciers::{Array, DType};

#[track_caller]
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * y.abs(), "{x} is not {y}");
}

/// Made with mpmath at 50 digits.
#[test]
fn values() {
    let table: &[(f64, f64)] = &[
        (sp::gamma(4.5), 11.631728396567448),
        (sp::gamma(-1.5), 2.363271801207355),
        (sp::gammaln(1e6), 12815504.569147611),
        (sp::digamma(0.25), -4.2274535333762655),
        (sp::riemann_zeta(3.0), 1.2020569031595942),
        (sp::riemann_zeta(-3.0), 1.0 / 120.0),
        (sp::zeta(2.0, 1.0), 1.6449340668482264),
        (sp::erf(0.5), 0.5204998778130465),
        (sp::erfc(5.0), 1.537_459_794_428_035e-12),
        (sp::log_ndtr(-40.0), -804.6084420137538),
        (sp::j0(1.0), 0.7651976865579666),
        (sp::y0(1.0), 0.08825696421567696),
        (sp::i0(1.0), 1.2660658777520084),
        (sp::k0(1.0), 0.42102443824070834),
        (sp::jv(0.5, 3.0), 0.06500818287737578),
        (sp::ellipk(0.5), 1.8540746773013719),
        (sp::ellipe(0.5), 1.3506438810476755),
        (sp::exp1(1.0), 0.21938393439552029),
        (sp::expi(1.0), 1.8951178163559368),
        (sp::sici(1.0).0, 0.946083070367183),
        (sp::sici(1.0).1, 0.33740392290096816),
    ];
    for &(x, y) in table {
        near(x, y, 2e-15 * if y.abs() < 0.1 { 5.0 } else { 1.0 });
    }
}

#[test]
fn inverses_invert() {
    for a in [0.3, 0.7, 4.0, 60.0, 3000.0] {
        for p in [1e-30, 1e-5, 0.2, 0.5, 0.9] {
            near(sp::gammainc(a, sp::gammaincinv(a, p)), p, 1e-11);
            near(sp::gammaincc(a, sp::gammainccinv(a, p)), p, 1e-11);
            near(sp::betainc(a, 2.5, sp::betaincinv(a, 2.5, p)), p, 1e-11);
            if p > 0.1 {
                // Else the result is too close to 1.
                near(sp::betaincc(2.5, a, sp::betainccinv(2.5, a, p)), p, 1e-11);
            }
        }
    }
    for p in [1e-300, 1e-20, 0.01, 0.3, 0.5, 0.99] {
        near(sp::ndtr(sp::ndtri(p)), p, 1e-12);
        near(sp::erfc(sp::erfcinv(p)), p, 1e-12);
        near(sp::stdtr(3.5, sp::stdtrit(3.5, p)), p, 1e-12);
        near(sp::expit(sp::logit(p)), p, 1e-12);
    }
}

/// The determinants of Wronski, over the borders between the methods.
#[test]
fn bessel_identities() {
    let pi = std::f64::consts::PI;
    for v in [0.0, 0.3, 0.5, 1.0, 7.7, 25.0, 80.4] {
        for x in [1e-3, 0.5, 1.999, 2.0, 6.0, 21.1, 21.3, 50.0, 400.0] {
            let (j, y) = (sp::jv(v, x), sp::yv(v, x));
            if y.is_finite() && sp::yv(v + 1.0, x).is_finite() {
                let w = sp::jv(v + 1.0, x) * y - j * sp::yv(v + 1.0, x);
                near(w, 2.0 / (pi * x), 1e-12);
            }
            let k = sp::kve(v + 1.0, x);
            if k.is_finite() {
                let w = sp::ive(v, x) * k + sp::ive(v + 1.0, x) * sp::kve(v, x);
                near(w, 1.0 / x, 1e-13);
            }
        }
    }
}

#[test]
fn lambert_solves_its_equation() {
    let z = Array::from_vec(vec![-0.36, -0.1, 0.5, 30.0, 1e10], &[5]).unwrap();
    let k = Array::from_vec(vec![0i64], &[1]).unwrap();
    let w = sp::lambertw(&z, &k).unwrap();
    assert_eq!(w.dtype(), DType::C128);
    let w = w.to_vec::<numers::Complex<f64>>().unwrap();
    for (w, z) in w.iter().zip(z.to_vec::<f64>().unwrap()) {
        near(w.re * w.re.exp(), z, 1e-13);
    }
}

#[test]
fn quadrature_is_exact_for_polynomials() {
    let families = [
        (Family::Legendre, 2.0 / 7.0),
        (Family::ChebyshevT, std::f64::consts::PI * 5.0 / 16.0),
        (Family::Laguerre(0.0), 720.0),
        (Family::Hermite, 15.0 / 8.0 * std::f64::consts::PI.sqrt()),
        (Family::Jacobi(1.0, 1.0), 2.0 / 7.0 - 2.0 / 9.0),
    ];
    for (family, sixth) in families {
        let (x, w, _) = sp::gauss_points(family, 8).unwrap();
        let (x, w) = (x.to_vec::<f64>().unwrap(), w.to_vec::<f64>().unwrap());
        near(
            x.iter().zip(&w).map(|(x, w)| w * x.powi(6)).sum(),
            sixth,
            1e-12,
        );
    }
    assert!(sp::gauss_points(Family::Legendre, 0).is_err());
    assert!(sp::gauss_points(Family::Jacobi(-1.0, 0.0), 3).is_err());
}

#[test]
fn arrays_broadcast_and_keep_single_precision() {
    let a = Array::from_vec(vec![0.5f32, 2.0], &[2, 1]).unwrap();
    let x = Array::from_vec(vec![1.0f32, 2.0, 3.0], &[3]).unwrap();
    let f = Function::named("gammainc").unwrap();
    let y = f.call(&[&a, &x]).unwrap();
    assert_eq!((y.shape(), y.dtype()), (&[2usize, 3][..], DType::F32));
    let n = Array::from_vec(vec![5i64], &[]).unwrap();
    let y = Function::One(sp::gamma).call(&[&n]).unwrap();
    assert_eq!(y.to_vec::<f64>(), Some(vec![24.0]));
    assert!(f.call(&[&a]).is_err());
    assert!(Function::named("nothing").is_none());

    // Threads give what one thread gives.
    let v: Vec<f64> = (0..20_000).map(|i| f64::from(i) * 0.01).collect();
    let y = Function::One(sp::j0).call(&[&Array::from_vec(v.clone(), &[v.len()]).unwrap()]);
    let one: Vec<f64> = v.iter().map(|&x| sp::j0(x)).collect();
    assert_eq!(y.unwrap().to_vec::<f64>().unwrap(), one);
}

#[test]
fn sums_of_exponentials() {
    let a = Array::from_vec(vec![1000.0, 1000.0, -1000.0, 0.0], &[2, 2]).unwrap();
    let (y, sign) = sp::logsumexp(&a, Some(&[1]), None).unwrap();
    let y = y.to_vec::<f64>().unwrap();
    near(y[0], 1000.0 + std::f64::consts::LN_2, 1e-15);
    assert_eq!((y[1], sign.to_vec::<f64>()), (0.0, Some(vec![1.0, 1.0])));
    let p = sp::softmax(&a, Some(&[0]))
        .unwrap()
        .to_vec::<f64>()
        .unwrap();
    assert_eq!(p, [1.0, 1.0, 0.0, 0.0]);
    assert!(sp::softmax(&a, Some(&[2])).is_err());
}
