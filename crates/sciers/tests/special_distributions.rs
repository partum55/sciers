//! The distributions, elementary and elliptic functions and error reports of `sciers::special`,
//! from Rust alone.

use sciers::special::{self as sp, Function, SfError};
use sciers::{Array, DType};

#[track_caller]
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol * y.abs(), "{x} is not {y}");
}

/// Made with mpmath at 30 digits, or exact.
#[test]
fn values() {
    near(
        sp::chndtr(0.06803697941167917, 4.562927026646242, 218.45090607107886),
        1.6719504572168e-51,
        1e-11,
    );
    near(
        sp::nctdtr(26.393992933545608, 4.803338925385418, -4.093946788921642),
        1.4568654765e-15,
        1e-9,
    );
    near(
        sp::elliprj(1e-300, 1e-300, 1.0, 2.5),
        414.428_918_625_182_2,
        1e-13,
    );
    near(sp::elliprj(1.0, 1.0, 1.0, 1e300), 3e-300, 1e-13);
    near(
        sp::elliprg(0.0, 1e-300, 1e-300),
        std::f64::consts::FRAC_PI_4 * 1e-150,
        1e-14,
    );
    near(sp::agm(24.0, 6.0), 13.458171481725616, 1e-15);
    near(sp::stirling2(10.0, 3.0), 9330.0, 1e-15);
    assert_eq!(sp::euler(4), [1.0, 0.0, -1.0, 0.0, 5.0]);
    near(sp::bernoulli(12)[12], -691.0 / 2730.0, 1e-14);
    assert_eq!(
        (sp::sindg(180.0), sp::cosdg(90.0), sp::tandg(45.0)),
        (0.0, 0.0, 1.0)
    );
}

#[test]
fn inverses_invert() {
    for p in [1e-12, 0.2, 0.5, 0.9] {
        near(sp::chndtr(sp::chndtrix(p, 3.0, 2.0), 3.0, 2.0), p, 1e-11);
        near(sp::nctdtr(5.0, 1.5, sp::nctdtrit(5.0, 1.5, p)), p, 1e-11);
        near(
            sp::ncfdtr(4.0, 7.0, 2.0, sp::ncfdtri(4.0, 7.0, 2.0, p)),
            p,
            1e-11,
        );
        near(sp::kolmogorov(sp::kolmogi(p)), p, 1e-11);
        near(sp::smirnov(20.0, sp::smirnovi(20.0, p)), p, 1e-10);
        near(sp::betainc(sp::btdtria(p, 2.0, 0.3), 2.0, 0.3), p, 1e-10);
    }
}

#[test]
fn several_results_and_complex_numbers() {
    let u = Array::from_vec(vec![0.0f32, 1.0], &[2]).unwrap();
    let m = Array::from_vec(vec![0.5f32], &[]).unwrap();
    let f = Function::named("ellipj").unwrap();
    assert_eq!((f.arity(), f.results()), (2, 4));
    let all = f.call_all(&[&u, &m]).unwrap();
    assert_eq!(all.len(), 4);
    assert_eq!(
        (all[1].shape(), all[1].dtype()),
        (&[2usize][..], DType::F32)
    );
    assert_eq!(all[1].to_vec::<f32>().unwrap()[0], 1.0);
    assert!(f.call(&[&u, &m]).is_err());

    let z = Array::from_vec(vec![numers::Complex::new(0.0, 1.0)], &[1]).unwrap();
    let f = Function::named_complex("log1p").unwrap();
    let y = f
        .call(&[&z])
        .unwrap()
        .to_vec::<numers::Complex<f64>>()
        .unwrap()[0];
    near(y.re, 0.5 * 2.0_f64.ln(), 1e-15);
    near(y.im, std::f64::consts::FRAC_PI_4, 1e-15);
}

#[test]
fn error_reports() {
    assert_eq!(sp::error("ndtri", &[2.0], f64::NAN), Some(SfError::Domain));
    assert_eq!(sp::error("ndtri", &[f64::NAN], f64::NAN), None);
    assert_eq!(
        sp::error("gamma", &[-1.0], f64::NAN),
        Some(SfError::Singular)
    );
    assert_eq!(sp::error("cbrt", &[8.0], 2.0), None);
    let x = Array::from_vec(vec![2.0, 0.5, 3.0], &[3]).unwrap();
    let y = Function::named("ndtri").unwrap().call(&[&x]).unwrap();
    assert_eq!(sp::errors("ndtri", &[&x], &y).unwrap(), [SfError::Domain]);
}
