//! `sciers::linalg::lapack`: factors that other functions of it read, and failure in `info`.

use sciers::Array;
use sciers::linalg::lapack::{self, Value};

fn array(x: &[f64], shape: &[usize]) -> Array {
    Array::from_vec(x.to_vec(), shape).unwrap()
}

fn numbers(x: &Value) -> Vec<f64> {
    match x {
        Value::Array(a) => a.astype(sciers::DType::F64).unwrap().to_vec().unwrap(),
        other => panic!("{other:?} is no array"),
    }
}

fn taken(x: &Value) -> &Array {
    match x {
        Value::Array(a) => a,
        other => panic!("{other:?} is no array"),
    }
}

#[test]
fn factors_go_from_one_function_to_the_next() {
    // Indefinite, with a 0 first, so that the pivots are 2 by 2.
    let a = array(&[0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 3.0, 0.0], &[3, 3]);
    let b = array(&[8.0, 10.0, 8.0], &[3]);
    for lower in [0, 1] {
        let f = lapack::call("dsytrf", &[lower], &[], &[Some(&a)]).unwrap();
        assert!(numbers(&f[1]).iter().any(|&p| p < 0.0));
        let args = [Some(taken(&f[0])), Some(taken(&f[1])), Some(&b)];
        let x = lapack::call("dsytrs", &[lower], &[], &args).unwrap();
        let close = |(x, want): (&f64, f64)| (x - want).abs() < 1e-14;
        assert!(
            numbers(&x[0]).iter().zip([1.0, 2.0, 3.0]).all(close),
            "{x:?}"
        );
    }
}

#[test]
fn failure_is_in_info() {
    let a = array(&[1.0, 2.0, 2.0, 1.0], &[2, 2]);
    let out = lapack::call("dpotrf", &[1, 1], &[], &[Some(&a)]).unwrap();
    assert!(matches!(out[1], Value::Index(2)), "{out:?}");
    assert!(lapack::call("dnothing", &[], &[], &[]).is_err());
}

#[test]
fn every_name_has_a_family() {
    // Without arguments a function that exists says that they are missing, or that they do not fit.
    for (name, ..) in lapack::names() {
        let out = lapack::call(&name, &[], &[], &[]);
        assert!(
            !matches!(out, Err(sciers::Error::NotImplemented(_))),
            "{name}"
        );
    }
}
