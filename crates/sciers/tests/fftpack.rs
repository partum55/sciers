//! `sciers::fftpack` against sums written out and against functions with known derivatives.

use std::f64::consts::TAU;

use sciers::{Array, fftpack};

#[track_caller]
fn near(x: &Array, y: &[f64]) {
    let x = x.to_vec::<f64>().unwrap();
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter().zip(y) {
        assert!((a - b).abs() <= 1e-10, "{x:?} is not {y:?}");
    }
}

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

/// `f` at `n` points of a period.
fn samples(n: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..n).map(|j| f(TAU * j as f64 / n as f64)).collect()
}

#[test]
fn packed_order() {
    for n in 1..9 {
        let x: Vec<f64> = (0..n).map(|j| (j * j) as f64 - 3.0).collect();
        let sum = |k: usize, f: fn(f64) -> f64| -> f64 {
            let angle = |j: usize| TAU * (j * k) as f64 / n as f64;
            (0..n).map(|j| x[j] * f(angle(j))).sum()
        };
        let y: Vec<f64> = (0..n)
            .map(|i| match i % 2 {
                0 if i > 0 => -sum(i / 2, f64::sin),
                _ => sum(i.div_ceil(2), f64::cos),
            })
            .collect();
        let ours = fftpack::rfft(&array(&x), None, -1).unwrap();
        near(&ours, &y);
        near(&fftpack::irfft(&ours, None, 0).unwrap(), &x);
    }
    near(&fftpack::rfftfreq(4, 0.5).unwrap(), &[0.0, 0.5, 0.5, 1.0]);
    assert!(fftpack::rfftfreq(usize::MAX, 1.0).is_err());
}

#[test]
fn operators() {
    let (n, p) = (16, TAU);
    let x = array(&samples(n, |u| (2.0 * u).sin() + 1.0));
    let double = |f: fn(f64) -> f64, w: f64| samples(n, |u| w * f(2.0 * u));
    near(&fftpack::diff(&x, 1, p).unwrap(), &double(f64::cos, 2.0));
    near(&fftpack::diff(&x, -1, p).unwrap(), &double(f64::cos, -0.5));
    near(
        &fftpack::diff(&x, 2, 1.0).unwrap(),
        &double(f64::sin, -4.0 * TAU * TAU),
    );
    near(&fftpack::hilbert(&x).unwrap(), &double(f64::cos, 1.0));
    near(&fftpack::ihilbert(&x).unwrap(), &double(f64::cos, -1.0));
    let (s, c) = (1f64.sinh(), 1f64.cosh());
    near(
        &fftpack::tilbert(&x, 0.5, p).unwrap(),
        &double(f64::cos, c / s),
    );
    near(
        &fftpack::itilbert(&x, 0.5, p).unwrap(),
        &double(f64::cos, -s / c),
    );
    near(
        &fftpack::cs_diff(&x, 0.5, 0.5, p).unwrap(),
        &double(f64::cos, -c / s),
    );
    near(
        &fftpack::sc_diff(&x, 0.5, 0.5, p).unwrap(),
        &double(f64::cos, s / c),
    );
    // Where both functions overflow.
    near(
        &fftpack::cs_diff(&x, 1e3, 1e3, p).unwrap(),
        &double(f64::cos, -1.0),
    );
    let same = x.to_vec::<f64>().unwrap();
    near(&fftpack::ss_diff(&x, 1e3, 1e3, p).unwrap(), &same);
    near(&fftpack::cc_diff(&x, 1e3, 1e3, p).unwrap(), &same);
    let moved = samples(n, |u| (2.0 * (u + 0.3)).sin() + 1.0);
    near(&fftpack::shift(&x, 0.3, p).unwrap(), &moved);
    assert!(fftpack::shift(&x, 0.3, 0.0).is_err());
    assert!(fftpack::hilbert(&array(&[])).is_err());
}
