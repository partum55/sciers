//! `sciers::fft` against sums written out and against identities.

use std::f64::consts::PI;

use numers::Complex;
use sciers::fft::{self, Norm};
use sciers::{Array, DType};

#[track_caller]
fn near(x: &Array, y: &[f64], tol: f64) {
    let x = x.astype(DType::F64).unwrap().to_vec::<f64>().unwrap();
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter().zip(y) {
        assert!((a - b).abs() <= tol, "{x:?} is not {y:?}");
    }
}

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

/// The definitions of the four types, without scaling.
fn sum(x: &[f64], sine: bool, kind: u8) -> Vec<f64> {
    let n = x.len();
    (0..n)
        .map(|k| {
            let term = |j: usize| {
                let (j_, k_, n_) = (j as f64, k as f64, n as f64);
                let angle = match (sine, kind) {
                    (false, 1) => PI * j_ * k_ / (n_ - 1.0),
                    (false, 2) => PI * k_ * (2.0 * j_ + 1.0) / (2.0 * n_),
                    (false, 3) => PI * j_ * (2.0 * k_ + 1.0) / (2.0 * n_),
                    (true, 1) => PI * (j_ + 1.0) * (k_ + 1.0) / (n_ + 1.0),
                    (true, 2) => PI * (k_ + 1.0) * (2.0 * j_ + 1.0) / (2.0 * n_),
                    (true, 3) => PI * (j_ + 1.0) * (2.0 * k_ + 1.0) / (2.0 * n_),
                    _ => PI * (2.0 * j_ + 1.0) * (2.0 * k_ + 1.0) / (4.0 * n_),
                };
                let once = match (sine, kind) {
                    (false, 1) => j == 0 || j == n - 1,
                    (false, 3) => j == 0,
                    (true, 3) => j == n - 1,
                    _ => false,
                };
                let weight = if once { 1.0 } else { 2.0 };
                weight * x[j] * if sine { angle.sin() } else { angle.cos() }
            };
            (0..n).map(term).sum()
        })
        .collect()
}

#[test]
fn cosine_and_sine_transforms() {
    for n in [2, 3, 8, 9] {
        let x: Vec<f64> = (0..n).map(|j| (j as f64 + 0.3).sin()).collect();
        for kind in 1..=4 {
            for (sine, forward, back) in [
                (false, fft::dct as F, fft::idct as F),
                (true, fft::dst as F, fft::idst as F),
            ] {
                let y = forward(&array(&x), kind, None, -1, Norm::Backward, None).unwrap();
                near(&y, &sum(&x, sine, kind), 1e-12);
                for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
                    let y = forward(&array(&x), kind, None, 0, norm, None).unwrap();
                    near(&back(&y, kind, None, 0, norm, None).unwrap(), &x, 1e-13);
                }
            }
        }
    }
}

type F = fn(&Array, u8, Option<usize>, isize, Norm, Option<bool>) -> sciers::Result<Array>;

#[test]
fn many_lanes_and_single_precision() {
    let data: Vec<f32> = (0..300 * 200).map(|j| (j % 17) as f32).collect();
    let x = Array::from_vec(data.clone(), &[300, 200]).unwrap();
    let y = fft::dctn(&x, 2, None, None, Norm::Ortho, None).unwrap();
    assert_eq!(y.dtype(), DType::F32);
    let back = fft::idctn(&y, 2, None, None, Norm::Ortho, None).unwrap();
    let data: Vec<f64> = data.into_iter().map(f64::from).collect();
    near(&back, &data, 1e-4);
    let padded = fft::dstn(&x, 4, Some(&[5]), None, Norm::Backward, None).unwrap();
    assert_eq!(padded.shape(), &[300, 5]);
    assert!(fft::dct(&x, 5, None, -1, Norm::Backward, None).is_err());
}

#[test]
fn hermitian_transforms() {
    let x = array(&[1.0, -2.0, 0.5, 4.0, 3.0, 2.0]);
    let x = x.reshape(&[2, 3]).unwrap();
    for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
        let y = fft::ihfft2(&x, None, None, norm).unwrap();
        assert_eq!(y.shape(), &[2, 2]);
        let back = fft::hfft2(&y, Some(&[2, 3]), None, norm).unwrap();
        near(&back, &[1.0, -2.0, 0.5, 4.0, 3.0, 2.0], 1e-13);
    }
    let y = fft::ihfftn(&x, None, Some(&[1]), Norm::Backward).unwrap();
    let want = fft::ihfft(&x, None, 1, Norm::Backward).unwrap();
    assert_eq!(
        y.to_vec::<Complex<f64>>().unwrap(),
        want.to_vec::<Complex<f64>>().unwrap()
    );
}

#[test]
fn hankel_transform() {
    let n = 64;
    let a: Vec<f64> = (0..n).map(|j| (j as f64 * 0.1).cos()).collect();
    for bias in [0.0, 0.2, -0.3] {
        let offset = fft::fhtoffset(0.05, 0.5, 0.0, bias);
        let y = fft::fht(&array(&a), 0.05, 0.5, offset, bias).unwrap();
        near(&fft::ifht(&y, 0.05, 0.5, offset, bias).unwrap(), &a, 1e-10);
    }
    assert!(fft::fht_is_singular(-3.5, 0.5, false));
    assert!(fft::fht_is_singular(-2.5, 0.5, true));
    assert!(!fft::fht_is_singular(-4.0, 1.0, false));
}

#[test]
fn fast_lengths() {
    let smooth = |mut n: usize, primes: &[usize]| {
        for &p in primes {
            while n.is_multiple_of(p) {
                n /= p;
            }
        }
        n == 1
    };
    for real in [false, true] {
        let primes: &[usize] = if real { &[2, 3, 5] } else { &[2, 3, 5, 7, 11] };
        for n in 1..3000 {
            let next = fft::next_fast_len(n, real);
            let prev = fft::prev_fast_len(n, real);
            assert_eq!(next, (n..).find(|&m| smooth(m, primes)).unwrap());
            assert_eq!(prev, (1..=n).rev().find(|&m| smooth(m, primes)).unwrap());
        }
    }
    assert_eq!(fft::next_fast_len(0, true), 0);
    assert_eq!(fft::next_fast_len(usize::MAX, true), usize::MAX);
}
