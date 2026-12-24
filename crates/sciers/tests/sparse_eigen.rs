//! A few eigenvalues and singular values.

use numers::{Array, Complex};
use sciers::sparse::linalg::*;
use sciers::sparse::{Compressed, linalg};

const N: usize = 100;

/// The second difference of `N` points in CSR: the eigenvalues are `4 sin^2(j pi / (2 N + 2))`.
fn laplacian() -> Compressed {
    let (mut p, mut j, mut x) = (vec![0_i32], Vec::new(), Vec::new());
    for r in 0..N {
        for c in r.saturating_sub(1)..(r + 2).min(N) {
            j.push(c as i32);
            x.push(if r == c { 2.0 } else { -1.0 });
        }
        p.push(j.len() as i32);
    }
    let nnz = j.len();
    Compressed::new(
        N,
        N,
        &Array::from_vec(p, &[N + 1]).unwrap(),
        &Array::from_vec(j, &[nnz]).unwrap(),
        &Array::from_vec::<f64>(x, &[nnz]).unwrap(),
    )
    .unwrap()
}

fn exact(j: usize) -> f64 {
    4.0 * (j as f64 * std::f64::consts::PI / (2 * N + 2) as f64)
        .sin()
        .powi(2)
}

fn floats(a: &Array) -> Vec<f64> {
    a.to_vec().unwrap()
}

fn close(a: &[f64], b: &[f64], tol: f64) {
    assert!(
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tol),
        "{a:?} != {b:?}"
    );
}

#[test]
fn largest_and_nearest_a_shift() {
    let a = laplacian();
    let found = eigsh(&a, 3, EigenOptions::default()).unwrap();
    assert!(found.converged);
    close(
        &floats(&found.values),
        &[exact(N - 2), exact(N - 1), exact(N)],
        1e-12,
    );
    // Shift-invert at 0 with the factors of the matrix itself.
    let lu = SparseLu::new(&a, &LuOptions::default()).unwrap();
    let options = EigenOptions {
        sigma: Some(Complex { re: 0.0, im: 0.0 }),
        solve: Some(&lu),
        ..Default::default()
    };
    let found = eigsh(&a, 3, options).unwrap();
    close(
        &floats(&found.values),
        &[exact(1), exact(2), exact(3)],
        1e-12,
    );
    let general = eigs(&a, 2, EigenOptions::default()).unwrap();
    let w: Vec<Complex<f64>> = general.values.to_vec().unwrap();
    assert!((w[1].re - exact(N)).abs() < 1e-12 && w[1].im.abs() < 1e-12);
}

#[test]
fn singular_values_and_lobpcg() {
    let a = laplacian();
    for solver in [SvdSolver::Arpack, SvdSolver::Propack] {
        let options = SvdsOptions {
            solver,
            ..Default::default()
        };
        let found = svds(&a, 2, options).unwrap();
        assert!(found.converged);
        close(&floats(&found.s), &[exact(N - 1), exact(N)], 1e-10);
    }
    let x = Array::from_vec(
        (0..2 * N).map(|i| ((i * 37 % 101) as f64).sin()).collect(),
        &[N, 2],
    )
    .unwrap();
    let lu = linalg::SparseLu::new(&a, &LuOptions::default()).unwrap();
    let options = LobpcgOptions {
        m: Some(&lu),
        largest: false,
        tol: Some(1e-9),
        ..Default::default()
    };
    let found = lobpcg(&a, &x, options).unwrap();
    close(&floats(&found.values), &[exact(1), exact(2)], 1e-12);
    assert!(found.warnings.is_empty(), "{:?}", found.warnings);
}
