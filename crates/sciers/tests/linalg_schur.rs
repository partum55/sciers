//! The Schur and QZ forms, matrix equations and functions of matrices; the comparisons with SciPy
//! are in `tests/test_linalg_schur.py`.

use sciers::{Array, DType, linalg};

fn matrix(n: usize, data: &[f64]) -> Array {
    Array::from_vec(data.to_vec(), &[n, data.len() / n]).unwrap()
}

fn values(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

fn close(a: &Array, b: &[f64], tolerance: f64) {
    let a = values(a);
    assert!(
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance),
        "{a:?} != {b:?}"
    );
}

#[test]
fn schur_reorders() {
    // Triangular, with the eigenvalues in the order that is not wanted.
    let a = matrix(3, &[3.0, 1.0, 1.0, 0.0, 2.0, 1.0, 0.0, 0.0, -1.0]);
    let mut left = |w: &[numers::Complex<f64>]| Ok(w.iter().map(|x| x.re < 0.0).collect());
    let s = linalg::schur(&a, Some(&mut left)).unwrap();
    assert_eq!(s.sdim, 1);
    let t = values(&s.t);
    assert!((t[0] + 1.0).abs() < 1e-14 && t[3] == 0.0 && t[6] == 0.0 && t[7] == 0.0);
}

#[test]
fn qz_of_a_singular_pencil_part() {
    let (a, b) = (
        matrix(2, &[1.0, 2.0, 3.0, 4.0]),
        matrix(2, &[1.0, 0.0, 0.0, 0.0]),
    );
    let e = linalg::eig_generalized(&a, &b, false, false).unwrap();
    let beta = e.beta.astype(DType::C128).unwrap();
    let beta = beta.to_vec::<numers::Complex<f64>>().unwrap();
    assert_eq!(beta.iter().filter(|x| x.re == 0.0).count(), 1);
}

#[test]
fn equations() {
    let a = matrix(2, &[-2.0, 1.0, 0.0, -3.0]);
    let q = matrix(2, &[1.0, 0.0, 0.0, 1.0]);
    let (x, perturbed) = linalg::solve_continuous_lyapunov(&a, &q).unwrap();
    assert!(!perturbed);
    close(
        &linalg::solve_sylvester(&a, &matrix(2, &[-2.0, 0.0, 1.0, -3.0]), &q).unwrap(),
        &values(&x),
        1e-14,
    );
    // x = a x a^T + q for a = 0 is q.
    let zero = matrix(2, &[0.0; 4]);
    let x = linalg::solve_discrete_lyapunov(&zero, &q, false).unwrap();
    close(&x, &[1.0, 0.0, 0.0, 1.0], 1e-15);
    // x^2 = 1 has the stabilizing solution 1.
    let one = matrix(1, &[1.0]);
    let nothing = matrix(1, &[0.0]);
    let x = linalg::solve_continuous_are(&nothing, &one, &one, &one, None, None, true).unwrap();
    close(&x, &[1.0], 1e-14);
    let x = linalg::solve_discrete_are(&nothing, &one, &one, &one, None, None, true).unwrap();
    close(&x, &[1.0], 1e-14);
}

#[test]
fn functions() {
    let a = matrix(2, &[4.0, 1.0, 0.0, 9.0]);
    let root = linalg::sqrtm(&a).unwrap();
    assert!(!root.singular && !root.ill_conditioned);
    close(&root.x, &[2.0, 0.2, 0.0, 3.0], 1e-15);
    let log = linalg::logm(&a).unwrap();
    close(&linalg::expm(&log.x).unwrap(), &values(&a), 1e-13);
    close(
        &linalg::fractional_matrix_power(&a, 0.5).unwrap(),
        &[2.0, 0.2, 0.0, 3.0],
        1e-13,
    );
    close(&linalg::signm(&a).unwrap().0, &[1.0, 0.0, 0.0, 1.0], 1e-13);
    let zero = matrix(2, &[0.0; 4]);
    close(&linalg::cosm(&zero).unwrap(), &[1.0, 0.0, 0.0, 1.0], 1e-15);
    close(&linalg::sinhm(&zero).unwrap(), &[0.0; 4], 1e-15);
    let (_, derivative) = linalg::expm_frechet(&zero, &a, false).unwrap();
    close(&derivative, &values(&a), 1e-14);
}

#[test]
fn real_form_of_complex_eigenvalues() {
    let x = matrix(3, &[1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 0.0, -5.0, 4.0]);
    let e = linalg::eig(&x, false, true).unwrap();
    let (wr, vr) = linalg::cdf2rdf(&e.w, e.vr.as_ref().unwrap()).unwrap();
    assert_eq!((wr.dtype(), vr.dtype()), (DType::F64, DType::F64));
    let product = |a: &Array, b: &Array| {
        let (a, b) = (values(a), values(b));
        (0..9)
            .map(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
            .collect::<Vec<f64>>()
    };
    let left = Array::from_vec(product(&x, &vr), &[3, 3]).unwrap();
    close(&left, &product(&vr, &wr), 1e-12);
}
