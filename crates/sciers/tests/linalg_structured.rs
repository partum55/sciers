//! Properties of the structured part of `sciers::linalg` that need no reference.

use numers::{Array, DType, linalg::matmul};
use sciers::linalg;

fn vec(a: &Array) -> Vec<f64> {
    a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()
}

fn assert_close(a: &Array, b: &Array) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in vec(a).into_iter().zip(vec(b)) {
        assert!((x - y).abs() < 1e-10, "{x} != {y}");
    }
}

fn array(data: &[f64]) -> Array {
    Array::from_vec(data.to_vec(), &[data.len()]).unwrap()
}

#[test]
fn toeplitz_systems_solve_what_the_matrix_multiplies() {
    let (c, r) = (array(&[5.0, 1.0, -2.0, 0.5]), array(&[5.0, 2.0, 0.0, 1.0]));
    let b = array(&[1.0, 2.0, 3.0, 4.0]);
    let x = linalg::solve_toeplitz(&c, &r, &b).unwrap();
    assert_close(&linalg::matmul_toeplitz(&c, &r, &x).unwrap(), &b);
    let t = linalg::toeplitz(&c, &r).unwrap();
    assert_close(&matmul(&t, &x).unwrap(), &b);
}

#[test]
fn an_updated_qr_factorization_multiplies_back() {
    let q = linalg::hadamard(4).unwrap().astype(DType::F64).unwrap();
    let half = Array::from_vec([0.5, 0.5, 0.5, 0.5].repeat(4), &[4, 4]).unwrap();
    let q = numers::ufunc::call(
        numers::ufunc::Ufunc::Multiply,
        &[
            numers::ufunc::Arg::Array(&q),
            numers::ufunc::Arg::Array(&half),
        ],
        None,
    )
    .unwrap()
    .array;
    let r = Array::from_vec(
        vec![2.0, 1.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0],
        &[4, 3],
    )
    .unwrap();
    let (u, v) = (array(&[1.0, 0.0, -1.0, 2.0]), array(&[0.0, 1.0, 1.0]));
    let (q1, r1) = linalg::qr_update(&q, &r, &u, &v).unwrap();
    let mut expected = vec(&matmul(&q, &r).unwrap());
    for i in 0..4 {
        for j in 0..3 {
            expected[3 * i + j] += vec(&u)[i] * vec(&v)[j];
        }
    }
    let expected = Array::from_vec(expected, &[4, 3]).unwrap();
    assert_close(&matmul(&q1, &r1).unwrap(), &expected);
}

#[test]
fn balancing_is_a_similarity() {
    let a = Array::from_vec(vec![1.0, 1e4, 0.0, 1e-4, 2.0, 1.0, 0.0, 1e3, 3.0], &[3, 3]).unwrap();
    let (b, scaling, perm) = linalg::matrix_balance(&a, true, true).unwrap();
    let (a, b, d) = (vec(&a), vec(&b), vec(&scaling));
    let perm: Vec<usize> = vec(&perm).into_iter().map(|p| p as usize).collect();
    // `T[perm[j], j] = d[perm[j]]`, and `a @ T == T @ b`.
    for j in 0..3 {
        for i in 0..3 {
            let got = a[3 * perm[i] + perm[j]] * d[perm[j]] / d[perm[i]];
            assert!((got - b[3 * i + j]).abs() <= 1e-12 * got.abs());
        }
    }
}
