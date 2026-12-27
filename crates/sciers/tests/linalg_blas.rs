//! `sciers::linalg::blas` and `interpolative` against their definitions.

use numers::linalg::matmul;
use numers::{Array, Complex};
use sciers::linalg::Trans;
use sciers::linalg::blas::{self, Matrix, Triangular, Value};
use sciers::linalg::interpolative::{Rank, id_to_svd, interp_decomp, interp_matrix};

type C = Complex<f64>;

#[test]
fn vectors() {
    let x = [C::new(1.0, 2.0), C::new(-3.0, 0.5)];
    let y = [C::new(0.0, 1.0), C::new(2.0, 2.0)];
    assert_eq!(blas::dotc(&x, &y), C::new(2.0 - 5.0, 1.0 - 7.0));
    assert_eq!(blas::dot(&x, &y), C::new(-2.0 - 7.0, 1.0 - 5.0));
    assert!((blas::nrm2(&[3e200_f64, 4e200]) / 5e200 - 1.0).abs() < 1e-15);
    assert!((blas::nrm2(&[3e-310_f64, 4e-310]) / 5e-310 - 1.0).abs() < 1e-13);
    assert_eq!(blas::iamax(&[1.0_f32, -5.0, 5.0]), Some(1));
    let (c, s, r) = blas::rotg(3.0_f64, 4.0);
    assert!((c * 3.0 + s * 4.0 - r).abs() < 1e-15 && (c * 4.0 - s * 3.0).abs() < 1e-15);
}

#[test]
fn solving_undoes_multiplying() {
    let a = [2.0, 1.0, -1.0, f64::NAN, 4.0, 3.0, f64::NAN, f64::NAN, 0.5];
    let part = Triangular {
        lower: true,
        op: Trans::Transpose,
        unit: false,
    };
    let b: Vec<f64> = (0..6).map(f64::from).collect();
    let mut x = b.clone();
    blas::trmm(1.0, Matrix::new(&a, 3, 3), part, false, &mut x, 3);
    blas::trsm(1.0, Matrix::new(&a, 3, 3), part, false, &mut x, 3);
    assert!(x.iter().zip(&b).all(|(x, b)| (x - b).abs() < 1e-14));
}

#[test]
fn by_name() {
    let x = Array::from_vec(vec![1.0, 2.0, 3.0], &[3]).unwrap();
    // n, offset and increment of either vector
    let found = blas::call("ddot", &[2, 0, 2, 1, -1], &[], &[Some(&x), Some(&x)]).unwrap();
    assert!(matches!(found[..], [Value::Real(9.0)]), "{found:?}"); // 1 * 3 + 3 * 2
    assert!(blas::call("nothing", &[], &[], &[]).is_err());
}

#[test]
fn interpolative() {
    let (m, n, r) = (7, 9, 3);
    let wave = |i: usize| C::new((i as f64 * 1.7).sin(), (i as f64 * 2.3).cos());
    let factor = |rows, cols, k: usize| {
        Array::from_vec(
            (0..rows * cols).map(|i| wave(i * k + 1)).collect(),
            &[rows, cols],
        )
        .unwrap()
    };
    let a = matmul(&factor(m, r, 3), &factor(r, n, 5)).unwrap();
    let id = interp_decomp(&a, Rank::Within(1e-10)).unwrap();
    assert_eq!(id.proj.shape(), [r, n - r]);
    let (a, idx) = (a.to_vec::<C>().unwrap(), id.idx.to_vec::<i64>().unwrap());
    let columns = (0..m).flat_map(|i| idx[..r].iter().map(move |&j| (i, j as usize)));
    let b = columns.map(|(i, j)| a[i * n + j]).collect();
    let b = Array::from_vec(b, &[m, r]).unwrap();
    let p = interp_matrix(&id.idx, &id.proj).unwrap();
    let close = |x: Array| {
        let x = x.to_vec::<C>().unwrap();
        assert!(x.iter().zip(&a).all(|(x, a)| (*x - *a).abs() < 1e-12));
    };
    close(matmul(&b, &p).unwrap());
    let (u, s, v) = id_to_svd(&b, &id.idx, &id.proj).unwrap();
    let s = s.to_vec::<f64>().unwrap();
    let us = u.to_vec::<C>().unwrap();
    let us = us
        .iter()
        .enumerate()
        .map(|(i, u)| *u * C::new(s[i % r], 0.0));
    let us = Array::from_vec(us.collect(), &[m, r]).unwrap();
    let vh = v
        .t()
        .to_vec::<C>()
        .unwrap()
        .iter()
        .map(|x| x.conj())
        .collect();
    close(matmul(&us, &Array::from_vec(vh, &[r, n]).unwrap()).unwrap());
}
