//! Properties of `sciers::linalg` that need no reference: residuals and identities.

use numers::{Array, DType, Order, Scalar, linalg::matmul};
use proptest::prelude::*;
use sciers::linalg::{self, SolveOptions, Structure, Trans};

fn vec(a: &Array) -> Vec<f64> {
    a.astype(DType::F64).unwrap().to_vec::<f64>().unwrap()
}

fn norm(a: &Array) -> f64 {
    vec(a).iter().fold(0.0, |m, x| m.max(x.abs()))
}

fn distance(a: &Array, b: &Array) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let pairs = vec(a).into_iter().zip(vec(b));
    pairs.fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

fn square(max: usize) -> impl Strategy<Value = Array> {
    (1..=max).prop_flat_map(|n| {
        prop::collection::vec(-1.0..1.0f64, n * n)
            .prop_map(move |v| Array::from_vec(v, &[n, n]).unwrap())
    })
}

/// `a` with so much on its diagonal that it is well-conditioned.
fn dominant(a: &Array) -> Array {
    let mut a = a.copy(Order::C);
    let n = a.shape()[0];
    for i in 0..n {
        let v = a.get_scalar(&[i, i]).unwrap().to_f64().unwrap();
        a.set_scalar(&[i, i], Scalar::F64(v + n as f64 + 1.0))
            .unwrap();
    }
    a
}

fn eye(n: usize) -> Array {
    numers::create::eye(n, None, 0, DType::F64, Order::C).unwrap()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn solve_has_a_small_residual(a in square(40)) {
        let b = a.slice(1, 0, 1, 1).unwrap();
        for a in [dominant(&a), dominant(&matmul(&a, &a.t()).unwrap())] {
            let x = linalg::solve(&a, &b).unwrap();
            prop_assert!(distance(&matmul(&a, &x).unwrap(), &b) < 1e-12);
            let options = SolveOptions { trans: Trans::Transpose, ..Default::default() };
            let x = linalg::solve_with(&a, &b, options).unwrap().x;
            prop_assert!(distance(&matmul(&a.t(), &x).unwrap(), &b) < 1e-12);
        }
    }

    #[test]
    fn inverse_and_determinant(a in square(20)) {
        let a = dominant(&a);
        let n = a.shape()[0];
        let i = linalg::inv_with(&a, SolveOptions::default()).unwrap();
        prop_assert!(distance(&matmul(&a, &i.x).unwrap(), &eye(n)) < 1e-12);
        let d = vec(&linalg::det(&a).unwrap())[0] * vec(&linalg::det(&i.x).unwrap())[0];
        prop_assert!((d - 1.0).abs() < 1e-10);
        // The estimate is never below the truth, and rarely far above it.
        let norm1 = |a: &Array| {
            let v = vec(a);
            (0..n).map(|j| (0..n).map(|i| v[i * n + j].abs()).sum::<f64>()).fold(0.0, f64::max)
        };
        let truth = 1.0 / (norm1(&a) * norm1(&i.x));
        prop_assert!(i.rcond[0] >= truth * (1.0 - 1e-9) && i.rcond[0] <= 10.0 * truth);
    }

    #[test]
    fn lu_gives_the_matrix_back(a in square(40), cut in 0usize..39) {
        let n = a.shape()[0];
        let keep = n - cut.min(n - 1);
        for a in [a.slice(0, 0, 1, keep).unwrap(), a.slice(1, 0, 1, keep).unwrap()] {
            let f = linalg::lu(&a).unwrap();
            let product = matmul(&f.l, &f.u).unwrap();
            let rows = product.take(&f.p, Some(0)).unwrap();
            prop_assert!(distance(&rows, &a) < 1e-12);
            prop_assert!(norm(&f.l) <= 1.0);
        }
    }

    #[test]
    fn cholesky_gives_the_matrix_back(a in square(40)) {
        let a = dominant(&matmul(&a, &a.t()).unwrap());
        let l = linalg::cholesky(&a, true).unwrap();
        prop_assert!(distance(&matmul(&l, &l.t()).unwrap(), &a) < 1e-11);
        let u = linalg::cholesky(&a, false).unwrap();
        prop_assert!(distance(&u.t(), &l) < 1e-12);
    }

    #[test]
    fn decompositions_give_the_matrix_back(a in square(30), cut in 0usize..29) {
        let n = a.shape()[0];
        let keep = n - cut.min(n - 1);
        for a in [a.slice(0, 0, 1, keep).unwrap(), a.slice(1, 0, 1, keep).unwrap()] {
            let (q, r) = linalg::qr(&a).unwrap();
            prop_assert!(distance(&matmul(&q, &r).unwrap(), &a) < 1e-12);
            prop_assert!(distance(&matmul(&q.t(), &q).unwrap(), &eye(a.shape()[0])) < 1e-12);
            let (u, s, vh) = linalg::svd(&a, false).unwrap();
            let k = s.len();
            let d = numers::create::diag(&s, 0).unwrap();
            prop_assert_eq!(d.shape(), &[k, k]);
            prop_assert!(distance(&matmul(&matmul(&u, &d).unwrap(), &vh).unwrap(), &a) < 1e-12);
            // The defining property of the pseudoinverse.
            let (p, _) = linalg::pinv(&a, None, None).unwrap();
            let again = matmul(&matmul(&a, &p).unwrap(), &a).unwrap();
            prop_assert!(distance(&again, &a) < 1e-9 * norm(&p).max(1.0));
        }
    }

    #[test]
    fn eigenvectors_are_eigenvectors(a in square(30)) {
        let s = numers::ufunc::call(
            numers::ufunc::Ufunc::Add,
            &[numers::ufunc::Arg::Array(&a), numers::ufunc::Arg::Array(&a.t())],
            None,
        ).unwrap().array;
        let (w, v) = linalg::eigh(&s).unwrap();
        let d = numers::create::diag(&w, 0).unwrap();
        prop_assert!(distance(&matmul(&s, &v).unwrap(), &matmul(&v, &d).unwrap()) < 1e-12);
    }

    #[test]
    fn expm_of_the_opposite_is_the_inverse(a in square(12)) {
        let n = a.shape()[0];
        let minus = a.map_unary(|x: f64| -x).unwrap();
        let (e, i) = (linalg::expm(&a).unwrap(), linalg::expm(&minus).unwrap());
        prop_assert!(distance(&matmul(&e, &i).unwrap(), &eye(n)) < 1e-13 * norm(&e) * norm(&i) * n as f64);
    }
}

#[test]
fn stacks_broadcast() {
    let a = Array::from_vec(
        vec![2.0_f64, 0.0, 0.0, 4.0, 1.0, 1.0, 0.0, 1.0],
        &[2, 1, 2, 2],
    )
    .unwrap();
    let b = Array::from_vec((0..12).map(f64::from).collect(), &[3, 2, 2]).unwrap();
    let x = linalg::solve(&a, &b).unwrap();
    assert_eq!(x.shape(), &[2, 3, 2, 2]);
    assert!(
        distance(
            &matmul(&a, &x).unwrap(),
            &b.broadcast_to(&[2, 3, 2, 2]).unwrap()
        ) < 1e-14
    );
}

#[test]
fn what_is_ill_conditioned_is_said() {
    let a = Array::from_vec(
        vec![1.0_f64, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1e-20],
        &[2, 2, 2],
    )
    .unwrap();
    let b = Array::from_vec(vec![1.0_f64, 1.0], &[2]).unwrap();
    for structure in [None, Some(Structure::General)] {
        let options = SolveOptions {
            structure,
            ..Default::default()
        };
        let s = linalg::solve_with(&a, &b, options).unwrap();
        assert_eq!(s.ill_conditioned, Some(1));
        assert_eq!(s.rcond[0], 1.0);
        assert_eq!(vec(&s.x), [1.0, 1.0, 1.0, 1e20]);
    }
}

#[test]
fn matrices_big_enough_for_threads() {
    let n = 300;
    let v = (0..n * n)
        .map(|i| ((i * 7919) % 1009) as f64 / 1009.0)
        .collect();
    let a = dominant(&Array::from_vec(v, &[n, n]).unwrap());
    let i = linalg::inv(&a).unwrap();
    assert!(distance(&matmul(&a, &i).unwrap(), &eye(n)) < 1e-11);
}
