//! The iterative solvers, the norm estimate and the functions of operators.

use numers::{Array, Complex};
use sciers::sparse::linalg::*;
use sciers::sparse::{Compressed, linalg};

/// The second difference of `n` points plus `lower` below the diagonal, dense and CSR.
fn matrix(n: usize, lower: f64) -> (Array, Compressed) {
    let element = |i: usize, j: usize| match (i, j) {
        _ if i == j => 3.0,
        _ if j == i + 1 => -1.0,
        _ if i == j + 1 => -1.0 + lower,
        _ => 0.0,
    };
    let dense: Vec<f64> = (0..n * n).map(|k| element(k / n, k % n)).collect();
    let (mut p, mut j, mut x) = (vec![0_i32], Vec::new(), Vec::new());
    for r in 0..n {
        for c in 0..n {
            if element(r, c) != 0.0 {
                j.push(c as i32);
                x.push(element(r, c));
            }
        }
        p.push(j.len() as i32);
    }
    let nnz = j.len();
    let sparse = Compressed::new(
        n,
        n,
        &Array::from_vec(p, &[n + 1]).unwrap(),
        &Array::from_vec(j, &[nnz]).unwrap(),
        &Array::from_vec(x, &[nnz]).unwrap(),
    )
    .unwrap();
    (Array::from_vec(dense, &[n, n]).unwrap(), sparse)
}

fn ones(n: usize) -> Array {
    Array::from_vec(vec![1.0_f64; n], &[n]).unwrap()
}

fn residual(a: &dyn LinearOperator, x: &Array, b: &Array) -> f64 {
    let ax = a.matmul(x).unwrap().to_vec::<f64>().unwrap();
    let b = b.to_vec::<f64>().unwrap();
    ax.iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn every_solver_solves() {
    let n = 60;
    let b = ones(n);
    let tight = || IterOptions {
        rtol: 1e-10,
        ..Default::default()
    };
    for (lower, symmetric) in [(0.0, true), (0.5, false)] {
        let (dense, sparse) = matrix(n, lower);
        for a in [&dense as &dyn LinearOperator, &sparse] {
            let mut found = vec![
                cgs(a, &b, tight()).unwrap(),
                bicg(a, &b, tight()).unwrap(),
                bicgstab(a, &b, tight()).unwrap(),
                qmr(a, &b, None, tight()).unwrap(),
                tfqmr(a, &b, tight()).unwrap(),
                gmres(a, &b, tight(), GmresOptions::default()).unwrap(),
            ];
            let mut outer_v = Vec::new();
            let own = LgmresOptions {
                inner_m: 10,
                outer_k: 3,
                outer_v: &mut outer_v,
                store_outer_av: true,
                prepend_outer_v: false,
            };
            found.push(lgmres(a, &b, tight(), own).unwrap());
            assert!(!outer_v.is_empty() && outer_v.len() <= 3);
            for truncate in [Truncate::Oldest, Truncate::Smallest] {
                let mut cu = Vec::new();
                for _ in 0..2 {
                    let own = GcrotOptions {
                        m: 8,
                        k: 4,
                        cu: &mut cu,
                        discard_c: false,
                        truncate,
                    };
                    found.push(gcrotmk(a, &b, tight(), own).unwrap());
                }
            }
            if symmetric {
                found.push(cg(a, &b, tight()).unwrap());
                let m = minres(a, &b, tight(), MinresOptions::default()).unwrap();
                assert!(residual(a, &m.x, &b) < 1e-7);
            }
            for (i, s) in found.iter().enumerate() {
                assert_eq!(s.info, 0, "solver {i}");
                assert!(residual(a, &s.x, &b) < 1e-7, "solver {i}");
            }
            for s in [
                lsqr(a, &b, LsqOptions::default()).unwrap(),
                lsmr(a, &b, LsqOptions::default()).unwrap(),
            ] {
                assert!(residual(a, &s.x, &b) < 1e-3);
            }
        }
    }
}

#[test]
fn norms_and_exponentials() {
    let n = 40;
    let (dense, sparse) = matrix(n, 0.5);
    let mut state = 1_u64;
    let mut signs = |n: usize| {
        Ok((0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                if state >> 63 == 0 { 1.0 } else { -1.0 }
            })
            .collect())
    };
    let exact = dense.norm1_shifted(Complex { re: 0.0, im: 0.0 }).unwrap();
    let estimate = onenormest(&sparse, 2, 5, &mut signs).unwrap().estimate;
    assert!(estimate <= exact.unwrap() && estimate > 0.9 * exact.unwrap());

    let b = ones(n);
    let expected = numers::linalg::matmul(&sciers::linalg::expm(&dense).unwrap(), &b).unwrap();
    let expected = expected.to_vec::<f64>().unwrap();
    let close = |x: Vec<f64>| x.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-9);
    let found = expm_multiply(&sparse, &b, None, None, &mut signs).unwrap();
    assert!(close(found.to_vec::<f64>().unwrap()));
    // The last of the times 0, 0.25, ..., 1.
    let times = Times {
        start: 0.0,
        step: 0.25,
        samples: 5,
    };
    let found = expm_multiply(&dense, &b, Some(times), None, &mut signs).unwrap();
    assert!(close(found.to_vec::<f64>().unwrap()[4 * n..].to_vec()));
    let mut exp = |h: &Array| sciers::linalg::expm(h);
    let options = FunmOptions {
        rtol: 1e-12,
        ..Default::default()
    };
    let found = linalg::funm_multiply_krylov(&mut exp, &sparse, &b, options).unwrap();
    assert!(close(found.to_vec::<f64>().unwrap()));
}
