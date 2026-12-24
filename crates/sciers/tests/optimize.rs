//! `sciers::optimize` from Rust: minima and roots that are known, and errors of the functions.

use proptest::prelude::*;
use sciers::optimize::{
    Bounds, Derivative, Differences, FinalJacobian, HybridOptions, LevenbergOptions, LimitedMemory,
    LinearLsmr, LinearOptions, Loss, NelderMead, QuasiNewton, RootOptions, RootStatus, Scheme,
    Status, TrustJacobian, TrustOptions,
};
use sciers::sparse::Compressed;
use sciers::{Array, Error, optimize};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

fn near(x: &Array, want: &[f64], tol: f64) -> bool {
    vec(x).iter().zip(want).all(|(x, w)| (x - w).abs() <= tol)
}

fn rosen(x: &Array) -> sciers::Result<f64> {
    let x = vec(x);
    let pairs = x.windows(2);
    Ok(pairs
        .map(|p| 100.0 * (p[1] - p[0] * p[0]).powi(2) + (1.0 - p[0]).powi(2))
        .sum())
}

#[test]
fn every_method_finds_the_minimum() {
    let x0 = array(&[-1.2, 1.0, 0.5]);
    let ones = [1.0; 3];
    let fine = || {
        Derivative::Approx(Differences {
            scheme: Scheme::ThreePoint,
            ..Default::default()
        })
    };
    let m = optimize::nelder_mead(&mut rosen, &x0, NelderMead::default(), None).unwrap();
    assert!(m.status == Status::Converged && near(&m.x, &ones, 1e-3));
    for solver in [optimize::bfgs, optimize::cg] {
        let m = solver(&mut rosen, &x0, fine(), QuasiNewton::default(), None).unwrap();
        assert!(m.status == Status::Converged && near(&m.x, &ones, 1e-4));
    }
    let m = optimize::lbfgsb(&mut rosen, &x0, fine(), LimitedMemory::default(), None).unwrap();
    assert!(near(&m.x, &ones, 1e-3));
}

#[test]
fn errors_come_back() {
    let x0 = array(&[1.0, 2.0]);
    let mut calls = 0;
    let mut f = |x: &Array| {
        calls += 1;
        match calls {
            5 => Err(Error::Runtime("enough".into())),
            _ => rosen(x),
        }
    };
    let e = optimize::bfgs(
        &mut f,
        &x0,
        Derivative::default(),
        QuasiNewton::default(),
        None,
    );
    assert_eq!(e.unwrap_err(), Error::Runtime("enough".into()));
    assert_eq!(calls, 5);
}

#[test]
fn callbacks_stop() {
    let mut seen = 0;
    let mut stop = |_: &Array, _: f64| {
        seen += 1;
        Ok(seen == 3)
    };
    let x0 = array(&[-1.2, 1.0]);
    let options = LimitedMemory::default();
    let m = optimize::lbfgsb(
        &mut rosen,
        &x0,
        Derivative::default(),
        options,
        Some(&mut stop),
    );
    let m = m.unwrap();
    assert_eq!((m.status, m.nit, seen), (Status::Stopped, 3, 3));
}

#[test]
fn systems_and_fits() {
    let mut f = |x: &Array| {
        let x = vec(x);
        Ok(array(&[x[0] * x[0] + x[1] * x[1] - 5.0, x[0] * x[1] - 2.0]))
    };
    let r = optimize::hybrid(
        &mut f,
        &array(&[3.0, 0.5]),
        Derivative::default(),
        HybridOptions::default(),
    );
    let r = r.unwrap();
    assert!(r.info == 1 && near(&r.x, &[2.0, 1.0], 1e-8));

    // A line through points, one of which is far off.
    let t: Vec<f64> = (0..10).map(f64::from).collect();
    let mut y: Vec<f64> = t.iter().map(|t| 3.0 * t - 1.0).collect();
    let line = |p: &Array, y: &[f64]| {
        let p = vec(p);
        array(
            &t.iter()
                .zip(y)
                .map(|(t, y)| p[0] * t + p[1] - y)
                .collect::<Vec<_>>(),
        )
    };
    let mut exact = |p: &Array| Ok(line(p, &y));
    let start = array(&[0.0, 0.0]);
    let l = optimize::levenberg(
        &mut exact,
        &start,
        Derivative::default(),
        LevenbergOptions::default(),
    );
    assert!(near(&l.unwrap().x, &[3.0, -1.0], 1e-7));
    y[7] = 500.0;
    let mut off = |p: &Array| Ok(line(p, &y));
    let options = TrustOptions {
        f_scale: 0.1,
        bounds: Some(Bounds {
            lower: vec![0.0, -10.0],
            upper: vec![10.0, 10.0],
        }),
        ..Default::default()
    };
    let start = array(&[2.5, 0.0]);
    let l = optimize::trf(
        &mut off,
        &start,
        Derivative::default(),
        Loss::Cauchy,
        options,
        None,
    );
    assert!(near(&l.unwrap().x, &[3.0, -1.0], 1e-2));
}

/// The bidiagonal matrix with 2 on the diagonal and 1 above it, of 4 rows.
fn bidiagonal() -> Compressed {
    let int = |x: &[i64]| Array::from_vec(x.to_vec(), &[x.len()]).unwrap();
    Compressed::new(
        4,
        4,
        &int(&[0, 2, 4, 6, 7]),
        &int(&[0, 1, 1, 2, 2, 3, 3]),
        &array(&[2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]),
    )
    .unwrap()
}

#[test]
fn least_squares_of_sparse_matrices() {
    let a = bidiagonal();
    let b = array(&[3.0, 3.0, 3.0, 2.0]);
    let mut residuals = |x: &Array| {
        let y = a.matmul_dense(x)?;
        Ok(array(
            &vec(&y)
                .iter()
                .zip(vec(&b))
                .map(|(y, b)| y - b)
                .collect::<Vec<_>>(),
        ))
    };
    let source = TrustJacobian::Sparsity(Differences::default(), &a);
    let x0 = array(&[0.0; 4]);
    let l = optimize::trf(
        &mut residuals,
        &x0,
        source,
        Loss::Linear,
        TrustOptions::default(),
        None,
    )
    .unwrap();
    assert!(near(&l.x, &[1.0; 4], 1e-6));
    assert!(matches!(l.jac, FinalJacobian::Sparse(_)));

    let bounds = Bounds {
        lower: vec![0.0; 4],
        upper: vec![0.5; 4],
    };
    let l = optimize::lsq_linear_lsmr(
        &a,
        &b,
        bounds,
        LinearOptions::default(),
        LinearLsmr::default(),
    )
    .unwrap();
    assert!(vec(&l.x).iter().all(|&x| (0.0..=0.5).contains(&x)));
    assert!(near(&l.unbounded.x, &[1.0; 4], 1e-6));
}

proptest! {
    #[test]
    fn roots_are_where_the_sign_changes(r in -50.0..50.0f64, left in 0.01..99.0f64, right in 0.01..99.0f64) {
        for solver in [optimize::brentq, optimize::brenth, optimize::ridder, optimize::bisect] {
            let mut f = |x: f64| Ok(((x - r) / 9.0).sinh());
            let found = solver(&mut f, r - left, r + right, RootOptions::default()).unwrap();
            prop_assert_eq!(found.status, RootStatus::Converged);
            prop_assert!((found.root - r).abs() < 1e-10);
        }
    }

    #[test]
    fn bounds_hold_and_the_ends_are_optimal(
        q in prop::collection::vec((0.1..10.0f64, -3.0..3.0f64, -2.0..0.0f64, 0.0..2.0f64), 1..12),
    ) {
        // Separable, so that the minimum in the box is known: the nearest point to the free one.
        let mut f = |x: &Array| {
            Ok(vec(x).iter().zip(&q).map(|(x, (a, c, _, _))| a * (x - c).powi(2)).sum())
        };
        let mut g = |x: &Array| {
            let g: Vec<f64> =
                vec(x).iter().zip(&q).map(|(x, (a, c, _, _))| 2.0 * a * (x - c)).collect();
            Ok(array(&g))
        };
        let bounds = Bounds {
            lower: q.iter().map(|q| q.2).collect(),
            upper: q.iter().map(|q| q.3).collect(),
        };
        let want: Vec<f64> = q.iter().map(|&(_, c, l, u)| c.clamp(l, u)).collect();
        let options = LimitedMemory { bounds: Some(bounds), gtol: 1e-8, ftol: 0.0, ..Default::default() };
        let x0 = array(&vec![0.0; q.len()]);
        let m = optimize::lbfgsb(&mut f, &x0, Derivative::Exact(&mut g), options, None).unwrap();
        for (x, &(_, _, l, u)) in vec(&m.x).iter().zip(&q) {
            prop_assert!(l <= *x && *x <= u);
        }
        prop_assert!(near(&m.x, &want, 1e-6), "{:?} {:?}", vec(&m.x), want);
    }
}
