//! `sciers::optimize` from Rust: minima with constraints, which satisfy the conditions of Karush,
//! Kuhn and Tucker, and the methods without a gradient or with a Hessian.

use proptest::collection::vec as many;
use proptest::prelude::*;
use sciers::optimize::{
    Bounds, Constraint, Derivative, Hessian, LinearMethod, LinearOptions, NewtonCg, PowellOptions,
    SequentialOptions, SequentialStatus, Status,
};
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

/// `(x - 1)^2 + (y - 2)^2`
fn bowl(x: &Array) -> sciers::Result<f64> {
    let x = vec(x);
    Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2))
}

#[test]
fn slsqp_with_constraints() {
    // On the line x + y = 1, with x >= 0.5.
    let mut line = |x: &Array| Ok(array(&[vec(x).iter().sum::<f64>() - 1.0]));
    let mut half = |x: &Array| Ok(array(&[vec(x)[0] - 0.5]));
    let constraints = vec![
        Constraint {
            equality: false,
            fun: &mut half,
            jacobian: Derivative::default(),
        },
        Constraint {
            equality: true,
            fun: &mut line,
            jacobian: Derivative::default(),
        },
    ];
    let r = optimize::slsqp(
        &mut bowl,
        &array(&[3.0, 3.0]),
        Derivative::default(),
        constraints,
        SequentialOptions::default(),
        None,
    );
    let r = r.unwrap();
    assert_eq!(r.status, SequentialStatus::Converged);
    assert!(near(&r.x, &[0.5, 0.5], 1e-7));
    // The gradient there, (-1, -3), is -3 (1, 1) + 2 (1, 0).
    assert!(near(&r.multipliers, &[-3.0, 2.0], 1e-5));
}

#[test]
fn errors_of_constraints_come_back() {
    let mut bad = |_: &Array| Err(Error::Runtime("no".into()));
    let constraints = vec![Constraint {
        equality: true,
        fun: &mut bad,
        jacobian: Derivative::default(),
    }];
    let options = SequentialOptions::default();
    let x0 = array(&[0.0, 0.0]);
    let r = optimize::slsqp(
        &mut bowl,
        &x0,
        Derivative::default(),
        constraints,
        options,
        None,
    );
    assert_eq!(r.unwrap_err(), Error::Runtime("no".into()));
}

#[test]
fn powell_and_newton_cg() {
    let x0 = array(&[-3.0, 5.0]);
    let r = optimize::powell(&mut bowl, &x0, PowellOptions::default(), None).unwrap();
    assert!(r.status == Status::Converged && near(&r.x, &[1.0, 2.0], 1e-6));
    let mut gradient = |x: &Array| {
        let x = vec(x);
        Ok(array(&[2.0 * (x[0] - 1.0), 2.0 * (x[1] - 2.0)]))
    };
    let mut product =
        |_: &Array, p: &Array| Ok(array(&vec(p).iter().map(|p| 2.0 * p).collect::<Vec<f64>>()));
    let r = optimize::newton_cg(
        &mut bowl,
        &x0,
        Derivative::Exact(&mut gradient),
        Hessian::Product(&mut product),
        NewtonCg::default(),
        None,
    );
    let r = r.unwrap();
    assert!(r.status == Status::Converged && near(&r.x, &[1.0, 2.0], 1e-6));
    assert!(r.nhev > 0);
}

/// `a' (a x - b)`, for the rows of `a`.
fn gradient(a: &[f64], b: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut g = vec![0.0; n];
    for (row, b) in a.chunks(n).zip(b) {
        let r = row.iter().zip(x).map(|(a, x)| a * x).sum::<f64>() - b;
        for (g, a) in g.iter_mut().zip(row) {
            *g += a * r;
        }
    }
    g
}

proptest! {
    #[test]
    fn nnls_is_optimal((m, n, a, b) in (1usize..9, 1usize..9).prop_flat_map(|(m, n)| {
        (Just(m), Just(n), many(-5.0..5.0f64, m * n), many(-5.0..5.0f64, m))
    })) {
        let matrix = Array::from_vec(a.clone(), &[m, n]).unwrap();
        let (x, _) = optimize::nnls(&matrix, &array(&b), None).unwrap();
        let x = vec(&x);
        for (x, g) in x.iter().zip(gradient(&a, &b, &x)) {
            prop_assert!(*x >= 0.0 && g > -1e-8);
            prop_assert!(*x == 0.0 || g.abs() < 1e-8);
        }
    }

    #[test]
    fn lsq_linear_is_optimal((m, n, a, b) in (1usize..9, 1usize..9).prop_flat_map(|(m, n)| {
        (Just(m), Just(n), many(-5.0..5.0f64, m * n), many(-5.0..5.0f64, m))
    })) {
        let matrix = Array::from_vec(a.clone(), &[m, n]).unwrap();
        let bounds = Bounds { lower: vec![-0.3; n], upper: vec![0.2; n] };
        // The default of n iterations is sometimes too few.
        let method = LinearMethod::ActiveSet;
        let options = LinearOptions { method, max_iter: Some(200), ..Default::default() };
        let r = optimize::lsq_linear(&matrix, &array(&b), bounds, options).unwrap();
        prop_assert!(r.status > 0);
        let x = vec(&r.x);
        for (x, g) in x.iter().zip(gradient(&a, &b, &x)) {
            prop_assert!((-0.3..=0.2).contains(x));
            prop_assert!(*x == -0.3 || g < 1e-7);
            prop_assert!(*x == 0.2 || g > -1e-7);
        }
    }
}
