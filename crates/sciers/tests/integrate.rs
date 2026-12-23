//! `sciers::integrate` from Rust: integrals and solutions that are known, and errors of the
//! functions.

use proptest::prelude::*;
use sciers::integrate::{
    self, Event, IvpOptions, IvpStatus, Jacobian, Method, OdeSolver, QuadOptions, QuadStatus,
    SolverStatus, Spacing, StepOptions, System,
};
use sciers::{Array, DType, Error};

const METHODS: [Method; 5] = [
    Method::Rk23,
    Method::Rk45,
    Method::Dop853,
    Method::Radau,
    Method::Bdf,
];

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

/// y'' = -y
fn circle(_: f64, y: &Array) -> sciers::Result<Array> {
    let y = vec(y);
    Ok(array(&[y[1], -y[0]]))
}

fn steps(rtol: f64) -> StepOptions {
    StepOptions {
        rtol: vec![rtol],
        atol: vec![rtol],
        ..Default::default()
    }
}

#[test]
fn quad_finds_known_integrals() {
    let inf = f64::INFINITY;
    let run = |f: fn(f64) -> f64, a: f64, b: f64, points: Option<Vec<f64>>| {
        let options = QuadOptions {
            points,
            ..Default::default()
        };
        integrate::quad(&mut |x| Ok(f(x)), a, b, &options).unwrap()
    };
    let pi = std::f64::consts::PI;
    for (q, want) in [
        (run(f64::sin, 0.0, pi, None), 2.0),
        (run(f64::sin, pi, 0.0, None), -2.0),
        (run(f64::ln, 0.0, 1.0, None), -1.0),
        (run(|x| (-x * x).exp(), -inf, inf, None), pi.sqrt()),
        (run(f64::exp, -inf, 0.0, None), 1.0),
        (run(|x| (x - 1.0).abs(), 0.0, 3.0, Some(vec![1.0])), 2.5),
    ] {
        assert!((q.value - want).abs() < 1e-8, "{} is not {want}", q.value);
        assert_eq!(q.status, QuadStatus::Converged);
        assert!(q.error < 1e-7);
    }
    let q = run(|x| x.powf(-1.5), 0.0, 1.0, None);
    assert_eq!(q.status, QuadStatus::Divergent);
}

#[test]
fn an_error_of_the_function_ends_it() {
    let stop = || Error::Runtime("stop".into());
    let mut calls = 0;
    let mut f = |x: f64| {
        calls += 1;
        if calls > 30 {
            Err(stop())
        } else {
            Ok(x.sqrt())
        }
    };
    let e = integrate::quad(&mut f, 0.0, 1.0, &QuadOptions::default()).unwrap_err();
    assert!(e.to_string().contains("stop"));
    for method in METHODS {
        let mut calls = 0;
        let mut f = |t: f64, y: &Array| {
            calls += 1;
            if calls > 9 { Err(stop()) } else { circle(t, y) }
        };
        let options = IvpOptions {
            method,
            ..Default::default()
        };
        let y0 = array(&[1.0, 0.0]);
        let e = integrate::solve_ivp(&mut f, (0.0, 9.0), &y0, options).unwrap_err();
        assert!(e.to_string().contains("stop"));
    }
}

#[test]
fn every_method_goes_around_the_circle() {
    for method in METHODS {
        for end in [3.0, -3.0] {
            let options = IvpOptions {
                method,
                dense_output: true,
                steps: steps(1e-6),
                ..Default::default()
            };
            let y0 = array(&[1.0, 0.0]);
            let r = integrate::solve_ivp(&mut circle, (0.0, end), &y0, options).unwrap();
            assert_eq!(r.status, IvpStatus::Finished);
            assert_eq!(r.y.shape(), &[2, r.t.len()]);
            let sol = r.sol.unwrap();
            assert_eq!(sol.ts(), &r.t);
            for i in 0..=20 {
                let t = end * f64::from(i) / 20.0;
                let y = vec(&sol.at(t).unwrap());
                assert!((y[0] - t.cos()).abs() < 1e-3, "{method:?} at {t}");
                assert!((y[1] + t.sin()).abs() < 1e-3, "{method:?} at {t}");
            }
        }
    }
}

#[test]
fn a_terminal_event_ends_it() {
    let mut below = |_: f64, y: &Array| Ok(vec(y)[0]);
    let options = IvpOptions {
        events: vec![Event {
            fun: &mut below,
            terminal: Some(2),
            direction: 0.0,
        }],
        steps: steps(1e-9),
        ..Default::default()
    };
    let y0 = array(&[1.0, 0.0]);
    let r = integrate::solve_ivp(&mut circle, (0.0, 20.0), &y0, options).unwrap();
    assert_eq!(r.status, IvpStatus::Event);
    let pi = std::f64::consts::PI;
    let found = &r.t_events[0];
    assert_eq!(found.len(), 2);
    assert!((found[0] - pi / 2.0).abs() < 1e-7 && (found[1] - 1.5 * pi).abs() < 1e-7);
    assert_eq!(r.y_events[0].shape(), &[2, 2]);
    assert_eq!(r.t.last(), found.last());
}

#[test]
fn a_solver_makes_single_steps() {
    let jacobian = Array::from_vec(vec![0.0, 1.0, -1.0, 0.0], &[2, 2]).unwrap();
    let mut f = circle;
    let mut system = System {
        fun: &mut f,
        jac: Jacobian::Constant(&jacobian),
        vectorized: false,
    };
    let y0 = array(&[0.0, 1.0]);
    let mut s = OdeSolver::new(&mut system, Method::Radau, 0.0, &y0, 1.0, &steps(1e-6)).unwrap();
    assert!(s.dense_output(&mut system).is_err());
    while s.step(&mut system).unwrap() == SolverStatus::Running {}
    assert_eq!((s.status(), s.t()), (SolverStatus::Finished, 1.0));
    assert!((vec(&s.y())[0] - 1f64.sin()).abs() < 1e-4);
    assert_eq!(s.counts().njev, 0);
    assert!(s.step(&mut system).is_err());
}

#[test]
fn rules_have_the_dtype_of_the_samples() {
    let y = array(&[1.0, 2.0, 4.0]).astype(DType::F32).unwrap();
    for rule in [integrate::trapezoid, integrate::simpson] {
        assert_eq!(rule(&y, Spacing::Even(1.0), 0).unwrap().dtype(), DType::F32);
    }
    let (w, _) = integrate::newton_cotes(&[0.0, 1.0, 2.0], true).unwrap();
    assert!((w[1] - 4.0 / 3.0).abs() < 1e-15);
    let i = integrate::fixed_quad(&mut |x| Ok(x.clone()), 0.0, 2.0, 3).unwrap();
    assert!((i - 2.0).abs() < 1e-14);
}

proptest! {
    /// Simpson's rule and Romberg's method are exact for polynomials of degree 2, also between
    /// points at any distance.
    #[test]
    fn parabolas_are_exact(
        c in prop::array::uniform3(-5.0..5.0f64),
        h in prop::collection::vec(0.1..2.0f64, 1..12),
    ) {
        let f = |x: f64| c[0] + x * (c[1] + x * c[2]);
        let whole = |x: f64| x * (c[0] + x * (c[1] / 2.0 + x * c[2] / 3.0));
        let mut x = vec![0.0];
        for h in &h {
            x.push(x[x.len() - 1] + h);
        }
        let y = array(&x.iter().map(|&x| f(x)).collect::<Vec<f64>>());
        let at = array(&x);
        if x.len() > 2 {
            let s = vec(&integrate::simpson(&y, Spacing::At(&at), 0).unwrap())[0];
            let want = whole(x[x.len() - 1]);
            prop_assert!((s - want).abs() < 1e-8 * (1.0 + want.abs()));
            let s = vec(&integrate::cumulative_simpson(&y, Spacing::At(&at), 0).unwrap());
            for (s, &x) in s.iter().zip(&x[1..]) {
                prop_assert!((s - whole(x)).abs() < 1e-8 * (1.0 + want.abs()));
            }
        }
        let y = array(&(0..5).map(|i| f(f64::from(i))).collect::<Vec<f64>>());
        let (r, _) = integrate::romb(&y, 1.0, 0).unwrap();
        prop_assert!((vec(&r)[0] - whole(4.0)).abs() < 1e-10);
    }
}
