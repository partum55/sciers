//! `sciers::interpolate` from Rust: what interpolants must satisfy, whatever the data.

use proptest::prelude::*;
use sciers::interpolate::{
    self, Barycentric, Basis, Boundary, Derivatives, Extrapolate, FitStatus, GridMethod, Kernel,
    Krogh, Lookup, PPoly, Rbf, RbfOptions, SmoothOptions,
};
use sciers::{Array, Error};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

fn near(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tol)
}

/// Points in ascending order, not too close, with values.
fn data(least: usize) -> impl Strategy<Value = (Vec<f64>, Vec<f64>)> {
    prop::collection::vec((0.2..2.0f64, -3.0..3.0f64), least..12).prop_map(|pairs| {
        let mut x = -4.0;
        pairs
            .into_iter()
            .map(|(step, y)| {
                x += step;
                (x, y)
            })
            .unzip()
    })
}

proptest! {
    #[test]
    fn cubics_go_through_the_points((x, y) in data(2)) {
        let (xs, ys) = (array(&x), array(&y));
        let ends = [Boundary::NotAKnot, Boundary::Second(Array::from_vec(vec![0.0], &[]).unwrap())];
        let mut all = vec![
            interpolate::pchip(&xs, &ys).unwrap(),
            interpolate::akima(&xs, &ys, false).unwrap(),
            interpolate::akima(&xs, &ys, true).unwrap(),
        ];
        for end in ends {
            all.push(interpolate::cubic_spline(&xs, &ys, end.clone(), end).unwrap());
        }
        for p in all {
            let at = p.evaluate(&xs, 0, Extrapolate::No).unwrap();
            prop_assert!(near(&vec(&at), &y, 1e-8));
            // The derivative of the antiderivative, and the integral from it.
            let q = p.antiderivative(1).unwrap();
            prop_assert!(near(&vec(&q.derivative(1).unwrap().c), &vec(&p.c), 1e-9));
            let (from, to) = (x[0] + 0.1, x[x.len() - 1] + 0.7);
            let ends = vec(&q.evaluate(&array(&[from, to]), 0, Extrapolate::Yes).unwrap());
            let v = vec(&p.integrate(from, to, Extrapolate::Yes).unwrap());
            prop_assert!((v[0] - (ends[1] - ends[0])).abs() < 1e-8);
            // The other basis.
            let b = p.to_bernstein().unwrap();
            prop_assert_eq!(b.basis, Basis::Bernstein);
            prop_assert!(near(&vec(&b.to_power().unwrap().c), &vec(&p.c), 1e-7));
        }
    }

    #[test]
    fn pchip_keeps_the_order((x, mut y) in data(3)) {
        y.sort_by(f64::total_cmp);
        let p = interpolate::pchip(&array(&x), &array(&y)).unwrap();
        let (from, to) = (x[0], x[x.len() - 1]);
        let at: Vec<f64> = (0..200).map(|i| from + (to - from) * i as f64 / 199.0).collect();
        let v = vec(&p.evaluate(&array(&at), 0, Extrapolate::Yes).unwrap());
        prop_assert!(v.windows(2).all(|p| p[1] >= p[0] - 1e-12));
    }

    #[test]
    fn splines_go_through_the_points((x, y) in data(6), k in 1usize..6) {
        let (xs, ys) = (array(&x), array(&y));
        let t = array(&interpolate::not_a_knot(&x, k));
        let no = Derivatives::none();
        let s = interpolate::interp_spline(&xs, &ys, &t, k, &no, &no).unwrap();
        prop_assert!(near(&vec(&s.evaluate(&xs, 0, Extrapolate::No).unwrap()), &y, 1e-6));
        // More knots change nothing.
        let more = s.insert_knot((x[2] + x[3]) / 2.0, false).unwrap();
        let at = array(&[x[0] + 0.1, x[3], x[5] - 0.05]);
        let v = |s: &interpolate::BSpline| vec(&s.evaluate(&at, 0, Extrapolate::Yes).unwrap());
        prop_assert!(near(&v(&s), &v(&more), 1e-6));
        // Neither do weights if a spline goes through all points.
        let w = array(&x.iter().map(|x| 1.0 + x.abs()).collect::<Vec<_>>());
        let l = interpolate::lsq_spline(&xs, &ys, &t, k, &w).unwrap();
        prop_assert!(near(&v(&s), &v(&l), 1e-5));
    }

    #[test]
    fn periodic_splines_repeat((x, mut y) in data(3), k in prop::sample::select(vec![1usize, 3])) {
        let n = x.len();
        y[n - 1] = y[0];
        let s = interpolate::periodic_spline(&array(&x), &array(&y), k).unwrap();
        prop_assert!(near(&vec(&s.evaluate(&array(&x), 0, Extrapolate::No).unwrap()), &y, 1e-8));
        let ends = array(&[x[0], x[n - 1]]);
        for nu in 0..k {
            let v = vec(&s.evaluate(&ends, nu, Extrapolate::Yes).unwrap());
            prop_assert!((v[0] - v[1]).abs() < 1e-7);
        }
    }

    #[test]
    fn polynomials_go_through_the_points((x, y) in data(2)) {
        let (xs, ys) = (array(&x), array(&y));
        let k = Krogh::new(&xs, &ys).unwrap();
        let b = Barycentric::new(&xs, (x[x.len() - 1] - x[0]) / 4.0).unwrap();
        prop_assert!(near(&vec(&k.derivatives(&xs, 1).unwrap()), &y, 1e-4));
        prop_assert!(near(&vec(&b.evaluate(&ys, &xs, 0).unwrap()), &y, 0.0));
        let at = array(&[x[0] + 0.1]);
        let (k, b) = (vec(&k.derivatives(&at, 2).unwrap()), b.evaluate(&ys, &at, 1).unwrap());
        prop_assert!((k[1] - vec(&b)[0]).abs() < 1e-3 * (1.0 + k[1].abs()));
    }

    #[test]
    fn smooth_fits_reach_the_sum((x, y) in data(8), s in 0.1..3.0f64) {
        let (xs, ys, w) = (array(&x), array(&y), array(&vec![1.0; x.len()]));
        let options = SmoothOptions {
            ends: (x[0], x[x.len() - 1]),
            k: 3,
            s,
            periodic: false,
            most: None,
        };
        let fit = interpolate::smooth_fit(&xs, &ys, &w, &options, None).unwrap();
        let at = vec(&fit.spline.evaluate(&xs, 0, Extrapolate::No).unwrap());
        let sum: f64 = at.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).sum();
        prop_assert!((sum - fit.residual).abs() < 1e-8);
        match fit.status {
            FitStatus::Smoothed => prop_assert!((sum - s).abs() <= 0.0011 * s),
            FitStatus::Polynomial => prop_assert!(sum <= s * 1.0011),
            _ => {}
        }
    }
}

#[test]
fn roots_of_pieces() {
    let c = Array::from_vec(vec![1.0, 0.0, -1.0, 0.0], &[2, 2]).unwrap();
    let p = PPoly::new(c, array(&[0.0, 2.0, 3.0]), Basis::Power).unwrap();
    let r = p.solve(0.0, true, true).unwrap();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0][..2], [1.0, 2.0]);
    assert!(r[0][2].is_nan());
}

#[test]
fn steps_and_lines() {
    let (x, y) = (array(&[0.0, 1.0, 3.0]), array(&[1.0, 5.0, 2.0]));
    let at = array(&[-1.0, 0.5, 1.0, 2.0, 4.0]);
    let get = |kind| vec(&interpolate::lookup(&x, &y, &at, kind).unwrap());
    assert_eq!(get(Lookup::Linear), [-3.0, 3.0, 5.0, 3.5, 0.5]);
    assert_eq!(get(Lookup::Nearest), [1.0, 1.0, 5.0, 5.0, 2.0]);
    assert_eq!(get(Lookup::NearestUp), [1.0, 5.0, 5.0, 2.0, 2.0]);
    assert_eq!(get(Lookup::Previous), [1.0, 1.0, 5.0, 5.0, 2.0]);
    assert_eq!(get(Lookup::Next), [1.0, 5.0, 5.0, 2.0, 2.0]);
}

#[test]
fn grids_give_back_a_cubic() {
    let f = |x: f64, y: f64| x.powi(3) - 2.0 * x * y + y * y;
    let (a, b) = ([0.0, 1.0, 2.5, 3.0, 4.0], [-1.0, 0.0, 0.5, 2.0]);
    let values = a.iter().flat_map(|&x| b.map(|y| f(x, y))).collect();
    let values = Array::from_vec(values, &[5, 4]).unwrap();
    let points = [array(&a), array(&b)];
    let s = interpolate::grid_spline(&points, &values, &[3, 3]).unwrap();
    let xi = Array::from_vec(vec![0.3, 0.7, 2.2, -0.4, 5.0, 3.0], &[3, 2]).unwrap();
    let want = [f(0.3, 0.7), f(2.2, -0.4), f(5.0, 3.0)];
    assert!(near(
        &vec(&s.evaluate(&xi, &[0, 0], true).unwrap()),
        &want,
        1e-10
    ));
    let slope = vec(&s.evaluate(&xi, &[1, 1], true).unwrap());
    assert!(near(&slope, &[-2.0; 3], 1e-10));
    let corners = Array::from_vec(vec![1.0, 0.5, 4.0, 2.0], &[2, 2]).unwrap();
    for method in [GridMethod::Linear, GridMethod::Nearest, GridMethod::Pchip] {
        let v = interpolate::grid_interpolate(&points, &values, &corners, method).unwrap();
        assert!(near(&vec(&v), &[f(1.0, 0.5), f(4.0, 2.0)], 1e-12));
    }
}

#[test]
fn radial_functions() {
    let y = Array::from_vec(
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.4, 0.7],
        &[5, 2],
    )
    .unwrap();
    let d = Array::from_vec(vec![1.0, 2.0, 0.0, 3.0, -1.0], &[5, 1]).unwrap();
    let options = RbfOptions {
        kernel: Kernel::ThinPlateSpline,
        epsilon: 1.0,
        degree: Some(1),
        neighbors: None,
    };
    let r = Rbf::new(&y, &d, &[0.0; 5], options).unwrap();
    assert!(near(&vec(&r.evaluate(&y).unwrap()), &vec(&d), 1e-12));
    let line = Array::zeros(sciers::DType::F64, &[5, 2], numers::Order::C).unwrap();
    assert!(matches!(
        Rbf::new(&line, &d, &[0.0; 5], options),
        Err(Error::LinAlg(_))
    ));
}

#[test]
fn bad_input() {
    let (x, y) = (array(&[0.0, 1.0, 1.0]), array(&[1.0, 2.0, 3.0]));
    assert!(matches!(interpolate::pchip(&x, &y), Err(Error::Value(_))));
    assert!(matches!(
        interpolate::pchip(&x, &array(&[1.0])),
        Err(Error::Value(_))
    ));
    let no = Derivatives::none();
    let x = array(&[0.0, 1.0, 2.0]);
    let t = array(&[0.0, 0.0, 0.1, 2.0, 2.0]);
    // No point where the second B-spline is not 0.
    let s = interpolate::interp_spline(&array(&[0.0, 0.0, 2.0]), &y, &t, 1, &no, &no);
    assert!(matches!(s, Err(Error::LinAlg(_))));
    assert!(matches!(
        interpolate::interp_spline(&x, &y, &t, 2, &no, &no),
        Err(Error::Value(_))
    ));
}
