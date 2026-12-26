//! The solvers behind `odeint`, `ode` and `solve_bvp`, and the integrators of arrays, from Rust.

use sciers::integrate::{
    Bvp, BvpOptions, BvpStatus, Corrector, CubatureOptions, DopriOptions, Family, Goal, Jacobian,
    Lsoda, LsodaOptions, Method, OdeStatus, QuadOptions, QuadVecOptions, System, Vode, VodeOptions,
    Weight, cubature, dopri, lebedev_rule, odeint, quad_vec, quad_weight, solve_bvp,
};
use sciers::{Array, Error};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

fn robertson(_: f64, y: &Array) -> sciers::Result<Array> {
    let y = vec(y);
    let (a, b, c) = (0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] * y[1]);
    Ok(array(&[b - a, a - b - c, c]))
}

/// At t = 40, by Radau with a tolerance of 1e-13.
const ROBERTSON: [f64; 3] = [0.7158270687, 9.185534765e-6, 0.2841637457];

fn near(y: &[f64], want: &[f64], tol: f64) {
    for (y, w) in y.iter().zip(want) {
        assert!((y - w).abs() <= tol, "{y} is not {w}");
    }
}

#[test]
fn stiff_problems() {
    let y0 = array(&[1.0, 0.0, 0.0]);
    let mut f = robertson;
    let options = LsodaOptions {
        rtol: vec![1e-8],
        atol: vec![1e-12],
        max_steps: 5000,
        ..Default::default()
    };
    let mut system = System {
        fun: &mut f,
        jac: Jacobian::Differences,
        vectorized: false,
    };
    let r = odeint(&mut system, &y0, &[0.0, 4.0, 40.0], &[], options).unwrap();
    assert_eq!(r.status, Some(OdeStatus::Success));
    near(&vec(&r.y)[6..], &ROBERTSON, 1e-6);
    assert!(r.info.last().unwrap().nst < 1500);

    // The error in the diagonal Jacobian makes the steps less accurate, in DVODE as well.
    for (corrector, tol) in [(Corrector::Newton, 1e-6), (Corrector::Diagonal, 5e-5)] {
        let options = VodeOptions {
            family: Family::Bdf,
            corrector,
            max_order: 5,
            rtol: vec![1e-7],
            atol: vec![1e-11],
            max_steps: 50_000,
            ..Default::default()
        };
        let mut v = Vode::new(&y0, 0.0, options).unwrap();
        let status = v.integrate(&mut system, Goal::at(40.0)).unwrap();
        assert_eq!(status, OdeStatus::Success);
        near(&vec(&v.y()), &ROBERTSON, tol);
    }
}

#[test]
fn errors_and_limits() {
    let y0 = array(&[1.0]);
    let mut fails = |_: f64, _: &Array| Err(Error::Value("no".into()));
    let mut system = System {
        fun: &mut fails,
        jac: Jacobian::Differences,
        vectorized: false,
    };
    let mut lsoda = Lsoda::new(&y0, 0.0, LsodaOptions::default()).unwrap();
    assert!(lsoda.integrate(&mut system, Goal::at(1.0)).is_err());
    let mut fast = |_: f64, y: &Array| Ok(array(&[-1e3 * vec(y)[0]]));
    system.fun = &mut fast;
    // The same object goes on after an error.
    assert_eq!(
        lsoda.integrate(&mut system, Goal::at(1.0)).unwrap(),
        OdeStatus::Success
    );
    let options = LsodaOptions {
        max_steps: 2,
        ..Default::default()
    };
    let mut lsoda = Lsoda::new(&y0, 0.0, options).unwrap();
    assert_eq!(
        lsoda.integrate(&mut system, Goal::at(1.0)).unwrap(),
        OdeStatus::TooManySteps
    );
    assert!(lsoda.t() < 1.0);
    let mut watch = |t: f64, _: &Array| Ok(t < 0.1);
    let options = DopriOptions::new(Method::Rk45);
    let r = dopri(&mut system, &y0, (0.0, 1.0), &options, Some(&mut watch));
    let r = r.unwrap();
    assert_eq!(r.status, OdeStatus::Interrupted);
    assert!(r.t >= 0.1 && r.t < 0.2);
}

#[test]
fn a_boundary_layer() {
    let eps = 1e-4;
    let mut fun = |_: &Array, y: &Array, _: &Array| {
        let (y, m) = (vec(y), y.shape()[1]);
        let mut d = y[m..].to_vec();
        d.extend(y[..m].iter().map(|y| y / eps));
        Array::from_vec(d, &[2, m])
    };
    let mut bc = |a: &Array, b: &Array, _: &Array| Ok(array(&[vec(a)[0] - 1.0, vec(b)[0]]));
    let problem = Bvp {
        fun: &mut fun,
        bc: &mut bc,
        fun_jac: None,
        bc_jac: None,
        singular: None,
    };
    let x = array(&[0.0, 0.25, 0.5, 0.75, 1.0]);
    let y = Array::from_vec(vec![0.0; 10], &[2, 5]).unwrap();
    let options = BvpOptions {
        tol: 1e-7,
        ..Default::default()
    };
    let r = solve_bvp(problem, &x, &y, &array(&[]), &options, None).unwrap();
    assert_eq!(r.status, BvpStatus::Converged);
    // y = exp(-100 x)
    let (x, y) = (vec(&r.x), vec(&r.y));
    let want: Vec<f64> = x.iter().map(|x| (-100.0 * x).exp()).collect();
    near(&y[..x.len()], &want, 1e-6);
}

#[test]
fn integrals() {
    let one = |weight, b| {
        let mut moments = Vec::new();
        let options = QuadOptions::default();
        quad_weight(&mut |_| Ok(1.0), 0.0, b, weight, 50, &mut moments, &options).unwrap()
    };
    near(
        &[one(Weight::Cos(100.0), 1.0).value],
        &[100f64.sin() / 100.0],
        1e-12,
    );
    near(&[one(Weight::Cauchy(1.0), 3.0).value], &[2f64.ln()], 1e-10);
    let weight = Weight::Algebraic {
        alpha: -0.5,
        beta: 0.0,
        log_a: true,
        log_b: false,
    };
    near(&[one(weight, 1.0).value], &[-4.0], 1e-9);

    let mut f = |x: &[f64]| x.iter().map(|&x| Ok(array(&[x, x * x]))).collect();
    let r = quad_vec(&mut f, 0.0, 3.0, QuadVecOptions::default()).unwrap();
    near(&vec(&r.value), &[4.5, 9.0], 1e-12);

    let mut fails = |_: &[Array]| Err(Error::Value("no".into()));
    let (a, b) = (array(&[0.0]), array(&[1.0]));
    assert!(cubature(&mut fails, &a, &b, &CubatureOptions::default()).is_err());

    assert!(lebedev_rule(4).is_err());
    let (x, w) = lebedev_rule(131).unwrap();
    assert_eq!(x.shape(), [3, 5810]);
    let area: f64 = vec(&w).iter().sum();
    near(&[area], &[4.0 * std::f64::consts::PI], 1e-11);
}
