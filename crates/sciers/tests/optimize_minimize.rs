//! `sciers::optimize` from Rust: the minimum of Rosenbrock's function by trust regions with an approximate Hessian.

use sciers::optimize::{
    Curvature, Derivative, HessianUpdate, InitialScale, QuasiNewtonHessian, RegionMethod, Scheme,
    TrustRegionOptions,
};
use sciers::{Array, optimize};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn vec(a: &Array) -> Vec<f64> {
    a.to_vec::<f64>().unwrap()
}

fn rosen(x: &Array) -> sciers::Result<f64> {
    let x = vec(x);
    Ok(x.windows(2)
        .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
        .sum())
}

fn gradient(x: &Array) -> sciers::Result<Array> {
    let x = vec(x);
    let mut g = vec![0.0; x.len()];
    for i in 0..x.len() - 1 {
        let rise = x[i + 1] - x[i] * x[i];
        g[i] += -400.0 * x[i] * rise - 2.0 * (1.0 - x[i]);
        g[i + 1] += 200.0 * rise;
    }
    Ok(array(&g))
}

#[test]
fn trust_regions() {
    // Conjugate gradients with an updated approximation, the Krylov method with differences of the gradient.
    let mut strategy = QuasiNewtonHessian::new(
        HessianUpdate::Bfgs {
            min_curvature: 1e-8,
            damped: false,
        },
        InitialScale::Auto,
    );
    for (method, curvature) in [
        (RegionMethod::Ncg, Curvature::Update(&mut strategy)),
        (
            RegionMethod::Krylov { inexact: true },
            Curvature::Differences(Scheme::ThreePoint),
        ),
    ] {
        let mut f = rosen;
        let mut g = gradient;
        let r = optimize::trust_region(
            &mut f,
            &array(&[-1.2, 1.0, 0.5]),
            Derivative::Exact(&mut g),
            curvature,
            method,
            TrustRegionOptions {
                gtol: 1e-8,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(
            vec(&r.x).iter().all(|x| (x - 1.0).abs() < 1e-6),
            "{method:?}: {:?}",
            vec(&r.x)
        );
    }
}
