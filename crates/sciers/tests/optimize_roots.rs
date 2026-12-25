//! Roots of systems, brackets and arrays from Rust.

use sciers::Array;
use sciers::optimize::{
    Broyden, Mixing, NonlinOptions, NonlinStatus, Reduction, RootOptions, SpectralOptions, df_sane,
    fixed_point, newton_array, nonlin_solve, toms748,
};

fn array(x: &[f64]) -> Array {
    Array::from_vec(x.to_vec(), &[x.len()]).unwrap()
}

fn values(x: &Array) -> Vec<f64> {
    x.to_vec::<f64>().unwrap()
}

/// `x + x^3 / 10 - 1`, element by element.
fn cubic(x: &Array) -> sciers::Result<Array> {
    Ok(array(
        &values(x)
            .iter()
            .map(|v| v + 0.1 * v * v * v - 1.0)
            .collect::<Vec<_>>(),
    ))
}

const ROOT: f64 = 0.921_698_994_204_678_7;

#[test]
fn broyden_and_df_sane() -> sciers::Result<()> {
    let mut jacobian = Broyden::new(Mixing::First {
        alpha: None,
        reduction: Reduction::Restart,
        max_rank: None,
    });
    let options = NonlinOptions {
        f_tol: Some(1e-12),
        ..NonlinOptions::default()
    };
    let found = nonlin_solve(&mut cubic, &array(&[0.0, 0.5]), &mut jacobian, options)?;
    assert_eq!(found.status, NonlinStatus::Converged);
    assert!(values(&found.x).iter().all(|v| (v - ROOT).abs() < 1e-11));

    let found = df_sane(
        &mut cubic,
        &[0.0],
        &[-1.0],
        SpectralOptions {
            f_tol: 1e-12,
            ..SpectralOptions::default()
        },
    )?;
    assert!(found.success && (found.x[0] - ROOT).abs() < 1e-10);
    Ok(())
}

#[test]
fn brackets_arrays_and_fixed_points() -> sciers::Result<()> {
    let mut f = |x: f64| Ok(x + 0.1 * x * x * x - 1.0);
    let found = toms748(&mut f, 0.0, 5.0, 1, RootOptions::default())?;
    assert!((found.root - ROOT).abs() < 1e-11);

    let found = newton_array(&mut cubic, None, None, &array(&[0.0, 2.0]), 1e-12, 50)?;
    assert_eq!(found.failed, [false, false]);
    assert!(values(&found.x).iter().all(|v| (v - ROOT).abs() < 1e-10));

    let mut cos = |x: &Array| Ok(array(&[values(x)[0].cos()]));
    let found = fixed_point(&mut cos, &array(&[1.0]), 1e-12, 100, true)?;
    assert!((values(&found)[0] - 0.739_085_133_215_160_6).abs() < 1e-12);
    Ok(())
}
