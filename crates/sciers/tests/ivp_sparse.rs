//! The implicit methods with a sparse Jacobian.

use sciers::Array;
use sciers::integrate::{IvpOptions, Jacobian, Method, solve_ivp};
use sciers::sparse::Compressed;

#[test]
fn sparse_jacobians_solve_a_diagonal_system() {
    // y' = -k y for k = 1, 2, 3, from y(0) = 1.
    let mut fun = |_: f64, y: &Array| {
        let y = y.to_vec::<f64>().unwrap();
        let f: Vec<f64> = y.iter().zip(1..).map(|(y, k)| -f64::from(k) * y).collect();
        Array::from_vec(f, &[3])
    };
    let indptr = Array::from_vec(vec![0_i32, 1, 2, 3], &[4]).unwrap();
    let indices = Array::from_vec(vec![0_i32, 1, 2], &[3]).unwrap();
    let data = Array::from_vec(vec![-1.0, -2.0, -3.0], &[3]).unwrap();
    let j = Compressed::new(3, 3, &indptr, &indices, &data).unwrap();
    let y0 = Array::from_vec(vec![1.0; 3], &[3]).unwrap();
    for method in [Method::Bdf, Method::Radau] {
        for constant in [true, false] {
            let jac = match constant {
                true => Jacobian::SparseConstant(&j),
                false => Jacobian::SparseDifferences(&j),
            };
            let mut options = IvpOptions {
                method,
                jac,
                ..Default::default()
            };
            options.steps.rtol = vec![1e-8];
            options.steps.atol = vec![1e-10];
            let r = solve_ivp(&mut fun, (0.0, 1.0), &y0, options).unwrap();
            let y = r.y.to_vec::<f64>().unwrap();
            let last = y.len() / 3 - 1;
            for k in 0..3 {
                let exact = (-(k as f64) - 1.0).exp();
                assert!((y[k * (last + 1) + last] - exact).abs() < 1e-6);
            }
        }
    }
}
