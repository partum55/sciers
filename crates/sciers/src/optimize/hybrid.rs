//! Roots of systems of equations by Powell's hybrid method, as MINPACK's `hybrd` and `hybrj`.

use faer::Mat;
use numers::{Array, Result};

use super::VectorFn;
use super::diff::Derivative;
use super::levenberg::{Reflectors, minpack_differences, weights};
use super::vector::{
    apply, apply_transpose, array, dot, elements, from_matrix, matrix, norm, step, times, value,
};

/// How [`hybrid`] works.
#[derive(Clone, Debug)]
pub struct HybridOptions {
    /// Stop when steps are less than this part of `x`.
    pub xtol: f64,
    /// The most calls of the function; by default 200 for each variable and one more, 100 with a
    /// Jacobian.
    pub maxfev: Option<usize>,
    /// The relative error of the function, for the steps of finite differences.
    pub epsfcn: f64,
    /// The bound on the first step, as a multiple of the scaled `x`.
    pub factor: f64,
    /// Scales of the variables; by default, norms of the columns of the Jacobian.
    pub diag: Option<Vec<f64>>,
}

impl Default for HybridOptions {
    fn default() -> Self {
        HybridOptions {
            xtol: 1.49012e-08,
            maxfev: None,
            epsfcn: f64::EPSILON,
            factor: 100.0,
            diag: None,
        }
    }
}

/// The result of [`hybrid`].
#[derive(Clone, Debug)]
pub struct Hybrid {
    /// The root.
    pub x: Array,
    /// The function there.
    pub fun: Array,
    /// The orthogonal factor of the last approximation of the Jacobian, transposed.
    pub fjac: Array,
    /// The triangular factor, row by row without its zeros.
    pub r: Array,
    /// The transpose of the orthogonal factor times the function.
    pub qtf: Array,
    /// Calls of the function.
    pub nfev: usize,
    /// Calls of the Jacobian.
    pub njev: usize,
    /// MINPACK's `info`: 1 for a root, 2 for too many calls, 3 for a too small `xtol`, 4 and 5 for
    /// a lack of progress.
    pub info: u8,
}

/// `scipy.optimize.root(method="hybr")` and `fsolve`: a root of `n` functions of `n` variables.
/// With [`Derivative::Approx`], differences are always taken as MINPACK does.
pub fn hybrid(
    f: VectorFn<'_>,
    x0: &Array,
    mut jacobian: Derivative<'_>,
    options: HybridOptions,
) -> Result<Hybrid> {
    let mut x = elements(x0)?;
    let n = x.len();
    let mut diag = weights(&options.diag, n)?;
    let exact = matches!(jacobian, Derivative::Exact(_));
    let maxfev = options
        .maxfev
        .unwrap_or(if exact { 100 } else { 200 } * (n + 1));
    if n == 0 || options.xtol < 0.0 || maxfev == 0 || options.factor <= 0.0 {
        return Err(value("Improper input parameters were entered."));
    }
    let eps = f64::EPSILON;
    let (mut nfev, mut njev) = (0, 0);
    let mut call = |x: &[f64], nfev: &mut usize| {
        *nfev += 1;
        let y = elements(&f(&array(x))?)?;
        match y.len() == n {
            true => Ok(y),
            false => Err(value(format!(
                "The function gives {} values for {n} variables.",
                y.len()
            ))),
        }
    };
    let mut fvec = call(&x, &mut nfev)?;
    let mut fnorm = norm(&fvec);
    let (mut delta, mut xnorm) = (0.0f64, 0.0);
    let mut first = true;
    let (mut successes, mut failures, mut slow1, mut slow2) = (0, 0, 0, 0);
    loop {
        let mut fresh = true;
        let j = match &mut jacobian {
            Derivative::Exact(j) => {
                njev += 1;
                matrix(&j(&array(&x))?, n, n)?
            }
            Derivative::Approx(_) => {
                minpack_differences(&mut |x| call(x, &mut nfev), &x, &fvec, options.epsfcn)?
            }
        };
        let qr = Reflectors::new(j, false);
        let scales: Vec<f64> = qr
            .norms
            .iter()
            .map(|&s| if s == 0.0 { 1.0 } else { s })
            .collect();
        if first {
            if options.diag.is_none() {
                diag = scales.clone();
            }
            xnorm = norm(&times(&diag, &x));
            delta = options.factor * if xnorm == 0.0 { 1.0 } else { xnorm };
        }
        let mut q = qr.orthogonal();
        let mut r = qr.triangle(n);
        let mut qtf = apply_transpose(&q, &fvec);
        if options.diag.is_none() {
            for (d, &s) in diag.iter_mut().zip(&qr.norms) {
                *d = d.max(s);
            }
        }
        let info = loop {
            let p: Vec<f64> = dogleg(&r, &diag, &qtf, delta).iter().map(|p| -p).collect();
            let at = step(&x, 1.0, &p);
            let pnorm = norm(&times(&diag, &p));
            if first {
                delta = delta.min(pnorm);
            }
            let new = call(&at, &mut nfev)?;
            let fnorm1 = norm(&new);
            let actual = if fnorm1 < fnorm {
                1.0 - (fnorm1 / fnorm).powi(2)
            } else {
                -1.0
            };
            let model = step(&qtf, 1.0, &apply(&r, &p));
            let left = norm(&model);
            let predicted = if left < fnorm {
                1.0 - (left / fnorm).powi(2)
            } else {
                0.0
            };
            let ratio = if predicted > 0.0 {
                actual / predicted
            } else {
                0.0
            };
            if ratio < 0.1 {
                successes = 0;
                failures += 1;
                delta *= 0.5;
            } else {
                failures = 0;
                successes += 1;
                if ratio >= 0.5 || successes > 1 {
                    delta = delta.max(pnorm / 0.5);
                }
                if (ratio - 1.0).abs() <= 0.1 {
                    delta = pnorm / 0.5;
                }
            }
            let accepted = ratio >= 1e-4;
            if accepted {
                x = at;
                xnorm = norm(&times(&diag, &x));
                fvec.clone_from(&new);
                fnorm = fnorm1;
                first = false;
            }
            slow1 = if actual >= 0.001 { 0 } else { slow1 + 1 };
            if fresh {
                slow2 += 1;
            }
            if actual >= 0.1 {
                slow2 = 0;
            }
            if delta <= options.xtol * xnorm || fnorm == 0.0 {
                break Some(1);
            }
            let mut info = None;
            if nfev >= maxfev {
                info = Some(2);
            }
            if 0.1 * (0.1 * delta).max(pnorm) <= eps * xnorm {
                info = Some(3);
            }
            if slow2 == 5 {
                info = Some(4);
            }
            if slow1 == 10 {
                info = Some(5);
            }
            if info.is_some() {
                break info;
            }
            if failures == 2 {
                break None; // time for a new Jacobian
            }
            // Broyden's update of the Jacobian, by a matrix of rank 1.
            let qtnew = apply_transpose(&q, &new);
            let u: Vec<f64> = qtnew
                .iter()
                .zip(&model)
                .map(|(a, b)| (a - b) / pnorm)
                .collect();
            let v: Vec<f64> = diag
                .iter()
                .zip(&p)
                .map(|(d, p)| d * (d * p / pnorm))
                .collect();
            // ponytail: a new factorization in O(n^3); Givens rotations would do it in O(n^2).
            let updated = Mat::from_fn(n, n, |i, j| r[(i, j)] + u[i] * v[j]);
            let turn = Reflectors::new(updated, false);
            let t = turn.orthogonal();
            q = Mat::from_fn(n, n, |i, j| (0..n).map(|k| q[(i, k)] * t[(k, j)]).sum());
            r = turn.triangle(n);
            qtf = apply_transpose(&t, if accepted { &qtnew } else { &qtf });
            fresh = false;
        };
        if let Some(info) = info {
            let packed = (0..n)
                .flat_map(|i| (i..n).map(move |j| (i, j)))
                .map(|at| r[at]);
            return Ok(Hybrid {
                x: array(&x),
                fun: array(&fvec),
                r: array(&packed.collect::<Vec<_>>()),
                fjac: from_matrix(&q.transpose().to_owned()),
                qtf: array(&qtf),
                nfev,
                njev,
                info,
            });
        }
    }
}

/// The step from the steepest descent to the full one that has length `delta` (`dogleg`).
fn dogleg(r: &Mat<f64>, diag: &[f64], qtb: &[f64], delta: f64) -> Vec<f64> {
    let n = diag.len();
    let mut x = vec![0.0; n];
    for j in (0..n).rev() {
        let sum: f64 = (j + 1..n).map(|k| r[(j, k)] * x[k]).sum();
        let mut pivot = r[(j, j)];
        if pivot == 0.0 {
            let top = (0..=j).map(|i| r[(i, j)].abs()).fold(0.0, f64::max);
            pivot = if top == 0.0 {
                f64::EPSILON
            } else {
                f64::EPSILON * top
            };
        }
        x[j] = (qtb[j] - sum) / pivot;
    }
    let qnorm = norm(&times(diag, &x));
    if qnorm <= delta {
        return x;
    }
    let mut g: Vec<f64> = apply_transpose(r, qtb)
        .iter()
        .zip(diag)
        .map(|(g, d)| g / d)
        .collect();
    let gnorm = norm(&g);
    let mut length = 0.0;
    let mut alpha = delta / qnorm;
    if gnorm != 0.0 {
        for (g, d) in g.iter_mut().zip(diag) {
            *g = *g / gnorm / d;
        }
        let curve = norm(&apply(r, &g));
        length = gnorm / curve / curve;
        alpha = 0.0;
        if length < delta {
            let bnorm = dot(qtb, qtb).sqrt();
            let (a, b) = (length / delta, delta / qnorm);
            let mut t = bnorm / gnorm * (bnorm / qnorm) * a;
            t = t - b * a * a + ((t - b).powi(2) + (1.0 - b * b) * (1.0 - a * a)).sqrt();
            alpha = b * (1.0 - a * a) / t;
        }
    }
    let t = (1.0 - alpha) * length.min(delta);
    x.iter().zip(&g).map(|(x, g)| t * g + alpha * x).collect()
}
