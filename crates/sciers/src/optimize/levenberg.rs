//! Least squares by Levenberg and Marquardt, as MINPACK's `lmdif` and `lmder`.

use faer::Mat;
use numers::{Array, Result};

use super::VectorFn;
use super::diff::Derivative;
use super::vector::{array, dot, elements, matrix, norm, step, times, value};

/// A QR factorization with MINPACK's reflectors (`qrfac`).
pub(super) struct Reflectors {
    /// `r` above the diagonal, the reflectors on it and below.
    a: Mat<f64>,
    /// The diagonal of `r`.
    diagonal: Vec<f64>,
    /// The norms of the columns of the matrix.
    pub norms: Vec<f64>,
    /// Column `j` of `r` is column `order[j]` of the matrix.
    pub order: Vec<usize>,
}

impl Reflectors {
    pub fn new(mut a: Mat<f64>, pivot: bool) -> Self {
        let (m, n) = (a.nrows(), a.ncols());
        let norms: Vec<f64> = (0..n).map(|j| safe_norm(a.col_as_slice(j))).collect();
        let mut diagonal = norms.clone();
        let mut left = norms.clone();
        let mut order: Vec<usize> = (0..n).collect();
        for j in 0..m.min(n) {
            if pivot {
                let top = (j..n).fold(j, |t, k| if diagonal[k] > diagonal[t] { k } else { t });
                if top != j {
                    for i in 0..m {
                        let v = a[(i, j)];
                        a[(i, j)] = a[(i, top)];
                        a[(i, top)] = v;
                    }
                    diagonal[top] = diagonal[j];
                    left[top] = left[j];
                    order.swap(j, top);
                }
            }
            let mut size = safe_norm(&a.col_as_slice(j)[j..]);
            if size == 0.0 {
                diagonal[j] = 0.0;
                continue;
            }
            if a[(j, j)] < 0.0 {
                size = -size;
            }
            for x in &mut a.col_as_slice_mut(j)[j..] {
                *x /= size;
            }
            a[(j, j)] += 1.0;
            let v = a.col_as_slice(j)[j..].to_vec();
            for k in j + 1..n {
                let col = &mut a.col_as_slice_mut(k)[j..];
                let t = dot(&v, col) / v[0];
                for (x, v) in col.iter_mut().zip(&v) {
                    *x -= t * v;
                }
                if pivot && diagonal[k] != 0.0 {
                    let t = a[(j, k)] / diagonal[k];
                    diagonal[k] *= (1.0 - t * t).max(0.0).sqrt();
                    if 0.05 * (diagonal[k] / left[k]).powi(2) <= f64::EPSILON {
                        diagonal[k] = safe_norm(&a.col_as_slice(k)[j + 1..]);
                        left[k] = diagonal[k];
                    }
                }
            }
            diagonal[j] = -size;
        }
        Reflectors {
            a,
            diagonal,
            norms,
            order,
        }
    }

    /// The first `rows` rows of `r`.
    pub fn triangle(&self, rows: usize) -> Mat<f64> {
        Mat::from_fn(rows, self.a.ncols(), |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Less => self.a[(i, j)],
            std::cmp::Ordering::Equal => self.diagonal[j],
            std::cmp::Ordering::Greater => 0.0,
        })
    }

    /// `q.T @ x`
    pub fn turn(&self, x: &mut [f64]) {
        for j in 0..self.a.nrows().min(self.a.ncols()) {
            self.reflect(j, x);
        }
    }

    /// `q @ x`
    pub fn turn_back(&self, x: &mut [f64]) {
        for j in (0..self.a.nrows().min(self.a.ncols())).rev() {
            self.reflect(j, x);
        }
    }

    fn reflect(&self, j: usize, x: &mut [f64]) {
        let v = &self.a.col_as_slice(j)[j..];
        if v[0] != 0.0 {
            let t = -dot(v, &x[j..]) / v[0];
            for (x, v) in x[j..].iter_mut().zip(v) {
                *x += t * v;
            }
        }
    }

    /// The square `q`.
    pub fn orthogonal(&self) -> Mat<f64> {
        let m = self.a.nrows();
        let mut q = Mat::from_fn(m, m, |i, j| f64::from(u8::from(i == j)));
        for c in 0..m {
            for j in (0..m.min(self.a.ncols())).rev() {
                self.reflect(j, q.col_as_slice_mut(c));
            }
        }
        q
    }
}

/// The Euclidean norm, of numbers whose squares are none too.
fn safe_norm(x: &[f64]) -> f64 {
    let n = norm(x);
    if n.is_normal() && n < 1e150 && n > 1e-150 {
        return n;
    }
    let top = x.iter().fold(
        0.0f64,
        |m, x| if x.is_nan() { f64::NAN } else { m.max(x.abs()) },
    );
    if top == 0.0 || !top.is_finite() {
        return top;
    }
    top * x.iter().map(|x| (x / top).powi(2)).sum::<f64>().sqrt()
}

/// The scales given, which must be positive, or ones.
pub(super) fn weights(given: &Option<Vec<f64>>, n: usize) -> Result<Vec<f64>> {
    match given {
        Some(d) if d.len() != n || !d.iter().all(|&d| d > 0.0) => Err(value(
            "`diag` must hold a positive number for each variable.",
        )),
        Some(d) => Ok(d.clone()),
        None => Ok(vec![1.0; n]),
    }
}

/// MINPACK's forward differences (`fdjac1` and `fdjac2`).
pub(super) fn minpack_differences(
    f: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    x: &[f64],
    f0: &[f64],
    epsfcn: f64,
) -> Result<Mat<f64>> {
    let eps = epsfcn.max(f64::EPSILON).sqrt();
    let mut out = Mat::zeros(f0.len(), x.len());
    let mut at = x.to_vec();
    for j in 0..x.len() {
        let h = if x[j] == 0.0 { eps } else { eps * x[j].abs() };
        at[j] = x[j] + h;
        let y = f(&at)?;
        at[j] = x[j];
        for ((o, y), f0) in out.col_as_slice_mut(j).iter_mut().zip(y).zip(f0) {
            *o = (y - f0) / h;
        }
    }
    Ok(out)
}

/// How [`levenberg`] works.
#[derive(Clone, Debug)]
pub struct LevenbergOptions {
    /// Stop when the sum of squares decreases by less than this part of it.
    pub ftol: f64,
    /// Stop when steps are less than this part of `x`.
    pub xtol: f64,
    /// Stop when the residuals are this close to orthogonal to the columns of the Jacobian.
    pub gtol: f64,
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

impl Default for LevenbergOptions {
    fn default() -> Self {
        LevenbergOptions {
            ftol: 1.49012e-08,
            xtol: 1.49012e-08,
            gtol: 0.0,
            maxfev: None,
            epsfcn: f64::EPSILON,
            factor: 100.0,
            diag: None,
        }
    }
}

/// The result of [`levenberg`].
#[derive(Clone, Debug)]
pub struct LeastSquaresMinpack {
    /// The point.
    pub x: Array,
    /// The residuals there.
    pub fun: Array,
    /// The inverse of `J.T @ J`, unless that is singular: times the variance of the residuals, the
    /// covariance of `x`.
    pub cov_x: Option<Array>,
    /// MINPACK's `fjac`, transposed: the triangular factor of the last Jacobian with its columns
    /// in the order `ipvt`, and the reflectors.
    pub fjac: Array,
    /// The order of the columns.
    pub ipvt: Vec<usize>,
    /// The first `n` elements of the transpose of the orthogonal factor times the residuals.
    pub qtf: Array,
    /// Calls of the function.
    pub nfev: usize,
    /// Calls of the Jacobian.
    pub njev: usize,
    /// MINPACK's `info`: 1 to 4 for a minimum by `ftol`, `xtol`, both or `gtol`, 5 for too many
    /// calls, 6 to 8 for tolerances that are too small.
    pub info: u8,
}

/// `scipy.optimize.leastsq`: the minimum of the sum of squares of `m >= n` functions of `n`
/// variables. With [`Derivative::Approx`], differences are always taken as MINPACK does.
pub fn levenberg(
    f: VectorFn<'_>,
    x0: &Array,
    mut jacobian: Derivative<'_>,
    options: LevenbergOptions,
) -> Result<LeastSquaresMinpack> {
    let mut x = elements(x0)?;
    let n = x.len();
    let mut diag = weights(&options.diag, n)?;
    let exact = matches!(jacobian, Derivative::Exact(_));
    let maxfev = options
        .maxfev
        .unwrap_or(if exact { 100 } else { 200 } * (n + 1));
    let LevenbergOptions {
        ftol,
        xtol,
        gtol,
        factor,
        ..
    } = options;
    if n == 0 || ftol < 0.0 || xtol < 0.0 || gtol < 0.0 || maxfev == 0 || factor <= 0.0 {
        return Err(value("Improper input parameters."));
    }
    let eps = f64::EPSILON;
    let (mut nfev, mut njev) = (0, 0);
    let mut call = |x: &[f64], nfev: &mut usize| {
        *nfev += 1;
        elements(&f(&array(x))?)
    };
    let mut fvec = call(&x, &mut nfev)?;
    let m = fvec.len();
    if m < n {
        return Err(value(format!(
            "Improper input: func input vector length N={n} must not exceed func output vector \
             length M={m}"
        )));
    }
    let mut fnorm = norm(&fvec);
    let (mut par, mut delta, mut xnorm) = (0.0f64, 0.0f64, 0.0);
    let mut first = true;
    loop {
        let j = match &mut jacobian {
            Derivative::Exact(j) => {
                njev += 1;
                matrix(&j(&array(&x))?, m, n)?
            }
            Derivative::Approx(_) => {
                minpack_differences(&mut |x| call(x, &mut nfev), &x, &fvec, options.epsfcn)?
            }
        };
        let qr = Reflectors::new(j, true);
        if first {
            if options.diag.is_none() {
                diag = qr
                    .norms
                    .iter()
                    .map(|&s| if s == 0.0 { 1.0 } else { s })
                    .collect();
            }
            xnorm = norm(&times(&diag, &x));
            delta = factor * if xnorm == 0.0 { 1.0 } else { xnorm };
        }
        let mut qtf = fvec.clone();
        qr.turn(&mut qtf);
        qtf.truncate(n);
        let r = qr.triangle(n);
        let mut gnorm = 0.0f64;
        if fnorm != 0.0 {
            for (j, &l) in qr.order.iter().enumerate() {
                if qr.norms[l] != 0.0 {
                    let sum: f64 = (0..=j).map(|i| r[(i, j)] * (qtf[i] / fnorm)).sum();
                    gnorm = gnorm.max((sum / qr.norms[l]).abs());
                }
            }
        }
        let mut info = (gnorm <= gtol).then_some(4);
        if info.is_none() {
            if options.diag.is_none() {
                for (d, &s) in diag.iter_mut().zip(&qr.norms) {
                    *d = d.max(s);
                }
            }
            loop {
                let (p, new_par) = damped_step(&r, &qr.order, &diag, &qtf, delta, par);
                par = new_par;
                let p: Vec<f64> = p.iter().map(|p| -p).collect();
                let at = step(&x, 1.0, &p);
                let pnorm = norm(&times(&diag, &p));
                if first {
                    delta = delta.min(pnorm);
                }
                let new = call(&at, &mut nfev)?;
                if new.len() != m {
                    return Err(value("The function gives results of different sizes."));
                }
                let fnorm1 = norm(&new);
                let actual = if 0.1 * fnorm1 < fnorm {
                    1.0 - (fnorm1 / fnorm).powi(2)
                } else {
                    -1.0
                };
                let jp: Vec<f64> = (0..n)
                    .map(|i| (i..n).map(|j| r[(i, j)] * p[qr.order[j]]).sum())
                    .collect();
                let t1 = (norm(&jp) / fnorm).powi(2);
                let t2 = (par.sqrt() * pnorm / fnorm).powi(2);
                let predicted = t1 + t2 / 0.5;
                let slope = -(t1 + t2);
                let ratio = if predicted != 0.0 {
                    actual / predicted
                } else {
                    0.0
                };
                if ratio <= 0.25 {
                    let mut t = if actual >= 0.0 {
                        0.5
                    } else {
                        0.5 * slope / (slope + 0.5 * actual)
                    };
                    if 0.1 * fnorm1 >= fnorm || t < 0.1 {
                        t = 0.1;
                    }
                    delta = t * delta.min(pnorm / 0.1);
                    par /= t;
                } else if par == 0.0 || ratio >= 0.75 {
                    delta = pnorm / 0.5;
                    par *= 0.5;
                }
                if ratio >= 1e-4 {
                    x = at;
                    xnorm = norm(&times(&diag, &x));
                    fvec = new;
                    fnorm = fnorm1;
                    first = false;
                }
                let small =
                    |tol: f64| actual.abs() <= tol && predicted <= tol && 0.5 * ratio <= 1.0;
                info = match (small(ftol), delta <= xtol * xnorm) {
                    (true, true) => Some(3),
                    (true, false) => Some(1),
                    (false, true) => Some(2),
                    _ => None,
                };
                if info.is_some() {
                    break;
                }
                if nfev >= maxfev {
                    info = Some(5);
                }
                if small(eps) {
                    info = Some(6);
                }
                if delta <= eps * xnorm {
                    info = Some(7);
                }
                if gnorm <= eps {
                    info = Some(8);
                }
                if info.is_some() || ratio >= 1e-4 {
                    break;
                }
            }
        }
        if let Some(info) = info {
            let fjac = Mat::from_fn(
                n,
                m,
                |j, i| if i == j { qr.diagonal[j] } else { qr.a[(i, j)] },
            );
            return Ok(LeastSquaresMinpack {
                x: array(&x),
                fun: array(&fvec),
                cov_x: covariance(&r, &qr.order).map(|c| super::vector::from_matrix(&c)),
                fjac: super::vector::from_matrix(&fjac),
                ipvt: qr.order,
                qtf: array(&qtf),
                nfev,
                njev,
                info,
            });
        }
    }
}

/// The inverse of `J.T @ J` for the factor `r` of the reordered `J`.
fn covariance(r: &Mat<f64>, order: &[usize]) -> Option<Mat<f64>> {
    let n = order.len();
    if (0..n).any(|i| r[(i, i)] == 0.0) {
        return None;
    }
    // Rows of the inverse of r, in the order of the variables.
    let mut inverse = Mat::<f64>::zeros(n, n);
    for c in 0..n {
        let mut e = vec![0.0; n];
        e[c] = 1.0;
        for i in (0..=c).rev() {
            let sum: f64 = (i + 1..=c).map(|k| r[(i, k)] * e[k]).sum();
            e[i] = (e[i] - sum) / r[(i, i)];
        }
        for (i, &l) in order.iter().enumerate() {
            inverse[(l, c)] = e[i];
        }
    }
    Some(Mat::from_fn(n, n, |i, j| {
        (0..n).map(|k| inverse[(i, k)] * inverse[(j, k)]).sum()
    }))
}

/// Solves `r.T @ x = b` for an upper triangular `r`.
fn solve_transposed(r: &Mat<f64>, b: &mut [f64]) {
    for j in 0..b.len() {
        let sum = dot(&r.col_as_slice(j)[..j], &b[..j]);
        b[j] = (b[j] - sum) / r[(j, j)];
    }
}

/// The least squares solution of `[r p'; diag(d)] x = [qtb; 0]`, and the triangular factor of that
/// matrix (`qrsolv`).
fn solve_damped(r: &Mat<f64>, order: &[usize], d: &[f64], qtb: &[f64]) -> (Vec<f64>, Mat<f64>) {
    let n = order.len();
    let mut s = r.clone();
    let mut w = qtb.to_vec();
    for j in 0..n {
        if d[order[j]] == 0.0 {
            continue;
        }
        // Turn the row of d into zeros.
        let mut row = vec![0.0; n];
        row[j] = d[order[j]];
        let mut b = 0.0;
        for k in j..n {
            if row[k] == 0.0 {
                continue;
            }
            let (sin, cos);
            if s[(k, k)].abs() >= row[k].abs() {
                let tan = row[k] / s[(k, k)];
                cos = 0.5 / (0.25 + 0.25 * tan * tan).sqrt();
                sin = cos * tan;
            } else {
                let cot = s[(k, k)] / row[k];
                sin = 0.5 / (0.25 + 0.25 * cot * cot).sqrt();
                cos = sin * cot;
            }
            (w[k], b) = (cos * w[k] + sin * b, -sin * w[k] + cos * b);
            for i in k..n {
                let (x, y) = (s[(k, i)], row[i]);
                s[(k, i)] = cos * x + sin * y;
                row[i] = -sin * x + cos * y;
            }
        }
    }
    let rank = (0..n).find(|&i| s[(i, i)] == 0.0).unwrap_or(n);
    w[rank..].fill(0.0);
    for j in (0..rank).rev() {
        let sum: f64 = (j + 1..rank).map(|k| s[(j, k)] * w[k]).sum();
        w[j] = (w[j] - sum) / s[(j, j)];
    }
    let mut x = vec![0.0; n];
    for (w, &l) in w.iter().zip(order) {
        x[l] = *w;
    }
    (x, s)
}

/// The step of length `delta`, to a tenth, and the damping that gives it (`lmpar`).
fn damped_step(
    r: &Mat<f64>,
    order: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: f64,
) -> (Vec<f64>, f64) {
    let n = order.len();
    let tiny = f64::MIN_POSITIVE;
    // The full step.
    let rank = (0..n).find(|&i| r[(i, i)] == 0.0).unwrap_or(n);
    let mut w = qtb.to_vec();
    w[rank..].fill(0.0);
    for j in (0..rank).rev() {
        w[j] /= r[(j, j)];
        let t = w[j];
        for i in 0..j {
            w[i] -= r[(i, j)] * t;
        }
    }
    let mut x = vec![0.0; n];
    for (w, &l) in w.iter().zip(order) {
        x[l] = *w;
    }
    let mut scaled = times(diag, &x);
    let mut length = norm(&scaled);
    let mut over = length - delta;
    if over <= 0.1 * delta {
        return (x, 0.0);
    }
    // Newton's correction for the triangular matrix t.
    let correction = |t: &Mat<f64>, scaled: &[f64], length: f64, over: f64| {
        let mut w: Vec<f64> = order
            .iter()
            .map(|&l| diag[l] * (scaled[l] / length))
            .collect();
        solve_transposed(t, &mut w);
        let t = norm(&w);
        over / delta / t / t
    };
    let mut low = if rank == n {
        correction(r, &scaled, length, over)
    } else {
        0.0
    };
    let g: Vec<f64> = (0..n)
        .map(|j| dot(&r.col_as_slice(j)[..=j], &qtb[..=j]) / diag[order[j]])
        .collect();
    let gnorm = norm(&g);
    let mut high = gnorm / delta;
    if high == 0.0 {
        high = tiny / delta.min(0.1);
    }
    let mut par = par.max(low).min(high);
    if par == 0.0 {
        par = gnorm / length;
    }
    for i in 1.. {
        if par == 0.0 {
            par = tiny.max(0.001 * high);
        }
        let damping: Vec<f64> = diag.iter().map(|d| par.sqrt() * d).collect();
        let s;
        (x, s) = solve_damped(r, order, &damping, qtb);
        scaled = times(diag, &x);
        length = norm(&scaled);
        let before = over;
        over = length - delta;
        if over.abs() <= 0.1 * delta || (low == 0.0 && over <= before && before < 0.0) || i == 10 {
            break;
        }
        let change = correction(&s, &scaled, length, over);
        if over > 0.0 {
            low = low.max(par);
        } else if over < 0.0 {
            high = high.min(par);
        }
        par = low.max(par + change);
    }
    (x, par)
}
