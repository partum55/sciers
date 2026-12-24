//! Pole placement by state feedback, as in `scipy.signal.place_poles`: the methods of Kautsky,
//! Nichols and Van Dooren (KNV0) and of Yang and Tits (YT).

use faer::c64;
use numers::linalg::{det, matrix_rank};
use numers::{Array, DType, Result};

use super::lti::Mat;
use super::{complex, cvector, real, value};
use crate::linalg::{eig, lstsq, qr, solve, svd};

/// The method of [`place_poles`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceMethod {
    /// Kautsky, Nichols and Van Dooren, for real poles only.
    Knv0,
    /// Yang and Tits.
    Yt,
}

/// The result of [`place_poles`].
#[derive(Clone, Debug)]
pub struct Placement {
    /// `k`, such that `a - b k` has the poles asked for.
    pub gain: Array,
    /// The eigenvalues of `a - b k`.
    pub computed_poles: Array,
    /// The poles asked for, in the order of `computed_poles`.
    pub requested_poles: Array,
    /// The eigenvectors of `a - b k`.
    pub x: Array,
    /// The relative change of the determinant of `x` in the last iteration, NaN without iterations.
    pub rtol: f64,
    /// The number of iterations, `None` if there was nothing to iterate on.
    pub iterations: Option<usize>,
    /// Whether the iteration stopped by the tolerance.
    pub converged: bool,
}

/// The real poles in ascending order and then the pairs of conjugates.
fn ordered(poles: &[c64]) -> Result<Vec<c64>> {
    let order = |a: &c64, b: &c64| a.re.total_cmp(&b.re).then(a.im.total_cmp(&b.im));
    let mut out: Vec<c64> = poles.iter().filter(|p| p.im == 0.0).copied().collect();
    out.sort_by(order);
    let mut below: Vec<c64> = poles.iter().filter(|p| p.im < 0.0).copied().collect();
    below.sort_by(order);
    for p in below {
        if poles.contains(&p.conj()) {
            out.extend([p, p.conj()]);
        }
    }
    if out.len() != poles.len() {
        return Err(value(
            "Complex poles must come with their conjugates".into(),
        ));
    }
    Ok(out)
}

const SQRT2: f64 = std::f64::consts::SQRT_2;

fn re(x: f64) -> c64 {
    c64::new(x, 0.0)
}

fn norm(v: &Mat) -> f64 {
    v.data.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

fn times(m: &Mat, s: f64) -> Mat {
    Mat::zeros(m.rows, m.cols).plus(m, s)
}

/// The conjugate.
fn conj(m: &Mat) -> Mat {
    Mat::from_fn(m.rows, m.cols, |i, j| m.at(i, j).conj())
}

/// `numpy.allclose(a, b)`.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-8 + 1e-5 * b.abs()
}

fn negligible(m: &Mat) -> bool {
    m.data.iter().all(|z| z.norm() <= 1e-8)
}

/// The full `q` of the QR decomposition.
fn unitary(m: &Mat) -> Result<Mat> {
    Mat::new(&qr(&m.exact()?)?.0)
}

/// The columns of `m` but those in `skip`.
fn without(m: &Mat, skip: &[usize]) -> Mat {
    let kept: Vec<usize> = (0..m.cols).filter(|j| !skip.contains(j)).collect();
    Mat::from_fn(m.rows, kept.len(), |i, j| m.at(i, kept[j]))
}

fn column(m: &Mat, j: usize) -> Mat {
    m.part(0..m.rows, j..j + 1)
}

/// Sets column `j` of `x` to the real parts of `values`.
fn set(x: &mut Mat, j: usize, values: impl Iterator<Item = f64>) {
    for (i, v) in values.enumerate().take(x.rows) {
        x.data[i * x.cols + j] = re(v);
    }
}

fn beside(a: &Mat, b: &Mat) -> Mat {
    let mut out = Mat::zeros(a.rows, a.cols + b.cols);
    out.place(0, 0, a, 1.0);
    out.place(0, a.cols, b, 1.0);
    out
}

fn above(a: &Mat, b: &Mat) -> Mat {
    let mut out = Mat::zeros(a.rows + b.rows, a.cols);
    out.place(0, 0, a, 1.0);
    out.place(a.rows, 0, b, 1.0);
    out
}

fn knv0(kernel: &[Mat], x: &mut Mat, j: usize) -> Result<()> {
    let q = unitary(&without(x, &[j]))?;
    let k = &kernel[j];
    let y = k.mul(&k.t()).mul(&column(&q, q.cols - 1));
    if !negligible(&y) {
        let size = norm(&y);
        set(x, j, y.data.iter().map(|z| z.re / size));
    }
    Ok(())
}

fn yt_real(kernel: &[Mat], q: &Mat, x: &mut Mat, i: usize, j: usize) -> Result<()> {
    let (u, v) = (column(q, q.cols - 2), column(q, q.cols - 1));
    let skew = u.mul(&v.t()).plus(&v.mul(&u.t()), -1.0);
    let m = kernel[i].t().mul(&skew).mul(&kernel[j]);
    let (um, sm, vh) = svd(&m.exact()?, true)?;
    let (um, sm, vh) = (Mat::new(&um)?, real(&sm)?, Mat::new(&vh)?);
    let (mu1, mu2) = (column(&um, 0), column(&um, 1));
    let row = |i: usize| vh.part(i..i + 1, 0..vh.cols).t();
    let (nu1, nu2) = (row(0), row(1));
    let pair = above(&column(x, i), &column(x, j));
    let span = if !close(sm[0], sm[1]) {
        above(&kernel[i].mul(&mu1), &kernel[j].mul(&nu1))
    } else {
        let (ki, kj) = (&kernel[i], &kernel[j]);
        let mut both = Mat::zeros(ki.rows + kj.rows, ki.cols + kj.cols);
        both.place(0, 0, ki, 1.0);
        both.place(ki.rows, ki.cols, kj, 1.0);
        both.mul(&above(&beside(&mu1, &mu2), &beside(&nu1, &nu2)))
    };
    let new = span.mul(&span.t().mul(&pair));
    let n = x.rows;
    let (new, scale) = if negligible(&new) {
        (column(&span, 0), 1.0)
    } else {
        let scale = SQRT2 / norm(&new);
        (new, scale)
    };
    set(x, i, new.data[..n].iter().map(|z| z.re * scale));
    set(x, j, new.data[n..].iter().map(|z| z.re * scale));
    Ok(())
}

fn yt_complex(kernel: &[Mat], q: &Mat, x: &mut Mat, i: usize, j: usize) -> Result<()> {
    let u = Mat::from_fn(q.rows, 1, |i, _| {
        c64::new(q.at(i, q.cols - 2).re, q.at(i, q.cols - 1).re) * SQRT2
    });
    let k = &kernel[i];
    let skew = u.mul(&conj(&u).t()).plus(&conj(&u).mul(&u.t()), -1.0);
    let m = conj(k).t().mul(&skew).mul(k);
    let e = eig(&m.array(DType::C128)?, false, true)?;
    let (w, vr) = (complex(&e.w)?, Mat::new(&e.vr.expect("asked for"))?);
    let mut order: Vec<usize> = (0..w.len()).collect();
    order.sort_by(|&a, &b| w[a].norm().total_cmp(&w[b].norm()));
    let (first, second) = (order[order.len() - 1], order[order.len() - 2]);
    let mu = if !close(w[first].norm(), w[second].norm()) {
        column(&vr, first)
    } else {
        beside(&column(&vr, first), &column(&vr, second))
    };
    let span = k.mul(&mu);
    let pair = Mat::from_fn(x.rows, 1, |row, _| {
        c64::new(x.at(row, i).re, x.at(row, j).re)
    });
    let new = span.mul(&conj(&span).t().mul(&pair));
    let (new, scale) = if negligible(&new) {
        (column(&span, 0), 1.0)
    } else {
        let scale = 1.0 / norm(&new);
        (new, scale)
    };
    set(x, i, new.data.iter().map(|z| z.re * scale));
    set(x, j, new.data.iter().map(|z| z.im * scale));
    Ok(())
}

/// The order in which the Yang and Tits method takes the columns, in pairs, or alone where the
/// two indices are the same.
fn schedule(n: usize, real_poles: usize, first_is_real: bool) -> Vec<(usize, usize)> {
    let half = real_poles / 2;
    let odd = half + real_poles % 2;
    let mut order = Vec::new();
    if real_poles > 0 {
        order.push((real_poles, 1));
    }
    let complex_pairs = |order: &mut Vec<(usize, usize)>| {
        order.extend((real_poles + 1..=n).step_by(2).map(|c| (c, c + 1)));
    };
    let lone = |order: &mut Vec<(usize, usize)>| {
        if half == 0 && first_is_real {
            order.push((1, 1));
        }
        complex_pairs(order);
    };
    complex_pairs(&mut order);
    order.extend((1..odd).map(|r| (2 * r, 2 * r + 1)));
    order.extend((1..=half).map(|r| (2 * r - 1, 2 * r)));
    lone(&mut order);
    for j in 2..odd {
        order.extend((1..=half).map(|i| (i, i + j)));
    }
    lone(&mut order);
    for j in 2..odd {
        order.extend((half + 1..=real_poles).map(|i| {
            let k = i + j;
            (i, if k > real_poles { k - real_poles } else { k })
        }));
    }
    lone(&mut order);
    order.extend((1..=half).map(|i| (i, i + half)));
    lone(&mut order);
    order.iter().map(|&(i, j)| (i - 1, j - 1)).collect()
}

/// Turns the columns of `x` within their kernels until `|det x|` stops growing: whether it did,
/// the last relative change and the number of iterations.
fn optimize(
    method: PlaceMethod,
    kernel: &[Mat],
    x: &mut Mat,
    poles: &[c64],
    maxiter: usize,
    rtol: f64,
) -> Result<(bool, f64, usize)> {
    let n = poles.len();
    let order = match method {
        PlaceMethod::Knv0 => (0..n).map(|j| (j, j)).collect(),
        PlaceMethod::Yt => {
            let real_poles = poles.iter().filter(|p| p.im == 0.0).count();
            schedule(n, real_poles, poles[0].im == 0.0)
        }
    };
    let determinant = |x: &Mat| -> Result<f64> { Ok(real(&det(&x.exact()?)?)?[0].abs()) };
    let floor = f64::EPSILON.sqrt();
    let (mut stop, mut change, mut tried) = (false, 0.0, 0);
    while tried < maxiter && !stop {
        let before = determinant(x)?;
        for &(i, j) in &order {
            if i == j {
                knv0(kernel, x, i)?;
                continue;
            }
            let q = unitary(&without(x, &[i, j]))?;
            if poles[i].im == 0.0 {
                yt_real(kernel, &q, x, i, j)?;
            } else {
                yt_complex(kernel, &q, x, i, j)?;
            }
        }
        let after = determinant(x)?.max(floor);
        change = ((after - before) / after).abs();
        stop = change < rtol && after > floor;
        tried += 1;
    }
    Ok((stop, change, tried))
}

/// `scipy.signal.place_poles`: the gain `k` for which the real `a - b k`, `a` of shape `(n, n)`
/// and `b` of `(n, m)`, has the `n` `poles`, chosen so that the poles are as insensitive to
/// errors as the method can make them.
pub fn place_poles(
    a: &Array,
    b: &Array,
    poles: &Array,
    method: PlaceMethod,
    rtol: f64,
    maxiter: usize,
) -> Result<Placement> {
    if poles.ndim() > 1 {
        return Err(value("Poles must be a 1D array like.".into()));
    }
    let poles = ordered(&complex(poles)?)?;
    if a.ndim() != 2 {
        return Err(value("A must be a 2D array/matrix.".into()));
    }
    if b.ndim() != 2 {
        return Err(value("B must be a 2D array/matrix".into()));
    }
    let (a, b) = (Mat::new(a)?, Mat::new(b)?);
    let n = a.rows;
    if a.cols != n {
        return Err(value("A must be square".into()));
    }
    if poles.len() > n {
        return Err(value(format!(
            "maximum number of poles is {n} but you asked for {}",
            poles.len()
        )));
    }
    if poles.len() < n {
        return Err(value(format!(
            "number of poles is {} but you should provide {n}",
            poles.len()
        )));
    }
    if b.rows != n {
        return Err(value("A and B must have the same number of rows".into()));
    }
    let rank = real(&matrix_rank(&b.exact()?, None, false)?)?[0] as usize;
    if poles
        .iter()
        .any(|p| poles.iter().filter(|&q| q == p).count() > rank)
    {
        return Err(value(
            "at least one of the requested pole is repeated more than rank(B) times".into(),
        ));
    }
    if method == PlaceMethod::Knv0 && poles.iter().any(|p| p.im != 0.0) {
        return Err(value("Complex poles are not supported by KNV0".into()));
    }
    let m = b.cols;
    let (u, z) = qr(&b.exact()?)?;
    let (u, z) = (Mat::new(&u)?, Mat::new(&z)?);
    let (u0, u1) = (u.part(0..n, 0..rank), u.part(0..n, rank..n));
    let z = z.part(0..rank, 0..m);
    let impossible = || {
        value(
            "The poles you've chosen can't be placed. Check the controllability matrix and try \
             another set of poles"
                .into(),
        )
    };
    let (mut rtol_now, mut iterations, mut converged) = (f64::NAN, None, true);
    let (gain, x) = if n == rank {
        let mut diagonal = Mat::zeros(n, n);
        let mut i = 0;
        while i < n {
            let p = poles[i];
            diagonal.data[i * n + i] = re(p.re);
            if p.im != 0.0 {
                diagonal.data[i * n + i + 1] = re(-p.im);
                diagonal.data[(i + 1) * n + i + 1] = re(p.re);
                diagonal.data[(i + 1) * n + i] = re(p.im);
                i += 1;
            }
            i += 1;
        }
        let rhs = diagonal.plus(&a, -1.0).exact()?;
        let gain = Mat::new(&lstsq(&b.exact()?, &rhs, None)?.x)?;
        (gain, Mat::identity(n))
    } else {
        let mut kernel: Vec<Mat> = Vec::with_capacity(n);
        let mut x = Mat::zeros(n, n);
        while kernel.len() < n {
            let j = kernel.len();
            let mut shifted = a.clone();
            for i in 0..n {
                shifted.data[i * n + i] -= poles[j];
            }
            let space = u1.t().mul(&shifted).t();
            let q = unitary(&space)?;
            let k = q.part(0..n, space.cols..n);
            let mut sum = Mat::from_fn(n, 1, |i, _| (0..k.cols).map(|c| k.at(i, c)).sum());
            sum = times(&sum, 1.0 / norm(&sum));
            set(&mut x, j, sum.data.iter().map(|z| z.re));
            if poles[j].im != 0.0 {
                set(&mut x, j + 1, sum.data.iter().map(|z| z.im));
                kernel.push(k.clone());
            }
            kernel.push(k);
        }
        // With one input direction there is nothing to choose.
        if rank > 1 {
            let (stop, change, tried) = optimize(method, &kernel, &mut x, &poles, maxiter, rtol)?;
            (converged, rtol_now, iterations) = (stop, change, Some(tried));
        } else {
            (rtol_now, iterations) = (0.0, Some(0));
        }
        let mut i = 0;
        while i + 1 < n {
            if poles[i].im != 0.0 {
                for row in 0..n {
                    let (r, s) = (x.at(row, i), x.at(row, i + 1));
                    x.data[row * n + i] = r - c64::i() * s;
                    x.data[row * n + i + 1] = r + c64::i() * s;
                }
                i += 1;
            }
            i += 1;
        }
        let xt = x.t();
        let scaled = Mat::from_fn(n, n, |i, j| poles[i] * xt.at(i, j));
        let solved = |a: &Mat, b: &Mat| -> Result<Mat> {
            let out = solve(&a.exact()?, &b.exact()?).map_err(|_| impossible())?;
            Mat::new(&out)
        };
        let closed = solved(&xt, &scaled)?.t();
        if z.rows != z.cols {
            return Err(impossible());
        }
        let gain = solved(&z, &u0.t().mul(&closed.plus(&a, -1.0)))?;
        (gain, x)
    };
    let mut gain = times(&gain, -1.0);
    gain.data.iter_mut().for_each(|z| z.im = 0.0);
    let closed = a.plus(&b.mul(&gain), -1.0);
    let computed = ordered(&complex(&eig(&closed.exact()?, false, false)?.w)?)?;
    Ok(Placement {
        gain: gain.array(DType::F64)?,
        computed_poles: cvector(computed)?,
        requested_poles: cvector(poles)?,
        x: x.exact()?,
        rtol: rtol_now,
        iterations,
        converged,
    })
}
