//! Singular values: the drivers, a root of the secular equation, and the CS decomposition.

use faer::{Mat as Faer, MatRef};

use super::*;
use crate::field::Field;
use crate::linalg::blas;
use crate::linalg::cossin;
use crate::linalg::decomp::{Vectors, svd_one};
use crate::par;

pub(super) fn to_faer<T: Element>(a: &Mat<T>) -> Faer<T::Faer> {
    MatRef::from_column_major_slice(&T::faer(&a.data), a.m, a.n).to_owned()
}

pub(super) fn from_faer<T: Element>(a: MatRef<'_, T::Faer>) -> Mat<T> {
    let mut out = Mat::new(a.nrows(), a.ncols());
    T::with_faer(&mut out.data, |x| {
        faer::MatMut::from_column_major_slice_mut(x, a.nrows(), a.ncols()).copy_from(a);
    });
    out
}

/// `(u, s, v^H)`, or `None` for elements that are not finite. `full` asks for square `u` and `v`; without it there are none.
pub(super) fn svd<T: Element>(
    a: &Mat<T>,
    full: Option<bool>,
) -> Option<(Mat<T>, Vec<f64>, Mat<T>)> {
    let vectors = match full {
        None => Vectors::No,
        Some(false) => Vectors::Thin,
        Some(true) => Vectors::Full,
    };
    let f = to_faer(a);
    let (u, s, v) = par::with(a.m.min(a.n), |par| svd_one(f.as_ref(), vectors, par)).ok()?;
    let s = s.into_iter().map(|x| x.re()).collect();
    Some((from_faer(u.as_ref()), s, from_faer::<T>(v.as_ref()).h()))
}

/// The root number `i` of `1 + rho * sum(z^2 / (d^2 - s^2))` for ascending `d`: `d - s`, `s` and `d + s`.
fn secular(d: &[f64], z: &[f64], rho: f64, i: usize) -> (Vec<f64>, f64, Vec<f64>) {
    let n = d.len();
    // The function at `d[k] + t`.
    let f = |k: usize, t: f64| {
        let term = |(&d_j, &z): (&f64, &f64)| z / ((d_j - d[k]) - t) * (z / (d_j + d[k] + t));
        1.0 + rho * d.iter().zip(z).map(term).sum::<f64>()
    };
    let (k, mut low, mut high) = if i + 1 < n {
        // The nearer end is the origin, so that differences from it are exact.
        let half = (d[i + 1] - d[i]) / 2.0;
        match f(i, half) >= 0.0 {
            true => (i, 0.0, half),
            false => (i + 1, -half, 0.0),
        }
    } else {
        let size: f64 = blas::nrm2(z);
        let far = rho * size * size;
        (i, 0.0, far / (d[i] + (d[i] * d[i] + far).sqrt()))
    };
    // Every step halves the interval or, near 0, its exponent.
    for _ in 0..200 {
        let mid = match low.abs().min(high.abs()) * 4.0 < low.abs().max(high.abs())
            && low * high >= 0.0
        {
            true => {
                let sign = if high > 0.0 { 1.0 } else { -1.0 };
                let (a, b) = (low.abs().max(1e-300), high.abs().max(1e-300));
                sign * a.sqrt() * b.sqrt()
            }
            false => (low + high) / 2.0,
        };
        if mid <= low || mid >= high {
            break;
        }
        match f(k, mid) >= 0.0 {
            true => high = mid,
            false => low = mid,
        }
    }
    let t = if k == i { high } else { low };
    let minus = d.iter().map(|&x| (x - d[k]) - t).collect();
    let plus = d.iter().map(|&x| x + d[k] + t).collect();
    (minus, d[k] + t, plus)
}

/// `gejsv`, whose singular values and vectors are those of the other drivers here: accurate relative to the largest one.
// ponytail: no Jacobi rotations, so that tiny singular values are not accurate relative to themselves as in the reference.
fn gejsv<T: Element>(args: &Args<'_>) -> Result<Out> {
    let a = args.mat::<T>(0)?;
    let (m, n) = (a.m, a.n);
    fit(m >= n)?;
    let (joba, jobu, jobv) = (args.int(0)?, args.int(1)?, args.int(2)?);
    let transposes = args.flag(4)?;
    let rows = if !transposes && jobu == 3 { 0 } else { m };
    let cols = if rows == 0 && jobu == 3 {
        0
    } else if jobu == 1 {
        m
    } else {
        n
    };
    let (mut u, mut v) = (Mat::new(rows, cols), Mat::new(0, 0));
    if transposes || jobv != 3 {
        v = Mat::new(if jobv < 3 { n.max(1) } else { 1 }, n);
    }
    let (mut work, mut iwork) = (vec![0.0; 7], [0i64; 3]);
    let mut s = vec![0.0; n];
    let mut info = 0;
    if n > 0 {
        let full = jobu == 1;
        let Some((left, values, right)) = svd(&a, Some(full)) else {
            let nan = |a: Mat<T>| a.map(|_| T::of(f64::NAN));
            let out = Out::default()
                .reals::<T>(vec![f64::NAN; n])?
                .mat(nan(u))?
                .mat(nan(v))?;
            return Ok(out.reals::<T>(work)?.list(&iwork, 0)?.int(1));
        };
        s = values;
        if jobu < 2 {
            u = left;
        }
        if jobv < 2 {
            v = right.h();
        }
        // Without the vectors, what LAPACK leaves is its work space.
        let least = n as f64 * T::eps() * s[0];
        let rank = s
            .iter()
            .filter(|&&s| s > if joba < 4 { 0.0 } else { least })
            .count();
        if joba >= 4 {
            s[rank..].fill(0.0);
        }
        (work[0], work[1], work[2]) = (1.0, 1.0, -1.0);
        if joba == 1 || joba == 3 {
            // The condition number of the matrix with columns of norm 1.
            let mut b = a.clone();
            for j in 0..n {
                let norm: f64 = blas::nrm2(b.col(j)).into();
                b.col_mut(j)
                    .iter_mut()
                    .for_each(|x| *x = x.times(1.0 / norm));
            }
            if let Some((_, s, _)) = svd(&b, None).filter(|_| rank == n) {
                work[2] = 1.0 / s[n - 1];
            }
        }
        (work[3], work[4]) = (1.0, 1.0);
        iwork = [rank as i64, rank as i64, 0];
    } else {
        info = 0;
    }
    let out = Out::default().reals::<T>(s)?.mat(u)?.mat(v)?;
    Ok(out.reals::<T>(work)?.list(&iwork, 0)?.int(info))
}

/// `orcsd` and `uncsd`. The blocks, which LAPACK destroys, come back as they are.
fn orcsd<T: Element>(args: &Args<'_>) -> Result<Out> {
    let (transposed, signs) = (args.flag(4)?, args.flag(5)?);
    let blocks = [args.mat::<T>(0)?, args.mat(1)?, args.mat(2)?, args.mat(3)?];
    let [x11, x12, x21, x22] = &blocks;
    let (p, q, mp, mq) = (x11.m, x11.n, x22.m, x22.n);
    fit((x12.m, x12.n) == (p, mq) && (x21.m, x21.n) == (mp, q) && p + mp == q + mq)?;
    let array = |a: &Mat<T>| -> Result<Array> {
        let a = if transposed { a.t() } else { a.clone() };
        Ok(Array::from_vec(a.data, &[a.n, a.m])?.t())
    };
    let orders = [p, mp, q, mq];
    let finite = blocks.iter().all(|x| x.finite());
    // The rows of a transposed block have to fit into its columns.
    let info =
        i64::from(!finite) - 11 * i64::from(transposed && (p < q || p < mq || mp < q || mp < mq));
    let mut out = Out::default();
    for (i, x) in blocks.iter().enumerate() {
        out = out.like(args, i, x.clone())?;
    }
    let theta = p.min(mp).min(q).min(mq);
    let parts = if info == 0 {
        let c = cossin(
            &array(x11)?,
            &array(x12)?,
            &array(x21)?,
            &array(x22)?,
            signs,
        )?;
        out = out.push(c.theta);
        Some([c.u1, c.u2, c.v1h, c.v2h])
    } else {
        out = out.reals::<T>(vec![0.0; theta])?;
        None
    };
    for (i, n) in orders.into_iter().enumerate() {
        let n = if args.flag(i)? { n } else { 0 };
        out = match &parts {
            Some(parts) if n > 0 => out.push(if transposed {
                parts[i].t()
            } else {
                parts[i].clone()
            }),
            _ => out.mat(Mat::<T>::new(n, n))?,
        };
    }
    Ok(out.int(info))
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    match family {
        "gesdd" | "gesvd" => {
            let a = args.mat::<T>(0)?;
            let (uv, full) = (args.flag(0)?, args.flag(1)?);
            let k = a.m.min(a.n);
            let shapes = match (uv, full) {
                (false, _) => ((1, 1), (1, 1)),
                (true, true) => ((a.m, a.m), (a.n, a.n)),
                (true, false) => ((a.m, k), (k, a.n)),
            };
            let nan = |(m, n)| Mat::from_fn(m, n, |_, _| T::of(if uv { f64::NAN } else { 0.0 }));
            match svd(&a, uv.then_some(full)) {
                Some((u, s, vt)) if uv => out.mat(u)?.reals::<T>(s)?.mat(vt)?.int(0),
                Some((_, s, _)) => out
                    .mat(nan(shapes.0))?
                    .reals::<T>(s)?
                    .mat(nan(shapes.1))?
                    .int(0),
                None => {
                    let info = if family == "gesdd" { -4 } else { 1 };
                    let out = out.mat(nan(shapes.0))?.reals::<T>(vec![f64::NAN; k])?;
                    out.mat(nan(shapes.1))?.int(info)
                }
            }
        }
        "gejsv" => gejsv::<T>(args)?,
        "lasd4" => {
            let d = args.reals::<T>(0, 1)?;
            let n = d.len();
            let z = args.reals::<T>(1, n)?;
            let (i, rho) = (size(args.int(0)?), args.real::<T>(0)?);
            fit(i < n)?;
            if n == 1 {
                let s = (d[0] * d[0] + rho * z[0] * z[0]).sqrt();
                return out
                    .reals::<T>(vec![1.0])?
                    .real::<T>(s)
                    .reals::<T>(vec![1.0])?
                    .int(0)
                    .done();
            }
            let (minus, s, plus) = secular(&d, &z[..n], rho, i);
            out.reals::<T>(minus)?
                .real::<T>(s)
                .reals::<T>(plus)?
                .int(i64::from(!s.is_finite()))
        }
        "orcsd" | "uncsd" => orcsd::<T>(args)?,
        _ => return Ok(None),
    }
    .done()
}
