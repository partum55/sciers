//! Rational functions through given values, in the barycentric form: that of the AAA algorithm and that of Floater and
//! Hormann.

use faer::c64;
use numers::{Array, Result};

use super::{Rows, is_complex, scale, value, with_number, zeros};
use crate::field::{Field, load, store};
use crate::linalg::{eig_generalized, null_space, svd};
use crate::par::for_each;

/// The function `sum(w f / (z - x)) / sum(w / (z - x))` for support points `x` with the values `f` and the weights `w`.
#[derive(Clone, Debug)]
pub struct Rational {
    /// The support points, `(n,)`, all different.
    pub points: Array,
    /// The values there, `(n, ...)`.
    pub values: Array,
    /// The weights, `(n,)`.
    pub weights: Array,
}

/// What [`aaa`] found.
#[derive(Clone, Debug)]
pub struct Aaa {
    /// The function.
    pub function: Rational,
    /// The largest error at a point after each step.
    pub errors: Vec<f64>,
    /// Whether the last of them is small enough.
    pub converged: bool,
}

/// The larger one, or NaN if one of them is.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || a > b { a } else { b }
}

fn count(a: &Array) -> usize {
    a.shape().iter().product()
}

fn finite<T: Field>(x: T) -> bool {
    x.re().is_finite() && x.im().is_finite()
}

fn all_complex(arrays: &[&Array]) -> Result<bool> {
    arrays
        .iter()
        .try_fold(false, |any, a| Ok(is_complex(a)? || any))
}

impl Rational {
    /// An error if the sizes do not go together.
    fn check(&self) -> Result<usize> {
        let n = count(&self.points);
        let ok = self.points.ndim() == 1
            && self.weights.shape() == [n]
            && self.values.shape().first() == Some(&n)
            && n > 0;
        ok.then_some(n)
            .ok_or_else(|| value("the points, values and weights do not go together"))
    }

    /// The values at `at`, of shape `at.shape + values.shape[1:]`.
    pub fn evaluate(&self, at: &Array) -> Result<Array> {
        self.check()?;
        let shape = [at.shape(), &self.values.shape()[1..]].concat();
        with_number!(all_complex(&[&self.points, &self.values, &self.weights, at])?, T => {
            let (x, w) = (load::<T>(&self.points, self.points.shape())?, load::<T>(&self.weights, self.points.shape())?);
            let (f, z) = (Rows::<T>::load(&self.values)?, load::<T>(at, at.shape())?);
            let mut out = zeros::<T>(z.len(), f.width)?;
            if out.is_empty() {
                return store(out, &shape);
            }
            const PIECE: usize = 256;
            let work = z.len() * x.len() * f.width * 4;
            for_each(out.chunks_mut(PIECE * f.width).collect(), work, |i, out| {
                for (out, &z) in out.chunks_exact_mut(f.width).zip(&z[i * PIECE..]) {
                    if let Some(i) = x.iter().position(|&x| x == z) {
                        out.copy_from_slice(f.row(i));
                        continue;
                    }
                    let infinite = z.re().is_infinite() || z.im().is_infinite();
                    let mut below = <T as Field>::zero();
                    for (i, (&x, &w)) in x.iter().zip(&w).enumerate() {
                        let c = if infinite { w } else { w.over(z - x) };
                        below += c;
                        out.iter_mut().zip(f.row(i)).for_each(|(out, &f)| *out += c * f);
                    }
                    out.iter_mut().for_each(|out| *out = out.over(below));
                }
            });
            store(out, &shape)
        })
    }

    /// The finite `z` where `sum(c / (z - x))` is 0.
    fn zeros_of(&self, c: &Array) -> Result<Array> {
        let n = self.check()?;
        with_number!(all_complex(&[&self.points, c])?, T => {
            let (x, c) = (load::<T>(&self.points, &[n])?, load::<T>(c, &[n])?);
            let size = n + 1;
            let mut e = vec![<T as Field>::zero(); size * size];
            let mut b = e.clone();
            for i in 1..size {
                e[i] = c[i - 1];
                e[i * size] = <T as Field>::one();
                e[i * size + i] = x[i - 1];
                b[i * size + i] = <T as Field>::one();
            }
            let shape = [size, size];
            let eig = eig_generalized(&store(e, &shape)?, &store(b, &shape)?, false, false)?;
            let (a, b) = (load::<c64>(&eig.alpha, &[size])?, load::<c64>(&eig.beta, &[size])?);
            let zeros = a.iter().zip(&b).filter(|(_, b)| b.modulus() != 0.0);
            let zeros: Vec<c64> = zeros.map(|(a, &b)| a.over(b)).filter(|&z| finite(z)).collect();
            let count = zeros.len();
            store(zeros, &[count])
        })
    }

    /// The poles, complex numbers.
    pub fn poles(&self) -> Result<Array> {
        self.zeros_of(&self.weights)
    }

    /// Where the function is 0, complex numbers. The values must be numbers.
    pub fn roots(&self) -> Result<Array> {
        let shape = [self.check()?];
        with_number!(all_complex(&[&self.values, &self.weights])?, T => {
            let (f, w) = (load::<T>(&self.values, &shape)?, load::<T>(&self.weights, &shape)?);
            self.zeros_of(&store(f.into_iter().zip(w).map(|(f, w)| f * w).collect(), &shape)?)
        })
    }

    /// The residues at `poles`. The values must be numbers.
    pub fn residues(&self, poles: &Array) -> Result<Array> {
        let shape = [self.check()?];
        let all = |a: &Array| load::<c64>(a, &shape);
        let (x, f, w) = (all(&self.points)?, all(&self.values)?, all(&self.weights)?);
        let one = |z: c64| {
            let (mut above, mut slope) = (<c64 as Field>::zero(), <c64 as Field>::zero());
            for i in 0..x.len() {
                let c = <c64 as Field>::one().over(z - x[i]);
                above += c * (f[i] * w[i]);
                slope -= c * c * w[i];
            }
            above.over(slope)
        };
        let poles = load::<c64>(poles, poles.shape())?;
        let count = poles.len();
        store(poles.into_iter().map(one).collect(), &[count])
    }

    /// The function without the poles whose residue, relative to the distance to the next of the points `x`, is less than
    /// `tol` times the geometric mean of the values `y` there: each takes away the support point next to it, and the others
    /// get weights anew. Also how many poles that were.
    pub fn clean_up(&self, x: &Array, y: &Array, tol: f64) -> Result<(Rational, usize)> {
        let poles = self.poles()?;
        let residues = load::<c64>(&self.residues(&poles)?, poles.shape())?;
        let poles = load::<c64>(&poles, poles.shape())?;
        let m = count(x);
        let near = |z: c64, x: &[c64]| {
            let distance = x.iter().map(|&x| (z - x).modulus());
            let mut nearest = (0, f64::INFINITY);
            for (i, d) in distance.enumerate() {
                if d < nearest.1 {
                    nearest = (i, d);
                }
            }
            nearest
        };
        let points = load::<c64>(x, &[m])?;
        let logs = load::<c64>(y, &[m])?
            .iter()
            .map(|y| y.modulus().ln())
            .sum::<f64>();
        let least = tol * (logs / m as f64).exp();
        let support = load::<c64>(&self.points, self.points.shape())?;
        let mut keep = vec![true; support.len()];
        let mut count = 0;
        for (&z, residue) in poles.iter().zip(&residues) {
            if residue.modulus() / near(z, &points).1 < least {
                count += 1;
                keep[near(z, &support).0] = false;
            }
        }
        let n = keep.iter().filter(|&&k| k).count();
        if count == 0 || n == 0 {
            return Ok((self.clone(), 0));
        }
        with_number!(all_complex(&[x, y, &self.points, &self.values])?, T => {
            let kept = |a: &Array| {
                let a = load::<T>(a, &[keep.len()])?;
                Ok::<_, numers::Error>(a.into_iter().zip(&keep).filter(|(_, k)| **k).map(|(a, _)| a).collect::<Vec<T>>())
            };
            let (s, fs) = (kept(&self.points)?, kept(&self.values)?);
            let mut a = Vec::with_capacity(m * n);
            for (&z, &f) in load::<T>(x, &[m])?.iter().zip(&load::<T>(y, &[m])?) {
                if !s.contains(&z) {
                    a.extend(s.iter().zip(&fs).map(|(&s, &fs)| (f - fs).over(z - s)));
                }
            }
            let rows = a.len() / n;
            let (_, _, v) = svd(&store(a, &[rows, n])?, rows < n)?;
            let v = load::<T>(&v, v.shape())?;
            let w = v[(n - 1) * n..].iter().map(|&v| Field::conj(v)).collect();
            let function = Rational {
                points: store(s, &[n])?,
                values: store(fs, &[n])?,
                weights: store(w, &[n])?,
            };
            Ok((function, count))
        })
    }
}

fn largest(s: &[f64]) -> f64 {
    s.iter().copied().fold(0.0, f64::max)
}

fn smallest(s: &[f64]) -> f64 {
    s.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Makes the small singular values `s` of `a`, and the rows of `v` for them, as exact as the elements of `a` let them be:
/// `svd` gives 0 for those that are some hundred roundings of the largest. By the method of Jacobi, which turns pairs of
/// columns of `a @ v^H` until all are orthogonal. The order of the values may change.
fn refine<T: Field>(a: Vec<T>, s: &mut [f64], v: &mut [T]) {
    let (n, rows) = (s.len(), a.len() / s.len());
    let dot = |x: &[T], y: &[T]| {
        let terms = x.iter().zip(y).map(|(&x, &y)| Field::conj(x) * y);
        terms.fold(<T as Field>::zero(), |s, x| s + x)
    };
    // The triangle `r` has the same singular values, and fewer rows. By Gram and Schmidt, as `qr` too takes what is some
    // hundred roundings of the largest elements for 0.
    let mut a: Vec<Vec<T>> = (0..n)
        .map(|j| a.iter().skip(j).step_by(n).copied().collect())
        .collect();
    let mut r = vec![<T as Field>::zero(); n * n];
    for i in 0..n {
        let (q, others) = a[i..].split_first_mut().expect("i < n");
        let norm = dot(q, q).re().sqrt();
        r[i * n + i] = scale(<T as Field>::one(), norm);
        if norm == 0.0 {
            continue;
        }
        q.iter_mut().for_each(|q| *q = scale(*q, 1.0 / norm));
        for (j, a) in others.iter_mut().enumerate() {
            let by = dot(q, a);
            r[i * n + i + 1 + j] = by;
            a.iter_mut().zip(&*q).for_each(|(a, &q)| *a -= by * q);
        }
    }
    v.iter_mut().for_each(|v| *v = Field::conj(*v));
    // `r @ v^H`, each column with that of `v` after it.
    let mut columns: Vec<Vec<T>> = (v.chunks_exact(n))
        .map(|v| {
            let product = r.chunks_exact(n).map(|r| {
                let terms = r.iter().zip(v).map(|(&r, &v)| r * v);
                terms.fold(<T as Field>::zero(), |s, x| s + x)
            });
            product.chain(v.iter().copied()).collect()
        })
        .collect();
    for _ in 0..30 {
        let mut done = true;
        for q in 1..n {
            let (before, after) = columns.split_at_mut(q);
            let y = &mut after[0];
            for x in before {
                let g = dot(&x[..n], &y[..n]);
                let [xx, yy] = [&*x, &*y].map(|x| dot(&x[..n], &x[..n]).re());
                let size = g.modulus();
                if size.is_nan() || size <= rows as f64 * f64::EPSILON * xx.sqrt() * yy.sqrt() {
                    continue;
                }
                done = false;
                let phase = scale(Field::conj(g), 1.0 / size);
                let zeta = (yy - xx) / (2.0 * size);
                let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                let cos = 1.0 / t.hypot(1.0);
                let sin = cos * t;
                for (x, y) in x.iter_mut().zip(y.iter_mut()) {
                    let (old, new) = (*x, *y * phase);
                    *x = scale(old, cos) - scale(new, sin);
                    *y = scale(old, sin) + scale(new, cos);
                }
            }
        }
        if done {
            break;
        }
    }
    for ((column, s), v) in columns.iter().zip(s).zip(v.chunks_exact_mut(n)) {
        *s = dot(&column[..n], &column[..n]).re().sqrt();
        (v.iter_mut().zip(&column[n..])).for_each(|(v, &x)| *v = Field::conj(x));
    }
}

/// The weights with which the function is nearest to the values, from the rows of the matrix of Loewner `a` with `n`
/// columns: the direction that it makes the smallest. `badly` is set once the columns need to be scaled.
fn weights<T: Field>(a: Vec<T>, n: usize, badly: &mut bool) -> Result<Vec<T>> {
    let rows = a.len() / n;
    if rows < n {
        let ones = |count: usize| scale(<T as Field>::one(), 1.0 / (count as f64).sqrt());
        if rows == 0 {
            return Ok(vec![ones(n); n]);
        }
        let v = null_space(&store(a, &[rows, n])?, None)?;
        let count = v.shape()[1].max(1);
        let sum = |v: &[T]| v.iter().fold(<T as Field>::zero(), |s, &v| s + v);
        let v = load::<T>(&v, v.shape())?;
        return Ok(v.chunks(count).map(|v| sum(v) * ones(count)).collect());
    }
    let decompose = |a: Vec<T>| {
        let (_, s, v) = svd(&store(a.clone(), &[rows, n])?, false)?;
        let (mut s, mut v) = (load::<f64>(&s, &[n])?, load::<T>(&v, &[n, n])?);
        if s[n - 1] < 1e-10 * s[0] {
            refine(a, &mut s, &mut v);
        }
        Ok::<_, numers::Error>((s, v))
    };
    let mut norms = vec![1.0; n];
    let mut found = None;
    if !*badly {
        let (s, v) = decompose(a.clone())?;
        *badly = largest(&s) / smallest(&s) > 1.0 / (3.0 * f64::EPSILON);
        found = Some((s, v));
    }
    let (s, v) = match found {
        Some(found) if !*badly => found,
        _ => {
            let mut scaled = a;
            for (j, norm) in norms.iter_mut().enumerate() {
                let column = || scaled.iter().skip(j).step_by(n);
                // A column of zeros is as it should be.
                let most = column().map(|x| x.modulus()).fold(0.0, larger);
                if most > 0.0 {
                    let sum: f64 = column().map(|x| (x.modulus() / most).powi(2)).sum();
                    *norm = most * sum.sqrt();
                }
            }
            for row in scaled.chunks_exact_mut(n) {
                row.iter_mut()
                    .zip(&norms)
                    .for_each(|(x, by)| *x = scale(*x, 1.0 / by));
            }
            decompose(scaled)?
        }
    };
    let least = (0..n).filter(|&i| s[i] == smallest(&s));
    let count = least.clone().count() as f64;
    let mut out = vec![<T as Field>::zero(); n];
    for i in least {
        for (out, &v) in out.iter_mut().zip(&v[i * n..]) {
            *out += scale(Field::conj(v), 1.0 / count.sqrt());
        }
    }
    out.iter_mut()
        .zip(&norms)
        .for_each(|(w, by)| *w = scale(*w, 1.0 / by));
    Ok(out)
}

/// The rational function that the AAA algorithm of Nakatsukasa, Sète and Trefethen finds for the values `y` at the
/// different points `x`, all of them finite numbers. It takes as support points one after the other the ones where the
/// error is the largest, until it is less than `rtol` times the largest value, and at most `max_terms`.
///
/// ```
/// use sciers::Array;
/// use sciers::interpolate::aaa;
///
/// let x: Vec<f64> = (0..200).map(|i| f64::from(i) / 100.0 - 1.0).collect();
/// let y = x.iter().map(|x| x.exp()).collect();
/// let fit = aaa(&Array::from_vec(x, &[200])?, &Array::from_vec(y, &[200])?, 1e-13, 100)?;
/// assert!(fit.converged);
/// let v = fit.function.evaluate(&Array::from_vec(vec![0.123], &[1])?)?;
/// assert!((v.to_vec::<f64>().unwrap()[0] - 0.123_f64.exp()).abs() < 1e-12);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn aaa(x: &Array, y: &Array, rtol: f64, max_terms: usize) -> Result<Aaa> {
    let m = count(x);
    if x.ndim() != 1 || y.shape() != [m] || m == 0 || max_terms == 0 {
        return Err(value(
            "`x` and `y` must be 1-D, of the same size and not empty",
        ));
    }
    with_number!(all_complex(&[x, y])?, T => {
        let (z, f) = (load::<T>(x, &[m])?, load::<T>(y, &[m])?);
        if !z.iter().chain(&f).all(|&x| finite(x)) {
            return Err(value("`x` and `y` must be finite"));
        }
        let atol = rtol * f.iter().map(|f| f.modulus()).fold(0.0, larger);
        let sum = f.iter().fold(<T as Field>::zero(), |s, &f| s + f);
        let mut now = vec![scale(sum, 1.0 / m as f64); m];
        let mut left = vec![true; m];
        // The numbers of the support points.
        let mut support: Vec<usize> = Vec::new();
        let (mut errors, mut badly, mut converged) = (Vec::new(), false, false);
        let mut w = Vec::new();
        while !converged && support.len() < max_terms.min(m) {
            let mut worst: Option<(usize, f64)> = None;
            for i in (0..m).filter(|&i| left[i]) {
                let error = (f[i] - now[i]).modulus();
                let more = worst.is_none_or(|(_, most)| error > most || (error.is_nan() && !most.is_nan()));
                if more {
                    worst = Some((i, error));
                }
            }
            let (i, _) = worst.expect("points are left");
            left[i] = false;
            support.push(i);
            let n = support.len();
            let mut a = Vec::with_capacity((m - n) * n);
            for i in (0..m).filter(|&i| left[i]) {
                a.extend(support.iter().map(|&s| (f[i] - f[s]).over(z[i] - z[s])));
            }
            w = weights(a, n, &mut badly)?;
            let mut error = 0.0;
            for i in 0..m {
                let (mut above, mut below) = (<T as Field>::zero(), <T as Field>::zero());
                // At a support point there is its value, but not if its weight is 0.
                let mut there = false;
                for (&s, &w) in support.iter().zip(&w).filter(|(_, w)| **w != <T as Field>::zero()) {
                    there |= s == i;
                    let c = w.over(z[i] - z[s]);
                    above += c * f[s];
                    below += c;
                }
                now[i] = if there || !finite(below) { f[i] } else { above.over(below) };
                error = larger((f[i] - now[i]).modulus(), error);
            }
            errors.push(error);
            converged = error <= atol;
        }
        let used: Vec<(usize, T)> = support.into_iter().zip(w).filter(|(_, w)| *w != <T as Field>::zero()).collect();
        let shape = [used.len()];
        let pick = |from: &[T]| store(used.iter().map(|&(i, _)| from[i]).collect(), &shape);
        let function = Rational {
            points: pick(&z)?,
            values: pick(&f)?,
            weights: store(used.iter().map(|&(_, w)| w).collect(), &shape)?,
        };
        Ok(Aaa { function, errors, converged })
    })
}

/// The rational function of Floater and Hormann through the values `y`, `(n, ...)`, at the different points `x`. It mixes
/// the polynomials of degree `d` through each `d + 1` points next to each other and has no poles among the points.
pub fn floater_hormann(x: &Array, y: Array, d: usize) -> Result<Rational> {
    let n = count(x);
    if x.ndim() != 1 || d >= n {
        return Err(value("`d` must satisfy 0 <= d < n"));
    }
    with_number!(is_complex(x)?, T => {
        let z = load::<T>(x, &[n])?;
        let weight = |k: usize| {
            let all = (k.saturating_sub(d)..(k + 1).min(n - d)).map(|i| {
                let others = (i..=i + d).filter(|&j| j != k);
                1.0 / others.map(|j| (z[k] - z[j]).modulus()).product::<f64>()
            });
            let sum: f64 = all.sum();
            scale(<T as Field>::one(), if (k + d) % 2 == 0 { sum } else { -sum })
        };
        // ponytail: d^2 products for each point, as in SciPy; dividing them out one by one would need d.
        let mut w = vec![<T as Field>::zero(); n];
        for_each(w.iter_mut().collect(), n.saturating_mul(d * d + 1), |k, w| *w = weight(k));
        let function = Rational { points: x.clone(), values: y, weights: store(w, &[n])? };
        function.check()?;
        Ok(function)
    })
}
