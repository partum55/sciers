//! The 1-norm estimate of N. J. Higham and F. Tisseur (2000) and the action of the matrix
//! exponential of A. H. Al-Mohy and N. J. Higham (2011), as SciPy's `_onenormest.py` and
//! `_expm_multiply.py`.

use numers::{Array, Complex, DType, Error, Result, promote_types};

use super::{LinearOperator, axpy, dtype_of, max, real, scale};
use crate::field::{Field, load, store, with_field};

/// `n` numbers, each 1 or -1, at random.
pub type Signs<'a> = &'a mut dyn FnMut(usize) -> Result<Vec<f64>>;

/// An estimate of a 1-norm, with what certifies it: `norm(A v, 1) == norm(w, 1) = estimate
/// * norm(v, 1)`.
#[derive(Clone, Debug)]
pub struct NormEstimate {
    /// The estimate, a lower bound.
    pub estimate: f64,
    /// A unit vector.
    pub v: Array,
    /// `A v`.
    pub w: Array,
}

/// `A` or `A^H` times the columns.
fn columns<T: Field>(a: &dyn LinearOperator, x: &[Vec<T>], adjoint: bool) -> Result<Vec<Vec<T>>> {
    let (n, t) = (x[0].len(), x.len());
    let flat: Vec<T> = (0..n * t).map(|k| x[k % t][k / t]).collect();
    let flat = store(flat, &[n, t])?;
    let y = match adjoint {
        true => a.adjoint_matmul(&flat)?,
        false => a.matmul(&flat)?,
    };
    let y = load::<T>(&y, &[n, t])?;
    Ok((0..t)
        .map(|j| (0..n).map(|i| y[i * t + j]).collect())
        .collect())
}

/// The first position of the largest number, as NumPy's `argmax`.
fn argmax(x: &[f64]) -> usize {
    (1..x.len()).fold(0, |m, i| {
        if x[i] > x[m] || (x[i].is_nan() && !x[m].is_nan()) {
            i
        } else {
            m
        }
    })
}

/// Columns of signs are parallel when they are equal or negated.
fn parallel<T: Field>(v: &[T], w: &[T]) -> bool {
    let mut sum = T::zero();
    for (&v, &w) in v.iter().zip(w) {
        sum += v * w;
    }
    sum == real(v.len() as f64)
}

fn needs_resampling<T: Field>(i: usize, x: &[Vec<T>], old: &[Vec<T>]) -> bool {
    x[..i].iter().chain(old).any(|w| parallel(&x[i], w))
}

fn unit<T: Field>(n: usize, i: usize) -> Vec<T> {
    let mut v = vec![T::zero(); n];
    v[i] = T::one();
    v
}

fn onenormest_impl<T: Field>(
    a: &dyn LinearOperator,
    t: usize,
    itmax: usize,
    signs: Signs<'_>,
) -> Result<NormEstimate> {
    let n = a.shape().1;
    let sum = |y: &Vec<T>| y.iter().map(|v| v.modulus()).sum::<f64>();
    let certificate = |estimate, v: Vec<T>, w: Vec<T>| {
        Ok(NormEstimate {
            estimate,
            v: store(v.iter().map(|v| v.re()).collect::<Vec<f64>>(), &[n])?,
            w: store(w, &[n])?,
        })
    };
    // A small matrix is cheaper to compute than to estimate.
    if t >= n {
        let identity: Vec<Vec<T>> = (0..n).map(|i| unit(n, i)).collect();
        if n == 0 {
            return certificate(0.0, Vec::new(), Vec::new());
        }
        let mut explicit = columns(a, &identity, false)?;
        let sums: Vec<f64> = explicit.iter().map(sum).collect();
        let j = argmax(&sums);
        return certificate(sums[j], unit(n, j), explicit.swap_remove(j));
    }
    if itmax < 2 {
        return Err(Error::Value("at least two iterations are required".into()));
    }
    if t < 1 {
        return Err(Error::Value("at least one column is required".into()));
    }
    let mut resample = |column: &mut Vec<T>| -> Result<()> {
        for (x, s) in column.iter_mut().zip(signs(n)?) {
            *x = real(s);
        }
        Ok(())
    };

    // The first column is all ones, so that the estimate is exact for a nonnegative matrix.
    let mut x = vec![vec![T::one(); n]; t];
    if t > 1 {
        for column in &mut x[1..] {
            resample(column)?;
        }
        for i in 0..t {
            while needs_resampling(i, &x, &[]) {
                resample(&mut x[i])?;
            }
        }
    }
    for column in &mut x {
        scale(column, real(1.0 / n as f64));
    }
    let mut visited: Vec<usize> = Vec::new();
    let mut estimate = 0.0;
    let mut s = vec![vec![T::zero(); n]; t];
    let mut ind: Vec<usize> = Vec::new();
    let mut best = 0;
    let mut w = Vec::new();
    let mut k = 1;
    let result = loop {
        let mut y = columns(a, &x, false)?;
        let mags: Vec<f64> = y.iter().map(sum).collect();
        let best_j = argmax(&mags);
        let found = mags[best_j];
        if found > estimate || k == 2 {
            if k >= 2 {
                best = ind[best_j];
            }
            w = y[best_j].clone();
        }
        if k >= 2 && found <= estimate {
            break estimate;
        }
        estimate = found;
        if k > itmax {
            break found;
        }
        // Signs, with 1 for 0.
        for v in y.iter_mut().flatten() {
            let size = v.modulus();
            *v = if size == 0.0 {
                T::one()
            } else {
                *v * real::<T>(1.0 / size)
            };
        }
        let old = std::mem::replace(&mut s, y);
        if s.iter().all(|v| old.iter().any(|w| parallel(v, w))) {
            break found;
        }
        if t > 1 {
            for i in 0..t {
                while needs_resampling(i, &s, &old) {
                    resample(&mut s[i])?;
                }
            }
        }
        let z = columns(a, &s, true)?;
        let h: Vec<f64> = (0..n)
            .map(|i| z.iter().map(|z| z[i].modulus()).fold(0.0, max))
            .collect();
        if k >= 2 && h.iter().copied().fold(0.0, max) == h[best] {
            break found;
        }
        // The largest first; only the first `t + visited` are ever needed.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| h[i].total_cmp(&h[j]));
        order.reverse();
        order.truncate(t + visited.len());
        ind = order;
        if t > 1 {
            if ind.iter().take(t).all(|i| visited.contains(i)) {
                break found;
            }
            let (seen, new): (Vec<usize>, Vec<usize>) =
                ind.iter().partition(|i| visited.contains(i));
            ind = new;
            ind.extend(seen);
        }
        for (column, &i) in x.iter_mut().zip(&ind) {
            *column = unit(n, i);
        }
        let new: Vec<usize> = ind
            .iter()
            .take(t)
            .copied()
            .filter(|i| !visited.contains(i))
            .collect();
        visited.extend(new);
        k += 1;
    };
    certificate(result, unit(n, best), w)
}

/// An estimate of the 1-norm of a square operator with its adjoint, from `t` columns and at
/// most `itmax` iterations.
pub fn onenormest(
    a: &dyn LinearOperator,
    t: usize,
    itmax: usize,
    signs: Signs<'_>,
) -> Result<NormEstimate> {
    let (m, n) = a.shape();
    if m != n {
        return Err(Error::Value(
            "expected the operator to act like a square matrix".into(),
        ));
    }
    let dtype = dtype_of(a, &Array::zeros(a.dtype(), &[0], numers::Order::C)?)?;
    with_field!(dtype, T => onenormest_impl::<T>(a, t, itmax, signs))
}

/// `(t (A - mu I))^p`.
struct Power<'a, T> {
    a: &'a dyn LinearOperator,
    mu: T,
    t: f64,
    p: usize,
    dtype: DType,
}

impl<T: Field> Power<'_, T> {
    fn product(&self, x: &Array, adjoint: bool) -> Result<Array> {
        let shape = x.shape().to_vec();
        let size = x.len();
        let mut x = load::<T>(x, &shape)?;
        let mu = if adjoint { self.mu.conj() } else { self.mu };
        for _ in 0..self.p {
            let v = store(x.clone(), &shape)?;
            let y = match adjoint {
                true => self.a.adjoint_matmul(&v)?,
                false => self.a.matmul(&v)?,
            };
            let mut y = load::<T>(&y.ravel(numers::Order::C)?, &[size])?;
            axpy(&mut y, -mu, &x);
            scale(&mut y, real(self.t));
            x = y;
        }
        store(x, &shape)
    }
}

impl<T: Field> LinearOperator for Power<'_, T> {
    fn shape(&self) -> (usize, usize) {
        self.a.shape()
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
    fn matmul(&self, x: &Array) -> Result<Array> {
        self.product(x, false)
    }
    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        self.product(x, true)
    }
}

/// Norms up to which `m` terms of the Taylor series are accurate to double precision.
const THETA: [(usize, f64); 35] = [
    (1, 2.29e-16),
    (2, 2.58e-8),
    (3, 1.39e-5),
    (4, 3.40e-4),
    (5, 2.40e-3),
    (6, 9.07e-3),
    (7, 2.38e-2),
    (8, 5.00e-2),
    (9, 8.96e-2),
    (10, 1.44e-1),
    (11, 2.14e-1),
    (12, 3.00e-1),
    (13, 4.00e-1),
    (14, 5.14e-1),
    (15, 6.41e-1),
    (16, 7.81e-1),
    (17, 9.31e-1),
    (18, 1.09),
    (19, 1.26),
    (20, 1.44),
    (21, 1.62),
    (22, 1.82),
    (23, 2.01),
    (24, 2.22),
    (25, 2.43),
    (26, 2.64),
    (27, 2.86),
    (28, 3.08),
    (29, 3.31),
    (30, 3.54),
    (35, 4.7),
    (40, 6.0),
    (45, 7.2),
    (50, 8.5),
    (55, 9.9),
];
const M_MAX: usize = 55;
/// The columns of the norm estimates.
const ELL: usize = 2;
const TOL: f64 = f64::EPSILON / 2.0;

/// The largest `p` with `p (p - 1) <= M_MAX + 1`.
const P_MAX: usize = 8;

/// The degree `m` of the Taylor polynomials and the number `s` of steps, code fragment 3.1,
/// for the operator `t (A - mu I)` of 1-norm `norm` and `n0` columns.
fn parameters(
    norm: f64,
    n0: usize,
    d: &mut dyn FnMut(usize) -> Result<f64>,
) -> Result<(usize, usize)> {
    if norm == 0.0 {
        return Ok((0, 1));
    }
    let mut best: Option<(usize, usize)> = None;
    let mut consider = |m: usize, s: usize| {
        if best.is_none_or(|(bm, bs)| (m as u128 * s as u128) < (bm as u128 * bs as u128)) {
            best = Some((m, s));
        }
    };
    let theta = |m: usize| THETA.iter().find(|x| x.0 == m).map(|x| x.1);
    // Condition (3.13): the norm itself is good enough.
    let bound = 2.0 * (ELL * P_MAX * (P_MAX + 3)) as f64 * THETA[THETA.len() - 1].1;
    if norm <= bound / (n0 * M_MAX) as f64 {
        for (m, theta) in THETA {
            consider(m, (norm / theta).ceil() as usize);
        }
    } else {
        // Equation (3.11).
        for p in 2..=P_MAX {
            let alpha = d(p)?.max(d(p + 1)?);
            for m in p * (p - 1) - 1..=M_MAX {
                if let Some(theta) = theta(m) {
                    consider(m, (alpha / theta).ceil() as usize);
                }
            }
        }
    }
    let (m, s) = best.expect("some degree");
    Ok((m, s.max(1)))
}

/// `e^{t A} B` for the columns of `B`, and the parameters for any `t`.
struct Action<'a, T> {
    a: &'a dyn LinearOperator,
    mu: T,
    shape: Vec<usize>,
    n0: usize,
    /// The 1-norm of `A - mu I`.
    norm: f64,
    /// `norm((A - mu I)^p, 1)^(1/p)` for the powers that were asked for.
    d: [f64; 10],
    signs: Signs<'a>,
}

impl<T: Field> Action<'_, T> {
    fn parameters(&mut self, t: f64) -> Result<(usize, usize)> {
        let t = t.abs();
        let (a, mu, n0, signs, d) = (self.a, self.mu, self.n0, &mut self.signs, &mut self.d);
        parameters(t * self.norm, n0, &mut |p| {
            if d[p] < 0.0 {
                let power = Power {
                    a,
                    mu,
                    t: 1.0,
                    p,
                    dtype: <T::Item as numers::dtype::Item>::DTYPE,
                };
                let found = onenormest_impl::<T>(&power, ELL, 5, &mut **signs)?;
                d[p] = found.estimate.powf(1.0 / p as f64);
            }
            Ok(t * d[p])
        })
    }

    /// `(A - mu I) B`.
    fn product(&self, b: &[T]) -> Result<Vec<T>> {
        let y = self.a.matmul(&store(b.to_vec(), &self.shape)?)?;
        let mut y = load::<T>(&y.ravel(numers::Order::C)?, &[b.len()])?;
        axpy(&mut y, -self.mu, b);
        Ok(y)
    }

    /// The infinity norm of a vector or matrix.
    fn norm(&self, b: &[T]) -> f64 {
        if self.shape.len() == 1 {
            return b.iter().map(|v| v.modulus()).fold(0.0, max);
        }
        b.chunks(self.n0.max(1))
            .map(|row| row.iter().map(|v| v.modulus()).sum())
            .fold(0.0, max)
    }

    /// `e^{h mu}`.
    fn factor(&self, h: f64) -> T {
        let size = (h * self.mu.re()).exp();
        let angle = h * self.mu.im();
        T::parts(size * angle.cos(), size * angle.sin())
    }

    /// Algorithm 3.2: `e^{t A} B`.
    fn simple(&mut self, b: &[T], t: f64, (m, s): (usize, usize)) -> Result<Vec<T>> {
        let mut b = b.to_vec();
        let mut f = b.clone();
        let eta = self.factor(t / s as f64);
        for _ in 0..s {
            let mut c1 = self.norm(&b);
            for j in 0..m {
                b = self.product(&b)?;
                scale(&mut b, real(t / (s * (j + 1)) as f64));
                let c2 = self.norm(&b);
                axpy(&mut f, T::one(), &b);
                if c1 + c2 <= TOL * self.norm(&f) {
                    break;
                }
                c1 = c2;
            }
            scale(&mut f, eta);
            b.clone_from(&f);
        }
        Ok(f)
    }

    /// `e^{k h A} Z` for `k = 1..=steps`, from one set of powers of `A` times `Z`.
    fn block(&mut self, z: &[T], h: f64, m: usize, steps: usize, out: &mut Vec<T>) -> Result<()> {
        let mut powers = vec![z.to_vec()];
        for k in 1..=steps {
            let mut f = z.to_vec();
            let mut c1 = self.norm(&f);
            for p in 1..=m {
                if p == powers.len() {
                    let mut next = self.product(&powers[p - 1])?;
                    scale(&mut next, real(h / p as f64));
                    powers.push(next);
                }
                let coefficient = (k as f64).powi(p as i32);
                axpy(&mut f, real(coefficient), &powers[p]);
                let c2 = coefficient * self.norm(&powers[p]);
                if c1 + c2 <= TOL * self.norm(&f) {
                    break;
                }
                c1 = c2;
            }
            scale(&mut f, self.factor(k as f64 * h));
            out.extend(f);
        }
        Ok(())
    }
}

/// The times at which [`expm_multiply`] gives the action: `samples` of them from `start`, `step`
/// apart.
#[derive(Clone, Copy, Debug)]
pub struct Times {
    /// The first time.
    pub start: f64,
    /// The distance between two.
    pub step: f64,
    /// Their number.
    pub samples: usize,
}

fn expm_impl<T: Field>(
    a: &dyn LinearOperator,
    b: &Array,
    times: Option<Times>,
    mu: Complex<f64>,
    signs: Signs<'_>,
) -> Result<Array> {
    let shape = b.shape().to_vec();
    let n = a.shape().0;
    let n0 = shape.get(1).copied().unwrap_or(1);
    let b = load::<T>(b, &shape)?;
    let norm = match a.norm1_shifted(mu)? {
        Some(norm) => norm,
        None => {
            let power = Power {
                a,
                mu: T::parts(mu.re, mu.im),
                t: 1.0,
                p: 1,
                dtype: <T::Item as numers::dtype::Item>::DTYPE,
            };
            onenormest_impl::<T>(&power, 2.min(n), 5, &mut *signs)?.estimate
        }
    };
    let mut action = Action {
        a,
        mu: T::parts(mu.re, mu.im),
        shape: shape.clone(),
        n0,
        norm,
        d: [-1.0; 10],
        signs,
    };
    let Some(Times {
        start,
        step: h,
        samples,
    }) = times
    else {
        let chosen = action.parameters(1.0)?;
        let f = action.simple(&b, 1.0, chosen)?;
        return store(f, &shape);
    };

    let q = samples - 1;
    let length = h * q as f64;
    let (m, s) = action.parameters(length)?;
    let size = b.len();
    let first = action.parameters(start)?;
    let mut x = action.simple(&b, start, first)?;
    x.reserve(q * size);
    if q <= s {
        let chosen = action.parameters(h)?;
        for k in 0..q {
            let next = action.simple(&x[k * size..], h, chosen)?;
            x.extend(next);
        }
    } else {
        // `s` blocks of `d` steps, and a shorter one.
        let d = q / s;
        let blocks = q / d;
        for i in 0..=blocks {
            let steps = if i < blocks { d } else { q - d * blocks };
            if steps > 0 {
                let z = x[i * d * size..(i * d + 1) * size].to_vec();
                action.block(&z, h, m, steps, &mut x)?;
            }
        }
    }
    let mut out = vec![samples];
    out.extend(&shape);
    store(x, &out)
}

/// The action `e^A B` of the exponential of a square operator on a vector or the columns of a
/// matrix `B`, or `e^{t A} B` for every time of `times`.
///
/// `trace` is that of `A`, which operators without elements have to be given. `signs` is for the
/// norm estimates.
pub fn expm_multiply(
    a: &dyn LinearOperator,
    b: &Array,
    times: Option<Times>,
    trace: Option<Complex<f64>>,
    signs: Signs<'_>,
) -> Result<Array> {
    let (m, n) = a.shape();
    if m != n {
        return Err(Error::Value("expected A to be like a square matrix".into()));
    }
    if !(1..=2).contains(&b.ndim()) || b.shape()[0] != n {
        return Err(Error::Value(format!(
            "shapes of matrices A ({m}, {n}) and B {:?} are incompatible",
            b.shape()
        )));
    }
    if times.is_some_and(|t| t.samples < 2) {
        return Err(Error::Value("at least two time points are required".into()));
    }
    let trace = match trace {
        Some(t) => t,
        None => a.trace()?.ok_or_else(|| {
            Error::Value("give the trace of an operator that has no elements".into())
        })?,
    };
    let mu = Complex {
        re: trace.re / n.max(1) as f64,
        im: trace.im / n.max(1) as f64,
    };
    let complex = if mu.im != 0.0 {
        DType::C128
    } else {
        DType::F64
    };
    let dtype = promote_types(dtype_of(a, b)?, complex)?;
    with_field!(dtype, T => expm_impl::<T>(a, b, times, mu, signs))
}
