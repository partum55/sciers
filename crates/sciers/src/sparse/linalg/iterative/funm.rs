//! `f(t A) b` by the restarted Krylov method, as SciPy's `_funm_multiply_krylov.py` (Nicolas
//! Guidotti and Stefan Guettel).

use faer::c64;
use numers::dtype::Item;
use numers::{Array, Complex, DType, Error, Result};

use super::{LinearOperator, apply, axpy, dot, dtype_of, nrm2, real, scale, vector, zeros};
use crate::field::{Field, load, store, with_field};

/// How [`funm_multiply_krylov`] works.
#[derive(Clone, Copy, Debug)]
pub struct FunmOptions {
    /// `A` is Hermitian, so the Lanczos process will do.
    pub hermitian: bool,
    /// The factor of `A`.
    pub t: Complex<f64>,
    /// Stop when the norm of an update is below `max(rtol * norm(b), atol)`.
    pub atol: f64,
    /// See `atol`.
    pub rtol: f64,
    /// Vectors between restarts; `min(20, n)` by default.
    pub restart_every_m: Option<usize>,
    /// The most cycles.
    pub max_restarts: usize,
}

impl Default for FunmOptions {
    fn default() -> Self {
        FunmOptions {
            hermitian: false,
            t: Complex { re: 1.0, im: 0.0 },
            atol: 0.0,
            rtol: 1e-6,
            restart_every_m: None,
            max_restarts: 20,
        }
    }
}

/// The basis, the columns of the Hessenberg matrix, and whether the space is invariant.
type Cycle<T> = (Vec<Vec<T>>, Vec<Vec<T>>, bool);

/// One cycle of the Arnoldi or Lanczos process from the unit vector `first`: the basis, and the
/// columns of the Hessenberg matrix.
fn cycle<T: Field>(
    a: &dyn LinearOperator,
    first: Vec<T>,
    m: usize,
    hermitian: bool,
) -> Result<Cycle<T>> {
    let tol = (2.0 * T::EPS).powi(2);
    let mut v = vec![first];
    let mut h: Vec<Vec<T>> = Vec::new();
    for k in 0..m {
        let mut w = apply(a, &v[k])?;
        let mut column = zeros::<T>(m + 1);
        let from = match hermitian {
            // The matrix is tridiagonal.
            true if k > 0 => {
                let beta = h[k - 1][k];
                column[k - 1] = beta;
                axpy(&mut w, -beta, &v[k - 1]);
                k
            }
            true => k,
            false => 0,
        };
        for i in from..=k {
            column[i] = dot(&v[i], &w);
            axpy(&mut w, -column[i], &v[i]);
        }
        let norm = nrm2(&w);
        column[k + 1] = real(norm);
        h.push(column);
        if norm < tol {
            return Ok((v, h, true));
        }
        scale(&mut w, real(1.0 / norm));
        v.push(w);
    }
    Ok((v, h, false))
}

/// Calls the function of [`funm_multiply_krylov`] with a small square matrix.
pub type Function<'a> = &'a mut dyn FnMut(&Array) -> Result<Array>;

fn funm_impl<T: Field>(
    f: Function<'_>,
    a: &dyn LinearOperator,
    b: &Array,
    o: FunmOptions,
) -> Result<Array> {
    let n = a.shape().0;
    let b = vector::<T>(b, n)?;
    let m = o.restart_every_m.unwrap_or(n.min(20));
    if m == 0 || o.max_restarts == 0 {
        return Err(Error::Value("the restarts must be positive".into()));
    }
    let bnorm = nrm2(&b);
    if bnorm == 0.0 {
        return store(b, &[n]);
    }
    let atol = o.atol.max(o.rtol * bnorm);
    let restarts = o.max_restarts.min(n / m + 1);
    let t = c64::new(o.t.re, o.t.im);

    // The columns of the whole Hessenberg matrix, and y, which `f` may make complex.
    let mut h: Vec<Vec<T>> = Vec::new();
    let mut y = vec![c64::ZERO; n];
    let mut complex = false;
    let mut first = b;
    scale(&mut first, real(1.0 / bnorm));
    for _ in 0..restarts {
        let begin = h.len();
        let (mut v, columns, invariant) = cycle(a, first, m, o.hermitian)?;
        let size = begin + columns.len();
        for column in columns {
            let mut whole = zeros::<T>(begin);
            whole.extend(column);
            h.push(whole);
        }
        // t H, for f.
        let element = |i: usize, j: usize| {
            let x = h[j].get(i).map_or((0.0, 0.0), |x| (x.re(), x.im()));
            t * c64::new(x.0, x.1)
        };
        let small: Vec<c64> = (0..size * size)
            .map(|k| element(k / size, k % size))
            .collect();
        let small = match T::Item::DTYPE.is_complex() || o.t.im != 0.0 {
            true => store(small, &[size, size])?,
            false => store(
                small.iter().map(|x| x.re).collect::<Vec<f64>>(),
                &[size, size],
            )?,
        };
        let value = f(&small)?;
        complex |= value.dtype().is_complex();
        let value = load::<c64>(&value, &[size, size])?;
        let mut norm = 0.0;
        for (j, basis) in v.iter().take(size - begin).enumerate() {
            let weight = value[(begin + j) * size] * bnorm;
            norm += weight.norm_sqr();
            for (y, &x) in y.iter_mut().zip(basis) {
                *y += weight * c64::new(x.re(), x.im());
            }
        }
        if invariant || norm.sqrt() <= atol {
            break;
        }
        first = v.swap_remove(m);
    }
    match complex || T::Item::DTYPE.is_complex() {
        // In the precision of the input.
        true => match T::Item::DTYPE {
            DType::F32 | DType::C64 => store(y, &[n])?.astype(DType::C64),
            _ => store(y, &[n]),
        },
        false => store(
            y.iter().map(|y| T::parts(y.re, 0.0)).collect::<Vec<T>>(),
            &[n],
        ),
    }
}

/// `f(t A) b` for a square operator, a vector `b` and a function `f` of small matrices.
pub fn funm_multiply_krylov(
    f: Function<'_>,
    a: &dyn LinearOperator,
    b: &Array,
    options: FunmOptions,
) -> Result<Array> {
    let (m, n) = a.shape();
    if m != n || b.ndim() != 1 || b.len() != n {
        return Err(Error::Value(format!(
            "shapes of A ({m}, {n}) and b {:?} are incompatible",
            b.shape()
        )));
    }
    with_field!(dtype_of(a, b)?, T => funm_impl::<T>(f, a, b, options))
}
