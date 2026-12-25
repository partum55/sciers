//! `scipy.optimize.newton` for many roots at once, and `fixed_point`: element by element, for
//! real and complex numbers.

use numers::print::{PrintOptions, array_str};
use numers::{Array, DType, Result, broadcast_many, promote_types};

use super::VectorFn;
use super::vector::value;
use crate::field::{Field, load, store};

/// What [`newton_array`] found.
#[derive(Clone, Debug)]
pub struct ArrayRoots {
    /// The roots, in the shape of `x0`.
    pub x: Array,
    /// Where the steps did not get below the tolerance.
    pub failed: Vec<bool>,
    /// Where they did not because the derivative, or the difference of two values, was 0.
    pub zero_derivative: Vec<bool>,
    /// Where that happened to the secant method with two points apart, the root of the sum of the
    /// squares of their differences.
    pub spread: Option<f64>,
}

/// The work dtype of these arrays: double precision, complex if one of them is.
fn work(arrays: &[&Array]) -> Result<DType> {
    let mut kind = DType::F64;
    for a in arrays {
        if a.dtype().is_complex() {
            kind = promote_types(kind, DType::C128)?;
        }
    }
    Ok(kind)
}

/// The elements of `a`, spread over `shape`.
fn elements<T: Field>(a: &Array, shape: &[usize]) -> Result<Vec<T>> {
    load(&a.broadcast_to(shape)?, shape)
}

/// Roots of `fun`, taken element by element, near `x0`: Newton's method with `derivative`,
/// Halley's with `second` too, the secant method without them.
pub fn newton_array(
    fun: VectorFn<'_>,
    derivative: Option<VectorFn<'_>>,
    second: Option<VectorFn<'_>>,
    x0: &Array,
    tol: f64,
    maxiter: usize,
) -> Result<ArrayRoots> {
    let first = fun(x0)?;
    let kind = work(&[x0, &first])?;
    match kind.is_complex() {
        true => newton_in::<faer::c64>(fun, first, derivative, second, x0, tol, maxiter),
        false => newton_in::<f64>(fun, first, derivative, second, x0, tol, maxiter),
    }
}

fn newton_in<T: Field>(
    fun: VectorFn<'_>,
    first: Array,
    mut derivative: Option<VectorFn<'_>>,
    mut second: Option<VectorFn<'_>>,
    x0: &Array,
    tol: f64,
    maxiter: usize,
) -> Result<ArrayRoots> {
    let shape = x0.shape().to_vec();
    let mut p = elements::<T>(x0, &shape)?;
    let n = p.len();
    let mut failed = vec![true; n];
    let mut moving = vec![true; n];
    let mut before = Vec::new();
    let zero = |v: &T| v.modulus() == 0.0;
    // A NaN step is not a converged one.
    let small = |dp: T| dp.modulus() < tol;
    let nan = |v: T| v.modulus().is_nan();
    // Nothing is left to do for entries that are NaN.
    let lost = |failed: &[bool], p: &[T]| {
        failed.iter().any(|&f| f) && failed.iter().zip(p).all(|(&f, &p)| !f || nan(p))
    };
    let mut first = Some(first);
    if let Some(derivative) = &mut derivative {
        for _ in 0..maxiter {
            let x = store(p.clone(), &shape)?;
            let y = match first.take() {
                Some(y) => y,
                None => fun(&x)?,
            };
            let y = elements::<T>(&y, &shape)?;
            if y.iter().all(zero) {
                failed.fill(false);
                break;
            }
            let d = elements::<T>(&derivative(&x)?, &shape)?;
            moving = d.iter().map(|d| !zero(d)).collect();
            if !moving.iter().any(|&m| m) {
                break;
            }
            let d2 = match &mut second {
                Some(second) => Some(elements::<T>(&second(&x)?, &shape)?),
                None => None,
            };
            for i in (0..n).filter(|&i| moving[i]) {
                let mut dp = y[i].over(d[i]);
                if let Some(d2) = &d2 {
                    let half = T::parts(0.5, 0.0);
                    dp = dp.over(T::one() + -(half * dp * d2[i]).over(d[i]));
                }
                p[i] -= dp;
                failed[i] = !small(dp);
            }
            if !(0..n).any(|i| moving[i] && failed[i]) || lost(&failed, &p) {
                break;
            }
        }
    } else {
        const STEP: f64 = 6.838_518_162_206_66e-6; // eps^0.33
        let grow = T::parts(1.0 + STEP, 0.0);
        let mut p1: Vec<T> = p
            .iter()
            .map(|&p| {
                let up = Field::re(p) > 0.0 || (Field::re(p) == 0.0 && Field::im(p) >= 0.0);
                p * grow + T::parts(if up { STEP } else { -STEP }, 0.0)
            })
            .collect();
        let mut q0 = elements::<T>(&first.take().expect("not used yet"), &shape)?;
        let mut q1 = elements::<T>(&fun(&store(p1.clone(), &shape)?)?, &shape)?;
        let mut active = vec![true; n];
        for _ in 0..maxiter {
            moving = (0..n).map(|i| q1[i] != q0[i]).collect();
            let half = T::parts(0.5, 0.0);
            if !moving.iter().any(|&m| m) {
                p = p1.iter().zip(&p).map(|(&a, &b)| (a + b) * half).collect();
                break;
            }
            let mut next = p.clone();
            for i in 0..n {
                if moving[i] {
                    let dp = (q1[i] * (p1[i] + -p[i])).over(q1[i] + -q0[i]);
                    next[i] = p1[i] + -dp;
                    failed[i] = !small(dp);
                } else if active[i] {
                    next[i] = (p1[i] + p[i]) * half;
                }
                active[i] &= moving[i];
            }
            p = next;
            if !(0..n).any(|i| moving[i] && failed[i]) || lost(&failed, &p) {
                break;
            }
            std::mem::swap(&mut p1, &mut p);
            q0 = std::mem::take(&mut q1);
            q1 = elements::<T>(&fun(&store(p1.clone(), &shape)?)?, &shape)?;
        }
        before = p1;
    }
    let zero_derivative: Vec<bool> = (0..n).map(|i| !moving[i] && failed[i]).collect();
    let apart: Vec<f64> = before
        .iter()
        .zip(&p)
        .zip(&zero_derivative)
        .filter(|&((a, b), &z)| z && a != b)
        .map(|((&a, &b), _)| (a + -b).modulus())
        .collect();
    let spread = (!apart.is_empty()).then(|| apart.iter().map(|d| d * d).sum::<f64>().sqrt());
    Ok(ArrayRoots {
        x: store(p, &shape)?,
        failed,
        zero_derivative,
        spread,
    })
}

/// A point that `fun` leaves where it is, from `x0`, element by element: by iteration, with
/// Aitken's acceleration (Steffensen's method) if `accelerate`.
pub fn fixed_point(
    fun: VectorFn<'_>,
    x0: &Array,
    xtol: f64,
    maxiter: usize,
    accelerate: bool,
) -> Result<Array> {
    let mut p0 = x0.astype(work(&[x0])?)?;
    for _ in 0..maxiter {
        let p1 = fun(&p0)?;
        let p2 = if accelerate { Some(fun(&p1)?) } else { None };
        let p2 = p2.as_ref().unwrap_or(&p1);
        let shape = broadcast_many(&[p0.shape(), p1.shape(), p2.shape()])?;
        let spread = [
            p0.broadcast_to(&shape)?,
            p1.broadcast_to(&shape)?,
            p2.broadcast_to(&shape)?,
        ];
        let kind = work(&[&spread[0], &spread[1], &spread[2]])?;
        let (next, close) = match kind.is_complex() {
            true => accelerated::<faer::c64>(&spread, xtol, accelerate)?,
            false => accelerated::<f64>(&spread, xtol, accelerate)?,
        };
        if close {
            return Ok(next);
        }
        p0 = next;
    }
    Err(numers::Error::Runtime(format!(
        "Failed to converge after {maxiter} iterations, value is {}",
        array_str(&p0, &PrintOptions::default())
    )))
}

/// The next point, and whether it is close enough to the one before.
fn accelerated<T: Field>(p: &[Array], xtol: f64, accelerate: bool) -> Result<(Array, bool)> {
    let shape = p[0].shape().to_vec();
    let [p0, p1, p2] = [0, 1, 2].map(|i| elements::<T>(&p[i], &shape));
    let (p0, p1, p2) = (p0?, p1?, p2?);
    if p0.is_empty() {
        return Err(value("fixed_point needs at least one value"));
    }
    let mut close = true;
    let next: Vec<T> = (0..p0.len())
        .map(|i| {
            let mut next = p1[i];
            if accelerate {
                let d = p2[i] + -(p1[i] + p1[i]) + p0[i];
                next = if d.modulus() != 0.0 {
                    let step = p1[i] + -p0[i];
                    p0[i] + -(step * step).over(d)
                } else {
                    p2[i]
                };
            }
            let error = if p0[i].modulus() != 0.0 {
                (next + -p0[i]).over(p0[i])
            } else {
                next
            };
            close &= error.modulus() < xtol;
            next
        })
        .collect();
    Ok((store(next, &shape)?, close))
}
