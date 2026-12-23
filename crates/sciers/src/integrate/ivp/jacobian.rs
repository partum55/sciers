//! The Jacobian for the implicit methods.

use faer::{Mat, Par};
use numers::{Array, Result};

use super::solver::{Counts, Jacobian, System, call};
use crate::field::{Field, load, owned, store, view};
use crate::integrate::{by, value};
use crate::linalg::factor::{Lu, Trans};

const DIFF_REJECT: f64 = 2.0097183471152322e-14; // EPS^0.875
const DIFF_SMALL: f64 = 1.8189894035458565e-12; // EPS^0.75
const DIFF_BIG: f64 = 1.220703125e-4; // EPS^0.25
const MIN_FACTOR: f64 = 1e3 * f64::EPSILON;

/// The function at the columns `y + h[j] * e[j]`.
fn call_columns<T: Field>(
    system: &mut System<'_>,
    t: f64,
    y: &[T],
    moves: &[(usize, T)],
) -> Result<Vec<Vec<T>>> {
    let (n, m) = (y.len(), moves.len());
    if !system.vectorized {
        let column = |&(j, h): &(usize, T)| {
            let mut y = y.to_vec();
            y[j] += h;
            call(system, t, &y)
        };
        return moves.iter().map(column).collect();
    }
    let mut points = Vec::with_capacity(n * m);
    for (i, &y) in y.iter().enumerate() {
        points.extend(moves.iter().map(|&(j, h)| if i == j { y + h } else { y }));
    }
    let f = (system.fun)(t, &store(points, &[n, m])?)?;
    if f.shape() != [n, m] {
        return Err(value(format!(
            "A vectorized `fun` must return an array of the shape of `y`, ({n}, {m}), got {:?}.",
            f.shape()
        )));
    }
    let f = load::<T>(&f, &[n, m])?;
    Ok((0..m)
        .map(|j| (0..n).map(|i| f[i * m + j]).collect())
        .collect())
}

/// A column of differences, the largest magnitude in it, and that of the function there.
struct Column<T> {
    diff: Vec<T>,
    largest: f64,
    scale: f64,
}

impl<T: Field> Column<T> {
    fn new(f: &[T], f_new: &[T]) -> Self {
        let diff: Vec<T> = f_new.iter().zip(f).map(|(&a, &b)| a - b).collect();
        let mut at = 0;
        for (i, d) in diff.iter().enumerate() {
            if d.modulus() > diff[at].modulus() {
                at = i;
            }
        }
        Column {
            largest: diff[at].modulus(),
            scale: f[at].modulus().max(f_new[at].modulus()),
            diff,
        }
    }
}

/// The Jacobian from forward differences. `factor` has the length of each step as a part of `y`,
/// which is changed so that the next differences are neither too small nor too large.
pub(super) fn differences<T: Field>(
    system: &mut System<'_>,
    t: f64,
    y: &[T],
    f: &[T],
    threshold: &[f64],
    factor: &mut Vec<f64>,
) -> Result<Mat<T>> {
    let n = y.len();
    if n == 0 {
        return Ok(Mat::zeros(0, 0));
    }
    if factor.is_empty() {
        *factor = vec![f64::EPSILON.sqrt(); n];
    }
    let scale: Vec<f64> = (0..n)
        .map(|j| {
            threshold[j]
                .max(y[j].modulus())
                .copysign(if f[j].re() >= 0.0 { 1.0 } else { -1.0 })
        })
        .collect();
    // The step that the numbers around y have room for.
    let step = |j: usize, factor: f64| y[j] + T::parts(factor * scale[j], 0.0) - y[j];
    let mut moves = Vec::with_capacity(n);
    for (j, factor) in factor.iter_mut().enumerate() {
        let mut h = step(j, *factor);
        while h == T::zero() {
            if scale[j] == 0.0 {
                return Err(value(
                    "`atol` must be positive where `y` is 0, to find the Jacobian from differences.",
                ));
            }
            *factor *= 10.0;
            h = step(j, *factor);
        }
        moves.push((j, h));
    }
    let f_new = call_columns(system, t, y, &moves)?;
    let mut columns: Vec<Column<T>> = f_new.iter().map(|f_new| Column::new(f, f_new)).collect();

    // Another try with a longer step where rounding hides the difference.
    let hidden = |&j: &usize| columns[j].largest < DIFF_REJECT * columns[j].scale;
    let again: Vec<usize> = (0..n).filter(hidden).collect();
    if !again.is_empty() {
        let longer: Vec<(usize, T)> = again
            .iter()
            .map(|&j| (j, step(j, 10.0 * factor[j])))
            .collect();
        for (&(j, h), f_new) in longer.iter().zip(call_columns(system, t, y, &longer)?) {
            let new = Column::new(f, &f_new);
            if columns[j].largest * new.scale < new.largest * columns[j].scale {
                factor[j] *= 10.0;
                moves[j].1 = h;
                columns[j] = new;
            }
        }
    }
    for (factor, c) in factor.iter_mut().zip(&columns) {
        if c.largest < DIFF_SMALL * c.scale {
            *factor *= 10.0;
        }
        if c.largest > DIFF_BIG * c.scale {
            *factor *= 0.1;
        }
        *factor = factor.max(MIN_FACTOR);
    }
    Ok(Mat::from_fn(n, n, |i, j| {
        columns[j].diff[i].over(moves[j].1)
    }))
}

fn square<T: Field>(j: &Array, n: usize) -> Result<Mat<T>> {
    if j.shape() != [n, n] {
        return Err(value(format!(
            "`jac` is expected to have shape ({n}, {n}), but actually has {:?}.",
            j.shape()
        )));
    }
    Ok(owned(view(&load::<T>(j, &[n, n])?, n, n)))
}

/// Finds the Jacobian. `factor` is that of [`differences`]. With `f` as nothing, they find the
/// function at `y` themselves.
pub(super) fn jacobian<T: Field>(
    system: &mut System<'_>,
    counts: &mut Counts,
    t: f64,
    y: &[T],
    f: Option<&[T]>,
    atol: &[f64],
    factor: &mut Vec<f64>,
) -> Result<Mat<T>> {
    let n = y.len();
    match &mut system.jac {
        Jacobian::Constant(j) => square(j, n),
        Jacobian::Function(jac) => {
            counts.njev += 1;
            square(&jac(t, &store(y.to_vec(), &[n])?)?, n)
        }
        Jacobian::Differences => {
            counts.njev += 1;
            match f {
                Some(f) => differences(system, t, y, f, atol, factor),
                None => {
                    let f = call(system, t, y)?;
                    differences(system, t, y, &f, atol, factor)
                }
            }
        }
    }
}

/// Solves with the factors of a matrix.
pub(super) fn solve<T: Field>(lu: &Lu<T>, b: Vec<T>) -> Vec<T> {
    let mut x = Mat::from_fn(b.len(), 1, |i, _| b[i]);
    lu.solve(Trans::No, x.as_mut(), Par::Seq);
    (0..b.len()).map(|i| x[(i, 0)]).collect()
}

/// The factors of `a * I + b * J`.
pub(super) fn factors<T: Field, J: Field>(counts: &mut Counts, a: T, b: f64, j: &Mat<J>) -> Lu<T> {
    counts.nlu += 1;
    let element = |i, k| {
        let x: J = j[(i, k)];
        let x = by(T::parts(x.re(), x.im()), b);
        if i == k { a + x } else { x }
    };
    Lu::new(
        Mat::from_fn(j.nrows(), j.ncols(), element).as_ref(),
        Par::Seq,
    )
}
