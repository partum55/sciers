//! The Jacobian for the implicit methods.

use std::collections::BTreeMap;

use faer::{Mat, Par};
use numers::{Array, DType, Result};

use super::solver::{Counts, Jacobian, System, call};
use crate::field::{Field, load, owned, store, view};
use crate::integrate::{by, value};
use crate::linalg::factor::{Lu, Trans};
use crate::sparse::Compressed;
use crate::sparse::linalg::{LuOptions, SparseLu, Trans as SparseTrans};

const DIFF_REJECT: f64 = 2.0097183471152322e-14; // EPS^0.875
const DIFF_SMALL: f64 = 1.8189894035458565e-12; // EPS^0.75
const DIFF_BIG: f64 = 1.220703125e-4; // EPS^0.25
const MIN_FACTOR: f64 = 1e3 * f64::EPSILON;

/// Which entries of a sparse matrix there are: its compressed columns, with the rows of each in
/// order. The differences of `optimize::trf` use it too.
#[derive(Clone)]
pub(crate) struct Pattern {
    rows: usize,
    pub(crate) ptr: Vec<usize>,
    pub(crate) row: Vec<usize>,
}

impl Pattern {
    /// The pattern of `a`, and the compressed columns of `a` with its values.
    pub(crate) fn new(a: &Compressed) -> Result<(Pattern, Compressed)> {
        let (m, n) = a.shape();
        let columns = a.unblocked()?.transposed()?.sum_duplicates()?;
        let wide = |x: &Array| -> Result<Vec<usize>> {
            let x = x.astype(DType::I64)?;
            let x = x.to_vec::<i64>().expect("cast to this dtype");
            Ok(x.into_iter().map(|x| x as usize).collect())
        };
        let ptr = wide(columns.indptr())?;
        let mut row = wide(columns.indices())?;
        row.truncate(ptr[n]);
        Ok((Pattern { rows: m, ptr, row }, columns))
    }

    /// The pattern of a Jacobian of the equations, which has to be `n` by `n`.
    fn square(a: &Compressed, n: usize) -> Result<(Pattern, Compressed)> {
        if a.shape() != (n, n) {
            return Err(value(format!(
                "`jac` and `jac_sparsity` are expected to have shape ({n}, {n}), but one has {:?}.",
                a.shape()
            )));
        }
        Pattern::new(a)
    }

    pub(crate) fn column(&self, j: usize) -> &[usize] {
        &self.row[self.ptr[j]..self.ptr[j + 1]]
    }

    /// Puts each column into the first group in which no other has an entry in one of its rows,
    /// after Curtis, Powell and Reid. The differences for a whole group take one call.
    pub(crate) fn groups(&self) -> Vec<usize> {
        let n = self.ptr.len() - 1;
        let mut used: Vec<Vec<usize>> = vec![Vec::new(); self.rows];
        let mut taken = vec![usize::MAX; n];
        (0..n)
            .map(|j| {
                for &i in self.column(j) {
                    for &g in &used[i] {
                        taken[g] = j;
                    }
                }
                let g = (0..n).find(|&g| taken[g] != j).expect("fewer than n taken");
                for &i in self.column(j) {
                    used[i].push(g);
                }
                g
            })
            .collect()
    }
}

/// A Jacobian: dense, or the values of the entries of a pattern.
pub(super) enum Matrix<T: Field> {
    Dense(Mat<T>),
    Sparse(Pattern, Vec<T>),
}

/// The factors of a dense or a sparse matrix.
pub(super) enum Factors<T: Field> {
    Dense(Lu<T>),
    Sparse(SparseLu),
}

/// What the differences keep from one Jacobian to the next.
#[derive(Default)]
pub(super) struct Differencing {
    /// The length of each step as a part of `y`.
    factor: Vec<f64>,
    /// The pattern of a sparse Jacobian, and the group of each column.
    sparsity: Option<(Pattern, Vec<usize>)>,
}

/// The function at `y` moved by each set of steps `(j, h)` along the axes.
fn call_columns<T: Field>(
    system: &mut System<'_>,
    t: f64,
    y: &[T],
    moves: &[Vec<(usize, T)>],
) -> Result<Vec<Vec<T>>> {
    let (n, m) = (y.len(), moves.len());
    if !system.vectorized {
        let column = |moves: &Vec<(usize, T)>| {
            let mut y = y.to_vec();
            for &(j, h) in moves {
                y[j] += h;
            }
            call(system, t, &y)
        };
        return moves.iter().map(column).collect();
    }
    let mut points = Vec::with_capacity(n * m);
    for &y in y {
        points.extend(std::iter::repeat_n(y, m));
    }
    for (k, moves) in moves.iter().enumerate() {
        for &(j, h) in moves {
            points[j * m + k] += h;
        }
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
    /// Of the `rows` of a column, which are in order.
    fn new(f: &[T], f_new: &[T], rows: &[usize]) -> Self {
        let diff: Vec<T> = rows.iter().map(|&i| f_new[i] - f[i]).collect();
        // The row of the largest difference: the first one, also if all are 0 or not there.
        let mut at = 0;
        let mut largest = match rows.first() {
            Some(0) => diff[0].modulus(),
            _ => 0.0,
        };
        for (&i, d) in rows.iter().zip(&diff) {
            if d.modulus() > largest {
                (at, largest) = (i, d.modulus());
            }
        }
        Column {
            largest,
            scale: f[at].modulus().max(f_new[at].modulus()),
            diff,
        }
    }
}

/// The Jacobian from forward differences, its columns one after the other: all rows of each, or
/// those of the pattern. The factors are changed so that the next differences are neither too
/// small nor too large.
fn differences<T: Field>(
    system: &mut System<'_>,
    t: f64,
    y: &[T],
    f: &[T],
    threshold: &[f64],
    state: &mut Differencing,
) -> Result<Vec<T>> {
    let n = y.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let Differencing { factor, sparsity } = state;
    if factor.is_empty() {
        *factor = vec![f64::EPSILON.sqrt(); n];
    }
    let every: Vec<usize> = (0..n).collect();
    let rows = |j: usize| sparsity.as_ref().map_or(&every[..], |(p, _)| p.column(j));
    let group = |j: usize| sparsity.as_ref().map_or(j, |(_, groups)| groups[j]);
    let scale: Vec<f64> = (0..n)
        .map(|j| {
            threshold[j]
                .max(y[j].modulus())
                .copysign(if f[j].re() >= 0.0 { 1.0 } else { -1.0 })
        })
        .collect();
    // The step that the numbers around y have room for.
    let step = |j: usize, factor: f64| y[j] + T::parts(factor * scale[j], 0.0) - y[j];
    let mut h = Vec::with_capacity(n);
    for (j, factor) in factor.iter_mut().enumerate() {
        let mut one = step(j, *factor);
        while one == T::zero() {
            if scale[j] == 0.0 {
                return Err(value(
                    "`atol` must be positive where `y` is 0, to find the Jacobian from differences.",
                ));
            }
            *factor *= 10.0;
            one = step(j, *factor);
        }
        h.push(one);
    }
    let count = (0..n).map(group).max().expect("n > 0") + 1;
    let mut moves = vec![Vec::new(); count];
    for (j, &h) in h.iter().enumerate() {
        moves[group(j)].push((j, h));
    }
    let f_new = call_columns(system, t, y, &moves)?;
    let mut columns: Vec<Column<T>> = (0..n)
        .map(|j| Column::new(f, &f_new[group(j)], rows(j)))
        .collect();

    // Another try with a longer step where rounding hides the difference.
    let hidden = |&j: &usize| columns[j].largest < DIFF_REJECT * columns[j].scale;
    let again: Vec<usize> = (0..n).filter(hidden).collect();
    if !again.is_empty() {
        let mut longer = BTreeMap::<usize, Vec<(usize, T)>>::new();
        for &j in &again {
            let one = (j, step(j, 10.0 * factor[j]));
            longer.entry(group(j)).or_default().push(one);
        }
        let (groups, moves): (Vec<usize>, Vec<_>) = longer.into_iter().unzip();
        let f_new = call_columns(system, t, y, &moves)?;
        for j in again {
            let at = groups.binary_search(&group(j)).expect("it was moved");
            let new = Column::new(f, &f_new[at], rows(j));
            if columns[j].largest * new.scale < new.largest * columns[j].scale {
                h[j] = step(j, 10.0 * factor[j]);
                factor[j] *= 10.0;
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
    let columns = columns.into_iter().zip(h);
    Ok(columns
        .flat_map(|(c, h)| c.diff.into_iter().map(move |d| d.over(h)))
        .collect())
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

/// A sparse matrix that was given.
fn sparse<T: Field>(a: &Compressed, n: usize) -> Result<Matrix<T>> {
    let (pattern, columns) = Pattern::square(a, n)?;
    let values = load::<T>(columns.data(), columns.data().shape())?;
    Ok(Matrix::Sparse(pattern, values))
}

/// Finds the Jacobian. With `f` as nothing, differences find the function at `y` themselves.
#[allow(clippy::too_many_arguments)]
pub(super) fn jacobian<T: Field>(
    system: &mut System<'_>,
    counts: &mut Counts,
    t: f64,
    y: &[T],
    f: Option<&[T]>,
    atol: &[f64],
    state: &mut Differencing,
) -> Result<Matrix<T>> {
    let n = y.len();
    match &mut system.jac {
        Jacobian::Constant(j) => square(j, n).map(Matrix::Dense),
        Jacobian::SparseConstant(j) => sparse(j, n),
        Jacobian::Function(jac) => {
            counts.njev += 1;
            square(&jac(t, &store(y.to_vec(), &[n])?)?, n).map(Matrix::Dense)
        }
        Jacobian::SparseFunction(jac) => {
            counts.njev += 1;
            sparse(&jac(t, &store(y.to_vec(), &[n])?)?, n)
        }
        Jacobian::BandFunction(..) | Jacobian::BandDifferences(_) => Err(value(
            "a Jacobian with a band is only for the solvers Lsoda and Vode.",
        )),
        Jacobian::Differences | Jacobian::SparseDifferences(_) => {
            counts.njev += 1;
            if state.sparsity.is_none()
                && let Jacobian::SparseDifferences(structure) = system.jac
            {
                let pattern = Pattern::square(structure, n)?.0;
                let groups = pattern.groups();
                state.sparsity = Some((pattern, groups));
            }
            let values = match f {
                Some(f) => differences(system, t, y, f, atol, state)?,
                None => {
                    let f = call(system, t, y)?;
                    differences(system, t, y, &f, atol, state)?
                }
            };
            Ok(match &state.sparsity {
                Some((pattern, _)) => Matrix::Sparse(pattern.clone(), values),
                None => Matrix::Dense(Mat::from_fn(n, n, |i, j| values[j * n + i])),
            })
        }
    }
}

/// Solves with the factors of a matrix.
pub(super) fn solve<T: Field>(lu: &Factors<T>, b: Vec<T>) -> Result<Vec<T>> {
    let n = b.len();
    match lu {
        Factors::Dense(lu) => {
            let mut x = Mat::from_fn(n, 1, |i, _| b[i]);
            lu.solve(Trans::No, x.as_mut(), Par::Seq);
            Ok((0..n).map(|i| x[(i, 0)]).collect())
        }
        Factors::Sparse(lu) => {
            let x = lu.solve(&store(b, &[n])?, SparseTrans::No)?;
            load(&x, &[n])
        }
    }
}

/// The factors of `a * I + b * J`. A sparse matrix that is singular is an error.
pub(super) fn factors<T: Field, J: Field>(
    counts: &mut Counts,
    a: T,
    b: f64,
    j: &Matrix<J>,
) -> Result<Factors<T>> {
    counts.nlu += 1;
    let scaled = |x: J| by(T::parts(x.re(), x.im()), b);
    let (pattern, values) = match j {
        Matrix::Dense(j) => {
            let element = |i, k| {
                let x = scaled(j[(i, k)]);
                if i == k { a + x } else { x }
            };
            let m = Mat::from_fn(j.nrows(), j.ncols(), element);
            return Ok(Factors::Dense(Lu::new(m.as_ref(), Par::Seq)));
        }
        Matrix::Sparse(pattern, values) => (pattern, values),
    };
    // The compressed columns of the sum, which has the whole diagonal.
    let n = pattern.ptr.len() - 1;
    let (mut ptr, mut row, mut sum) = (vec![0_i64], Vec::new(), Vec::new());
    for k in 0..n {
        let mut diagonal = Some(a);
        for at in pattern.ptr[k]..pattern.ptr[k + 1] {
            let (i, mut x) = (pattern.row[at], scaled(values[at]));
            if i == k {
                x = diagonal.take().expect("once in a column") + x;
            } else if i > k
                && let Some(d) = diagonal.take()
            {
                row.push(k as i64);
                sum.push(d);
            }
            row.push(i as i64);
            sum.push(x);
        }
        if let Some(d) = diagonal {
            row.push(k as i64);
            sum.push(d);
        }
        ptr.push(row.len() as i64);
    }
    let nnz = row.len();
    let m = Compressed::new(
        n,
        n,
        &Array::from_vec(ptr, &[n + 1])?,
        &Array::from_vec(row, &[nnz])?,
        &store(sum, &[nnz])?,
    )?;
    Ok(Factors::Sparse(SparseLu::of_transpose(
        &m,
        &LuOptions::default(),
    )?))
}
