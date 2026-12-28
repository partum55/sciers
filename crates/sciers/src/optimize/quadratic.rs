//! The quadratic assignment problem: the Fast Approximate QAP algorithm of J. T. Vogelstein et al.
//! (2015), with the seeds of D. Fishkind et al. (2019), and 2-opt, as SciPy has them: see
//! `THIRD_PARTY.md`.

use faer::{Mat, MatRef};
use numers::{Array, Result};

use super::linear_sum_assignment;
use super::vector::{elements, value};
use crate::field::mul;

/// A permutation that the search has found.
pub struct QuadraticAssignment {
    /// The row of `b` that is matched to each row of `a` (`int64`).
    pub col_ind: Array,
    /// The sum of `a[i, j] * b[col_ind[i], col_ind[j]]`.
    pub fun: f64,
    /// Iterations of [`quadratic_assignment_faq`], or exchanges that
    /// [`quadratic_assignment_2opt`] tried.
    pub iterations: usize,
}

/// Where [`quadratic_assignment_faq`] starts: a doubly stochastic matrix for the rows that have no
/// seed.
pub enum FaqStart {
    /// All entries the same.
    Barycenter,
    /// This matrix.
    Given(Array),
    /// The mean of the barycenter and this matrix of numbers above 0, once its rows and columns
    /// are scaled to sum to 1.
    Random(Array),
}

/// Options of [`quadratic_assignment_faq`].
pub struct FaqOptions {
    /// Look for the largest objective, as in graph matching.
    pub maximize: bool,
    /// Seeds: pairs of a row of `a` and the row of `b` that it is matched to.
    pub partial_match: Vec<(usize, usize)>,
    pub start: FaqStart,
    /// The order in which the rows of `b` without a seed are taken, which decides between equals.
    pub order: Option<Vec<usize>>,
    pub max_iterations: usize,
    /// The search ends where a step moves by less than this, in the norm per row.
    pub tolerance: f64,
}

impl Default for FaqOptions {
    fn default() -> Self {
        FaqOptions {
            maximize: false,
            partial_match: Vec::new(),
            start: FaqStart::Barycenter,
            order: None,
            max_iterations: 30,
            tolerance: 0.03,
        }
    }
}

/// The entries of the two square matrices, and their size.
fn square(a: &Array, b: &Array) -> Result<(Vec<f64>, Vec<f64>, usize)> {
    let (&[n, m], &[p, q]) = (a.shape(), b.shape()) else {
        return Err(value("`A` and `B` must have exactly two dimensions"));
    };
    if n != m {
        return Err(value("`A` must be square"));
    }
    if p != q {
        return Err(value("`B` must be square"));
    }
    if n != p {
        return Err(value("`A` and `B` matrices must be of equal size"));
    }
    Ok((elements(a)?.to_vec(), elements(b)?.to_vec(), n))
}

fn score(a: &[f64], b: &[f64], perm: &[usize]) -> f64 {
    let n = perm.len();
    (0..n)
        .map(|i| {
            let row = &b[perm[i] * n..][..n];
            let ours = &a[i * n..][..n];
            ours.iter()
                .zip(perm)
                .map(|(&a, &j)| a * row[j])
                .sum::<f64>()
        })
        .sum()
}

fn result(
    a: &[f64],
    b: &[f64],
    perm: Vec<usize>,
    iterations: usize,
) -> Result<QuadraticAssignment> {
    let fun = score(a, b, &perm);
    let n = perm.len();
    let col_ind: Vec<i64> = perm.into_iter().map(|j| j as i64).collect();
    Ok(QuadraticAssignment {
        col_ind: Array::from_vec(col_ind, &[n])?,
        fun,
        iterations,
    })
}

/// The columns of the assignment of the rows of the square `cost` with the largest or least total.
fn assignment(cost: &Mat<f64>, maximize: bool) -> Result<Vec<usize>> {
    let n = cost.nrows();
    let data: Vec<f64> = (0..n * n).map(|k| cost[(k / n, k % n)]).collect();
    let (_, columns) = linear_sum_assignment(&Array::from_vec(data, &[n, n])?, maximize)?;
    Ok(elements_of(&columns))
}

fn elements_of(a: &Array) -> Vec<usize> {
    a.to_vec::<i64>()
        .unwrap_or_default()
        .into_iter()
        .map(|j| j as usize)
        .collect()
}

/// The sum of `f(i, j)` over a `rows` by `columns` matrix.
fn total(rows: usize, columns: usize, f: impl Fn(usize, usize) -> f64) -> f64 {
    (0..rows)
        .map(|i| (0..columns).map(|j| f(i, j)).sum::<f64>())
        .sum()
}

/// Scales the rows and columns in turn until all their sums are near 1 (Sinkhorn and Knopp).
fn doubly_stochastic(p: MatRef<'_, f64>) -> Mat<f64> {
    let n = p.nrows();
    let row_sums = |m: MatRef<'_, f64>, i: usize| (0..n).map(|j| m[(i, j)]).sum::<f64>();
    let column_sums = |m: MatRef<'_, f64>, j: usize| (0..n).map(|i| m[(i, j)]).sum::<f64>();
    let mut c: Vec<f64> = (0..n).map(|j| 1.0 / column_sums(p, j)).collect();
    let mut r: Vec<f64> = (0..n)
        .map(|i| 1.0 / (0..n).map(|j| p[(i, j)] * c[j]).sum::<f64>())
        .collect();
    let mut scaled = p.to_owned();
    for _ in 0..1000 {
        let near = (0..n).all(|k| {
            (row_sums(scaled.as_ref(), k) - 1.0).abs() < 1e-3
                && (column_sums(scaled.as_ref(), k) - 1.0).abs() < 1e-3
        });
        if near {
            break;
        }
        c = (0..n)
            .map(|j| 1.0 / (0..n).map(|i| r[i] * p[(i, j)]).sum::<f64>())
            .collect();
        r = (0..n)
            .map(|i| 1.0 / (0..n).map(|j| p[(i, j)] * c[j]).sum::<f64>())
            .collect();
        scaled = Mat::from_fn(n, n, |i, j| r[i] * p[(i, j)] * c[j]);
    }
    scaled
}

/// An approximate solution of `min sum a[i, j] * b[p[i], p[j]]` over permutations `p`, or of the
/// largest sum, by Frank-Wolfe steps over the doubly stochastic matrices.
///
/// ```
/// use sciers::{Array, optimize::{FaqOptions, quadratic_assignment_faq}};
///
/// let a = Array::from_vec(vec![0.0_f64, 3.0, 3.0, 0.0], &[2, 2])?;
/// let b = Array::from_vec(vec![0.0_f64, 2.0, 2.0, 0.0], &[2, 2])?;
/// let found = quadratic_assignment_faq(&a, &b, &FaqOptions::default())?;
/// assert_eq!(found.fun, 12.0);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn quadratic_assignment_faq(
    a: &Array,
    b: &Array,
    options: &FaqOptions,
) -> Result<QuadraticAssignment> {
    let (a, b, n) = square(a, b)?;
    let seeds = options.partial_match.len();
    let (mut seeded_a, mut seeded_b) = (vec![false; n], vec![false; n]);
    for &(i, j) in &options.partial_match {
        if i >= n || j >= n {
            return Err(value(
                "`partial_match` entries must be less than number of nodes",
            ));
        }
        if seeded_a[i] || seeded_b[j] {
            return Err(value("`partial_match` column entries must be unique"));
        }
        (seeded_a[i], seeded_b[j]) = (true, true);
    }
    if options.max_iterations == 0 {
        return Err(value("'maxiter' must be a positive integer"));
    }
    if options.tolerance.is_nan() || options.tolerance <= 0.0 {
        return Err(value("'tol' must be a positive float"));
    }
    let free = n - seeds;
    if n == 0 || free == 0 {
        // As SciPy, which gives the columns of the seeds in the order given.
        let perm = options.partial_match.iter().map(|&(_, j)| j).collect();
        return result(&a, &b, perm, 0);
    }
    let barycenter = 1.0 / free as f64;
    let matrix = |start: &Array| -> Result<Mat<f64>> {
        if start.shape() != [free, free] {
            return Err(value("`P0` matrix must have shape m' x m', where m'=n-m"));
        }
        let data = elements(start)?;
        Ok(Mat::from_fn(free, free, |i, j| data[i * free + j]))
    };
    let mut p = match &options.start {
        FaqStart::Barycenter => Mat::from_fn(free, free, |_, _| barycenter),
        FaqStart::Given(start) => {
            let p = matrix(start)?;
            // The tolerances of numpy's `allclose`.
            let one = |s: f64| (s - 1.0).abs() <= 1e-5 + 1e-8;
            let stochastic = (0..free).all(|k| {
                one((0..free).map(|j| p[(k, j)]).sum()) && one((0..free).map(|i| p[(i, k)]).sum())
            }) && total(free, free, |i, j| f64::from(p[(i, j)] < 0.0)) == 0.0;
            if !stochastic {
                return Err(value("`P0` matrix must be doubly stochastic"));
            }
            p
        }
        FaqStart::Random(k) => {
            let k = doubly_stochastic(matrix(k)?.as_ref());
            Mat::from_fn(free, free, |i, j| (barycenter + k[(i, j)]) / 2.0)
        }
    };

    let order_b = match &options.order {
        Some(order) => order.clone(),
        None => (0..n).filter(|&j| !seeded_b[j]).collect(),
    };
    let mut taken = seeded_b.clone();
    let complete = order_b.len() == free
        && order_b
            .iter()
            .all(|&j| j < n && !std::mem::replace(&mut taken[j], true));
    if !complete {
        return Err(value("the order must list the rows of `B` without a seed"));
    }
    // The seeds first.
    let perm_a: Vec<usize> = options
        .partial_match
        .iter()
        .map(|&(i, _)| i)
        .chain((0..n).filter(|&i| !seeded_a[i]))
        .collect();
    let perm_b: Vec<usize> = options
        .partial_match
        .iter()
        .map(|&(_, j)| j)
        .chain(order_b)
        .collect();
    let part = |m: &[f64], perm: &[usize], rows: (usize, usize), columns: (usize, usize)| {
        Mat::from_fn(rows.1, columns.1, |i, j| {
            m[perm[rows.0 + i] * n + perm[columns.0 + j]]
        })
    };
    let (seeded, unseeded) = ((0, seeds), (seeds, free));
    let (a12, a21) = (
        part(&a, &perm_a, seeded, unseeded),
        part(&a, &perm_a, unseeded, seeded),
    );
    let (b12, b21) = (
        part(&b, &perm_b, seeded, unseeded),
        part(&b, &perm_b, unseeded, seeded),
    );
    let a22 = part(&a, &perm_a, unseeded, unseeded);
    let b22 = part(&b, &perm_b, unseeded, unseeded);
    let constant = mul(a21.as_ref(), b21.transpose()) + mul(a12.transpose(), b12.as_ref());
    let sign = if options.maximize { -1.0 } else { 1.0 };
    let mut iterations = 0;
    while iterations < options.max_iterations {
        iterations += 1;
        // The gradient, and the permutation that it points to.
        let left = mul(mul(a22.as_ref(), p.as_ref()).as_ref(), b22.transpose());
        let right = mul(mul(a22.transpose(), p.as_ref()).as_ref(), b22.as_ref());
        let gradient = &constant + left + right;
        let cols = assignment(&gradient, options.maximize)?;
        let mut q = Mat::<f64>::zeros(free, free);
        for (i, &j) in cols.iter().enumerate() {
            q[(i, j)] = 1.0;
        }
        // The objective on the line from q to p is a x^2 + b x + c.
        let r = &p - &q;
        let ra21 = mul(r.transpose(), a21.as_ref());
        let ra12 = mul(r.transpose(), a12.transpose());
        let ar22 = mul(a22.transpose(), r.as_ref());
        let br22 = mul(b22.as_ref(), r.transpose());
        let linear = total(free, seeds, |i, j| ra21[(i, j)] * b21[(i, j)])
            + total(free, seeds, |i, j| ra12[(i, j)] * b12[(j, i)])
            + total(free, free, |i, j| ar22[(i, j)] * b22[(j, cols[i])])
            + total(free, free, |i, j| a22[(i, j)] * br22[(cols[i], j)]);
        let square = total(free, free, |i, j| ar22[(j, i)] * br22[(i, j)]);
        let vertex = -linear / (2.0 * square);
        let alpha = if square * sign > 0.0 && (0.0..=1.0).contains(&vertex) {
            vertex
        } else if (linear + square) * sign < 0.0 {
            1.0
        } else {
            0.0
        };
        let next = Mat::from_fn(free, free, |i, j| {
            alpha * p[(i, j)] + (1.0 - alpha) * q[(i, j)]
        });
        let moved = total(free, free, |i, j| (p[(i, j)] - next[(i, j)]).powi(2));
        p = next;
        if (moved / free as f64).sqrt() < options.tolerance {
            break;
        }
    }
    let cols = assignment(&p, true)?;
    let mut perm = vec![0; n];
    for (k, &i) in perm_a.iter().enumerate() {
        perm[i] = perm_b[if k < seeds {
            k
        } else {
            seeds + cols[k - seeds]
        }];
    }
    result(&a, &b, perm, iterations)
}

/// Improves the permutation `start` by exchanging two of its entries as long as that makes
/// `sum a[i, j] * b[p[i], p[j]]` smaller, or larger with `maximize`. The entries where `fixed` is
/// true stay.
pub fn quadratic_assignment_2opt(
    a: &Array,
    b: &Array,
    start: &[usize],
    fixed: &[bool],
    maximize: bool,
) -> Result<QuadraticAssignment> {
    let (a, b, n) = square(a, b)?;
    let mut seen = vec![false; n];
    if start.len() != n
        || fixed.len() != n
        || !start
            .iter()
            .all(|&j| j < n && !std::mem::replace(&mut seen[j], true))
    {
        return Err(value("the start must be a permutation of the rows"));
    }
    let mut perm = start.to_vec();
    let free: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();
    let sign = if maximize { -1.0 } else { 1.0 };
    let mut best = score(&a, &b, &perm);
    // How much the sum changes if entries `i` and `j` are exchanged.
    let change = |perm: &[usize], i: usize, j: usize| {
        let (pi, pj) = (perm[i], perm[j]);
        let b = |i: usize, j: usize| b[i * n + j];
        let a = |i: usize, j: usize| a[i * n + j];
        let mut sum = a(i, i) * (b(pj, pj) - b(pi, pi))
            + a(j, j) * (b(pi, pi) - b(pj, pj))
            + a(i, j) * (b(pj, pi) - b(pi, pj))
            + a(j, i) * (b(pi, pj) - b(pj, pi));
        for (k, &pk) in perm.iter().enumerate() {
            if k != i && k != j {
                sum += (a(i, k) - a(j, k)) * (b(pj, pk) - b(pi, pk))
                    + (a(k, i) - a(k, j)) * (b(pk, pj) - b(pk, pi));
            }
        }
        sum
    };
    let mut iterations = 0;
    'search: loop {
        for (at, &i) in free.iter().enumerate() {
            for &j in &free[at..] {
                iterations += 1;
                if i == j || sign * change(&perm, i, j) >= 0.0 {
                    continue;
                }
                // The whole sum decides, so that rounding cannot lead around in a circle.
                perm.swap(i, j);
                let now = score(&a, &b, &perm);
                if sign * now < sign * best {
                    best = now;
                    continue 'search;
                }
                perm.swap(i, j);
            }
        }
        break;
    }
    result(&a, &b, perm, iterations)
}
