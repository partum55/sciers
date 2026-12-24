//! The linear sum assignment problem, by the shortest augmenting paths of D. F. Crouse, "On
//! implementing 2D rectangular assignment algorithms" (2016), as SciPy has it: see
//! `THIRD_PARTY.md`.

use numers::{Array, Result};

use super::vector::{elements, value};

/// The rows and columns (`int64`) of the assignment of each row of `cost` to a column of its own,
/// or of each column to a row where there are fewer columns, that has the least total cost, or the
/// greatest with `maximize`. The rows are in ascending order.
///
/// An entry of `inf` (`-inf` with `maximize`) is a pair that is not allowed.
///
/// ```
/// use sciers::{Array, optimize::linear_sum_assignment};
///
/// let cost = Array::from_vec(vec![4.0_f64, 1.0, 3.0, 2.0, 0.0, 5.0], &[2, 3])?;
/// let (rows, columns) = linear_sum_assignment(&cost, false)?;
/// assert_eq!(rows.to_vec::<i64>(), Some(vec![0, 1]));
/// assert_eq!(columns.to_vec::<i64>(), Some(vec![1, 0]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn linear_sum_assignment(cost: &Array, maximize: bool) -> Result<(Array, Array)> {
    let &[rows, columns] = cost.shape() else {
        return Err(value(format!(
            "expected a matrix (2-D array), got a {} array",
            cost.shape().len()
        )));
    };
    let given = elements(cost)?;
    let (rows_first, columns_first) = if rows <= columns {
        (rows, columns)
    } else {
        (columns, rows)
    };
    // The matrix to minimize, with no more rows than columns.
    let sign = if maximize { -1.0 } else { 1.0 };
    let mut c = Vec::with_capacity(given.len());
    if rows <= columns {
        c.extend(given.iter().map(|&x| sign * x));
    } else {
        for j in 0..columns {
            c.extend((0..rows).map(|i| sign * given[i * columns + j]));
        }
    }
    let column_of = if given.is_empty() {
        Vec::new()
    } else {
        if c.iter().any(|&x| x.is_nan() || x == f64::NEG_INFINITY) {
            return Err(value("matrix contains invalid numeric entries"));
        }
        shortest_paths(&c, rows_first, columns_first)
            .ok_or_else(|| value("cost matrix is infeasible"))?
    };
    let mut pairs: Vec<(i64, i64)> = column_of
        .iter()
        .enumerate()
        .map(|(i, &j)| (i as i64, j as i64))
        .collect();
    if rows > columns {
        for pair in &mut pairs {
            *pair = (pair.1, pair.0);
        }
        pairs.sort_unstable();
    }
    let n = pairs.len();
    let (a, b): (Vec<i64>, Vec<i64>) = pairs.into_iter().unzip();
    Ok((Array::from_vec(a, &[n])?, Array::from_vec(b, &[n])?))
}

/// The column of each of the `nr <= nc` rows of `cost`, or `None` if the infinities leave no
/// assignment.
fn shortest_paths(cost: &[f64], nr: usize, nc: usize) -> Option<Vec<usize>> {
    const NONE: usize = usize::MAX;
    // The potentials of rows and columns.
    let (mut u, mut v) = (vec![0.0; nr], vec![0.0; nc]);
    let (mut column_of, mut row_of) = (vec![NONE; nr], vec![NONE; nc]);
    let mut distance = vec![0.0; nc];
    let mut path = vec![NONE; nc];
    let (mut seen_rows, mut seen_columns) = (vec![false; nr], vec![false; nc]);
    let mut remaining = vec![0; nc];
    for current in 0..nr {
        // In reverse, so that a constant matrix gives the identity.
        for (at, column) in remaining.iter_mut().enumerate() {
            *column = nc - at - 1;
        }
        let mut left = nc;
        seen_rows.fill(false);
        seen_columns.fill(false);
        distance.fill(f64::INFINITY);
        let (mut i, mut least) = (current, 0.0);
        let sink = loop {
            seen_rows[i] = true;
            let (mut at, mut lowest) = (NONE, f64::INFINITY);
            let row = &cost[i * nc..][..nc];
            for (k, &j) in remaining[..left].iter().enumerate() {
                let reduced = least + row[j] - u[i] - v[j];
                if reduced < distance[j] {
                    path[j] = i;
                    distance[j] = reduced;
                }
                // Among equals, a column that ends the path.
                if distance[j] < lowest || (distance[j] == lowest && row_of[j] == NONE) {
                    lowest = distance[j];
                    at = k;
                }
            }
            least = lowest;
            if least == f64::INFINITY {
                return None;
            }
            let j = remaining[at];
            seen_columns[j] = true;
            left -= 1;
            remaining[at] = remaining[left];
            if row_of[j] == NONE {
                break j;
            }
            i = row_of[j];
        };
        u[current] += least;
        for i in 0..nr {
            if seen_rows[i] && i != current {
                u[i] += least - distance[column_of[i]];
            }
        }
        for j in 0..nc {
            if seen_columns[j] {
                v[j] -= least - distance[j];
            }
        }
        let mut j = sink;
        loop {
            let i = path[j];
            row_of[j] = i;
            std::mem::swap(&mut column_of[i], &mut j);
            if i == current {
                break;
            }
        }
    }
    Some(column_of)
}
