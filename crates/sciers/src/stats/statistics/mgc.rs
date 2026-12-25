//! Multiscale graph correlation: Vogelstein, Shen and others' measure of dependence between
//! two sets of distances among the same observations.

use crate::par::for_each;
use crate::special;

/// The distances among `n` observations, `n` by `n` in row order, ranked within each column and
/// centered by columns.
struct Centered {
    values: Vec<f64>,
    ranks: Vec<usize>,
    levels: usize,
}

fn centered(distances: &[f64], n: usize) -> Centered {
    let mut values = distances.to_vec();
    let mut ranks = vec![0; n * n];
    let mut levels = 1;
    let mut order: Vec<usize> = Vec::new();
    for column in 0..n {
        order.clear();
        order.extend(0..n);
        order.sort_by(|&a, &b| distances[a * n + column].total_cmp(&distances[b * n + column]));
        let (mut rank, mut last) = (0, distances[order[0] * n + column]);
        for &row in &order {
            let value = distances[row * n + column];
            if value != last {
                (rank, last) = (rank + 1, value);
            }
            ranks[row * n + column] = rank;
        }
        levels = levels.max(rank + 1);
        let sum: f64 = (0..n).map(|row| distances[row * n + column]).sum();
        let expected = sum / n as f64 * n as f64 / (n as f64 - 1.0);
        for row in 0..n {
            values[row * n + column] -= expected;
        }
        values[column * n + column] = 0.0;
    }
    Centered {
        values,
        ranks,
        levels,
    }
}

/// The covariances of `x` with `y` transposed among the neighbors up to each pair of ranks.
fn local_covariance(x: &Centered, y: &Centered, n: usize) -> Vec<f64> {
    let (nx, ny) = (x.levels, y.levels);
    let mut cov = vec![0.0; nx * ny];
    let (mut of_x, mut of_y) = (vec![0.0; nx], vec![0.0; ny]);
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (x.values[i * n + j], y.values[j * n + i]);
            let (k, l) = (x.ranks[i * n + j], y.ranks[j * n + i]);
            cov[k * ny + l] += a * b;
            of_x[k] += a;
            of_y[l] += b;
        }
    }
    for k in 1..nx {
        cov[k * ny] += cov[(k - 1) * ny];
    }
    for l in 1..ny {
        cov[l] += cov[l - 1];
    }
    for k in 1..nx {
        for l in 1..ny {
            let (here, up) = (k * ny, (k - 1) * ny);
            cov[here + l] += cov[here + l - 1] + cov[up + l] - cov[up + l - 1];
        }
    }
    for side in [&mut of_x, &mut of_y] {
        for i in 1..side.len() {
            side[i] += side[i - 1];
        }
    }
    let count = (n * n) as f64;
    for k in 0..nx {
        for l in 0..ny {
            cov[k * ny + l] -= of_x[k] * of_y[l] / count;
        }
    }
    cov
}

/// What [`graph_correlation`] finds.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphCorrelation {
    /// The statistic: the largest smoothed local correlation.
    pub statistic: f64,
    /// The local correlations, `rows` by `columns` in row order.
    pub map: Vec<f64>,
    /// The numbers of distinct ranks of the two sets of distances.
    pub rows: usize,
    /// See [`GraphCorrelation::rows`].
    pub columns: usize,
    /// The numbers of neighbors, `(k, l)`, of the scale of the statistic; `None` if a set of
    /// distances has one distinct rank only.
    pub scale: Option<(usize, usize)>,
}

/// The largest region of neighbors (by edges) where `set` holds, the first of the largest.
fn largest_region(set: &[bool], columns: usize) -> Vec<bool> {
    let mut seen = vec![false; set.len()];
    let (mut best, mut stack) = (Vec::new(), Vec::new());
    for start in 0..set.len() {
        if !set[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let mut region = Vec::new();
        while let Some(at) = stack.pop() {
            region.push(at);
            let column = at % columns;
            let near = [
                (column > 0).then(|| at - 1),
                (column + 1 < columns).then(|| at + 1),
                at.checked_sub(columns),
                (at + columns < set.len()).then_some(at + columns),
            ];
            for next in near.into_iter().flatten() {
                if set[next] && !seen[next] {
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
        if region.len() > best.len() {
            best = region;
        }
    }
    let mut out = vec![false; set.len()];
    for at in best {
        out[at] = true;
    }
    out
}

/// The multiscale graph correlation of the distances `x` and `y` among the same `n`
/// observations, both `n` by `n` in row order.
///
/// # Panics
///
/// If `x` or `y` do not hold `n * n` values, or `n` is less than 2.
#[must_use]
pub fn graph_correlation(x: &[f64], y: &[f64], n: usize) -> GraphCorrelation {
    assert!(n >= 2 && x.len() == n * n && y.len() == n * n);
    let (x, y) = (centered(x, n), centered(y, n));
    let (rows, columns) = (x.levels, y.levels);
    let mut map = local_covariance(&x, &y, n);
    // A matrix with its own transpose has its variances on the diagonal.
    let diagonal = |c: &Centered| -> Vec<f64> {
        let cov = local_covariance(c, c, n);
        (0..c.levels).map(|k| cov[k * c.levels + k]).collect()
    };
    let (var_x, var_y) = (diagonal(&x), diagonal(&y));
    for k in 0..rows {
        for l in 0..columns {
            let r = &mut map[k * columns + l];
            *r = if var_x[k] <= 0.0 || var_y[l] <= 0.0 {
                0.0
            } else {
                (*r / (var_x[k] * var_y[l]).sqrt()).min(1.0)
            };
        }
    }
    let last = map[rows * columns - 1];
    let mut out = GraphCorrelation {
        statistic: last,
        map,
        rows,
        columns,
        scale: (rows > 1 && columns > 1).then_some((rows, columns)),
    };
    if out.scale.is_none() {
        return out;
    }
    // The threshold of significance of a local correlation, from its beta approximation.
    let size = (n - 1) as f64;
    let shape = size * (size - 3.0) / 4.0 - 0.5;
    let quantile = special::betaincinv(shape, shape, 1.0 - 0.02 / size) * 2.0 - 1.0;
    let threshold = if last > quantile { last } else { quantile };
    let set: Vec<bool> = out.map.iter().map(|&v| v > threshold).collect();
    let region = largest_region(&set, columns);
    let held = region.iter().filter(|&&v| v).count();
    let needed = (0.02 * rows.max(columns) as f64).ceil() * rows.min(columns) as f64;
    if held == 0 || (held as f64) < needed {
        return out;
    }
    let best = region
        .iter()
        .zip(&out.map)
        .filter(|v| *v.0)
        .fold(f64::NEG_INFINITY, |m, v| m.max(*v.1));
    if best >= last {
        out.statistic = best;
        // The last of the places that reach it.
        if let Some(at) = (0..region.len())
            .rev()
            .find(|&i| region[i] && out.map[i] >= best)
        {
            out.scale = Some((at / columns + 1, at % columns + 1));
        }
    }
    out
}

/// The statistic of [`graph_correlation`] with the observations of `y` in each of the orders, of
/// `n` indices each, one after another.
///
/// # Panics
///
/// If the lengths do not fit `n`, or an index is `n` or more.
#[must_use]
pub fn graph_correlation_null(x: &[f64], y: &[f64], n: usize, orders: &[usize]) -> Vec<f64> {
    assert!(n >= 2 && x.len() == n * n && y.len() == n * n && orders.len().is_multiple_of(n));
    let mut out = vec![0.0; orders.len() / n];
    let work = out.len().saturating_mul(n * n * 8);
    let items: Vec<(&mut f64, &[usize])> = out.iter_mut().zip(orders.chunks_exact(n)).collect();
    for_each(items, work, |_, (out, order)| {
        let shuffled: Vec<f64> = order
            .iter()
            .flat_map(|&i| order.iter().map(move |&j| y[i * n + j]))
            .collect();
        *out = graph_correlation(x, &shuffled, n).statistic;
    });
    out
}
