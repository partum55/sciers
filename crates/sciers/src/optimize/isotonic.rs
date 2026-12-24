//! Isotonic regression by pooling adjacent violators.

use numers::{Array, Result};

use super::vector::{array, elements, value};

/// What [`isotonic_regression`] returns.
#[derive(Clone, Debug)]
pub struct Isotonic {
    /// The fitted values, `float64`.
    pub x: Array,
    /// The sum of the weights of each block of equal values.
    pub weights: Array,
    /// Where each block starts, and the length at the end (`int64`).
    pub blocks: Array,
}

/// The values that never decrease (never increase, without `increasing`) and are closest to `y` in
/// the sum of squares weighed by `weights`, which are positive; 1 by default.
///
/// ```
/// use sciers::{Array, optimize::isotonic_regression};
///
/// let y = Array::from_vec(vec![1.0_f64, 3.0, 2.0, 4.0], &[4])?;
/// let fit = isotonic_regression(&y, None, true)?;
/// assert_eq!(fit.x.to_vec::<f64>(), Some(vec![1.0, 2.5, 2.5, 4.0]));
/// assert_eq!(fit.blocks.to_vec::<i64>(), Some(vec![0, 1, 3, 4]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn isotonic_regression(
    y: &Array,
    weights: Option<&Array>,
    increasing: bool,
) -> Result<Isotonic> {
    if y.shape().len() != 1 {
        return Err(value(format!(
            "array has incorrect number of dimensions: {}; expected 1",
            y.shape().len()
        )));
    }
    let mut x = elements(y)?;
    let n = x.len();
    let mut w = match weights {
        Some(w) if w.shape() != y.shape() => {
            return Err(value(
                "Input arrays y and w must have one dimension of equal length.",
            ));
        }
        Some(w) => elements(w)?,
        None => vec![1.0; n],
    };
    if w.iter().any(|&w| w <= 0.0) {
        return Err(value("Weights w must be strictly positive."));
    }
    if !increasing {
        x.reverse();
        w.reverse();
    }
    // The blocks so far: value, weight and end. A block that the next one does not rise above takes
    // it in.
    let mut pools: Vec<(f64, f64, usize)> = Vec::new();
    for (i, (&value, &weight)) in x.iter().zip(&w).enumerate() {
        let mut pool = (value, weight, i + 1);
        while let Some(&(value, weight, _)) = pools.last() {
            if value < pool.0 {
                break;
            }
            let total = weight + pool.1;
            pool = ((weight * value + pool.1 * pool.0) / total, total, pool.2);
            pools.pop();
        }
        pools.push(pool);
    }
    let mut start = 0;
    for &(value, _, end) in &pools {
        x[start..end].fill(value);
        start = end;
    }
    let mut sums: Vec<f64> = pools.iter().map(|p| p.1).collect();
    let mut ends: Vec<usize> = pools.iter().map(|p| p.2).collect();
    let mut blocks = Vec::with_capacity(pools.len() + 1);
    blocks.push(0);
    if increasing {
        blocks.extend(ends.iter().map(|&end| end as i64));
    } else {
        x.reverse();
        sums.reverse();
        ends.reverse();
        // The end of a block of the reversed data is where it starts in the given order.
        blocks.extend(ends.iter().skip(1).map(|&end| (n - end) as i64));
        if !pools.is_empty() {
            blocks.push(n as i64);
        }
    }
    let count = blocks.len();
    Ok(Isotonic {
        x: array(&x),
        weights: array(&sums),
        blocks: Array::from_vec(blocks, &[count])?,
    })
}
