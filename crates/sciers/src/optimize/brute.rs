//! The least value on a grid: SciPy's `brute` without its polishing.

use numers::Result;

use crate::optimize::vector::value;

/// The result of [`brute`].
#[derive(Clone, Debug)]
pub struct GridMinimum {
    /// The point of the grid with the least value.
    pub x: Vec<f64>,
    /// The value there; NaN only if the objective is NaN on the whole grid.
    pub fun: f64,
    /// The values on the grid, the last axis running fastest.
    pub values: Vec<f64>,
}

/// `f` at every point of the grid that the `axes` span, and the least of the values; NaN is never the least.
///
/// ```
/// use sciers::optimize::brute;
///
/// let axis: Vec<f64> = (-4..=4).map(f64::from).collect();
/// let found = brute(&mut |x| Ok((x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2)), &[axis.clone(), axis])?;
/// assert_eq!((found.x, found.fun), (vec![1.0, -2.0], 0.0));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn brute(f: &mut dyn FnMut(&[f64]) -> Result<f64>, axes: &[Vec<f64>]) -> Result<GridMinimum> {
    let points = axes
        .iter()
        .try_fold(1usize, |count, axis| count.checked_mul(axis.len()))
        .filter(|&count| count > 0 && !axes.is_empty());
    let mut values = Vec::new();
    let count = points.filter(|&count| values.try_reserve_exact(count).is_ok());
    let Some(count) = count else {
        return Err(value("the grid is empty or too large to hold"));
    };
    let mut x: Vec<f64> = axes.iter().map(|axis| axis[0]).collect();
    let mut at = vec![0; axes.len()];
    let (mut best, mut fun) = (x.clone(), f64::NAN);
    for _ in 0..count {
        let y = f(&x)?;
        if y < fun || fun.is_nan() && !y.is_nan() {
            best.clone_from(&x);
            fun = y;
        }
        values.push(y);
        for i in (0..axes.len()).rev() {
            at[i] = (at[i] + 1) % axes[i].len();
            x[i] = axes[i][at[i]];
            if at[i] != 0 {
                break;
            }
        }
    }
    Ok(GridMinimum {
        x: best,
        fun,
        values,
    })
}
