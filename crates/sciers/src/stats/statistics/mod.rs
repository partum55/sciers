//! Summary statistics, hypothesis tests, resampling and quasi-Monte Carlo.
//!
//! A [`Statistic`] is computed from every slice of one or several arrays by [`reduce`], which
//! broadcasts them and treats NaNs as `scipy.stats` does. [`Summary`] has those of SciPy.
//!
//! ```
//! use sciers::stats::statistics::{NanPolicy, Summary, reduce};
//! use sciers::Array;
//!
//! let a = Array::from_vec(vec![1.0_f64, f64::NAN, 4.0, 16.0], &[4])?;
//! let mean = reduce(&Summary::GeometricMean, &[&a], &[], None, NanPolicy::Omit)?;
//! assert!((mean.values.to_vec::<f64>().unwrap()[0] - 4.0).abs() < 1e-14);
//! # Ok::<(), sciers::Error>(())
//! ```

mod density;
mod order;
mod reduce;
mod summary;

use numers::{Array, Result};

pub use density::{cdf_distance, gaussian_kernel_estimate};
pub use order::{Method, Spacing, Ties};
pub use reduce::{
    FAILED, INSIDE, NanPolicy, OUTSIDE, PRECISION, Reduced, SMALL, Statistic, TOO_BIG, reduce,
};
pub use summary::{Circle, Summary, Within};

use crate::field::{load, store};

/// The Yeo-Johnson transformation of one value, `eps` being the precision of the data.
fn yeojohnson_of(x: f64, lmbda: f64, eps: f64) -> f64 {
    if x >= 0.0 {
        if lmbda.abs() < eps {
            x.ln_1p()
        } else {
            (lmbda * x.ln_1p()).exp_m1() / lmbda
        }
    } else if (lmbda - 2.0).abs() > eps {
        // Also for a NaN.
        -((2.0 - lmbda) * (-x).ln_1p()).exp_m1() / (2.0 - lmbda)
    } else {
        -(-x).ln_1p()
    }
}

/// The Yeo-Johnson transformation of every element, as `f64`; `eps` is the precision of the
/// data.
pub fn yeojohnson(x: &Array, lmbda: f64, eps: f64) -> Result<Array> {
    let data = load::<f64>(x, x.shape())?;
    let data = data.into_iter().map(|v| yeojohnson_of(v, lmbda, eps));
    store::<f64>(data.collect(), x.shape())
}
