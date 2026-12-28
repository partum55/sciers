//! Signal processing: `scipy.signal`.

mod base;
mod filters;
mod spectral;

pub use base::*;
pub use filters::*;
pub use spectral::*;

/// `exp` of the numbers, by the vectorized loop of numers.
fn exp(v: Vec<f64>) -> numers::Result<Vec<f64>> {
    use numers::ufunc::{Arg, Ufunc, call};

    let n = v.len();
    let v = numers::Array::from_vec(v, &[n])?;
    let y = call(Ufunc::Exp, &[Arg::Array(&v)], None)?.array;
    Ok(y.to_vec().expect("of f64"))
}
