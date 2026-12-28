//! Signal processing: `scipy.signal`.

mod base;
mod filters;
mod spectral;

pub use base::*;
pub use filters::*;
pub use spectral::*;

/// `exp` of the numbers, in place, on threads if there are many. The vectorized loop of numers is faster, but less
/// accurate: 0.54 in place of 0.50 units in the last place.
fn exp(mut v: Vec<f64>) -> Vec<f64> {
    // An exponential takes the time of some 16 elementary operations.
    let work = 16 * v.len();
    crate::par::for_each(v.chunks_mut(4096).collect(), work, |_, v| {
        v.iter_mut().for_each(|x| *x = x.exp());
    });
    v
}
