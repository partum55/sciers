//! The random numbers that the global optimizers draw.

use numers::random::Generator;

use numers::Result;

/// A source of random numbers. [`Generator`] is one, with the streams of NumPy, so a seed gives the run that it gives
/// SciPy.
pub trait Draws {
    /// `n` numbers in `[0, 1)`.
    fn uniform(&mut self, n: usize) -> Result<Vec<f64>>;
    /// `n` integers in `0..high`.
    fn integers(&mut self, high: usize, n: usize) -> Result<Vec<usize>>;
    /// `0..n` in a random order.
    fn permutation(&mut self, n: usize) -> Result<Vec<usize>>;
    /// `n` numbers of the standard normal distribution.
    fn normal(&mut self, n: usize) -> Result<Vec<f64>>;
}

impl Draws for Generator {
    fn uniform(&mut self, n: usize) -> Result<Vec<f64>> {
        Ok((0..n).map(|_| self.rng.next_f64()).collect())
    }

    fn integers(&mut self, high: usize, n: usize) -> Result<Vec<usize>> {
        (0..n)
            .map(|_| Ok(self.integers_i64(0, high as i64, false)? as usize))
            .collect()
    }

    fn permutation(&mut self, n: usize) -> Result<Vec<usize>> {
        let order = self.permutation_range(n)?;
        Ok(crate::optimize::vector::elements(&order)?
            .into_iter()
            .map(|x| x as usize)
            .collect())
    }

    fn normal(&mut self, n: usize) -> Result<Vec<f64>> {
        Ok((0..n).map(|_| self.standard_normal_f64()).collect())
    }
}
