//! `scipy.spatial.distance`: distances between the rows of matrices.
//!
//! [`pdist`] gives the distances between all pairs of rows of one matrix in condensed form, which
//! is the upper triangle of the square form row by row, and [`cdist`] those between the rows of
//! two matrices. Everything is computed as `f64`.

use numers::{Array, DType, Error, Order, Result};

use crate::field::load;
use crate::linalg;

/// A distance between two vectors, as SciPy names them.
///
/// The boolean ones (`Jaccard`, `Rogerstanimoto`, `Russellrao`, `Sokalsneath`, `Yule` and the
/// weighted `Dice`) count the elements that are not zero.
#[derive(Clone, Copy)]
pub enum Metric<'a> {
    Braycurtis,
    Canberra,
    Chebyshev,
    Cityblock,
    Correlation,
    Cosine,
    /// Without weights, it takes elements that are neither 0 nor 1 as they are, as SciPy does.
    Dice,
    Euclidean,
    Hamming,
    Jaccard,
    /// With natural logarithms; infinite for negative elements and rows that sum to 0.
    JensenShannon,
    /// With the inverse of the covariance matrix, or [`inverse_covariance`] of the data.
    Mahalanobis(Option<&'a Array>),
    /// With the order `p > 0` of the norm, which may be infinite.
    Minkowski(f64),
    Rogerstanimoto,
    Russellrao,
    /// With the variance of every column, or [`variance`] of the data.
    Seuclidean(Option<&'a Array>),
    Sokalsneath,
    Sqeuclidean,
    Yule,
    /// Any function of two rows. It takes no weights.
    Custom(&'a (dyn Fn(&[f64], &[f64]) -> f64 + Sync)),
}

impl Metric<'static> {
    /// The metric of SciPy's name, without aliases; `minkowski` has `p = 2`.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "braycurtis" => Metric::Braycurtis,
            "canberra" => Metric::Canberra,
            "chebyshev" => Metric::Chebyshev,
            "cityblock" => Metric::Cityblock,
            "correlation" => Metric::Correlation,
            "cosine" => Metric::Cosine,
            "dice" => Metric::Dice,
            "euclidean" => Metric::Euclidean,
            "hamming" => Metric::Hamming,
            "jaccard" => Metric::Jaccard,
            "jensenshannon" => Metric::JensenShannon,
            "mahalanobis" => Metric::Mahalanobis(None),
            "minkowski" => Metric::Minkowski(2.0),
            "rogerstanimoto" => Metric::Rogerstanimoto,
            "russellrao" => Metric::Russellrao,
            "seuclidean" => Metric::Seuclidean(None),
            "sokalsneath" => Metric::Sokalsneath,
            "sqeuclidean" => Metric::Sqeuclidean,
            "yule" => Metric::Yule,
            _ => return None,
        })
    }
}

/// The rows of a matrix, one after the other.
pub(super) struct Rows {
    pub data: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
}

impl Rows {
    pub fn new(x: &Array) -> Result<Self> {
        let &[rows, cols] = x.shape() else {
            return Err(Error::Value("a 2-dimensional array is needed".into()));
        };
        Ok(Rows {
            data: real(x)?,
            rows,
            cols,
        })
    }

    pub fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..][..self.cols]
    }
}

/// The elements of a real array.
pub(super) fn real(x: &Array) -> Result<Vec<f64>> {
    if x.dtype().is_complex() {
        return Err(Error::Value(format!("Unsupported dtype {}", x.dtype())));
    }
    load::<f64>(x, x.shape())
}

fn weights(w: Option<&Array>, cols: usize) -> Result<Option<Vec<f64>>> {
    let Some(w) = w else { return Ok(None) };
    if w.ndim() != 1 || w.len() != cols {
        return Err(Error::Value(format!(
            "Weights must have same size as input vector. {} vs. {cols}",
            w.len()
        )));
    }
    let w = real(w)?;
    if w.iter().any(|&w| w < 0.0) {
        return Err(Error::Value(
            "Input weights should be all non-negative".into(),
        ));
    }
    Ok(Some(w))
}

/// The variance of every column, with `n - 1` in the denominator.
pub fn variance(x: &Array) -> Result<Array> {
    let x = Rows::new(x)?;
    let (n, m) = (x.rows as f64, x.cols);
    let mut mean = vec![0.0; m];
    for i in 0..x.rows {
        mean.iter_mut().zip(x.row(i)).for_each(|(s, v)| *s += v);
    }
    mean.iter_mut().for_each(|s| *s /= n);
    let mut var = vec![0.0; m];
    for i in 0..x.rows {
        for (j, v) in x.row(i).iter().enumerate() {
            var[j] += (v - mean[j]) * (v - mean[j]);
        }
    }
    var.iter_mut().for_each(|s| *s /= n - 1.0);
    Array::from_vec(var, &[m])
}

/// The inverse of the covariance matrix of the columns, for [`Metric::Mahalanobis`]. It takes
/// more rows than columns.
pub fn inverse_covariance(x: &Array) -> Result<Array> {
    let x = Rows::new(x)?;
    let (n, m) = (x.rows, x.cols);
    if n <= m {
        return Err(Error::Value(format!(
            "The number of observations ({n}) is too small; the covariance matrix is singular. \
             For observations with {m} dimensions, at least {} observations are required.",
            m + 1
        )));
    }
    let mut mean = vec![0.0; m];
    for i in 0..n {
        mean.iter_mut().zip(x.row(i)).for_each(|(s, v)| *s += v);
    }
    mean.iter_mut().for_each(|s| *s /= n as f64);
    let mut cov = vec![0.0; m * m];
    for i in 0..n {
        let row = x.row(i);
        for j in 0..m {
            for k in 0..m {
                cov[j * m + k] += (row[j] - mean[j]) * (row[k] - mean[k]);
            }
        }
    }
    cov.iter_mut().for_each(|s| *s /= (n - 1) as f64);
    linalg::inv(&Array::from_vec(cov, &[m, m])?)
}

/// `scipy.spatial.distance.pdist(x, metric, w=w)`: the `n (n - 1) / 2` distances between the `n`
/// rows of `x`, first `(0, 1)`, `(0, 2)`, ..., then `(1, 2)`, and so on.
pub fn pdist(x: &Array, metric: Metric, w: Option<&Array>) -> Result<Array> {
    let a = Rows::new(x)?;
    let n = a.rows;
    let len = n.checked_mul(n.saturating_sub(1)).ok_or(Error::Overflow)? / 2;
    Distances {
        a: &a,
        b: None,
        data: [x, x],
        len,
    }
    .compute(metric, w)
}

/// `scipy.spatial.distance.cdist(xa, xb, metric, w=w)`: the distance between every row of `xa`
/// and every row of `xb`.
pub fn cdist(xa: &Array, xb: &Array, metric: Metric, w: Option<&Array>) -> Result<Array> {
    let (a, b) = (Rows::new(xa)?, Rows::new(xb)?);
    if a.cols != b.cols {
        return Err(Error::Value(
            "XA and XB must have the same number of columns (i.e. feature dimension.)".into(),
        ));
    }
    let len = a.rows.checked_mul(b.rows).ok_or(Error::Overflow)?;
    Distances {
        a: &a,
        b: Some(&b),
        data: [xa, xb],
        len,
    }
    .compute(metric, w)
}

/// What [`pdist`] and [`cdist`] fill.
struct Distances<'a> {
    a: &'a Rows,
    /// `None` for the pairs of rows of `a`.
    b: Option<&'a Rows>,
    /// The arrays that the rows are of, for the defaults of metrics.
    data: [&'a Array; 2],
    len: usize,
}

impl Distances<'_> {
    /// `f(i, first, row)` fills the distances from row `i` to the rows from `first` on.
    fn fill_rows(&self, f: impl Fn(usize, usize, &mut [f64]) + Sync + Send) -> Result<Array> {
        // Too many rows ask for more memory than there is: an error, not an abort.
        let shape = match self.b {
            Some(b) => vec![self.a.rows, b.rows],
            None => vec![self.len],
        };
        let mut out = Array::zeros(DType::F64, &shape, Order::C).map_err(|_| {
            Error::Value(format!(
                "cannot allocate the memory for {} distances",
                self.len
            ))
        })?;
        let data = out.as_mut_slice::<f64>().expect("a new array of f64");
        let mut rows = Vec::with_capacity(self.a.rows);
        let mut rest = data;
        for i in 0..self.a.rows {
            let len = self.b.map_or(self.a.rows - 1 - i, |b| b.rows);
            let (row, tail) = rest.split_at_mut(len);
            rows.push(row);
            rest = tail;
        }
        let work = self.len.saturating_mul(self.a.cols.max(1));
        super::for_each(rows, work, |i, row| {
            f(i, if self.b.is_some() { 0 } else { i + 1 }, row);
        });
        Ok(out)
    }

    /// `f` of every pair of row indices.
    fn fill(&self, f: impl Fn(usize, usize) -> f64 + Sync + Send) -> Result<Array> {
        self.fill_rows(|i, first, row| {
            for (j, d) in row.iter_mut().enumerate() {
                *d = f(i, first + j);
            }
        })
    }

    /// `finish(i, j, s)` of the sum `s` of `term` over the elements of row `i` of `a` and row `j`
    /// of `b`. Four rows of `b` are summed at once, so that the processor can overlap the
    /// additions while each sum rounds as if it were alone.
    fn of_sums(
        &self,
        a: &Rows,
        b: &Rows,
        term: impl Fn(f64, f64) -> f64 + Sync + Send,
        finish: impl Fn(usize, usize, f64) -> f64 + Sync + Send,
    ) -> Result<Array> {
        let step = |[s]: [f64; 1], x, y| [s + term(x, y)];
        self.of_folds(a, b, step, |i, j, [s]| finish(i, j, s))
    }

    /// As [`Self::of_sums`], of `N` numbers that start at 0 and that `step` takes from element to element.
    fn of_folds<const N: usize>(
        &self,
        a: &Rows,
        b: &Rows,
        step: impl Fn([f64; N], f64, f64) -> [f64; N] + Sync + Send,
        finish: impl Fn(usize, usize, [f64; N]) -> f64 + Sync + Send,
    ) -> Result<Array> {
        self.fill_rows(|i, first, row| {
            let u = a.row(i);
            let (blocks, rest) = row.as_chunks_mut::<4>();
            let alone = first + 4 * blocks.len();
            for (at, block) in blocks.iter_mut().enumerate() {
                let j = first + 4 * at;
                let v: [&[f64]; 4] = std::array::from_fn(|l| &b.row(j + l)[..u.len()]);
                let mut s = [[0.0; N]; 4];
                for (k, &x) in u.iter().enumerate() {
                    for l in 0..4 {
                        s[l] = step(s[l], x, v[l][k]);
                    }
                }
                for l in 0..4 {
                    block[l] = finish(i, j + l, s[l]);
                }
            }
            for (l, d) in rest.iter_mut().enumerate() {
                let j = alone + l;
                let pairs = u.iter().zip(b.row(j));
                *d = finish(i, j, pairs.fold([0.0; N], |s, (&x, &y)| step(s, x, y)));
            }
        })
    }

    /// `finish` of the sum of `term` over the elements of every pair of rows.
    fn of_terms(
        &self,
        w: Option<&[f64]>,
        term: impl Fn(f64, f64) -> f64 + Sync + Send,
        finish: impl Fn(f64) -> f64 + Sync + Send,
    ) -> Result<Array> {
        match w {
            None => {
                let b = self.b.unwrap_or(self.a);
                self.of_sums(self.a, b, term, |_, _, s| finish(s))
            }
            Some(_) => self.of_rows(|u, v| finish(sum(u, v, w, &term))),
        }
    }

    /// `f` of every pair of rows.
    fn of_rows(&self, f: impl Fn(&[f64], &[f64]) -> f64 + Sync + Send) -> Result<Array> {
        let b = self.b.unwrap_or(self.a);
        self.fill(|i, j| f(self.a.row(i), b.row(j)))
    }

    /// The default of a metric, computed from all the rows.
    fn default(&self, of: impl Fn(&Array) -> Result<Array>) -> Result<Array> {
        match self.b {
            None => of(self.data[0]),
            Some(_) => of(&numers::shape::concatenate(&self.data, Some(0))?),
        }
    }

    fn compute(&self, metric: Metric, w: Option<&Array>) -> Result<Array> {
        let cols = self.a.cols;
        let takes_weights = !matches!(
            metric,
            Metric::JensenShannon
                | Metric::Mahalanobis(_)
                | Metric::Seuclidean(_)
                | Metric::Custom(_)
        );
        if w.is_some() && !takes_weights {
            return Err(Error::Type("this metric takes no weights".into()));
        }
        let w = weights(w, cols)?;
        let w = w.as_deref();
        match metric {
            Metric::Braycurtis if w.is_none() => self.of_folds(
                self.a,
                self.b.unwrap_or(self.a),
                |[num, den], x, y| [num + (x - y).abs(), den + (x + y).abs()],
                |_, _, [num, den]| num / den,
            ),
            Metric::Braycurtis => self.of_rows(|u, v| {
                sum(u, v, w, |x, y| (x - y).abs()) / sum(u, v, w, |x, y| (x + y).abs())
            }),
            Metric::Canberra if w.is_none() => {
                let term = |x: f64, y: f64| {
                    let den = x.abs() + y.abs();
                    (x - y).abs() / (den + f64::from(u8::from(den == 0.0)))
                };
                self.of_terms(None, term, |s| s)
            }
            Metric::Canberra => self.of_rows(|u, v| {
                (0..u.len()).fold(0.0, |s, k| {
                    let num = w.map_or(1.0, |w| w[k]) * (u[k] - v[k]).abs();
                    let den = u[k].abs() + v[k].abs();
                    s + num / (den + f64::from(u8::from(den == 0.0)))
                })
            }),
            Metric::Chebyshev => self.chebyshev(w),
            Metric::Cityblock => self.of_terms(w, |x, y| (x - y).abs(), |s| s),
            Metric::Sqeuclidean => self.of_terms(w, |x, y| (x - y) * (x - y), |s| s),
            Metric::Euclidean => self.of_terms(w, |x, y| (x - y) * (x - y), f64::sqrt),
            Metric::Minkowski(p) => {
                if p.is_nan() || p <= 0.0 {
                    return Err(Error::Value("p must be greater than 0".into()));
                }
                if p == 1.0 {
                    self.of_terms(w, |x, y| (x - y).abs(), |s| s)
                } else if p == 2.0 {
                    self.of_terms(w, |x, y| (x - y) * (x - y), f64::sqrt)
                } else if p == f64::INFINITY {
                    self.chebyshev(w)
                } else {
                    self.of_terms(w, |x, y| (x - y).abs().powf(p), |s| s.powf(1.0 / p))
                }
            }
            Metric::Cosine | Metric::Correlation => self.cosine(metric, w),
            Metric::Hamming if w.is_none() => {
                let differ = |x, y| f64::from(u8::from(x != y));
                self.of_terms(None, differ, |s| s / cols as f64)
            }
            Metric::Hamming => self.of_rows(|u, v| {
                let total = w.map_or(u.len() as f64, |w| w.iter().fold(0.0, |s, w| s + w));
                sum(u, v, w, |x, y| f64::from(u8::from(x != y))) / total
            }),
            Metric::Jaccard if w.is_none() => self.of_folds(
                self.a,
                self.b.unwrap_or(self.a),
                |[num, den], x, y| {
                    let (x, y) = (x != 0.0, y != 0.0);
                    [
                        num + f64::from(u8::from(x != y)),
                        den + f64::from(u8::from(x | y)),
                    ]
                },
                |_, _, [num, den]| if den == 0.0 { 0.0 } else { num / den },
            ),
            Metric::Jaccard => self.of_rows(|u, v| {
                let [_, tf, ft, tt] = count(u, v, w);
                let (num, den) = (tf + ft, tt + tf + ft);
                if den == 0.0 { 0.0 } else { num / den }
            }),
            Metric::Dice => match w {
                None => self.of_rows(|u, v| {
                    let differ = sum(u, v, None, |x, y| x * (1.0 - y) + y * (1.0 - x));
                    let both = sum(u, v, None, |x, y| x * y);
                    differ / (2.0 * both + differ)
                }),
                Some(_) => self.of_rows(|u, v| {
                    let differ = sum(u, v, w, |x, y| f64::from(u8::from(x != y)));
                    let [_, _, _, tt] = count(u, v, w);
                    differ / (2.0 * tt + differ)
                }),
            },
            Metric::Rogerstanimoto => self.of_rows(|u, v| {
                let [ff, tf, ft, tt] = count(u, v, w);
                let differ = tf + ft;
                2.0 * differ / (ff + tt + differ + differ)
            }),
            Metric::Russellrao => self.of_rows(|u, v| {
                let [ff, tf, ft, tt] = count(u, v, w);
                (ff + tf + ft) / (ff + tf + ft + tt)
            }),
            Metric::Sokalsneath => self.of_rows(|u, v| {
                let [_, tf, ft, tt] = count(u, v, w);
                let differ = 2.0 * (tf + ft);
                differ / (differ + tt)
            }),
            Metric::Yule => self.of_rows(|u, v| {
                let [ff, tf, ft, tt] = count(u, v, w);
                let half = tf * ft;
                2.0 * half / (tt * ff + half + f64::from(u8::from(half == 0.0)))
            }),
            Metric::JensenShannon => self.of_rows(jensenshannon),
            Metric::Seuclidean(given) => {
                let own;
                let v = match given {
                    Some(v) => v,
                    None => {
                        own = self.default(variance)?;
                        &own
                    }
                };
                if v.ndim() != 1 || v.len() != cols {
                    return Err(Error::Value(
                        "Variance vector V must be of the same dimension as the vectors on which \
                         the distances are computed."
                            .into(),
                    ));
                }
                let var = real(v)?;
                self.of_rows(|a, b| {
                    (0..a.len())
                        .fold(0.0, |s, k| s + (a[k] - b[k]) * (a[k] - b[k]) / var[k])
                        .sqrt()
                })
            }
            Metric::Mahalanobis(given) => {
                let own;
                let vi = match given {
                    Some(vi) => vi,
                    None => {
                        own = self.default(inverse_covariance)?;
                        &own
                    }
                };
                if vi.shape() != [cols, cols] {
                    return Err(Error::Value(format!(
                        "VI must be a square matrix of order {cols}"
                    )));
                }
                let vi = real(vi)?;
                // The products `VI d` are summed column by column, which vectorizes.
                let columns: Vec<f64> = (0..cols * cols)
                    .map(|i| vi[i % cols * cols + i / cols])
                    .collect();
                let b = self.b.unwrap_or(self.a);
                self.fill_rows(|i, first, row| {
                    let u = self.a.row(i);
                    let (mut d, mut t) = (vec![0.0; cols], vec![0.0; cols]);
                    for (j, out) in row.iter_mut().enumerate() {
                        for ((d, x), y) in d.iter_mut().zip(u).zip(b.row(first + j)) {
                            *d = x - y;
                        }
                        t.fill(0.0);
                        for (l, &x) in d.iter().enumerate() {
                            for (t, v) in t.iter_mut().zip(&columns[l * cols..][..cols]) {
                                *t += x * v;
                            }
                        }
                        *out = dot(&d, &t).sqrt();
                    }
                })
            }
            Metric::Custom(f) => self.of_rows(f),
        }
    }

    fn chebyshev(&self, w: Option<&[f64]>) -> Result<Array> {
        if w.is_some() {
            return self.of_rows(|u, v| chebyshev(u, v, w));
        }
        let b = self.b.unwrap_or(self.a);
        let larger = |[max]: [f64; 1], x: f64, y: f64| {
            let d = (x - y).abs();
            [if d > max { d } else { max }]
        };
        self.of_folds(self.a, b, larger, |_, _, [max]| max)
    }

    /// The cosine distance, and that of the rows without their means.
    fn cosine(&self, metric: Metric, w: Option<&[f64]>) -> Result<Array> {
        let centered = matches!(metric, Metric::Correlation);
        if let Some(w) = w {
            // As SciPy's function of two vectors.
            let total = w.iter().fold(0.0, |s, w| s + w);
            let w: Vec<f64> = w.iter().map(|w| w / total).collect();
            return self.of_rows(|u, v| {
                let (um, vm) = match centered {
                    true => (dot(u, &w), dot(v, &w)),
                    false => (0.0, 0.0),
                };
                let (mut uv, mut uu, mut vv) = (0.0, 0.0, 0.0);
                for k in 0..u.len() {
                    let (x, y) = (u[k] - um, v[k] - vm);
                    uv += x * y * w[k];
                    uu += x * x * w[k];
                    vv += y * y * w[k];
                }
                (1.0 - uv / (uu * vv).sqrt()).clamp(0.0, 2.0)
            });
        }
        let prepare = |x: &Rows| {
            let mut data = x.data.clone();
            if centered && x.cols > 0 {
                for row in data.chunks_mut(x.cols) {
                    let mean = row.iter().fold(0.0, |s, v| s + v) / x.cols as f64;
                    row.iter_mut().for_each(|v| *v -= mean);
                }
            }
            let rows = Rows {
                data,
                rows: x.rows,
                cols: x.cols,
            };
            let norms: Vec<f64> = (0..rows.rows)
                .map(|i| dot(rows.row(i), rows.row(i)).sqrt())
                .collect();
            (rows, norms)
        };
        let (a, na) = prepare(self.a);
        let other = self.b.map(prepare);
        let (b, nb) = other.as_ref().map_or((&a, &na), |(b, n)| (b, n));
        self.of_sums(
            &a,
            b,
            |x, y| x * y,
            |i, j, uv| {
                let c = uv / (na[i] * nb[j]);
                // Rounding can take it just past 1.
                1.0 - if c.abs() > 1.0 { c.signum() } else { c }
            },
        )
    }
}

fn dot(u: &[f64], v: &[f64]) -> f64 {
    u.iter().zip(v).fold(0.0, |s, (x, y)| s + x * y)
}

/// The sum of `f` over the elements, weighted if there are weights.
fn sum(u: &[f64], v: &[f64], w: Option<&[f64]>, f: impl Fn(f64, f64) -> f64) -> f64 {
    let pairs = u.iter().zip(v);
    match w {
        None => pairs.fold(0.0, |s, (&x, &y)| s + f(x, y)),
        Some(w) => pairs.zip(w).fold(0.0, |s, ((&x, &y), w)| s + w * f(x, y)),
    }
}

/// The largest difference where the weight is not zero. NaNs do not count.
fn chebyshev(u: &[f64], v: &[f64], w: Option<&[f64]>) -> f64 {
    let mut max = 0.0;
    for k in 0..u.len() {
        let d = (u[k] - v[k]).abs();
        if d > max && w.is_none_or(|w| w[k] > 0.0) {
            max = d;
        }
    }
    max
}

/// How often (the weights of) `(false, false)`, `(true, false)`, `(false, true)` and
/// `(true, true)` occur.
fn count(u: &[f64], v: &[f64], w: Option<&[f64]>) -> [f64; 4] {
    let mut n = [0.0; 4];
    for k in 0..u.len() {
        let i = usize::from(u[k] != 0.0) + 2 * usize::from(v[k] != 0.0);
        n[i] += w.map_or(1.0, |w| w[k]);
    }
    n
}

fn jensenshannon(p: &[f64], q: &[f64]) -> f64 {
    let (mut ps, mut qs) = (0.0, 0.0);
    for (&a, &b) in p.iter().zip(q) {
        if a < 0.0 || b < 0.0 {
            return f64::INFINITY;
        }
        ps += a;
        qs += b;
    }
    if ps == 0.0 || qs == 0.0 {
        return f64::INFINITY;
    }
    let mut s = 0.0;
    for (&a, &b) in p.iter().zip(q) {
        let (a, b) = (a / ps, b / qs);
        let m = (a + b) / 2.0;
        if a > 0.0 {
            s += a * (a / m).ln();
        }
        if b > 0.0 {
            s += b * (b / m).ln();
        }
    }
    (s / 2.0).sqrt()
}

/// The number of points that a condensed distance matrix of length `len` is of: the `d` with
/// `d (d - 1) / 2 == len`, and 0 for an empty one.
pub fn num_obs_y(len: usize) -> Result<usize> {
    let d = (len as f64 * 2.0).sqrt().ceil() as usize;
    match d as u128 * (d as u128).saturating_sub(1) == 2 * len as u128 {
        true => Ok(d),
        false => Err(Error::Value(
            "Incompatible vector size. It must be a binomial coefficient n choose 2 for some \
             integer n >= 2."
                .into(),
        )),
    }
}

/// `scipy.spatial.distance.squareform` without its checks: the square matrix, with a zero
/// diagonal, of a condensed distance matrix, or the condensed form of a square matrix (of which
/// the upper triangle is read). The dtype stays.
pub fn squareform(x: &Array) -> Result<Array> {
    match *x.shape() {
        [len] => {
            let d = num_obs_y(len)?.max(1);
            if let Some(x) = x.as_slice::<f64>() {
                let mut square = Array::zeros(DType::F64, &[d, d], Order::C)?;
                let out = square.as_mut_slice::<f64>().expect("a new array of f64");
                let mut rest = x;
                for (i, row) in out.chunks_exact_mut(d).enumerate() {
                    let (above, more) = rest.split_at(d - 1 - i);
                    row[i + 1..].copy_from_slice(above);
                    rest = more;
                }
                // The other triangle in tiles, for the cache.
                const TILE: usize = 16;
                for top in (0..d).step_by(TILE) {
                    for left in (0..=top).step_by(TILE) {
                        for i in top..(top + TILE).min(d) {
                            for j in left..(left + TILE).min(i) {
                                out[i * d + j] = out[j * d + i];
                            }
                        }
                    }
                }
                return Ok(square);
            }
            // The diagonal takes the zero that is put after the elements.
            let zero = Array::zeros(x.dtype(), &[1], numers::Order::C)?;
            let all = numers::shape::concatenate(&[x, &zero], None)?;
            let mut at = vec![len as i64; d * d];
            let mut k = 0;
            for i in 0..d {
                for j in i + 1..d {
                    (at[i * d + j], at[j * d + i]) = (k, k);
                    k += 1;
                }
            }
            all.take(&Array::from_vec(at, &[d, d])?, None)
        }
        [d, cols] if d == cols => {
            let at: Vec<i64> = (0..d)
                .flat_map(|i| (i + 1..d).map(move |j| (i * d + j) as i64))
                .collect();
            let len = at.len();
            x.take(&Array::from_vec(at, &[len])?, None)
        }
        [_, _] => Err(Error::Value("The matrix argument must be square.".into())),
        _ => Err(Error::Value(format!(
            "The first argument must be one or two dimensional array. A {}-dimensional array is \
             not permitted",
            x.ndim()
        ))),
    }
}

/// `scipy.spatial.distance.directed_hausdorff` in the order of the rows: `(d, i, j)` with the
/// largest distance `d` from a row of `u` to its nearest row of `v`, which are rows `i` and `j`.
///
/// The search of a row ends at the first row of `v` that is too near to matter, so rows in a
/// random order are searched much faster than sorted ones.
pub fn directed_hausdorff(u: &Array, v: &Array) -> Result<(f64, usize, usize)> {
    let (a, b) = (Rows::new(u)?, Rows::new(v)?);
    if a.cols != b.cols {
        return Err(Error::Value(
            "u and v need to have the same number of columns".into(),
        ));
    }
    if a.rows == 0 || b.rows == 0 {
        return Err(Error::Value("u and v must not be empty".into()));
    }
    let (mut max, mut at, mut nearest) = (0.0, (0, 0), 0);
    for i in 0..a.rows {
        let (mut min, mut d) = (f64::INFINITY, 0.0);
        for j in 0..b.rows {
            d = sum(a.row(i), b.row(j), None, |x, y| (x - y) * (x - y));
            if d < max {
                break;
            }
            if d < min {
                (min, nearest) = (d, j);
            }
        }
        if min >= max && d >= max {
            (max, at) = (min, (i, nearest));
        }
    }
    Ok((max.sqrt(), at.0, at.1))
}
