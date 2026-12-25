//! What the multivariate distributions of `scipy.stats` need that arrays do not give: the
//! probabilities that a normal or Student's t vector falls into a box, random tables with given
//! sums, and the rotation that makes a matrix a correlation matrix.
//!
//! Matrices are flat, row by row.

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::f64::consts::{PI, SQRT_2};

use numers::fft::{Norm, fft, ifft};
use numers::{Array, Complex, Error};

use crate::par;
use crate::special::{gammaincinv, gammaln, ndtr, ndtri};

type Result<T> = std::result::Result<T, Error>;

/// Fills the slice with uniform numbers of [0, 1); `false` stops the computation.
pub type Uniforms<'a> = dyn FnMut(&mut [f64]) -> bool + 'a;

/// The nodes and halves of weights of Gauss-Legendre quadrature of 6, 12 and 20 points.
const BVN: [(&[f64], &[f64]); 3] = [
    (
        &[0.9324695142031522, 0.6612093864662647, 0.238619186083197],
        &[0.1713244923791705, 0.3607615730481384, 0.4679139345726904],
    ),
    (
        &[
            0.9815606342467191,
            0.904117256370475,
            0.769902674194305,
            0.5873179542866171,
            0.3678314989981802,
            0.1252334085114692,
        ],
        &[
            0.04717533638651177,
            0.1069393259953183,
            0.1600783285433464,
            0.2031674267230659,
            0.2334925365383547,
            0.2491470458134029,
        ],
    ),
    (
        &[
            0.9931285991850949,
            0.9639719272779138,
            0.912234428251326,
            0.8391169718222188,
            0.7463319064601508,
            0.636053680726515,
            0.5108670019508271,
            0.3737060887154196,
            0.2277858511416451,
            0.07652652113349733,
        ],
        &[
            0.01761400713915212,
            0.04060142980038694,
            0.06267204833410906,
            0.08327674157670475,
            0.1019301198172404,
            0.1181945319615184,
            0.1316886384491766,
            0.1420961093183821,
            0.1491729864726037,
            0.1527533871307259,
        ],
    ),
];

/// The probability that two standard normal variables of correlation `r` are both above their
/// limits, `P(X > h, Y > k)`, to about 1e-15 (A. Genz's version of the method of Drezner and
/// Wesolowsky).
pub fn bivariate_normal_upper(h: f64, k: f64, r: f64) -> f64 {
    if h.is_nan() || k.is_nan() || r.is_nan() {
        return f64::NAN;
    }
    if h == f64::INFINITY || k == f64::INFINITY {
        return 0.0;
    }
    if h == f64::NEG_INFINITY {
        return if k == f64::NEG_INFINITY {
            1.0
        } else {
            ndtr(-k)
        };
    }
    if k == f64::NEG_INFINITY {
        return ndtr(-h);
    }
    if r == 0.0 {
        return ndtr(-h) * ndtr(-k);
    }
    let (x, w) = BVN[match r.abs() {
        a if a < 0.3 => 0,
        a if a < 0.75 => 1,
        _ => 2,
    }];
    let nodes = || {
        x.iter()
            .zip(w)
            .flat_map(|(&x, &w)| [(1.0 - x, w), (1.0 + x, w)])
    };
    let tp = 2.0 * PI;
    let mut k = k;
    let mut hk = h * k;
    let bvn = if r.abs() < 0.925 {
        let hs = (h * h + k * k) / 2.0;
        let asr = r.asin() / 2.0;
        let sum: f64 = nodes()
            .map(|(x, w)| {
                let sn = (asr * x).sin();
                ((sn * hk - hs) / (1.0 - sn * sn)).exp() * w
            })
            .sum();
        sum * asr / tp + ndtr(-h) * ndtr(-k)
    } else {
        if r < 0.0 {
            k = -k;
            hk = -hk;
        }
        let mut bvn = 0.0;
        if r.abs() < 1.0 {
            let as_ = 1.0 - r * r;
            let mut a = as_.sqrt();
            let bs = (h - k) * (h - k);
            let asr = -(bs / as_ + hk) / 2.0;
            let c = (4.0 - hk) / 8.0;
            let d = (12.0 - hk) / 80.0;
            if asr > -100.0 {
                bvn = a
                    * asr.exp()
                    * (1.0 - c * (bs - as_) * (1.0 - d * bs) / 3.0 + c * d * as_ * as_);
            }
            if hk > -100.0 {
                let b = bs.sqrt();
                let sp = tp.sqrt() * ndtr(-b / a);
                bvn -= (-hk / 2.0).exp() * sp * b * (1.0 - c * bs * (1.0 - d * bs) / 3.0);
            }
            a /= 2.0;
            let sum: f64 = nodes()
                .map(|(x, w)| {
                    let xs = (a * x) * (a * x);
                    let asr = -(bs / xs + hk) / 2.0;
                    if asr <= -100.0 {
                        return 0.0;
                    }
                    let sp = 1.0 + c * xs * (1.0 + 5.0 * d * xs);
                    let rs = (1.0 - xs).sqrt();
                    let ep = (-(hk / 2.0) * xs / ((1.0 + rs) * (1.0 + rs))).exp() / rs;
                    w * asr.exp() * (sp - ep)
                })
                .sum();
            bvn = (a * sum - bvn) / tp;
        }
        if r > 0.0 {
            bvn + ndtr(-h.max(k))
        } else if h >= k {
            -bvn
        } else {
            let l = if h < 0.0 {
                ndtr(k) - ndtr(h)
            } else {
                ndtr(-h) - ndtr(-k)
            };
            l - bvn
        }
    };
    bvn.clamp(0.0, 1.0)
}

/// The probability of the box for two variables, from the upper side of each, where the terms
/// of the sum are small if the box is.
fn bivariate_box(low: &[f64], high: &[f64], cov: &[f64]) -> f64 {
    let (s1, s2) = (cov[0].sqrt(), cov[3].sqrt());
    let mut r = cov[1] / (s1 * s2);
    let mut side = |i: usize, s: f64| {
        let (a, b) = (low[i] / s, high[i] / s);
        if a + b < 0.0 {
            r = -r;
            (-b, -a)
        } else {
            (a, b)
        }
    };
    let (x, y) = (side(0, s1), side(1, s2));
    let p = bivariate_normal_upper(x.0, y.0, r)
        - bivariate_normal_upper(x.1, y.0, r)
        - bivariate_normal_upper(x.0, y.1, r)
        + bivariate_normal_upper(x.1, y.1, r);
    // `max` and `min` would drop a NaN.
    p.clamp(0.0, 1.0)
}

/// The variables in the order in which to integrate them, the narrowest first, with the Cholesky
/// factor of their matrix, scaled to a diagonal of ones, and the limits scaled with it.
fn permuted_cholesky(cov: &[f64], low: &[f64], high: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    const TOL: f64 = 1e-10;
    let n = low.len();
    let mut cho = cov.to_vec();
    let (mut lo, mut hi) = (low.to_vec(), high.to_vec());
    let dc: Vec<f64> = (0..n)
        .map(|i| match cov[i * n + i].max(0.0).sqrt() {
            0.0 => 1.0,
            d => d,
        })
        .collect();
    for i in 0..n {
        lo[i] /= dc[i];
        hi[i] /= dc[i];
        for j in 0..n {
            cho[i * n + j] /= dc[i] * dc[j];
        }
    }
    let mut y = vec![0.0; n];
    for k in 0..n {
        let (mut im, mut ck, mut dem, mut lo_m, mut hi_m, mut s) = (k, 0.0, 1.0, 0.0, 0.0, 0.0);
        for i in k..n {
            if cho[i * n + i] > TOL {
                let ci = cho[i * n + i].sqrt();
                if i > 0 {
                    s = (0..k).map(|j| cho[i * n + j] * y[j]).sum();
                }
                let (lo_i, hi_i) = ((lo[i] - s) / ci, (hi[i] - s) / ci);
                let de = ndtr(hi_i) - ndtr(lo_i);
                if de <= dem {
                    (ck, dem, lo_m, hi_m, im) = (ci, de, lo_i, hi_i, i);
                }
            }
        }
        // Exchange the variables `k` and `im`, in the lower triangle.
        if im > k {
            cho[im * n + im] = cho[k * n + k];
            for j in 0..k {
                cho.swap(im * n + j, k * n + j);
            }
            for i in im + 1..n {
                cho.swap(i * n + im, i * n + k);
            }
            for i in k + 1..im {
                cho.swap(i * n + k, im * n + i);
            }
            lo.swap(k, im);
            hi.swap(k, im);
        }
        if ck > (k + 1) as f64 * TOL {
            cho[k * n + k] = ck;
            cho[k * n + k + 1..(k + 1) * n].fill(0.0);
            for i in k + 1..n {
                cho[i * n + k] /= ck;
                let lik = cho[i * n + k];
                for j in k + 1..=i {
                    cho[i * n + j] -= lik * cho[j * n + k];
                }
            }
            y[k] = if dem.abs() > TOL {
                ((-lo_m * lo_m / 2.0).exp() - (-hi_m * hi_m / 2.0).exp())
                    / ((2.0 * PI).sqrt() * dem)
            } else if lo_m < -10.0 {
                hi_m
            } else if hi_m > 10.0 {
                lo_m
            } else {
                (lo_m + hi_m) / 2.0
            };
            for j in 0..=k {
                cho[k * n + j] /= ck;
            }
            lo[k] /= ck;
            hi[k] /= ck;
        } else {
            for i in k..n {
                cho[i * n + k] = 0.0;
            }
            y[k] = (lo[k] + hi[k]) / 2.0;
        }
    }
    (cho, lo, hi)
}

fn is_prime(n: usize) -> bool {
    n > 1
        && (2..)
            .take_while(|p| p * p <= n)
            .all(|p| !n.is_multiple_of(p))
}

/// The smallest generator of the multiplicative group modulo the prime `p`.
fn primitive_root(p: usize) -> usize {
    let mut factors = Vec::new();
    let mut n = p - 1;
    let mut f = 2;
    while f * f <= n {
        if n.is_multiple_of(f) {
            factors.push(f);
            while n.is_multiple_of(f) {
                n /= f;
            }
        }
        f += 1;
    }
    if n > 1 {
        factors.push(n);
    }
    let power = |mut b: u128, mut e: usize| {
        let mut r = 1u128;
        while e > 0 {
            if e & 1 == 1 {
                r = r * b % p as u128;
            }
            b = b * b % p as u128;
            e >>= 1;
        }
        r
    };
    (2..p)
        .find(|&r| factors.iter().all(|&f| power(r as u128, (p - 1) / f) != 1))
        .unwrap_or(1)
}

fn zeros(len: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| {
        Error::Memory(format!(
            "Unable to allocate {len} numbers for the integration"
        ))
    })?;
    v.resize(len, 0.0);
    Ok(v)
}

/// A rank-1 lattice of `samples` points (a prime) in `dim` dimensions, built component by
/// component as D. Nuyens and R. Cools describe.
struct Lattice {
    q: Vec<f64>,
    samples: usize,
}

fn lattice(dim: usize, samples: usize) -> Result<Lattice> {
    // An odd prime, the largest not above `samples`.
    let samples = (3..=samples.max(3))
        .rev()
        .find(|&p| is_prime(p))
        .unwrap_or(3);
    let m = (samples - 1) / 2;
    let g = primitive_root(samples);
    let mut perm = Vec::new();
    perm.try_reserve_exact(m)
        .map_err(|_| Error::Memory(format!("Unable to allocate a lattice of {samples} points")))?;
    let mut at = 1usize;
    for _ in 0..m {
        perm.push(at.min(samples - at));
        at = (g as u128 * at as u128 % samples as u128) as usize;
    }
    let c: Vec<f64> = perm
        .iter()
        .map(|&p| {
            let x = p as f64 / samples as f64;
            x * x - x + 1.0 / 6.0
        })
        .collect();
    let complex = |x: &[f64]| {
        let x: Vec<Complex<f64>> = x.iter().map(|&x| Complex::new(x, 0.0)).collect();
        Array::from_vec(x, &[m])
    };
    let fc: Vec<Complex<f64>> = fft(&complex(&c)?, None, -1, Norm::Backward)?
        .to_vec()
        .unwrap_or_default();
    let mut q = vec![1.0; m];
    let mut z: Vec<usize> = (1..=dim).collect();
    let (mut w, mut gamma) = (0, 1.0);
    for (s, z) in z.iter_mut().enumerate().skip(1) {
        // c[w], c[w-1], ..., c[0], then c[m-1], ..., c[w+1].
        for (i, q) in q.iter_mut().enumerate() {
            *q *= 1.0 + gamma * c[(w + m - i) % m];
        }
        // The weights of the variables are 1, 1, 0.8, 0.8^2, ...
        if s > 1 {
            gamma *= 0.8;
        }
        let fq: Vec<Complex<f64>> = fft(&complex(&q)?, None, -1, Norm::Backward)?
            .to_vec()
            .unwrap_or_default();
        let product: Vec<Complex<f64>> = fc.iter().zip(&fq).map(|(&a, &b)| a * b).collect();
        let back: Vec<Complex<f64>> =
            ifft(&Array::from_vec(product, &[m])?, None, -1, Norm::Backward)?
                .to_vec()
                .unwrap_or_default();
        w = (0..m).fold(
            0,
            |best, i| if back[i].re < back[best].re { i } else { best },
        );
        *z = perm[w];
    }
    Ok(Lattice {
        q: z.iter().map(|&z| z as f64 / samples as f64).collect(),
        samples,
    })
}

const BATCHES: usize = 10;

/// The mean of the batches and three times the error of that mean.
fn estimate(means: &[f64]) -> (f64, f64) {
    let (mut p, mut var) = (0.0, 0.0);
    for (j, &mean) in means.iter().enumerate() {
        let d = (mean - p) / (j + 1) as f64;
        p += d;
        var = (j as f64 - 1.0) * var / (j + 1) as f64 + d * d;
    }
    (p, 3.0 * var.sqrt())
}

/// The distance into its interval of the point `k` of a lattice component, shifted by `shift`.
fn point(q: f64, k: usize, shift: f64) -> f64 {
    let z = q * (k + 1) as f64 + shift;
    (2.0 * z.fract() - 1.0).abs()
}

/// One pass of A. Genz's integrand over a shifted lattice, for a normal vector (`nu` none) or
/// Student's t with `nu` degrees of freedom.
fn batch(
    nu: Option<f64>,
    cho: &[f64],
    lo: &[f64],
    hi: &[f64],
    lattice: &Lattice,
    shift: &[f64],
) -> Result<f64> {
    let (n, len) = (lo.len(), lattice.samples);
    let scale: Option<Vec<f64>> = nu.map(|nu| {
        (0..len)
            .map(|k| match nu > 0.0 {
                true => (2.0 * gammaincinv(nu / 2.0, point(lattice.q[0], k, shift[0]))).sqrt(),
                false => 1.0,
            })
            .collect()
    });
    let mut y = zeros(n.saturating_sub(1).saturating_mul(len))?;
    let mut c = zeros(len)?;
    let mut dc = zeros(len)?;
    let mut pv = zeros(len)?;
    pv.fill(1.0);
    for i in 0..n {
        if i > 0 {
            // The first component of a lattice for t is that of the scale.
            let q = lattice.q[if nu.is_some() { i } else { i - 1 }];
            let row = &mut y[(i - 1) * len..i * len];
            for (k, y) in row.iter_mut().enumerate() {
                let x = ndtri(c[k] + point(q, k, shift[i]) * dc[k]);
                *y = match nu {
                    None => x.clamp(-1e100, 1e100),
                    Some(_) => x,
                };
            }
        }
        for k in 0..len {
            let s: f64 = (0..i).map(|j| cho[i * n + j] * y[j * len + k]).sum();
            let limit = |x: f64| match &scale {
                None => ndtr((x - s) / cho[i * n + i]),
                // Beyond nine standard deviations there is nothing left; NaN counts as above.
                // An infinite limit stays one for any scale, also for one of 0.
                Some(_) if x.is_infinite() => f64::from(x > 0.0),
                Some(r) => match x * r[k] - s {
                    z if z < -9.0 => 0.0,
                    z if z < 9.0 => ndtr(z),
                    _ => 1.0,
                },
            };
            c[k] = limit(lo[i]);
            dc[k] = limit(hi[i]) - c[k];
            pv[k] *= dc[k];
        }
    }
    Ok(pv.iter().sum::<f64>() / len as f64)
}

/// Integrates over ten shifted lattices: the estimate and its error.
fn round(
    nu: Option<f64>,
    cov: &[f64],
    low: &[f64],
    high: &[f64],
    lattices: &mut HashMap<usize, Lattice>,
    points: usize,
    uniforms: &mut Uniforms,
) -> Result<(f64, f64, usize)> {
    let n = low.len();
    let (cho, lo, hi) = permuted_cholesky(cov, low, high);
    let dim = if nu.is_some() { n } else { n - 1 };
    let size = (points / BATCHES).max(1);
    // ponytail: a gigabyte or two for each batch at most; more points would need them in blocks.
    if size.saturating_mul(n) > 1 << 28 {
        return Err(Error::Memory(format!(
            "Unable to integrate over {points} points"
        )));
    }
    if let Entry::Vacant(entry) = lattices.entry(size) {
        entry.insert(lattice(dim.max(1), size)?);
    }
    let lattice = &lattices[&size];
    let mut shifts = zeros(BATCHES * n)?;
    if !uniforms(&mut shifts) {
        return Err(Error::Runtime("the integration was interrupted".into()));
    }
    let mut means: Vec<Result<f64>> = (0..BATCHES).map(|_| Ok(0.0)).collect();
    let work = n
        .saturating_mul(n)
        .saturating_mul(lattice.samples)
        .saturating_mul(BATCHES);
    par::for_each(means.iter_mut().collect(), work, |j, mean| {
        *mean = batch(nu, &cho, &lo, &hi, lattice, &shifts[j * n..(j + 1) * n]);
    });
    let means = means.into_iter().collect::<Result<Vec<f64>>>()?;
    let (p, error) = estimate(&means);
    Ok((p, error, lattice.samples * BATCHES))
}

fn check(cov: &[f64], low: &[f64], high: &[f64]) -> Result<()> {
    let n = low.len();
    match n > 0 && high.len() == n && cov.len() == n * n {
        true => Ok(()),
        false => Err(Error::Value(
            "the limits and the matrix do not fit each other".into(),
        )),
    }
}

/// The probability that a normal vector of mean zero and covariance `cov` lies between `low` and
/// `high`, which may be infinite, and the estimated error of it.
///
/// One and two dimensions are computed; above that, lattices shifted by the numbers of
/// `uniforms` are refined until the error is at most `tolerance` or `max_points` are used.
pub fn normal_probability(
    cov: &[f64],
    low: &[f64],
    high: &[f64],
    tolerance: f64,
    max_points: usize,
    uniforms: &mut Uniforms,
) -> Result<(f64, f64)> {
    check(cov, low, high)?;
    let n = low.len();
    if low.iter().chain(high).chain(cov).any(|x| x.is_nan()) {
        return Ok((f64::NAN, f64::NAN));
    }
    if n == 1 {
        let s = cov[0].sqrt();
        let (a, b) = (low[0] / s, high[0] / s);
        // From the side where the two terms are small.
        let p = match a + b > 0.0 {
            true => ndtr(-a) - ndtr(-b),
            false => ndtr(b) - ndtr(a),
        };
        return Ok((p, 1e-15));
    }
    if n == 2 {
        return Ok((bivariate_box(low, high, cov), 1e-15));
    }
    let mut lattices = HashMap::new();
    let mut mi = max_points.min(n.saturating_mul(1000));
    let (mut p, mut error, mut used) = (0.0, 1.0, 0usize);
    while error > tolerance && used < max_points {
        mi = (SQRT_2 * mi as f64).round() as usize;
        let (pi, ei, ni) = round(None, cov, low, high, &mut lattices, mi, uniforms)?;
        used = used.saturating_add(ni);
        let weight = 1.0 / (1.0 + (ei / error) * (ei / error));
        p += weight * (pi - p);
        error = weight.sqrt() * ei;
    }
    Ok((p, error))
}

/// The probability that a Student's t vector of `df` degrees of freedom and shape matrix `shape`
/// lies between `low` and `high`, from `points` points of lattices shifted by the numbers of
/// `uniforms`, and the estimated error of it.
pub fn t_probability(
    df: f64,
    shape: &[f64],
    low: &[f64],
    high: &[f64],
    points: usize,
    uniforms: &mut Uniforms,
) -> Result<(f64, f64)> {
    check(shape, low, high)?;
    if df.is_nan() || low.iter().chain(high).chain(shape).any(|x| x.is_nan()) {
        return Ok((f64::NAN, f64::NAN));
    }
    let scale = df.sqrt().max(1.0);
    let low: Vec<f64> = low.iter().map(|x| x / scale).collect();
    let high: Vec<f64> = high.iter().map(|x| x / scale).collect();
    let (p, error, _) = round(
        Some(df),
        shape,
        &low,
        &high,
        &mut HashMap::new(),
        points,
        uniforms,
    )?;
    Ok((p, error))
}

/// A table of nonnegative counts with the sums of rows `rows` and of columns `columns`, drawn as
/// under independence by the algorithm of W. M. Patefield (AS 159, 1981). `uniform` gives numbers
/// of [0, 1).
///
/// The sums of `rows` and of `columns` must be equal, and there must be one of each.
pub fn patefield(
    rows: &[i64],
    columns: &[i64],
    uniform: &mut dyn FnMut() -> f64,
    table: &mut [i64],
) -> Result<()> {
    /// The most counts that one cell may try before the arithmetic is given up.
    const STEPS: u64 = 200_000_000;
    let (nr, nc) = (rows.len(), columns.len());
    let total: i64 = rows
        .iter()
        .try_fold(0i64, |a, &b| a.checked_add(b))
        .ok_or(Error::Overflow)?;
    let other = columns
        .iter()
        .try_fold(0i64, |a, &b| a.checked_add(b))
        .ok_or(Error::Overflow)?;
    if table.len() != nr * nc || total != other || rows.iter().chain(columns).any(|&x| x < 0) {
        return Err(Error::Value("the sums do not fit the table".into()));
    }
    table.fill(0);
    if total == 0 {
        return Ok(());
    }
    // The differences of the logarithms of factorials, of about `total * ln(total)` each, have few
    // digits left above this.
    if total > 1 << 40 {
        return Err(Error::Value(
            "the counts are too large for this algorithm".into(),
        ));
    }
    let lf = |k: i64| gammaln(k as f64 + 1.0);
    let too_large = || Error::Value("the search for a count did not end".into());
    // What is left of each column; the last one is never used.
    let mut left = columns.to_vec();
    let mut jc = total;
    for l in 0..nr - 1 {
        let mut ia = rows[l];
        if ia == 0 {
            continue;
        }
        let mut ic = jc;
        jc -= rows[l];
        for m in 0..nc - 1 {
            let id = left[m];
            let ie = ic;
            ic -= id;
            let ib = ie - ia;
            if columns[m] == 0 {
                continue;
            }
            let ii = ib - id;
            if ie == 0 {
                ia = 0;
                break;
            }
            let mut z = uniform();
            let mut steps = 0;
            let count = 'search: loop {
                let mut nlm = (ia as f64 * id as f64 / ie as f64 + 0.5).floor() as i64;
                let mut x = (lf(ia) + lf(ib) + lf(ic) + lf(id)
                    - lf(ie)
                    - lf(nlm)
                    - lf(id - nlm)
                    - lf(ia - nlm)
                    - lf(ii + nlm))
                .exp();
                if x >= z {
                    break nlm;
                }
                // Away from the most probable count, up and down in turn.
                let (mut total, mut y, mut nll) = (x, x, nlm);
                let (mut up, mut down) = (true, true);
                while up || down {
                    steps += 1;
                    if steps > STEPS {
                        return Err(too_large());
                    }
                    if up {
                        let j = (id - nlm) as f64 * (ia - nlm) as f64;
                        if j == 0.0 {
                            up = false;
                        } else {
                            nlm += 1;
                            x *= j / (nlm as f64 * (ii + nlm) as f64);
                            total += x;
                            if total >= z {
                                break 'search nlm;
                            }
                        }
                    }
                    if down {
                        let j = nll as f64 * (ii + nll) as f64;
                        if j == 0.0 {
                            down = false;
                        } else {
                            nll -= 1;
                            y *= j / ((id - nll) as f64 * (ia - nll) as f64);
                            total += y;
                            if total >= z {
                                break 'search nll;
                            }
                        }
                    }
                }
                // Rounding left the sum of all below `z`: draw among what there was.
                z = uniform() * total;
                steps += 1;
                if total <= 0.0 || total.is_nan() || steps > STEPS {
                    return Err(too_large());
                }
            };
            table[l * nc + m] = count;
            ia -= count;
            left[m] -= count;
        }
        table[l * nc + nc - 1] = ia;
    }
    // The last row is what is left of the columns.
    let last = (nr - 1) * nc;
    table[last..last + nc - 1].copy_from_slice(&left[..nc - 1]);
    let above: i64 = (0..nr - 1).map(|l| table[l * nc + nc - 1]).sum();
    table[last + nc - 1] = columns[nc - 1] - above;
    Ok(())
}

/// Rotates the symmetric matrix `m` of order `n`, whose trace is `n`, so that its diagonal
/// becomes ones and its eigenvalues stay (the Givens rotations of N. Bendel and M. R. Mickey,
/// as P. Davies and N. Higham give them).
pub fn unit_diagonal(m: &mut [f64], n: usize) {
    assert_eq!(m.len(), n * n, "the matrix is not of order n");
    for i in 0..n.saturating_sub(1) {
        let aii = m[i * n + i];
        if aii == 1.0 {
            continue;
        }
        // The first that is on the other side of 1, or the last if rounding left none.
        let j = (i + 1..n)
            .find(|&j| match aii > 1.0 {
                true => m[j * n + j] < 1.0,
                false => m[j * n + j] > 1.0,
            })
            .unwrap_or(n - 1);
        let (ajj, aij) = (m[j * n + j] - 1.0, m[i * n + j]);
        let (c, s) = if ajj == 0.0 {
            (0.0, 1.0)
        } else {
            let dd = (aij * aij - (aii - 1.0) * ajj).max(0.0).sqrt();
            let t = (aij + dd.copysign(aij)) / ajj;
            let c = 1.0 / (1.0 + t * t).sqrt();
            (c, if c == 0.0 { 1.0 } else { c * t })
        };
        for (a, b) in (0..n).map(|k| (i * n + k, j * n + k)) {
            (m[a], m[b]) = (c * m[a] - s * m[b], c * m[b] + s * m[a]);
        }
        for (a, b) in (0..n).map(|k| (k * n + i, k * n + j)) {
            (m[a], m[b]) = (c * m[a] - s * m[b], c * m[b] + s * m[a]);
        }
    }
}
