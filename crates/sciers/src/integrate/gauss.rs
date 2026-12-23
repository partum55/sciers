//! Rules with fixed points: Gauss-Legendre and Newton-Cotes.

use faer::{Mat, Par};
use numers::{Array, Result};

use super::value;
use crate::linalg::factor::{Lu, Trans};
use crate::optimize::VectorFn;

/// The `n` points and weights of Gauss-Legendre quadrature on `[-1, 1]`, in ascending order.
pub fn gauss_legendre(n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if n == 0 {
        return Err(value("n must be a positive integer."));
    }
    let (mut x, mut w) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n.div_ceil(2) {
        // Newton's method, from an approximation that is good to a few digits.
        let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut slope = 0.0;
        for _ in 0..100 {
            // The Legendre polynomial of degree n and the one before it.
            let (mut p, mut before) = (1.0, 0.0);
            for k in 0..n {
                let k = k as f64;
                (p, before) = (((2.0 * k + 1.0) * z * p - k * before) / (k + 1.0), p);
            }
            slope = n as f64 * (z * p - before) / (z * z - 1.0);
            let step = p / slope;
            z -= step;
            if step.abs() <= 1e-15 {
                break;
            }
        }
        if 2 * i + 1 == n {
            z = 0.0;
        }
        (x[i], x[n - 1 - i]) = (-z, z);
        w[i] = 2.0 / ((1.0 - z * z) * slope * slope);
        w[n - 1 - i] = w[i];
    }
    Ok((x, w))
}

/// `scipy.integrate.fixed_quad`: the integral of `f` from `a` to `b` by Gauss-Legendre quadrature
/// with `n` points. `f` takes all of them at once.
pub fn fixed_quad(f: VectorFn<'_>, a: f64, b: f64, n: usize) -> Result<f64> {
    if a.is_infinite() || b.is_infinite() {
        return Err(value(
            "Gaussian quadrature is only available for finite limits.",
        ));
    }
    let (x, w) = gauss_legendre(n)?;
    let at = x.iter().map(|x| (b - a) * (x + 1.0) / 2.0 + a).collect();
    let y = f(&Array::from_vec(at, &[n])?)?;
    let y = crate::field::load::<f64>(&y, &[n])?;
    Ok((b - a) / 2.0 * w.iter().zip(y).map(|(w, y)| w * y).sum::<f64>())
}

/// `(na, da, weights, nb, db)`: the weights are `na / da` times these integers, and the error is
/// `nb / db`.
type Rule = (f64, f64, &'static [f64], f64, f64);

/// The rules of orders 1 to 14 with evenly spaced points.
const RULES: [Rule; 14] = [
    (1.0, 2.0, &[1.0, 1.0], -1.0, 12.0),
    (1.0, 3.0, &[1.0, 4.0, 1.0], -1.0, 90.0),
    (3.0, 8.0, &[1.0, 3.0, 3.0, 1.0], -3.0, 80.0),
    (2.0, 45.0, &[7.0, 32.0, 12.0, 32.0, 7.0], -8.0, 945.0),
    (
        5.0,
        288.0,
        &[19.0, 75.0, 50.0, 50.0, 75.0, 19.0],
        -275.0,
        12096.0,
    ),
    (
        1.0,
        140.0,
        &[41.0, 216.0, 27.0, 272.0, 27.0, 216.0, 41.0],
        -9.0,
        1400.0,
    ),
    (
        7.0,
        17280.0,
        &[751.0, 3577.0, 1323.0, 2989.0, 2989.0, 1323.0, 3577.0, 751.0],
        -8183.0,
        518400.0,
    ),
    (
        4.0,
        14175.0,
        &[
            989.0, 5888.0, -928.0, 10496.0, -4540.0, 10496.0, -928.0, 5888.0, 989.0,
        ],
        -2368.0,
        467775.0,
    ),
    (
        9.0,
        89600.0,
        &[
            2857.0, 15741.0, 1080.0, 19344.0, 5778.0, 5778.0, 19344.0, 1080.0, 15741.0, 2857.0,
        ],
        -4671.0,
        394240.0,
    ),
    (
        5.0,
        299376.0,
        &[
            16067.0, 106300.0, -48525.0, 272400.0, -260550.0, 427368.0, -260550.0, 272400.0,
            -48525.0, 106300.0, 16067.0,
        ],
        -673175.0,
        163459296.0,
    ),
    (
        11.0,
        87091200.0,
        &[
            2171465.0, 13486539.0, -3237113.0, 25226685.0, -9595542.0, 15493566.0, 15493566.0,
            -9595542.0, 25226685.0, -3237113.0, 13486539.0, 2171465.0,
        ],
        -2224234463.0,
        237758976000.0,
    ),
    (
        1.0,
        5255250.0,
        &[
            1364651.0,
            9903168.0,
            -7587864.0,
            35725120.0,
            -51491295.0,
            87516288.0,
            -87797136.0,
            87516288.0,
            -51491295.0,
            35725120.0,
            -7587864.0,
            9903168.0,
            1364651.0,
        ],
        -3012.0,
        875875.0,
    ),
    (
        13.0,
        402361344000.0,
        &[
            8181904909.0,
            56280729661.0,
            -31268252574.0,
            156074417954.0,
            -151659573325.0,
            206683437987.0,
            -43111992612.0,
            -43111992612.0,
            206683437987.0,
            -151659573325.0,
            156074417954.0,
            -31268252574.0,
            56280729661.0,
            8181904909.0,
        ],
        -2639651053.0,
        344881152000.0,
    ),
    (
        7.0,
        2501928000.0,
        &[
            90241897.0,
            710986864.0,
            -770720657.0,
            3501442784.0,
            -6625093363.0,
            12630121616.0,
            -16802270373.0,
            19534438464.0,
            -16802270373.0,
            12630121616.0,
            -6625093363.0,
            3501442784.0,
            -770720657.0,
            710986864.0,
            90241897.0,
        ],
        -3740727473.0,
        1275983280000.0,
    ),
];

/// `scipy.integrate.newton_cotes`: the weights of samples at `points`, from 0 to their number less
/// one, and the coefficient of the error. `even` says that the points are 0, 1, 2 and so on.
pub fn newton_cotes(points: &[f64], even: bool) -> Result<(Vec<f64>, f64)> {
    let n = points.len().saturating_sub(1);
    if n == 0 || points[0] != 0.0 || points[n] != n as f64 {
        return Err(value("The sample positions must start at 0 and end at N"));
    }
    if even && n <= RULES.len() {
        let (na, da, w, nb, db) = RULES[n - 1];
        return Ok((w.iter().map(|w| na * w / da).collect(), nb / db));
    }
    let y: Vec<f64> = points.iter().map(|x| x / n as f64).collect();
    let t: Vec<f64> = y.iter().map(|y| 2.0 * y - 1.0).collect();
    // The weights that integrate every power of t up to n exactly.
    let powers = Mat::from_fn(n + 1, n + 1, |i, j| t[j].powi(i as i32));
    let want = |i: usize| {
        if i.is_multiple_of(2) {
            2.0 / (i + 1) as f64
        } else {
            0.0
        }
    };
    let lu = Lu::new(powers.as_ref(), Par::Seq);
    let mut w = Mat::from_fn(n + 1, 1, |i, _| want(i));
    lu.solve(Trans::No, w.as_mut(), Par::Seq);
    for _ in 0..2 {
        // Refinement, as the matrix is ill-conditioned.
        let mut left = Mat::from_fn(n + 1, 1, |i, _| {
            want(i) - (0..=n).map(|j| powers[(i, j)] * w[(j, 0)]).sum::<f64>()
        });
        lu.solve(Trans::No, left.as_mut(), Par::Seq);
        for i in 0..=n {
            w[(i, 0)] += left[(i, 0)];
        }
    }
    let w: Vec<f64> = (0..=n).map(|i| w[(i, 0)] * n as f64 / 2.0).collect();
    let power = if even && n.is_multiple_of(2) {
        n + 2
    } else {
        n + 1
    };
    let exact = n as f64 / (power as f64 + 1.0);
    let sum: f64 = y
        .iter()
        .zip(&w)
        .map(|(y, w)| y.powi(power as i32) * w)
        .sum();
    let factorial: f64 = (1..=power).map(|k| (k as f64).ln()).sum();
    let scale = (power as f64 * (n as f64).ln() - factorial).exp();
    Ok((w, (exact - sum) * scale))
}
