//! The distribution of Kolmogorov's two-sided statistic `D_n` of `n` points.
//!
//! This follows `_ksstats.py` of SciPy (see THIRD_PARTY.md), which chooses among the methods as
//! R. Simard and P. L'Ecuyer describe, "Computing the two-sided Kolmogorov-Smirnov
//! distribution", Journal of Statistical Software 39 (2011): the matrix of Durbin as Marsaglia,
//! Tsang and Wang compute it, Pomeranz's recursion, and the series of Pelz and Good.

use std::f64::consts::PI;

use crate::special::{kolmogi, smirnov};

/// `2^128`, by which the powers are scaled to stay in range.
const BIG: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;

/// `ln(n! / n^n)`, by Stirling's series.
fn log_factorial_over_power(n: f64) -> f64 {
    const COEFFICIENTS: [f64; 8] = [
        -2.955_065_359_477_124_2e-2,
        6.410_256_410_256_41e-3,
        -1.917_526_917_526_917_5e-3,
        8.417_508_417_508_417e-4,
        -5.952_380_952_380_953e-4,
        7.936_507_936_507_937e-4,
        -2.777_777_777_777_778e-3,
        8.333_333_333_333_333e-2,
    ];
    let r = 1.0 / n;
    let series = COEFFICIENTS.iter().fold(0.0, |sum, &c| sum * (r / n) + c);
    n.ln() / 2.0 - n + (2.0 * PI).ln() / 2.0 + r * series
}

/// The product of two square matrices of order `m`.
fn product(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * m];
    for i in 0..m {
        for k in 0..m {
            let factor = a[i * m + k];
            for j in 0..m {
                c[i * m + j] += factor * b[k * m + j];
            }
        }
    }
    c
}

/// `P(D_n < d)` by the power of Durbin's matrix, for `0.5 < n d` and `d < 1`.
fn matrix(n: u32, d: f64) -> f64 {
    let count = f64::from(n);
    let k = (count * d).ceil() as usize;
    let h = k as f64 - count * d;
    let m = 2 * k - 1;
    let (mut v, mut w) = (vec![0.0; m], vec![0.0; m]);
    let mut factor = 1.0;
    for j in 1..=m {
        w[j - 1] = factor;
        factor /= j as f64;
        v[j - 1] = (1.0 - h.powi(j as i32)) * factor;
    }
    let last = (2.0 * h - 1.0).max(0.0).powi(m as i32) - 2.0 * h.powi(m as i32);
    v[m - 1] = (1.0 + last) * factor;
    let mut base = vec![0.0; m * m];
    for i in 1..m {
        for row in i - 1..m {
            base[row * m + i] = w[row + 1 - i];
        }
    }
    for i in 0..m {
        base[i * m] = v[i];
        base[(m - 1) * m + i] = v[m - 1 - i];
    }
    let mut power: Vec<f64> = (0..m * m)
        .map(|i| f64::from(u8::from(i % (m + 1) == 0)))
        .collect();
    let centre = (k - 1) * (m + 1);
    let (mut scale, mut base_scale, mut left) = (0_i64, 0_i64, n);
    while left > 0 {
        if left % 2 == 1 {
            power = product(&power, &base, m);
            scale += base_scale;
        }
        base = product(&base, &base, m);
        base_scale *= 2;
        if base[centre].abs() > BIG {
            base.iter_mut().for_each(|x| *x /= BIG);
            base_scale += 128;
        }
        left /= 2;
    }
    let mut p = power[centre];
    for i in 1..=n {
        p = f64::from(i) * p / count;
        if p.abs() < 1.0 / BIG {
            p *= BIG;
            scale -= 128;
        }
    }
    p * 2.0_f64.powi(scale.clamp(-2000, 2000) as i32)
}

/// `P(D_n < x)` by Pomeranz's recursion of convolutions, for `n` of 140 at most.
fn pomeranz(n: i64, x: f64) -> f64 {
    let t = n as f64 * x;
    let whole = t.floor();
    let part = t - whole;
    let ll = whole as i64;
    let g = part.min(1.0 - part);
    let up = i64::from(part > 0.0);
    let round = i64::from(part > 0.5);
    let count = 2 * (ll as usize + 1);
    // `(c / n)^m / m!` for `c` of `g`, `2 g` and `1 - 2 g`.
    let powers = |c: f64| {
        let mut p = vec![1.0; count];
        for m in 1..count {
            p[m] = p[m - 1] * (c / n as f64) / m as f64;
        }
        p
    };
    let (once, twice, rest) = (powers(g), powers(2.0 * g), powers(1.0 - 2.0 * g));
    let range = |i: i64| {
        let (low, high) = if i == 0 {
            (-ll - up - 1, ll + up - 1)
        } else {
            let half = (i + 1) / 2;
            if (i + 1) % 2 != 0 {
                (half - 1 - ll - 1, half + ll + round - 1)
            } else if half == n + 1 {
                (n - ll - up - 1, n + ll + up - 1)
            } else {
                (half - 1 - ll - round - 1, half + ll - 1 + up - 1)
            }
        };
        ((low + 2).max(0), high.min(n))
    };
    let (mut row, mut next) = (vec![0.0; count], vec![0.0; count]);
    next[0] = 1.0;
    let (mut start, mut next_start) = (0_i64, 0_i64);
    let mut scale = 0_i32;
    let mut low = range(0).0;
    for i in 1..2 * n + 2 {
        let before = low;
        std::mem::swap(&mut row, &mut next);
        std::mem::swap(&mut start, &mut next_start);
        next.fill(0.0);
        let (first, high) = range(i);
        low = first;
        let step = if i == 1 || i == 2 * n + 1 {
            &once
        } else if i % 2 == 1 {
            &twice
        } else {
            &rest
        };
        let terms = high - before + 1;
        if terms > 0 {
            let terms = (terms as usize).min(count);
            let offset = (before - start) as usize;
            let skip = (low - before) as usize;
            for (j, value) in next
                .iter_mut()
                .enumerate()
                .take((high - low + 1).max(0) as usize)
            {
                let at = skip + j;
                *value = (0..terms.min(at + 1))
                    .filter(|s| at - s < terms)
                    .map(|s| row.get(offset + s).copied().unwrap_or(0.0) * step[at - s])
                    .sum();
            }
            let largest = next.iter().copied().fold(0.0, f64::max);
            if largest > 0.0 && largest < 1.0 / BIG {
                next.iter_mut().for_each(|x| *x *= BIG);
                scale -= 128;
            }
            next_start = start + low - before;
        }
    }
    let mut value = next.get((n - next_start) as usize).copied().unwrap_or(0.0);
    for m in 1..=n {
        if value.abs() > BIG {
            value /= BIG;
            scale += 128;
        }
        value *= m as f64;
    }
    value * 2.0_f64.powi(scale.clamp(-2000, 2000))
}

/// `P(D_n < x)`, or its complement if `upper`, by the series of Pelz and Good for large `n`.
fn pelz_good(n: f64, x: f64, upper: bool) -> f64 {
    let z = n.sqrt() * x;
    let (z2, z3, z4, z6) = (z * z, z.powi(3), z.powi(4), z.powi(6));
    let p2 = PI * PI;
    let (p4, p6) = (p2 * p2, p2 * p2 * p2);
    let log = -p2 / 8.0 / z2;
    if log < -708.0 {
        return if upper { 1.0 } else { 0.0 };
    }
    let q = log.exp();
    let k1 = (-z2, p2 / 4.0);
    let k2 = (
        6.0 * z6 + 2.0 * z4,
        (2.0 * z4 - 5.0 * z2) * p2 / 4.0,
        p4 * (1.0 - 2.0 * z2) / 16.0,
    );
    let k3 = (
        -30.0 * z6 - 90.0 * z.powi(8),
        p2 * (135.0 * z4 - 96.0 * z6) / 4.0,
        p4 * (-60.0 * z2 + 212.0 * z4) / 16.0,
        p6 * (5.0 - 30.0 * z2) / 64.0,
    );
    let top = (16.0 * z / PI).ceil() as u32;
    let mut k = [0.0; 4];
    for j in (1..=top).rev() {
        let m = f64::from(2 * j - 1);
        let (m2, m4, m6) = (m * m, m.powi(4), m.powi(6));
        let factor = q.powf(f64::from(8 * j));
        let terms = [
            1.0,
            k1.0 + k1.1 * m2,
            k2.0 + k2.1 * m2 + k2.2 * m4,
            k3.0 + k3.1 * m2 + k3.2 * m4 + k3.3 * m6,
        ];
        for (sum, term) in k.iter_mut().zip(terms) {
            *sum = *sum * factor + term;
        }
    }
    let root = (2.0 * PI).sqrt();
    let divisors = [z, 6.0 * z4, 72.0 * z.powi(7), 6480.0 * z.powi(10)];
    for (sum, divisor) in k.iter_mut().zip(divisors) {
        *sum *= q * root / divisor;
    }
    let q = (-p2 / 2.0 / z2).exp();
    let (mut second, mut third) = (0.0, 0.0);
    for j in (1..=top).rev() {
        let square = f64::from(j * j);
        let power = q.powf(square);
        let (a, b) = (3.0_f64.sqrt() * z, PI * f64::from(j));
        second += square * power;
        third += (a + b) * (a - b) * square * power;
    }
    k[2] += second * p2 * root / (-36.0 * z3);
    k[3] += third * p2 * root / (216.0 * z6);
    for (i, sum) in k.iter_mut().enumerate() {
        *sum /= n.powf(i as f64 / 2.0);
    }
    let sum: f64 = k.iter().sum();
    if upper { 1.0 - sum } else { sum }
}

/// `P(D_n < x)`, or `P(D_n >= x)` if `upper`, for a whole `n >= 1`.
pub(super) fn kolmogn(n: f64, x: f64, upper: bool) -> f64 {
    let from_below = |p: f64| if upper { 1.0 - p } else { p }.clamp(0.0, 1.0);
    let from_above = |q: f64| if upper { q } else { 1.0 - q }.clamp(0.0, 1.0);
    if x >= 1.0 {
        return from_below(1.0);
    }
    let t = n * x;
    if t <= 0.5 {
        return from_below(0.0);
    }
    if t <= 1.0 {
        return from_below(if n <= 140.0 {
            (1..=n as u32)
                .map(|i| f64::from(i) * (1.0 / n) * (2.0 * t - 1.0))
                .product()
        } else {
            (log_factorial_over_power(n) + n * (2.0 * t - 1.0).ln()).exp()
        });
    }
    if t >= n - 1.0 {
        return from_above(2.0 * (n * (-x).ln_1p()).exp());
    }
    if x >= 0.5 {
        return from_above(2.0 * smirnov(n, x));
    }
    let square = t * x;
    if n <= 140.0 {
        return if square <= 0.754_693 {
            from_below(matrix(n as u32, x))
        } else if square <= 4.0 {
            from_below(pomeranz(n as i64, x))
        } else {
            from_above(2.0 * smirnov(n, x))
        };
    }
    if upper {
        if square >= 370.0 {
            return 0.0;
        }
        if square >= 2.2 {
            return from_above(2.0 * smirnov(n, x));
        }
    }
    if square >= 18.0 {
        from_below(1.0)
    } else if n <= 1e5 && n * x.powf(1.5) <= 1.4 {
        from_below(matrix(n as u32, x))
    } else {
        pelz_good(n, x, upper).clamp(0.0, 1.0)
    }
}

/// The slope of [`kolmogn`] in `x`: a formula at the ends, else five points of the function.
pub(super) fn kolmogn_density(n: f64, x: f64) -> f64 {
    if x >= 1.0 || x <= 0.0 {
        return 0.0;
    }
    let t = n * x;
    if t <= 0.5 {
        return 0.0;
    }
    if t <= 1.0 {
        let product: f64 = if n <= 140.0 {
            (1..n as u32)
                .map(|i| f64::from(i) * (1.0 / n) * (2.0 * t - 1.0))
                .product()
        } else {
            (log_factorial_over_power(n) + (n - 1.0) * (2.0 * t - 1.0).ln()).exp()
        };
        return product * 2.0 * n * n;
    }
    if t >= n - 1.0 {
        return 2.0 * (1.0 - x).powf(n - 1.0) * n;
    }
    if x >= 0.5 {
        return 2.0 * crate::special::smirnov_density(n, x);
    }
    let h = (x / 65536.0).min(x - 1.0 / n).min(0.5 - x);
    let f = |i: f64| kolmogn(n, x + i * h, false);
    (f(-2.0) - 8.0 * f(-1.0) + 8.0 * f(1.0) - f(2.0)) / (12.0 * h)
}

/// The `x` with `P(D_n < x) = p` and `P(D_n >= x) = q = 1 - p`.
pub(super) fn kolmogni(n: f64, p: f64, q: f64) -> f64 {
    if p <= 0.0 {
        return 1.0 / n;
    }
    if q <= 0.0 {
        return 1.0;
    }
    let delta = ((p.ln() - crate::special::gammaln(n + 1.0)) / n).exp();
    if delta <= 1.0 / n {
        return (delta + 1.0 / n) / 2.0;
    }
    let x = -((q / 2.0).ln() / n).exp_m1();
    if x >= 1.0 - 1.0 / n {
        return x;
    }
    let start = (kolmogi(q) / n.sqrt()).min(1.0 - 1.0 / n);
    let short = |x: f64| {
        if p < 0.5 {
            kolmogn(n, x, false) - p
        } else {
            q - kolmogn(n, x, true)
        }
    };
    match crate::special::solve(short, 1.0 / n, 1.0, start) {
        crate::special::Solved::At(x) => x,
        _ => f64::NAN,
    }
}
