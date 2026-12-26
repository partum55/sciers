//! The distributions of the test statistics that `special` does not have.

use std::f64::consts::PI;

use crate::special;

/// Which values of a statistic are against the hypothesis.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Alternative {
    /// Far from the middle of its distribution, on either side.
    #[default]
    TwoSided,
    /// Small ones.
    Less,
    /// Large ones.
    Greater,
}

impl Alternative {
    /// The p-value from the two tails at the statistic.
    pub(crate) fn pvalue(self, cdf: f64, sf: f64) -> f64 {
        match self {
            Self::Less => cdf,
            Self::Greater => sf,
            Self::TwoSided if cdf.is_nan() || sf.is_nan() => f64::NAN,
            Self::TwoSided => (2.0 * cdf.min(sf)).min(1.0),
        }
    }

    pub(crate) fn normal(self, z: f64) -> f64 {
        self.pvalue(special::ndtr(z), special::ndtr(-z))
    }

    pub(crate) fn t(self, t: f64, df: f64) -> f64 {
        self.pvalue(special::stdtr(df, t), special::stdtr(df, -t))
    }
}

/// `ln(n!) - ln(sqrt(2 pi n) (n / e)^n)`, the error of Stirling's formula.
pub(crate) fn stirling_error(n: f64) -> f64 {
    if n > 15.0 {
        let n2 = n * n;
        (1.0 / 12.0 - (1.0 / 360.0 - (1.0 / 1260.0 - 1.0 / (1680.0 * n2)) / n2) / n2) / n
    } else {
        special::gammaln(n + 1.0) - (n + 0.5) * n.ln() + n - 0.5 * (2.0 * PI).ln()
    }
}

/// `x ln(x / mean) + mean - x` without the cancellation.
fn deviance(x: f64, mean: f64) -> f64 {
    if (x - mean).abs() < 0.1 * (x + mean) {
        let v = (x - mean) / (x + mean);
        let mut s = (x - mean) * v;
        let mut term = 2.0 * x * v;
        for j in 1..1000 {
            term *= v * v;
            let next = s + term / f64::from(2 * j + 1);
            if next == s {
                break;
            }
            s = next;
        }
        s
    } else {
        x * (x / mean).ln() + mean - x
    }
}

/// The probability of `k` successes in `n` trials of probability `p`, by the saddle point form
/// of C. Loader, "Fast and accurate computation of binomial probabilities" (2000).
pub(crate) fn binomial_pmf(k: f64, n: f64, p: f64) -> f64 {
    if k < 0.0 || k > n {
        0.0
    } else if p <= 0.0 {
        f64::from(u8::from(k == 0.0))
    } else if p >= 1.0 {
        f64::from(u8::from(k == n))
    } else if k == 0.0 {
        (n * (-p).ln_1p()).exp()
    } else if k == n {
        (n * p.ln()).exp()
    } else {
        let log = stirling_error(n)
            - stirling_error(k)
            - stirling_error(n - k)
            - deviance(k, n * p)
            - deviance(n - k, n * (1.0 - p));
        log.exp() * (n / (2.0 * PI * k * (n - k))).sqrt()
    }
}

pub(crate) fn poisson_pmf(k: f64, mean: f64) -> f64 {
    if k < 0.0 {
        0.0
    } else if mean <= 0.0 {
        f64::from(u8::from(k == 0.0))
    } else if k == 0.0 {
        (-mean).exp()
    } else {
        (-stirling_error(k) - deviance(k, mean)).exp() / (2.0 * PI * k).sqrt()
    }
}

/// The number of marked items among `draws` taken from `marked` of them and `others`.
#[derive(Clone, Copy)]
pub(crate) struct Hypergeometric {
    pub marked: f64,
    pub others: f64,
    pub draws: f64,
}

impl Hypergeometric {
    pub(crate) fn support(self) -> (f64, f64) {
        (
            (self.draws - self.others).max(0.0),
            self.draws.min(self.marked),
        )
    }

    pub(crate) fn mode(self) -> f64 {
        ((self.draws + 1.0) * (self.marked + 1.0) / (self.marked + self.others + 2.0)).floor()
    }

    pub(crate) fn pmf(self, k: f64) -> f64 {
        let (low, high) = self.support();
        if k < low || k > high {
            return 0.0;
        }
        let total = self.marked + self.others;
        if total == 0.0 {
            return 1.0;
        }
        let p = self.draws / total;
        if p == 0.0 || p == 1.0 {
            return 1.0;
        }
        binomial_pmf(k, self.marked, p) * binomial_pmf(self.draws - k, self.others, p)
            / binomial_pmf(self.draws, total, p)
    }

    /// The sum of the probabilities from `k` towards one end, `step` being -1 or 1. The terms
    /// must not grow that way.
    fn tail(self, k: f64, step: f64) -> f64 {
        let (low, high) = self.support();
        let mut term = self.pmf(k);
        let mut sum = term;
        let mut i = k;
        while term > sum * 1e-17 {
            let next = i + step;
            if next < low || next > high {
                break;
            }
            // pmf(i + 1) / pmf(i)
            let up = |i: f64| {
                (self.marked - i) * (self.draws - i)
                    / ((i + 1.0) * (self.others - self.draws + i + 1.0))
            };
            term *= if step > 0.0 { up(i) } else { 1.0 / up(next) };
            sum += term;
            i = next;
        }
        sum
    }

    /// The probability of at most `k`.
    pub(crate) fn cdf(self, k: f64) -> f64 {
        let (low, high) = self.support();
        if k < low {
            0.0
        } else if k >= high {
            1.0
        } else if k < self.mode() {
            self.tail(k, -1.0)
        } else {
            1.0 - self.tail(k + 1.0, 1.0)
        }
    }

    /// The probability of more than `k`.
    pub(crate) fn sf(self, k: f64) -> f64 {
        let (low, high) = self.support();
        if k < low {
            1.0
        } else if k >= high {
            0.0
        } else if k >= self.mode() {
            self.tail(k + 1.0, 1.0)
        } else {
            1.0 - self.tail(k, -1.0)
        }
    }
}

/// `sf` of the two-sided Kolmogorov-Smirnov statistic of a sample of `n`, for the distance `d`.
///
/// The choice of the method, the matrix of Marsaglia, Tsang and Wang and the series of Pelz and
/// Good follow `scipy/stats/_ksstats.py`.
pub(crate) fn kolmogorov_sf(n: usize, d: f64) -> f64 {
    let nf = n as f64;
    if d.is_nan() || n == 0 {
        return f64::NAN;
    }
    let t = nf * d;
    if d >= 1.0 {
        0.0
    } else if t <= 0.5 {
        1.0
    } else if t <= 1.0 {
        // n! / n^n (2t - 1)^n
        let log = stirling_error(nf) + 0.5 * (2.0 * PI * nf).ln() - nf + nf * (2.0 * t - 1.0).ln();
        1.0 - log.exp()
    } else if t >= nf - 1.0 {
        2.0 * (1.0 - d).powf(nf)
    } else if d >= 0.5 {
        2.0 * special::smirnov(nf, d)
    } else {
        let square = t * d;
        let exact = if n <= 140 {
            square <= 4.0
        } else if square >= 370.0 {
            return 0.0;
        } else if square >= 2.2 {
            false
        } else {
            n <= 100_000 && nf * d.powf(1.5) <= 1.4
        };
        if exact {
            1.0 - kolmogorov_matrix(n, d)
        } else if n <= 140 || square >= 2.2 {
            2.0 * special::smirnov(nf, d)
        } else {
            pelz_good_sf(n, d)
        }
        .clamp(0.0, 1.0)
    }
}

fn product(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * m];
    for i in 0..m {
        for k in 0..m {
            let v = a[i * m + k];
            for (c, &b) in c[i * m..(i + 1) * m].iter_mut().zip(&b[k * m..(k + 1) * m]) {
                *c += v * b;
            }
        }
    }
    c
}

/// The cdf, for `n d` of at most a few hundred.
fn kolmogorov_matrix(n: usize, d: f64) -> f64 {
    let nd = n as f64 * d;
    let k = nd.ceil() as usize;
    let h = k as f64 - nd;
    let m = 2 * k - 1;
    let mut inverse_factorial = vec![1.0; m + 1];
    for i in 1..=m {
        inverse_factorial[i] = inverse_factorial[i - 1] / i as f64;
    }
    let mut first: Vec<f64> = (1..=m)
        .map(|i| (1.0 - h.powi(i as i32)) * inverse_factorial[i])
        .collect();
    first[m - 1] = (1.0 + (2.0 * h - 1.0).max(0.0).powi(m as i32) - 2.0 * h.powi(m as i32))
        * inverse_factorial[m];
    let mut base = vec![0.0; m * m];
    for row in 0..m {
        for column in 1..(row + 2).min(m) {
            base[row * m + column] = inverse_factorial[row + 1 - column];
        }
        base[row * m] = first[row];
    }
    for column in 0..m {
        base[(m - 1) * m + column] = first[m - 1 - column];
    }
    // The power by squaring, with the scale kept apart as a power of two.
    let scale = 2.0_f64.powi(256);
    let shrink = |a: &mut Vec<f64>, exponent: &mut i64| {
        if a[(k - 1) * m + k - 1].abs() > scale {
            a.iter_mut().for_each(|v| *v /= scale);
            *exponent += 256;
        }
    };
    let mut power: Vec<f64> = (0..m * m)
        .map(|i| f64::from(u8::from(i % (m + 1) == 0)))
        .collect();
    let (mut exponent, mut base_exponent, mut left) = (0_i64, 0_i64, n);
    while left > 0 {
        if left % 2 == 1 {
            power = product(&power, &base, m);
            exponent += base_exponent;
            shrink(&mut power, &mut exponent);
        }
        left /= 2;
        if left > 0 {
            base = product(&base, &base, m);
            base_exponent *= 2;
            shrink(&mut base, &mut base_exponent);
        }
    }
    let mut p = power[(k - 1) * m + k - 1];
    for i in 1..=n {
        p *= i as f64 / n as f64;
        if p.abs() < 1.0 / scale {
            p *= scale;
            exponent -= 256;
        }
    }
    p * 2.0_f64.powi(exponent.clamp(-2000, 2000) as i32)
}

/// The asymptotic series in powers of `1 / sqrt(n)`.
fn pelz_good_sf(n: usize, d: f64) -> f64 {
    let z = (n as f64).sqrt() * d;
    let (z2, z3, z4, z6) = (z * z, z.powi(3), z.powi(4), z.powi(6));
    let (pi2, pi4, pi6) = (PI * PI, PI.powi(4), PI.powi(6));
    let qlog = -pi2 / 8.0 / z2;
    if qlog < -708.0 {
        return 1.0;
    }
    let q = qlog.exp();
    let root = (2.0 * PI).sqrt();
    let last = (16.0 * z / PI).ceil() as i32;
    let mut term = [0.0; 4];
    for k in (1..=last).rev() {
        let m2 = f64::from(2 * k - 1).powi(2);
        let (m4, m6) = (m2 * m2, m2 * m2 * m2);
        let power = q.powi(8 * k);
        let coefficients = [
            1.0,
            -z2 + pi2 / 4.0 * m2,
            6.0 * z6
                + 2.0 * z4
                + (2.0 * z4 - 5.0 * z2) * pi2 / 4.0 * m2
                + pi4 * (1.0 - 2.0 * z2) / 16.0 * m4,
            -30.0 * z6 - 90.0 * z.powi(8)
                + pi2 * (135.0 * z4 - 96.0 * z6) / 4.0 * m2
                + pi4 * (-60.0 * z2 + 212.0 * z4) / 16.0 * m4
                + pi6 * (5.0 - 30.0 * z2) / 64.0 * m6,
        ];
        for (t, c) in term.iter_mut().zip(coefficients) {
            *t = *t * power + c;
        }
    }
    let divisors = [z, 6.0 * z4, 72.0 * z.powi(7), 6480.0 * z.powi(10)];
    for (t, divisor) in term.iter_mut().zip(divisors) {
        *t *= q * root / divisor;
    }
    let q = (-pi2 / 2.0 / z2).exp();
    let (mut second, mut third) = (0.0, 0.0);
    for k in (1..=last).rev() {
        let k2 = f64::from(k).powi(2);
        let kpi = PI * f64::from(k);
        let power = q.powf(k2);
        second += k2 * power;
        third += (3.0_f64.sqrt() * z + kpi) * (3.0_f64.sqrt() * z - kpi) * k2 * power;
    }
    term[2] -= second * pi2 * root / (36.0 * z3);
    term[3] += third * pi2 * root / (216.0 * z6);
    let n = n as f64;
    let cdf = term[0] + term[1] / n.sqrt() + term[2] / n + term[3] / n.powf(1.5);
    1.0 - cdf
}

/// The limit `V(x)` of the distribution function of the Cramér-von Mises statistic and the `psi_1(x)` of its
/// correction `psi_1(x) / n`, for `x` in `(0.001, 10)`: `V` is the series of T. W. Anderson and D. A. Darling (Ann.
/// Math. Statist. 23, 1952), and `psi_1` is (1.10) of S. Csörgő and J. J. Faraway (JRSS B 58, 1996).
fn cramer_von_mises_series(x: f64) -> (f64, f64) {
    let (mut limit, mut first, mut second) = (0.0, 0.0, 0.0);
    // Gamma(k + 1/2) / k!
    let mut c = PI.sqrt();
    // The terms fall as exp(-(4k + 1)^2 / (8x)): 16 are enough below x = 10.
    for k in 0..16 {
        let k = f64::from(k);
        // m = 4k + j, y = m^2 / (16x), and exp(-y) times K_{1/4}(y) and K_{3/4}(y).
        let at = |j: f64| {
            let m = 4.0 * k + j;
            let y = m * m / (16.0 * x);
            let e = (-y).exp();
            (m, y, e * special::kv(0.25, y), e * special::kv(0.75, y))
        };
        let (one, three, five) = (at(1.0), at(3.0), at(5.0));
        // m^(3/2) G(y) and m^(5/2) H(y) of the paper, with K_{5/4} = K_{3/4} + K_{1/4} / (2y).
        let g = |(m, _, a, b): (f64, f64, f64, f64)| -m * m.sqrt() * (a + b);
        let h =
            |(m, y, a, b): (f64, f64, f64, f64)| m * m * m.sqrt() * ((0.5 / y - 2.0) * a - 2.0 * b);
        limit += c * one.0.sqrt() * one.2;
        first += c * (k + 0.5) * (7.0 * g(one) + 16.0 * g(three) + 7.0 * g(five));
        second += c * (h(one) + 24.0 * (k + 0.5) * (k + 1.5) * h(five));
        c *= (k + 0.5) / (k + 1.0);
    }
    let pi = PI * PI.sqrt();
    let v = limit / (pi * x.sqrt());
    let psi =
        v / 12.0 + (first / (576.0 * x * x.sqrt()) + second / (2304.0 * x * x * x.sqrt())) / pi;
    (v, psi)
}

/// `sf` of the limit, as `n` grows, of the Cramér-von Mises statistic `omega^2`.
pub(crate) fn cramer_von_mises_sf(x: f64) -> f64 {
    cramer_von_mises_sf_n(x, f64::INFINITY)
}

/// `sf` of the Cramér-von Mises statistic of a sample of `n`: the limit with its term of order `1 / n`.
pub(crate) fn cramer_von_mises_sf_n(x: f64, n: f64) -> f64 {
    if x.is_nan() || n.is_nan() {
        f64::NAN
    } else if x <= (1.0 / (12.0 * n)).max(0.001) {
        // The statistic is at least 1 / (12n), and V(0.001) is below 1e-50.
        1.0
    } else if x >= (n / 3.0).min(10.0) {
        // It is at most n / 3, and the tail beyond 10 is below 1e-20.
        0.0
    } else {
        let (v, psi) = cramer_von_mises_series(x);
        (1.0 - v - psi / n).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cramer_von_mises() {
        // From the Laplace transforms (1.2) and (1.9) of Csörgő and Faraway, inverted with mpmath.
        for (x, limit, hundred) in [
            (0.05, 0.876_280_931_041_348_9, 0.877_346_608_260_920_6),
            (0.5, 0.039_833_217_565_607_6, 0.039_619_474_684_374_96),
            (2.0, 1.278_073_617_278_167e-5, 1.091_636_722_009_336e-5),
        ] {
            assert!((cramer_von_mises_sf(x) - limit).abs() < 1e-13);
            assert!((cramer_von_mises_sf_n(x, 100.0) - hundred).abs() < 1e-13);
        }
        assert_eq!(cramer_von_mises_sf_n(1.0 / 120.0, 10.0), 1.0);
        assert_eq!(cramer_von_mises_sf_n(10.0 / 3.0, 10.0), 0.0);
        assert!(cramer_von_mises_sf(f64::NAN).is_nan());
        assert!(cramer_von_mises_sf_n(1.0, f64::NAN).is_nan());
        for x in [
            f64::NEG_INFINITY,
            -1.0,
            0.0,
            5e-324,
            0.001_000_1,
            9.999_999,
            1e300,
            f64::INFINITY,
        ] {
            for n in [-1.0, 0.0, 1.0, 2.0, 1e308, f64::INFINITY] {
                assert!(
                    (0.0..=1.0).contains(&cramer_von_mises_sf_n(x, n)),
                    "{x} {n}"
                );
            }
        }
    }
}
