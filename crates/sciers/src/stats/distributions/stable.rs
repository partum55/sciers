//! Stable distributions, and the studentized range.
//!
//! The stable density and distribution function are the integrals of J. P. Nolan, "Numerical
//! calculation of stable densities and distribution functions", Communications in Statistics:
//! Stochastic Models 13 (1997), in his parameterizations `S0` and `S1`.

use std::f64::consts::{FRAC_2_PI, PI};

use super::continuous_kernel::Kernel;
use crate::special::{gammaln, ndtr};

/// A stable variable of scale 1 and location 0 in `S0`, of index `alpha` and skewness `beta`.
#[derive(Clone, Copy)]
struct Nolan {
    alpha: f64,
    beta: f64,
    zeta: f64,
    theta: f64,
}

/// The density and the two tails at a point.
struct Point {
    log_density: f64,
    below: f64,
    above: f64,
}

impl Nolan {
    fn new(alpha: f64, beta: f64) -> Nolan {
        // An index or a skewness this close to 1 or 0 gives the same values in `f64`, while the
        // general formulas cancel.
        let alpha = if (alpha - 1.0).abs() < 1e-7 {
            1.0
        } else {
            alpha
        };
        let beta = if alpha == 1.0 && beta.abs() < 1e-7 {
            0.0
        } else {
            beta
        };
        let zeta = if alpha == 1.0 {
            0.0
        } else {
            -beta * (PI * alpha / 2.0).tan()
        };
        let theta = if alpha == 1.0 {
            PI / 2.0
        } else if beta.abs() == 1.0 {
            if alpha < 1.0 {
                beta * PI / 2.0
            } else {
                -beta * PI * (2.0 - alpha) / (2.0 * alpha)
            }
        } else {
            (-zeta).atan() / alpha
        };
        Nolan {
            alpha,
            beta,
            zeta,
            theta,
        }
    }

    fn mirrored(self) -> Nolan {
        Nolan::new(self.alpha, -self.beta)
    }

    fn at(self, x: f64) -> Point {
        let Nolan {
            alpha,
            beta,
            zeta,
            theta,
        } = self;
        if x.is_infinite() {
            let below = if x > 0.0 { 1.0 } else { 0.0 };
            return Point {
                log_density: f64::NEG_INFINITY,
                below,
                above: 1.0 - below,
            };
        }
        if alpha == 2.0 {
            return Point {
                log_density: -x * x / 4.0 - (2.0 * PI.sqrt()).ln(),
                below: ndtr(x / 2.0_f64.sqrt()),
                above: ndtr(-x / 2.0_f64.sqrt()),
            };
        }
        if alpha == 1.0 && beta == 0.0 {
            let tail = 1.0_f64.atan2(x.abs()) / PI;
            return Point {
                log_density: -(PI * (1.0 + x * x)).ln(),
                below: if x < 0.0 { tail } else { 1.0 - tail },
                above: if x < 0.0 { 1.0 - tail } else { tail },
            };
        }
        if alpha == 1.0 && beta < 0.0 {
            return self.mirrored().at(-x).swapped();
        }
        if alpha != 1.0 {
            let distance = x - zeta;
            if distance.abs() <= 1e-12 * zeta.abs().max(1.0) {
                let below = 0.5 - theta / PI;
                return Point {
                    log_density: gammaln(1.0 + 1.0 / alpha) + theta.cos().ln()
                        - PI.ln()
                        - (zeta * zeta).ln_1p() / (2.0 * alpha),
                    below,
                    above: 1.0 - below,
                };
            }
            if distance < 0.0 {
                return self.mirrored().at(-x).swapped();
            }
        }
        self.integrals(x)
    }

    /// The integrals over the angle, for `x > zeta`, or `beta > 0` when `alpha` is 1.
    fn integrals(self, x: f64) -> Point {
        let Nolan {
            alpha,
            beta,
            zeta,
            theta,
        } = self;
        // The angle runs over `(-theta, pi / 2)`; `u` and `v` are its distances from the ends.
        let length = if alpha == 1.0 { PI } else { PI / 2.0 + theta };
        if !(length > 1e-15) {
            // All the mass is on the other side of `zeta`.
            let below = (0.5 - theta / PI).clamp(0.0, 1.0);
            return Point {
                log_density: f64::NEG_INFINITY,
                below,
                above: 1.0 - below,
            };
        }
        let constant = if alpha == 1.0 {
            -PI * x / (2.0 * beta) + FRAC_2_PI.ln()
        } else {
            alpha / (alpha - 1.0) * (x - zeta).ln() + (alpha * theta).cos().ln() / (alpha - 1.0)
        };
        // `pi - alpha * length`, which is 0 where the sines below vanish together.
        let gap = if alpha > 1.0 && beta == -1.0 {
            0.0
        } else {
            PI - alpha * length
        };
        // `ln g` of the angle that is `u` above the lower end and `v` below the upper one.
        let log_g = |u: f64, v: f64| {
            if alpha == 1.0 {
                let sine = u.min(v).sin();
                let cotangent = if u <= v {
                    -u.cos() / sine
                } else {
                    v.cos() / sine
                };
                let linear = if u <= v {
                    PI / 2.0 * (1.0 - beta) + beta * u
                } else {
                    PI / 2.0 * (1.0 + beta) - beta * v
                };
                constant + (linear / sine).ln() + linear * cotangent / beta
            } else {
                // `cos(angle)`, `sin(alpha u)` and `cos(alpha u - angle)`.
                let cosine = if theta == PI / 2.0 && u <= v {
                    u.sin()
                } else {
                    v.sin()
                };
                let (first, second) = if u <= v {
                    ((alpha * u).sin(), (alpha * u - (u - theta)).cos().max(0.0))
                } else {
                    let first = (gap + alpha * v).sin();
                    (first, (gap + (alpha - 1.0) * v).sin().max(0.0))
                };
                constant + alpha / (alpha - 1.0) * (cosine / first).ln() + (second / cosine).ln()
            }
        };
        let rises = alpha <= 1.0;
        // The point `p` from the end where `g` is smallest, and `ln g` there.
        let at = |p: f64| {
            let value = if rises {
                log_g(p, length - p)
            } else {
                log_g(length - p, p)
            };
            if value.is_nan() { f64::INFINITY } else { value }
        };
        let smallest = at(length * 1e-300).exp();
        // Where `g - smallest` passes these levels: `g` grows with `p`.
        let levels = [
            -36.0_f64, -24.0, -16.0, -10.0, -6.0, -3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 3.75,
        ];
        let mut marks = vec![0.0];
        for level in levels {
            let target = (smallest + level.exp()).ln();
            // Bisection over the logarithm of the distance from either end.
            let low_half = at(length / 2.0) > target;
            let (mut a, mut b) = (-690.0_f64, (length / 2.0).ln());
            for _ in 0..60 {
                let middle = 0.5 * (a + b);
                let p = if low_half {
                    middle.exp()
                } else {
                    length - middle.exp()
                };
                if (at(p) > target) == low_half {
                    b = middle;
                } else {
                    a = middle;
                }
            }
            let p = if low_half { a.exp() } else { length - a.exp() };
            marks.push(p.max(*marks.last().expect("not empty")));
        }
        marks.push(length);
        let rule = &super::numeric::RULE;
        // The integrals of `g exp(smallest - g)`, `exp(-g)` and `1 - exp(-g)`.
        let (mut peak, mut kept, mut lost) = (0.0, 0.0, 0.0);
        for pair in marks.windows(2) {
            let half = (pair[1] - pair[0]) / 4.0;
            if !(half > 0.0) {
                continue;
            }
            for part in [1.0, 3.0] {
                let middle = pair[0] + part * half;
                for (z, w) in rule.0.iter().zip(&rule.1) {
                    let g = at(middle + half * z).exp();
                    let weight = w * half;
                    if g < 800.0 + smallest {
                        peak += weight * g * (smallest - g).exp();
                    }
                    kept += weight * (-g).exp();
                    lost -= weight * (-g).exp_m1();
                }
            }
        }
        let factor = if alpha == 1.0 {
            1.0 / (2.0 * beta)
        } else {
            alpha / (PI * (alpha - 1.0).abs() * (x - zeta))
        };
        let log_density = factor.ln() + peak.ln() - smallest;
        // Each tail from the integral that has no difference in it.
        let (below, above) = if alpha > 1.0 {
            (1.0 - kept / PI, kept / PI)
        } else if alpha == 1.0 {
            (kept / PI, lost / PI)
        } else {
            (0.5 - theta / PI + kept / PI, lost / PI)
        };
        Point {
            log_density,
            below: below.clamp(0.0, 1.0),
            above: above.clamp(0.0, 1.0),
        }
    }
}

impl Point {
    fn swapped(self) -> Point {
        Point {
            log_density: self.log_density,
            below: self.above,
            above: self.below,
        }
    }
}

distribution!(
    /// The stable distribution of index `0 < alpha <= 2` and skewness `-1 <= beta <= 1`, in
    /// Nolan's parameterization `S1`.
    LevyStable { alpha, beta }
);

distribution!(
    /// The stable distribution in Nolan's parameterization `S0`, which is continuous in the
    /// index at 1.
    LevyStableS0 { alpha, beta }
);

fn stable_valid(alpha: f64, beta: f64) -> bool {
    alpha > 0.0 && alpha <= 2.0 && (-1.0..=1.0).contains(&beta)
}

impl LevyStable {
    /// The point of `S0` that the point `x` of `S1` is.
    fn at(&self, x: f64) -> Point {
        let nolan = Nolan::new(self.alpha, self.beta);
        nolan.at(x + nolan.zeta)
    }
}

impl Kernel for LevyStable {
    fn valid(&self) -> bool {
        stable_valid(self.alpha, self.beta)
    }
    fn density(&self, x: f64) -> f64 {
        self.at(x).log_density.exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        self.at(x).log_density
    }
    fn below(&self, x: f64) -> f64 {
        self.at(x).below
    }
    fn above(&self, x: f64) -> f64 {
        self.at(x).above
    }
}

impl Kernel for LevyStableS0 {
    fn valid(&self) -> bool {
        stable_valid(self.alpha, self.beta)
    }
    fn density(&self, x: f64) -> f64 {
        self.log_density(x).exp()
    }
    fn log_density(&self, x: f64) -> f64 {
        Nolan::new(self.alpha, self.beta).at(x).log_density
    }
    fn below(&self, x: f64) -> f64 {
        Nolan::new(self.alpha, self.beta).at(x).below
    }
    fn above(&self, x: f64) -> f64 {
        Nolan::new(self.alpha, self.beta).at(x).above
    }
}

distribution!(
    /// The studentized range: the range of `k > 1` standard normal variables over an
    /// independent root of a chi-square variable of `df > 0` degrees of freedom over `df`.
    StudentizedRange { k, df }
);

/// The density, or the upper tail, of the range of `k` standard normal variables at `r > 0`.
fn range(k: f64, r: f64, density: bool) -> f64 {
    let rule = &super::numeric::RULE;
    let phi = |z: f64| (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
    // Over the least of the variables, `z`: the others lie in `(z, z + r)`.
    let integrand = |z: f64| {
        // The probabilities above `z` and above `z + r`.
        let (above, past) = (ndtr(-z), ndtr(-z - r));
        let between = if z < -r / 2.0 {
            ndtr(z + r) - ndtr(z)
        } else {
            above - past
        };
        if density {
            phi(z) * phi(z + r) * between.powf(k - 2.0) * (k - 1.0)
        } else if above == 0.0 {
            0.0
        } else {
            phi(z) * above.powf(k - 1.0) * -((k - 1.0) * (-past / above).ln_1p()).exp_m1()
        }
    };
    // The density of the least of `k` variables is negligible beyond these.
    let (low, high) = (-9.0 - (2.0 * k.ln()).sqrt().min(30.0) - r.min(9.0), 9.0);
    let count = ((high - low) / 1.5).ceil();
    let step = (high - low) / count;
    let mut sum = 0.0;
    for i in 0..count as u32 {
        let middle = low + step * (f64::from(i) + 0.5);
        for (z, w) in rule.0.iter().zip(&rule.1) {
            sum += w * integrand(middle + 0.5 * step * z);
        }
    }
    k * sum * 0.5 * step
}

/// The integral of `f(s)` against the density of `s = sqrt(chi2(df) / df)`.
fn over_scale(df: f64, f: impl Fn(f64) -> f64) -> f64 {
    let rule = &super::numeric::RULE;
    let half = df / 2.0;
    // `ln(half^half exp(-half) / gamma(half))`, without the difference of the large terms.
    let constant = if half < 1e4 {
        half * half.ln() - half - gammaln(half)
    } else {
        0.5 * (half / (2.0 * PI)).ln() - 1.0 / (12.0 * half)
    };
    // In `u = ln s` the logarithm of the density is `df (u - (exp(2 u) - 1) / 2)`, which has
    // fallen by 40 at these points.
    let fall = |u: f64| df * (u - 0.5 * (2.0 * u).exp_m1());
    let reach = |direction: f64| {
        let mut step = 1.0 / (2.0 * df).sqrt();
        while fall(direction * step) > -40.0 && step < 1e6 {
            step *= 1.5;
        }
        direction * step
    };
    let (low, high) = (reach(-1.0), reach(1.0));
    let mut sum = 0.0;
    for (from, to) in [(low, 0.0), (0.0, high)] {
        let step = (to - from) / 8.0;
        for i in 0..8 {
            let middle = from + step * (f64::from(i) + 0.5);
            for (z, w) in rule.0.iter().zip(&rule.1) {
                let u = middle + 0.5 * step * z;
                sum += w * 0.5 * step * fall(u).exp() * f(u.exp());
            }
        }
    }
    2.0 * constant.exp() * sum
}

impl StudentizedRange {
    /// The upper tail, or the density, at `q`.
    fn at(&self, q: f64, density: bool) -> f64 {
        let StudentizedRange { k, df } = *self;
        if df.is_infinite() {
            range(k, q, density)
        } else if density {
            over_scale(df, |s| s * range(k, q * s, true))
        } else {
            over_scale(df, |s| range(k, q * s, false))
        }
    }
}

impl Kernel for StudentizedRange {
    fn valid(&self) -> bool {
        self.k > 1.0 && self.df > 0.0 && self.k.is_finite()
    }
    fn bounds(&self) -> (f64, f64) {
        (0.0, f64::INFINITY)
    }
    fn density(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            0.0
        } else {
            self.at(x, true)
        }
    }
    fn below(&self, x: f64) -> f64 {
        (1.0 - self.above(x)).clamp(0.0, 1.0)
    }
    fn above(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            0.0
        } else {
            self.at(x, false).clamp(0.0, 1.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_cases() {
        // Levy's distribution is stable of index 1/2 and skewness 1.
        let levy = Nolan::new(0.5, 1.0);
        for x in [0.01, 0.5, 3.0, 1e4] {
            let point = levy.at(x + levy.zeta);
            let density = (-0.5 / x).exp() / (2.0 * PI * x * x * x).sqrt();
            assert!((point.log_density.exp() / density - 1.0).abs() < 1e-9);
            let below = crate::special::erfc((0.5 / x).sqrt());
            assert!((point.below / below - 1.0).abs() < 1e-9);
        }
    }
}
