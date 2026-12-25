//! Stable distributions, and the studentized range.
//!
//! The stable density and distribution function are the integrals of J. P. Nolan, "Numerical
//! calculation of stable densities and distribution functions", Communications in Statistics:
//! Stochastic Models 13 (1997), in his parameterizations `S0` and `S1`.

// `!(x > 0.0)` is how a NaN is turned down here.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::f64::consts::{FRAC_2_PI, PI};

use super::continuous_kernel::Kernel;
use crate::special::{gammainc, gammaln, ndtr};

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
        // At index 1 and full skewness this is Landau's distribution or its mirror image,
        // which have their own, faster and more accurate, forms.
        if self.alpha == 1.0 && self.beta.abs() == 1.0 {
            let y = self.beta * x;
            let landau = super::numeric::Landau {};
            let point = Point {
                log_density: landau.log_density(y),
                below: landau.below(y),
                above: landau.above(y),
            };
            return if self.beta > 0.0 {
                point
            } else {
                point.swapped()
            };
        }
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
                    // `cos(alpha u - u + theta)`, which at `theta = pi / 2` is a sine that
                    // keeps a small `u`.
                    let second = if theta == PI / 2.0 {
                        ((1.0 - alpha) * u).sin()
                    } else {
                        ((alpha - 1.0) * u + theta).cos()
                    };
                    ((alpha * u).sin(), second.max(0.0))
                } else {
                    let first = (gap + alpha * v).sin();
                    (first, (gap + (alpha - 1.0) * v).sin().max(0.0))
                };
                constant + alpha / (alpha - 1.0) * (cosine / first).ln() + (second / cosine).ln()
            }
        };
        let rises = alpha <= 1.0;
        // `ln g` at the distance `p` from the end where `g` is smallest, `q` from the other.
        let at = |p: f64, q: f64| {
            let value = if rises { log_g(p, q) } else { log_g(q, p) };
            if value.is_nan() { f64::INFINITY } else { value }
        };
        let smallest = at(length * 1e-300, length).exp();
        // Where `g - smallest` passes these levels: `g` grows with `p`.
        let levels = [
            -36.0_f64, -24.0, -16.0, -10.0, -6.0, -3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 3.75,
        ];
        let mut marks = vec![0.0];
        for level in levels {
            let target = (smallest + level.exp()).ln();
            // Bisection over the logarithm of the distance from either end.
            let low_half = at(length / 2.0, length / 2.0) > target;
            let (mut a, mut b) = (-690.0_f64, (length / 2.0).ln());
            for _ in 0..60 {
                let middle = 0.5 * (a + b);
                let near = middle.exp();
                let value = if low_half {
                    at(near, length - near)
                } else {
                    at(length - near, near)
                };
                if (value > target) == low_half {
                    b = middle;
                } else {
                    a = middle;
                }
            }
            let p = if low_half { a.exp() } else { length - a.exp() };
            marks.push(p.max(*marks.last().expect("not empty")));
        }
        marks.push(length);
        // Each segment lies nearer to one end.
        marks.push(length / 2.0);
        marks.sort_by(f64::total_cmp);
        let rule = &super::numeric::RULE;
        // The integrals of `g exp(smallest - g)`, `exp(-g)` and `1 - exp(-g)`.
        let (mut peak, mut kept, mut lost) = (0.0, 0.0, 0.0);
        let mut add = |p: f64, q: f64, weight: f64| {
            let g = at(p, q).exp();
            if g < 800.0 + smallest {
                peak += weight * g * (smallest - g).exp();
            }
            kept += weight * (-g).exp();
            lost -= weight * (-g).exp_m1();
        };
        for pair in marks.windows(2) {
            let (from, to) = (pair[0], pair[1]);
            if !(to > from) {
                continue;
            }
            // A segment that spans orders of magnitude of the distance to an end is integrated
            // over the logarithm of that distance, in which the powers there are smooth.
            let (near, far) = (length - to, length - from);
            let lower = to <= length / 2.0;
            let (low, high, side) = if lower && from > 0.0 && to > 2.0 * from {
                (from.ln(), to.ln(), 1)
            } else if !lower && near > 0.0 && far > 2.0 * near {
                (near.ln(), far.ln(), 2)
            } else {
                (from, to, 0)
            };
            let count = if side == 0 {
                2.0
            } else {
                ((high - low) / 2.0).ceil().min(60.0)
            };
            let half = (high - low) / (2.0 * count);
            for part in 0..count as u32 {
                let middle = low + half * f64::from(2 * part + 1);
                for (z, w) in rule.0.iter().zip(&rule.1) {
                    let t = middle + half * z;
                    match side {
                        1 => add(t.exp(), length - t.exp(), w * half * t.exp()),
                        2 => add(length - t.exp(), t.exp(), w * half * t.exp()),
                        _ => add(t, length - t, w * half),
                    }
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

/// What is wanted of the range of `k` standard normal variables, or of the studentized one.
#[derive(Clone, Copy, PartialEq)]
enum Of {
    Density,
    Below,
    Above,
}

/// The density, or one of the tails, of the range of `k` standard normal variables at `r > 0`.
fn range(k: f64, r: f64, of: Of) -> f64 {
    let rule = &super::numeric::RULE;
    let phi = |z: f64| (-0.5 * z * z).exp() / (2.0 * PI).sqrt();
    // Over the least of the variables, `z`: the others lie in `(z, z + r)`.
    let integrand = |z: f64| {
        // The probabilities above `z` and above `z + r`.
        let (above, past) = (ndtr(-z), ndtr(-z - r));
        let between = if r < 1e-5 {
            // The difference cancels, and may be 0 to a negative power.
            r * phi(z + r / 2.0)
        } else if z < -r / 2.0 {
            ndtr(z + r) - ndtr(z)
        } else {
            above - past
        };
        match of {
            Of::Density => phi(z) * phi(z + r) * between.powf(k - 2.0) * (k - 1.0),
            Of::Below => phi(z) * between.powf(k - 1.0),
            Of::Above if above == 0.0 => 0.0,
            Of::Above => {
                phi(z) * above.powf(k - 1.0) * -((k - 1.0) * (-past / above).ln_1p()).exp_m1()
            }
        }
    };
    // The density of the least of `k` variables is negligible beyond these, and narrows as
    // `k` grows.
    let spread = (2.0 * k.ln()).max(0.0).sqrt();
    let (low, high) = (-9.0 - spread.min(30.0) - r.min(9.0), 9.0);
    let count = ((high - low) * (1.0 + spread.min(40.0) / 2.0) / 2.5).ceil();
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

impl StudentizedRange {
    /// The density, or one of the tails, at `q > 0`: the integral over `s`, the root of a
    /// chi-square variable over `df`, of that of the range at `q s`.
    fn at(&self, q: f64, of: Of) -> f64 {
        let StudentizedRange { k, df } = *self;
        if df.is_infinite() {
            return range(k, q, of);
        }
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
            for _ in 0..200 {
                if !(fall(direction * step) > -40.0) || step > 1e3 {
                    break;
                }
                step *= 1.5;
            }
            direction * step
        };
        // Below `q s = 1e-30` the range is surely greater; above `q s = 100` surely smaller.
        let least = -69.0 - q.ln();
        let low = reach(-1.0).max(least);
        let high = reach(1.0).min((100.0 + 2.0 * (2.0 * k.ln()).sqrt()).ln() - q.ln());
        let mut sum = 0.0;
        if high > low {
            let count = ((high - low) / 2.0).ceil().clamp(12.0, 1000.0);
            let step = (high - low) / count;
            for i in 0..count as u32 {
                let middle = low + step * (f64::from(i) + 0.5);
                for (z, w) in rule.0.iter().zip(&rule.1) {
                    let u = middle + 0.5 * step * z;
                    // Not as `q * s`, where `s` may underflow and the product not.
                    let r = (u + q.ln()).exp();
                    let weight = w * fall(u).exp();
                    sum += weight
                        * if of == Of::Density {
                            u.exp() * range(k, r, of)
                        } else {
                            range(k, r, of)
                        };
                }
            }
            sum *= step * constant.exp();
        }
        // The probability of an `s` below those of the integral.
        if of == Of::Above && low == least {
            let log_x = half.ln() + 2.0 * least;
            sum += if log_x < -46.0 {
                // `gammainc(half, x)` for an `x` that may underflow.
                (half * log_x - gammaln(half + 1.0)).exp()
            } else {
                gammainc(half, log_x.exp())
            };
        }
        sum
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
            self.at(x, Of::Density)
        }
    }
    fn below(&self, x: f64) -> f64 {
        // Each tail by its own integral where it is the smaller one.
        if x == f64::INFINITY {
            return 1.0;
        }
        let above = self.at(x, Of::Above);
        if above < 0.5 {
            (1.0 - above).clamp(0.0, 1.0)
        } else {
            self.at(x, Of::Below).clamp(0.0, 1.0)
        }
    }
    fn above(&self, x: f64) -> f64 {
        if x == f64::INFINITY {
            0.0
        } else {
            self.at(x, Of::Above).clamp(0.0, 1.0)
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
