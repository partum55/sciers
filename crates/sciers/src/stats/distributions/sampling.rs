//! Generators of random numbers for one distribution, set up from its probabilities, density or
//! distribution function: the methods of UNU.RAN that `scipy.stats.sampling` has.
//!
//! None of them draws random numbers: they turn uniform numbers in `[0, 1)` into values of the
//! distribution.
//!
//! ```
//! use sciers::stats::distributions::sampling::GuideTable;
//!
//! let table = GuideTable::new(&[0.25, 0.5, 0.25], 1.0)?;
//! assert_eq!([table.ppf(0.1), table.ppf(0.5), table.ppf(0.9)], [0, 1, 2]);
//! # Ok::<(), sciers::Error>(())
//! ```

use numers::{Error, Result};

/// A function of one number that can fail, such as a density.
pub type Fun<'a> = dyn FnMut(f64) -> Result<f64> + 'a;

/// An error of a method, with the code that UNU.RAN gives it.
fn fail<T>(code: u32, message: &str) -> Result<T> {
    Err(Error::Runtime(format!("{code} : {message}")))
}

/// The density at `x`, which must be a finite number of at least zero.
fn density(pdf: &mut Fun<'_>, x: f64) -> Result<f64> {
    let y = pdf(x)?;
    if y >= 0.0 && y.is_finite() {
        Ok(y)
    } else {
        fail(50, "the density is negative, infinite or NaN")
    }
}

/// The density at `x`, at a pole taken a little further towards `inside`.
fn density_near(pdf: &mut Fun<'_>, x: f64, inside: f64) -> Result<f64> {
    let y = pdf(x)?;
    if y == f64::INFINITY {
        let step = (x.abs() * f64::EPSILON).max(1e-30) * 4.0;
        return density(pdf, x + step.copysign(inside - x));
    }
    if y >= 0.0 {
        Ok(y)
    } else {
        fail(50, "the density is negative or NaN")
    }
}

/// Probabilities of `0, 1, ...` as finite numbers of at least zero, and their sum.
fn total(weights: &[f64]) -> Result<f64> {
    if weights.iter().any(|&p| !(p >= 0.0 && p.is_finite())) {
        return fail(50, "probability < 0");
    }
    let sum: f64 = weights.iter().sum();
    if !(sum > 0.0 && sum.is_finite()) {
        return fail(50, "the probabilities have no finite positive sum");
    }
    Ok(sum)
}

/// The most entries a table may have.
const MOST: usize = 1 << 27;

fn table_size(n: usize, factor: f64) -> Result<usize> {
    let size = (n as f64 * factor).ceil();
    if size > MOST as f64 {
        return Err(Error::Memory("the table does not fit in memory".into()));
    }
    Ok((size as usize).max(n))
}

/// Walker's alias method with an urn of `urn_factor` times as many entries as there are
/// probabilities, after UNU.RAN's `DAU`.
#[derive(Clone, Debug)]
pub struct AliasTable {
    keep: Vec<f64>,
    other: Vec<usize>,
}

impl AliasTable {
    /// A table for the relative probabilities of `0, 1, ...`; a factor below 1 counts as 1.
    pub fn new(probabilities: &[f64], urn_factor: f64) -> Result<Self> {
        let sum = total(probabilities)?;
        let size = table_size(probabilities.len(), urn_factor.max(1.0))?;
        let mut keep: Vec<f64> = probabilities
            .iter()
            .map(|p| p / sum * size as f64)
            .collect();
        keep.resize(size, 0.0);
        let mut other: Vec<usize> = (0..size).collect();
        let (mut small, mut large): (Vec<usize>, Vec<usize>) =
            (0..size).partition(|&i| keep[i] < 1.0);
        while let (Some(&s), Some(&l)) = (small.last(), large.last()) {
            small.pop();
            other[s] = l;
            keep[l] -= 1.0 - keep[s];
            if keep[l] < 1.0 {
                large.pop();
                small.push(l);
            }
        }
        // What is left differs from 1 by rounding.
        for i in large {
            keep[i] = 1.0;
        }
        for i in small {
            if i < probabilities.len() && probabilities[i] > 0.0 {
                keep[i] = 1.0;
            }
        }
        Ok(AliasTable { keep, other })
    }

    /// The value for one uniform number.
    pub fn sample(&self, u: f64) -> usize {
        let scaled = u * self.keep.len() as f64;
        let i = (scaled as usize).min(self.keep.len() - 1);
        if scaled - (i as f64) < self.keep[i] {
            i
        } else {
            self.other[i]
        }
    }
}

/// Inversion of a distribution of `0, 1, ...` with a guide table, after UNU.RAN's `DGT`.
#[derive(Clone, Debug)]
pub struct GuideTable {
    cumulative: Vec<f64>,
    guide: Vec<usize>,
}

impl GuideTable {
    /// A table for the relative probabilities of `0, 1, ...`; with a factor of 0 the search
    /// starts at 0.
    pub fn new(probabilities: &[f64], guide_factor: f64) -> Result<Self> {
        let sum = total(probabilities)?;
        let mut running = 0.0;
        let cumulative: Vec<f64> = probabilities
            .iter()
            .map(|p| {
                running += p;
                running / sum
            })
            .collect();
        let size = if guide_factor > 0.0 {
            table_size(probabilities.len(), guide_factor)?
        } else {
            1
        };
        let mut i = 0;
        let guide = (0..size)
            .map(|k| {
                while i + 1 < cumulative.len() && cumulative[i] <= k as f64 / size as f64 {
                    i += 1;
                }
                i
            })
            .collect();
        Ok(GuideTable { cumulative, guide })
    }

    /// The smallest value whose distribution function is at least `u`.
    pub fn ppf(&self, u: f64) -> usize {
        let k = ((u * self.guide.len() as f64) as usize).min(self.guide.len() - 1);
        let mut i = self.guide[k];
        while i > 0 && self.cumulative[i - 1] >= u {
            i -= 1;
        }
        while i + 1 < self.cumulative.len() && self.cumulative[i] < u {
            i += 1;
        }
        i
    }
}

/// Gauss-Legendre quadrature of five points over `[a, b]`, which does not take the density at the
/// ends, where it may have a pole.
fn gauss(pdf: &mut Fun<'_>, a: f64, b: f64) -> Result<f64> {
    const NODES: [(f64, f64); 5] = [
        (-0.906_179_845_938_664, 0.236_926_885_056_189_1),
        (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.0, 0.568_888_888_888_888_9),
        (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
        (0.906_179_845_938_664, 0.236_926_885_056_189_1),
    ];
    let (middle, half) = (a / 2.0 + b / 2.0, b / 2.0 - a / 2.0);
    let mut sum = 0.0;
    for (node, weight) in NODES {
        // Next to a pole a node can round to it.
        sum += weight * density_near(pdf, middle + half * node, middle)?;
    }
    Ok(half * sum)
}

/// The integral of the density over `[a, b]`, halving until the error is at most `tolerance`.
fn integral(pdf: &mut Fun<'_>, a: f64, b: f64, tolerance: f64) -> Result<f64> {
    if a == b {
        return Ok(0.0);
    }
    let whole = gauss(pdf, a, b)?;
    // A bound on the work: a density that no halving makes smooth gets a rougher value.
    let mut halvings = 2000;
    // Deep enough for a pole at an end. Every part gets the whole tolerance, as there are few.
    refine(pdf, (a, b), whole, tolerance, 400, &mut halvings)
}

fn refine(
    pdf: &mut Fun<'_>,
    (a, b): (f64, f64),
    whole: f64,
    tolerance: f64,
    depth: u32,
    halvings: &mut u32,
) -> Result<f64> {
    let middle = a / 2.0 + b / 2.0;
    let left = gauss(pdf, a, middle)?;
    let right = gauss(pdf, middle, b)?;
    let halves = left + right;
    // The densities have rounding errors, below which halving does not help.
    if (halves - whole).abs() <= tolerance.max(1e-13 * halves) || depth == 0 || *halvings == 0 {
        return Ok(halves);
    }
    *halvings -= 1;
    Ok(
        refine(pdf, (a, middle), left, tolerance, depth - 1, halvings)?
            + refine(pdf, (middle, b), right, tolerance, depth - 1, halvings)?,
    )
}

/// An estimate of the probability beyond `x` in the direction `sign`, from the density and its
/// local concavity (Hörmann, Leydold and Derflinger).
fn tail(pdf: &mut Fun<'_>, x: f64, sign: f64, bound: f64) -> Result<f64> {
    let y = density(pdf, x)?;
    if y == 0.0 {
        return Ok(0.0);
    }
    // Not beyond the domain.
    let h = (x.abs().max(1.0) * 1e-5).min((bound - x).abs() / 2.0);
    let (ahead, behind) = (density(pdf, x + h)?, density(pdf, x - h)?);
    let slope = (ahead - behind) / (2.0 * h);
    if slope * sign >= 0.0 {
        return Ok(f64::INFINITY);
    }
    let curve = (ahead - 2.0 * y + behind) / (h * h);
    let concavity = (1.0 - y * curve / (slope * slope)).clamp(-0.9, 10.0);
    Ok(y * y / slope.abs() / (1.0 + concavity))
}

/// The point between `center` and `bound` beyond which the probability is about `target`.
fn cut(pdf: &mut Fun<'_>, center: f64, bound: f64, sign: f64, target: f64) -> Result<f64> {
    let (mut inner, mut step) = (center, 1.0);
    for _ in 0..1100 {
        let x = center + sign * step;
        if sign * (x - bound) >= 0.0 {
            return Ok(bound);
        }
        if !x.is_finite() {
            break;
        }
        if tail(pdf, x, sign, bound)? <= target {
            let mut outer = x;
            for _ in 0..60 {
                let middle = inner / 2.0 + outer / 2.0;
                if tail(pdf, middle, sign, bound)? <= target {
                    outer = middle;
                } else {
                    inner = middle;
                }
            }
            return Ok(outer);
        }
        inner = x;
        step *= 2.0;
    }
    fail(62, "cannot find where the tail of the distribution ends")
}

/// The integral from `center` to `end` over stretches that double, so that no peak is missed.
fn stretches(pdf: &mut Fun<'_>, center: f64, end: f64, tolerance: f64) -> Result<f64> {
    let sign = (end - center).signum();
    // Tiny at first: a narrow peak at the center is not stepped over.
    let (mut from, mut width, mut sum) = (center, 2.0_f64.powi(-40), 0.0);
    while sign * (end - from) > 0.0 {
        let mut to = from + sign * width;
        if sign * (to - end) > 0.0 || !to.is_finite() {
            to = end;
        }
        sum += integral(pdf, from.min(to), from.max(to), tolerance)?;
        from = to;
        width *= 2.0;
    }
    Ok(sum)
}

/// Points inside the domain where a density that is zero at `center` may not be.
fn around(center: f64, domain: (f64, f64)) -> impl Iterator<Item = f64> {
    let width = domain.1 - domain.0;
    let parts = [0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875];
    let inside = parts
        .into_iter()
        .filter(move |_| width.is_finite())
        .map(move |part| domain.0 + width * part);
    let out = (0..1000).flat_map(move |k| {
        let step = 2.0_f64.powi(k / 2 * if k % 2 == 0 { 1 } else { -1 });
        [center + step, center - step]
    });
    inside
        .chain(out)
        .filter(move |&x| x > domain.0 && x < domain.1)
}

/// Where both tails of the density are cut.
fn cuts(pdf: &mut Fun<'_>, center: f64, domain: (f64, f64), target: f64) -> Result<(f64, f64)> {
    let low = cut(pdf, center, domain.0, -1.0, target)?;
    Ok((low, cut(pdf, center, domain.1, 1.0, target)?))
}

/// The integral of the density between the cuts.
fn area(pdf: &mut Fun<'_>, center: f64, ends: (f64, f64), tolerance: f64) -> Result<f64> {
    let below = stretches(pdf, center, ends.0, tolerance)?.abs();
    Ok(below + stretches(pdf, center, ends.1, tolerance)?)
}

/// A stretch of the domain of a [`Pinv`] with its polynomial.
#[derive(Clone, Debug)]
struct Piece {
    start: f64,
    end: f64,
    /// The probability before the piece.
    below: f64,
    nodes: Vec<f64>,
    coefficients: Vec<f64>,
}

impl Piece {
    /// The point with the probability `v` between it and the start, by Newton's formula.
    fn invert(&self, v: f64) -> f64 {
        let last = self.coefficients.len() - 1;
        let mut p = self.coefficients[last];
        for k in (0..last).rev() {
            p = p * (v - self.nodes[k]) + self.coefficients[k];
        }
        self.start + p
    }
}

/// Numerical inversion by interpolation of the inverse distribution function, with the
/// probabilities integrated from the density (Derflinger, Hörmann and Leydold 2010), after
/// UNU.RAN's `PINV`.
#[derive(Clone, Debug)]
pub struct Pinv {
    pieces: Vec<Piece>,
    total: f64,
    domain: (f64, f64),
    tolerance: f64,
}

/// Makes the polynomials of a [`Pinv`] over the stretches from one point to another, starting
/// with a stretch of length `first`.
fn march(
    pdf: &mut Fun<'_>,
    (from, to): (f64, f64),
    first: f64,
    chebyshev: &[f64],
    tolerance: f64,
    pieces: &mut Vec<Piece>,
) -> Result<()> {
    let order = chebyshev.len() - 1;
    let sign = if to < from { -1.0 } else { 1.0 };
    let (mut at, mut width) = (from, first);
    let mut tries = 0_usize;
    while sign * (to - at) > 0.0 {
        tries += 1;
        if tries > 1_000_000 || pieces.len() >= 1_000_000 {
            return fail(
                67,
                "too many intervals are needed; use a larger u_resolution",
            );
        }
        // Never too short to move on.
        width = width
            .max(at.abs() * 4.0 * f64::EPSILON)
            .max(f64::MIN_POSITIVE);
        let mut next = at + sign * width;
        if sign * (next - to) >= 0.0 || !next.is_finite() {
            next = to;
        }
        let (x, end) = (at.min(next), at.max(next));
        let h = end - x;
        // Too short to halve: taken as it is.
        // Only beside zero can a stretch be far shorter than the distance from it, as at a pole.
        let shortest = h <= (x.abs().max(end.abs()) * 1e-13).max(1e-290);
        let mut points = vec![0.0; order + 1];
        let mut mass = vec![0.0; order + 1];
        let mut empty = false;
        for j in 1..=order {
            points[j] = if j == order { h } else { h * chebyshev[j] };
            let part = integral(pdf, x + points[j - 1], x + points[j], 0.01 * tolerance)?;
            empty |= part <= 0.0;
            mass[j] = mass[j - 1] + part;
        }
        // Probability that is lost in the error anyway, as before a steep rise, is left out: no
        // polynomial inverts it well.
        if mass[order] <= 0.05 * tolerance {
            at = next;
            width = h * 2.0;
            continue;
        }
        if empty {
            if !shortest {
                width = h / 2.0;
                continue;
            }
            // Keep the nodes at which the probability grows.
            let mut kept = 1;
            for j in 1..=order {
                if mass[j] > mass[kept - 1] {
                    (mass[kept], points[kept]) = (mass[j], points[j]);
                    kept += 1;
                }
            }
            mass.truncate(kept);
            points.truncate(kept);
        }
        let mut coefficients = points.clone();
        for k in 1..coefficients.len() {
            for j in (k..coefficients.len()).rev() {
                coefficients[j] = (coefficients[j] - coefficients[j - 1]) / (mass[j] - mass[j - k]);
            }
        }
        let piece = Piece {
            start: x,
            end,
            below: 0.0,
            nodes: mass,
            coefficients,
        };
        let mut worst = 0.0_f64;
        if !shortest {
            for j in 0..piece.nodes.len() - 1 {
                let v = piece.nodes[j] / 2.0 + piece.nodes[j + 1] / 2.0;
                let (guess, low, high) = (piece.invert(v), x + points[j], x + points[j + 1]);
                if !(guess >= low && guess <= high) {
                    worst = f64::INFINITY;
                    break;
                }
                let there = piece.nodes[j] + integral(pdf, low, guess, 0.01 * tolerance)?;
                worst = worst.max((there - v).abs());
                if worst > 0.9 * tolerance {
                    break;
                }
            }
        }
        // Beside a pole at zero the rounding of the polynomial shows far below the first node, so
        // the stretch there has to carry little probability.
        if x == 0.0 && worst <= 0.9 * tolerance {
            let v = piece.nodes[1] * 1e-6;
            let guess = piece.invert(v).clamp(x, end);
            worst = worst.max((integral(pdf, x, guess, 0.01 * tolerance)? - v).abs());
        }
        if worst > 0.9 * tolerance {
            width = h * if worst > 4.0 * tolerance { 0.5 } else { 0.8 };
            continue;
        }
        pieces.push(piece);
        at = next;
        width = h * if worst < 0.1 * tolerance { 1.6 } else { 1.2 };
    }
    Ok(())
}

impl Pinv {
    /// Sets up for a density on `domain`, which has mass near `center`. `order` is the degree of
    /// the polynomials, `u_resolution` the largest error in the probability.
    pub fn new(
        pdf: &mut Fun<'_>,
        domain: (f64, f64),
        center: f64,
        order: usize,
        u_resolution: f64,
    ) -> Result<Self> {
        let mut center = center;
        let mut peak = pdf(center)?;
        // A center without density: look nearer and further.
        if peak == 0.0 {
            for x in around(center, domain) {
                peak = pdf(x)?;
                if peak > 0.0 {
                    center = x;
                    break;
                }
            }
        }
        if peak == f64::INFINITY {
            let inside = if domain.1 - center > center - domain.0 {
                domain.1
            } else {
                domain.0
            };
            peak = density_near(pdf, center, inside)?;
        }
        if !(peak > 0.0 && peak.is_finite()) {
            return fail(50, "the density has no finite positive value at the center");
        }
        let ends = cuts(pdf, center, domain, 1e-13 * peak)?;
        let rough = area(pdf, center, ends, 1e-10 * peak)?;
        if !(rough > 0.0 && rough.is_finite()) {
            return fail(50, "the density has no finite positive integral");
        }
        let (low, high) = cuts(pdf, center, domain, 0.05 * u_resolution * rough)?;
        let tolerance = u_resolution * rough;
        let phi = std::f64::consts::PI / (2.0 * (order as f64 + 1.0));
        let chebyshev: Vec<f64> = (0..=order)
            .map(|j| (j as f64 * phi).sin() * ((j + 1) as f64 * phi).sin() / phi.cos())
            .collect();
        // Outwards from the center, so that the first polynomials are where the mass is.
        let first = (rough / peak / 8.0).min((high - low) / 8.0);
        let split = center.clamp(low, high);
        let mut pieces = Vec::new();
        march(pdf, (split, low), first, &chebyshev, tolerance, &mut pieces)?;
        pieces.reverse();
        march(
            pdf,
            (split, high),
            first,
            &chebyshev,
            tolerance,
            &mut pieces,
        )?;
        let mut below = 0.0;
        for piece in &mut pieces {
            piece.below = below;
            below += piece.nodes[piece.nodes.len() - 1];
        }
        if pieces.is_empty() {
            return fail(50, "the density has no positive integral");
        }
        Ok(Pinv {
            pieces,
            total: below,
            domain,
            tolerance,
        })
    }

    /// The number of polynomials.
    pub fn intervals(&self) -> usize {
        self.pieces.len()
    }

    /// The approximate inverse distribution function; the ends of the domain at 0 and 1.
    pub fn ppf(&self, u: f64) -> f64 {
        if u <= 0.0 {
            return self.domain.0;
        }
        if u >= 1.0 {
            return self.domain.1;
        }
        if u.is_nan() {
            return f64::NAN;
        }
        let v = u * self.total;
        let i = self
            .pieces
            .partition_point(|p| p.below <= v)
            .saturating_sub(1);
        let piece = &self.pieces[i];
        piece.invert(v - piece.below).clamp(piece.start, piece.end)
    }

    /// The distribution function, by integration of the density.
    pub fn cdf(&self, pdf: &mut Fun<'_>, x: f64) -> Result<f64> {
        if x.is_nan() {
            return Ok(f64::NAN);
        }
        let i = self.pieces.partition_point(|p| p.start <= x);
        if i == 0 {
            return Ok(0.0);
        }
        let piece = &self.pieces[i - 1];
        let part = integral(pdf, piece.start, x.min(piece.end), 0.01 * self.tolerance)?;
        if i == self.pieces.len() && x >= piece.end {
            return Ok(1.0);
        }
        Ok(((piece.below + part) / self.total).min(1.0))
    }
}

/// A point of a [`Hinv`].
#[derive(Clone, Copy, Debug)]
struct Knot {
    x: f64,
    u: f64,
    /// The first and second derivative of the inverse distribution function.
    first: f64,
    second: f64,
}

/// Numerical inversion by Hermite interpolation of the inverse distribution function (Hörmann
/// and Leydold 2003), after UNU.RAN's `HINV`.
#[derive(Clone, Debug)]
pub struct Hinv {
    /// The probability at the start of every interval, and its polynomial in the position
    /// within it.
    starts: Vec<f64>,
    pieces: Vec<(f64, [f64; 6])>,
    domain: (f64, f64),
    /// Whether an interval was too short to halve.
    short: bool,
}

/// The distribution function and its derivatives that a [`Hinv`] is made from.
pub struct Inverted<'a, 'b> {
    pub cdf: &'a mut Fun<'b>,
    /// Needed for the orders 3 and 5.
    pub pdf: Option<&'a mut Fun<'b>>,
    /// Needed for the order 5.
    pub dpdf: Option<&'a mut Fun<'b>>,
}

impl Inverted<'_, '_> {
    fn probability(&mut self, x: f64) -> Result<f64> {
        let u = (self.cdf)(x)?;
        if u.is_nan() {
            return fail(50, "the distribution function is NaN");
        }
        Ok(u.clamp(0.0, 1.0))
    }

    /// The knot at `x`, with its probability if that is already known.
    fn knot(&mut self, x: f64, known: Option<f64>, order: usize) -> Result<Knot> {
        let u = match known {
            Some(u) => u,
            None => self.probability(x)?,
        };
        let (mut first, mut second) = (f64::INFINITY, f64::INFINITY);
        if order >= 3
            && let Some(pdf) = &mut self.pdf
        {
            let y = pdf(x)?;
            if y < 0.0 || y.is_nan() {
                return fail(50, "the density is negative or NaN");
            }
            first = 1.0 / y;
            if order == 5
                && let Some(dpdf) = &mut self.dpdf
            {
                second = -dpdf(x)? / (y * y * y);
            }
        }
        Ok(Knot {
            x,
            u,
            first,
            second,
        })
    }
}

/// The polynomial in the position within `[a.u, b.u]` with the values and derivatives of both
/// ends, linear where a derivative is not finite.
fn hermite(a: Knot, b: Knot, order: usize) -> [f64; 6] {
    let (du, dx) = (b.u - a.u, b.x - a.x);
    let (m0, m1) = (a.first * du, b.first * du);
    let (s0, s1) = (a.second * du * du, b.second * du * du);
    if order >= 5 && [m0, m1, s0, s1].iter().all(|v| v.is_finite()) {
        let p = dx - m0 - s0 / 2.0;
        let q = m1 - m0 - s0;
        let r = s1 - s0;
        return [
            a.x,
            m0,
            s0 / 2.0,
            10.0 * p - 4.0 * q + r / 2.0,
            -15.0 * p + 7.0 * q - r,
            6.0 * p - 3.0 * q + r / 2.0,
        ];
    }
    if order >= 3 && m0.is_finite() && m1.is_finite() {
        return [
            a.x,
            m0,
            3.0 * dx - 2.0 * m0 - m1,
            m0 + m1 - 2.0 * dx,
            0.0,
            0.0,
        ];
    }
    [a.x, dx, 0.0, 0.0, 0.0, 0.0]
}

fn at(c: &[f64; 6], s: f64) -> f64 {
    c.iter().rev().fold(0.0, |p, &c| p * s + c)
}

impl Hinv {
    /// Sets up with polynomials of degree `order` (1, 3 or 5) whose error in the probability is at
    /// most `u_resolution`, starting from the construction points.
    pub fn new(
        mut of: Inverted<'_, '_>,
        domain: (f64, f64),
        order: usize,
        u_resolution: f64,
        points: &[f64],
        max_intervals: usize,
    ) -> Result<Self> {
        if order >= 3 && of.pdf.is_none() {
            return fail(61, "`pdf` required but not found");
        }
        if order == 5 && of.dpdf.is_none() {
            return fail(61, "`dpdf` required but not found");
        }
        // The tails are cut where their probability is below the resolution. The bounds on the
        // cut, the length of an interval and the error are those of `hinv.c`.
        let tail = (u_resolution * 0.1).clamp(2.0 * f64::EPSILON, 1e-10);
        let end = |of: &mut Inverted<'_, '_>, bound: f64, sign: f64| -> Result<f64> {
            let beyond = |of: &mut Inverted<'_, '_>, x: f64| -> Result<bool> {
                let u = of.probability(x)?;
                Ok(if sign < 0.0 {
                    u <= tail
                } else {
                    1.0 - u <= tail
                })
            };
            if bound.is_finite() {
                return Ok(bound);
            }
            let other = if sign < 0.0 { domain.1 } else { domain.0 };
            let origin = if other.is_finite() {
                other.min(0.0).max(other - 1.0)
            } else {
                0.0
            };
            let (mut inner, mut step) = (origin, 1.0);
            while step < f64::MAX / 4.0 {
                let x = origin + sign * step;
                if beyond(of, x)? {
                    let mut outer = x;
                    for _ in 0..60 {
                        let middle = inner / 2.0 + outer / 2.0;
                        if beyond(of, middle)? {
                            outer = middle;
                        } else {
                            inner = middle;
                        }
                    }
                    return Ok(outer);
                }
                inner = x;
                step *= 2.0;
            }
            fail(62, "cannot find where the tail of the distribution ends")
        };
        let low = end(&mut of, domain.0, -1.0)?;
        let high = end(&mut of, domain.1, 1.0)?;
        if low >= high {
            return fail(17, "domain, left >= right");
        }
        let mut xs: Vec<f64> = points
            .iter()
            .copied()
            .filter(|&x| x > low && x < high)
            .collect();
        xs.extend([low, high]);
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        let mut todo = Vec::with_capacity(xs.len());
        for &x in xs.iter().rev() {
            todo.push(of.knot(x, None, order)?);
        }
        let mut built = Hinv {
            starts: Vec::new(),
            pieces: Vec::new(),
            domain,
            short: false,
        };
        let mut a = todo.pop().expect("two ends");
        // `todo` holds the knots to the right of `a`, the nearest on top.
        while let Some(&b) = todo.last() {
            if b.u < a.u - 1e-12 {
                return fail(50, "the distribution function decreases");
            }
            let c = hermite(a, b, order);
            let dx = b.x - a.x;
            let short = dx <= a.x.abs().max(b.x.abs()).max(1e-3) * 1e-13;
            let du = b.u - a.u;
            let mut good = short || du <= u_resolution * 0.5;
            let mut at_middle = None;
            // A long stretch of probability is split before its error is looked at.
            let middle = at(&c, 0.5);
            if !good && du <= 0.05 && middle > a.x && middle < b.x {
                // Monotone at the quarters too, and the probability right in the middle.
                let (quarter, most) = (at(&c, 0.25), at(&c, 0.75));
                if a.x <= quarter && quarter <= middle && middle <= most && most <= b.x {
                    let u = of.probability(middle)?;
                    good = (u - (a.u + du / 2.0)).abs() <= 0.9 * u_resolution;
                    at_middle = Some(u);
                }
            }
            if good {
                built.short |= short && du > u_resolution;
                if du > 0.0 {
                    built.starts.push(a.u);
                    built.pieces.push((du, c));
                }
                a = b;
                todo.pop();
                continue;
            }
            if built.pieces.len() + todo.len() >= max_intervals {
                return fail(
                    67,
                    "too many intervals are needed; use a larger u_resolution",
                );
            }
            // Where the polynomial puts the middle probability, or the middle of the interval.
            let (split, known) = if middle > a.x + 0.05 * dx && middle < b.x - 0.05 * dx {
                (middle, at_middle)
            } else {
                (a.x / 2.0 + b.x / 2.0, None)
            };
            todo.push(of.knot(split, known, order)?);
        }
        if built.pieces.is_empty() {
            return fail(50, "the distribution function does not increase");
        }
        Ok(built)
    }

    /// The number of intervals.
    pub fn intervals(&self) -> usize {
        self.pieces.len()
    }

    /// Whether some interval could not be made accurate, at a pole or in a very flat tail.
    pub fn short_intervals(&self) -> bool {
        self.short
    }

    /// The approximate inverse distribution function; the ends of the domain at 0 and 1.
    pub fn ppf(&self, u: f64) -> f64 {
        if u <= 0.0 {
            return self.domain.0;
        }
        if u >= 1.0 {
            return self.domain.1;
        }
        if u.is_nan() {
            return f64::NAN;
        }
        let i = self.starts.partition_point(|&s| s <= u).saturating_sub(1);
        let (width, c) = &self.pieces[i];
        at(c, ((u - self.starts[i]) / width).clamp(0.0, 1.0))
    }
}

/// A construction point of a [`Tdr`]: the transformed density and its slope there.
#[derive(Clone, Copy, Debug)]
struct Tangent {
    x: f64,
    value: f64,
    slope: f64,
}

/// The transformation that makes the density concave: the logarithm for `c = 0`, `-1/sqrt` for
/// `c = -0.5`.
#[derive(Clone, Copy, Debug)]
struct Transform {
    log: bool,
}

impl Transform {
    fn apply(self, y: f64) -> f64 {
        if self.log { y.ln() } else { -1.0 / y.sqrt() }
    }
    fn derivative(self, y: f64, dy: f64) -> f64 {
        if self.log {
            dy / y
        } else {
            0.5 * dy / (y * y.sqrt())
        }
    }
    fn invert(self, t: f64) -> f64 {
        if self.log { t.exp() } else { 1.0 / (t * t) }
    }
    /// The integral of `invert(value + slope * s)` over `s` from 0 to `t`; infinite where the
    /// line leaves the range of the transformation.
    fn area(self, value: f64, slope: f64, t: f64) -> f64 {
        if self.log {
            if t.is_infinite() {
                return if slope * t < 0.0 {
                    -value.exp() / slope
                } else {
                    f64::INFINITY.copysign(t)
                };
            }
            if slope == 0.0 {
                value.exp() * t
            } else {
                value.exp() * (slope * t).exp_m1() / slope
            }
        } else {
            if t.is_infinite() {
                return if slope * t < 0.0 {
                    1.0 / (value * slope)
                } else {
                    f64::INFINITY.copysign(t)
                };
            }
            let there = value + slope * t;
            if there >= 0.0 {
                f64::INFINITY.copysign(t)
            } else {
                t / (value * there)
            }
        }
    }
    /// The `t` with that area.
    fn distance(self, value: f64, slope: f64, area: f64) -> f64 {
        if self.log {
            if slope == 0.0 {
                area / value.exp()
            } else {
                (area * slope / value.exp()).ln_1p() / slope
            }
        } else {
            area * value * value / (1.0 - area * value * slope)
        }
    }
}

/// The part of the hat of one construction point.
#[derive(Clone, Copy, Debug)]
struct Slice {
    left: f64,
    right: f64,
    /// The area of the hat from the construction point to `left`.
    start: f64,
    /// The area of the hat up to this slice.
    before: f64,
}

/// Transformed density rejection (Hörmann 1995; Gilks and Wild 1992), after UNU.RAN's `TDR`:
/// for a density whose transform is concave, a hat from its tangents and a squeeze from its
/// secants. All construction points are chosen at the setup.
#[derive(Clone, Debug)]
pub struct Tdr {
    transform: Transform,
    points: Vec<Tangent>,
    slices: Vec<Slice>,
    hat: f64,
    squeeze: f64,
    domain: (f64, f64),
}

/// What [`Tdr::new`] is told about the distribution and how close the hat must come.
#[derive(Clone, Debug)]
pub struct TdrOptions {
    pub domain: (f64, f64),
    /// A point where the distribution has much mass.
    pub center: f64,
    /// Whether the density is log-concave (`c = 0`), else `c = -0.5`.
    pub log: bool,
    /// The first construction points, or their number.
    pub points: std::result::Result<Vec<f64>, usize>,
    /// Points are added until the area of the squeeze is this part of that of the hat.
    pub max_squeeze_hat_ratio: f64,
}

const NOT_CONCAVE: &str = "the density is not T-concave";
const MOST_POINTS: usize = 10_000;

impl Tdr {
    /// Sets up for a density and its derivative.
    pub fn new(pdf: &mut Fun<'_>, dpdf: &mut Fun<'_>, options: &TdrOptions) -> Result<Self> {
        let TdrOptions {
            mut domain, center, ..
        } = *options;
        let transform = Transform { log: options.log };
        let mut tangent = |x: f64| -> Result<Option<Tangent>> {
            let y = density(pdf, x)?;
            // A denormal density has too few digits for a tangent.
            if y < f64::MIN_POSITIVE {
                return Ok(None);
            }
            let dy = dpdf(x)?;
            if !dy.is_finite() {
                return fail(50, "the derivative of the density is infinite or NaN");
            }
            Ok(Some(Tangent {
                x,
                value: transform.apply(y),
                slope: transform.derivative(y, dy),
            }))
        };
        let start: Vec<f64> = match &options.points {
            Ok(points) => points.clone(),
            Err(count) => {
                let (from, to) = ((domain.0 - center).atan(), (domain.1 - center).atan());
                let count = (*count).min(MOST_POINTS);
                (1..=count)
                    .map(|i| center + (from + (to - from) * i as f64 / (count + 1) as f64).tan())
                    .collect()
            }
        };
        let mut points = Vec::new();
        for x in start.into_iter().chain([center]) {
            if x > domain.0 && x < domain.1 && x.is_finite() {
                points.extend(tangent(x)?);
            }
        }
        // Without any density yet: look nearer and further.
        if points.is_empty() {
            for x in around(center, domain) {
                points.extend(tangent(x)?);
                if !points.is_empty() {
                    break;
                }
            }
        }
        // Tangents where the density is next to nothing are too steep to meet the others with any
        // accuracy, and the hat does not need them.
        let most = points.iter().fold(f64::NEG_INFINITY, |m, p| m.max(p.value));
        let least = if options.log {
            most - 46.0
        } else {
            most * 1e10
        };
        points.retain(|p| p.value >= least);
        if points.is_empty() {
            return fail(50, "bad construction points.");
        }
        points.sort_by(|a, b| a.x.total_cmp(&b.x));
        points.dedup_by(|a, b| a.x == b.x);
        // The hat of the outermost tangent must have a finite area up to its end of the domain: it
        // falls towards an infinite end, and stays below the pole of the transform up to a finite
        // one.
        for sign in [-1.0, 1.0] {
            let mut step = 1.0;
            for round in 0.. {
                let bound = if sign < 0.0 { domain.0 } else { domain.1 };
                let end = if sign < 0.0 { 0 } else { points.len() - 1 };
                let last = points[end];
                let finite = bound.is_finite();
                let enough = if finite {
                    transform
                        .area(last.value, last.slope, bound - last.x)
                        .is_finite()
                } else {
                    last.slope * sign < 0.0
                };
                if enough {
                    break;
                }
                let x = if finite {
                    last.x / 2.0 + bound / 2.0
                } else {
                    step *= 2.0;
                    last.x + sign * step / 2.0
                };
                if !x.is_finite() || x == last.x || round > 2 * MOST_POINTS {
                    return fail(50, NOT_CONCAVE);
                }
                match tangent(x)? {
                    Some(t) if sign < 0.0 => points.insert(0, t),
                    Some(t) => points.push(t),
                    // The support ends before `x`.
                    None if sign < 0.0 => domain.0 = x,
                    None => domain.1 = x,
                }
            }
        }
        let mut built = Tdr {
            transform,
            points,
            slices: Vec::new(),
            hat: 0.0,
            squeeze: 0.0,
            domain,
        };
        loop {
            let gaps = built.measure()?;
            let ratio = built.squeeze / built.hat;
            let n = built.points.len();
            if ratio >= options.max_squeeze_hat_ratio || n >= MOST_POINTS {
                return Ok(built);
            }
            // A new point in every gap whose hat is far above its squeeze.
            let mean = gaps.iter().map(|g| g.0).sum::<f64>() / gaps.len() as f64;
            let mut added = Vec::new();
            let mut moved = false;
            for &(excess, x) in &gaps {
                if excess >= mean && n + added.len() < MOST_POINTS && x.is_finite() {
                    match tangent(x)? {
                        Some(t) => added.push(t),
                        None if x < built.points[0].x && x > built.domain.0 => {
                            built.domain.0 = x;
                            moved = true;
                        }
                        None if x > built.points[n - 1].x && x < built.domain.1 => {
                            built.domain.1 = x;
                            moved = true;
                        }
                        None => return fail(50, NOT_CONCAVE),
                    }
                }
            }
            added.retain(|t| !built.points.iter().any(|p| p.x == t.x));
            if added.is_empty() && !moved {
                return Ok(built);
            }
            built.points.extend(added);
            built.points.sort_by(|a, b| a.x.total_cmp(&b.x));
        }
    }

    /// Computes the slices and areas, and for every gap between two points the area between hat
    /// and squeeze and where a new point would help.
    fn measure(&mut self) -> Result<Vec<(f64, f64)>> {
        let transform = self.transform;
        let n = self.points.len();
        let mut bounds = Vec::with_capacity(n + 1);
        bounds.push(self.domain.0);
        let mut secants = Vec::with_capacity(n);
        for pair in self.points.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let secant = (b.value - a.value) / (b.x - a.x);
            // Rounding of the values, relative to the distance.
            let slack = 1e-8 * (a.slope.abs() + b.slope.abs() + 1.0)
                + 1e-13 * (a.value.abs() + b.value.abs()) / (b.x - a.x);
            if a.slope < secant - slack || b.slope > secant + slack {
                return fail(50, NOT_CONCAVE);
            }
            secants.push(secant);
            let meet = if a.slope - b.slope > slack {
                (b.value - a.value + a.slope * a.x - b.slope * b.x) / (a.slope - b.slope)
            } else {
                a.x / 2.0 + b.x / 2.0
            };
            bounds.push(meet.clamp(a.x, b.x));
        }
        bounds.push(self.domain.1);
        self.slices.clear();
        let (mut hat, mut squeeze) = (0.0, 0.0);
        let mut halves = Vec::with_capacity(n);
        for (i, p) in self.points.iter().enumerate() {
            let (left, right) = (bounds[i], bounds[i + 1]);
            let start = transform.area(p.value, p.slope, left - p.x);
            let end = transform.area(p.value, p.slope, right - p.x);
            if !(start.is_finite() && end.is_finite()) {
                return fail(50, NOT_CONCAVE);
            }
            self.slices.push(Slice {
                left,
                right,
                start,
                before: hat,
            });
            hat += end - start;
            halves.push((-start, end));
        }
        let mut gaps = Vec::with_capacity(n + 1);
        // The tails have no squeeze: a point where the hat has half of their area left.
        let tail = |p: &Tangent, area: f64, sign: f64| {
            let x = p.x + transform.distance(p.value, p.slope, sign * area / 2.0);
            (area, x)
        };
        gaps.push(tail(&self.points[0], halves[0].0, -1.0));
        for i in 0..n - 1 {
            let (a, b) = (self.points[i], self.points[i + 1]);
            let below = transform.area(a.value, secants[i], b.x - a.x);
            squeeze += below;
            let above = halves[i].1 + halves[i + 1].0;
            let mut x = bounds[i + 1];
            let width = b.x - a.x;
            if !(x > a.x + 0.1 * width && x < b.x - 0.1 * width) {
                x = a.x / 2.0 + b.x / 2.0;
            }
            if width <= (a.x.abs() + b.x.abs()) * 1e-12 {
                gaps.push((0.0, f64::NAN));
            } else {
                gaps.push(((above - below).max(0.0), x));
            }
        }
        gaps.push(tail(&self.points[n - 1], halves[n - 1].1, 1.0));
        if !(hat > 0.0 && hat.is_finite()) {
            return fail(50, NOT_CONCAVE);
        }
        (self.hat, self.squeeze) = (hat, squeeze);
        Ok(gaps)
    }

    /// The area below the hat.
    pub fn hat_area(&self) -> f64 {
        self.hat
    }

    /// The area below the squeeze.
    pub fn squeeze_area(&self) -> f64 {
        self.squeeze
    }

    /// The slice and point at which the area below the hat reaches `u` of its whole.
    fn invert_hat(&self, u: f64) -> (usize, f64) {
        let area = u * self.hat;
        let i = self
            .slices
            .partition_point(|s| s.before <= area)
            .saturating_sub(1);
        let (s, p) = (self.slices[i], self.points[i]);
        let t = self
            .transform
            .distance(p.value, p.slope, s.start + (area - s.before));
        (i, (p.x + t).clamp(s.left, s.right))
    }

    /// The inverse distribution function of the hat.
    pub fn ppf_hat(&self, u: f64) -> f64 {
        if u <= 0.0 {
            self.domain.0
        } else if u >= 1.0 {
            self.domain.1
        } else if u.is_nan() {
            f64::NAN
        } else {
            self.invert_hat(u).1
        }
    }

    /// The value that the pair of uniform numbers gives, if it is accepted.
    pub fn sample(&self, pdf: &mut Fun<'_>, u: f64, v: f64) -> Result<Option<f64>> {
        let (i, x) = self.invert_hat(u);
        let p = self.points[i];
        let height = v * self.transform.invert(p.value + p.slope * (x - p.x));
        // The squeeze: the secant of the two points around `x`.
        let other = if x < p.x {
            i.checked_sub(1)
        } else {
            Some(i + 1)
        };
        if let Some(q) = other.and_then(|j| self.points.get(j)) {
            let below = p.value + (q.value - p.value) / (q.x - p.x) * (x - p.x);
            if height <= self.transform.invert(below) {
                return Ok(Some(x));
            }
        }
        Ok((height <= density(pdf, x)?).then_some(x))
    }
}

/// The simple ratio-of-uniforms method (Leydold 2001), after UNU.RAN's `SROU`: for a density
/// with `-1/sqrt` of it concave, of which only the mode and the area are known.
#[derive(Clone, Copy, Debug)]
pub struct Srou {
    mode: f64,
    domain: (f64, f64),
    height: f64,
    low: f64,
    high: f64,
}

impl Srou {
    /// `area` is that below the density, `cdf_at_mode` halves the rejections where it is known.
    pub fn new(
        pdf: &mut Fun<'_>,
        domain: (f64, f64),
        mode: f64,
        area: f64,
        cdf_at_mode: Option<f64>,
    ) -> Result<Self> {
        let peak = density(pdf, mode)?;
        let height = peak.sqrt();
        let width = area / height;
        if !(peak > 0.0 && width > 0.0 && width.is_finite()) {
            return fail(50, "the density at the mode and its area must be positive");
        }
        let (low, high) = match cdf_at_mode {
            Some(f) if (0.0..=1.0).contains(&f) => (-f * width, (1.0 - f) * width),
            Some(_) => return fail(50, "`cdf_at_mode` must be in [0, 1]"),
            None => (-width, width),
        };
        Ok(Srou {
            mode,
            domain,
            height,
            low,
            high,
        })
    }

    /// The value that the pair of uniform numbers gives, if it is accepted.
    pub fn sample(&self, pdf: &mut Fun<'_>, u: f64, v: f64) -> Result<Option<f64>> {
        let u = (1.0 - u) * self.height;
        let x = (self.low + v * (self.high - self.low)) / u + self.mode;
        if !(x >= self.domain.0 && x <= self.domain.1 && x.is_finite()) {
            return Ok(None);
        }
        Ok((u * u <= density(pdf, x)?).then_some(x))
    }
}
