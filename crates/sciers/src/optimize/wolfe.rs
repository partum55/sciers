//! A line search for the strong Wolfe conditions by bracketing and zooming (Nocedal and Wright, algorithms 3.5 and
//! 3.6), with SciPy's choices: `line_search`.

use numers::Result;

use crate::optimize::NumberFn;
use crate::optimize::vector::value;

/// Settings of [`line_search_wolfe`]; the defaults are SciPy's.
#[derive(Clone, Copy, Debug)]
pub struct WolfeOptions {
    /// The part of the decrease that the slope promises which the step must give.
    pub c1: f64,
    /// The part of the slope that may remain.
    pub c2: f64,
    /// The longest step.
    pub amax: Option<f64>,
    /// The most doublings of the step.
    pub maxiter: usize,
}

impl Default for WolfeOptions {
    fn default() -> Self {
        WolfeOptions {
            c1: 1e-4,
            c2: 0.9,
            amax: None,
            maxiter: 10,
        }
    }
}

/// Why no step was found, besides the zooming not converging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WolfeFailure {
    /// The step became zero.
    Rounding,
    /// No step up to `amax` will do.
    BeyondMax,
    /// After `maxiter` doublings; `step` is the last one tried.
    Doublings,
}

/// The result of [`line_search_wolfe`].
#[derive(Clone, Copy, Debug)]
pub struct WolfeStep {
    /// The step, if one was found.
    pub step: Option<f64>,
    /// The function after the step.
    pub value: Option<f64>,
    /// The function before it.
    pub start: Option<f64>,
    /// The slope after the step; `None` if the conditions were not reached.
    pub slope: Option<f64>,
    /// See [`WolfeFailure`].
    pub failure: Option<WolfeFailure>,
}

/// The least point of the cubic through `(a, fa)` with slope `slope`, `(b, fb)` and `(c, fc)`.
fn cubic(a: f64, fa: f64, slope: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    let (db, dc) = (b - a, c - a);
    let denom = (db * dc) * (db * dc) * (db - dc);
    let (rb, rc) = (fb - fa - slope * db, fc - fa - slope * dc);
    let cube = (dc * dc * rb - db * db * rc) / denom;
    let square = (-(dc * dc * dc) * rb + db * db * db * rc) / denom;
    let radical = square * square - 3.0 * cube * slope;
    if denom == 0.0 || !denom.is_finite() || !radical.is_finite() {
        return None;
    }
    let x = a + (-square + radical.sqrt()) / (3.0 * cube);
    x.is_finite().then_some(x)
}

/// The least point of the parabola through `(a, fa)` with slope `slope` and `(b, fb)`.
fn quadratic(a: f64, fa: f64, slope: f64, b: f64, fb: f64) -> Option<f64> {
    let db = b - a;
    let curve = (fb - fa - slope * db) / (db * db);
    let x = a - slope / (2.0 * curve);
    (x.is_finite() && curve.is_finite()).then_some(x)
}

/// A step in a bracket: its ends and the function there, and the slope at the low end.
struct Zoom {
    lo: f64,
    hi: f64,
    f_lo: f64,
    f_hi: f64,
    slope_lo: f64,
}

struct Search<'a, 'b, 'c> {
    phi: NumberFn<'a>,
    derphi: NumberFn<'b>,
    accept: &'c mut dyn FnMut(f64, f64) -> Result<bool>,
    f0: f64,
    slope0: f64,
    c1: f64,
    c2: f64,
}

impl Search<'_, '_, '_> {
    /// `(step, value, slope)`, if the bracket yields one.
    fn zoom(&mut self, mut z: Zoom) -> Result<Option<(f64, f64, f64)>> {
        let (mut recent, mut f_recent) = (0.0, self.f0);
        for i in 0..=10 {
            let width = z.hi - z.lo;
            let (a, b) = if width < 0.0 {
                (z.hi, z.lo)
            } else {
                (z.lo, z.hi)
            };
            let inside = |x: &f64, margin: f64| !(*x > b - margin || *x < a + margin);
            let try_cubic = (i > 0)
                .then(|| cubic(z.lo, z.f_lo, z.slope_lo, z.hi, z.f_hi, recent, f_recent))
                .flatten()
                .filter(|x| inside(x, 0.2 * width));
            let step = try_cubic
                .or_else(|| {
                    quadratic(z.lo, z.f_lo, z.slope_lo, z.hi, z.f_hi)
                        .filter(|x| inside(x, 0.1 * width))
                })
                .unwrap_or(z.lo + 0.5 * width);
            let f = (self.phi)(step)?;
            if f > self.f0 + self.c1 * step * self.slope0 || f >= z.f_lo {
                (recent, f_recent) = (z.hi, z.f_hi);
                (z.hi, z.f_hi) = (step, f);
            } else {
                let slope = (self.derphi)(step)?;
                if slope.abs() <= -self.c2 * self.slope0 && (self.accept)(step, f)? {
                    return Ok(Some((step, f, slope)));
                }
                if slope * (z.hi - z.lo) >= 0.0 {
                    (recent, f_recent) = (z.hi, z.f_hi);
                    (z.hi, z.f_hi) = (z.lo, z.f_lo);
                } else {
                    (recent, f_recent) = (z.lo, z.f_lo);
                }
                (z.lo, z.f_lo, z.slope_lo) = (step, f, slope);
            }
        }
        Ok(None)
    }
}

/// A step `s` with `phi(s) <= phi(0) + c1 s phi'(0)` and `|phi'(s)| <= c2 |phi'(0)|`.
///
/// `start` and `slope` are `phi(0)` and `phi'(0)` where they are known, `previous` the function before the last step,
/// from which the first trial is guessed. `accept(step, value)` may refuse a step that meets the conditions.
///
/// ```
/// use sciers::optimize::{WolfeOptions, line_search_wolfe};
///
/// let mut phi = |s: f64| Ok((s - 3.0).powi(2));
/// let mut derphi = |s: f64| Ok(2.0 * (s - 3.0));
/// let options = WolfeOptions { c2: 0.1, ..WolfeOptions::default() };
/// let found = line_search_wolfe(&mut phi, &mut derphi, None, None, None, options, &mut |_, _| Ok(true))?;
/// assert!((found.step.unwrap() - 3.0).abs() < 0.3);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn line_search_wolfe(
    phi: NumberFn<'_>,
    derphi: NumberFn<'_>,
    start: Option<f64>,
    previous: Option<f64>,
    slope: Option<f64>,
    options: WolfeOptions,
    accept: &mut dyn FnMut(f64, f64) -> Result<bool>,
) -> Result<WolfeStep> {
    let WolfeOptions {
        c1,
        c2,
        amax,
        maxiter,
    } = options;
    if !(0.0 < c1 && c1 < c2 && c2 < 1.0) {
        return Err(value("'c1' and 'c2' do not satisfy'0 < c1 < c2 < 1'."));
    }
    let f0 = match start {
        Some(f0) => f0,
        None => phi(0.0)?,
    };
    let slope0 = match slope {
        Some(slope) => slope,
        None => derphi(0.0)?,
    };
    let mut search = Search {
        phi,
        derphi,
        accept,
        f0,
        slope0,
        c1,
        c2,
    };
    let mut low = 0.0;
    let mut high = match previous {
        // As Python's `min`, a NaN gives one.
        Some(previous) if slope0 != 0.0 => (2.02 * (f0 - previous) / slope0).min(1.0),
        _ => 1.0,
    };
    if high < 0.0 {
        high = 1.0;
    }
    if let Some(amax) = amax {
        high = high.min(amax);
    }
    let mut f_high = (search.phi)(high)?;
    let (mut f_low, mut slope_low) = (f0, slope0);
    let found = |step: f64, value: f64, slope: f64| WolfeStep {
        step: Some(step),
        value: Some(value),
        start: Some(f0),
        slope: Some(slope),
        failure: None,
    };
    let lost = |zoomed: Option<(f64, f64, f64)>| {
        zoomed.map_or(
            WolfeStep {
                step: None,
                value: None,
                start: Some(f0),
                slope: None,
                failure: None,
            },
            |(step, value, slope)| found(step, value, slope),
        )
    };
    for i in 0..maxiter {
        if high == 0.0 || amax.is_some_and(|amax| low > amax) {
            return Ok(WolfeStep {
                step: None,
                value: Some(f0),
                start: previous,
                slope: None,
                failure: Some(if high == 0.0 {
                    WolfeFailure::Rounding
                } else {
                    WolfeFailure::BeyondMax
                }),
            });
        }
        if f_high > f0 + c1 * high * slope0 || (f_high >= f_low && i > 0) {
            let zoom = Zoom {
                lo: low,
                hi: high,
                f_lo: f_low,
                f_hi: f_high,
                slope_lo: slope_low,
            };
            return Ok(lost(search.zoom(zoom)?));
        }
        let slope_high = (search.derphi)(high)?;
        if slope_high.abs() <= -c2 * slope0 && (search.accept)(high, f_high)? {
            return Ok(found(high, f_high, slope_high));
        }
        if slope_high >= 0.0 {
            let zoom = Zoom {
                lo: high,
                hi: low,
                f_lo: f_high,
                f_hi: f_low,
                slope_lo: slope_high,
            };
            return Ok(lost(search.zoom(zoom)?));
        }
        let next = amax.map_or(2.0 * high, |amax| (2.0 * high).min(amax));
        (low, high) = (high, next);
        (f_low, slope_low) = (f_high, slope_high);
        f_high = (search.phi)(high)?;
    }
    Ok(WolfeStep {
        step: Some(high),
        value: Some(f_high),
        start: Some(f0),
        slope: None,
        failure: Some(WolfeFailure::Doublings),
    })
}
