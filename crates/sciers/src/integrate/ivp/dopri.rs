//! DOPRI5 and DOP853 of Hairer and Wanner, with their own control of the steps.

use numers::{Array, Result};

use super::multistep::OdeStatus;
use super::solver::{Method, System, call, combine};
use crate::field::{load, store};
use crate::integrate::value;

const EPS: f64 = f64::EPSILON;

/// The options of [`dopri`].
#[derive(Clone, Debug)]
pub struct DopriOptions {
    /// [`Method::Rk45`] for DOPRI5, or [`Method::Dop853`].
    pub method: Method,
    /// The error allowed as a part of `y`: one number, or one for each element.
    pub rtol: Vec<f64>,
    /// The error allowed: one number, or one for each element.
    pub atol: Vec<f64>,
    /// The length of the first step; chosen if it is 0.
    pub first_step: f64,
    /// The longest step.
    pub max_step: f64,
    /// The most steps.
    pub max_steps: usize,
    /// How much of the step that would just do is taken, between 1e-4 and 1.
    pub safety: f64,
    /// The next step is at most this many times as long.
    pub grow: f64,
    /// And at least this many times.
    pub shrink: f64,
    /// How much the error of the step before counts, at most 0.2; this smooths the steps.
    pub beta: f64,
}

impl DopriOptions {
    /// Hairer's options for the method.
    pub fn new(method: Method) -> Self {
        let high = method == Method::Dop853;
        DopriOptions {
            method,
            rtol: vec![1e-6],
            atol: vec![1e-12],
            first_step: 0.0,
            max_step: f64::INFINITY,
            max_steps: 100_000,
            safety: 0.9,
            grow: if high { 6.0 } else { 10.0 },
            shrink: if high { 1.0 / 3.0 } else { 0.2 },
            beta: if high { 0.0 } else { 0.04 },
        }
    }
}

/// The result of [`dopri`].
#[derive(Clone, Debug)]
pub struct DopriResult {
    /// Where the integration ended.
    pub t: f64,
    /// The solution there.
    pub y: Array,
    /// How it ended.
    pub status: OdeStatus,
    /// Calls of the function.
    pub nfev: usize,
    /// The steps, also those that were not good enough.
    pub steps: usize,
}

/// What looks at `t` and `y` after each step, and tells whether to go on.
pub type StepWatch<'a> = &'a mut dyn FnMut(f64, &Array) -> Result<bool>;

/// `scipy.integrate.ode` with `dopri5` and `dop853`: the solution at the end of `span` from `y0`
/// at its start. `watch` is called with the start and after every step.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{DopriOptions, Method, OdeStatus, System, dopri};
///
/// let mut f = |_: f64, y: &Array| y.neg();
/// let y0 = Array::from_vec(vec![1.0], &[1])?;
/// let mut system = System { fun: &mut f, jac: Default::default(), vectorized: false };
/// let options = DopriOptions::new(Method::Dop853);
/// let r = dopri(&mut system, &y0, (0.0, 1.0), &options, None)?;
/// assert_eq!(r.status, OdeStatus::Success);
/// assert!((r.y.to_vec::<f64>().unwrap()[0] - (-1f64).exp()).abs() < 1e-6);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn dopri(
    system: &mut System<'_>,
    y0: &Array,
    span: (f64, f64),
    options: &DopriOptions,
    mut watch: Option<StepWatch<'_>>,
) -> Result<DopriResult> {
    let (tableau, order, limit) = match options.method {
        Method::Rk45 => (&super::rk::RK45, 5.0, 3.25),
        Method::Dop853 => (&super::rk::DOP853, 8.0, 6.1),
        _ => return Err(value("`method` must be Rk45 or Dop853.")),
    };
    if y0.ndim() > 1 {
        return Err(value("the initial `y` must be one-dimensional."));
    }
    let n = y0.len();
    let mut y = load::<f64>(y0, &[n])?;
    let (mut t, end) = span;
    let (mut nfev, mut steps) = (0, 0);
    let mut call = |t: f64, y: &[f64]| {
        nfev += 1;
        call(system, t, y)
    };

    let fits = |tol: &[f64]| tol.len() == 1 || tol.len() == n;
    let legal = fits(&options.rtol)
        && fits(&options.atol)
        && options.safety > 1e-4
        && options.safety < 1.0
        && options.beta <= 0.2
        && options.grow > 0.0
        && options.shrink > 0.0
        && !(t.is_nan() || end.is_nan());
    let status = if !legal {
        OdeStatus::IllegalInput
    } else if t == end || n == 0 {
        t = end;
        OdeStatus::Success
    } else {
        'done: {
            let scale = |y: &[f64], new: &[f64]| -> Vec<f64> {
                let tolerances = options.rtol.iter().cycle().zip(options.atol.iter().cycle());
                let sizes = y.iter().zip(new).map(|(a, b)| a.abs().max(b.abs()));
                sizes.zip(tolerances).map(|(y, (r, a))| a + r * y).collect()
            };
            let mut stop = |t: f64, y: &[f64]| -> Result<bool> {
                match &mut watch {
                    Some(watch) => Ok(!watch(t, &store(y.to_vec(), &[n])?)?),
                    None => Ok(false),
                }
            };
            let direction = 1f64.copysign(end - t);
            let longest = match options.max_step.abs() {
                f64::INFINITY => (end - t).abs(),
                h => h,
            };
            let mut f = call(t, &y)?;
            let mut h = options.first_step.abs() * direction;
            if h == 0.0 {
                h = first(
                    &mut call,
                    t,
                    &y,
                    &f,
                    &scale(&y, &y),
                    direction,
                    order,
                    longest,
                )?;
            }
            if stop(t, &y)? {
                break 'done OdeStatus::Interrupted;
            }

            let mut before = 1e-4_f64;
            let (mut accepted, mut stiff, mut not_stiff) = (0, 0, 0);
            let mut rejected = false;
            loop {
                if steps > options.max_steps {
                    break 'done OdeStatus::TooManySteps;
                }
                if 0.1 * h.abs() <= t.abs() * EPS {
                    break 'done OdeStatus::ErrorTest;
                }
                let last = (t + 1.01 * h - end) * direction > 0.0;
                if last {
                    h = end - t;
                }
                steps += 1;

                let mut k = vec![f.clone()];
                let mut stage = Vec::new();
                for (a, c) in tableau.a.iter().zip(tableau.c).skip(1) {
                    stage = combine(&y, h, a, &k);
                    k.push(call(t + c * h, &stage)?);
                }
                let new = combine(&y, h, tableau.b, &k);
                // DOP853 needs the function there only after a good step.
                let mut f_new = None;
                if !tableau.e.is_empty() {
                    let f = call(t + h, &new)?;
                    k.push(f.clone());
                    f_new = Some(f);
                }
                let error = tableau.error(h, &k, &scale(&y, &new));

                let exponent = match order {
                    5.0 => 0.2 - 0.75 * options.beta,
                    _ => 0.125 - 0.2 * options.beta,
                };
                let factor = error.powf(exponent);
                if error > 1.0 || error.is_nan() {
                    h /= (1.0 / options.shrink).min(factor / options.safety);
                    rejected = true;
                    continue;
                }
                let smooth = factor / before.powf(options.beta) / options.safety;
                let next = h / (1.0 / options.shrink).min(smooth).max(1.0 / options.grow);
                before = error.max(1e-4);
                accepted += 1;
                let f_new = match f_new {
                    Some(f) => f,
                    None => call(t + h, &new)?,
                };
                if accepted % 1000 == 0 || stiff > 0 {
                    // The last stage is at the end of the step too, at another y.
                    let square = |a: &[f64], b: &[f64]| -> f64 {
                        a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
                    };
                    let there = &k[tableau.c.len() - 1];
                    let (rise, run) = (square(&f_new, there), square(&new, &stage));
                    if run > 0.0 && h.abs() * (rise / run).sqrt() > limit {
                        not_stiff = 0;
                        stiff += 1;
                        if stiff == 15 {
                            break 'done OdeStatus::Stiff;
                        }
                    } else {
                        not_stiff += 1;
                        if not_stiff == 6 {
                            stiff = 0;
                        }
                    }
                }
                (y, f) = (new, f_new);
                t = if last { end } else { t + h };
                if stop(t, &y)? {
                    break 'done OdeStatus::Interrupted;
                }
                if last {
                    break 'done OdeStatus::Success;
                }
                let mut length = next.abs().min(longest);
                if rejected {
                    length = length.min(h.abs());
                }
                rejected = false;
                h = length * direction;
            }
        }
    };
    Ok(DopriResult {
        t,
        y: store(y, &[n])?,
        status,
        nfev,
        steps,
    })
}

/// The first step, from the sizes of `y`, of the function, and of the second derivative.
#[allow(clippy::too_many_arguments)]
fn first(
    call: &mut impl FnMut(f64, &[f64]) -> Result<Vec<f64>>,
    t: f64,
    y: &[f64],
    f: &[f64],
    scale: &[f64],
    direction: f64,
    order: f64,
    longest: f64,
) -> Result<f64> {
    let square = |x: &[f64]| -> f64 { x.iter().zip(scale).map(|(x, s)| (x / s).powi(2)).sum() };
    let (slope, size) = (square(f), square(y));
    let guess = if slope <= 1e-10 || size <= 1e-10 {
        1e-6
    } else {
        0.01 * (size / slope).sqrt()
    };
    let h = guess.min(longest) * direction;
    let moved: Vec<f64> = y.iter().zip(f).map(|(y, f)| y + h * f).collect();
    let new = call(t + h, &moved)?;
    let change: Vec<f64> = new.iter().zip(f).map(|(a, b)| a - b).collect();
    let largest = (square(&change).sqrt() / h.abs()).max(slope.sqrt());
    let second = if largest <= 1e-15 {
        (1e-3 * h.abs()).max(1e-6)
    } else {
        (0.01 / largest).powf(1.0 / order)
    };
    Ok((100.0 * h.abs()).min(second).min(longest) * direction)
}
