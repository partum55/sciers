//! `root(method='df-sane')`: the spectral residual method without derivatives of La Cruz,
//! Martinez and Raydan, step by step as `scipy.optimize`.

use std::collections::VecDeque;

use numers::{Array, Result};

use super::vector::{array, dot, elements, norm, step, value};
use super::{NormFn, VectorFn};

/// The nonmonotone line search of [`df_sane`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpectralSearch {
    /// That of La Cruz, Martinez and Raydan.
    #[default]
    Cruz,
    /// That of Cheng and Li.
    Cheng,
}

/// Called with the point and the function there.
pub type PointCallback<'a> = &'a mut dyn FnMut(&Array, &Array) -> Result<()>;
/// The allowed increase of the squared norm at iteration `k`.
pub type SlackFn<'a> = &'a mut dyn FnMut(usize, &Array, &Array) -> Result<f64>;

/// The parameters of [`df_sane`]; the defaults are SciPy's.
pub struct SpectralOptions<'a> {
    /// Stop when the norm is below `f_abs_tol + f_tol * norm(f(x0))`.
    pub f_tol: f64,
    /// See `f_tol`.
    pub f_abs_tol: f64,
    /// The most calls.
    pub max_evaluations: usize,
    /// The norm of the condition; the 2-norm by default.
    pub norm: Option<NormFn<'a>>,
    /// Called before each iteration.
    pub callback: Option<PointCallback<'a>>,
    /// The values the line search looks back over.
    pub memory: usize,
    /// The slack; `norm(f(x0))^2 / (1 + k)^2` by default.
    pub slack: Option<SlackFn<'a>>,
    /// The spectral coefficient stays between this and its inverse.
    pub sigma_eps: f64,
    /// The first spectral coefficient.
    pub sigma_0: f64,
    /// The line search.
    pub line_search: SpectralSearch,
}

impl Default for SpectralOptions<'_> {
    fn default() -> Self {
        SpectralOptions {
            f_tol: 1e-8,
            f_abs_tol: 1e-300,
            max_evaluations: 1000,
            norm: None,
            callback: None,
            memory: 10,
            slack: None,
            sigma_eps: 1e-10,
            sigma_0: 1.0,
            line_search: SpectralSearch::default(),
        }
    }
}

/// What [`df_sane`] found.
#[derive(Clone, Debug)]
pub struct Spectral {
    /// The last point.
    pub x: Vec<f64>,
    /// The function there.
    pub fun: Vec<f64>,
    /// Iterations done.
    pub nit: usize,
    /// Calls of the function, with the one at the start.
    pub nfev: usize,
    /// Whether the norm got below the tolerance.
    pub success: bool,
}

/// `(squared norm, values)` of a point, or `None` when no calls are left.
type Merit<'a> = dyn FnMut(&[f64]) -> Result<Option<(f64, Vec<f64>)>> + 'a;

/// A root of `fun` from `x0`, whose value there is `f0`. `fun` takes and gives vectors of one
/// length.
pub fn df_sane(
    fun: VectorFn<'_>,
    x0: &[f64],
    f0: &[f64],
    mut o: SpectralOptions<'_>,
) -> Result<Spectral> {
    let n = x0.len();
    if f0.len() != n {
        return Err(value(format!(
            "operands could not be broadcast together with shapes ({n},) ({},)",
            f0.len()
        )));
    }
    let squared = |f: &[f64]| norm(f).powi(2);
    let mut nfev = 1;
    let most = o.max_evaluations;
    let mut at = |x: &[f64]| -> Result<Option<(f64, Vec<f64>)>> {
        if nfev >= most {
            return Ok(None);
        }
        nfev += 1;
        let f = elements(&fun(&array(x))?)?;
        if f.len() != n {
            return Err(value("the function changed the length of its value"));
        }
        Ok(Some((squared(&f), f)))
    };
    let (mut x, mut f) = (x0.to_vec(), f0.to_vec());
    let mut merit = squared(&f);
    let first = merit;
    let mut sigma = o.sigma_0;
    let size = |o: &mut SpectralOptions<'_>, f: &[f64], merit: f64| match &mut o.norm {
        Some(norm) => norm(&array(f)),
        None => Ok(merit.sqrt()),
    };
    let start = size(&mut o, &f, merit)?;
    let mut before = VecDeque::from([merit]);
    let (mut q, mut c) = (1.0, first);
    let mut nit = 0;
    let success = loop {
        let now = size(&mut o, &f, merit)?;
        if let Some(callback) = &mut o.callback {
            callback(&array(&x), &array(&f))?;
        }
        if now < o.f_tol * start + o.f_abs_tol {
            break true;
        }
        if sigma.abs() > 1.0 / o.sigma_eps {
            sigma = sigma.signum() / o.sigma_eps;
        } else if sigma.abs() < o.sigma_eps {
            sigma = o.sigma_eps;
        }
        let d: Vec<f64> = f.iter().map(|v| -sigma * v).collect();
        let slack = match &mut o.slack {
            Some(slack) => slack(nit, &array(&x), &array(&f))?,
            None => first / (1.0 + nit as f64).powi(2),
        };
        // What a trial must not exceed, and the merit its decrease is measured in.
        let (most, scale) = match o.line_search {
            SpectralSearch::Cruz => {
                let last = *before.back().unwrap_or(&merit);
                (
                    before.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    last,
                )
            }
            SpectralSearch::Cheng => (c, merit),
        };
        let Some((next, value_there, f_there)) = search(&mut at, &x, &d, most + slack, scale)?
        else {
            break false;
        };
        if o.line_search == SpectralSearch::Cheng {
            const NU: f64 = 0.85;
            let q_next = NU * q + 1.0;
            c = (NU * q * (c + slack) + value_there) / q_next;
            q = q_next;
        }
        let s: Vec<f64> = next.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = f_there.iter().zip(&f).map(|(a, b)| a - b).collect();
        sigma = dot(&s, &s) / dot(&s, &y);
        (x, f, merit) = (next, f_there, value_there);
        if o.line_search == SpectralSearch::Cruz {
            before.push_back(merit);
            while before.len() > o.memory {
                before.pop_front();
            }
        }
        nit += 1;
    };
    Ok(Spectral {
        x,
        fun: f,
        nit,
        nfev,
        success,
    })
}

type Trial = (Vec<f64>, f64, Vec<f64>);

/// Backtracks along `d` and against it until a squared norm is at most `most - 1e-4 a^2 merit`.
fn search(
    at: &mut Merit<'_>,
    x: &[f64],
    d: &[f64],
    most: f64,
    merit: f64,
) -> Result<Option<Trial>> {
    const GAMMA: f64 = 1e-4;
    // `numpy.clip`, which keeps a NaN.
    let clip = |a: f64, low: f64, high: f64| {
        if a < low {
            low
        } else if a > high {
            high
        } else {
            a
        }
    };
    let (mut plus, mut minus) = (1.0_f64, 1.0_f64);
    loop {
        let mut back = [0.0; 2];
        for (side, (length, sign)) in [(plus, 1.0), (minus, -1.0)].into_iter().enumerate() {
            let next = step(x, sign * length, d);
            let Some((value, f)) = at(&next)? else {
                return Ok(None);
            };
            if value <= most - GAMMA * length * length * merit {
                return Ok(Some((next, value, f)));
            }
            back[side] = length * length * merit / (value + (2.0 * length - 1.0) * merit);
        }
        plus = clip(back[0], 0.1 * plus, 0.5 * plus);
        minus = clip(back[1], 0.1 * minus, 0.5 * minus);
    }
}
