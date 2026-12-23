//! Least squares with bounds and robust losses by the trust region reflective method, step by step
//! as `scipy.optimize.least_squares(method="trf")`.

use faer::Mat;
use numers::{Array, Result};

use super::diff::{Derivative, System};
use super::vector::{
    apply, apply_transpose, array, dot, elements, from_matrix, norm, norm_inf, step, times, value,
};
use super::{Bounds, Callback, VectorFn};
use crate::linalg::decomp::{Vectors, svd_one};
use crate::par;

/// What large residuals count, as a function of the square of the residual over `f_scale`.
#[derive(Default)]
pub enum Loss<'a> {
    /// Their squares.
    #[default]
    Linear,
    /// `2 * (sqrt(1 + z) - 1)`
    SoftL1,
    /// The square up to 1, and linear in the residual beyond.
    Huber,
    /// `ln(1 + z)`
    Cauchy,
    /// `arctan(z)`
    Arctan,
    /// A function that gives the values of the loss, its first and its second derivatives, as the
    /// rows of a `(3, m)` array.
    Custom(VectorFn<'a>),
}

/// The scales of the variables.
#[derive(Clone, Debug)]
pub enum Scale {
    /// The inverse norms of the columns of the Jacobian.
    Jacobian,
    /// These.
    Values(Vec<f64>),
}

/// How [`trf`] works.
#[derive(Clone, Debug)]
pub struct TrustOptions {
    /// Stop when the cost decreases by less than this part of it.
    pub ftol: f64,
    /// Stop when steps are less than this part of `x`.
    pub xtol: f64,
    /// Stop when no element of the scaled gradient is larger.
    pub gtol: f64,
    /// The most calls of the function, without those for differences; 100 for each variable by
    /// default.
    pub max_nfev: Option<usize>,
    /// The scales of the variables; all 1 by default.
    pub x_scale: Option<Scale>,
    /// The residual from which the loss differs from the square.
    pub f_scale: f64,
    /// Bounds on the variables.
    pub bounds: Option<Bounds>,
}

impl Default for TrustOptions {
    fn default() -> Self {
        TrustOptions {
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: None,
            x_scale: None,
            f_scale: 1.0,
            bounds: None,
        }
    }
}

/// The result of [`trf`].
#[derive(Clone, Debug)]
pub struct LeastSquares {
    /// The point.
    pub x: Array,
    /// Half the sum of the losses there.
    pub cost: f64,
    /// The residuals there.
    pub fun: Array,
    /// The Jacobian there, scaled for the loss: `J.T @ J` is close to the Hessian of the cost.
    pub jac: Array,
    /// The gradient of the cost there.
    pub grad: Array,
    /// The largest element of the scaled gradient.
    pub optimality: f64,
    /// -1 for variables at the lower bound, 1 for those at the upper one, else 0.
    pub active_mask: Vec<i64>,
    /// Calls of the function, without those for differences.
    pub nfev: usize,
    /// How often the Jacobian was computed.
    pub njev: usize,
    /// SciPy's `status`: -2 if the callback stopped it, 0 for too many calls, 1 for `gtol`, 2 for
    /// `ftol`, 3 for `xtol` and 4 for both of these.
    pub status: i8,
}

impl Loss<'_> {
    /// Half the sum, and the loss with its derivatives, for `f_scale`.
    fn at(&mut self, f: &[f64], scale: f64) -> Result<Option<(f64, [Vec<f64>; 3])>> {
        let z: Vec<f64> = f.iter().map(|f| (f / scale).powi(2)).collect();
        let each: fn(f64) -> [f64; 3] = match self {
            Loss::Linear => return Ok(None),
            Loss::SoftL1 => |z| {
                let t = 1.0 + z;
                [2.0 * (t.sqrt() - 1.0), t.powf(-0.5), -0.5 * t.powf(-1.5)]
            },
            Loss::Huber => |z| match z <= 1.0 {
                true => [z, 1.0, 0.0],
                false => [2.0 * z.sqrt() - 1.0, z.powf(-0.5), -0.5 * z.powf(-1.5)],
            },
            Loss::Cauchy => |z| {
                let t = 1.0 + z;
                [z.ln_1p(), 1.0 / t, -1.0 / (t * t)]
            },
            Loss::Arctan => |z| {
                let t = 1.0 + z * z;
                [z.atan(), 1.0 / t, -2.0 * z / (t * t)]
            },
            Loss::Custom(l) => {
                let rho = l(&array(&z))?;
                if rho.shape() != [3, z.len()] {
                    return Err(value(
                        "The return value of `loss` callable has wrong shape.",
                    ));
                }
                let rho = elements(&rho)?;
                let mut rows = rho.chunks(z.len().max(1)).map(<[f64]>::to_vec);
                let mut row = || rows.next().unwrap_or_default();
                return Ok(Some(scaled_loss([row(), row(), row()], scale)));
            }
        };
        let rho: Vec<[f64; 3]> = z.into_iter().map(each).collect();
        let rows = [0, 1, 2].map(|k| rho.iter().map(|r| r[k]).collect());
        Ok(Some(scaled_loss(rows, scale)))
    }

    /// Half the sum of the losses.
    fn cost(&mut self, f: &[f64], scale: f64) -> Result<f64> {
        Ok(self.at(f, scale)?.map_or_else(|| 0.5 * dot(f, f), |l| l.0))
    }
}

fn scaled_loss([mut a, b, mut c]: [Vec<f64>; 3], scale: f64) -> (f64, [Vec<f64>; 3]) {
    let s = scale * scale;
    a.iter_mut().for_each(|x| *x *= s);
    c.iter_mut().for_each(|x| *x /= s);
    (0.5 * a.iter().sum::<f64>(), [a, b, c])
}

/// The residuals and the Jacobian whose plain least squares step is that of the loss.
fn weigh(f: &mut [f64], j: &mut Mat<f64>, rho: &[Vec<f64>; 3]) {
    let w: Vec<f64> = (0..f.len())
        .map(|i| {
            (rho[1][i] + 2.0 * rho[2][i] * f[i] * f[i])
                .max(f64::EPSILON)
                .sqrt()
        })
        .collect();
    for i in 0..f.len() {
        f[i] *= rho[1][i] / w[i];
    }
    for c in 0..j.ncols() {
        for (x, w) in j.col_as_slice_mut(c).iter_mut().zip(&w) {
            *x *= w;
        }
    }
}

/// Which bounds `x` is at, to a relative `rtol`.
pub(super) fn active(x: &[f64], b: &Bounds, rtol: f64) -> Vec<i64> {
    let at = |i: usize| {
        let (x, l, u) = (x[i], b.lower[i], b.upper[i]);
        if rtol == 0.0 {
            return if x >= u {
                1
            } else if x <= l {
                -1
            } else {
                0
            };
        }
        let (below, above) = (x - l, u - x);
        if u.is_finite() && above <= below.min(rtol * u.abs().max(1.0)) {
            1
        } else if l.is_finite() && below <= above.min(rtol * l.abs().max(1.0)) {
            -1
        } else {
            0
        }
    };
    (0..x.len()).map(at).collect()
}

/// `x` moved off the bounds it is at, by a relative `rstep` or to the next number.
pub(super) fn strictly_inside(x: &[f64], b: &Bounds, rstep: f64) -> Vec<f64> {
    let mut out = x.to_vec();
    for (i, side) in active(x, b, rstep).into_iter().enumerate() {
        let (l, u) = (b.lower[i], b.upper[i]);
        out[i] = match (side, rstep == 0.0) {
            (-1, true) => l.next_up(),
            (1, true) => u.next_down(),
            (-1, false) => l + rstep * l.abs().max(1.0),
            (1, false) => u - rstep * u.abs().max(1.0),
            _ => out[i],
        };
        if out[i] < l || out[i] > u {
            out[i] = 0.5 * (l + u);
        }
    }
    out
}

/// How far along `s` the first bound is, and on which side of the variables that meet it.
pub(super) fn to_bound(x: &[f64], s: &[f64], b: &Bounds) -> (f64, Vec<bool>) {
    let steps: Vec<f64> = (0..x.len())
        .map(|i| match s[i] == 0.0 {
            true => f64::INFINITY,
            false => ((b.lower[i] - x[i]) / s[i]).max((b.upper[i] - x[i]) / s[i]),
        })
        .collect();
    let least = steps.iter().copied().fold(f64::INFINITY, f64::min);
    let hits = steps
        .iter()
        .zip(s)
        .map(|(&t, &s)| t == least && s != 0.0)
        .collect();
    (least, hits)
}

/// The quadratic model of the cost in scaled variables.
pub(super) struct Model<'m> {
    pub j: &'m Mat<f64>,
    pub g: &'m [f64],
    /// The part of the Hessian that comes from the bounds.
    pub diag: Option<&'m [f64]>,
}

impl Model<'_> {
    fn weighted(&self, x: &[f64], y: &[f64]) -> f64 {
        self.diag
            .map_or(0.0, |d| (0..x.len()).map(|i| x[i] * d[i] * y[i]).sum())
    }

    pub fn value(&self, s: &[f64]) -> f64 {
        let js = apply(self.j, s);
        0.5 * (dot(&js, &js) + self.weighted(s, s)) + dot(s, self.g)
    }

    /// `(a, b)` of `a t^2 + b t`, the model along `s`; with `c` too from `s0` on.
    pub fn along(&self, s: &[f64], s0: Option<&[f64]>) -> (f64, f64, f64) {
        let v = apply(self.j, s);
        let a = 0.5 * (dot(&v, &v) + self.weighted(s, s));
        let b = dot(self.g, s);
        match s0 {
            None => (a, b, 0.0),
            Some(s0) => {
                let u = apply(self.j, s0);
                let c = 0.5 * dot(&u, &u) + dot(self.g, s0) + 0.5 * self.weighted(s0, s0);
                (a, b + dot(&u, &v) + self.weighted(s0, s), c)
            }
        }
    }
}

/// The least value of `a t^2 + b t + c` between two points, and where it is.
pub(super) fn least((a, b, c): (f64, f64, f64), from: f64, to: f64) -> (f64, f64) {
    let y = |t: f64| t * (a * t + b) + c;
    let mut best = (from, y(from));
    let middle = -0.5 * b / a;
    let inner = (a != 0.0 && from < middle && middle < to).then_some(middle);
    for t in [Some(to), inner].into_iter().flatten() {
        if y(t) < best.1 {
            best = (t, y(t));
        }
    }
    best
}

/// The step in the trust region, cut where it leaves the bounds, reflected from them, or along the
/// gradient: the best of them, scaled and unscaled, and the decrease the model promises.
#[allow(clippy::too_many_arguments)]
fn select(
    x: &[f64],
    model: &Model<'_>,
    p_h: Vec<f64>,
    d: &[f64],
    delta: f64,
    b: &Bounds,
    theta: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let p = times(d, &p_h);
    let inside = (0..x.len()).all(|i| {
        let y = x[i] + p[i];
        y >= b.lower[i] && y <= b.upper[i]
    });
    if inside {
        let v = model.value(&p_h);
        return (p, p_h, -v);
    }
    let by = |t: f64, v: &[f64]| v.iter().map(|v| t * v).collect::<Vec<f64>>();
    let (stride, hits) = to_bound(x, &p, b);
    let mut r_h: Vec<f64> = p_h
        .iter()
        .zip(&hits)
        .map(|(p, &h)| if h { -p } else { *p })
        .collect();
    let mut r = times(d, &r_h);
    let (p, p_h) = (by(stride, &p), by(stride, &p_h));
    let on_bound = step(x, 1.0, &p);
    let to_region = intersect(&p_h, &r_h, delta);
    let (to_box, _) = to_bound(&on_bound, &r, b);
    let far = to_box.min(to_region);
    let (low, high) = if far > 0.0 {
        let high = if far == to_box {
            theta * to_box
        } else {
            to_region
        };
        ((1.0 - theta) * stride / far, high)
    } else {
        (0.0, -1.0)
    };
    let mut r_value = f64::INFINITY;
    if low <= high {
        let (t, v) = least(model.along(&r_h, Some(&p_h)), low, high);
        r_value = v;
        r_h = step(&p_h, t, &r_h);
        r = times(&r_h, d);
    }
    let (p, p_h) = (by(theta, &p), by(theta, &p_h));
    let p_value = model.value(&p_h);
    let ag_h: Vec<f64> = model.g.iter().map(|g| -g).collect();
    let ag = times(d, &ag_h);
    let to_region = delta / norm(&ag_h);
    let (to_box, _) = to_bound(x, &ag, b);
    let far = if to_box < to_region {
        theta * to_box
    } else {
        to_region
    };
    let (t, ag_value) = least(model.along(&ag_h, None), 0.0, far);
    if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r, r_h, -r_value)
    } else {
        (by(t, &ag), by(t, &ag_h), -ag_value)
    }
}

/// The positive `t` at which `x + t * s` leaves the trust region.
fn intersect(x: &[f64], s: &[f64], delta: f64) -> f64 {
    let (a, b) = (dot(s, s), dot(x, s));
    let c = (dot(x, x) - delta * delta).min(0.0);
    let q = -(b + (b * b - a * c).sqrt().copysign(b));
    (q / a).max(c / q)
}

/// Singular values with what is needed of the vectors to solve in the trust region.
struct Solver {
    s: Vec<f64>,
    v: Mat<f64>,
    /// The left vectors times the residuals.
    uf: Vec<f64>,
    tall: Option<usize>,
}

impl Solver {
    /// For `j`, with `extra` as a diagonal matrix below it if there are bounds.
    fn new(j: &Mat<f64>, extra: Option<&[f64]>, f: &[f64]) -> Result<Self> {
        let (m, n) = (j.nrows(), j.ncols());
        let augmented = extra.map(|e| {
            Mat::from_fn(m + n, n, |i, c| match i.checked_sub(m) {
                None => j[(i, c)],
                Some(i) if i == c => e[c],
                Some(_) => 0.0,
            })
        });
        let a = augmented.as_ref().unwrap_or(j);
        let (u, s, v) = par::with(n, |par| svd_one(a.as_ref(), Vectors::Thin, par))?;
        let mut f = f.to_vec();
        f.resize(a.nrows(), 0.0);
        Ok(Solver {
            uf: apply_transpose(&u, &f),
            s,
            v,
            tall: (m >= n).then_some(m),
        })
    }

    /// The step in the region of radius `delta`, to a hundredth, and its damping (Moré 1977).
    fn solve(&self, delta: f64, before: f64) -> (Vec<f64>, f64) {
        let suf = times(&self.s, &self.uf);
        let minus = |x: Vec<f64>| {
            apply(&self.v, &x)
                .into_iter()
                .map(|x| -x)
                .collect::<Vec<_>>()
        };
        let last = self.s[self.s.len() - 1];
        let full = self
            .tall
            .is_some_and(|m| last > f64::EPSILON * m as f64 * self.s[0]);
        if full {
            let p = minus(self.uf.iter().zip(&self.s).map(|(u, s)| u / s).collect());
            if norm(&p) <= delta {
                return (p, 0.0);
            }
        }
        let phi = |alpha: f64| {
            let q: Vec<f64> = self.s.iter().map(|s| s * s + alpha).collect();
            let length = norm(&suf.iter().zip(&q).map(|(a, b)| a / b).collect::<Vec<_>>());
            let sum: f64 = suf.iter().zip(&q).map(|(a, b)| a * a / b.powi(3)).sum();
            (length - delta, -sum / length)
        };
        let mut high = norm(&suf) / delta;
        let mut low = 0.0;
        if full {
            let (v, slope) = phi(0.0);
            low = -v / slope;
        }
        let guess = |low: f64, high: f64| (0.001 * high).max((low * high).sqrt());
        let mut alpha = if !full && before == 0.0 {
            guess(low, high)
        } else {
            before
        };
        for _ in 0..10 {
            if alpha < low || alpha > high {
                alpha = guess(low, high);
            }
            let (v, slope) = phi(alpha);
            if v < 0.0 {
                high = alpha;
            }
            let ratio = v / slope;
            low = low.max(alpha - ratio);
            alpha -= (v + delta) * ratio / delta;
            if v.abs() < 0.01 * delta {
                break;
            }
        }
        let p = minus(
            suf.iter()
                .zip(&self.s)
                .map(|(a, s)| a / (s * s + alpha))
                .collect(),
        );
        let k = delta / norm(&p);
        (p.into_iter().map(|p| p * k).collect(), alpha)
    }
}

/// `least_squares(method="trf")`: the minimum of half the sum of the losses of the squared
/// residuals `f`, inside bounds.
pub fn trf(
    f: VectorFn<'_>,
    x0: &Array,
    jacobian: Derivative<'_>,
    mut loss: Loss<'_>,
    options: TrustOptions,
    mut callback: Option<Callback<'_>>,
) -> Result<LeastSquares> {
    let mut x = elements(x0)?;
    let n = x.len();
    let b = options.bounds.clone().unwrap_or_else(|| Bounds::none(n));
    b.check(n)?;
    let bounded = b.lower.iter().chain(&b.upper).any(|b| b.is_finite());
    if (0..n).any(|i| b.lower[i] >= b.upper[i]) {
        return Err(value(
            "Each lower bound must be strictly less than each upper bound.",
        ));
    }
    if (0..n).any(|i| !(x[i] >= b.lower[i] && x[i] <= b.upper[i])) {
        return Err(value("Initial guess is outside of provided bounds"));
    }
    if n == 0 {
        return Err(value("`x0` must not be empty."));
    }
    x = strictly_inside(&x, &b, 1e-10);
    let mut system = System::new(f, jacobian, b.clone());
    let mut f_true = system.value(&x)?;
    if f_true.is_empty() || !f_true.iter().all(|f| f.is_finite()) {
        return Err(value("Residuals are not finite in the initial point."));
    }
    let mut j = system.jacobian(&x, &f_true)?;
    let (mut nfev, mut njev) = (1, 1);
    let max_nfev = options.max_nfev.unwrap_or(100 * n);
    let mut fw = f_true.clone();
    let mut cost = loss.cost(&fw, options.f_scale)?;
    if let Some((_, rho)) = loss.at(&fw, options.f_scale)? {
        weigh(&mut fw, &mut j, &rho);
    }
    let mut g = apply_transpose(&j, &fw);
    let columns = |j: &Mat<f64>| {
        (0..n)
            .map(|c| norm(j.col_as_slice(c)))
            .collect::<Vec<f64>>()
    };
    let mut inverse: Vec<f64> = match &options.x_scale {
        None => vec![1.0; n],
        Some(Scale::Jacobian) => columns(&j)
            .into_iter()
            .map(|s| if s == 0.0 { 1.0 } else { s })
            .collect(),
        Some(Scale::Values(s)) if s.len() != n || !s.iter().all(|&s| s > 0.0 && s.is_finite()) => {
            return Err(value(
                "`x_scale` must be 'jac' or array_like with positive numbers.",
            ));
        }
        Some(Scale::Values(s)) => s.iter().map(|s| 1.0 / s).collect(),
    };
    // Distances to the bounds that the gradient points at (Coleman and Li), and their derivatives.
    let distances = |x: &[f64], g: &[f64]| -> (Vec<f64>, Vec<f64>) {
        (0..n)
            .map(|i| {
                if g[i] < 0.0 && b.upper[i].is_finite() {
                    (b.upper[i] - x[i], -1.0)
                } else if g[i] > 0.0 && b.lower[i].is_finite() {
                    (x[i] - b.lower[i], 1.0)
                } else {
                    (1.0, 0.0)
                }
            })
            .unzip()
    };
    let rescale = |v: &mut [f64], dv: &[f64], inverse: &[f64]| {
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= inverse[i];
            }
        }
    };
    let (mut v, dv) = distances(&x, &g);
    rescale(&mut v, &dv, &inverse);
    let start: Vec<f64> = (0..n).map(|i| x[i] * inverse[i] / v[i].sqrt()).collect();
    let mut delta = norm(&start);
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut alpha = 0.0;
    let mut status = None;
    let optimality = loop {
        let (mut v, dv) = distances(&x, &g);
        let g_norm = norm_inf(&times(&g, &v));
        if g_norm < options.gtol {
            status = Some(1);
        }
        if status.is_some() || nfev >= max_nfev {
            break g_norm;
        }
        rescale(&mut v, &dv, &inverse);
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() / inverse[i]).collect();
        let diag: Vec<f64> = (0..n).map(|i| g[i] * dv[i] / inverse[i]).collect();
        let g_h = times(&d, &g);
        let j_h = Mat::from_fn(j.nrows(), n, |i, c| j[(i, c)] * d[c]);
        let root: Vec<f64> = diag.iter().map(|d| d.sqrt()).collect();
        let solver = Solver::new(&j_h, bounded.then_some(&root[..]), &fw)?;
        let model = Model {
            j: &j_h,
            g: &g_h,
            diag: bounded.then_some(&diag[..]),
        };
        let theta = (1.0 - g_norm).max(0.995);
        let mut gained = -1.0;
        let mut next = None;
        while gained <= 0.0 && nfev < max_nfev {
            let (p_h, damping) = solver.solve(delta, alpha);
            alpha = damping;
            let (s, s_h, predicted) = if bounded {
                select(&x, &model, p_h, &d, delta, &b, theta)
            } else {
                let predicted = -model.value(&p_h);
                (times(&d, &p_h), p_h, predicted)
            };
            let mut at = step(&x, 1.0, &s);
            if bounded {
                at = strictly_inside(&at, &b, 0.0);
            }
            let f_new = system.value(&at)?;
            if f_new.len() != f_true.len() {
                return Err(value("The function gives results of different sizes."));
            }
            nfev += 1;
            let length = norm(&s_h);
            if !f_new.iter().all(|f| f.is_finite()) {
                delta = 0.25 * length;
                continue;
            }
            let cost_new = loss.cost(&f_new, options.f_scale)?;
            gained = cost - cost_new;
            let ratio = if predicted > 0.0 {
                gained / predicted
            } else if predicted == 0.0 && gained == 0.0 {
                1.0
            } else {
                0.0
            };
            let mut radius = delta;
            if ratio < 0.25 {
                radius = 0.25 * length;
            } else if ratio > 0.75 && length > 0.95 * delta {
                radius *= 2.0;
            }
            let small_f = gained < options.ftol * cost && ratio > 0.25;
            let small_x = norm(&s) < options.xtol * (options.xtol + norm(&x));
            status = match (small_f, small_x) {
                (true, true) => Some(4),
                (true, false) => Some(2),
                (false, true) => Some(3),
                _ => None,
            };
            next = Some((at, f_new, cost_new));
            if status.is_some() {
                break;
            }
            alpha *= delta / radius;
            delta = radius;
        }
        if gained > 0.0
            && let Some((at, f_new, cost_new)) = next
        {
            (x, f_true, cost) = (at, f_new, cost_new);
            j = system.jacobian(&x, &f_true)?;
            njev += 1;
            fw.clone_from(&f_true);
            if let Some((_, rho)) = loss.at(&fw, options.f_scale)? {
                weigh(&mut fw, &mut j, &rho);
            }
            g = apply_transpose(&j, &fw);
            if matches!(options.x_scale, Some(Scale::Jacobian)) {
                for (i, s) in inverse.iter_mut().zip(columns(&j)) {
                    *i = i.max(s);
                }
            }
        }
        if let Some(c) = &mut callback
            && c(&array(&x), cost)?
        {
            status = Some(-2);
            break g_norm;
        }
    };
    let active_mask = if bounded {
        active(&x, &b, options.xtol)
    } else {
        vec![0; n]
    };
    Ok(LeastSquares {
        cost,
        fun: array(&f_true),
        jac: from_matrix(&j),
        grad: array(&g),
        optimality,
        active_mask,
        nfev,
        njev,
        status: status.unwrap_or(0),
        x: array(&x),
    })
}
