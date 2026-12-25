//! `minimize(method="COBYLA")`: M. J. D. Powell's method of linear approximations over a simplex, after PRIMA's
//! version of it in SciPy (`pyprima`, by Zaikun Zhang).

use numers::{Array, Result};

use super::Bounds;
use super::vector::{array, dot, elements, norm, step, value};

const EPS: f64 = f64::EPSILON;
/// Values of the objective and of the constraints are cut off here.
const HUGE: f64 = 1e30;
/// Variables with bounds beyond this have none.
const UNBOUNDED: f64 = f64::MAX / 4.0;

/// The settings of [`cobyla`].
#[derive(Clone, Copy, Debug)]
pub struct CobylaOptions {
    /// The first radius of the trust region: a reasonable first change of the variables.
    pub rhobeg: f64,
    /// The last radius, the accuracy of the variables.
    pub rhoend: f64,
    /// Calls of the function, at least `n + 2`.
    pub maxfun: usize,
    /// The violation of constraints that is taken as none.
    pub ctol: f64,
    /// Stop when a point without violation has a value this small.
    pub ftarget: f64,
}

impl Default for CobylaOptions {
    fn default() -> Self {
        CobylaOptions {
            rhobeg: 1.0,
            rhoend: 1e-4,
            maxfun: 1000,
            ctol: EPS.sqrt(),
            ftarget: f64::NEG_INFINITY,
        }
    }
}

/// Why [`cobyla`] stopped. The numbers are those of PRIMA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CobylaStatus {
    /// The trust region has its last radius.
    SmallRadius = 0,
    /// `ftarget` is reached.
    Target = 1,
    /// `maxfun` calls are made.
    MaxEvaluations = 3,
    /// Too many iterations.
    MaxIterations = 20,
    /// A variable is NaN or infinite.
    NotANumberVariable = -1,
    /// The function or a constraint is NaN or infinite.
    NotANumberValue = -2,
    /// Rounding errors are too large to go on.
    Rounding = 7,
    /// The callback said so.
    Stopped = 30,
}

/// The result of [`cobyla`].
#[derive(Clone, Debug)]
pub struct Cobyla {
    /// The best point.
    pub x: Array,
    /// The function there.
    pub fun: f64,
    /// The greatest violation of a constraint or a bound there.
    pub violation: f64,
    /// Calls of the function.
    pub nfev: usize,
    /// Why it stopped.
    pub status: CobylaStatus,
}

/// Where [`cobyla`] is after an iteration.
#[derive(Clone, Debug)]
pub struct CobylaIterate {
    /// The best point so far.
    pub x: Array,
    /// The function there.
    pub fun: f64,
    /// Calls of the function.
    pub nfev: usize,
    /// Iterations.
    pub nit: usize,
    /// The greatest violation there.
    pub violation: f64,
}

/// The function and the values `c(x)` of the constraints `c(x) <= 0` at a point.
pub type ConstrainedFn<'a> = &'a mut dyn FnMut(&Array) -> Result<(f64, Array)>;

/// Called after each iteration; `true` stops.
pub type CobylaCallback<'a> = &'a mut dyn FnMut(&CobylaIterate) -> Result<bool>;

/// `A x <= b`, or `A x = b`: the rows of `A` and `b`.
#[derive(Clone, Debug, Default)]
pub struct LinearRows {
    /// One row for each constraint.
    pub a: Vec<Vec<f64>>,
    /// Their right-hand sides.
    pub b: Vec<f64>,
}

fn moderate_value(f: f64) -> f64 {
    if f.is_nan() {
        HUGE
    } else {
        f.clamp(-f64::MAX, HUGE)
    }
}

fn moderate_constraint(c: f64) -> f64 {
    if c.is_nan() {
        HUGE
    } else {
        c.clamp(-HUGE, HUGE)
    }
}

/// `max(0, c)`, NaN if there is one.
fn violation_of(c: impl IntoIterator<Item = f64>) -> f64 {
    c.into_iter()
        .fold(0.0, |m, c| if c.is_nan() || c > m { c } else { m })
}

/// Columns of equal length.
type Columns = Vec<Vec<f64>>;

/// The first index where `key` is the least, a NaN counting as less than everything.
pub(super) fn first_least(values: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, v) in values.into_iter().enumerate() {
        if i == 0 || (v < best.1 || v.is_nan() && !best.1.is_nan()) {
            best = (i, v);
        }
    }
    best.0
}

pub(super) fn first_greatest(values: impl IntoIterator<Item = f64>) -> usize {
    first_least(values.into_iter().map(|v| -v))
}

/// `x @ columns`
fn row_times(x: &[f64], columns: &[Vec<f64>]) -> Vec<f64> {
    columns.iter().map(|c| dot(x, c)).collect()
}

/// `matrix @ x` for a matrix of rows.
fn rows_times(rows: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    rows.iter().map(|r| dot(r, x)).collect()
}

/// The inverse of the square matrix whose columns are `columns`, as rows.
fn inverse(columns: &[Vec<f64>]) -> Vec<Vec<f64>> {
    use faer::linalg::solvers::DenseSolveCore;
    let n = columns.len();
    let a = faer::Mat::from_fn(n, n, |i, j| columns[j][i]);
    let inverse = a.partial_piv_lu().inverse();
    (0..n)
        .map(|i| (0..n).map(|j| inverse[(i, j)]).collect())
        .collect()
}

/// The greatest element of `|simi @ sim - I|`, where `sim` has the columns of the edges.
fn inverse_error(simi: &[Vec<f64>], edges: &[Vec<f64>]) -> f64 {
    let n = simi.len();
    let mut worst: f64 = 0.0;
    for (i, row) in simi.iter().enumerate() {
        for (j, edge) in edges.iter().enumerate().take(n) {
            let e = (dot(row, edge) - f64::from(u8::from(i == j))).abs();
            if e.is_nan() || worst.is_nan() {
                worst = f64::NAN;
            } else {
                worst = worst.max(e);
            }
        }
    }
    worst
}

/// The simplex, and the function and the constraints at its corners. Column `n` of `sim` is the best corner, the
/// others are the edges from it.
#[derive(Clone)]
struct Simplex {
    sim: Columns,
    /// The inverse of the edges, by rows.
    simi: Vec<Vec<f64>>,
    f: Vec<f64>,
    /// The constraints at each corner.
    con: Columns,
    /// The violation at each corner.
    cv: Vec<f64>,
}

impl Simplex {
    fn n(&self) -> usize {
        self.simi.len()
    }

    /// The corner that the merit function likes best.
    fn best(&self, penalty: f64) -> usize {
        let n = self.n();
        let phi: Vec<f64> = self
            .f
            .iter()
            .zip(&self.cv)
            .map(|(f, c)| f + penalty * c)
            .collect();
        let least = phi.iter().copied().fold(f64::INFINITY, f64::min);
        let better = least < phi[n] || (0..=n).any(|j| self.cv[j] < self.cv[n] && phi[j] <= phi[n]);
        match better {
            true => first_least((0..=n).map(|j| {
                if phi[j] > least {
                    f64::INFINITY
                } else {
                    self.cv[j]
                }
            })),
            false => n,
        }
    }

    /// Take a new inverse if the updated one has become poor; `false` if neither is good.
    fn keep_inverse(&mut self) -> bool {
        let n = self.n();
        let mut error = inverse_error(&self.simi, &self.sim[..n]);
        if error > 0.1 || error.is_nan() {
            let test = inverse(&self.sim[..n]);
            let test_error = inverse_error(&test, &self.sim[..n]);
            if test_error < error || (error.is_nan() && !test_error.is_nan()) {
                self.simi = test;
                error = test_error;
            }
        }
        error <= 1.0
    }

    /// Make the best corner the one that the edges go from; `false` if rounding spoils it.
    fn update_pole(&mut self, penalty: f64) -> bool {
        let n = self.n();
        let best = self.best(penalty);
        let old = (self.sim.clone(), self.simi.clone());
        if best < n {
            let edge = std::mem::replace(&mut self.sim[best], vec![0.0; n]);
            self.sim[n] = step(&self.sim[n], 1.0, &edge);
            for other in &mut self.sim[..n] {
                *other = step(other, -1.0, &edge);
            }
            let sum: Vec<f64> = (0..n)
                .map(|j| self.simi.iter().map(|r| r[j]).sum())
                .collect();
            self.simi[best] = sum.iter().map(|s| -s).collect();
        }
        if !self.keep_inverse() {
            (self.sim, self.simi) = old;
            return false;
        }
        if best < n {
            self.f.swap(best, n);
            self.con.swap(best, n);
            self.cv.swap(best, n);
        }
        true
    }

    /// Replace corner `drop` by the pole moved by `d`, where the values are these.
    fn replace(
        &mut self,
        drop: usize,
        d: &[f64],
        f: f64,
        con: Vec<f64>,
        cv: f64,
        penalty: f64,
    ) -> bool {
        let n = self.n();
        if drop < n {
            self.sim[drop] = d.to_vec();
            let scale = dot(&self.simi[drop], d);
            let row: Vec<f64> = self.simi[drop].iter().map(|v| v / scale).collect();
            let along = rows_times(&self.simi, d);
            for (r, a) in self.simi.iter_mut().zip(along) {
                *r = step(r, -a, &row);
            }
            self.simi[drop] = row;
        } else {
            self.sim[n] = step(&self.sim[n], 1.0, d);
            for other in &mut self.sim[..n] {
                *other = step(other, -1.0, d);
            }
            let along = rows_times(&self.simi, d);
            let sum: Vec<f64> = (0..n)
                .map(|j| self.simi.iter().map(|r| r[j]).sum())
                .collect();
            let rest = 1.0 - along.iter().sum::<f64>();
            let over: Vec<f64> = sum.iter().map(|s| s / rest).collect();
            for (r, a) in self.simi.iter_mut().zip(along) {
                *r = step(r, a, &over);
            }
        }
        if !self.keep_inverse() {
            return false;
        }
        self.f[drop] = f;
        self.con[drop] = con;
        self.cv[drop] = cv;
        self.update_pole(penalty)
    }

    fn edge_lengths(&self) -> impl Iterator<Item = f64> + '_ {
        self.sim[..self.n()].iter().map(|e| dot(e, e))
    }

    /// The gradients of the models of the objective and of the constraints: `linear` rows are known.
    fn models(&self, linear: &[Vec<f64>]) -> (Vec<f64>, Columns) {
        let n = self.n();
        let gradient = |values: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let base = values(n);
            let rise: Vec<f64> = (0..n).map(|i| values(i) - base).collect();
            (0..n)
                .map(|j| rise.iter().zip(&self.simi).map(|(r, row)| r * row[j]).sum())
                .collect()
        };
        let g = gradient(&|i| self.f[i]);
        let mut a = linear.to_vec();
        let nonlinear = linear.len()..self.con[n].len();
        a.extend(nonlinear.map(|k| gradient(&|i| self.con[i][k])));
        (g, a)
    }
}

/// The ratio of the change of the function to that of the constraints over the simplex.
fn change_ratio(s: &Simplex) -> f64 {
    let low = s.f.iter().copied().fold(f64::INFINITY, f64::min);
    let high = s.f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut denominator = f64::INFINITY;
    let mut any = false;
    for k in 0..s.con[0].len() {
        let values = s.con.iter().map(|c| -c[k]);
        let least = values.clone().fold(f64::INFINITY, f64::min);
        let most = values.fold(f64::NEG_INFINITY, f64::max);
        if least < 0.5 * most {
            any = true;
            denominator = denominator.min(most.max(0.0) - least);
        }
    }
    if any && low < high {
        (high - low) / denominator
    } else {
        0.0
    }
}

/// Givens' rotation `[[c, s], [-s, c]]` that turns `(x, y)` to `(r, 0)`: `(c, s)`.
fn rotation(x: f64, y: f64) -> (f64, f64) {
    let (small, big) = (f64::MIN_POSITIVE.sqrt(), (f64::MAX / 2.1).sqrt());
    if x.is_nan() || y.is_nan() {
        (1.0, 0.0)
    } else if x.is_infinite() && y.is_infinite() {
        (
            std::f64::consts::FRAC_1_SQRT_2.copysign(x),
            std::f64::consts::FRAC_1_SQRT_2.copysign(y),
        )
    } else if x == 0.0 && y == 0.0 {
        (1.0, 0.0)
    } else if y.abs() <= EPS * x.abs() {
        (1.0f64.copysign(x), 0.0)
    } else if x.abs() <= EPS * y.abs() {
        (0.0, 1.0f64.copysign(y))
    } else if [x, y].iter().all(|v| small < v.abs() && v.abs() < big) {
        let r = norm(&[x, y]);
        (x / r, y / r)
    } else if x.abs() > y.abs() {
        let t = y / x;
        let u = 1f64.max(t.abs()).max((1.0 + t * t).sqrt()).copysign(x);
        (1.0 / u, t / u)
    } else {
        let t = x / y;
        let u = 1f64.max(t.abs()).max((1.0 + t * t).sqrt()).copysign(y);
        (t / u, 1.0 / u)
    }
}

/// Columns `k` and `k + 1` of `q` become `c * a + s * b` and `c * b - s * a`, of its columns `a` and `b`.
fn turn(q: &mut [Vec<f64>], k: usize, (c, s): (f64, f64), swapped: bool) {
    let (mut a, mut b) = (q[k].clone(), q[k + 1].clone());
    if swapped {
        std::mem::swap(&mut a, &mut b);
    }
    q[k] = a.iter().zip(&b).map(|(a, b)| c * a + s * b).collect();
    q[k + 1] = a.iter().zip(&b).map(|(a, b)| c * b - s * a).collect();
}

/// Whether `x` is nothing next to `reference`.
fn minor(x: f64, reference: f64) -> bool {
    let near = reference.abs() + 0.1 * x.abs();
    let far = reference.abs() + 0.2 * x.abs();
    reference.abs() >= near || near >= far
}

/// Add the column `c` to the factorization `Q R` of the `n` active columns.
fn add_column(c: &[f64], q: &mut [Vec<f64>], diagonal: &mut [f64], mut n: usize) -> usize {
    let m = q.len();
    let mut cq = row_times(c, q);
    let sizes: Vec<f64> = q
        .iter()
        .map(|col| col.iter().zip(c).map(|(q, c)| (q * c).abs()).sum())
        .collect();
    for (v, &size) in cq.iter_mut().zip(&sizes) {
        if minor(*v, size) {
            *v = 0.0;
        }
    }
    for k in (n..m.saturating_sub(1)).rev() {
        if cq[k + 1].abs() > 0.0 {
            turn(q, k, rotation(cq[k], cq[k + 1]), false);
            cq[k] = cq[k].hypot(cq[k + 1]);
        }
    }
    if n < m && cq[n].abs() > EPS * EPS && !minor(cq[n], sizes[n]) {
        n += 1;
    }
    if n >= 1 && n <= m {
        diagonal[n - 1] = cq[n - 1];
    }
    n
}

/// Move the active column `i` to be the last.
fn move_column(a: &[&Vec<f64>], q: &mut [Vec<f64>], diagonal: &mut [f64], i: usize) {
    let n = a.len();
    for k in i..n.saturating_sub(1) {
        let g = rotation(diagonal[k + 1], dot(&q[k], a[k + 1]));
        turn(q, k, g, true);
    }
    for k in i..n.saturating_sub(1) {
        diagonal[k] = dot(&q[k], a[k + 1]);
    }
    diagonal[n - 1] = dot(&q[n - 1], a[i]);
}

/// The least squares solution of the columns `a` with `b`.
fn least_squares(a: &[&Vec<f64>], b: &[f64]) -> Vec<f64> {
    use faer::linalg::solvers::SolveLstsqCore;
    if a.is_empty() {
        return Vec::new();
    }
    let matrix = faer::Mat::from_fn(b.len(), a.len(), |i, j| a[j][i]);
    let mut x = faer::Mat::from_fn(b.len(), 1, |i, _| b[i]);
    matrix
        .qr()
        .solve_lstsq_in_place_with_conj(faer::Conj::No, x.as_mut());
    (0..a.len()).map(|i| x[(i, 0)]).collect()
}

/// Powell's linear program: the step in the ball of radius `delta` that lowers the greatest violation of
/// `a_i^T d <= b_i` first and then `g^T d`, by an active set.
struct Linear {
    a: Columns,
    b: Vec<f64>,
    delta: f64,
    active: Vec<usize>,
    count: usize,
    d: Vec<f64>,
    multipliers: Vec<f64>,
    z: Columns,
}

impl Linear {
    /// Stage 1 lowers the violation of the first `m` columns, stage 2 the last column.
    fn stage(&mut self, second: bool) {
        let n = self.d.len();
        let all = self.a.len();
        let mcon = if second { all } else { all - 1 };
        let mut saved = vec![0.0; n];
        let mut changes = vec![0.0; mcon];
        let mut diagonal = vec![0.0; n];
        let mut towards = vec![0.0; n];
        let (constraints, mut incoming, mut violation);
        if !second {
            self.active = (0..mcon).collect();
            self.count = 0;
            let worst = violation_of(self.b[..mcon].iter().map(|b| -b));
            violation = worst;
            self.multipliers = self.b[..mcon].iter().map(|b| worst + b).collect();
            if mcon == 0 || worst <= 0.0 || self.b[..mcon].iter().all(|b| b.is_nan()) {
                return;
            }
            let mut most = None;
            for (i, b) in self.b[..mcon].iter().enumerate() {
                if !b.is_nan() && most.is_none_or(|(_, v)| -b > v) {
                    most = Some((i, -b));
                }
            }
            incoming = most.map_or(0, |m| m.0) as isize;
            constraints = mcon;
        } else {
            if dot(&self.d, &self.d) >= self.delta * self.delta {
                return;
            }
            self.active.push(mcon - 1);
            self.multipliers.push(0.0);
            constraints = mcon - 1;
            incoming = mcon as isize - 1;
            violation =
                violation_of((0..constraints).map(|i| dot(&self.d, &self.a[i]) - self.b[i]));
        }
        for k in 0..self.count {
            diagonal[k] = dot(&self.z[k], &self.a[self.active[k]]);
        }
        let mut best_so_far = f64::MAX;
        let mut count_before = self.count;
        let mut failures = 0;
        let tiny = |v: f64| v.is_nan() || v.abs() <= EPS * EPS;
        // Index `count - 1` of the last active one, which is the last of all if there is none, as in Python.
        let last = |count: usize| if count == 0 { n - 1 } else { count - 1 };
        for _ in 0..10000.min(100 * constraints.max(n)) {
            let now = if second {
                dot(&self.d, &self.a[mcon - 1])
            } else {
                violation
            };
            if now < best_so_far || self.count > count_before {
                count_before = self.count;
                failures = 0;
            } else {
                failures += 1;
            }
            best_so_far = best_so_far.min(now);
            if failures == 3 {
                break;
            }
            let i = incoming as usize;
            if i >= self.count {
                saved[..self.count].copy_from_slice(&diagonal[..self.count]);
                let before = self.count;
                let column = self.a[self.active[i]].clone();
                self.count = add_column(&column, &mut self.z, &mut diagonal, self.count);
                if self.count == before + 1 {
                    if self.count != i + 1 {
                        self.multipliers[i] = self.multipliers[self.count - 1];
                        self.multipliers[self.count - 1] = 0.0;
                        self.active.swap(i, self.count - 1);
                    } else {
                        self.multipliers[self.count - 1] = 0.0;
                    }
                } else {
                    // The column depends on the active ones: one of those has to leave.
                    let columns: Vec<&Vec<f64>> = self.active[..self.count]
                        .iter()
                        .map(|&k| &self.a[k])
                        .collect();
                    let along = least_squares(&columns, &column);
                    changes[..self.count].copy_from_slice(&along);
                    if !changes[..self.count].iter().any(|&v| v > 0.0) {
                        break;
                    }
                    changes[self.count..].fill(-1.0);
                    let fraction = (0..self.count)
                        .map(|k| {
                            if changes[k] > 0.0 {
                                self.multipliers[k] / changes[k]
                            } else {
                                f64::MAX
                            }
                        })
                        .fold(f64::INFINITY, f64::min);
                    for (m, c) in self.multipliers[..self.count].iter_mut().zip(&changes) {
                        let v = *m - fraction * c;
                        *m = if v < 0.0 { 0.0 } else { v };
                    }
                    if tiny(diagonal[last(self.count)]) {
                        break;
                    }
                    let k = last(self.count);
                    self.multipliers[i] = 0.0;
                    self.multipliers[k] = fraction;
                    self.active.swap(i, k);
                }
                if second && self.active[last(self.count)] != mcon - 1 {
                    if self.count <= 1 {
                        break;
                    }
                    let columns: Vec<&Vec<f64>> = self.active[..self.count]
                        .iter()
                        .map(|&k| &self.a[k])
                        .collect();
                    move_column(
                        &columns,
                        &mut self.z,
                        &mut diagonal[..self.count],
                        self.count - 2,
                    );
                    self.active.swap(self.count - 2, self.count - 1);
                    self.multipliers.swap(self.count - 2, self.count - 1);
                }
                let k = last(self.count);
                if tiny(diagonal[k]) {
                    break;
                }
                if !second {
                    let t = (dot(&towards, &self.a[self.active[k]]) + 1.0) / diagonal[k];
                    towards = step(&towards, -t, &self.z[k]);
                } else {
                    towards = self.z[k].iter().map(|z| -1.0 / diagonal[k] * z).collect();
                }
            } else {
                let columns: Vec<&Vec<f64>> = self.active[..self.count]
                    .iter()
                    .map(|&k| &self.a[k])
                    .collect();
                move_column(&columns, &mut self.z, &mut diagonal[..self.count], i);
                self.active[i..self.count].rotate_left(1);
                self.multipliers[i..self.count].rotate_left(1);
                self.count -= 1;
                if self.count > 0 && tiny(diagonal[self.count - 1]) {
                    break;
                }
                if !second {
                    let t = dot(&towards, &self.z[self.count]);
                    towards = step(&towards, -t, &self.z[self.count]);
                } else {
                    let k = last(self.count);
                    towards = self.z[k].iter().map(|z| -1.0 / diagonal[k] * z).collect();
                }
            }
            let room = self.delta * self.delta - dot(&self.d, &self.d);
            let length = dot(&towards, &towards);
            let along = dot(&towards, &self.d);
            if room <= 0.0 || length <= EPS * self.delta * self.delta || along.is_nan() {
                break;
            }
            let root = (length * room + along * along)
                .sqrt()
                .max(along.abs())
                .max((length * room).sqrt());
            let mut far = if along > 0.0 {
                room / (root + along)
            } else {
                (root - along) / length
            };
            if far <= 0.0 || !far.is_finite() {
                break;
            }
            if !second {
                if minor(violation, far) {
                    break;
                }
                far = far.min(violation);
            }
            let next = step(&self.d, far, &towards);
            if !second {
                violation = violation_of(
                    self.active[..self.count]
                        .iter()
                        .map(|&k| dot(&next, &self.a[k]) - self.b[k]),
                );
            }
            let columns: Vec<&Vec<f64>> = self.active[..self.count]
                .iter()
                .map(|&k| &self.a[k])
                .collect();
            for (c, v) in changes.iter_mut().zip(least_squares(&columns, &next)) {
                *c = -v;
            }
            if second && self.count > 0 {
                let k = self.count - 1;
                changes[k] = changes[k].max(0.0);
            }
            for k in self.count..mcon {
                let a = &self.a[self.active[k]];
                let b = self.b[self.active[k]];
                let shift = violation - (dot(&next, a) - b);
                let size: f64 = next
                    .iter()
                    .zip(a)
                    .map(|(x, a)| x.abs() * a.abs())
                    .sum::<f64>()
                    + b.abs()
                    + violation;
                changes[k] = if minor(shift, size) { 0.0 } else { shift };
            }
            let fractions = self
                .multipliers
                .iter()
                .zip(&changes)
                .map(|(&m, &c)| if c < 0.0 { m / (m - c) } else { f64::MAX });
            let all: Vec<f64> = std::iter::once(1.0).chain(fractions).collect();
            let first = first_least(all.iter().copied());
            incoming = first as isize - 1;
            let fraction = all[first];
            let old = self.d.clone();
            self.d = self
                .d
                .iter()
                .zip(&next)
                .map(|(d, n)| (1.0 - fraction) * d + fraction * n)
                .collect();
            for (m, c) in self.multipliers.iter_mut().zip(&changes) {
                let v = (1.0 - fraction) * *m + fraction * c;
                *m = if v < 0.0 { 0.0 } else { v };
            }
            let sizes = |v: &[f64]| v.iter().map(|v| v.abs()).sum::<f64>().is_finite();
            if !(sizes(&self.d) && sizes(&self.multipliers)) {
                self.d = old;
                break;
            }
            if !second {
                violation = violation_of((0..mcon).map(|i| dot(&self.d, &self.a[i]) - self.b[i]));
            }
            if incoming < 0 || incoming >= mcon as isize {
                break;
            }
        }
    }
}

/// The step of the trust region: see [`Linear`]. The constraints are `constraints + gradients^T d <= 0`.
fn linear_step(gradients: &[Vec<f64>], constraints: &[f64], delta: f64, g: &[f64]) -> Vec<f64> {
    let n = g.len();
    let mut a: Columns = gradients.to_vec();
    a.push(g.to_vec());
    let mut b: Vec<f64> = constraints.iter().map(|c| -c).collect();
    b.push(0.0);
    for (column, b) in a.iter_mut().zip(&mut b) {
        let largest = column.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if largest > 1e12 {
            let scale = (2.0 * f64::MIN_POSITIVE).max(1.0 / largest);
            column.iter_mut().for_each(|v| *v *= scale);
            *b *= scale;
        }
    }
    let identity = (0..n)
        .map(|j| (0..n).map(|i| f64::from(u8::from(i == j))).collect())
        .collect();
    let mut program = Linear {
        a,
        b,
        delta,
        active: Vec::new(),
        count: 0,
        d: vec![0.0; n],
        multipliers: Vec::new(),
        z: identity,
    };
    program.stage(false);
    program.stage(true);
    program.d
}

/// Whether the point `(f1, c1)` beats `(f2, c2)`, where `c` is the violation.
fn beats(f1: f64, c1: f64, f2: f64, c2: f64, ctol: f64) -> bool {
    let bad = |f: f64, c: f64| f.is_nan() || c.is_nan() || f == f64::INFINITY || c == f64::INFINITY;
    let reference = 10.0 * EPS.max(ctol.min(0.01 * HUGE));
    (bad(f1, c1) && !bad(f2, c2))
        || (f1 < f2 && c1 <= c2)
        || (f1 <= f2 && c1 < c2)
        || (f1 < f64::MAX && c1 <= ctol && (c2 > ctol.max(reference) || c2.is_nan()))
}

/// The points that no other beats, from which the result is chosen.
struct Filter {
    points: Vec<(Vec<f64>, f64, f64)>,
    size: usize,
    ctol: f64,
    weight: f64,
}

impl Filter {
    fn save(&mut self, x: &[f64], f: f64, cv: f64) {
        let ctol = self.ctol;
        if self
            .points
            .iter()
            .any(|p| beats(p.1, p.2, f, cv, ctol) || (p.1 <= f && p.2 <= cv))
        {
            return;
        }
        let mut keep: Vec<bool> = self
            .points
            .iter()
            .map(|p| !beats(f, cv, p.1, p.2, ctol))
            .collect();
        if keep.iter().filter(|&&k| k).count() == self.size {
            let shifted: Vec<f64> = self.points.iter().map(|p| (p.2 - ctol).max(0.0)).collect();
            let phi: Vec<f64> = self
                .points
                .iter()
                .zip(&shifted)
                .map(|(p, c)| {
                    if self.weight <= 0.0 {
                        p.1
                    } else {
                        let f = if p.1.is_nan() {
                            -f64::MAX
                        } else {
                            p.1.max(-f64::MAX)
                        };
                        f + self.weight * c
                    }
                })
                .collect();
            let greatest = |it: &mut dyn Iterator<Item = f64>| it.fold(f64::NEG_INFINITY, f64::max);
            let top = greatest(&mut phi.iter().copied());
            let c_ref = greatest(
                &mut shifted
                    .iter()
                    .zip(&phi)
                    .filter(|p| *p.1 >= top)
                    .map(|p| *p.0),
            );
            let f_ref = greatest(
                &mut self
                    .points
                    .iter()
                    .zip(&shifted)
                    .filter(|p| *p.1 >= c_ref)
                    .map(|p| p.0.1),
            );
            let worst = first_greatest(
                self.points
                    .iter()
                    .map(|p| if p.1 > f_ref { f64::NEG_INFINITY } else { p.2 }),
            );
            keep[worst] = false;
        }
        let mut keep = keep.into_iter();
        self.points
            .retain(|_| keep.next().expect("one for each point"));
        self.points.push((x.to_vec(), f, cv));
    }

    /// The point to return.
    fn select(&self, weight: f64) -> usize {
        let p = &self.points;
        let any = |f_ref: f64, c_ref: f64| p.iter().any(|p| p.1 < f_ref && p.2 < c_ref);
        let (f_ref, c_ref) = [(HUGE, HUGE), (f64::MAX, HUGE), (HUGE, f64::MAX)]
            .into_iter()
            .find(|&(f, c)| any(f, c))
            .unwrap_or((f64::MAX, f64::MAX));
        if !any(f_ref, c_ref) {
            return p.len() - 1;
        }
        let shifted: Vec<f64> = p.iter().map(|p| (p.2 - self.ctol).max(0.0)).collect();
        let inside = |i: usize| p[i].1 < f_ref;
        let least = |it: &mut dyn Iterator<Item = f64>| it.fold(f64::INFINITY, f64::min);
        let c_min = least(&mut (0..p.len()).filter(|&i| inside(i)).map(|i| shifted[i]));
        let c_ref = EPS.max(2.0 * c_min);
        let phi: Vec<f64> = (0..p.len())
            .map(|i| {
                if weight <= 0.0 {
                    p[i].1
                } else if weight == f64::INFINITY {
                    shifted[i]
                } else {
                    p[i].1.max(-f64::MAX) + weight * shifted[i]
                }
            })
            .collect();
        let phi_min = least(
            &mut (0..p.len())
                .filter(|&i| inside(i) && shifted[i] <= c_ref)
                .map(|i| phi[i]),
        );
        let c_ref = least(
            &mut (0..p.len())
                .filter(|&i| inside(i) && phi[i] <= phi_min)
                .map(|i| shifted[i]),
        );
        let f_ref = least(
            &mut (0..p.len())
                .filter(|&i| shifted[i] <= c_ref)
                .map(|i| p[i].1),
        );
        first_least((0..p.len()).map(|i| {
            if p[i].1 > f_ref {
                f64::INFINITY
            } else {
                p[i].2
            }
        }))
    }
}

/// How far the radius `rho` goes down.
fn smaller_rho(rho: f64, rhoend: f64) -> f64 {
    let ratio = rho / rhoend;
    if ratio > 250.0 {
        0.1 * rho
    } else if ratio <= 16.0 {
        rhoend
    } else {
        ratio.sqrt() * rhoend
    }
}

/// The function with the constraints, the linear ones first.
struct Evaluator<'a, 'b> {
    calc: ConstrainedFn<'a>,
    linear: &'b LinearRows,
    count: usize,
    nonlinear: usize,
}

impl Evaluator<'_, '_> {
    fn call(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>)> {
        let (f, c) = (self.calc)(&array(x))?;
        let c = elements(&c)?;
        if c.len() != self.nonlinear {
            return Err(value(
                "The constraint function gives results of different sizes.",
            ));
        }
        Ok((f, c))
    }

    fn known(&self, x: &[f64]) -> Vec<f64> {
        let rows = self.linear.a.iter().zip(&self.linear.b);
        rows.map(|(a, b)| dot(x, a) - b).collect()
    }

    fn evaluate(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>)> {
        self.count += 1;
        let mut constraints = self.known(x);
        if x.iter().any(|v| v.is_nan()) {
            let f: f64 = x.iter().sum();
            constraints.extend(std::iter::repeat_n(f, self.nonlinear));
            return Ok((f, constraints));
        }
        let x: Vec<f64> = x.iter().map(|v| v.clamp(-f64::MAX, f64::MAX)).collect();
        let (f, c) = self.call(&x)?;
        constraints.extend(c.into_iter().map(moderate_constraint));
        Ok((moderate_value(f), constraints))
    }
}

/// Whether to stop at the point `x` with the value `f` and violation `cv` after `nf` calls.
fn check(options: &CobylaOptions, nf: usize, cv: f64, f: f64, x: &[f64]) -> Option<CobylaStatus> {
    let mut status = None;
    if x.iter().any(|v| !v.is_finite()) {
        status = Some(CobylaStatus::NotANumberVariable);
    }
    if f.is_nan() || f == f64::INFINITY || cv.is_nan() || cv == f64::INFINITY {
        status = Some(CobylaStatus::NotANumberValue);
    }
    if cv <= options.ctol && f <= options.ftarget {
        status = Some(CobylaStatus::Target);
    }
    if nf >= options.maxfun {
        status = Some(CobylaStatus::MaxEvaluations);
    }
    status
}

/// The settings with what makes no sense replaced, as PRIMA does.
fn sensible(mut o: CobylaOptions, n: usize) -> CobylaOptions {
    o.maxfun = o.maxfun.max(n + 2);
    if o.ftarget.is_nan() {
        o.ftarget = -f64::MAX;
    }
    if (o.rhobeg - o.rhoend).abs() < 100.0 * EPS * o.rhobeg.abs().max(1.0) {
        o.rhoend = o.rhobeg;
    }
    if o.rhobeg <= 0.0 || !o.rhobeg.is_finite() {
        o.rhobeg = match o.rhoend.is_finite() && o.rhoend > 0.0 {
            true => (10.0 * o.rhoend).max(1.0),
            false => 1.0,
        };
    }
    if o.rhoend <= 0.0 || o.rhobeg < o.rhoend || !o.rhoend.is_finite() {
        o.rhoend = EPS.max((0.1 * o.rhobeg).min(1e-6));
    }
    if o.ctol.is_nan() || o.ctol < 0.0 {
        o.ctol = EPS.sqrt();
    }
    o
}

/// `scipy.optimize.minimize(method="COBYLA")`: a minimum of the function near `x0` where its constraints
/// `c(x) <= 0`, `inequalities`, `equalities` and `bounds` hold, without derivatives.
///
/// ```
/// use sciers::optimize::*;
/// use sciers::Array;
///
/// // The lowest point of the unit disc.
/// let mut calc = |x: &Array| {
///     let x = x.to_vec::<f64>().unwrap();
///     Ok((x[1], Array::from_vec(vec![x[0] * x[0] + x[1] * x[1] - 1.0], &[1])?))
/// };
/// let x0 = Array::from_vec(vec![0.0, 0.0], &[2])?;
/// let r = cobyla(&mut calc, &x0, &LinearRows::default(), &LinearRows::default(), None, Default::default(), None)?;
/// assert!((r.fun + 1.0).abs() < 1e-3);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn cobyla(
    calc: ConstrainedFn<'_>,
    x0: &Array,
    inequalities: &LinearRows,
    equalities: &LinearRows,
    bounds: Option<&Bounds>,
    options: CobylaOptions,
    mut callback: Option<CobylaCallback<'_>>,
) -> Result<Cobyla> {
    let mut x = elements(x0)?;
    let n = x.len();
    if n == 0 {
        return Err(value("`x0` must not be empty."));
    }
    let bounds = bounds.cloned().unwrap_or_else(|| Bounds::none(n));
    bounds.check(n)?;
    // The constraints that are linear: the bounds, the equalities both ways and the inequalities.
    let mut linear = LinearRows::default();
    let unit = |i: usize, sign: f64| (0..n).map(|j| if i == j { sign } else { 0.0 }).collect();
    for (i, &l) in bounds.lower.iter().enumerate() {
        let l = if l.is_nan() {
            -UNBOUNDED
        } else {
            l.max(-UNBOUNDED)
        };
        if l > -UNBOUNDED {
            linear.a.push(unit(i, -1.0));
            linear.b.push(-l);
        }
    }
    for (i, &u) in bounds.upper.iter().enumerate() {
        let u = if u.is_nan() {
            UNBOUNDED
        } else {
            u.min(UNBOUNDED)
        };
        if u < UNBOUNDED {
            linear.a.push(unit(i, 1.0));
            linear.b.push(u);
        }
    }
    for (rows, sign) in [(equalities, -1.0), (equalities, 1.0), (inequalities, 1.0)] {
        if rows.a.iter().any(|a| a.len() != n) || rows.a.len() != rows.b.len() {
            return Err(value("The linear constraints have the wrong shape."));
        }
        linear
            .a
            .extend(rows.a.iter().map(|a| a.iter().map(|v| sign * v).collect()));
        linear.b.extend(rows.b.iter().map(|b| sign * b));
    }
    let m_linear = linear.a.len();
    let (f0, c0) = calc(&array(&x))?;
    let c0 = elements(&c0)?;
    let mut eval = Evaluator {
        calc,
        linear: &linear,
        count: 0,
        nonlinear: c0.len(),
    };
    let mut options = options;
    let (f, constraints) = if x.iter().all(|v| v.is_finite()) {
        let mut c: Vec<f64> = eval
            .known(&x)
            .into_iter()
            .map(moderate_constraint)
            .collect();
        c.extend(c0.into_iter().map(moderate_constraint));
        (moderate_value(f0), c)
    } else {
        x = x
            .iter()
            .map(|v| {
                if v.is_nan() {
                    0.0
                } else {
                    v.clamp(-f64::MAX, f64::MAX)
                }
            })
            .collect();
        let (f, mut c) = eval.evaluate(&x)?;
        c[..m_linear]
            .iter_mut()
            .for_each(|v| *v = moderate_constraint(*v));
        (f, c)
    };
    options = sensible(options, n);
    let mut filter = Filter {
        points: Vec::new(),
        size: options.maxfun.min(2000),
        ctol: options.ctol,
        weight: 1e8,
    };

    // The first simplex: `x0` and a step of `rhobeg` along each axis.
    let m = constraints.len();
    let rhobeg = options.rhobeg;
    let mut s = Simplex {
        sim: (0..n)
            .map(|j| (0..n).map(|i| if i == j { rhobeg } else { 0.0 }).collect())
            .chain([x.clone()])
            .collect(),
        simi: (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { 1.0 / rhobeg } else { 0.0 })
                    .collect()
            })
            .collect(),
        f: vec![f64::MAX; n + 1],
        con: vec![vec![f64::MAX; m]; n + 1],
        cv: vec![f64::MAX; n + 1],
    };
    let mut evaluated = vec![false; n + 1];
    let mut stopped = None;
    for k in 0..=n {
        let mut at = s.sim[n].clone();
        let (j, f, c) = if k == 0 {
            (n, f, constraints.clone())
        } else {
            at[k - 1] += rhobeg;
            let (f, c) = eval.evaluate(&at)?;
            (k - 1, f, c)
        };
        let cv = violation_of(c.iter().copied());
        evaluated[j] = true;
        s.f[j] = f;
        s.con[j] = c;
        s.cv[j] = cv;
        stopped = check(&options, k, cv, f, &at);
        if stopped.is_some() {
            break;
        }
        if j < n && s.f[j] < s.f[n] {
            s.f.swap(j, n);
            s.cv.swap(j, n);
            s.con.swap(j, n);
            s.sim[n] = at;
            for edge in s.sim.iter_mut().take(j + 1) {
                edge[j] = -rhobeg;
            }
        }
    }
    let mut nf = evaluated.iter().filter(|&&e| e).count();
    if nf == n + 1 {
        s.simi = inverse(&s.sim[..n]);
    }
    for i in 0..=n {
        if evaluated[i] {
            let x = if i < n {
                step(&s.sim[i], 1.0, &s.sim[n])
            } else {
                s.sim[n].clone()
            };
            filter.save(&x, s.f[i], s.cv[i]);
        }
    }
    let finish = |filter: &Filter, weight: f64, nfev: usize, status: CobylaStatus| {
        let (x, fun, violation) = &filter.points[filter.select(weight)];
        Cobyla {
            x: array(x),
            fun: *fun,
            violation: *violation,
            nfev,
            status,
        }
    };
    if let Some(status) = stopped {
        return Ok(finish(&filter, filter.weight, nf, status));
    }

    let known: Columns = linear.a.clone();
    let rhoend = options.rhoend;
    let (mut rho, mut delta) = (rhobeg, rhobeg);
    let mut penalty = EPS.max(change_ratio(&s).min(1000.0));
    let mut short = false;
    let mut ratio = -1.0;
    let mut d = vec![0.0; n];
    let (gamma1, gamma2, eta1, eta2) = (0.5, 2.0, 0.1, 0.7);
    let gamma3 = 1f64.max((0.75f64 * gamma2).min(1.5));
    let mut status = CobylaStatus::MaxIterations;
    // A point that is a corner of the simplex already is not evaluated again.
    let seen = |s: &Simplex, x: &[f64]| {
        let distances = (0..=n).map(|j| {
            let corner = if j < n {
                step(&s.sim[n], 1.0, &s.sim[j])
            } else {
                s.sim[n].clone()
            };
            let away = step(x, -1.0, &corner);
            dot(&away, &away)
        });
        let distances: Vec<f64> = distances.collect();
        let j = first_least(distances.iter().copied());
        (distances[j] <= (1e-4 * rhoend).powi(2)).then(|| (s.f[j], s.con[j].clone(), s.cv[j]))
    };
    for tr in 0..options.maxfun.saturating_mul(10) {
        // The weight of the violation in the merit function, large enough for the step to lower it.
        let mut copy = s.clone();
        for _ in 0..=n {
            if !copy.update_pole(penalty) {
                break;
            }
            let (g, a) = copy.models(&known);
            let d = linear_step(&a, &copy.con[n], delta, &g);
            let less = -dot(&d, &g);
            let after = violation_of(copy.con[n].iter().zip(&a).map(|(c, a)| c + dot(&d, a)));
            let lower = copy.cv[n] - after;
            if !(lower > 0.0 && less < 0.0) {
                break;
            }
            penalty = penalty.max((-2.0 * less / lower).min(f64::MAX));
            if copy.best(penalty) == n {
                break;
            }
        }
        if !s.update_pole(penalty) {
            status = CobylaStatus::Rounding;
            break;
        }
        let adequate = s.edge_lengths().all(|l| l <= 4.0 * delta * delta);
        let (g, a) = s.models(&known);
        d = linear_step(&a, &s.con[n], delta, &g);
        let length = delta.min(norm(&d));
        short = length <= 0.1 * rho;
        let predicted_f = -dot(&d, &g);
        let predicted_c =
            s.cv[n] - violation_of(s.con[n].iter().zip(&a).map(|(c, a)| c + dot(&d, a)));
        let predicted = predicted_f + penalty * predicted_c;
        let failed = predicted.is_nan() || predicted <= 1e-6 * penalty.min(1.0) * rho;
        let mut dropped = Some(0);
        if short || failed {
            delta *= 0.1;
            if delta <= gamma3 * rho {
                delta = rho;
            }
        } else {
            let x = step(&s.sim[n], 1.0, &d);
            let (f, c, cv) = match seen(&s, &x) {
                Some(known) => known,
                None => {
                    let (f, c) = eval.evaluate(&x)?;
                    let cv = violation_of(c.iter().copied());
                    nf += 1;
                    filter.save(&x, f, cv);
                    (f, c, cv)
                }
            };
            let actual = s.f[n] + penalty * s.cv[n] - (f + penalty * cv);
            ratio = if actual.is_nan() {
                -f64::MAX
            } else if predicted.is_nan() || predicted <= 0.0 {
                if actual > 0.0 { eta1 / 2.0 } else { -f64::MAX }
            } else if predicted == f64::INFINITY && actual == f64::INFINITY {
                1.0
            } else if predicted == f64::INFINITY && actual == f64::NEG_INFINITY {
                -f64::MAX
            } else {
                actual / predicted
            };
            delta = if ratio <= eta1 {
                gamma1 * length
            } else if ratio <= eta2 {
                (gamma1 * delta).max(length)
            } else {
                (gamma1 * delta).max(gamma2 * length)
            };
            if delta <= gamma3 * rho {
                delta = rho;
            }
            // The corner that the new point replaces.
            let improved = actual > 0.0;
            let reach = rho.max(delta / 10.0).powi(2);
            let mut far: Vec<f64> = s.sim[..n]
                .iter()
                .map(|e| {
                    let away = if improved {
                        step(e, -1.0, &d)
                    } else {
                        e.clone()
                    };
                    dot(&away, &away)
                })
                .collect();
            far.push(if improved { dot(&d, &d) } else { 0.0 });
            let mut share = rows_times(&s.simi, &d);
            share.push(1.0 - share.iter().sum::<f64>());
            let mut score: Vec<f64> = far
                .iter()
                .zip(&share)
                .map(|(f, v)| (f / reach).max(1.0) * v.abs())
                .collect();
            if !improved {
                score[n] = -1.0;
            }
            score.iter_mut().for_each(|v| {
                if v.is_nan() {
                    *v = -1.0;
                }
            });
            dropped = score
                .iter()
                .any(|&v| v > 0.0)
                .then(|| first_greatest(score.iter().copied()));
            if improved && dropped.is_none() {
                dropped = Some(first_greatest(far.iter().copied()));
            }
            if let Some(drop) = dropped
                && !s.replace(drop, &d, f, c.clone(), cv, penalty)
            {
                status = CobylaStatus::Rounding;
                break;
            }
            if let Some(end) = check(&options, nf, cv, f, &x) {
                status = end;
                break;
            }
        }
        let bad = short || failed || ratio <= 0.0 || dropped.is_none();
        let improve = bad && !adequate;
        let lower_rho = bad && adequate && delta.max(length) <= rho;
        if improve && !s.edge_lengths().all(|l| l <= 4.0 * delta * delta) {
            // Move the corner that is farthest away, to where the simplex is better.
            let drop = first_greatest(s.edge_lengths());
            let row = &s.simi[drop];
            let size = norm(row);
            d = row.iter().map(|v| delta / 2.0 * (v / size)).collect();
            let (g, a) = s.models(&known);
            let violation = |sign: f64| {
                violation_of(s.con[n].iter().zip(&a).map(|(c, a)| c + sign * dot(&d, a)))
            };
            if -dot(&d, &g) + penalty * violation(-1.0) < dot(&d, &g) + penalty * violation(1.0) {
                d.iter_mut().for_each(|v| *v = -*v);
            }
            let x = step(&s.sim[n], 1.0, &d);
            let (f, c, cv) = match seen(&s, &x) {
                Some(known) => known,
                None => {
                    let (f, c) = eval.evaluate(&x)?;
                    let cv = violation_of(c.iter().copied());
                    nf += 1;
                    filter.save(&x, f, cv);
                    (f, c, cv)
                }
            };
            if !s.replace(drop, &d, f, c, cv, penalty) {
                status = CobylaStatus::Rounding;
                break;
            }
            if let Some(end) = check(&options, nf, cv, f, &x) {
                status = end;
                break;
            }
        }
        if lower_rho {
            if rho <= rhoend {
                status = CobylaStatus::SmallRadius;
                break;
            }
            delta = (0.5 * rho).max(smaller_rho(rho, rhoend));
            rho = smaller_rho(rho, rhoend);
            penalty = EPS.max(penalty.min(change_ratio(&s)));
            if !s.update_pole(penalty) {
                status = CobylaStatus::Rounding;
                break;
            }
        }
        if let Some(callback) = &mut callback {
            let iterate = CobylaIterate {
                x: array(&s.sim[n]),
                fun: s.f[n],
                nfev: nf,
                nit: tr,
                violation: s.cv[n],
            };
            if callback(&iterate)? {
                status = CobylaStatus::Stopped;
                break;
            }
        }
    }
    // The last step was too short to be taken, but is worth a try.
    let x = step(&s.sim[n], 1.0, &d);
    if status == CobylaStatus::SmallRadius
        && short
        && norm(&step(&x, -1.0, &s.sim[n])) > 1e-3 * rhoend
        && nf < options.maxfun
    {
        let (f, c) = eval.evaluate(&x)?;
        nf += 1;
        filter.save(&x, f, violation_of(c.iter().copied()));
    }
    Ok(finish(&filter, penalty.max(filter.weight), nf, status))
}
