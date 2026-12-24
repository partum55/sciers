//! Linear programs: `scipy.optimize.linprog`. The presolve takes out rows of one entry or none and
//! variables that are fixed or in no row; what is left is scaled by powers of 2 and solved by
//! [`simplex`](super::simplex).

use std::time::{Duration, Instant};

use numers::{Array, Result};

use super::Bounds;
use super::simplex::{At, Limits, Model, Outcome, Simplex, Sparse};
use super::vector::{array, elements, value};
use crate::sparse::Compressed;

/// `min cost'x` with `row_lower <= matrix x <= row_upper` and `x` within `bounds`; infinities where
/// there is no limit.
#[derive(Clone)]
pub struct LinearProgram {
    /// One cost for each variable.
    pub cost: Vec<f64>,
    /// A row for each constraint and a column for each variable.
    pub matrix: Compressed,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    pub bounds: Bounds,
}

/// How [`linprog`] goes about it.
#[derive(Clone, Copy, Debug)]
pub struct ProgramOptions {
    /// The most steps of the simplex method.
    pub max_iterations: Option<usize>,
    /// The most seconds.
    pub time_limit: Option<f64>,
    /// Whether to reduce the problem first.
    pub presolve: bool,
}

impl Default for ProgramOptions {
    fn default() -> Self {
        ProgramOptions {
            max_iterations: None,
            time_limit: None,
            presolve: true,
        }
    }
}

/// How a linear or mixed-integer program ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramStatus {
    Optimal,
    IterationLimit,
    TimeLimit,
    NodeLimit,
    Infeasible,
    Unbounded,
    /// Of a mixed-integer program whose relaxation is unbounded.
    UnboundedOrInfeasible,
    /// Rounding errors stopped the solver.
    Numerical,
}

/// What [`linprog`] returns. Unless the status is [`ProgramStatus::Optimal`], the arrays say only
/// where the solver stopped.
#[derive(Clone, Debug)]
pub struct ProgramSolution {
    pub status: ProgramStatus,
    pub x: Array,
    /// `cost'x`.
    pub objective: f64,
    /// `matrix x`.
    pub row_value: Array,
    /// The derivative of the objective with respect to the limit that each row is at, else 0.
    pub row_dual: Array,
    /// The derivatives with respect to the lower and the upper bounds of the variables.
    pub lower_dual: Array,
    pub upper_dual: Array,
    pub iterations: usize,
}

/// Which values a variable of [`milp`](super::milp()) can take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Integrality {
    #[default]
    Continuous,
    Integer,
    /// 0, or within the bounds.
    SemiContinuous,
    /// 0, or an integer within the bounds.
    SemiInteger,
}

impl Integrality {
    pub(super) fn integer(self) -> bool {
        matches!(self, Self::Integer | Self::SemiInteger)
    }

    pub(super) fn semi(self) -> bool {
        matches!(self, Self::SemiContinuous | Self::SemiInteger)
    }
}

/// The problem in the form that is worked with: its columns and rows.
pub(super) struct Full {
    pub columns: Sparse,
    pub rows: Sparse,
}

impl LinearProgram {
    pub(super) fn full(&self) -> Result<Full> {
        let (m, n) = self.matrix.shape();
        let bounds = &self.bounds;
        if self.cost.len() != n
            || bounds.lower.len() != n
            || bounds.upper.len() != n
            || self.row_lower.len() != m
            || self.row_upper.len() != m
            || self.matrix.block() != (1, 1)
        {
            return Err(value("the shapes of the linear program do not match"));
        }
        let matrix = self.matrix.sum_duplicates()?;
        let data = elements(matrix.data())?;
        if self.cost.iter().chain(&data).any(|v| !v.is_finite()) {
            return Err(value("the costs and the matrix must be finite"));
        }
        let limits = [
            &bounds.lower,
            &bounds.upper,
            &self.row_lower,
            &self.row_upper,
        ];
        if limits.iter().any(|v| v.iter().any(|v| v.is_nan())) {
            return Err(value("the bounds must not be NaN"));
        }
        let indices = |a: &Array| -> Result<Vec<usize>> {
            Ok(elements(a)?.iter().map(|&i| i as usize).collect())
        };
        let ptr = indices(matrix.indptr())?;
        let idx = indices(matrix.indices())?[..ptr[m]]
            .iter()
            .map(|&j| j as u32)
            .collect();
        let mut rows = Sparse {
            ptr,
            idx,
            val: data[..].to_vec(),
        };
        rows.val.truncate(rows.ptr[m]);
        let columns = rows.transposed(n);
        Ok(Full { columns, rows })
    }
}

/// A step of the presolve.
enum Step {
    /// The variable was fixed.
    Fixed(usize),
    /// A row with one entry became bounds: the row, the variable, the entry, and whether it moved
    /// the lower and the upper one.
    Singleton(usize, usize, f64, bool, bool),
}

/// What is left after the presolve, scaled.
pub(super) struct Reduced {
    pub model: Model,
    /// The bounds of the variables and then of the rows.
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// Which variables and rows of the problem are left.
    pub columns: Vec<usize>,
    pub rows: Vec<usize>,
    /// `x = column_scale x'`, `r = r' / row_scale` and `cost' = cost_scale column_scale cost`.
    pub column_scale: Vec<f64>,
    pub row_scale: Vec<f64>,
    pub cost_scale: f64,
    /// The values of the variables that are not left.
    fixed: Vec<f64>,
    steps: Vec<Step>,
}

/// The power of 2 next to `x`.
fn power(x: f64) -> f64 {
    if x.is_finite() && x > 0.0 {
        x.log2().round().exp2()
    } else {
        1.0
    }
}

/// The scales of rows and columns that bring the entries near 1: geometric means, then the largest
/// of each column.
fn equilibrate(columns: &Sparse, rows: &Sparse) -> (Vec<f64>, Vec<f64>) {
    let mut row = vec![1.0; rows.lines()];
    let mut column = vec![1.0; columns.lines()];
    let range = |values: &[f64], at: &[u32], other: &[f64]| {
        values.iter().zip(at).filter(|(v, _)| **v != 0.0).fold(
            (f64::INFINITY, 0.0_f64),
            |(low, high), (v, &i)| {
                let v = v.abs() * other[i as usize];
                (low.min(v), high.max(v))
            },
        )
    };
    for pass in 0..8 {
        for (i, r) in row.iter_mut().enumerate() {
            let (at, values) = rows.line(i);
            let (low, high) = range(values, at, &column);
            if high > 0.0 {
                *r = 1.0 / if pass < 7 { (low * high).sqrt() } else { high };
            }
        }
        for (j, c) in column.iter_mut().enumerate() {
            let (at, values) = columns.line(j);
            let (low, high) = range(values, at, &row);
            if high > 0.0 {
                *c = 1.0 / if pass < 7 { (low * high).sqrt() } else { high };
            }
        }
    }
    for v in row.iter_mut().chain(&mut column) {
        *v = power(*v);
    }
    (row, column)
}

/// Rounds the bounds of an integer variable inwards.
pub(super) fn whole(lower: f64, upper: f64) -> (f64, f64) {
    ((lower - 1e-6).ceil(), (upper + 1e-6).floor())
}

impl Reduced {
    /// `None` if the presolve finds that there is no point within the limits.
    pub fn new(
        program: &LinearProgram,
        full: &Full,
        kinds: &[Integrality],
        presolve: bool,
    ) -> Option<Reduced> {
        let (m, n) = (full.rows.lines(), full.columns.lines());
        let mut lower = program.bounds.lower.clone();
        let mut upper = program.bounds.upper.clone();
        let mut row_lower = program.row_lower.clone();
        let mut row_upper = program.row_upper.clone();
        let kind = |j: usize| kinds.get(j).copied().unwrap_or_default();
        for j in 0..n {
            if kind(j).integer() {
                (lower[j], upper[j]) = whole(lower[j], upper[j]);
            }
        }
        if (0..n).any(|j| {
            !kind(j).semi()
                && (lower[j] > upper[j]
                    || lower[j] == f64::INFINITY
                    || upper[j] == f64::NEG_INFINITY)
        }) || row_lower
            .iter()
            .zip(&row_upper)
            .any(|(&l, &u)| l > u || l == f64::INFINITY || u == f64::NEG_INFINITY)
        {
            return None;
        }
        // Whole coefficients of whole variables give a multiple of their greatest common divisor, so the
        // limits of such a row move in to one. Without that, branching can search without end.
        for i in 0..m {
            let (at, values) = full.rows.line(i);
            let mut divisor = 0_u64;
            let mut all_whole = true;
            for (&j, &a) in at.iter().zip(values).filter(|&(_, &a)| a != 0.0) {
                all_whole &= kind(j as usize).integer() && a.fract() == 0.0 && a.abs() <= 1e12;
                let mut b = a.abs() as u64;
                while b != 0 {
                    (divisor, b) = (b, divisor % b);
                }
            }
            if all_whole && divisor > 0 {
                let d = divisor as f64;
                row_lower[i] = (row_lower[i] / d - 1e-6).ceil() * d;
                row_upper[i] = (row_upper[i] / d + 1e-6).floor() * d;
                if row_lower[i] > row_upper[i] {
                    return None;
                }
            }
        }
        let mut fixed = vec![0.0; n];
        let mut column_left = vec![true; n];
        let mut row_left = vec![true; m];
        let mut steps = Vec::new();
        if presolve {
            let mut entries: Vec<usize> = (0..m)
                .map(|i| full.rows.line(i).1.iter().filter(|&&v| v != 0.0).count())
                .collect();
            let mut rows: Vec<usize> = (0..m).rev().collect();
            let mut columns: Vec<usize> = (0..n).rev().collect();
            loop {
                if let Some(i) = rows.pop() {
                    if !row_left[i] || entries[i] > 1 {
                        continue;
                    }
                    let (l, u) = (row_lower[i], row_upper[i]);
                    if entries[i] == 0 {
                        let margin = |b: f64| 1e-9 * (1.0 + b.abs()).min(1e3);
                        if l > margin(l) || u < -margin(u) {
                            return None;
                        }
                        row_left[i] = false;
                        continue;
                    }
                    let (at, values) = full.rows.line(i);
                    let (j, a) = at
                        .iter()
                        .zip(values)
                        .map(|(&j, &a)| (j as usize, a))
                        .find(|&(j, a)| column_left[j] && a != 0.0)
                        .expect("one entry left");
                    if kind(j).semi() {
                        continue;
                    }
                    let (mut low, mut high) = if a > 0.0 {
                        (l / a, u / a)
                    } else {
                        (u / a, l / a)
                    };
                    if kind(j).integer() {
                        (low, high) = whole(low, high);
                    }
                    let margin = |b: f64| 1e-9 * (1.0 + b.abs());
                    // No whole number in the range, or none within the bounds.
                    if low > high
                        || low > upper[j] + margin(upper[j])
                        || high < lower[j] - margin(lower[j])
                    {
                        return None;
                    }
                    let moved = (low > lower[j], high < upper[j]);
                    lower[j] = lower[j].max(low.min(upper[j]));
                    upper[j] = upper[j].min(high.max(lower[j]));
                    if lower[j].is_finite()
                        && upper[j] - lower[j] <= 1e-11 * lower[j].abs().max(1.0)
                    {
                        upper[j] = lower[j];
                    }
                    row_left[i] = false;
                    steps.push(Step::Singleton(i, j, a, moved.0, moved.1));
                    columns.push(j);
                } else if let Some(j) = columns.pop() {
                    if !column_left[j] || kind(j).semi() {
                        continue;
                    }
                    let (at, values) = full.columns.line(j);
                    let empty = at
                        .iter()
                        .zip(values)
                        .all(|(&i, &a)| !row_left[i as usize] || a == 0.0);
                    let (l, u, c) = (lower[j], upper[j], program.cost[j]);
                    // A variable that the objective drives without end stays for the simplex
                    // method, which first finds whether there is any point.
                    let x = if l == u || empty && c > 0.0 && l.is_finite() {
                        l
                    } else if empty && c < 0.0 && u.is_finite() {
                        u
                    } else if empty && c == 0.0 {
                        0.0_f64.max(l).min(u)
                    } else {
                        continue;
                    };
                    fixed[j] = x;
                    column_left[j] = false;
                    steps.push(Step::Fixed(j));
                    for (&i, &a) in at.iter().zip(values) {
                        let i = i as usize;
                        if row_left[i] && a != 0.0 {
                            row_lower[i] -= a * x;
                            row_upper[i] -= a * x;
                            entries[i] -= 1;
                            rows.push(i);
                        }
                    }
                } else {
                    break;
                }
            }
        }

        let columns: Vec<usize> = (0..n).filter(|&j| column_left[j]).collect();
        let rows: Vec<usize> = (0..m).filter(|&i| row_left[i]).collect();
        let mut place = vec![u32::MAX; m];
        for (at, &i) in rows.iter().enumerate() {
            place[i] = at as u32;
        }
        let mut left = Sparse {
            ptr: vec![0],
            ..Sparse::default()
        };
        for &j in &columns {
            let (at, values) = full.columns.line(j);
            for (&i, &a) in at.iter().zip(values) {
                if place[i as usize] != u32::MAX && a != 0.0 {
                    left.idx.push(place[i as usize]);
                    left.val.push(a);
                }
            }
            left.ptr.push(left.idx.len());
        }
        let mut by_rows = left.transposed(rows.len());
        let (row_scale, column_scale) = equilibrate(&left, &by_rows);
        for (j, &c) in column_scale.iter().enumerate() {
            for p in left.ptr[j]..left.ptr[j + 1] {
                left.val[p] *= c * row_scale[left.idx[p] as usize];
            }
        }
        for (i, &r) in row_scale.iter().enumerate() {
            for p in by_rows.ptr[i]..by_rows.ptr[i + 1] {
                by_rows.val[p] *= r * column_scale[by_rows.idx[p] as usize];
            }
        }
        let mut cost: Vec<f64> = columns
            .iter()
            .zip(&column_scale)
            .map(|(&j, &s)| program.cost[j] * s)
            .collect();
        let largest = cost.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
        let cost_scale = power(1.0 / largest);
        cost.iter_mut().for_each(|c| *c *= cost_scale);
        let scaled = |v: &[f64], r: &[f64]| -> Vec<f64> {
            let of_columns = columns.iter().zip(&column_scale).map(|(&j, &s)| v[j] / s);
            let of_rows = rows.iter().zip(&row_scale).map(|(&i, &s)| r[i] * s);
            of_columns.chain(of_rows).collect()
        };
        let (low, high) = (scaled(&lower, &row_lower), scaled(&upper, &row_upper));
        // The tolerances are of the problem as given, so tighter where scaling would widen them.
        let feasibility = column_scale
            .iter()
            .map(|c| 1.0 / c)
            .chain(row_scale.iter().copied())
            .map(|s| 1e-7 * s.clamp(1e-2, 1.0))
            .collect();
        let optimality = column_scale
            .iter()
            .map(|c| cost_scale * c)
            .chain(row_scale.iter().map(|r| cost_scale / r))
            .map(|s| 1e-9 * s.clamp(1e-3, 1.0))
            .collect();
        Some(Reduced {
            model: Model {
                feasibility,
                optimality,
                m: rows.len(),
                n: columns.len(),
                columns: left,
                rows: by_rows,
                cost,
            },
            lower: low,
            upper: high,
            columns,
            rows,
            column_scale,
            row_scale,
            cost_scale,
            fixed,
            steps,
        })
    }

    /// The variables of the problem, from those that are left.
    pub fn restore(&self, x: &[f64]) -> Vec<f64> {
        let mut out = self.fixed.clone();
        for ((&j, &s), &x) in self.columns.iter().zip(&self.column_scale).zip(x) {
            out[j] = x * s;
        }
        out
    }
}

/// `matrix x`.
pub(super) fn activity(rows: &Sparse, x: &[f64]) -> Vec<f64> {
    (0..rows.lines())
        .map(|i| {
            let (at, values) = rows.line(i);
            at.iter()
                .zip(values)
                .map(|(&j, &a)| a * x[j as usize])
                .sum()
        })
        .collect()
}

pub(super) fn deadline(seconds: Option<f64>) -> Option<Instant> {
    let seconds = Duration::try_from_secs_f64(seconds?.max(0.0)).ok()?;
    Instant::now().checked_add(seconds)
}

pub(super) fn status(outcome: Outcome) -> ProgramStatus {
    match outcome {
        Outcome::Optimal => ProgramStatus::Optimal,
        Outcome::Infeasible => ProgramStatus::Infeasible,
        Outcome::Unbounded => ProgramStatus::Unbounded,
        Outcome::Iterations => ProgramStatus::IterationLimit,
        Outcome::Time => ProgramStatus::TimeLimit,
        Outcome::Numerical => ProgramStatus::Numerical,
    }
}

/// Solves a linear program by the simplex method.
///
/// ```
/// use sciers::{Array, sparse::Compressed};
/// use sciers::optimize::{Bounds, LinearProgram, ProgramOptions, linprog};
///
/// // min -x - 2y with x + y <= 4 and x, y in [0, 3].
/// let indptr = Array::from_vec(vec![0_i32, 2], &[2])?;
/// let indices = Array::from_vec(vec![0_i32, 1], &[2])?;
/// let data = Array::from_vec(vec![1.0_f64, 1.0], &[2])?;
/// let program = LinearProgram {
///     cost: vec![-1.0, -2.0],
///     matrix: Compressed::new(1, 2, &indptr, &indices, &data)?,
///     row_lower: vec![f64::NEG_INFINITY],
///     row_upper: vec![4.0],
///     bounds: Bounds { lower: vec![0.0; 2], upper: vec![3.0; 2] },
/// };
/// let solution = linprog(&program, &ProgramOptions::default())?;
/// assert_eq!(solution.x.to_vec::<f64>(), Some(vec![1.0, 3.0]));
/// assert_eq!(solution.row_dual.to_vec::<f64>(), Some(vec![-1.0]));
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn linprog(program: &LinearProgram, options: &ProgramOptions) -> Result<ProgramSolution> {
    let full = program.full()?;
    let (m, n) = (full.rows.lines(), full.columns.lines());
    let limits = Limits {
        deadline: deadline(options.time_limit),
        iterations: options.max_iterations.unwrap_or(100_000 + 100 * (m + n)),
    };
    let none = |status| ProgramSolution {
        status,
        x: array(&vec![f64::NAN; n]),
        objective: f64::NAN,
        row_value: array(&vec![f64::NAN; m]),
        row_dual: array(&vec![0.0; m]),
        lower_dual: array(&vec![0.0; n]),
        upper_dual: array(&vec![0.0; n]),
        iterations: 0,
    };
    let Some(reduced) = Reduced::new(program, &full, &[], options.presolve) else {
        return Ok(none(ProgramStatus::Infeasible));
    };
    let mut simplex = Simplex::new(&reduced.model, reduced.lower.clone(), reduced.upper.clone());
    let outcome = simplex.run(limits);
    let mut x = reduced.restore(&simplex.x);
    // A basic variable may be outside its bounds by a tolerance of the scaled problem. It is put
    // back where that does not move the rows.
    for (j, x) in x.iter_mut().enumerate() {
        let inside = x.max(program.bounds.lower[j]).min(program.bounds.upper[j]);
        let largest = full
            .columns
            .line(j)
            .1
            .iter()
            .fold(1.0, |m: f64, a| m.max(a.abs()));
        if (*x - inside).abs() * largest <= 1e-7 {
            *x = inside;
        }
    }

    let mut row_dual = vec![0.0; m];
    for (k, y) in simplex.duals().into_iter().enumerate() {
        // A row whose own variable is basic has no price; what is left of it is rounding.
        if simplex.at()[reduced.columns.len() + k] != At::Basic {
            row_dual[reduced.rows[k]] = y * reduced.row_scale[k] / reduced.cost_scale;
        }
    }
    // The reduced cost of variable `j` for the duals `y`.
    let reduced_cost = |j: usize, y: &[f64]| {
        let (at, values) = full.columns.line(j);
        at.iter()
            .zip(values)
            .fold(program.cost[j], |d, (&i, &a)| d - a * y[i as usize])
    };
    let mut d = vec![0.0; n];
    for (at, &j) in reduced.columns.iter().enumerate() {
        if simplex.at()[at] != At::Basic {
            d[j] = reduced_cost(j, &row_dual);
            if d[j].abs() <= 1e-12 * (1.0 + program.cost[j].abs()) {
                d[j] = 0.0;
            }
        }
    }
    for step in reduced.steps.iter().rev() {
        match *step {
            Step::Fixed(j) => d[j] = reduced_cost(j, &row_dual),
            Step::Singleton(i, j, a, low, high) => {
                let negligible = 1e-9 * (1.0 + program.cost[j].abs());
                if d[j] > negligible && low || d[j] < -negligible && high {
                    row_dual[i] = d[j] / a;
                    d[j] = 0.0;
                }
            }
        }
    }
    let mut lower_dual = vec![0.0; n];
    let mut upper_dual = vec![0.0; n];
    for (j, &d) in d.iter().enumerate() {
        let (l, u) = (program.bounds.lower[j], program.bounds.upper[j]);
        if l.is_finite() && (d > 0.0 || !u.is_finite()) {
            lower_dual[j] = d;
        } else if u.is_finite() {
            upper_dual[j] = d;
        }
    }

    Ok(ProgramSolution {
        status: status(outcome),
        objective: program.cost.iter().zip(&x).map(|(c, x)| c * x).sum(),
        row_value: array(&activity(&full.rows, &x)),
        row_dual: array(&row_dual),
        lower_dual: array(&lower_dual),
        upper_dual: array(&upper_dual),
        x: array(&x),
        iterations: simplex.iterations,
    })
}
