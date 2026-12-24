//! The primal revised simplex method for `min cost'x` with bounds on `x` and on `Ax`, written from
//! the published methods.
//!
//! The rows are variables too: with `r = Ax` the constraints are `[A -I] (x, r) = 0` and bounds on
//! every variable, so that a basis is `m` columns of `[A -I]`. Its [`SparseLu`] is updated between
//! factorizations by the product form of the inverse. A basis that does not satisfy the bounds is
//! first led to one that does, by minimizing the sum of what lies outside them. Entering variables
//! are priced with the Devex weights of P. M. J. Harris (1973) and the leaving one is found by her
//! ratio test. Where the steps stay at 0, the bounds of the basic variables are moved apart by
//! small random amounts for a while, and where that does not help, the smallest indices are taken
//! (R. G. Bland, 1977), which cannot cycle.

use std::time::Instant;

use crate::sparse::linalg::{SparseLu, Trans};

/// The smallest entry of a column that can be a pivot.
const PIVOT: f64 = 1e-9;
/// Changes of the basis between factorizations.
const UPDATES: usize = 100;

/// A sparse matrix by columns, or its transpose by rows.
#[derive(Clone, Default)]
pub(super) struct Sparse {
    pub ptr: Vec<usize>,
    pub idx: Vec<u32>,
    pub val: Vec<f64>,
}

impl Sparse {
    pub fn lines(&self) -> usize {
        self.ptr.len() - 1
    }

    pub fn line(&self, j: usize) -> (&[u32], &[f64]) {
        let range = self.ptr[j]..self.ptr[j + 1];
        (&self.idx[range.clone()], &self.val[range])
    }

    /// The transpose, with `others` lines.
    pub fn transposed(&self, others: usize) -> Sparse {
        let mut ptr = vec![0; others + 1];
        for &i in &self.idx {
            ptr[i as usize + 1] += 1;
        }
        for i in 0..others {
            ptr[i + 1] += ptr[i];
        }
        let mut next = ptr.clone();
        let mut idx = vec![0; self.idx.len()];
        let mut val = vec![0.0; self.val.len()];
        for j in 0..self.lines() {
            let (rows, values) = self.line(j);
            for (&i, &v) in rows.iter().zip(values) {
                let at = &mut next[i as usize];
                (idx[*at], val[*at]) = (j as u32, v);
                *at += 1;
            }
        }
        Sparse { ptr, idx, val }
    }
}

/// `min cost'x`, for `m` rows and `n` variables.
pub(super) struct Model {
    pub m: usize,
    pub n: usize,
    pub columns: Sparse,
    pub rows: Sparse,
    pub cost: Vec<f64>,
    /// For each variable and then each row: how far outside its bounds it may be, and how large a
    /// reduced cost must be to make it enter the basis.
    pub feasibility: Vec<f64>,
    pub optimality: Vec<f64>,
}

/// Where a variable is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum At {
    Basic,
    Lower,
    Upper,
    /// Nonbasic without bounds, at 0.
    Zero,
}

/// The variables that are basic, and where the others are.
#[derive(Clone)]
pub(super) struct Basis {
    pub head: Vec<u32>,
    pub at: Vec<At>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Outcome {
    Optimal,
    Infeasible,
    Unbounded,
    Iterations,
    Time,
    Numerical,
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub iterations: usize,
    pub deadline: Option<Instant>,
}

impl Limits {
    pub fn late(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }
}

/// The column of an elementary matrix that a change of the basis multiplies the basis with.
struct Eta {
    row: usize,
    pivot: f64,
    rest: Vec<(u32, f64)>,
}

/// The factorization of the basis and its updates.
#[derive(Default)]
struct Factor {
    lu: Option<SparseLu>,
    etas: Vec<Eta>,
    entries: usize,
    work: Vec<f64>,
}

impl Factor {
    /// Solves `B x = v`; `v` is by rows and `x` by positions of the basis.
    fn ftran(&mut self, v: &mut [f64]) {
        let Some(lu) = &self.lu else { return };
        lu.solve_in_place(v, &mut self.work, Trans::No);
        for eta in &self.etas {
            let t = v[eta.row] / eta.pivot;
            if t != 0.0 {
                for &(i, a) in &eta.rest {
                    v[i as usize] -= a * t;
                }
            }
            v[eta.row] = t;
        }
    }

    /// Solves `B' y = v`; `v` is by positions of the basis and `y` by rows.
    fn btran(&mut self, v: &mut [f64]) {
        let Some(lu) = &self.lu else { return };
        for eta in self.etas.iter().rev() {
            let s = eta
                .rest
                .iter()
                .fold(v[eta.row], |s, &(i, a)| s - a * v[i as usize]);
            v[eta.row] = s / eta.pivot;
        }
        lu.solve_in_place(v, &mut self.work, Trans::Transpose);
    }

    fn push(&mut self, row: usize, column: &[f64]) {
        let rest: Vec<(u32, f64)> = column
            .iter()
            .enumerate()
            .filter(|&(i, &a)| i != row && a.abs() > 1e-14)
            .map(|(i, &a)| (i as u32, a))
            .collect();
        self.entries += rest.len() + 1;
        self.etas.push(Eta {
            row,
            pivot: column[row],
            rest,
        });
    }

    fn worn(&self) -> bool {
        self.etas.len() >= UPDATES
            || self
                .lu
                .as_ref()
                .is_some_and(|lu| self.entries > 3 * lu.nnz() + 10 * lu.len())
    }
}

pub(super) struct Simplex<'a> {
    pub model: &'a Model,
    /// The bounds of the `n` variables and then of the `m` rows.
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    /// The bounds in use, which are moved apart while the steps stay at 0.
    lo: Vec<f64>,
    up: Vec<f64>,
    basis: Basis,
    pub x: Vec<f64>,
    factor: Factor,
    /// The reduced costs, by variables.
    d: Vec<f64>,
    weight: Vec<f64>,
    pub iterations: usize,
    seed: u64,
    /// Scratch: a row of the constraint matrix by positions, and the columns that are in it.
    row: Vec<f64>,
    in_row: Vec<u32>,
    marked: Vec<bool>,
    /// The costs that the first phase has given to the variables: -1 below the bounds, 1 above.
    infeasibility: Vec<f64>,
}

impl<'a> Simplex<'a> {
    pub fn new(model: &'a Model, lower: Vec<f64>, upper: Vec<f64>) -> Self {
        let (m, n) = (model.m, model.n);
        let total = n + m;
        let mut s = Simplex {
            model,
            lo: lower.clone(),
            up: upper.clone(),
            lower,
            upper,
            basis: Basis {
                head: Vec::new(),
                at: vec![At::Lower; total],
            },
            x: vec![0.0; total],
            factor: Factor::default(),
            d: vec![0.0; total],
            weight: vec![1.0; total],
            iterations: 0,
            seed: 0x2545_f491_4f6c_dd1d,
            row: vec![0.0; n],
            in_row: Vec::new(),
            marked: vec![false; n],
            infeasibility: vec![0.0; total],
        };
        s.slack_basis();
        s
    }

    pub fn basis(&self) -> &Basis {
        &self.basis
    }

    /// Starts from `basis`, one of this model.
    pub fn set_basis(&mut self, basis: &Basis) {
        if self.basis.head != basis.head {
            self.factor.lu = None;
        }
        self.basis.clone_from(basis);
    }

    /// The basis of the rows themselves.
    fn slack_basis(&mut self) {
        let (m, n) = (self.model.m, self.model.n);
        self.basis.head = (n..n + m).map(|j| j as u32).collect();
        self.basis.at = vec![At::Lower; n + m];
        self.basis.at[n..].fill(At::Basic);
        self.factor.lu = None;
    }

    /// Puts the variables that are not basic where their status and bounds say.
    fn settle(&mut self) {
        for j in 0..self.x.len() {
            let (l, u) = (self.lo[j], self.up[j]);
            let at = &mut self.basis.at[j];
            if *at == At::Basic {
                continue;
            }
            let lower = l.is_finite() && !(*at == At::Upper && u.is_finite());
            (*at, self.x[j]) = if lower {
                (At::Lower, l)
            } else if u.is_finite() {
                (At::Upper, u)
            } else {
                (At::Zero, 0.0)
            };
        }
    }

    fn factorize(&mut self) -> bool {
        let (m, n) = (self.model.m, self.model.n);
        self.factor.etas.clear();
        self.factor.entries = 0;
        self.factor.lu = None;
        if m == 0 {
            return true;
        }
        let mut ptr = vec![0];
        let (mut idx, mut val) = (Vec::new(), Vec::new());
        for &j in &self.basis.head {
            let j = j as usize;
            if j < n {
                let (rows, values) = self.model.columns.line(j);
                idx.extend(rows.iter().map(|&i| i as usize));
                val.extend_from_slice(values);
            } else {
                idx.push(j - n);
                val.push(-1.0);
            }
            ptr.push(idx.len());
        }
        self.factor.lu = SparseLu::of_basis(&ptr, &idx, &val).ok();
        self.factor.lu.is_some()
    }

    /// The column of variable `j` added to `v` times `scale`.
    fn add_column(&self, j: usize, scale: f64, v: &mut [f64]) {
        let n = self.model.n;
        if j < n {
            let (rows, values) = self.model.columns.line(j);
            for (&i, &a) in rows.iter().zip(values) {
                v[i as usize] += scale * a;
            }
        } else {
            v[j - n] -= scale;
        }
    }

    /// The values of the basic variables, from those of the others.
    fn solve_basics(&mut self) {
        let mut rhs = vec![0.0; self.model.m];
        for (j, &x) in self.x.iter().enumerate() {
            if self.basis.at[j] != At::Basic && x != 0.0 {
                self.add_column(j, -x, &mut rhs);
            }
        }
        self.factor.ftran(&mut rhs);
        for (&j, &x) in self.basis.head.iter().zip(&rhs) {
            self.x[j as usize] = x;
        }
    }

    /// The duals of the rows for the costs `g` of the basic variables, by position.
    fn duals_for(&mut self, mut g: Vec<f64>) -> Vec<f64> {
        self.factor.btran(&mut g);
        g
    }

    /// The duals of the rows at the present basis.
    pub fn duals(&mut self) -> Vec<f64> {
        let g = self
            .basis
            .head
            .iter()
            .map(|&j| self.cost(j as usize))
            .collect();
        self.duals_for(g)
    }

    fn cost(&self, j: usize) -> f64 {
        self.model.cost.get(j).copied().unwrap_or(0.0)
    }

    /// Where each variable is.
    pub fn at(&self) -> &[At] {
        &self.basis.at
    }

    /// How far variable `j` is below its lower bound (negative) or above its upper one.
    fn outside(&self, j: usize, loose: f64) -> f64 {
        let x = self.x[j];
        let tolerance = loose * self.model.feasibility[j];
        let margin = |b: f64| tolerance + 1e-11 * b.abs();
        if x < self.lo[j] - margin(self.lo[j]) {
            x - self.lo[j]
        } else if x > self.up[j] + margin(self.up[j]) {
            x - self.up[j]
        } else {
            0.0
        }
    }

    /// The reduced costs: of the sum of what lies outside the bounds in the first phase, else of
    /// the objective.
    fn price(&mut self, loose: f64, first: bool, mix: f64) {
        self.infeasibility.fill(0.0);
        let mut g = vec![0.0; self.model.m];
        for (k, g) in g.iter_mut().enumerate() {
            let j = self.basis.head[k] as usize;
            *g = if first {
                self.infeasibility[j] = self.side(j, loose);
                mix * self.cost(j) + self.infeasibility[j]
            } else {
                self.cost(j)
            };
        }
        let y = self.duals_for(g);
        let n = self.model.n;
        let of_cost = if first { mix } else { 1.0 };
        for (d, &c) in self.d[..n].iter_mut().zip(&self.model.cost) {
            *d = of_cost * c;
        }
        for (i, &y) in y.iter().enumerate() {
            self.d[n + i] = y;
            if y != 0.0 {
                let (columns, values) = self.model.rows.line(i);
                for (&j, &a) in columns.iter().zip(values) {
                    self.d[j as usize] -= a * y;
                }
            }
        }
        for &j in &self.basis.head {
            self.d[j as usize] = 0.0;
        }
    }

    /// -1 where variable `j` is below its bounds, 1 where it is above them.
    fn side(&self, j: usize, loose: f64) -> f64 {
        match self.outside(j, loose) {
            v if v < 0.0 => -1.0,
            v if v > 0.0 => 1.0,
            _ => 0.0,
        }
    }

    /// Updates the reduced costs of the first phase for the basic variables that have crossed a
    /// bound.
    fn reprice(&mut self, loose: f64) {
        let mut delta = vec![0.0; self.model.m];
        let mut any = false;
        for (k, delta) in delta.iter_mut().enumerate() {
            let j = self.basis.head[k] as usize;
            let side = self.side(j, loose);
            if side != self.infeasibility[j] {
                *delta = side - self.infeasibility[j];
                self.infeasibility[j] = side;
                any = true;
            }
        }
        if !any {
            return;
        }
        self.factor.btran(&mut delta);
        let n = self.model.n;
        for (i, &y) in delta.iter().enumerate() {
            if y != 0.0 {
                self.d[n + i] += y;
                let (columns, values) = self.model.rows.line(i);
                for (&j, &a) in columns.iter().zip(values) {
                    self.d[j as usize] -= a * y;
                }
            }
        }
    }

    /// The variable to enter the basis: the one with the largest Devex score, or with `first` the
    /// one of the smallest index.
    fn entering(&self, first: bool, dull: f64) -> Option<usize> {
        let mut best = None;
        let mut score = 0.0;
        // This runs over all variables in every step, so the usual case is one test.
        const TOWARDS: [f64; 4] = [0.0, -1.0, 1.0, 0.0];
        let tolerance = &self.model.optimality;
        for (j, ((&d, &at), &tolerance)) in
            self.d.iter().zip(&self.basis.at).zip(tolerance).enumerate()
        {
            let gain = if at == At::Zero {
                d.abs()
            } else {
                TOWARDS[at as usize] * d
            };
            if gain <= dull * tolerance || self.lo[j] == self.up[j] {
                continue;
            }
            if first {
                return Some(j);
            }
            if gain * gain > score * self.weight[j] {
                (best, score) = (Some(j), gain * gain / self.weight[j]);
            }
        }
        best
    }

    fn random(&mut self) -> f64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Moves the bounds of the basic variables apart.
    fn perturb(&mut self) {
        for k in 0..self.model.m {
            let j = self.basis.head[k] as usize;
            let by = |b: f64, r: f64| 1e-6 * (1.0 + r) * (1.0 + b.abs() * 1e-3);
            let (r, s) = (self.random(), self.random());
            self.lo[j] -= by(self.lo[j], r);
            self.up[j] += by(self.up[j], s);
        }
    }

    /// The leaving variable and the step, for the column `alpha` of the entering variable moving in
    /// the direction `sign`.
    fn ratio_test(&self, q: usize, sign: f64, alpha: &[f64], loose: f64, bland: bool) -> Step {
        // The basic variables that stop the step: position, distance, rate and bound.
        let mut stops = Vec::new();
        let mut limit = f64::INFINITY;
        for (k, &a) in alpha.iter().enumerate() {
            if a.abs() <= PIVOT {
                continue;
            }
            let j = self.basis.head[k] as usize;
            let rate = sign * a;
            let outside = self.outside(j, loose);
            // A variable outside its bounds stops the step where it reaches them.
            let bound = if rate > 0.0 {
                match outside {
                    v if v > 0.0 => self.up[j],
                    v if v < 0.0 => continue,
                    _ => self.lo[j],
                }
            } else {
                match outside {
                    v if v < 0.0 => self.lo[j],
                    v if v > 0.0 => continue,
                    _ => self.up[j],
                }
            };
            if !bound.is_finite() {
                continue;
            }
            let distance = (self.x[j] - bound) * rate.signum();
            let rate = rate.abs();
            let slack = if bland {
                0.0
            } else {
                loose * self.model.feasibility[j]
            };
            limit = limit.min((distance.max(0.0) + slack) / rate);
            stops.push((k, distance, rate, bound));
        }
        let own = self.up[q] - self.lo[q];
        if own <= limit {
            return if own.is_finite() {
                Step::Flip(own)
            } else {
                Step::Unbounded
            };
        }
        let within = stops
            .into_iter()
            .filter(|&(_, distance, rate, _)| distance.max(0.0) / rate <= limit);
        let chosen = if bland {
            within.min_by_key(|&(k, ..)| self.basis.head[k])
        } else {
            within.max_by(|a, b| a.2.total_cmp(&b.2))
        };
        match chosen {
            Some((k, distance, rate, bound)) => Step::Leave(k, distance.max(0.0) / rate, bound),
            None => Step::Unbounded,
        }
    }

    /// The row `k` of `B^-1 [A -I]` in `self.row` for the variables and in the result for the rows.
    fn pivot_row(&mut self, k: usize) -> Vec<f64> {
        let mut rho = vec![0.0; self.model.m];
        rho[k] = 1.0;
        self.factor.btran(&mut rho);
        for &j in &self.in_row {
            self.row[j as usize] = 0.0;
            self.marked[j as usize] = false;
        }
        self.in_row.clear();
        for (i, &r) in rho.iter().enumerate() {
            if r.abs() <= 1e-12 {
                continue;
            }
            let (columns, values) = self.model.rows.line(i);
            for (&j, &a) in columns.iter().zip(values) {
                if !self.marked[j as usize] {
                    self.marked[j as usize] = true;
                    self.in_row.push(j);
                }
                self.row[j as usize] += a * r;
            }
        }
        rho
    }

    /// Updates the Devex weights, and the reduced costs where `costs`, for `q` entering at the
    /// position `k` of the basis, where its column has `pivot`.
    fn update_prices(&mut self, q: usize, k: usize, pivot: f64, costs: bool) {
        let rho = self.pivot_row(k);
        let n = self.model.n;
        let p = self.basis.head[k] as usize;
        let weight = self.weight[q];
        let step = self.d[q] / pivot;
        let mut update = |j: usize, a: f64, at: At| {
            if at == At::Basic || j == q || a == 0.0 {
                return;
            }
            let ratio = a / pivot;
            self.weight[j] = self.weight[j].max(ratio * ratio * weight);
            if costs {
                self.d[j] -= step * a;
            }
        };
        for &j in &self.in_row {
            let j = j as usize;
            update(j, self.row[j], self.basis.at[j]);
        }
        for (i, &r) in rho.iter().enumerate() {
            update(n + i, -r, self.basis.at[n + i]);
        }
        self.weight[p] = (weight / (pivot * pivot)).max(1.0);
        if costs {
            self.d[p] = -step;
        }
        self.d[q] = 0.0;
        if weight > 1e7 {
            self.weight.fill(1.0);
        }
    }

    /// Solves from the present basis.
    pub fn run(&mut self, limits: Limits) -> Outcome {
        let m = self.model.m;
        self.lo.clone_from(&self.lower);
        self.up.clone_from(&self.upper);
        if self.lo.iter().zip(&self.up).any(|(l, u)| l > u) {
            return Outcome::Infeasible;
        }
        self.settle();
        self.weight.fill(1.0);
        let start = self.iterations;
        // The tolerances of the bounds are widened by `loose` once what is left is rounding, and
        // with those of the reduced costs (`dull`) after far more steps than such a problem needs.
        let (mut loose, mut dull) = (1.0_f64, 1.0);
        let patience = 10 * (m + self.model.n) + 1000;
        // Changes of bounds or basis since the values were solved for afresh.
        let mut stale = true;
        let mut changes = 0_usize;
        // The phase whose reduced costs `d` holds.
        let mut priced = None;
        // The part of the objective in that of the first phase, which leads it to a good point;
        // it is taken out where it stands against feasibility.
        let mut mix = 0.1;
        let (mut stall, mut perturbed, mut perturbations) = (0_usize, false, 0);
        let mut bland = false;
        let mut resets = 0;
        // Steps that left the bounds again after they were satisfied.
        let (mut relapses, mut feasible) = (0, false);
        loop {
            if self.factor.lu.is_none() && m > 0 || self.factor.worn() {
                if !self.factorize() {
                    resets += 1;
                    if resets > 3 {
                        return Outcome::Numerical;
                    }
                    self.slack_basis();
                    self.settle();
                    continue;
                }
                stale = true;
            }
            if stale {
                self.solve_basics();
                (stale, priced, changes) = (false, None, 0);
            }
            let worst = self
                .basis
                .head
                .iter()
                .map(|&j| self.outside(j as usize, loose).abs())
                .fold(0.0, f64::max);
            if !worst.is_finite() {
                resets += 1;
                if resets > 3 {
                    return Outcome::Numerical;
                }
                self.slack_basis();
                self.settle();
                stale = true;
                continue;
            }
            let first = worst > 0.0;
            // Rounding can lead out of bounds again and again: then they are widened.
            if first && feasible && !stale {
                relapses += 1;
                if relapses > 20 && loose < 1e3 {
                    (relapses, loose) = (0, loose * 10.0);
                }
            }
            feasible = !first;
            if priced != Some(first) {
                self.price(loose, first, mix);
                priced = Some(first);
            } else if first {
                self.reprice(loose);
            }
            let Some(q) = self.entering(bland, dull) else {
                if changes > 0 {
                    // Make sure with a factorization and values that are fresh.
                    self.factor.lu = None;
                    stale = true;
                } else if perturbed {
                    self.lo.clone_from(&self.lower);
                    self.up.clone_from(&self.upper);
                    self.settle();
                    (perturbed, stale) = (false, true);
                } else if !first {
                    return Outcome::Optimal;
                } else if mix > 0.0 {
                    mix = less(mix);
                    priced = None;
                } else if worst <= 1e-6 && loose == 1.0 {
                    // Only just outside: rounding.
                    loose = 100.0;
                } else {
                    return Outcome::Infeasible;
                }
                continue;
            };
            if self.iterations - start >= limits.iterations {
                return Outcome::Iterations;
            }
            if limits.late() {
                return Outcome::Time;
            }
            let mut alpha = vec![0.0; m];
            self.add_column(q, 1.0, &mut alpha);
            self.factor.ftran(&mut alpha);
            let sign = match self.basis.at[q] {
                At::Upper => -1.0,
                At::Zero if self.d[q] > 0.0 => -1.0,
                _ => 1.0,
            };
            let step = self.ratio_test(q, sign, &alpha, loose, bland);
            let length = match step {
                Step::Flip(t) | Step::Leave(_, t, _) => t,
                Step::Unbounded => {
                    if changes > 0 {
                        self.factor.lu = None;
                        stale = true;
                    } else if perturbed {
                        self.lo.clone_from(&self.lower);
                        self.up.clone_from(&self.upper);
                        self.settle();
                        (perturbed, stale) = (false, true);
                    } else if first && mix > 0.0 {
                        mix = less(mix);
                        priced = None;
                    } else if first {
                        return Outcome::Numerical;
                    } else {
                        return Outcome::Unbounded;
                    }
                    continue;
                }
            };
            // A small pivot may be rounding: look again with a fresh factorization.
            if let Step::Leave(k, ..) = step
                && alpha[k].abs() < 1e-7
                && !self.factor.etas.is_empty()
            {
                self.factor.lu = None;
                stale = true;
                continue;
            }
            for (&j, &a) in self.basis.head.iter().zip(&alpha) {
                if a != 0.0 {
                    self.x[j as usize] -= sign * length * a;
                }
            }
            match step {
                Step::Flip(_) => {
                    let at = &mut self.basis.at[q];
                    (*at, self.x[q]) = if sign > 0.0 {
                        (At::Upper, self.up[q])
                    } else {
                        (At::Lower, self.lo[q])
                    };
                }
                Step::Leave(k, _, bound) => {
                    self.update_prices(q, k, alpha[k], priced.is_some());
                    let p = self.basis.head[k] as usize;
                    // It leaves at a bound, so no longer counts as outside.
                    if first {
                        self.d[p] -= self.infeasibility[p];
                        self.infeasibility[p] = 0.0;
                    }
                    self.basis.at[p] = if bound == self.lo[p] {
                        At::Lower
                    } else {
                        At::Upper
                    };
                    self.x[p] = bound;
                    self.x[q] += sign * length;
                    self.basis.at[q] = At::Basic;
                    self.basis.head[k] = q as u32;
                    self.factor.push(k, &alpha);
                }
                Step::Unbounded => unreachable!("handled above"),
            }
            self.iterations += 1;
            changes += 1;
            if (self.iterations - start).is_multiple_of(patience) && dull < 1e4 {
                dull *= 10.0;
                loose = loose.max(dull);
                priced = None;
            }
            if length > 1e-9 {
                (stall, bland) = (0, false);
                continue;
            }
            stall += 1;
            if stall > 30 + m / 10 && perturbations < 8 {
                self.perturb();
                (stall, perturbed) = (0, true);
                perturbations += 1;
                priced = None;
            } else if stall > 200 + m {
                bland = true;
            }
        }
    }
}

/// The next smaller part of the objective in the first phase.
fn less(mix: f64) -> f64 {
    if mix > 1e-3 { mix * 0.1 } else { 0.0 }
}

enum Step {
    /// The entering variable reaches its other bound first.
    Flip(f64),
    /// The position of the variable that leaves, the step, and the bound that it reaches.
    Leave(usize, f64, f64),
    Unbounded,
}
