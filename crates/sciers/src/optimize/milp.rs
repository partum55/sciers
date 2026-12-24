//! Mixed-integer linear programs: `scipy.optimize.milp`, by branch and bound on the
//! [`simplex`](super::simplex) method. A node is solved from the basis of its parent; the search
//! follows one child down and then takes the node of the best bound (the deepest one while no point
//! is known). The variable to branch on is chosen by pseudocosts: how much the objective rose per
//! unit, in earlier branches on it.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::rc::Rc;

use numers::{Array, Result};

use super::program::{
    Integrality, LinearProgram, ProgramStatus, Reduced, activity, deadline, status, whole,
};
use super::simplex::{Basis, Limits, Outcome, Simplex};
use super::vector::{array, value};

/// How far from an integer a value may be.
const WHOLE: f64 = 1e-6;

/// How [`milp`] goes about it.
#[derive(Clone, Copy, Debug)]
pub struct MixedOptions {
    /// The most linear programs to solve.
    pub node_limit: Option<usize>,
    /// The most seconds.
    pub time_limit: Option<f64>,
    /// Stop once the objective is known within this fraction of it.
    pub relative_gap: f64,
    /// Whether to reduce the problem first.
    pub presolve: bool,
}

impl Default for MixedOptions {
    fn default() -> Self {
        MixedOptions {
            node_limit: None,
            time_limit: None,
            relative_gap: 1e-4,
            presolve: true,
        }
    }
}

/// What [`milp`] returns.
#[derive(Clone, Debug)]
pub struct MixedSolution {
    pub status: ProgramStatus,
    /// The best point found, if any.
    pub x: Option<Array>,
    /// Its `cost'x`.
    pub objective: f64,
    /// The linear programs solved.
    pub nodes: usize,
    /// No point has a lower objective than this.
    pub dual_bound: f64,
    /// `(objective - dual_bound) / |objective|`.
    pub gap: f64,
    /// The steps of the simplex method.
    pub iterations: usize,
}

/// Which way a variable was branched on, and how far that moved it, to learn its pseudocost.
#[derive(Clone, Copy)]
struct Branch {
    variable: usize,
    up: bool,
    distance: f64,
}

struct Node {
    /// The bounds that differ from those of the root: variable, lower, upper.
    bounds: Vec<(u32, f64, f64)>,
    basis: Option<Rc<Basis>>,
    bound: f64,
    branch: Option<Branch>,
    /// The branches between the root and here.
    depth: usize,
    /// Lower comes first, and of equals the shallower node.
    priority: f64,
}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        let order = other.priority.total_cmp(&self.priority);
        order.then_with(|| other.depth.cmp(&self.depth))
    }
}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Node {}

/// The rise of the objective per unit, down and up, of each variable: sums and counts.
struct Pseudocosts {
    each: Vec<[(f64, usize); 2]>,
    all: [(f64, usize); 2],
}

impl Pseudocosts {
    fn learn(&mut self, branch: Branch, rise: f64) {
        let way = usize::from(branch.up);
        let per_unit = rise.max(0.0) / branch.distance.max(WHOLE);
        for (sum, count) in [&mut self.each[branch.variable][way], &mut self.all[way]] {
            *sum += per_unit;
            *count += 1;
        }
    }

    fn guess(&self, variable: usize, way: usize) -> f64 {
        let (sum, count) = self.each[variable][way];
        let (all, counted) = self.all[way];
        if count > 0 {
            sum / count as f64
        } else if counted > 0 {
            all / counted as f64
        } else {
            1.0
        }
    }
}

/// A variable that has to move: itself, its value, and the bounds of the two children, the one
/// nearer to the value first.
struct Split {
    variable: usize,
    children: [(f64, f64, bool, f64); 2],
}

struct Search<'a> {
    program: &'a LinearProgram,
    kinds: &'a [Integrality],
    reduced: &'a Reduced,
}

impl Search<'_> {
    /// How the value `x` of the variable `k` that is left, within `(low, high)`, must be split.
    fn split(&self, k: usize, x: f64, bounds: (f64, f64)) -> Option<(Split, f64)> {
        let j = self.reduced.columns[k];
        let kind = self.kinds[j];
        let (low, high) = bounds;
        if kind.semi() {
            let (l, u) = (self.program.bounds.lower[j], self.program.bounds.upper[j]);
            let (l, u) = if kind.integer() { whole(l, u) } else { (l, u) };
            // Whether 0 or within [l, u] is still open.
            let open = (low, high) != (0.0, 0.0) && (low, high) != (l, u);
            if open && x.abs() > WHOLE && (x < l - WHOLE || x > u + WHOLE) {
                let split = Split {
                    variable: k,
                    children: [(0.0, 0.0, false, x.abs()), (l, u, true, (l - x).abs())],
                };
                return Some((split, x));
            }
        }
        if !kind.integer() || (x - x.round()).abs() <= WHOLE {
            return None;
        }
        let down = (low, x.floor(), false, x - x.floor());
        let up = (x.ceil(), high, true, x.ceil() - x);
        let children = if x - x.floor() < 0.5 {
            [down, up]
        } else {
            [up, down]
        };
        Some((
            Split {
                variable: k,
                children,
            },
            x,
        ))
    }

    /// The objective of the variables that are left, in the units of the problem.
    fn objective(&self, x: &[f64]) -> f64 {
        let x = self.reduced.restore(x);
        self.program.cost.iter().zip(&x).map(|(c, x)| c * x).sum()
    }

    /// Whether the scaled point `x` with its integer variables rounded satisfies the limits.
    fn rounded(&self, x: &[f64]) -> Option<Vec<f64>> {
        let reduced = self.reduced;
        let n = reduced.model.n;
        let mut x = x[..n].to_vec();
        for (k, x) in x.iter_mut().enumerate() {
            let kind = self.kinds[reduced.columns[k]];
            let s = reduced.column_scale[k];
            if kind.integer() {
                *x = (*x * s).round() / s;
            }
            let value = *x * s;
            let (l, u) = (reduced.lower[k] * s - WHOLE, reduced.upper[k] * s + WHOLE);
            let j = reduced.columns[k];
            let within = if kind.semi() {
                let (l, u) = (self.program.bounds.lower[j], self.program.bounds.upper[j]);
                value.abs() <= WHOLE || (value >= l - WHOLE && value <= u + WHOLE)
            } else {
                value >= l && value <= u
            };
            if !within {
                return None;
            }
        }
        let rows = activity(&reduced.model.rows, &x);
        rows.iter()
            .enumerate()
            .all(|(i, &r)| r >= reduced.lower[n + i] - 1e-7 && r <= reduced.upper[n + i] + 1e-7)
            .then_some(x)
    }
}

/// Solves a linear program in which some variables must take whole values, or may be 0 instead of
/// within their bounds; `integrality` says which for each variable.
///
/// ```
/// use sciers::{Array, sparse::Compressed};
/// use sciers::optimize::{Bounds, Integrality, LinearProgram, MixedOptions, milp};
///
/// // max y with -x + y <= 1, 3x + 2y <= 12, 2x + 3y <= 12 and x, y whole and not negative.
/// let indptr = Array::from_vec(vec![0_i32, 2, 4, 6], &[4])?;
/// let indices = Array::from_vec(vec![0_i32, 1, 0, 1, 0, 1], &[6])?;
/// let data = Array::from_vec(vec![-1.0_f64, 1.0, 3.0, 2.0, 2.0, 3.0], &[6])?;
/// let program = LinearProgram {
///     cost: vec![0.0, -1.0],
///     matrix: Compressed::new(3, 2, &indptr, &indices, &data)?,
///     row_lower: vec![f64::NEG_INFINITY; 3],
///     row_upper: vec![1.0, 12.0, 12.0],
///     bounds: Bounds { lower: vec![0.0; 2], upper: vec![f64::INFINITY; 2] },
/// };
/// let solution = milp(&program, &[Integrality::Integer; 2], &MixedOptions::default())?;
/// assert_eq!(solution.objective, -2.0);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn milp(
    program: &LinearProgram,
    integrality: &[Integrality],
    options: &MixedOptions,
) -> Result<MixedSolution> {
    let full = program.full()?;
    let n = full.columns.lines();
    if integrality.len() != n {
        return Err(value("integrality must have one entry for each variable"));
    }
    let limits = Limits {
        deadline: deadline(options.time_limit),
        iterations: usize::MAX,
    };
    let nothing = |status| MixedSolution {
        status,
        x: None,
        objective: f64::NAN,
        nodes: 0,
        dual_bound: f64::NAN,
        gap: f64::NAN,
        iterations: 0,
    };
    let Some(reduced) = Reduced::new(program, &full, integrality, options.presolve) else {
        return Ok(nothing(ProgramStatus::Infeasible));
    };
    let search = Search {
        program,
        kinds: integrality,
        reduced: &reduced,
    };
    // The bounds of the root in the units of the problem: a semi-continuous variable may be
    // anywhere between 0 and its bounds.
    let columns = reduced.model.n;
    let mut root: Vec<(f64, f64)> = (0..columns)
        .map(|k| {
            let s = reduced.column_scale[k];
            (reduced.lower[k] * s, reduced.upper[k] * s)
        })
        .collect();
    for (k, bounds) in root.iter_mut().enumerate() {
        if integrality[reduced.columns[k]].semi() {
            if bounds.0 > bounds.1 {
                // Only 0 is left.
                *bounds = (0.0, 0.0);
            }
            *bounds = (bounds.0.min(0.0), bounds.1.max(0.0));
        }
    }
    // Where all costs are whole numbers of whole variables, so is every objective.
    let granular = program
        .cost
        .iter()
        .zip(integrality)
        .all(|(&c, kind)| c == 0.0 || kind.integer() && c.fract() == 0.0 && c.abs() < 1e12);

    let mut lower = reduced.lower.clone();
    let mut upper = reduced.upper.clone();
    for (k, &(l, u)) in root.iter().enumerate() {
        let s = reduced.column_scale[k];
        (lower[k], upper[k]) = (l / s, u / s);
    }
    let mut simplex = Simplex::new(&reduced.model, lower, upper);
    let mut costs = Pseudocosts {
        each: vec![[(0.0, 0); 2]; columns],
        all: [(0.0, 0); 2],
    };
    // Down to this depth, one child is followed straight down. Below it, the shallowest node comes
    // first, as a dive along an unbounded direction of the relaxation would not end.
    let plunge = 100 + 2 * columns;
    let mut open = BinaryHeap::new();
    let mut next = Some(Node {
        bounds: Vec::new(),
        basis: None,
        bound: f64::NEG_INFINITY,
        branch: None,
        depth: 0,
        priority: 0.0,
    });
    let mut best: Option<Vec<f64>> = None;
    let mut incumbent = f64::INFINITY;
    // The least bound of the nodes left out as no better than the gap allows.
    let mut left_out = f64::INFINITY;
    let mut nodes = 0;
    let mut stopped = None;
    let mut trouble = false;
    let mut changed: Vec<u32> = Vec::new();

    while let Some(node) = next.take().or_else(|| open.pop()) {
        let cutoff = |incumbent: f64| {
            incumbent
                - (options.relative_gap * incumbent.abs())
                    .max(1e-6)
                    .min(incumbent.abs() + 1e-6)
        };
        if incumbent.is_finite() && node.bound >= cutoff(incumbent) {
            left_out = left_out.min(node.bound);
            continue;
        }
        if options.node_limit.is_some_and(|limit| nodes >= limit) {
            stopped = Some(ProgramStatus::NodeLimit);
        } else if limits.late() {
            stopped = Some(ProgramStatus::TimeLimit);
        }
        if stopped.is_some() {
            next = Some(node);
            break;
        }
        let set = |simplex: &mut Simplex, k: usize, l: f64, u: f64| {
            let s = reduced.column_scale[k];
            (simplex.lower[k], simplex.upper[k]) = (l / s, u / s);
        };
        for &k in &changed {
            let (l, u) = root[k as usize];
            set(&mut simplex, k as usize, l, u);
        }
        changed.clear();
        for &(k, l, u) in &node.bounds {
            set(&mut simplex, k as usize, l, u);
            changed.push(k);
        }
        if let Some(basis) = &node.basis {
            simplex.set_basis(basis);
        }
        let outcome = simplex.run(limits);
        nodes += 1;
        match outcome {
            Outcome::Optimal => {}
            Outcome::Infeasible => continue,
            Outcome::Unbounded => {
                let mut solution = nothing(ProgramStatus::UnboundedOrInfeasible);
                (solution.nodes, solution.iterations) = (nodes, simplex.iterations);
                return Ok(solution);
            }
            Outcome::Numerical => {
                trouble = true;
                continue;
            }
            Outcome::Iterations | Outcome::Time => {
                stopped = Some(status(outcome));
                next = Some(node);
                break;
            }
        }
        let z = search.objective(&simplex.x);
        if let Some(branch) = node.branch {
            costs.learn(branch, z - node.bound);
        }
        let z = if granular { (z - 1e-6).ceil() } else { z };
        if incumbent.is_finite() && z >= cutoff(incumbent) {
            left_out = left_out.min(z);
            continue;
        }

        // The variable whose two children promise the largest rises.
        let mut chosen: Option<(Split, f64, f64)> = None;
        for k in 0..columns {
            let s = reduced.column_scale[k];
            let x = simplex.x[k] * s;
            let bounds = (simplex.lower[k] * s, simplex.upper[k] * s);
            let Some((split, x)) = search.split(k, x, bounds) else {
                continue;
            };
            let mut score = 1.0;
            for &(.., up, distance) in &split.children {
                score *= (costs.guess(k, usize::from(up)) * distance).max(1e-6);
            }
            if chosen.as_ref().is_none_or(|c| score > c.2) {
                chosen = Some((split, x, score));
            }
        }
        let candidate = match &chosen {
            None => Some(simplex.x[..columns].to_vec()),
            Some(_) => search.rounded(&simplex.x),
        };
        if let Some(candidate) = candidate {
            let found = search.objective(&candidate);
            if found < incumbent {
                let first = best.is_none();
                (incumbent, best) = (found, Some(candidate));
                if first {
                    // From depth to bounds.
                    open = open
                        .into_vec()
                        .into_iter()
                        .map(|mut n: Node| {
                            n.priority = n.bound;
                            n
                        })
                        .collect();
                }
            }
        }
        let Some((split, _, _)) = chosen else {
            continue;
        };
        if incumbent.is_finite() && z >= cutoff(incumbent) {
            left_out = left_out.min(z);
            continue;
        }
        // ponytail: past 256 MB of saved bases, nodes start from the basis at hand.
        let size = simplex.at().len() + 4 * simplex.basis().head.len();
        let basis = (open.len() * size < 1 << 28).then(|| Rc::new(simplex.basis().clone()));
        let k = split.variable;
        let depth = node.depth + 1;
        let mut children = split.children.iter().map(|&(l, u, up, distance)| {
            let mut bounds = node.bounds.clone();
            bounds.retain(|b| b.0 != k as u32);
            bounds.push((k as u32, l, u));
            Node {
                depth,
                priority: if best.is_some() {
                    z
                } else if depth < plunge {
                    -(depth as f64)
                } else {
                    depth as f64
                },
                bounds,
                basis: basis.clone(),
                bound: z,
                branch: Some(Branch {
                    variable: k,
                    up,
                    distance,
                }),
            }
        });
        next = (depth < plunge).then(|| children.next()).flatten();
        open.extend(children);
    }

    let pending = open
        .iter()
        .chain(&next)
        .fold(left_out, |m, n| m.min(n.bound));
    let dual_bound = pending.min(incumbent);
    let mut iterations = simplex.iterations;
    let x = best.map(|mut scaled| {
        // The continuous variables once more, with the others exactly whole.
        for &k in &changed {
            let (l, u) = root[k as usize];
            let s = reduced.column_scale[k as usize];
            (simplex.lower[k as usize], simplex.upper[k as usize]) = (l / s, u / s);
        }
        let mut continuous = false;
        for (k, &value) in scaled.iter().enumerate() {
            let kind = integrality[reduced.columns[k]];
            let s = reduced.column_scale[k];
            if kind.integer() {
                let v = (value * s).round() / s;
                (simplex.lower[k], simplex.upper[k]) = (v, v);
            } else if kind.semi() && (value * s).abs() <= WHOLE {
                (simplex.lower[k], simplex.upper[k]) = (0.0, 0.0);
            } else {
                continuous = true;
                if kind.semi() {
                    let j = reduced.columns[k];
                    (simplex.lower[k], simplex.upper[k]) =
                        (program.bounds.lower[j] / s, program.bounds.upper[j] / s);
                }
            }
        }
        if continuous {
            let unlimited = Limits {
                deadline: None,
                iterations: 100_000 + 100 * (columns + reduced.model.m),
            };
            if simplex.run(unlimited) == Outcome::Optimal {
                scaled.clear();
                scaled.extend_from_slice(&simplex.x[..columns]);
            }
            iterations = simplex.iterations;
        }
        let mut x = reduced.restore(&scaled);
        for (x, kind) in x.iter_mut().zip(integrality) {
            if kind.integer() {
                *x = x.round() + 0.0;
            }
        }
        x
    });
    let objective = x.as_ref().map_or(f64::NAN, |x| {
        program.cost.iter().zip(x).map(|(c, x)| c * x).sum()
    });
    let status = match (stopped, &x) {
        (Some(status), _) => status,
        (None, Some(_)) => ProgramStatus::Optimal,
        (None, None) if trouble => ProgramStatus::Numerical,
        (None, None) => ProgramStatus::Infeasible,
    };
    let dual_bound = dual_bound.min(objective);
    let gap = if x.is_none() {
        f64::NAN
    } else if objective == dual_bound {
        0.0
    } else {
        (objective - dual_bound) / objective.abs()
    };
    Ok(MixedSolution {
        status,
        x: x.map(|x| array(&x)),
        objective,
        nodes,
        dual_bound,
        gap,
        iterations,
    })
}
