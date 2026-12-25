//! DIRECT (Jones and coworkers) and its locally biased variant DIRECT-L (Gablonsky and Kelley): the box is cut into
//! thirds again and again where a hyperrectangle may hold the minimum. Follows the C version, by Steven G. Johnson, of
//! Gablonsky's Fortran program that SciPy uses, so that it evaluates the same points (see `THIRD_PARTY.md`).

use std::cmp::Ordering;

use numers::Result;

use crate::optimize::Bounds;
use crate::optimize::vector::value;

/// Settings of [`direct`]; the defaults are SciPy's.
#[derive(Clone, Copy, Debug)]
pub struct DirectOptions {
    /// How much better than the best a hyperrectangle must promise to be, as a part of the best; negative adapts it.
    pub eps: f64,
    /// The most evaluations (about: an iteration is finished); `None` for 1000 per variable, zero for 100000.
    pub maxfun: Option<usize>,
    /// The most iterations; zero for no limit.
    pub maxiter: usize,
    /// DIRECT-L, which looks harder near the best point.
    pub locally_biased: bool,
    /// The least value of the objective, where it is known.
    pub f_min: f64,
    /// Stop when the best is within this relative error of `f_min`.
    pub f_min_rtol: f64,
    /// Stop when the hyperrectangle of the best point has at most this part of the volume; zero for never.
    pub vol_tol: f64,
    /// Stop when its sides are at most this measure; zero for never.
    pub len_tol: f64,
}

impl Default for DirectOptions {
    fn default() -> Self {
        DirectOptions {
            eps: 1e-4,
            maxfun: None,
            maxiter: 1000,
            locally_biased: true,
            f_min: f64::NEG_INFINITY,
            f_min_rtol: 1e-4,
            vol_tol: 1e-16,
            len_tol: 1e-6,
        }
    }
}

/// Why [`direct`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectStop {
    /// After `maxfun` evaluations.
    MaxEvaluations,
    /// After `maxiter` iterations.
    MaxIterations,
    /// Within `f_min_rtol` of `f_min`.
    KnownMinimum,
    /// The hyperrectangle of the best point is within `vol_tol`.
    Volume,
    /// Its sides are within `len_tol`.
    Length,
    /// The hyperrectangles cannot be cut further.
    MaxLevels,
    /// No memory is left for more points.
    NoRoom,
}

/// The result of [`direct`].
#[derive(Clone, Debug)]
pub struct Directed {
    /// The best point.
    pub x: Vec<f64>,
    /// The objective there; `inf` if it was nowhere finite or `-inf`.
    pub fun: f64,
    /// Iterations.
    pub nit: usize,
    /// Evaluations of the objective.
    pub nfev: usize,
    /// Why it ended.
    pub stop: DirectStop,
}

/// The objective of [`direct`], and what is called with the best point after each iteration.
pub trait DirectProblem {
    /// The objective.
    fn value(&mut self, x: &[f64]) -> Result<f64>;

    /// Called after each iteration.
    fn iteration(&mut self, best: &[f64]) -> Result<()> {
        let _ = best;
        Ok(())
    }
}

impl<F: FnMut(&[f64]) -> Result<f64>> DirectProblem for F {
    fn value(&mut self, x: &[f64]) -> Result<f64> {
        self(x)
    }
}

/// The most hyperrectangles that are cut in one iteration.
const MAX_DIVIDE: usize = 5000;

/// The hyperrectangles. Points are numbered from 1; 0 ends a list.
struct Boxes<'a> {
    problem: &'a mut dyn DirectProblem,
    n: usize,
    biased: bool,
    width: Vec<f64>,
    shift: Vec<f64>,
    /// Centers in the unit cube, row after row.
    centers: Vec<f64>,
    /// How often each side has been cut in three.
    cuts: Vec<usize>,
    values: Vec<f64>,
    /// The next point of the list that a point is in, or of the list of free points.
    next: Vec<usize>,
    free: usize,
    /// For each size, the list of the hyperrectangles of that size, by their values.
    anchor: Vec<usize>,
    /// The greatest size that has had a list.
    highest: usize,
    best: usize,
    fun: f64,
    nfev: usize,
}

impl Boxes<'_> {
    fn cuts_of(&self, i: usize) -> &[usize] {
        &self.cuts[i * self.n..(i + 1) * self.n]
    }

    fn fewest_cuts(&self, i: usize) -> usize {
        self.cuts_of(i).iter().copied().min().unwrap_or(0)
    }

    /// The size class of a hyperrectangle.
    fn level(&self, i: usize) -> usize {
        if self.biased {
            self.fewest_cuts(i)
        } else {
            self.volume_class(i)
        }
    }

    /// Orders hyperrectangles by their volume.
    fn volume_class(&self, i: usize) -> usize {
        let least = self.fewest_cuts(i);
        let cuts = self.cuts_of(i);
        let like_first = cuts.iter().filter(|&&c| c == cuts[0]).count();
        if least == cuts[0] {
            least * self.n + self.n - like_first
        } else {
            least * self.n + like_first
        }
    }

    fn point(&self, i: usize) -> Vec<f64> {
        (0..self.n)
            .map(|j| (self.centers[i * self.n + j] + self.shift[j]) * self.width[j])
            .collect()
    }

    fn evaluate(&mut self, i: usize) -> Result<()> {
        let x = self.point(i);
        let y = self.problem.value(&x)?;
        // NaN would stay the best for good.
        self.values[i] = if y.is_nan() { f64::INFINITY } else { y };
        self.nfev += 1;
        Ok(())
    }

    /// The sides of `i` that are longest.
    fn long_sides(&self, i: usize) -> Vec<usize> {
        let least = self.fewest_cuts(i);
        (0..self.n)
            .filter(|&j| self.cuts_of(i)[j] == least)
            .collect()
    }

    /// Cuts `sample` in thirds along its longest `sides`, whose thirds are `delta` long; `false` if there is no room.
    fn divide(&mut self, sample: usize, sides: &[usize], delta: f64) -> Result<bool> {
        let n = self.n;
        let (start, mut last) = (self.free, 0);
        for _ in 0..2 * sides.len() {
            let i = self.free;
            self.cuts.copy_within(sample * n..(sample + 1) * n, i * n);
            self.centers
                .copy_within(sample * n..(sample + 1) * n, i * n);
            last = i;
            self.free = self.next[i];
            if self.free == 0 {
                return Ok(false);
            }
        }
        self.next[last] = 0;
        let mut i = start;
        for &j in sides {
            self.centers[i * n + j] = self.centers[sample * n + j] + delta;
            i = self.next[i];
            self.centers[i * n + j] = self.centers[sample * n + j] - delta;
            i = self.next[i];
        }
        let mut i = start;
        while i != 0 {
            self.evaluate(i)?;
            i = self.next[i];
        }
        let mut i = start;
        while i != 0 {
            if self.values[i] < self.fun {
                (self.fun, self.best) = (self.values[i], i);
            }
            i = self.next[i];
        }
        // The side whose two new values hold the least is cut first, so that they get the largest rectangles.
        let mut order = Vec::with_capacity(sides.len());
        let mut i = start;
        for &j in sides {
            let second = self.next[i];
            let least = self.values[second].min(self.values[i]);
            order.push((least, j, i));
            i = self.next[second];
        }
        order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
        for (done, &(_, j, _)) in order.iter().enumerate() {
            let cuts = self.cuts[sample * n + j] + 1;
            self.cuts[sample * n + j] = cuts;
            for &(_, _, first) in &order[done..] {
                let second = self.next[first];
                self.cuts[first * n + j] = cuts;
                self.cuts[second * n + j] = cuts;
            }
        }
        // Into the lists of their sizes.
        let mut i = start;
        for _ in sides {
            let (one, two) = (i, self.next[i]);
            i = self.next[two];
            self.insert_pair(one, two);
        }
        let level = self.level(sample);
        self.highest = self.highest.max(level);
        let head = self.anchor[level];
        if head == 0 || self.values[sample] < self.values[head] {
            self.anchor[level] = sample;
            self.next[sample] = head;
        } else {
            let mut at = head;
            self.insert_after(&mut at, sample);
        }
        Ok(true)
    }

    /// Puts `new` into the list after `at` or further, before the first larger value.
    fn insert_after(&mut self, at: &mut usize, new: usize) {
        loop {
            let following = self.next[*at];
            if following == 0 || self.values[new] < self.values[following] {
                self.next[*at] = new;
                self.next[new] = following;
                return;
            }
            *at = following;
        }
    }

    /// Puts two new points of one size into its list.
    fn insert_pair(&mut self, one: usize, two: usize) {
        let level = self.level(one);
        self.highest = self.highest.max(level);
        let head = self.anchor[level];
        let lower = self.values[two] < self.values[one];
        if head == 0 {
            if lower {
                self.anchor[level] = two;
                self.next[two] = one;
                self.next[one] = 0;
            } else {
                self.anchor[level] = one;
                self.next[two] = 0;
            }
            return;
        }
        let mut at = head;
        let (first, second) = if lower { (two, one) } else { (one, two) };
        if self.values[first] < self.values[head] {
            self.anchor[level] = first;
            // Not alike for the two orders, as in the C program.
            let before = if lower {
                self.values[second] < self.values[head]
            } else {
                self.values[second] <= self.values[head]
            };
            if before {
                self.next[first] = second;
                self.next[second] = head;
            } else {
                self.next[first] = head;
                self.insert_after(&mut at, second);
            }
        } else {
            self.insert_after(&mut at, first);
            self.insert_after(&mut at, second);
        }
    }

    /// The hyperrectangles that may hold the minimum, as `(point, size)`: those on the lower convex hull of value
    /// against size.
    fn choose(&self, sizes: &[f64], eps: f64) -> Vec<(usize, usize)> {
        let mut chosen: Vec<(usize, usize)> = (self.anchor[..=self.highest].iter())
            .filter(|&&i| i != 0)
            .map(|&i| (i, self.level(i)))
            .collect();
        for j in (0..chosen.len()).rev() {
            let (point, size) = chosen[j];
            let (mut lowest, mut highest) = (f64::INFINITY, 0.0);
            let mut keep = true;
            for (i, &(other, other_size)) in chosen.iter().enumerate() {
                if i == j || other == 0 {
                    continue;
                }
                let slope =
                    (self.values[other] - self.values[point]) / (sizes[other_size] - sizes[size]);
                if slope <= 0.0 {
                    keep = false;
                    break;
                }
                if i < j && slope < lowest {
                    lowest = slope;
                } else if i > j && slope > highest {
                    highest = slope;
                }
            }
            // The C program meant to drop those with `highest > lowest` too, but does it only when it writes a log.
            if keep && highest <= lowest {
                let needed = (self.fun - eps * self.fun.abs()).min(self.fun);
                if self.values[point] - lowest * sizes[size] > needed {
                    keep = false;
                }
            }
            if !keep {
                chosen[j].0 = 0;
            }
        }
        chosen
    }
}

/// The least of `problem` within finite `bounds`, by DIRECT.
///
/// ```
/// use sciers::optimize::{Bounds, DirectOptions, direct};
///
/// let bounds = Bounds { lower: vec![-4.0, -3.0], upper: vec![2.0, 5.0] };
/// let mut sphere = |x: &[f64]| Ok(x[0] * x[0] + x[1] * x[1]);
/// let found = direct(&mut sphere, &bounds, &DirectOptions::default())?;
/// assert!(found.fun < 1e-6);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn direct(
    problem: &mut dyn DirectProblem,
    bounds: &Bounds,
    options: &DirectOptions,
) -> Result<Directed> {
    let n = bounds.lower.len();
    if n == 0 {
        return Err(value("DIRECT requires at least one dimension, got 0"));
    }
    if bounds.upper.len() != n || !bounds.lower.iter().zip(&bounds.upper).all(|(l, u)| l < u) {
        return Err(value("Bounds are not consistent min < max"));
    }
    if (bounds.lower.iter().chain(&bounds.upper)).any(|v| v.is_infinite()) {
        return Err(value("Bounds must not be inf."));
    }
    // The capacities of the C program: at most a gigabyte for the points.
    const MEMORY: usize = 1 << 30;
    let maxfun = options
        .maxfun
        .unwrap_or_else(|| 1000usize.saturating_mul(n));
    let wanted = if maxfun == 0 {
        101_000
    } else {
        maxfun.saturating_add(1000).saturating_add(maxfun / 2)
    };
    let per_point = n.saturating_mul(12).saturating_add(20);
    let capacity = wanted.min(MEMORY / per_point);
    if capacity <= 1000 {
        return Err(value("maxfun is too large"));
    }
    let maxfun = if maxfun == 0 {
        capacity - 1000
    } else {
        2 * (capacity - 1000) / 3
    };
    let depth = if options.maxiter == 0 {
        capacity / 5
    } else {
        options.maxiter.saturating_add(1000)
    };
    let depth = depth.min((MEMORY - 24) / 20);
    let maxiter = if options.maxiter == 0 {
        depth
    } else {
        depth.saturating_sub(1000)
    };

    // The sizes of hyperrectangles, for each number of cuts and each level.
    let mut thirds = vec![1.0; depth + 2];
    let mut power = 3.0;
    for t in thirds.iter_mut().skip(1) {
        *t = 1.0 / power;
        power *= 3.0;
    }
    let sizes = if options.locally_biased {
        thirds.clone()
    } else {
        let halves: Vec<f64> = (0..n)
            .map(|j| ((n - j) as f64 + j as f64 / 9.0).sqrt() * 0.5)
            .collect();
        let mut sizes = vec![0.0; (depth / n + 2) * n + n];
        let mut power = 1.0;
        for row in sizes.chunks_exact_mut(n) {
            for (s, h) in row.iter_mut().zip(&halves) {
                *s = h / power;
            }
            power *= 3.0;
        }
        sizes
    };

    // The first point is the one after the unused 0.
    let slots = capacity + 1;
    let mut next: Vec<usize> = (1..=slots).collect();
    next[capacity] = 0;
    next[1] = 0;
    let mut boxes = Boxes {
        problem,
        n,
        biased: options.locally_biased,
        width: (0..n).map(|j| bounds.upper[j] - bounds.lower[j]).collect(),
        shift: (0..n)
            .map(|j| bounds.lower[j] / (bounds.upper[j] - bounds.lower[j]))
            .collect(),
        centers: vec![0.0; slots * n],
        cuts: vec![0; slots * n],
        values: vec![0.0; slots],
        next,
        free: 2,
        anchor: vec![0; depth + n + 2],
        highest: 0,
        best: 1,
        fun: f64::INFINITY,
        nfev: 0,
    };
    boxes.centers[n..2 * n].fill(0.5);
    boxes.evaluate(1)?;
    boxes.fun = boxes.values[1];

    let (mut eps, adapted) = (
        options.eps.abs(),
        (options.eps < 0.0).then_some(-options.eps),
    );
    let positive = |tol: f64| if tol <= 0.0 { -1.0 } else { tol };
    let (vol_tol, len_tol) = (positive(options.vol_tol), positive(options.len_tol));
    let scale = if options.f_min == 0.0 {
        1.0
    } else {
        options.f_min.abs()
    };

    let first: Vec<usize> = (0..n).collect();
    let mut stop = None;
    if !boxes.divide(1, &first, thirds[1])? {
        stop = Some(DirectStop::NoRoom);
    }
    let mut nit = 2;
    while stop.is_none() && nit < maxiter {
        let mut chosen = boxes.choose(&sizes, eps);
        if !options.locally_biased {
            // All that are as good as the first of their size.
            for k in 0..chosen.len() {
                let (point, size) = chosen[k];
                if point == 0 {
                    continue;
                }
                let head = boxes.anchor[size];
                let mut other = boxes.next[head];
                while other != 0 && boxes.values[other] - boxes.values[head] <= 1e-13 {
                    if chosen.len() >= MAX_DIVIDE {
                        stop = Some(DirectStop::MaxLevels);
                        break;
                    }
                    chosen.push((other, size));
                    other = boxes.next[other];
                }
            }
        }
        if stop.is_some() {
            break;
        }
        for (point, size) in chosen {
            if point == 0 {
                continue;
            }
            let least = boxes.fewest_cuts(point);
            if size + 1 >= depth {
                stop = Some(DirectStop::MaxLevels);
                break;
            }
            // Out of the list of its size.
            if boxes.anchor[size] == point {
                boxes.anchor[size] = boxes.next[point];
            } else {
                let mut before = boxes.anchor[size];
                while boxes.next[before] != point && boxes.next[before] != 0 {
                    before = boxes.next[before];
                }
                boxes.next[before] = boxes.next[point];
            }
            let sides = boxes.long_sides(point);
            if !boxes.divide(point, &sides, thirds[least + 1])? {
                stop = Some(DirectStop::NoRoom);
                break;
            }
        }
        if stop.is_some() {
            break;
        }
        // The rectangle of the best point, by its volume and then by its sides.
        let by_volume = boxes.volume_class(boxes.best);
        stop = if thirds[by_volume.min(depth)] <= vol_tol {
            Some(DirectStop::Volume)
        } else if sizes[boxes.level(boxes.best)] <= len_tol {
            Some(DirectStop::Length)
        } else if (boxes.fun - options.f_min) / scale <= options.f_min_rtol {
            Some(DirectStop::KnownMinimum)
        } else {
            if let Some(least) = adapted {
                eps = (boxes.fun.abs() * 1e-4).max(least);
            }
            if boxes.nfev > maxfun {
                Some(DirectStop::MaxEvaluations)
            } else {
                let best = best_point(&boxes);
                boxes.problem.iteration(&best)?;
                nit += 1;
                None
            }
        };
    }
    Ok(Directed {
        x: best_point(&boxes),
        fun: boxes.fun,
        nit,
        nfev: boxes.nfev,
        stop: stop.unwrap_or(DirectStop::MaxIterations),
    })
}

fn best_point(boxes: &Boxes) -> Vec<f64> {
    (0..boxes.n)
        .map(|j| {
            boxes.centers[boxes.best * boxes.n + j] * boxes.width[j]
                + boxes.width[j] * boxes.shift[j]
        })
        .collect()
}
