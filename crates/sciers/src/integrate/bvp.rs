//! Boundary value problems, by collocation and control of the residual.

use faer::c64;
use numers::{Array, Error, Result};

use super::{by, value};
use crate::field::{Field, load, store};
use crate::interpolate::{Basis, Extrapolate, PPoly};
use crate::linalg;
use crate::sparse::Compressed;
use crate::sparse::linalg::{LuOptions, SparseLu, Trans};

const EPS: f64 = f64::EPSILON;

/// `f(x, y, p)`: the derivatives at the points `x`, in columns as `y`.
pub type BvpFn<'a> = &'a mut dyn FnMut(&Array, &Array, &Array) -> Result<Array>;
/// `(df/dy, df/dp)` for the same arguments, of the shapes `(n, n, m)` and `(n, k, m)`.
pub type BvpJac<'a> = &'a mut dyn FnMut(&Array, &Array, &Array) -> Result<(Array, Option<Array>)>;
/// The derivatives of the conditions with respect to `y(a)`, `y(b)` and `p`, for these.
pub type BcJac<'a> =
    &'a mut dyn FnMut(&Array, &Array, &Array) -> Result<(Array, Array, Option<Array>)>;

/// The problem `y' = fun(x, y, p) + singular y / (x - a)` with `bc(y(a), y(b), p) = 0`, for `n`
/// functions `y` and `k` parameters `p`, which need `n + k` conditions.
pub struct Bvp<'a> {
    /// The equations.
    pub fun: BvpFn<'a>,
    /// The conditions at the ends.
    pub bc: BvpFn<'a>,
    /// The derivatives of `fun`; from differences if not given.
    pub fun_jac: Option<BvpJac<'a>>,
    /// The derivatives of `bc`; from differences if not given.
    pub bc_jac: Option<BcJac<'a>>,
    /// The matrix of the singular term.
    pub singular: Option<&'a Array>,
}

/// What [`solve_bvp`] is to reach.
#[derive(Clone, Copy, Debug)]
pub struct BvpOptions {
    /// The largest root mean square of `r / (1 + |f|)` in an interval, for the residual `r`.
    pub tol: f64,
    /// The largest residual of a condition; `tol` if not given.
    pub bc_tol: Option<f64>,
    /// The most nodes.
    pub max_nodes: usize,
}

impl Default for BvpOptions {
    fn default() -> Self {
        BvpOptions {
            tol: 1e-3,
            bc_tol: None,
            max_nodes: 1000,
        }
    }
}

/// How [`solve_bvp`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BvpStatus {
    /// Within the tolerances.
    Converged,
    /// It would take more nodes than allowed.
    TooManyNodes,
    /// The linear system has no solution, or not a finite one.
    Singular,
    /// The conditions are not met within the tolerance after 10 iterations.
    BoundaryResidual,
}

/// One iteration, for those who want to watch.
#[derive(Clone, Copy, Debug)]
pub struct BvpIteration {
    /// The number of it, from 1.
    pub iteration: usize,
    /// The largest residual of an interval.
    pub residual: f64,
    /// The largest residual of a condition.
    pub bc_residual: f64,
    /// The nodes, and those that are to be added.
    pub nodes: usize,
    /// The nodes to be added.
    pub added: usize,
}

/// The result of [`solve_bvp`].
#[derive(Clone, Debug)]
pub struct BvpResult {
    /// The nodes.
    pub x: Array,
    /// The solution there, in columns.
    pub y: Array,
    /// The derivatives there.
    pub yp: Array,
    /// The parameters.
    pub p: Array,
    /// The solution as a cubic spline.
    pub sol: PPoly,
    /// The residual of each interval.
    pub residuals: Array,
    /// The last iteration.
    pub last: BvpIteration,
    /// How it ended.
    pub status: BvpStatus,
}

/// Small matrices in row-major order.
type Rows<T> = Vec<T>;

/// The functions of a problem with their arrays as lists. `y` has `n` rows.
struct Wrapped<'a, 'b, T> {
    bvp: &'a mut Bvp<'b>,
    n: usize,
    k: usize,
    a: f64,
    /// `S`, and what corrects the derivatives at `a`.
    singular: Option<(Rows<T>, Rows<T>)>,
}

/// What `r += a b` adds, for `a` of `n` by `l` and `b` of `l` by `m`.
fn add_product<T: Field>(r: &mut [T], a: &[T], b: &[T], n: usize, l: usize, m: usize) {
    for i in 0..n {
        for j in 0..l {
            let x = a[i * l + j];
            for (r, &b) in r[i * m..][..m].iter_mut().zip(&b[j * m..][..m]) {
                *r += x * b;
            }
        }
    }
}

/// Column `j` of a matrix with `m` columns.
fn column<T: Field>(a: &[T], m: usize, j: usize) -> Vec<T> {
    a.iter().skip(j).step_by(m).copied().collect()
}

/// `a` as an array of the shape that it must have.
fn checked<T: Field>(a: &Array, shape: &[usize], name: &str) -> Result<Vec<T>> {
    if a.shape() != shape {
        return Err(value(format!(
            "`{name}` return is expected to have shape {}, but actually has {}.",
            tuple(shape),
            tuple(a.shape())
        )));
    }
    load(a, shape)
}

/// A shape as Python writes it.
fn tuple(shape: &[usize]) -> String {
    let list: Vec<String> = shape.iter().map(usize::to_string).collect();
    match list.len() {
        1 => format!("({},)", list[0]),
        _ => format!("({})", list.join(", ")),
    }
}

/// The step of a difference, as it is when added.
fn step<T: Field>(x: T) -> (T, T) {
    let new = x + T::parts(EPS.sqrt() * (1.0 + x.modulus()), 0.0);
    (new, new - x)
}

/// The derivatives of the conditions.
struct Ends<T> {
    ya: Rows<T>,
    yb: Rows<T>,
    p: Rows<T>,
}

impl<T: Field> Wrapped<'_, '_, T> {
    fn fun(&mut self, x: &[f64], y: &[T], p: &[T]) -> Result<Vec<T>> {
        let (n, m) = (self.n, x.len());
        let f = (self.bvp.fun)(
            &store(x.to_vec(), &[m])?,
            &store(y.to_vec(), &[n, m])?,
            &store(p.to_vec(), &[p.len()])?,
        )?;
        let mut f = checked(&f, &[n, m], "fun")?;
        if let Some((s, d)) = &self.singular {
            let over: Vec<f64> = x.iter().map(|x| 1.0 / (x - self.a)).collect();
            let from = usize::from(x[0] == self.a);
            if from == 1 {
                let first = column(&f, m, 0);
                let mut new = vec![T::zero(); n];
                add_product(&mut new, d, &first, n, n, 1);
                for (i, x) in new.into_iter().enumerate() {
                    f[i * m] = x;
                }
            }
            let mut term = vec![T::zero(); n * m];
            add_product(&mut term, s, y, n, n, m);
            for i in 0..n {
                for q in from..m {
                    f[i * m + q] += by(term[i * m + q], over[q]);
                }
            }
        }
        Ok(f)
    }

    fn bc(&mut self, ya: &[T], yb: &[T], p: &[T]) -> Result<Vec<T>> {
        let list = |x: &[T]| store(x.to_vec(), &[x.len()]);
        let r = (self.bvp.bc)(&list(ya)?, &list(yb)?, &list(p)?)?;
        checked(&r, &[self.n + self.k], "bc")
    }

    /// The derivatives of the function with respect to `y` and `p`, as `(n, n, m)` and
    /// `(n, k, m)`.
    fn fun_jac(&mut self, x: &[f64], y: &[T], p: &[T], f: &[T]) -> Result<(Vec<T>, Vec<T>)> {
        let (n, k, m) = (self.n, self.k, x.len());
        if let Some(jac) = &mut self.bvp.fun_jac {
            let (dy, dp) = jac(
                &store(x.to_vec(), &[m])?,
                &store(y.to_vec(), &[n, m])?,
                &store(p.to_vec(), &[k])?,
            )?;
            let mut dy: Vec<T> = checked(&dy, &[n, n, m], "fun_jac")?;
            let dp = match dp {
                Some(dp) => checked(&dp, &[n, k, m], "fun_jac")?,
                None => Vec::new(),
            };
            if let Some((s, d)) = &self.singular {
                let from = usize::from(x[0] == self.a);
                if from == 1 {
                    let first = column(&dy, m, 0);
                    let mut new = vec![T::zero(); n * n];
                    add_product(&mut new, d, &first, n, n, n);
                    for (i, x) in new.into_iter().enumerate() {
                        dy[i * m] = x;
                    }
                }
                for (i, &s) in s.iter().enumerate() {
                    for q in from..m {
                        dy[i * m + q] += by(s, 1.0 / (x[q] - self.a));
                    }
                }
            }
            return Ok((dy, dp));
        }
        let (mut dy, mut dp) = (vec![T::zero(); n * n * m], vec![T::zero(); n * k * m]);
        let mut moved = y.to_vec();
        for j in 0..n {
            let mut h = Vec::with_capacity(m);
            for y in &mut moved[j * m..][..m] {
                let (new, by) = step(*y);
                *y = new;
                h.push(by);
            }
            let new = self.fun(x, &moved, p)?;
            for i in 0..n {
                for q in 0..m {
                    let at = i * m + q;
                    dy[(i * n + j) * m + q] = (new[at] - f[at]).over(h[q]);
                }
            }
            moved[j * m..][..m].copy_from_slice(&y[j * m..][..m]);
        }
        let mut moved = p.to_vec();
        for j in 0..k {
            let (new, h) = step(p[j]);
            moved[j] = new;
            let new = self.fun(x, y, &moved)?;
            for i in 0..n {
                for q in 0..m {
                    let at = i * m + q;
                    dp[(i * k + j) * m + q] = (new[at] - f[at]).over(h);
                }
            }
            moved[j] = p[j];
        }
        Ok((dy, dp))
    }

    fn bc_jac(&mut self, ya: &[T], yb: &[T], p: &[T], r: &[T]) -> Result<Ends<T>> {
        let (n, k) = (self.n, self.k);
        if let Some(jac) = &mut self.bvp.bc_jac {
            let list = |x: &[T]| store(x.to_vec(), &[x.len()]);
            let (da, db, dp) = jac(&list(ya)?, &list(yb)?, &list(p)?)?;
            return Ok(Ends {
                ya: checked(&da, &[n + k, n], "bc_jac")?,
                yb: checked(&db, &[n + k, n], "bc_jac")?,
                p: match dp {
                    Some(dp) => checked(&dp, &[n + k, k], "bc_jac")?,
                    None => Vec::new(),
                },
            });
        }
        let mut at = [ya.to_vec(), yb.to_vec(), p.to_vec()];
        let mut found = Vec::with_capacity(3);
        for which in 0..3 {
            let width = at[which].len();
            let mut d = vec![T::zero(); (n + k) * width];
            for j in 0..width {
                let old = at[which][j];
                let (new, h) = step(old);
                at[which][j] = new;
                let new = self.bc(&at[0], &at[1], &at[2])?;
                for (i, (&new, &r)) in new.iter().zip(r).enumerate() {
                    d[i * width + j] = (new - r).over(h);
                }
                at[which][j] = old;
            }
            found.push(d);
        }
        let [ya, yb, p] = found.try_into().expect("three of them");
        Ok(Ends { ya, yb, p })
    }

    /// The residuals in the middles of the intervals, and what they are from.
    fn collocate(&mut self, x: &[f64], h: &[f64], y: &[T], p: &[T]) -> Result<Collocation<T>> {
        let (n, m) = (self.n, x.len());
        let f = self.fun(x, y, p)?;
        let middle: Vec<f64> = x.iter().zip(h).map(|(x, h)| x + 0.5 * h).collect();
        let mut y_middle = Vec::with_capacity(n * (m - 1));
        for (y, f) in y.chunks_exact(m).zip(f.chunks_exact(m)) {
            for q in 0..m - 1 {
                y_middle.push(by(y[q + 1] + y[q], 0.5) - by(f[q + 1] - f[q], 0.125 * h[q]));
            }
        }
        let f_middle = self.fun(&middle, &y_middle, p)?;
        let mut residual = Vec::with_capacity(n * (m - 1));
        for i in 0..n {
            let (y, f) = (&y[i * m..][..m], &f[i * m..][..m]);
            for q in 0..m - 1 {
                let slopes = f[q] + f[q + 1] + by(f_middle[i * (m - 1) + q], 4.0);
                residual.push(y[q + 1] - y[q] - by(slopes, h[q] / 6.0));
            }
        }
        Ok(Collocation {
            middle,
            f,
            y_middle,
            f_middle,
            residual,
        })
    }

    /// The Jacobian of the residuals, interval after interval, and of the conditions. The unknowns
    /// are the `y` of each node, and `p`.
    fn matrix(
        &mut self,
        x: &[f64],
        h: &[f64],
        y: &[T],
        p: &[T],
        c: &Collocation<T>,
        bc: &[T],
    ) -> Result<Compressed> {
        let (n, k, m) = (self.n, self.k, x.len());
        let (dy, dp) = self.fun_jac(x, y, p, &c.f)?;
        let (dy_middle, dp_middle) = self.fun_jac(&c.middle, &c.y_middle, p, &c.f_middle)?;
        let ends = self.bc_jac(&column(y, m, 0), &column(y, m, m - 1), p, bc)?;

        let size = n * m + k;
        let width = 2 * n + k;
        let mut data = Vec::with_capacity(size * width);
        let mut indices: Vec<i64> = Vec::with_capacity(size * width);
        for (q, &h) in h[..m - 1].iter().enumerate() {
            let block = |a: &[T], m: usize, q: usize| column(a, m, q);
            let middle = block(&dy_middle, m - 1, q);
            let (left, right) = (block(&dy, m, q), block(&dy, m, q + 1));
            let (mut left_2, mut right_2) = (vec![T::zero(); n * n], vec![T::zero(); n * n]);
            add_product(&mut left_2, &middle, &left, n, n, n);
            add_product(&mut right_2, &middle, &right, n, n, n);
            let (sixth, twelfth) = (h / 6.0, h * h / 12.0);
            let mut of_p = vec![T::zero(); n * k];
            if k > 0 {
                let (left, right) = (block(&dp, m, q), block(&dp, m, q + 1));
                let change: Vec<T> = left.iter().zip(&right).map(|(&a, &b)| a - b).collect();
                add_product(&mut of_p, &middle, &change, n, n, k);
                let middle = block(&dp_middle, m - 1, q);
                for (i, r) in of_p.iter_mut().enumerate() {
                    let middle = middle[i] + by(*r, 0.125 * h);
                    *r = by(left[i] + right[i] + by(middle, 4.0), -sixth);
                }
            }
            for i in 0..n {
                let one = |j: usize| if i == j { T::one() } else { T::zero() };
                for j in 0..n {
                    let at = i * n + j;
                    let first = by(left[at] + by(middle[at], 2.0), sixth);
                    data.push(-one(j) - first - by(left_2[at], twelfth));
                }
                for j in 0..n {
                    let at = i * n + j;
                    let first = by(right[at] + by(middle[at], 2.0), sixth);
                    data.push(one(j) - first + by(right_2[at], twelfth));
                }
                data.extend_from_slice(&of_p[i * k..][..k]);
                indices.extend((q * n..(q + 2) * n).chain(m * n..size).map(|j| j as i64));
            }
        }
        for i in 0..n + k {
            data.extend_from_slice(&ends.ya[i * n..][..n]);
            data.extend_from_slice(&ends.yb[i * n..][..n]);
            data.extend_from_slice(&ends.p[i * k..][..k]);
            indices.extend((0..n).chain((m - 1) * n..size).map(|j| j as i64));
        }
        let count = data.len();
        let ptr = (0..=size).map(|i| (i * width) as i64).collect();
        Compressed::new(
            size,
            size,
            &Array::from_vec(ptr, &[size + 1])?,
            &Array::from_vec(indices, &[count])?,
            &store(data, &[count])?,
        )
    }

    /// Newton's method with a line search, where the length of the step counts. Whether the
    /// matrix was singular.
    #[allow(clippy::too_many_arguments)]
    fn newton(
        &mut self,
        x: &[f64],
        h: &[f64],
        y: &mut Vec<T>,
        p: &mut Vec<T>,
        keep: Option<&Rows<T>>,
        tol: f64,
        bc_tol: f64,
    ) -> Result<bool> {
        let (n, m) = (self.n, x.len());
        let ends = |y: &[T]| (column(y, m, 0), column(y, m, m - 1));
        // The residuals, interval after interval.
        let right = |c: &Collocation<T>, bc: &[T]| -> Result<Array> {
            let mut r = Vec::with_capacity(n * m + bc.len());
            for q in 0..m - 1 {
                r.extend(c.residual.iter().skip(q).step_by(m - 1));
            }
            r.extend_from_slice(bc);
            let size = r.len();
            store(r, &[size])
        };
        let square = |x: &[T]| {
            x.iter()
                .map(|x| x.re().powi(2) + x.im().powi(2))
                .sum::<f64>()
        };

        let mut c = self.collocate(x, h, y, p)?;
        let (ya, yb) = ends(y);
        let mut bc = self.bc(&ya, &yb, p)?;
        let mut jacobians = 0;
        let mut factors: Option<SparseLu> = None;
        let (mut direction, mut cost) = (Vec::new(), 0.0);
        for _ in 0..8 {
            if factors.is_none() {
                let matrix = self.matrix(x, h, y, p, &c, &bc)?;
                jacobians += 1;
                let new = match SparseLu::new(&matrix, &LuOptions::default()) {
                    Ok(new) => new,
                    Err(Error::Runtime(_)) => return Ok(true),
                    Err(e) => return Err(e),
                };
                let r = new.solve(&right(&c, &bc)?, Trans::No)?;
                direction = load::<T>(&r, r.shape())?;
                cost = square(&direction);
                if !cost.is_finite() {
                    return Ok(true);
                }
                factors = Some(new);
            }
            let lu = factors.as_ref().expect("made above");
            let mut alpha = 1.0;
            for trial in 0..=4 {
                let mut y_new = y.clone();
                for i in 0..n {
                    for q in 0..m {
                        y_new[i * m + q] -= by(direction[q * n + i], alpha);
                    }
                }
                if let Some(keep) = keep {
                    let mut first = vec![T::zero(); n];
                    add_product(&mut first, keep, &column(&y_new, m, 0), n, n, 1);
                    for (i, x) in first.into_iter().enumerate() {
                        y_new[i * m] = x;
                    }
                }
                let of_p = p.iter().zip(&direction[n * m..]);
                let p_new: Vec<T> = of_p.map(|(&p, &d)| p - by(d, alpha)).collect();
                c = self.collocate(x, h, &y_new, &p_new)?;
                let (ya, yb) = ends(&y_new);
                bc = self.bc(&ya, &yb, &p_new)?;
                let r = lu.solve(&right(&c, &bc)?, Trans::No)?;
                let next = load::<T>(&r, r.shape())?;
                let next_cost = square(&next);
                let good = next_cost < (1.0 - 0.4 * alpha) * cost;
                if good || trial == 4 {
                    (*y, *p) = (y_new, p_new);
                    (direction, cost) = (next, next_cost);
                    break;
                }
                alpha *= 0.5;
            }
            if jacobians == 4 {
                break;
            }
            let small = c
                .residual
                .iter()
                .zip(&c.f_middle)
                .enumerate()
                .all(|(i, (r, f))| {
                    r.modulus() < h[i % (m - 1)] * (0.1 / 3.0) * tol * (1.0 + f.modulus())
                });
            if small && bc.iter().all(|r| r.modulus() < bc_tol) {
                break;
            }
            if alpha != 1.0 {
                factors = None;
            }
        }
        Ok(false)
    }
}

/// What [`Wrapped::collocate`] finds, by rows.
struct Collocation<T> {
    middle: Vec<f64>,
    f: Vec<T>,
    y_middle: Vec<T>,
    f_middle: Vec<T>,
    residual: Vec<T>,
}

/// The cubic spline through `y` with the slopes `f`, of `n` functions.
fn spline<T: Field>(x: &[f64], h: &[f64], y: &[T], f: &[T], n: usize) -> Result<PPoly> {
    let m = x.len();
    let mut c = vec![T::zero(); 4 * (m - 1) * n];
    for i in 0..n {
        let (y, f) = (&y[i * m..][..m], &f[i * m..][..m]);
        for q in 0..m - 1 {
            let over = 1.0 / h[q];
            let slope = by(y[q + 1] - y[q], over);
            let t = by(f[q] + f[q + 1] - by(slope, 2.0), over);
            let powers = [by(t, over), by(slope - f[q], over) - t, f[q], y[q]];
            for (power, x) in powers.into_iter().enumerate() {
                c[(power * (m - 1) + q) * n + i] = x;
            }
        }
    }
    PPoly::new(
        store(c, &[4, m - 1, n])?,
        store(x.to_vec(), &[m])?,
        Basis::Power,
    )
}

/// `scipy.integrate.solve_bvp`: solves a [`Bvp`] from a guess of `y` at the nodes `x`, `(n, m)`,
/// and of the parameters `p`. The solution is a cubic spline that meets the equations at the
/// nodes and in the middles between them; nodes are added where it does not meet them elsewhere.
/// `watch` is told of each iteration.
///
/// ```
/// use sciers::Array;
/// use sciers::integrate::{Bvp, BvpOptions, BvpStatus, solve_bvp};
///
/// // y'' = -y with y(0) = 0 and y(pi / 2) = 1, whose solution is sin(x).
/// let mut fun = |_: &Array, y: &Array, _: &Array| {
///     let y = y.to_vec::<f64>().unwrap();
///     let (y, slope) = y.split_at(y.len() / 2);
///     let f = slope.iter().copied().chain(y.iter().map(|y| -y)).collect();
///     Array::from_vec(f, &[2, y.len()])
/// };
/// let mut bc = |a: &Array, b: &Array, _: &Array| {
///     let (a, b) = (a.to_vec::<f64>().unwrap(), b.to_vec::<f64>().unwrap());
///     Array::from_vec(vec![a[0], b[0] - 1.0], &[2])
/// };
/// let problem = Bvp { fun: &mut fun, bc: &mut bc, fun_jac: None, bc_jac: None, singular: None };
/// let x = Array::from_vec(vec![0.0, 0.8, std::f64::consts::FRAC_PI_2], &[3])?;
/// let y = Array::from_vec(vec![0.0; 6], &[2, 3])?;
/// let p = Array::from_vec(Vec::<f64>::new(), &[0])?;
/// let options = BvpOptions { tol: 1e-6, ..Default::default() };
/// let r = solve_bvp(problem, &x, &y, &p, &options, None)?;
/// assert_eq!(r.status, BvpStatus::Converged);
/// assert!((r.yp.to_vec::<f64>().unwrap()[0] - 1.0).abs() < 1e-6);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn solve_bvp(
    mut problem: Bvp<'_>,
    x: &Array,
    y: &Array,
    p: &Array,
    options: &BvpOptions,
    watch: Option<&mut dyn FnMut(&BvpIteration)>,
) -> Result<BvpResult> {
    match y.dtype().is_complex() {
        true => solve::<c64>(&mut problem, x, y, p, options, watch),
        false => solve::<f64>(&mut problem, x, y, p, options, watch),
    }
}

fn solve<T: Field>(
    problem: &mut Bvp<'_>,
    x: &Array,
    y: &Array,
    p: &Array,
    options: &BvpOptions,
    mut watch: Option<&mut dyn FnMut(&BvpIteration)>,
) -> Result<BvpResult> {
    if x.ndim() != 1 {
        return Err(value("`x` must be 1 dimensional."));
    }
    let mut x: Vec<f64> = load(x, x.shape())?;
    let lengths = |x: &[f64]| x.windows(2).map(|w| w[1] - w[0]).collect::<Vec<f64>>();
    let mut h = lengths(&x);
    if !h.iter().all(|&h| h > 0.0 && h.is_finite()) {
        return Err(value("`x` must be strictly increasing."));
    }
    let &[n, m] = y.shape() else {
        return Err(value("`y` must be 2 dimensional."));
    };
    if m != x.len() {
        return Err(value(format!(
            "`y` is expected to have {} columns, but actually has {m}.",
            x.len()
        )));
    }
    if m < 2 {
        return Err(value("`x` must have two nodes at least."));
    }
    if n == 0 {
        return Err(value("`y` must have one row at least."));
    }
    if p.ndim() != 1 {
        return Err(value("`p` must be 1 dimensional."));
    }
    let mut y: Vec<T> = load(y, y.shape())?;
    let mut p: Vec<T> = load(p, p.shape())?;
    let k = p.len();
    let tol = options.tol;
    let bc_tol = options.bc_tol.unwrap_or(tol);

    // What of y(a) the singular term allows.
    let mut keep = None;
    let mut singular = None;
    if let Some(s) = problem.singular {
        if s.shape() != [n, n] {
            return Err(value(format!(
                "`S` is expected to have shape {}, but actually has {}",
                tuple(&[n, n]),
                tuple(s.shape())
            )));
        }
        let s: Vec<T> = load(s, &[n, n])?;
        let inverse = |a: Vec<T>| -> Result<Vec<T>> {
            load(&linalg::pinv(&store(a, &[n, n])?, None, None)?.0, &[n, n])
        };
        let one = |i: usize| {
            if i.is_multiple_of(n + 1) {
                T::one()
            } else {
                T::zero()
            }
        };
        let mut projection = vec![T::zero(); n * n];
        add_product(&mut projection, &inverse(s.clone())?, &s, n, n, n);
        for (i, x) in projection.iter_mut().enumerate() {
            *x = one(i) - *x;
        }
        let mut first = vec![T::zero(); n];
        add_product(&mut first, &projection, &column(&y, m, 0), n, n, 1);
        for (i, x) in first.into_iter().enumerate() {
            y[i * m] = x;
        }
        let rest = s.iter().enumerate().map(|(i, &s)| one(i) - s).collect();
        singular = Some((s, inverse(rest)?));
        keep = Some(projection);
    }
    let mut wrapped = Wrapped {
        bvp: problem,
        n,
        k,
        a: x[0],
        singular,
    };

    let largest = |x: &[f64]| {
        x.iter()
            .fold(0.0, |a: f64, &b| if b > a || b.is_nan() { b } else { a })
    };
    for iteration in 1.. {
        let m = x.len();
        let failed = wrapped.newton(&x, &h, &mut y, &mut p, keep.as_ref(), tol, bc_tol)?;
        let c = wrapped.collocate(&x, &h, &y, &p)?;
        let bc = wrapped.bc(&column(&y, m, 0), &column(&y, m, m - 1), &p)?;
        let bc: Vec<f64> = bc.iter().map(|r| r.modulus()).collect();
        let sol = spline(&x, &h, &y, &c.f, n)?;
        let residuals = residuals(&mut wrapped, &sol, &c, &h, &p)?;

        let mut new = x.clone();
        for (q, &r) in residuals.iter().enumerate() {
            let (a, b) = (x[q], x[q + 1]);
            if r >= 100.0 * tol {
                new.extend([(2.0 * a + b) / 3.0, (a + 2.0 * b) / 3.0]);
            } else if r > tol {
                new.push(0.5 * (a + b));
            }
        }
        let last = BvpIteration {
            iteration,
            residual: largest(&residuals),
            bc_residual: largest(&bc),
            nodes: m,
            added: new.len() - m,
        };
        let finite = last.residual.is_finite() && last.bc_residual.is_finite();
        let status = if failed || !finite {
            Some(BvpStatus::Singular)
        } else if new.len() > options.max_nodes {
            Some(BvpStatus::TooManyNodes)
        } else if last.added == 0 && last.bc_residual <= bc_tol {
            Some(BvpStatus::Converged)
        } else if last.added == 0 && iteration >= 10 {
            Some(BvpStatus::BoundaryResidual)
        } else {
            None
        };
        if !failed
            && finite
            && let Some(watch) = &mut watch
        {
            watch(&last);
        }
        if let Some(status) = status {
            return Ok(BvpResult {
                x: store(x, &[m])?,
                y: store(y, &[n, m])?,
                yp: store(c.f, &[n, m])?,
                p: store(p, &[k])?,
                sol,
                residuals: store(residuals, &[m - 1])?,
                last,
                status,
            });
        }
        if last.added > 0 {
            new.sort_by(f64::total_cmp);
            h = lengths(&new);
            if h.contains(&0.0) {
                return Err(value("the nodes get closer than numbers can be."));
            }
            y = at(&sol, &new, 0, n)?;
            x = new;
        }
    }
    unreachable!("the nodes and the iterations are bounded")
}

/// The spline or a derivative at each point, in columns.
fn at<T: Field>(sol: &PPoly, x: &[f64], nu: usize, n: usize) -> Result<Vec<T>> {
    let r = sol.evaluate(&store(x.to_vec(), &[x.len()])?, nu, Extrapolate::Yes)?;
    load(&r.t(), &[n, x.len()])
}

/// The root mean square of the residual in each interval, relative to the function, by the rule of
/// Lobatto with 5 points. It is 0 at the nodes.
fn residuals<T: Field>(
    wrapped: &mut Wrapped<'_, '_, T>,
    sol: &PPoly,
    c: &Collocation<T>,
    h: &[f64],
    p: &[T],
) -> Result<Vec<f64>> {
    let (n, m) = (wrapped.n, h.len());
    let mut sums = vec![0.0; m];
    let mut add = |r: T, f: T, q: usize, weight: f64| {
        sums[q] += weight * (r.modulus() / (1.0 + f.modulus())).powi(2);
    };
    for (i, (&r, &f)) in c.residual.iter().zip(&c.f_middle).enumerate() {
        add(by(r, 1.5 / h[i % m]), f, i % m, 32.0 / 45.0);
    }
    for side in [1.0, -1.0] {
        let shift = side * 0.5 * (3.0_f64 / 7.0).sqrt();
        let x: Vec<f64> = c.middle.iter().zip(h).map(|(x, h)| x + shift * h).collect();
        let (y, slope) = (at::<T>(sol, &x, 0, n)?, at::<T>(sol, &x, 1, n)?);
        let f = wrapped.fun(&x, &y, p)?;
        for (i, (&slope, &f)) in slope.iter().zip(&f).enumerate() {
            add(slope - f, f, i % m, 49.0 / 90.0);
        }
    }
    Ok(sums.into_iter().map(|s| (0.5 * s).sqrt()).collect())
}
