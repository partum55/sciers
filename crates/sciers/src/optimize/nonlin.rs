//! Roots of large systems of equations: the inexact Newton methods of `scipy.optimize`, with a
//! Broyden-like or Krylov approximation of the Jacobian.

use faer::Mat;
use faer::linalg::solvers::Solve;
use numers::{Array, DType, Error, Result, promote_types};

use super::VectorFn;
use super::linesearch::{Search, Task};
use super::vector::value;
use crate::field::{Field, load, store};
use crate::sparse::linalg::{
    GmresOptions, IterOptions, LgmresOptions, LinearOperator, MinresOptions, bicgstab, cgs, gmres,
    lgmres, minres, tfqmr,
};

/// An approximation of the Jacobian of a function `f`, that is kept up to date as `x` moves.
/// Vectors have one axis.
pub trait Jacobian {
    /// Begins at `x`, where the function has the value `f`.
    fn setup(&mut self, x: &Array, f: &Array, fun: VectorFn<'_>) -> Result<()>;
    /// Moves to `x`, where the function has the value `f`.
    fn update(&mut self, x: &Array, f: &Array, fun: VectorFn<'_>) -> Result<()>;
    /// About `J^-1 v`, to the tolerance `tol` where it is found by iteration.
    fn solve(&mut self, v: &Array, tol: f64, fun: VectorFn<'_>) -> Result<Array>;
}

/// `conj(x) . y`
fn dot<T: Field>(x: &[T], y: &[T]) -> T {
    x.iter()
        .zip(y)
        .fold(T::zero(), |s, (&a, &b)| s + a.conj() * b)
}

fn norm<T: Field>(x: &[T]) -> f64 {
    // Scaled, so that neither tiny nor huge entries are lost in the squares.
    let big = max_abs(x);
    if big == 0.0 || !big.is_finite() {
        return big;
    }
    let sum: f64 = x.iter().map(|v| (v.modulus() / big).powi(2)).sum();
    big * sum.sqrt()
}

/// The greatest modulus; NaN if there is one.
fn max_abs<T: Field>(x: &[T]) -> f64 {
    x.iter().fold(0.0, |m, v| {
        let a = v.modulus();
        if a > m || a.is_nan() { a } else { m }
    })
}

fn real<T: Field>(x: f64) -> T {
    T::parts(x, 0.0)
}

fn add<T: Field>(x: &[T], a: T, y: &[T]) -> Vec<T> {
    x.iter().zip(y).map(|(&x, &y)| x + a * y).collect()
}

fn finite<T: Field>(x: &[T]) -> bool {
    x.iter().all(|v| v.modulus().is_finite())
}

fn flat<T: Field>(x: &Array) -> Result<Vec<T>> {
    if x.dtype().is_complex() && T::parts(0.0, 1.0).im() == 0.0 {
        return Err(Error::Type(
            "complex values where the Jacobian was set up for real ones".into(),
        ));
    }
    load(&x.ravel(numers::Order::C)?, &[x.len()])
}

/// The solution of the square system with the columns `a`, or `None` if it has a zero pivot.
fn solve_dense<T: Field>(a: &Mat<T>, b: &[T]) -> Option<Vec<T>> {
    let n = b.len();
    let lu = a.partial_piv_lu();
    let u = lu.U();
    if (0..n).any(|i| u[(i, i)].modulus() == 0.0) {
        return None;
    }
    let mut x = Mat::from_fn(n, 1, |i, _| b[i]);
    lu.solve_in_place(x.as_mut());
    Some((0..n).map(|i| x[(i, 0)]).collect())
}

/// How [`Broyden`] drops vectors once it has `max_rank` of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reduction {
    /// All of them.
    #[default]
    Restart,
    /// The oldest.
    Simple,
    /// All but the largest singular values, of which `to_retain` stay (`max_rank - 3` by default).
    Svd {
        /// How many to keep.
        to_retain: Option<usize>,
    },
}

/// The kind of approximation of a [`Broyden`] Jacobian, with its parameters. Without `alpha`, the
/// first approximation `-1 / alpha` is scaled to the start.
#[derive(Clone, Copy, Debug)]
pub enum Mixing {
    /// Broyden's first ("good") method.
    First {
        /// The first approximation.
        alpha: Option<f64>,
        /// How to keep the rank low.
        reduction: Reduction,
        /// The most vectors.
        max_rank: Option<usize>,
    },
    /// Broyden's second ("bad") method.
    Second {
        /// The first approximation.
        alpha: Option<f64>,
        /// How to keep the rank low.
        reduction: Reduction,
        /// The most vectors.
        max_rank: Option<usize>,
    },
    /// Anderson mixing of the last `m` vectors.
    Anderson {
        /// The first approximation.
        alpha: Option<f64>,
        /// Regularization.
        w0: f64,
        /// Vectors kept.
        m: usize,
    },
    /// Only the diagonal of Broyden's matrix.
    Diagonal {
        /// The first approximation.
        alpha: Option<f64>,
    },
    /// The constant `-1 / alpha`.
    Linear {
        /// The approximation.
        alpha: Option<f64>,
    },
    /// A diagonal that is tuned at each step, between `alpha` and `alpha_max`.
    Exciting {
        /// The first approximation.
        alpha: Option<f64>,
        /// The greatest entry.
        alpha_max: f64,
    },
}

/// `alpha I + sum c d^H`, or the dense matrix once it has full rank.
struct LowRank<T: Field> {
    alpha: f64,
    cs: Vec<Vec<T>>,
    ds: Vec<Vec<T>>,
    dense: Option<Mat<T>>,
}

fn product<T: Field>(a: &Mat<T>, v: &[T], adjoint: bool) -> Vec<T> {
    let n = v.len();
    (0..n)
        .map(|i| {
            (0..n).fold(T::zero(), |s, j| {
                let a = if adjoint { a[(j, i)].conj() } else { a[(i, j)] };
                s + a * v[j]
            })
        })
        .collect()
}

impl<T: Field> LowRank<T> {
    fn matvec(&self, v: &[T], adjoint: bool) -> Vec<T> {
        if let Some(a) = &self.dense {
            return product(a, v, adjoint);
        }
        let (cs, ds) = match adjoint {
            false => (&self.cs, &self.ds),
            true => (&self.ds, &self.cs),
        };
        let mut w: Vec<T> = v.iter().map(|&x| real::<T>(self.alpha) * x).collect();
        for (c, d) in cs.iter().zip(ds) {
            let a = dot(d, v);
            for (w, &c) in w.iter_mut().zip(c) {
                *w += a * c;
            }
        }
        w
    }

    /// `M^-1 v`, by the formula of Sherman, Morrison and Woodbury.
    fn solve(&self, v: &[T], adjoint: bool) -> Result<Vec<T>> {
        if let Some(a) = &self.dense {
            let a = if adjoint {
                a.adjoint().to_owned()
            } else {
                a.to_owned()
            };
            return solve_dense(&a, v).ok_or(Error::Singular);
        }
        let (cs, ds) = match adjoint {
            false => (&self.cs, &self.ds),
            true => (&self.ds, &self.cs),
        };
        let inverse = real::<T>(1.0 / self.alpha);
        let mut w: Vec<T> = v.iter().map(|&x| x * inverse).collect();
        if cs.is_empty() {
            return Ok(w);
        }
        let n = cs.len();
        let a = Mat::from_fn(n, n, |i, j| {
            let d = dot(&ds[i], &cs[j]);
            if i == j { d + real::<T>(self.alpha) } else { d }
        });
        let q: Vec<T> = ds.iter().map(|d| dot(d, v) * inverse).collect();
        let q = solve_dense(&a, &q).ok_or(Error::Singular)?;
        for (c, q) in cs.iter().zip(q) {
            for (w, &c) in w.iter_mut().zip(c) {
                *w += -q * c;
            }
        }
        Ok(w)
    }

    fn full(&self, n: usize) -> Mat<T> {
        if let Some(a) = &self.dense {
            return a.to_owned();
        }
        Mat::from_fn(n, n, |i, j| {
            let start = if i == j { real(self.alpha) } else { T::zero() };
            self.cs
                .iter()
                .zip(&self.ds)
                .fold(start, |s, (c, d)| s + c[i] * d[j].conj())
        })
    }

    fn append(&mut self, c: Vec<T>, d: Vec<T>) {
        let n = c.len();
        if let Some(a) = &mut self.dense {
            for j in 0..n {
                for i in 0..n {
                    a[(i, j)] += c[i] * d[j].conj();
                }
            }
            return;
        }
        self.cs.push(c);
        self.ds.push(d);
        if self.cs.len() > n {
            self.dense = Some(self.full(n));
            self.cs.clear();
            self.ds.clear();
        }
    }

    fn reduce(&mut self, how: Reduction, max_rank: Option<usize>, n: usize) -> Result<()> {
        let Some(max_rank) = max_rank else {
            return Ok(());
        };
        if self.dense.is_some() {
            return Ok(());
        }
        let rank = max_rank.saturating_sub(1);
        match how {
            Reduction::Restart => {
                if self.cs.len() > rank {
                    self.cs.clear();
                    self.ds.clear();
                }
            }
            Reduction::Simple => {
                let drop = self.cs.len().saturating_sub(rank);
                self.cs.drain(..drop);
                self.ds.drain(..drop);
            }
            Reduction::Svd { to_retain } => {
                let mut p = rank;
                let q = to_retain.unwrap_or_else(|| p.saturating_sub(2));
                if !self.cs.is_empty() {
                    p = p.min(n);
                }
                let q = q.min(p.saturating_sub(1));
                let m = self.cs.len();
                if m < p || m == 0 {
                    return Ok(());
                }
                let c = Mat::from_fn(n, m, |i, j| self.cs[j][i]);
                let d = Mat::from_fn(n, m, |i, j| self.ds[j][i]);
                let qr = d.qr();
                let (basis, r) = (qr.compute_thin_Q(), qr.thin_R().to_owned());
                let c = &c * r.adjoint();
                let svd = c.thin_svd().map_err(|_| Error::NoConvergence)?;
                let w = svd.V();
                let (c, d) = (&c * w, &basis * w);
                let q = q.min(w.ncols()).min(m);
                let columns = |a: &Mat<T>| {
                    (0..q)
                        .map(|j| (0..n).map(|i| a[(i, j)]).collect())
                        .collect()
                };
                self.cs = columns(&c);
                self.ds = columns(&d);
            }
        }
        Ok(())
    }
}

enum Matrix<T: Field> {
    Low(LowRank<T>),
    Anderson {
        dx: Vec<Vec<T>>,
        df: Vec<Vec<T>>,
        a: Mat<T>,
    },
    /// `J = -diag(d)`
    Diagonal(Vec<T>),
    Linear,
    /// `J^-1 = -diag(beta)`
    Exciting(Vec<T>),
}

struct State<T: Field> {
    alpha: f64,
    x: Vec<T>,
    f: Vec<T>,
    matrix: Matrix<T>,
}

impl<T: Field> State<T> {
    fn new(kind: Mixing, alpha: f64, x: Vec<T>, f: Vec<T>) -> Self {
        let n = f.len();
        let matrix = match kind {
            Mixing::First { .. } | Mixing::Second { .. } => Matrix::Low(LowRank {
                alpha: -alpha,
                cs: Vec::new(),
                ds: Vec::new(),
                dense: None,
            }),
            Mixing::Anderson { .. } => Matrix::Anderson {
                dx: Vec::new(),
                df: Vec::new(),
                a: Mat::zeros(0, 0),
            },
            Mixing::Diagonal { .. } => Matrix::Diagonal(vec![real(1.0 / alpha); n]),
            Mixing::Linear { .. } => Matrix::Linear,
            Mixing::Exciting { .. } => Matrix::Exciting(vec![real(alpha); n]),
        };
        State {
            alpha,
            x,
            f,
            matrix,
        }
    }

    fn update(&mut self, kind: Mixing, x: Vec<T>, f: Vec<T>) -> Result<()> {
        let dx = add(&x, real(-1.0), &self.x);
        let df = add(&f, real(-1.0), &self.f);
        let n = x.len();
        match &mut self.matrix {
            Matrix::Low(g) => {
                let (first, reduction, max_rank) = match kind {
                    Mixing::First {
                        reduction,
                        max_rank,
                        ..
                    } => (true, reduction, max_rank),
                    Mixing::Second {
                        reduction,
                        max_rank,
                        ..
                    } => (false, reduction, max_rank),
                    _ => unreachable!("a low-rank matrix is Broyden's"),
                };
                // Reduced first, so that the secant condition holds.
                g.reduce(reduction, max_rank, n)?;
                let c = add(&dx, real(-1.0), &g.matvec(&df, false));
                let d: Vec<T> = if first {
                    let v = g.matvec(&dx, true);
                    let s = dot(&df, &v);
                    v.into_iter().map(|v| v.over(s)).collect()
                } else {
                    let s = norm(&df);
                    df.iter().map(|&v| v.over(real(s)).over(real(s))).collect()
                };
                g.append(c, d);
            }
            Matrix::Anderson {
                dx: dxs,
                df: dfs,
                a,
            } => {
                let Mixing::Anderson { m, w0, .. } = kind else {
                    unreachable!("Anderson's matrix")
                };
                if m > 0 {
                    dxs.push(dx);
                    dfs.push(df);
                    while dxs.len() > m {
                        dxs.remove(0);
                        dfs.remove(0);
                    }
                    let n = dxs.len();
                    *a = Mat::from_fn(n, n, |i, j| match i.cmp(&j) {
                        std::cmp::Ordering::Less => dot(&dfs[i], &dfs[j]),
                        std::cmp::Ordering::Equal => {
                            dot(&dfs[i], &dfs[i]) * real::<T>(1.0 + w0 * w0)
                        }
                        std::cmp::Ordering::Greater => dot(&dfs[j], &dfs[i]).conj(),
                    });
                }
            }
            Matrix::Diagonal(d) => {
                let s = norm(&dx);
                for ((d, &dx), &df) in d.iter_mut().zip(&dx).zip(&df) {
                    let change = (df + *d * dx) * dx;
                    *d -= change.over(real(s)).over(real(s));
                }
            }
            Matrix::Linear => {}
            Matrix::Exciting(beta) => {
                let Mixing::Exciting { alpha_max, .. } = kind else {
                    unreachable!("a tuned diagonal")
                };
                for ((b, &new), &old) in beta.iter_mut().zip(&f).zip(&self.f) {
                    let s = new * old;
                    let same = Field::re(s) > 0.0 || (Field::re(s) == 0.0 && Field::im(s) > 0.0);
                    let next: T = if same {
                        *b + real::<T>(self.alpha)
                    } else {
                        real(self.alpha)
                    };
                    *b = if Field::re(next) < 0.0 {
                        T::zero()
                    } else if Field::re(next) > alpha_max {
                        real(alpha_max)
                    } else {
                        next
                    };
                }
            }
        }
        self.x = x;
        self.f = f;
        Ok(())
    }

    /// `J^-1 v`, or `J^-H v`.
    fn solve(&mut self, v: &[T], adjoint: bool) -> Result<Vec<T>> {
        let alpha = self.alpha;
        Ok(match &mut self.matrix {
            Matrix::Low(g) => {
                let r = g.matvec(v, adjoint);
                if adjoint || finite(&r) {
                    return Ok(r);
                }
                // Singular: the approximation begins again.
                *g = LowRank {
                    alpha: -alpha,
                    cs: Vec::new(),
                    ds: Vec::new(),
                    dense: None,
                };
                g.matvec(v, false)
            }
            Matrix::Anderson { dx, df, a } => {
                let mut out: Vec<T> = v.iter().map(|&v| v * real::<T>(-alpha)).collect();
                if dx.is_empty() {
                    return Ok(out);
                }
                let right: Vec<T> = df.iter().map(|d| dot(d, v)).collect();
                let Some(gamma) = solve_dense(a, &right) else {
                    dx.clear();
                    df.clear();
                    return Ok(out);
                };
                for ((dx, df), g) in dx.iter().zip(df.iter()).zip(gamma) {
                    for ((o, &dx), &df) in out.iter_mut().zip(dx).zip(df) {
                        *o += g * (dx + df * real::<T>(alpha));
                    }
                }
                out
            }
            Matrix::Diagonal(d) => v
                .iter()
                .zip(d.iter())
                .map(|(&v, &d)| -v.over(if adjoint { d.conj() } else { d }))
                .collect(),
            Matrix::Linear => v.iter().map(|&v| v * real::<T>(-alpha)).collect(),
            Matrix::Exciting(beta) => v
                .iter()
                .zip(beta.iter())
                .map(|(&v, &b)| -v * if adjoint { b.conj() } else { b })
                .collect(),
        })
    }

    /// `J v`, or `J^H v`.
    fn matvec(&self, kind: Mixing, v: &[T], adjoint: bool) -> Result<Vec<T>> {
        let alpha = self.alpha;
        Ok(match &self.matrix {
            Matrix::Low(g) => g.solve(v, adjoint)?,
            Matrix::Anderson { dx, df, .. } => {
                let mut out: Vec<T> = v.iter().map(|&v| v.over(real(-alpha))).collect();
                if dx.is_empty() {
                    return Ok(out);
                }
                let Mixing::Anderson { w0, .. } = kind else {
                    unreachable!("Anderson's matrix")
                };
                let n = dx.len();
                let right: Vec<T> = df.iter().map(|d| dot(d, v)).collect();
                let b = Mat::from_fn(n, n, |i, j| {
                    let b = dot(&df[i], &dx[j]);
                    if i == j && w0 != 0.0 {
                        b - dot(&df[i], &df[i]) * real::<T>(w0 * w0 * alpha)
                    } else {
                        b
                    }
                });
                let gamma = solve_dense(&b, &right).ok_or(Error::Singular)?;
                for ((dx, df), g) in dx.iter().zip(df).zip(gamma) {
                    for ((o, &dx), &df) in out.iter_mut().zip(dx).zip(df) {
                        *o += g * (df + dx.over(real(alpha)));
                    }
                }
                out
            }
            Matrix::Diagonal(d) => v
                .iter()
                .zip(d)
                .map(|(&v, &d)| -v * if adjoint { d.conj() } else { d })
                .collect(),
            Matrix::Linear => v.iter().map(|&v| v.over(real(-alpha))).collect(),
            Matrix::Exciting(beta) => v
                .iter()
                .zip(beta)
                .map(|(&v, &b)| -v.over(if adjoint { b.conj() } else { b }))
                .collect(),
        })
    }

    fn dense(&self) -> Result<Vec<T>> {
        let n = self.f.len();
        let diagonal = |d: &dyn Fn(usize) -> T| {
            let mut out = vec![T::zero(); n * n];
            for i in 0..n {
                out[i * n + i] = d(i);
            }
            out
        };
        Ok(match &self.matrix {
            Matrix::Low(g) => {
                let a = g.full(n);
                let mut inverse = vec![T::zero(); n * n];
                let mut unit = vec![T::zero(); n];
                for j in 0..n {
                    unit[j] = T::one();
                    let column = solve_dense(&a, &unit).ok_or(Error::Singular)?;
                    unit[j] = T::zero();
                    for (i, v) in column.into_iter().enumerate() {
                        inverse[i * n + j] = v;
                    }
                }
                inverse
            }
            Matrix::Anderson { .. } => {
                return Err(Error::NotImplemented("the dense matrix of Anderson mixing"));
            }
            Matrix::Diagonal(d) => diagonal(&|i| -d[i]),
            Matrix::Linear => diagonal(&|_| real(-1.0 / self.alpha)),
            Matrix::Exciting(beta) => diagonal(&|i| -T::one().over(beta[i])),
        })
    }
}

enum Numbers {
    Real(State<f64>),
    Complex(State<faer::c64>),
}

/// The Jacobians that are built from the steps taken, without derivatives.
pub struct Broyden {
    kind: Mixing,
    alpha: Option<f64>,
    state: Option<Numbers>,
}

/// Runs `$body` with `$s` as the state of either kind of numbers.
macro_rules! numbers {
    ($state:expr, $s:ident => $body:expr) => {
        match $state {
            Some(Numbers::Real($s)) => $body,
            Some(Numbers::Complex($s)) => $body,
            None => Err(value("the Jacobian is not set up")),
        }
    };
}

impl Broyden {
    /// An approximation of this kind, to be set up by [`Jacobian::setup`].
    pub fn new(kind: Mixing) -> Self {
        let alpha = match kind {
            Mixing::First { alpha, .. }
            | Mixing::Second { alpha, .. }
            | Mixing::Anderson { alpha, .. }
            | Mixing::Diagonal { alpha }
            | Mixing::Linear { alpha }
            | Mixing::Exciting { alpha, .. } => alpha,
        };
        Broyden {
            kind,
            alpha,
            state: None,
        }
    }

    /// `alpha`, which [`Jacobian::setup`] chooses if it was not given.
    pub fn alpha(&self) -> Option<f64> {
        self.alpha
    }

    fn begin(&mut self, x: &Array, f: &Array) -> Result<()> {
        let complex = x.dtype().is_complex() || f.dtype().is_complex();
        if x.len() != f.len() {
            return Err(value("Jacobian must be square"));
        }
        fn start<T: Field>(b: &mut Broyden, x: &Array, f: &Array) -> Result<State<T>> {
            let (x, f) = (load::<T>(x, &[x.len()])?, load::<T>(f, &[f.len()])?);
            let alpha = *b.alpha.get_or_insert_with(|| {
                let size = norm(&f);
                if size != 0.0 {
                    0.5 * norm(&x).max(1.0) / size
                } else {
                    1.0
                }
            });
            Ok(State::new(b.kind, alpha, x, f))
        }
        self.state = Some(if complex {
            Numbers::Complex(start(self, x, f)?)
        } else {
            Numbers::Real(start(self, x, f)?)
        });
        Ok(())
    }

    /// `J^-1 v`, or `J^-H v` if `adjoint`.
    pub fn inverse_product(&mut self, v: &Array, adjoint: bool) -> Result<Array> {
        numbers!(&mut self.state, s => {
            let v = flat(v)?;
            sized(&v, s.f.len())?;
            let out = s.solve(&v, adjoint)?;
            store(out, &[v.len()])
        })
    }

    /// `J v`, or `J^H v` if `adjoint`.
    pub fn product(&self, v: &Array, adjoint: bool) -> Result<Array> {
        let kind = self.kind;
        numbers!(&self.state, s => {
            let v = flat(v)?;
            sized(&v, s.f.len())?;
            store(s.matvec(kind, &v, adjoint)?, &[v.len()])
        })
    }

    /// The approximation of `J` as a matrix.
    pub fn to_dense(&self) -> Result<Array> {
        numbers!(&self.state, s => {
            let n = s.f.len();
            store(s.dense()?, &[n, n])
        })
    }
}

fn sized<T>(v: &[T], n: usize) -> Result<()> {
    match v.len() == n {
        true => Ok(()),
        false => Err(value(format!(
            "dimension mismatch: {} elements where {n} were expected",
            v.len()
        ))),
    }
}

impl Jacobian for Broyden {
    fn setup(&mut self, x: &Array, f: &Array, _: VectorFn<'_>) -> Result<()> {
        self.begin(x, f)
    }

    fn update(&mut self, x: &Array, f: &Array, _: VectorFn<'_>) -> Result<()> {
        let kind = self.kind;
        numbers!(&mut self.state, s => {
            let (x, f) = (flat(x)?, flat(f)?);
            sized(&x, s.x.len())?;
            sized(&f, s.f.len())?;
            s.update(kind, x, f)
        })
    }

    fn solve(&mut self, v: &Array, _: f64, _: VectorFn<'_>) -> Result<Array> {
        self.inverse_product(v, false)
    }
}

/// The method of the inner iterations of [`Krylov`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KrylovMethod {
    /// LGMRES, which keeps vectors from one Newton step to the next.
    #[default]
    Lgmres,
    /// GMRES.
    Gmres,
    /// BiCGSTAB.
    Bicgstab,
    /// CGS.
    Cgs,
    /// MINRES.
    Minres,
    /// TFQMR.
    Tfqmr,
}

/// The parameters of [`Krylov`].
#[derive(Clone, Copy, Debug)]
pub struct KrylovOptions {
    /// The step of the differences, as a part of `x`; the root of `eps` by default.
    pub rdiff: Option<f64>,
    /// The inner method.
    pub method: KrylovMethod,
    /// The most inner iterations of methods other than LGMRES.
    pub inner_maxiter: usize,
    /// The inner iterations of LGMRES.
    pub inner_m: usize,
    /// The vectors that LGMRES keeps.
    pub outer_k: usize,
    /// The relative tolerance of the inner iterations, in place of the one of the Newton step.
    pub rtol: Option<f64>,
    /// The absolute tolerance of the inner iterations.
    pub atol: f64,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        KrylovOptions {
            rdiff: None,
            method: KrylovMethod::default(),
            inner_maxiter: 20,
            inner_m: 30,
            outer_k: 10,
            rtol: None,
            atol: 0.0,
        }
    }
}

/// Newton steps by a Krylov method, with products of the Jacobian from differences.
#[derive(Default)]
pub struct Krylov {
    options: KrylovOptions,
    x: Option<Array>,
    f: Option<Array>,
    omega: f64,
    kept: Vec<(Array, Option<Array>)>,
}

/// `v -> J v` at `x`.
struct Differences<'a, 'f> {
    fun: std::cell::RefCell<VectorFn<'f>>,
    x: &'a Array,
    f: &'a Array,
    omega: f64,
}

fn difference<T: Field>(d: &Differences<'_, '_>, v: &Array) -> Result<Array> {
    let n = d.x.len();
    let v = load::<T>(v, &[v.len()])?;
    sized(&v, n)?;
    let size = norm(&v);
    if size == 0.0 {
        return store(vec![T::zero(); n], &[n]);
    }
    let scale = d.omega / size;
    let x = add(&load::<T>(d.x, &[n])?, real(scale), &v);
    let there = (d.fun.borrow_mut())(&store(x, &[n])?)?;
    let there = flat::<T>(&there)?;
    sized(&there, d.f.len())?;
    let here = load::<T>(d.f, &[n])?;
    let out: Vec<T> = there
        .iter()
        .zip(here)
        .map(|(&a, b)| (a - b).over(real(scale)))
        .collect();
    if !finite(&out) && finite(&v) {
        return Err(value("Function returned non-finite results"));
    }
    store(out, &[n])
}

impl LinearOperator for Differences<'_, '_> {
    fn shape(&self) -> (usize, usize) {
        (self.f.len(), self.x.len())
    }

    fn dtype(&self) -> DType {
        self.f.dtype()
    }

    fn matmul(&self, v: &Array) -> Result<Array> {
        match self.f.dtype().is_complex() || v.dtype().is_complex() {
            true => difference::<faer::c64>(self, v),
            false => difference::<f64>(self, v),
        }
    }
}

impl Krylov {
    /// Newton-Krylov with these parameters.
    pub fn new(options: KrylovOptions) -> Self {
        Krylov {
            options,
            ..Krylov::default()
        }
    }

    /// Begins at `x`, where the function has the value `f`.
    pub fn begin(&mut self, x: &Array, f: &Array) -> Result<()> {
        if x.len() != f.len() {
            return Err(value("Jacobian must be square"));
        }
        self.options.rdiff.get_or_insert(f64::EPSILON.sqrt());
        self.kept.clear();
        self.go(x, f)
    }

    /// Moves to `x`, where the function has the value `f`.
    pub fn go(&mut self, x: &Array, f: &Array) -> Result<()> {
        let complex = x.dtype().is_complex() || f.dtype().is_complex();
        let kind = if complex { DType::C128 } else { DType::F64 };
        let kind = promote_types(kind, x.dtype())?;
        let (x, f) = (x.astype(kind)?, f.astype(kind)?);
        let size = |a: &Array| -> Result<f64> {
            Ok(if complex {
                max_abs(&load::<faer::c64>(a, &[a.len()])?)
            } else {
                max_abs(&load::<f64>(a, &[a.len()])?)
            })
        };
        let rdiff = self.options.rdiff.unwrap_or_else(|| f64::EPSILON.sqrt());
        self.omega = rdiff * size(&x)?.max(1.0) / size(&f)?.max(1.0);
        (self.x, self.f) = (Some(x), Some(f));
        Ok(())
    }

    fn operator<'a, 'f>(&'a self, fun: VectorFn<'f>) -> Result<Differences<'a, 'f>> {
        match (&self.x, &self.f) {
            (Some(x), Some(f)) => Ok(Differences {
                fun: std::cell::RefCell::new(fun),
                x,
                f,
                omega: self.omega,
            }),
            _ => Err(value("the Jacobian is not set up")),
        }
    }

    /// `J v` by a difference.
    pub fn product(&self, v: &Array, fun: VectorFn<'_>) -> Result<Array> {
        self.operator(fun)?.matmul(v)
    }

    /// About `J^-1 v`, with the preconditioner `m`, an approximation of `J^-1`.
    pub fn solve_with(
        &mut self,
        v: &Array,
        tol: f64,
        fun: VectorFn<'_>,
        m: Option<&dyn LinearOperator>,
    ) -> Result<Array> {
        let o = self.options;
        let all_finite = match v.dtype().is_complex() {
            true => finite(&load::<faer::c64>(v, &[v.len()])?),
            false => finite(&load::<f64>(v, &[v.len()])?),
        };
        if !all_finite {
            return Err(value("array must not contain infs or NaNs"));
        }
        let mut kept = std::mem::take(&mut self.kept);
        let a = self.operator(fun)?;
        let mut options = IterOptions {
            rtol: o.rtol.unwrap_or(tol),
            atol: o.atol,
            maxiter: Some(o.inner_maxiter),
            preconditioner: m,
            ..IterOptions::default()
        };
        let found = match o.method {
            KrylovMethod::Lgmres => {
                options.maxiter = Some(1);
                let own = LgmresOptions {
                    inner_m: o.inner_m,
                    outer_k: o.outer_k,
                    outer_v: &mut kept,
                    store_outer_av: false,
                    prepend_outer_v: true,
                };
                lgmres(&a, v, options, own).map(|r| r.x)
            }
            KrylovMethod::Gmres => {
                options.maxiter = Some(1);
                let own = GmresOptions {
                    restart: Some(o.inner_maxiter),
                    ..GmresOptions::default()
                };
                gmres(&a, v, options, own).map(|r| r.x)
            }
            KrylovMethod::Bicgstab => bicgstab(&a, v, options).map(|r| r.x),
            KrylovMethod::Cgs => cgs(&a, v, options).map(|r| r.x),
            KrylovMethod::Tfqmr => tfqmr(&a, v, options).map(|r| r.x),
            KrylovMethod::Minres => {
                let own = MinresOptions {
                    shift: 0.0,
                    check: false,
                    monitor: None,
                };
                minres(&a, v, options, own).map(|r| r.x)
            }
        };
        self.kept = kept;
        found
    }
}

impl Jacobian for Krylov {
    fn setup(&mut self, x: &Array, f: &Array, _: VectorFn<'_>) -> Result<()> {
        self.begin(x, f)
    }

    fn update(&mut self, x: &Array, f: &Array, _: VectorFn<'_>) -> Result<()> {
        self.go(x, f)
    }

    fn solve(&mut self, v: &Array, tol: f64, fun: VectorFn<'_>) -> Result<Array> {
        self.solve_with(v, tol, fun, None)
    }
}

/// How a step of [`nonlin_solve`] is shortened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonlinSearch {
    /// The whole step is taken.
    Full,
    /// Backtracking until the norm falls enough.
    #[default]
    Armijo,
    /// A step that satisfies the Wolfe conditions.
    Wolfe,
}

/// Called after each step with the point, the function there and the part of the step taken.
pub type NonlinCallback<'a> = &'a mut dyn FnMut(&Array, &Array, f64) -> Result<()>;

/// A norm of a vector.
pub type NormFn<'a> = &'a mut dyn FnMut(&Array) -> Result<f64>;

/// When [`nonlin_solve`] stops: the norm of `f` below `f_tol` and `f_rtol` times that at the
/// start, and the norm of the step below `x_tol` and `x_rtol` times that of `x`.
#[derive(Default)]
pub struct NonlinOptions<'a> {
    /// Do exactly this many iterations, unless `f` is 0.
    pub iter: Option<usize>,
    /// The most iterations; `100 (n + 1)` by default.
    pub maxiter: Option<usize>,
    /// The cube root of `eps` by default.
    pub f_tol: Option<f64>,
    /// Infinity by default.
    pub f_rtol: Option<f64>,
    /// Infinity by default.
    pub x_tol: Option<f64>,
    /// Infinity by default.
    pub x_rtol: Option<f64>,
    /// The norm of the conditions; the greatest modulus by default.
    pub tol_norm: Option<NormFn<'a>>,
    /// The line search.
    pub line_search: NonlinSearch,
    /// Called after each step.
    pub callback: Option<NonlinCallback<'a>>,
}

/// How [`nonlin_solve`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonlinStatus {
    /// The conditions hold.
    Converged,
    /// The `iter` iterations asked for are done.
    Done,
    /// The most iterations are done, or nothing but NaN is left.
    MaxIterations,
}

/// What [`nonlin_solve`] found.
#[derive(Clone, Debug)]
pub struct NonlinSolution {
    /// The last point, with one axis.
    pub x: Array,
    /// The function there.
    pub fun: Array,
    /// Times the conditions were checked.
    pub nit: usize,
    /// How it ended.
    pub status: NonlinStatus,
}

/// Finds a root of `fun` by an inexact Newton method, from `x0`, as
/// `scipy.optimize`'s Broyden family and `newton_krylov` do.
///
/// `fun` takes and gives vectors of one length, real or complex.
pub fn nonlin_solve(
    fun: VectorFn<'_>,
    x0: &Array,
    jacobian: &mut dyn Jacobian,
    options: NonlinOptions<'_>,
) -> Result<NonlinSolution> {
    let x = x0.ravel(numers::Order::C)?;
    let f = fun(&x)?;
    let kind = promote_types(x.dtype(), f.dtype())?;
    match kind.is_complex() {
        true => solve_in::<faer::c64>(fun, &x, f, jacobian, options),
        false => solve_in::<f64>(fun, &x, f, jacobian, options),
    }
}

fn solve_in<T: Field>(
    fun: VectorFn<'_>,
    x0: &Array,
    f0: Array,
    jacobian: &mut dyn Jacobian,
    mut o: NonlinOptions<'_>,
) -> Result<NonlinSolution> {
    let n = x0.len();
    let mut x = load::<T>(x0, &[n])?;
    let mut f = flat::<T>(&f0.ravel(numers::Order::C)?)?;
    let mut size = norm(&f);
    let mut dx: Vec<T> = vec![real(f64::INFINITY); n];
    jacobian.setup(
        &store(x.clone(), &[n])?,
        &store(f.clone(), &[f.len()])?,
        fun,
    )?;
    let most = o
        .maxiter
        .unwrap_or_else(|| o.iter.map_or(100 * (n + 1), |i| i.saturating_add(1)));
    let f_tol = o.f_tol.unwrap_or_else(|| f64::EPSILON.cbrt());
    let [f_rtol, x_tol, x_rtol] = [o.f_rtol, o.x_tol, o.x_rtol].map(|t| t.unwrap_or(f64::INFINITY));
    let (mut start, mut nit) = (None, 0);
    let (gamma, eta_max, threshold, mut eta) = (0.9_f64, 0.9999_f64, 0.1, 1e-3_f64);
    let mut status = NonlinStatus::MaxIterations;
    for _ in 0..most {
        nit += 1;
        let mut measure = |v: &[T]| -> Result<f64> {
            match &mut o.tol_norm {
                Some(norm) => norm(&store(v.to_vec(), &[v.len()])?),
                None => Ok(max_abs(v)),
            }
        };
        let (f_size, x_size, dx_size) = (measure(&f)?, measure(&x)?, measure(&dx)?);
        let first = *start.get_or_insert(f_size);
        if f_size == 0.0 {
            status = NonlinStatus::Converged;
            break;
        }
        if let Some(iter) = o.iter {
            if nit > iter {
                status = NonlinStatus::Done;
                break;
            }
        } else if f_size <= f_tol
            && f_size / f_rtol <= first
            && dx_size <= x_tol
            && dx_size / x_rtol <= x_size
        {
            status = NonlinStatus::Converged;
            break;
        }
        // No step can come back from here.
        if x.iter().any(|v| v.modulus().is_nan()) && f.iter().any(|v| v.modulus().is_nan()) {
            break;
        }
        let tol = eta.min(eta * size);
        let step = jacobian.solve(&store(f.clone(), &[f.len()])?, tol, fun)?;
        let step = flat::<T>(&step.ravel(numers::Order::C)?)?;
        sized(&step, n)?;
        dx = step.into_iter().map(|v| -v).collect();
        if norm(&dx) == 0.0 {
            return Err(value(
                "Jacobian inversion yielded zero vector. This indicates a bug in the Jacobian \
                 approximation.",
            ));
        }
        let mut at = |x: &[T]| -> Result<Vec<T>> {
            let y = fun(&store(x.to_vec(), &[n])?)?;
            let y = flat::<T>(&y.ravel(numers::Order::C)?)?;
            sized(&y, n)?;
            Ok(y)
        };
        let (s, next, value_there) = match o.line_search {
            NonlinSearch::Full => {
                let next = add(&x, T::one(), &dx);
                let there = at(&next)?;
                (1.0, next, there)
            }
            how => line_search(&mut at, &x, &f, &dx, how)?,
        };
        (x, f) = (next, value_there);
        let next_size = norm(&f);
        let (x_now, f_now) = (store(x.clone(), &[n])?, store(f.clone(), &[n])?);
        jacobian.update(&x_now, &f_now, fun)?;
        if let Some(callback) = &mut o.callback {
            callback(&x_now, &f_now, s)?;
        }
        // The tolerance of the next inner iterations (Eisenstat and Walker).
        let eta_a = gamma * (next_size / size).powi(2);
        eta = if gamma * eta * eta < threshold {
            eta_max.min(eta_a)
        } else {
            eta_max.min(eta_a.max(gamma * eta * eta))
        };
        size = next_size;
    }
    Ok(NonlinSolution {
        x: store(x, &[n])?,
        fun: store(f, &[n])?,
        nit,
        status,
    })
}

type Found<T> = (f64, Vec<T>, Vec<T>);

/// `_nonlin_line_search`: `(step, x, f)` along `dx`, for the square of the norm of `f`.
fn line_search<T: Field>(
    at: &mut dyn FnMut(&[T]) -> Result<Vec<T>>,
    x: &[T],
    f: &[T],
    dx: &[T],
    how: NonlinSearch,
) -> Result<Found<T>> {
    const LEAST: f64 = 1e-2;
    let start = norm(f).powi(2);
    let length = norm(x) / norm(dx);
    // The last step looked at, its value and the function there.
    let mut last = (0.0, start, f.to_vec());
    let mut phi = |s: f64, keep: bool| -> Result<f64> {
        if s == last.0 {
            return Ok(last.1);
        }
        let v = at(&add(x, real(s), dx))?;
        let p = if finite(&v) {
            norm(&v).powi(2)
        } else {
            f64::INFINITY
        };
        if keep {
            last = (s, p, v);
        }
        Ok(p)
    };
    let step = match how {
        NonlinSearch::Wolfe => {
            let slope = |phi: &mut dyn FnMut(f64, bool) -> Result<f64>, s: f64| {
                let ds = (s.abs() + length + 1.0) * 1e-8;
                Ok::<f64, Error>((phi(s + ds, false)? - phi(s, true)?) / ds)
            };
            let first = slope(&mut phi, 0.0)?;
            let (mut search, mut task) =
                Search::new([1e-4, 0.9, LEAST], [LEAST, 50.0], 1.0, start, first);
            let mut s = 1.0;
            let mut found = None;
            for _ in 0..100 {
                match task {
                    Task::Evaluate => {}
                    Task::Converged => {
                        found = Some(s);
                        break;
                    }
                    Task::Warning | Task::Error => break,
                }
                let value = phi(s, true)?;
                let g = slope(&mut phi, s)?;
                (s, task) = search.next(s, value, g);
                if !s.is_finite() {
                    break;
                }
            }
            found
        }
        _ => armijo(&mut phi, start, LEAST)?,
    };
    // Without a step that will do, the whole one is taken.
    let s = step.unwrap_or(1.0);
    let next = add(x, real(s), dx);
    let there = if s == last.0 { last.2 } else { at(&next)? };
    Ok((s, next, there))
}

/// Backtracking by interpolation, with the slope `-phi(0)`.
fn armijo(
    phi: &mut dyn FnMut(f64, bool) -> Result<f64>,
    start: f64,
    least: f64,
) -> Result<Option<f64>> {
    let (c1, slope) = (1e-4, -start);
    let enough = |s: f64, p: f64| p <= start + c1 * s * slope;
    let mut a0 = 1.0;
    let mut p0 = phi(a0, true)?;
    if enough(a0, p0) {
        return Ok(Some(a0));
    }
    let mut a1 = -slope * a0 * a0 / 2.0 / (p0 - start - slope * a0);
    let mut p1 = phi(a1, true)?;
    if enough(a1, p1) {
        return Ok(Some(a1));
    }
    while a1 > least {
        let factor = a0 * a0 * a1 * a1 * (a1 - a0);
        let (u, v) = (p1 - start - slope * a1, p0 - start - slope * a0);
        let a = (a0 * a0 * u - a1 * a1 * v) / factor;
        let b = (-a0 * a0 * a0 * u + a1 * a1 * a1 * v) / factor;
        let mut a2 = (-b + (b * b - 3.0 * a * slope).abs().sqrt()) / (3.0 * a);
        let p2 = phi(a2, true)?;
        if enough(a2, p2) {
            return Ok(Some(a2));
        }
        if (a1 - a2) > a1 / 2.0 || (1.0 - a2 / a1) < 0.96 {
            a2 = a1 / 2.0;
        }
        (a0, a1, p0, p1) = (a1, a2, p1, p2);
    }
    Ok(None)
}
