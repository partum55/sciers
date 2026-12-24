//! Linear systems in state space: conversions, discretization and simulation.

use faer::c64;
use numers::poly::poly;
use numers::{Array, DType, Result};

use super::{Tf, Zpk, complex, narrow, normalize, size, tf2zpk, value, zpk2tf};
use crate::field::{Field, load, store, with_field, work_dtype};
use crate::linalg::{expm, solve};

/// A system `x' = a x + b u`, `y = c x + d u` of `n` states, `p` inputs and `q` outputs, or with
/// `x[k + 1]` on the left if it is discrete.
#[derive(Clone, Debug)]
pub struct StateSpace {
    /// `(n, n)`.
    pub a: Array,
    /// `(n, p)`.
    pub b: Array,
    /// `(q, n)`.
    pub c: Array,
    /// `(q, p)`.
    pub d: Array,
}

/// A dense complex matrix, row by row, for putting matrices together.
#[derive(Clone)]
pub(super) struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<c64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let data = vec![c64::new(0.0, 0.0); rows * cols];
        Self { rows, cols, data }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = c64::new(1.0, 0.0);
        }
        m
    }

    /// The elements of a 2-D `a`.
    pub fn new(a: &Array) -> Result<Self> {
        let [rows, cols] = *a.shape() else {
            return Err(value("expected a matrix".into()));
        };
        let data = complex(a)?;
        Ok(Self { rows, cols, data })
    }

    pub fn at(&self, i: usize, j: usize) -> c64 {
        self.data[i * self.cols + j]
    }

    /// The array of dtype `dtype`; a real one drops imaginary parts.
    pub fn array(&self, dtype: DType) -> Result<Array> {
        narrow(&self.data, &[self.rows, self.cols], dtype)
    }

    /// The array, real unless there are imaginary parts.
    pub fn exact(&self) -> Result<Array> {
        let real = self.data.iter().all(|z| z.im == 0.0);
        self.array(if real { DType::F64 } else { DType::C128 })
    }

    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> c64) -> Self {
        let data = (0..rows * cols).map(|k| f(k / cols, k % cols)).collect();
        Self { rows, cols, data }
    }

    /// Rows `rows` and columns `cols`.
    pub fn part(&self, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>) -> Self {
        Self::from_fn(rows.len(), cols.len(), |i, j| {
            self.at(rows.start + i, cols.start + j)
        })
    }

    /// Puts `scale * block` with its first element at `(row, col)`.
    pub fn place(&mut self, row: usize, col: usize, block: &Self, scale: f64) {
        for i in 0..block.rows {
            for j in 0..block.cols {
                self.data[(row + i) * self.cols + col + j] = block.at(i, j) * scale;
            }
        }
    }

    pub fn mul(&self, other: &Self) -> Self {
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let x = self.at(i, k);
                for j in 0..other.cols {
                    out.data[i * other.cols + j] += x * other.at(k, j);
                }
            }
        }
        out
    }

    /// `self + scale * other`.
    pub fn plus(&self, other: &Self, scale: f64) -> Self {
        let data = self.data.iter().zip(&other.data);
        let data = data.map(|(a, b)| a + b * scale).collect();
        Self { data, ..*self }
    }

    /// The transpose, not conjugated.
    pub fn t(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |i, j| self.at(j, i))
    }
}

/// `scipy.signal.abcd_normalize`: the four matrices of a system as matrices of shapes that fit,
/// with zeros for those left out. At least one of `a`, `b`, `c` is needed, one of `b`, `d`, and
/// one of `c`, `d`.
pub fn abcd_normalize(
    a: Option<&Array>,
    b: Option<&Array>,
    c: Option<&Array>,
    d: Option<&Array>,
) -> Result<StateSpace> {
    if a.is_none() && b.is_none() && c.is_none() {
        return Err(value(
            "Dimension n is undefined for parameters A = B = C = None!".into(),
        ));
    }
    if b.is_none() && d.is_none() {
        return Err(value(
            "Dimension p is undefined for parameters B = D = None!".into(),
        ));
    }
    if c.is_none() && d.is_none() {
        return Err(value(
            "Dimension q is undefined for parameters C = D = None!".into(),
        ));
    }
    let given: Vec<&Array> = [a, b, c, d].into_iter().flatten().collect();
    let dtype = work_dtype(&given)?;
    let matrix = |m: Option<&Array>| -> Result<Array> {
        let Some(m) = m else {
            return narrow(&[], &[0, 0], dtype);
        };
        let shape = match *m.shape() {
            [] => vec![1, 1],
            [n] => vec![1, n],
            ref s => s.to_vec(),
        };
        narrow(&complex(m)?, &shape, dtype)
    };
    let [a, b, c, d] = [matrix(a)?, matrix(b)?, matrix(c)?, matrix(d)?];
    let at = |m: &Array, axis: usize| m.shape().get(axis).copied().unwrap_or(0);
    let first = |x: usize, y: usize| if x != 0 { x } else { y };
    let n = first(at(&a, 0), first(at(&b, 0), at(&c, 1)));
    let p = first(at(&b, 1), at(&d, 1));
    let q = first(at(&c, 0), at(&d, 0));
    let fit = |m: Array, name: &str, rows: usize, cols: usize| -> Result<Array> {
        let m = if size(&m) == 0 {
            narrow(&vec![c64::new(0.0, 0.0); rows * cols], &[rows, cols], dtype)?
        } else {
            m
        };
        if m.shape() != [rows, cols] {
            let shape: Vec<String> = m.shape().iter().map(usize::to_string).collect();
            return Err(value(format!(
                "Parameter {name} has shape ({}) but should be ({rows}, {cols})!",
                shape.join(", ")
            )));
        }
        Ok(m)
    };
    Ok(StateSpace {
        a: fit(a, "A", n, n)?,
        b: fit(b, "B", n, p)?,
        c: fit(c, "C", q, n)?,
        d: fit(d, "D", q, p)?,
    })
}

/// `scipy.signal.tf2ss`: the controller canonical form of a transfer function of one input, with a
/// numerator for every output in the rows of `num`.
pub fn tf2ss(num: &Array, den: &Array) -> Result<StateSpace> {
    let tf = normalize(num, den)?.0;
    let (num, den) = (tf.b, tf.a);
    let dtype = work_dtype(&[&num, &den])?;
    let (outputs, m) = match *num.shape() {
        [m] => (1, m),
        [q, m] => (q, m),
        _ => return Err(value("`num` must be 1-D or 2-D".into())),
    };
    let k = size(&den);
    if m > k {
        return Err(value(
            "Improper transfer function. `num` is longer than `den`.".into(),
        ));
    }
    let (num, den) = (complex(&num)?, complex(&den)?);
    // The numerators padded to the length of the denominator.
    let full = Mat::from_fn(outputs, k, |i, j| {
        if j < k - m {
            c64::new(0.0, 0.0)
        } else {
            num[i * m + j - (k - m)]
        }
    });
    let d = full.part(0..outputs, 0..1);
    let n = k.max(2) - 1;
    let (mut a, mut b) = (Mat::zeros(n, n), Mat::zeros(n, 1));
    let mut c = Mat::zeros(outputs, n);
    if k > 1 {
        for j in 0..n {
            a.data[j] = -den[j + 1];
        }
        for i in 1..n {
            a.data[i * n + i - 1] = c64::new(1.0, 0.0);
        }
        b.data[0] = c64::new(1.0, 0.0);
        c = Mat::from_fn(outputs, n, |i, j| {
            full.at(i, j + 1) - d.at(i, 0) * den[j + 1]
        });
    }
    Ok(StateSpace {
        a: a.array(dtype)?,
        b: b.array(dtype)?,
        c: c.array(dtype)?,
        d: d.array(dtype)?,
    })
}

/// `scipy.signal.ss2tf`: the transfer function from the input number `input` to all the outputs.
/// The numerators are the rows of `b`, unless there are no states at all.
pub fn ss2tf(sys: &StateSpace, input: usize) -> Result<Tf> {
    let StateSpace { a, b, c, d } = sys;
    let dtype = work_dtype(&[a, b, c, d])?;
    let (a, b, c, d) = (Mat::new(a)?, Mat::new(b)?, Mat::new(c)?, Mat::new(d)?);
    if input >= d.cols {
        return Err(value("System does not have the input specified.".into()));
    }
    let n = a.rows;
    let b = b.part(0..b.rows, input..input + 1);
    let d = d.part(0..d.rows, input..input + 1);
    // The characteristic polynomial of a matrix, `[1]` of one without rows.
    let characteristic = |m: &Mat| -> Result<Vec<c64>> {
        if m.rows == 0 {
            return Ok(vec![c64::new(1.0, 0.0)]);
        }
        complex(&poly(&m.exact()?)?)
    };
    let den = characteristic(&a)?;
    if b.data.is_empty() && c.data.is_empty() {
        let den = if d.data.is_empty() && a.data.is_empty() {
            Vec::new()
        } else {
            den
        };
        return Ok(Tf {
            b: narrow(&d.data, &[d.data.len()], dtype)?,
            a: narrow(&den, &[den.len()], dtype)?,
        });
    }
    let mut num = Vec::with_capacity(d.rows * (n + 1));
    for k in 0..d.rows {
        let row = c.part(k..k + 1, 0..n);
        let closed = characteristic(&a.plus(&b.mul(&row), -1.0))?;
        let gain = d.at(k, 0) - 1.0;
        num.extend(closed.iter().zip(&den).map(|(&c, &a)| c + gain * a));
    }
    Ok(Tf {
        b: narrow(&num, &[d.rows, n + 1], dtype)?,
        a: narrow(&den, &[den.len()], dtype)?,
    })
}

/// `scipy.signal.zpk2ss`.
pub fn zpk2ss(z: &Array, p: &Array, k: &Array) -> Result<StateSpace> {
    let tf = zpk2tf(z, p, k)?;
    tf2ss(&tf.b, &tf.a)
}

/// `scipy.signal.ss2zpk`.
pub fn ss2zpk(sys: &StateSpace, input: usize) -> Result<Zpk> {
    let tf = ss2tf(sys, input)?;
    tf2zpk(&tf.b, &tf.a)
}

/// The way from a continuous system to a discrete one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Discretization {
    /// The input holds its value over a step.
    Zoh,
    /// The input is linear over a step.
    Foh,
    /// The samples of the impulse response are kept.
    Impulse,
    /// The generalized bilinear transform with this parameter: 0 is Euler's forward difference,
    /// 0.5 Tustin's rule, 1 the backward difference.
    Gbt(f64),
}

/// The exponential of `[[a dt, b dt, 0], [0, 0, I], [0, 0, 0]]`, with the last block row and
/// column only if `ramps`: it steps the states and the inputs, held or linear, over `dt`.
fn augmented(a: &Mat, b: &Mat, dt: f64, ramps: bool, dtype: DType) -> Result<Mat> {
    let (n, p) = (a.rows, b.cols);
    let size = n + p * (1 + usize::from(ramps));
    let mut m = Mat::zeros(size, size);
    m.place(0, 0, a, dt);
    m.place(0, n, b, dt);
    if ramps {
        m.place(n, n + p, &Mat::identity(p), 1.0);
    }
    Mat::new(&expm(&m.array(dtype)?)?)
}

/// `scipy.signal.cont2discrete` of a system in state space, sampled every `dt`.
pub fn cont2discrete(sys: &StateSpace, dt: f64, method: Discretization) -> Result<StateSpace> {
    let StateSpace { a, b, c, d } = sys;
    let dtype = work_dtype(&[a, b, c, d])?;
    let (a, b, c, d) = (Mat::new(a)?, Mat::new(b)?, Mat::new(c)?, Mat::new(d)?);
    let (n, p) = (a.rows, b.cols);
    let solved = |m: &Mat, rhs: &Mat| -> Result<Mat> {
        Mat::new(&solve(&m.array(dtype)?, &rhs.array(dtype)?)?)
    };
    let (ad, bd, cd, dd) = match method {
        Discretization::Gbt(alpha) => {
            if !(0.0..=1.0).contains(&alpha) {
                return Err(value(
                    "Alpha parameter must be within the interval [0,1] for the gbt method".into(),
                ));
            }
            let eye = Mat::identity(n);
            let ima = eye.plus(&a, -alpha * dt);
            let ad = solved(&ima, &eye.plus(&a, (1.0 - alpha) * dt))?;
            let bd = solved(&ima, &Mat::zeros(n, p).plus(&b, dt))?;
            let cd = solved(&ima.t(), &c.t())?.t();
            let dd = d.plus(&c.mul(&bd), alpha);
            (ad, bd, cd, dd)
        }
        Discretization::Zoh => {
            let m = augmented(&a, &b, dt, false, dtype)?;
            (m.part(0..n, 0..n), m.part(0..n, n..n + p), c, d)
        }
        Discretization::Foh => {
            let m = augmented(&a, &b, dt, true, dtype)?;
            let ad = m.part(0..n, 0..n);
            let (held, ramp) = (m.part(0..n, n..n + p), m.part(0..n, n + p..n + 2 * p));
            let bd = held.plus(&ramp, -1.0).plus(&ad.mul(&ramp), 1.0);
            let dd = d.plus(&c.mul(&ramp), 1.0);
            (ad, bd, c, dd)
        }
        Discretization::Impulse => {
            if d.data.iter().any(|x| x.norm() > 1e-8) {
                return Err(value(
                    "Impulse method is only applicable to strictly proper systems".into(),
                ));
            }
            let ad = Mat::new(&expm(&Mat::zeros(n, n).plus(&a, dt).array(dtype)?)?)?;
            let bd = Mat::zeros(n, p).plus(&ad.mul(&b), dt);
            let dd = Mat::zeros(c.rows, p).plus(&c.mul(&b), dt);
            (ad, bd, c, dd)
        }
    };
    Ok(StateSpace {
        a: ad.array(dtype)?,
        b: bd.array(dtype)?,
        c: cd.array(dtype)?,
        d: dd.array(dtype)?,
    })
}

/// The outputs `(steps, q)` and states `(steps, n)` of a simulation.
#[derive(Clone, Debug)]
pub struct Trajectory {
    /// The outputs.
    pub y: Array,
    /// The states.
    pub x: Array,
}

/// `x[i] = ad x[i-1] + b0 u[i-1] + b1 u[i]` from `x0`, and `y[i] = c x[i] + d u[i]`; `u` is
/// `(steps, p)`, or empty for no input.
fn march<T: Field>(
    [ad, b0, b1, c, d]: [&[T]; 5],
    u: &[T],
    x0: Vec<T>,
    [steps, p, q]: [usize; 3],
) -> (Vec<T>, Vec<T>) {
    let n = x0.len();
    // Adds the product of the matrix `m` and the vector `v` to `out`.
    let add = |out: &mut [T], m: &[T], v: &[T]| {
        if v.is_empty() || m.is_empty() {
            return;
        }
        for (o, row) in out.iter_mut().zip(m.chunks(v.len())) {
            for (&a, &x) in row.iter().zip(v) {
                *o += a * x;
            }
        }
    };
    let input = |i: usize| {
        if u.is_empty() {
            &u[..0]
        } else {
            &u[i * p..][..p]
        }
    };
    let mut states = x0;
    states.resize(steps * n, T::zero());
    let mut out = vec![T::zero(); steps * q];
    for i in 0..steps {
        let (done, rest) = states.split_at_mut(i * n);
        let x = &mut rest[..n];
        if i > 0 {
            add(x, ad, &done[(i - 1) * n..]);
            add(x, b0, input(i - 1));
            add(x, b1, input(i));
        }
        let y = &mut out[i * q..][..q];
        add(y, c, x);
        add(y, d, input(i));
    }
    (out, states)
}

/// Simulates with the matrices and data all in the dtype of the system and its input.
fn simulate(
    dtype: DType,
    matrices: [&Mat; 5],
    u: Option<&Mat>,
    x0: &[c64],
    steps: usize,
    p: usize,
) -> Result<Trajectory> {
    let q = matrices[3].rows;
    let n = matrices[0].rows;
    with_field!(dtype, T => {
        let cast = |v: &[c64]| v.iter().map(|z| T::parts(z.re, z.im)).collect::<Vec<T>>();
        let m: Vec<Vec<T>> = matrices.iter().map(|m| cast(&m.data)).collect();
        let u = u.map(|u| cast(&u.data)).unwrap_or_default();
        let (y, x) = march([&m[0], &m[1], &m[2], &m[3], &m[4]], &u, cast(x0), [steps, p, q]);
        Ok(Trajectory {
            y: store::<T>(y, &[steps, q])?,
            x: store::<T>(x, &[steps, n])?,
        })
    })
}

/// The state to start from, zeros if `None`.
fn initial(x0: Option<&Array>, n: usize) -> Result<Vec<c64>> {
    let Some(x0) = x0 else {
        return Ok(vec![c64::new(0.0, 0.0); n]);
    };
    let x0 = complex(x0)?;
    match x0.len() {
        len if len == n => Ok(x0),
        1 => Ok(vec![x0[0]; n]),
        len => Err(value(format!(
            "the initial state has {len} elements, the system {n} states"
        ))),
    }
}

/// The input as a matrix of `steps` rows or more and `p` columns.
fn inputs(u: &Array, steps: usize, p: usize) -> Result<Mat> {
    let u = match *u.shape() {
        [n] => Mat {
            rows: n,
            cols: 1,
            data: complex(u)?,
        },
        _ => Mat::new(u)?,
    };
    if u.rows < steps {
        return Err(value(
            "U must have the same number of rows as elements in T.".into(),
        ));
    }
    if u.cols != p {
        return Err(value("System does not define that many inputs.".into()));
    }
    Ok(u)
}

/// `scipy.signal.lsim`: the response of a continuous system at the equally spaced times `t` to the
/// input `u`, `(len(t), p)`, `None` for none, which is linear between the times if `interp` and
/// holds its values if not.
pub fn lsim(
    sys: &StateSpace,
    u: Option<&Array>,
    t: &Array,
    x0: Option<&Array>,
    interp: bool,
) -> Result<Trajectory> {
    if t.ndim() != 1 {
        return Err(value("T must be a rank-1 array.".into()));
    }
    let StateSpace { a, b, c, d } = sys;
    let mut given = vec![a, b, c, d];
    given.extend(u);
    given.extend(x0);
    let dtype = work_dtype(&given)?;
    let t: Vec<f64> = load::<f64>(t, t.shape())?;
    let (a, b, c, d) = (Mat::new(a)?, Mat::new(b)?, Mat::new(c)?, Mat::new(d)?);
    let (n, p, steps) = (a.rows, b.cols, t.len());
    let mut x = initial(x0, n)?;
    match t.first() {
        None => return Err(value("T must not be empty.".into())),
        Some(&start) if start < 0.0 => {
            return Err(value("Initial time must be nonnegative".into()));
        }
        Some(&start) if start > 0.0 => {
            let m = Mat::new(&expm(&Mat::zeros(n, n).plus(&a, start).array(dtype)?)?)?;
            x = m
                .mul(&Mat {
                    rows: n,
                    cols: 1,
                    data: x,
                })
                .data;
        }
        Some(_) => {}
    }
    let mut ad = Mat::zeros(n, n);
    let (mut b0, mut b1) = (Mat::zeros(n, p), Mat::zeros(n, p));
    if steps > 1 {
        let dt = t[1] - t[0];
        if t.windows(2)
            .any(|w| (w[1] - w[0] - dt).abs() > 1e-8 + 1e-5 * dt.abs())
        {
            return Err(value("Time steps are not equally spaced.".into()));
        }
        let ramps = interp && u.is_some();
        let m = augmented(&a, &b, dt, ramps, dtype)?;
        ad = m.part(0..n, 0..n);
        b0 = m.part(0..n, n..n + p);
        if ramps {
            b1 = m.part(0..n, n + p..n + 2 * p);
            b0 = b0.plus(&b1, -1.0);
        }
    }
    let u = u.map(|u| inputs(u, steps, p)).transpose()?;
    simulate(dtype, [&ad, &b0, &b1, &c, &d], u.as_ref(), &x, steps, p)
}

/// `scipy.signal.dlsim` of a system in state space: its response to the input `u`, `(steps, p)`,
/// over `steps` steps.
pub fn dlsim(sys: &StateSpace, u: &Array, x0: Option<&Array>, steps: usize) -> Result<Trajectory> {
    let StateSpace { a, b, c, d } = sys;
    let mut given = vec![a, b, c, d, u];
    given.extend(x0);
    let dtype = work_dtype(&given)?;
    let (a, b, c, d) = (Mat::new(a)?, Mat::new(b)?, Mat::new(c)?, Mat::new(d)?);
    let (n, p) = (a.rows, b.cols);
    let x = initial(x0, n)?;
    let u = inputs(u, steps, p)?;
    let none = Mat::zeros(n, p);
    simulate(dtype, [&a, &b, &none, &c, &d], Some(&u), &x, steps, p)
}
