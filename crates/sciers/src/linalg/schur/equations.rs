//! The matrix equations of Sylvester, Lyapunov and Riccati, as `scipy/linalg/_solvers.py` solves
//! them.

use faer::{Mat, c64};
use numers::{Array, DType, Error, Result};

use super::super::factor::{Lu, Trans};
use super::super::structured::matrix_balance;
use super::{
    Num, Pencil, adjoint, array, eye, matrix, mul, qz::qz_of, schur_of, square_matrix, sylvester,
    with_wide,
};
use crate::field::{Field, owned, work_dtype};
use crate::par;

/// The columns in reverse order.
fn reverse_columns<W: Num>(a: &Mat<W>) -> Mat<W> {
    let n = a.ncols();
    Mat::from_fn(a.nrows(), n, |i, j| a[(i, n - 1 - j)])
}

/// `scipy.linalg.solve_sylvester`: the `x` with `a @ x + x @ b = q`, by the method of Bartels and
/// Stewart.
///
/// ```
/// use sciers::{Array, linalg};
///
/// let a = Array::from_vec(vec![1.0_f64, 0.0, 0.0, 2.0], &[2, 2])?;
/// let b = Array::from_vec(vec![3.0_f64], &[1, 1])?;
/// let q = Array::from_vec(vec![8.0_f64, 5.0], &[2, 1])?;
/// let x = linalg::solve_sylvester(&a, &b, &q)?.to_vec::<f64>().unwrap();
/// assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn solve_sylvester(a: &Array, b: &Array, q: &Array) -> Result<Array> {
    let dtype = work_dtype(&[a, b, q])?;
    with_wide!(dtype, W => {
        let (a, b, q) = (square_matrix::<W>(a)?, square_matrix::<W>(b)?, matrix::<W>(q)?);
        if q.nrows() != a.nrows() || q.ncols() != b.nrows() {
            return Err(Error::Value("the shape of q must be (a.shape[0], b.shape[0])".into()));
        }
        let (r, s) = (schur_of(a)?, schur_of(b)?);
        let mut y = mul(adjoint(r.z.as_ref()).as_ref(), mul(q.as_ref(), s.z.as_ref()).as_ref());
        sylvester::solve(r.s.as_ref(), s.s.as_ref(), y.as_mut(), false);
        let x = mul(r.z.as_ref(), mul(y.as_ref(), adjoint(s.z.as_ref()).as_ref()).as_ref());
        array(x.as_ref(), dtype)
    })
}

fn lyapunov<W: Num>(a: Mat<W>, q: &Mat<W>) -> Result<(Mat<W>, bool)> {
    let n = a.nrows();
    let r = schur_of(a)?;
    let f = mul(
        adjoint(r.z.as_ref()).as_ref(),
        mul(q.as_ref(), r.z.as_ref()).as_ref(),
    );
    // r y + y r^H = f. With the columns of y reversed, the second matrix is upper triangular.
    let b = Mat::from_fn(n, n, |i, j| r.s[(n - 1 - j, n - 1 - i)].conj());
    let mut y = reverse_columns(&f);
    let perturbed = sylvester::solve(r.s.as_ref(), b.as_ref(), y.as_mut(), false);
    let y = reverse_columns(&y);
    let x = mul(
        r.z.as_ref(),
        mul(y.as_ref(), adjoint(r.z.as_ref()).as_ref()).as_ref(),
    );
    Ok((x, perturbed))
}

fn same_squares<W: Num>(a: &Array, q: &Array) -> Result<(Mat<W>, Mat<W>)> {
    let (a, q) = (square_matrix::<W>(a)?, square_matrix::<W>(q)?);
    match a.nrows() == q.nrows() {
        true => Ok((a, q)),
        false => Err(Error::Value(
            "Matrix a and q should have the same shape.".into(),
        )),
    }
}

/// `scipy.linalg.solve_continuous_lyapunov`: the `x` with `a @ x + x @ a.conj().T = q`.
///
/// `true` is given with it if `a` has eigenvalues whose sum with a conjugate one is nearly 0, so
/// that the coefficients had to be perturbed.
pub fn solve_continuous_lyapunov(a: &Array, q: &Array) -> Result<(Array, bool)> {
    let dtype = work_dtype(&[a, q])?;
    with_wide!(dtype, W => {
        let (a, q) = same_squares::<W>(a, q)?;
        let (x, perturbed) = lyapunov(a, &q)?;
        Ok((array(x.as_ref(), dtype)?, perturbed))
    })
}

/// The `x` with `a x = b`.
fn divide<W: Num>(a: &Mat<W>, mut x: Mat<W>, trans: Trans) -> Result<Mat<W>> {
    par::with(a.nrows(), |par| {
        let lu = Lu::new(a.as_ref(), par);
        if lu.zero_pivot().is_some() {
            return Err(Error::LinAlg("singular matrix".into()));
        }
        lu.solve(trans, x.as_mut(), par);
        Ok(x)
    })
}

/// `scipy.linalg.solve_discrete_lyapunov`: the `x` with `a @ x @ a.conj().T - x + q = 0`.
///
/// `bilinear` turns it into a continuous equation; else it is solved as a system of order
/// `n * n`.
pub fn solve_discrete_lyapunov(a: &Array, q: &Array, bilinear: bool) -> Result<Array> {
    let dtype = work_dtype(&[a, q])?;
    with_wide!(dtype, W => {
        let (a, q) = same_squares::<W>(a, q)?;
        let n = a.nrows();
        let x = if bilinear {
            let plus = |m: &Mat<W>, d: W| {
                let mut m = m.clone();
                for i in 0..n {
                    m[(i, i)] += d;
                }
                m
            };
            let ah = adjoint(a.as_ref());
            let inverse = divide(&plus(&ah, W::one()), eye(n), Trans::No)?;
            let b = mul(plus(&ah, -W::one()).as_ref(), inverse.as_ref());
            let right = mul(q.as_ref(), inverse.as_ref());
            let c = divide(&plus(&a, W::one()), right, Trans::No)?;
            let two = W::parts(-2.0, 0.0);
            let minus_c = Mat::from_fn(n, n, |i, j| two * c[(i, j)]);
            lyapunov(adjoint(b.as_ref()), &minus_c)?.0
        } else {
            let system = Mat::from_fn(n * n, n * n, |i, j| {
                let v = a[(i / n, j / n)] * a[(i % n, j % n)].conj();
                if i == j { W::one() - v } else { -v }
            });
            let rhs = Mat::from_fn(n * n, 1, |i, _| q[(i / n, i % n)]);
            let x = divide(&system, rhs, Trans::No)?;
            Mat::from_fn(n, n, |i, j| x[(i * n + j, 0)])
        };
        array(x.as_ref(), dtype)
    })
}

/// The matrices of a Riccati equation.
struct Riccati<W> {
    a: Mat<W>,
    b: Mat<W>,
    q: Mat<W>,
    r: Mat<W>,
    e: Option<Mat<W>>,
    s: Option<Mat<W>>,
}

impl<W: Num> Riccati<W> {
    fn new(
        a: &Array,
        b: &Array,
        q: &Array,
        r: &Array,
        e: Option<&Array>,
        s: Option<&Array>,
    ) -> Result<Self> {
        let out = Riccati {
            a: square_matrix(a)?,
            b: matrix(b)?,
            q: square_matrix(q)?,
            r: square_matrix(r)?,
            e: e.map(square_matrix).transpose()?,
            s: s.map(matrix).transpose()?,
        };
        let (m, n) = (out.b.nrows(), out.b.ncols());
        let fits = out.a.nrows() == m
            && out.q.nrows() == m
            && out.r.nrows() == n
            && out.e.as_ref().is_none_or(|e| e.nrows() == m)
            && out
                .s
                .as_ref()
                .is_none_or(|s| s.nrows() == m && s.ncols() == n);
        match fits {
            true => Ok(out),
            false => Err(Error::Value("the shapes of the matrices do not fit".into())),
        }
    }

    /// The extended pencil `(h, j)` of van Dooren.
    fn pencil(&self, discrete: bool) -> (Mat<W>, Mat<W>) {
        let (m, n) = (self.b.nrows(), self.b.ncols());
        let size = 2 * m + n;
        let zero = W::zero();
        let one = W::one();
        let e = |i: usize, j: usize| match &self.e {
            Some(e) => e[(i, j)],
            None if i == j => one,
            None => zero,
        };
        let s = |i: usize, j: usize| self.s.as_ref().map_or(zero, |s| s[(i, j)]);
        // Which block of rows or columns, and where in it.
        let at = |i: usize| match i {
            i if i < m => (0, i),
            i if i < 2 * m => (1, i - m),
            i => (2, i - 2 * m),
        };
        let h = Mat::from_fn(size, size, |i, j| match (at(i), at(j)) {
            ((0, i), (0, j)) => self.a[(i, j)],
            ((0, i), (2, j)) => self.b[(i, j)],
            ((1, i), (0, j)) => -self.q[(i, j)],
            ((1, i), (1, j)) if discrete => e(j, i).conj(),
            ((1, i), (1, j)) => -self.a[(j, i)].conj(),
            ((1, i), (2, j)) => -s(i, j),
            ((2, i), (0, j)) => s(j, i).conj(),
            ((2, i), (1, j)) if !discrete => self.b[(j, i)].conj(),
            ((2, i), (2, j)) => self.r[(i, j)],
            _ => zero,
        });
        let j = Mat::from_fn(size, size, |i, j| match (at(i), at(j)) {
            ((0, i), (0, j)) => e(i, j),
            ((1, i), (1, j)) if discrete => self.a[(j, i)].conj(),
            ((1, i), (1, j)) => e(j, i).conj(),
            ((2, i), (1, j)) if discrete => -self.b[(j, i)].conj(),
            _ => zero,
        });
        (h, j)
    }

    fn solve(&self, discrete: bool, balanced: bool) -> Result<Mat<W>> {
        let (m, n) = (self.b.nrows(), self.b.ncols());
        let size = 2 * m + n;
        let (mut h, mut j) = self.pencil(discrete);

        // Balancing that keeps the symplectic structure (Benner).
        let mut scaling = None;
        if balanced && size > 0 {
            let sizes = Mat::from_fn(size, size, |i, k| match i == k {
                true => 0.0,
                false => h[(i, k)].modulus() + j[(i, k)].modulus(),
            });
            let (_, d, _) = matrix_balance(&array(sizes.as_ref(), DType::F64)?, false, true)?;
            let d = d.to_vec::<f64>().expect("float64");
            if d.iter().any(|x| (x - 1.0).abs() > 1e-5 + 1e-8) {
                let half: Vec<f64> = (0..m)
                    .map(|i| ((d[m + i].log2() - d[i].log2()) / 2.0).round_ties_even())
                    .collect();
                let d: Vec<f64> = (0..size)
                    .map(|i| match i {
                        i if i < m => half[i].exp2(),
                        i if i < 2 * m => (-half[i - m]).exp2(),
                        i => d[i],
                    })
                    .collect();
                for matrix in [&mut h, &mut j] {
                    for k in 0..size {
                        for i in 0..size {
                            matrix[(i, k)] *= W::parts(d[i] / d[k], 0.0);
                        }
                    }
                }
                scaling = Some(d);
            }
        }

        // The columns of r leave the pencil.
        let last = owned(h.as_ref().submatrix(0, 2 * m, size, n));
        let q = last.qr().compute_Q();
        let rest = adjoint(q.as_ref().submatrix(0, n, size, 2 * m));
        let h = mul(rest.as_ref(), h.as_ref().submatrix(0, 0, size, 2 * m));
        let j = mul(rest.as_ref(), j.as_ref().submatrix(0, 0, size, 2 * m));

        // The stable deflating subspace.
        let mut p: Pencil<W> = qz_of(h, j)?;
        let (alpha, beta) = p.eigenvalues();
        let stable = |(a, b): (&c64, &c64)| {
            if *b == c64::new(0.0, 0.0) {
                false
            } else if discrete {
                (a / b).norm() < 1.0
            } else {
                (a / b).re < 0.0
            }
        };
        p.reorder(alpha.iter().zip(&beta).map(stable).collect())?;
        let mut u = owned(p.z.as_ref().submatrix(0, 0, 2 * m, m));
        if let Some(e) = &self.e {
            let top = mul(e.as_ref(), u.as_ref().submatrix(0, 0, m, m));
            let both = Mat::from_fn(2 * m, m, |i, k| match i < m {
                true => top[(i, k)],
                false => u[(i, k)],
            });
            u = owned(both.qr().compute_Q().as_ref().submatrix(0, 0, 2 * m, m));
        }
        let u00 = owned(u.as_ref().submatrix(0, 0, m, m));
        let u10 = owned(u.as_ref().submatrix(m, 0, m, m));

        // x u00 = u10
        let failed = || Error::LinAlg("Failed to find a finite solution.".into());
        if m > 0 {
            let values = u00.singular_values().map_err(|_| failed())?;
            let (big, small) = (values[0], values[m - 1]);
            if small / big < f64::EPSILON || (small / big).is_nan() {
                return Err(failed());
            }
        }
        let x = divide(&u00, adjoint(u10.as_ref()), Trans::Adjoint).map_err(|_| failed())?;
        let mut x = adjoint(x.as_ref());
        if let Some(d) = scaling {
            for k in 0..m {
                for i in 0..m {
                    x[(i, k)] *= W::parts(d[i] * d[k], 0.0);
                }
            }
        }

        // How far from Hermitian shows whether the subspace is right.
        let norm1 = |a: &Mat<W>| {
            (0..a.ncols())
                .map(|k| (0..a.nrows()).map(|i| a[(i, k)].modulus()).sum())
                .fold(0.0, f64::max)
        };
        let sym = mul(adjoint(u00.as_ref()).as_ref(), u10.as_ref());
        let skew = Mat::from_fn(m, m, |i, k| sym[(i, k)] - sym[(k, i)].conj());
        // np.spacing(1000.0)
        let threshold = (0.1 * norm1(&sym)).max(1.1368683772161603e-13);
        if norm1(&skew) > threshold {
            let (kind, line) = match discrete {
                true => ("symplectic", "unit circle"),
                false => ("Hamiltonian", "imaginary axis"),
            };
            return Err(Error::LinAlg(format!(
                "The associated {kind} pencil has eigenvalues too close to the {line}"
            )));
        }
        let half = W::parts(0.5, 0.0);
        Ok(Mat::from_fn(m, m, |i, k| {
            (x[(i, k)] + x[(k, i)].conj()) * half
        }))
    }
}

#[allow(clippy::too_many_arguments)]
fn riccati(
    discrete: bool,
    a: &Array,
    b: &Array,
    q: &Array,
    r: &Array,
    e: Option<&Array>,
    s: Option<&Array>,
    balanced: bool,
) -> Result<Array> {
    let arrays: Vec<&Array> = [Some(a), Some(b), Some(q), Some(r), e, s]
        .into_iter()
        .flatten()
        .collect();
    with_wide!(work_dtype(&arrays)?, W => {
        let x = Riccati::<W>::new(a, b, q, r, e, s)?.solve(discrete, balanced)?;
        // In double precision, as SciPy gives it.
        let dtype = if W::REAL { DType::F64 } else { DType::C128 };
        array(x.as_ref(), dtype)
    })
}

/// `scipy.linalg.solve_continuous_are`: the stabilizing Hermitian `x` of the continuous-time
/// algebraic Riccati equation
/// `e^H x a + a^H x e - (e^H x b + s) r^-1 (b^H x e + s^H) + q = 0`,
/// with `e` the identity and `s` zero if not given. `balanced` scales the pencil first.
///
/// That `q` and `r` are Hermitian and that `r` and `e` are not singular is believed, not checked.
/// The result is `float64` or `complex128`.
pub fn solve_continuous_are(
    a: &Array,
    b: &Array,
    q: &Array,
    r: &Array,
    e: Option<&Array>,
    s: Option<&Array>,
    balanced: bool,
) -> Result<Array> {
    riccati(false, a, b, q, r, e, s, balanced)
}

/// `scipy.linalg.solve_discrete_are`: the stabilizing Hermitian `x` of the discrete-time
/// algebraic Riccati equation
/// `a^H x a - e^H x e - (a^H x b + s) (r + b^H x b)^-1 (b^H x a + s^H) + q = 0`,
/// with the arguments as for [`solve_continuous_are`].
pub fn solve_discrete_are(
    a: &Array,
    b: &Array,
    q: &Array,
    r: &Array,
    e: Option<&Array>,
    s: Option<&Array>,
    balanced: bool,
) -> Result<Array> {
    riccati(true, a, b, q, r, e, s, balanced)
}
