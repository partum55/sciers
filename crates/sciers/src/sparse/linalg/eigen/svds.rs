//! `scipy.sparse.linalg.svds`. The `'arpack'` and `'lobpcg'` solvers find eigenvectors of the Gram matrix `A^H A` or
//! `A A^H`, the smaller, and then take the singular value decomposition of `A` on their span, as SciPy does. The
//! `'propack'` solver is the Lanczos bidiagonalization of `A` itself, which keeps the accuracy of small singular values,
//! with the thick restart of J. Baglama and L. Reichel ("Augmented implicitly restarted Lanczos bidiagonalization
//! methods", 2005).

use faer::Mat;
use numers::{Array, DType, Error, Result};

use super::{
    EigenOptions, LinearOperator, LobpcgOptions, Random, Which, array, dtype_of, eigsh, lobpcg,
    matrix, mul, negligible, orthogonalize,
};
use crate::field::{Field, load, store, with_field};
use crate::linalg::decomp;
use crate::sparse::linalg::{apply, apply_adjoint, nrm2, scale, zeros};

/// How [`svds`] finds the singular values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SvdSolver {
    #[default]
    Arpack,
    Lobpcg,
    Propack,
}

/// How [`svds`] works.
#[derive(Default)]
pub struct SvdsOptions {
    /// The smallest singular values, else the largest.
    pub smallest: bool,
    pub solver: SvdSolver,
    /// The vectors of the Lanczos basis of `Arpack`.
    pub ncv: Option<usize>,
    /// The relative accuracy of the singular values; 0 for that of the machine.
    pub tol: f64,
    /// The starting vector: of `min(m, n)` elements (`min(m, n) x k` for `Lobpcg`), or of `m` for `Propack`.
    pub v0: Option<Array>,
    /// The most restarts of `Arpack` and iterations of `Lobpcg`; the most vectors of the basis of `Propack`.
    pub maxiter: Option<usize>,
    /// Do not form `u`. The `Arpack` and `Lobpcg` solvers form it anyway if it costs nothing.
    pub no_u: bool,
    /// Do not form `vh`.
    pub no_vh: bool,
}

/// What [`svds`] found.
#[derive(Clone, Debug)]
pub struct Svds {
    /// The left singular vectors in the columns, `m x k`.
    pub u: Option<Array>,
    /// The singular values, ascending.
    pub s: Array,
    /// The conjugated right singular vectors in the rows, `k x n`.
    pub vh: Option<Array>,
    /// Whether all `k` converged. If not, the vectors are absent and `s` holds the eigenvalues of the Gram matrix that
    /// did.
    pub converged: bool,
    /// What `Lobpcg` warns about.
    pub warnings: Vec<String>,
}

/// `A^H A`, or `A A^H` if `wide`.
struct Gram<'a> {
    a: &'a dyn LinearOperator,
    wide: bool,
}

impl Gram<'_> {
    /// `A x`, or `A^H x` if `wide`.
    fn half(&self, x: &Array) -> Result<Array> {
        match self.wide {
            false => self.a.matmul(x),
            true => self.a.adjoint_matmul(x),
        }
    }
}

impl LinearOperator for Gram<'_> {
    fn shape(&self) -> (usize, usize) {
        let (m, n) = self.a.shape();
        (m.min(n), m.min(n))
    }

    fn dtype(&self) -> DType {
        self.a.dtype()
    }

    fn matmul(&self, x: &Array) -> Result<Array> {
        let y = self.half(x)?;
        match self.wide {
            false => self.a.adjoint_matmul(&y),
            true => self.a.matmul(&y),
        }
    }

    fn adjoint_matmul(&self, x: &Array) -> Result<Array> {
        self.matmul(x)
    }
}

/// `scipy.sparse.linalg.svds`: the `k` largest or smallest singular values and vectors of `A`.
///
/// ```
/// use sciers::{Array, sparse::linalg};
///
/// let a = Array::from_vec(vec![3.0_f64, 0.0, 0.0, 0.0, 4.0, 0.0], &[2, 3])?;
/// let found = linalg::svds(&a, 1, linalg::SvdsOptions::default())?;
/// assert!((found.s.to_vec::<f64>().unwrap()[0] - 4.0).abs() < 1e-14);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn svds(a: &dyn LinearOperator, k: usize, options: SvdsOptions) -> Result<Svds> {
    let (m, n) = a.shape();
    let most = m.min(n);
    let limit = if options.solver == SvdSolver::Propack {
        most
    } else {
        most.saturating_sub(1)
    };
    if k == 0 || k > limit {
        return Err(Error::Value(
            "`k` must be an integer satisfying `0 < k < min(A.shape)`.".into(),
        ));
    }
    with_field!(dtype_of(a)?, T => match options.solver {
        SvdSolver::Propack => bidiagonalization::<T>(a, k, options),
        _ => gram::<T>(a, k, options),
    })
}

fn values<T: Field>(s: &[f64]) -> Result<Array> {
    let s: Vec<<T::RealPart as Field>::Item> = s
        .iter()
        .map(|&x| <T::RealPart as Field>::parts(x, 0.0).item())
        .collect();
    let k = s.len();
    Array::from_vec(s, &[k])
}

/// The singular value decomposition of `a`, economic, with the values in descending order.
fn svd<T: Field>(a: &Mat<T>) -> Result<(Mat<T>, Vec<f64>, Mat<T>)> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let (u, s, vh) = decomp::svd(&array(a.as_ref())?, false)?;
    let s = load::<T::RealPart>(&s, &[k])?;
    Ok((
        matrix(&u, m, k)?,
        s.into_iter().map(Field::re).collect(),
        matrix(&vh, k, n)?,
    ))
}

fn gram<T: Field>(a: &dyn LinearOperator, k: usize, options: SvdsOptions) -> Result<Svds> {
    let (m, n) = a.shape();
    let wide = m < n;
    let (long, short) = (m.max(n), m.min(n));
    let gram = Gram { a, wide };
    let tol = options.tol * options.tol;
    let mut warnings = Vec::new();
    let vectors = if options.solver == SvdSolver::Lobpcg {
        let x = match options.v0 {
            Some(v0) if v0.len() == short * k => array(matrix::<T>(&v0, short, k)?.as_ref())?,
            _ => {
                let mut random = Random::new();
                let x: Vec<T> = random.vector(short * k);
                store(x, &[short, k])?
            }
        };
        // Its dtype is that of the operator.
        let x = x.astype(dtype_of(a)?)?;
        let found = lobpcg(
            &gram,
            &x,
            LobpcgOptions {
                tol: Some(tol),
                maxiter: options.maxiter,
                largest: !options.smallest,
                ..Default::default()
            },
        )?;
        warnings = found.warnings;
        found.vectors
    } else {
        let which = if options.smallest {
            Which::SmallestMagnitude
        } else {
            Which::LargestMagnitude
        };
        let found = eigsh(
            &gram,
            k,
            EigenOptions {
                which,
                tol,
                maxiter: options.maxiter,
                ncv: options.ncv,
                v0: options.v0,
                ..Default::default()
            },
        )?;
        if !found.converged {
            return Ok(Svds {
                u: None,
                s: found.values,
                vh: None,
                converged: false,
                warnings,
            });
        }
        found.vectors.expect("asked for")
    };
    let basis = matrix::<T>(&vectors, short, k)?;
    let image = gram.half(&vectors)?;
    let image = matrix::<T>(&image, long, k)?;

    let done = |u, s: &[f64], vh| {
        Ok(Svds {
            u,
            s: values::<T>(s)?,
            vh,
            converged: true,
            warnings: warnings.clone(),
        })
    };
    let (u, mut s, vh) = svd(&image)?;
    s.reverse();
    if options.no_u && options.no_vh {
        return done(None, &s, None);
    }
    // Ascending.
    let u = Mat::from_fn(long, k, |i, j| u[(i, k - 1 - j)]);
    let vh = Mat::from_fn(k, k, |i, j| vh[(k - 1 - i, j)]);
    // `image = A basis = u s vh`, so the singular vectors on the other side are `basis vh^H`.
    let other = mul(basis.as_ref(), vh.adjoint().to_owned().as_ref());
    let (left, right) = if wide { (other, u) } else { (u, other) };
    let conjugated = right.adjoint().to_owned();
    done(
        (!options.no_u).then(|| array(left.as_ref())).transpose()?,
        &s,
        (!options.no_vh)
            .then(|| array(conjugated.as_ref()))
            .transpose()?,
    )
}

/// Makes `w` column `j` of `q`: orthogonalized against those before it, a random vector in its place if it lies in their
/// span, zero if there is no room. Gives the norm that was left of `w` and the coefficients.
fn append<T: Field>(q: &mut Mat<T>, j: usize, mut w: Vec<T>, random: &mut Random) -> (f64, Vec<T>) {
    let n = w.len();
    let mut h = zeros(j);
    let mut beta = 0.0;
    for attempt in 0..3 {
        let mut c = zeros(j);
        let basis = q.as_ref().subcols(0, j);
        let correction = orthogonalize(basis, basis, &mut w, &mut c);
        let left = nrm2(&w);
        let ok = j < n && left > 0.0 && !negligible::<T>(left, correction, nrm2(&c).hypot(left));
        if attempt == 0 {
            h = c;
            if ok {
                beta = left;
            }
        }
        if ok {
            scale(&mut w, T::parts(1.0 / left, 0.0));
            q.col_as_slice_mut(j).copy_from_slice(&w);
            return (beta, h);
        }
        if j >= n {
            break;
        }
        w = random.vector(n);
    }
    if j < q.ncols() {
        q.col_as_slice_mut(j).fill(T::zero());
    }
    (beta, h)
}

fn bidiagonalization<T: Field>(
    a: &dyn LinearOperator,
    k: usize,
    options: SvdsOptions,
) -> Result<Svds> {
    let (m, n) = a.shape();
    // The dimension of the basis.
    let d = options
        .maxiter
        .unwrap_or_else(|| (10 * k).max(20))
        .min(m.min(n));
    let failed = |s| {
        Ok(Svds {
            u: None,
            s,
            vh: None,
            converged: false,
            warnings: Vec::new(),
        })
    };
    if d < k {
        return failed(values::<T>(&[])?);
    }
    let tol = options.tol.max(2.0 * T::EPS);
    let mut random = Random::new();
    let start = match &options.v0 {
        Some(v0) => load::<T>(&v0.ravel(numers::Order::C)?, &[m])?,
        None => random.vector(m),
    };
    // `A V = U G`, and `U` has one column more.
    let mut u = Mat::<T>::zeros(m, d + 1);
    let mut v = Mat::<T>::zeros(n, d);
    let mut g = Mat::<T>::zeros(d + 1, d);
    append(&mut u, 0, start, &mut random);

    let mut from = 0;
    for cycle in 1.. {
        for j in from..d {
            let w = apply_adjoint(a, u.col_as_slice(j))?;
            append(&mut v, j, w, &mut random);
            let z = apply(a, v.col_as_slice(j))?;
            let (beta, h) = append(&mut u, j + 1, z, &mut random);
            for (i, &h) in h.iter().enumerate() {
                g[(i, j)] = h;
            }
            g[(j + 1, j)] = T::parts(beta, 0.0);
        }
        // A basis of the whole space gives `A V = U G` with the last row, and exact values.
        let full = d == n;
        let rows = if full { d + 1 } else { d };
        let (p, s, qh) = svd(&g.as_ref().submatrix(0, 0, rows, d).to_owned())?;
        let beta = if full { 0.0 } else { g[(d, d - 1)].re() };
        let order: Vec<usize> = match options.smallest {
            false => (0..d).collect(),
            true => (0..d).rev().collect(),
        };
        let small = tol * s[0];
        let count = order[..k]
            .iter()
            .filter(|&&i| beta * qh[(i, d - 1)].modulus() <= small)
            .count();
        if count == k {
            // Ascending.
            let mut chosen = order[..k].to_vec();
            chosen.sort_by(|&i, &j| j.cmp(&i));
            let right = Mat::from_fn(d, k, |i, j| qh[(chosen[j], i)].conj());
            let left = Mat::from_fn(rows, k, |i, j| p[(i, chosen[j])]);
            let s: Vec<f64> = chosen.iter().map(|&i| s[i]).collect();
            let vectors = mul(v.as_ref(), right.as_ref());
            let u = mul(u.as_ref().subcols(0, rows), left.as_ref());
            let vh = vectors.adjoint().to_owned();
            return Ok(Svds {
                u: (!options.no_u).then(|| array(u.as_ref())).transpose()?,
                s: values::<T>(&s)?,
                vh: (!options.no_vh).then(|| array(vh.as_ref())).transpose()?,
                converged: true,
                warnings: Vec::new(),
            });
        }
        if d == k || cycle >= 1000 {
            break;
        }
        let keep = (k + count.min((d - k) / 2)).max(d / 2).min(d - 1);
        let right = Mat::from_fn(d, keep, |i, j| qh[(order[j], i)].conj());
        let left = Mat::from_fn(d, keep, |i, j| p[(i, order[j])]);
        let kept_v = mul(v.as_ref(), right.as_ref());
        let kept_u = mul(u.as_ref().subcols(0, d), left.as_ref());
        let next = u.col_as_slice(d).to_vec();
        v.as_mut().subcols_mut(0, keep).copy_from(kept_v.as_ref());
        u.as_mut().subcols_mut(0, keep).copy_from(kept_u.as_ref());
        u.col_as_slice_mut(keep).copy_from_slice(&next);
        let last = T::parts(beta, 0.0);
        g.fill(T::zero());
        for j in 0..keep {
            g[(j, j)] = T::parts(s[order[j]], 0.0);
            g[(keep, j)] = last * right[(d - 1, j)];
        }
        from = keep;
    }
    failed(values::<T>(&[])?)
}
