//! QR, singular values, eigenvalues, and what follows from them.

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self, ComputeEigenvectors, tridiag};
use faer::linalg::householder;
use faer::linalg::matmul::matmul;
use faer::linalg::qr::col_pivoting::factor as pivoted;
use faer::linalg::qr::no_pivoting::factor as plain;
use faer::linalg::svd::{self as fsvd, ComputeSvdVectors};
use faer::{Accum, Conj, Mat, MatRef, Par};
use numers::{Array, Error, Result, broadcast_shapes};

use super::factor::{Trans, cholesky, mirrored, solve_triangular};
use super::structured::tridiagonal_values;
use super::{index, index_array, matrices, shape_text, square};
use crate::field::{Field, lend, owned, push, store, view, with_field, work_dtype};
use crate::par;

fn no_convergence(what: &str) -> Error {
    Error::LinAlg(format!("{what} did not converge"))
}

/// `a` times the power of 2, also returned, that takes its largest element near 1, so that results
/// do not depend on the scale and squares of elements are numbers. `None` for infinities and NaNs,
/// on which the iterations below would not end.
pub(super) fn scaled<T: Field>(mut a: Mat<T>) -> Option<(Mat<T>, i32)> {
    let mut big = 0.0f64;
    for j in 0..a.ncols() {
        for x in a.col_as_slice(j) {
            if !(x.re().is_finite() && x.im().is_finite()) {
                return None;
            }
            big = big.max(x.re().abs()).max(x.im().abs());
        }
    }
    // Matrices near that scale already stay as they are.
    if big == 0.0 || (1.0 / 1024.0..1024.0).contains(&big) {
        return Some((a, 0));
    }
    let e = -(big.log2().floor() as i32);
    for j in 0..a.ncols() {
        for x in a.col_as_slice_mut(j) {
            *x = T::parts(pow2(x.re(), e), pow2(x.im(), e));
        }
    }
    Some((a, e))
}

/// `x * 2^e`, in two steps as 2^e alone may not be a number.
pub(super) fn pow2(x: f64, e: i32) -> f64 {
    x * 2f64.powi(e / 2) * 2f64.powi(e - e / 2)
}

/// Undoes [`scaled`] on real results.
fn unscale<T: Field>(s: &[T], e: i32) -> Vec<T::RealPart> {
    s.iter()
        .map(|x| T::RealPart::parts(pow2(x.re(), -e), 0.0))
        .collect()
}

/// How [`qr_with`] works.
#[derive(Clone, Copy, Debug, Default)]
pub struct QrOptions {
    /// Leave out `q`.
    pub r_only: bool,
    /// Give the first `k = min(m, n)` columns of `q` and rows of `r` only.
    pub economic: bool,
    /// Exchange columns, so that the diagonal of `r` does not increase in magnitude.
    pub pivoting: bool,
}

/// The result of [`qr_with`].
#[derive(Clone, Debug)]
pub struct Qr {
    /// Unitary, `(..., m, m)`, or `(..., m, k)` if `economic`; `None` if `r_only`.
    pub q: Option<Array>,
    /// Upper triangular, `(..., m, n)`, or `(..., k, n)` if `economic`.
    pub r: Array,
    /// With `pivoting`, the columns with `a[:, p] = q @ r` (`int32`).
    pub p: Option<Array>,
}

/// `scipy.linalg.qr`: the unitary `q` and the upper triangular `r` with `a = q @ r`.
pub fn qr(a: &Array) -> Result<(Array, Array)> {
    let f = qr_with(a, QrOptions::default())?;
    Ok((f.q.expect("asked for"), f.r))
}

/// [`qr`] with options.
pub fn qr_with(a: &Array, options: QrOptions) -> Result<Qr> {
    let (batch, m, n) = matrices(a)?;
    let k = m.min(n);
    let rows = if options.economic { k } else { m };
    let count: usize = batch.iter().product();
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let (mut q, mut r, mut p) = (Vec::new(), Vec::new(), Vec::new());
        par::with(k, |par| {
            for i in 0..count {
                let a = view(&av[i * m * n..][..m * n], m, n);
                let (qs, rs, ps) = qr_one(a, rows, options, par);
                qs.inspect(|x| push(&mut q, x.as_ref()));
                push(&mut r, rs.as_ref());
                p.extend(ps.into_iter().map(index));
            }
        });
        let shape = |core: [usize; 2]| [batch, &core[..]].concat();
        Ok(Qr {
            q: (!options.r_only).then(|| store(q, &shape([m, rows]))).transpose()?,
            r: store(r, &shape([rows, n]))?,
            p: options.pivoting.then(|| index_array(p, batch, n)).transpose()?,
        })
    })
}

/// `q` with `rows` columns unless not wanted, `r` with `rows` rows, and the order of the columns.
pub(crate) fn qr_one<T: Field>(
    a: MatRef<'_, T>,
    rows: usize,
    options: QrOptions,
    par: Par,
) -> (Option<Mat<T>>, Mat<T>, Vec<usize>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let mut f = owned(a);
    let mut order: Vec<usize> = (0..if options.pivoting { n } else { 0 }).collect();
    let block = plain::recommended_block_size::<T>(m, n).max(1);
    let mut coeff = Mat::zeros(block, k);
    if k > 0 {
        if options.pivoting {
            let mut inverse = vec![0; n];
            let mut mem = MemBuffer::new(pivoted::qr_in_place_scratch::<usize, T>(
                m,
                n,
                block,
                par,
                Default::default(),
            ));
            pivoted::qr_in_place(
                f.as_mut(),
                coeff.as_mut(),
                &mut order,
                &mut inverse,
                par,
                MemStack::new(&mut mem),
                Default::default(),
            );
        } else {
            let mut mem = MemBuffer::new(plain::qr_in_place_scratch::<T>(
                m,
                n,
                block,
                par,
                Default::default(),
            ));
            plain::qr_in_place(
                f.as_mut(),
                coeff.as_mut(),
                par,
                MemStack::new(&mut mem),
                Default::default(),
            );
        }
    }
    // faer leaves a complex diagonal in r where LAPACK has a real one: turn its rows, and the
    // columns of q the other way.
    let turns: Vec<T> = (0..k)
        .map(|i| {
            let d: T = f[(i, i)];
            let size = d.modulus();
            match d.im() == 0.0 || !size.is_finite() {
                true => T::one(),
                false => {
                    // The last column of a square matrix has nothing below its diagonal, so
                    // faer did not reflect it.
                    let last = i + 1 == m;
                    let size = size.copysign(if last { -d.re() } else { d.re() });
                    T::parts(d.re() / size, -d.im() / size)
                }
            }
        })
        .collect();
    let r = Mat::from_fn(rows, n, |i, j| match i.cmp(&j) {
        std::cmp::Ordering::Greater => T::zero(),
        std::cmp::Ordering::Equal => T::parts((turns[i] * f[(i, i)]).re(), 0.0),
        std::cmp::Ordering::Less => turns[i] * f[(i, j)],
    });
    let q = (!options.r_only).then(|| {
        let mut q = Mat::from_fn(m, rows, |i, j| if i == j { T::one() } else { T::zero() });
        if k > 0 {
            let mut mem = MemBuffer::new(
                householder::apply_block_householder_sequence_on_the_left_in_place_scratch::<T>(
                    m, block, rows,
                ),
            );
            householder::apply_block_householder_sequence_on_the_left_in_place_with_conj(
                f.as_ref().subcols(0, k),
                coeff.as_ref(),
                Conj::No,
                q.as_mut(),
                par,
                MemStack::new(&mut mem),
            );
        }
        for (j, turn) in turns.iter().enumerate().filter(|t| *t.1 != T::one()) {
            for x in q.col_as_slice_mut(j) {
                *x *= turn.conj();
            }
        }
        q
    });
    (q, r, order)
}

/// Which singular vectors to compute.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Vectors {
    No,
    Thin,
    Full,
}

/// `u`, `s` in descending order and `v` (not its adjoint).
pub(crate) type SvdParts<T> = (Mat<T>, Vec<<T as Field>::RealPart>, Mat<T>);

pub(crate) fn svd_one<T: Field>(
    a: MatRef<'_, T>,
    vectors: Vectors,
    par: Par,
) -> Result<SvdParts<T>> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let columns = |rows| match vectors {
        Vectors::Full => rows,
        _ => k,
    };
    if k == 0 {
        let eye = |rows| {
            Mat::from_fn(rows, columns(rows), |i, j| {
                if i == j { T::one() } else { T::zero() }
            })
        };
        return Ok((eye(m), Vec::new(), eye(n)));
    }
    let fail = || no_convergence("SVD");
    let (a, e) = scaled(owned(a)).ok_or_else(fail)?;
    let mut s = vec![T::zero(); k];
    let (job, mut u, mut v) = match vectors {
        Vectors::No => (ComputeSvdVectors::No, Mat::new(), Mat::new()),
        Vectors::Thin => (ComputeSvdVectors::Thin, Mat::zeros(m, k), Mat::zeros(n, k)),
        Vectors::Full => (ComputeSvdVectors::Full, Mat::zeros(m, m), Mat::zeros(n, n)),
    };
    let want = vectors != Vectors::No;
    let mut mem = MemBuffer::new(fsvd::svd_scratch::<T>(
        m,
        n,
        job,
        job,
        par,
        Default::default(),
    ));
    fsvd::svd(
        a.as_ref(),
        DiagMut::from_slice_mut(&mut s),
        want.then(|| u.as_mut()),
        want.then(|| v.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .map_err(|_| fail())?;
    Ok((u, unscale(&s, e), v))
}

/// Appends the adjoint of `m`, row by row.
fn push_adjoint<T: Field>(out: &mut Vec<T>, m: MatRef<'_, T>) {
    let start = out.len();
    push(out, m.transpose());
    for x in &mut out[start..] {
        *x = x.conj();
    }
}

/// `scipy.linalg.svd`: `u`, the singular values `s` in descending order and `vh`, with
/// `a = u @ diag(s) @ vh`. `u` and `vh` are square if `full_matrices`, else they have
/// `min(m, n)` columns and rows.
pub fn svd(a: &Array, full_matrices: bool) -> Result<(Array, Array, Array)> {
    let (batch, m, n) = matrices(a)?;
    let k = m.min(n);
    let vectors = if full_matrices {
        Vectors::Full
    } else {
        Vectors::Thin
    };
    let count: usize = batch.iter().product();
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let (mut u, mut s, mut vh) = (Vec::new(), Vec::new(), Vec::new());
        par::with(k, |par| {
            (0..count).try_for_each(|i| {
                let (us, ss, vs) = svd_one(view(&av[i * m * n..][..m * n], m, n), vectors, par)?;
                push(&mut u, us.as_ref());
                s.extend(ss);
                push_adjoint(&mut vh, vs.as_ref());
                Ok(())
            })
        })?;
        let columns = |rows| if full_matrices { rows } else { k };
        Ok((
            store(u, &[batch, &[m, columns(m)]].concat())?,
            store(s, &[batch, &[k]].concat())?,
            store(vh, &[batch, &[columns(n), n]].concat())?,
        ))
    })
}

/// `scipy.linalg.svdvals`: the singular values in descending order.
pub fn svdvals(a: &Array) -> Result<Array> {
    let (batch, m, n) = matrices(a)?;
    let count: usize = batch.iter().product();
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let mut s = Vec::new();
        par::with(m.min(n), |par| {
            (0..count).try_for_each(|i| {
                s.extend(svd_one(view(&av[i * m * n..][..m * n], m, n), Vectors::No, par)?.1);
                Ok(())
            })
        })?;
        store(s, &[batch, &[m.min(n)]].concat())
    })
}

/// Which generalized eigenvalue problem [`eigh_with`] solves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Problem {
    /// `a @ v = w * b @ v`, with `v.conj().T @ b @ v = 1`
    #[default]
    AvBv,
    /// `a @ b @ v = w * v`, with `v.conj().T @ b @ v = 1`
    ABv,
    /// `b @ a @ v = w * v`, with `v.conj().T @ inv(b) @ v = 1`
    BAv,
}

/// Which eigenvalues [`eigh_with`] gives. All are computed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Subset {
    /// All of them.
    #[default]
    All,
    /// Those from the first to the second index, both included, in ascending order.
    Index(usize, usize),
    /// Those above the first number, up to and including the second.
    Value(f64, f64),
}

/// How [`eigh_with`] works.
#[derive(Clone, Copy, Debug)]
pub struct EighOptions {
    /// Read the lower triangles, not the upper ones.
    pub lower: bool,
    /// Leave out the eigenvectors.
    pub values_only: bool,
    /// The problem to solve, if there is a `b`.
    pub problem: Problem,
    /// The eigenvalues to give.
    pub subset: Subset,
}

impl Default for EighOptions {
    fn default() -> Self {
        EighOptions {
            lower: true,
            values_only: false,
            problem: Problem::default(),
            subset: Subset::default(),
        }
    }
}

/// The result of [`eigh_with`].
#[derive(Clone, Debug)]
pub struct Eigh {
    /// The eigenvalues in ascending order, real, `(..., k)`.
    pub w: Array,
    /// The eigenvectors in the columns, `(..., n, k)`, unless `values_only`.
    pub v: Option<Array>,
}

/// `scipy.linalg.eigh`: the eigenvalues in ascending order and the orthonormal eigenvectors, in
/// columns, of a symmetric or Hermitian matrix, of which the lower triangle is read.
pub fn eigh(a: &Array) -> Result<(Array, Array)> {
    let e = eigh_with(a, None, EighOptions::default())?;
    Ok((e.w, e.v.expect("asked for")))
}

/// Eigenvalues and eigenvectors.
type EighParts<T> = (Vec<<T as Field>::RealPart>, Option<Mat<T>>);

pub(super) fn eigh_one<T: Field>(a: Mat<T>, vectors: bool, par: Par) -> Result<EighParts<T>> {
    let n = a.nrows();
    let fail = || no_convergence("Eigenvalues");
    let (mut a, e) = scaled(a).ok_or_else(fail)?;
    let mut w = vec![T::zero(); n];
    if !vectors && n > 1 {
        let size = plain::recommended_block_size::<T>(n, n);
        let mut factors = Mat::<T>::zeros(size, n - 1);
        let mut mem = MemBuffer::new(tridiag::tridiag_in_place_scratch::<T>(
            n,
            par,
            Default::default(),
        ));
        tridiag::tridiag_in_place(
            a.as_mut(),
            factors.as_mut(),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        );
        let mut d: Vec<f64> = (0..n).map(|i| a[(i, i)].re()).collect();
        let mut beside: Vec<f64> = (1..n).map(|i| a[(i, i - 1)].modulus()).collect();
        if !tridiagonal_values(&mut d, &mut beside) {
            return Err(fail());
        }
        let w: Vec<T> = d.into_iter().map(|d| T::parts(d, 0.0)).collect();
        return Ok((unscale(&w, e), None));
    }
    let mut v = vectors.then(|| Mat::zeros(n, n));
    let job = if vectors {
        ComputeEigenvectors::Yes
    } else {
        ComputeEigenvectors::No
    };
    let mut mem = MemBuffer::new(evd::self_adjoint_evd_scratch::<T>(
        n,
        job,
        par,
        Default::default(),
    ));
    evd::self_adjoint_evd(
        a.as_ref(),
        DiagMut::from_slice_mut(&mut w),
        v.as_mut().map(|v| v.as_mut()),
        par,
        MemStack::new(&mut mem),
        Default::default(),
    )
    .map_err(|_| fail())?;
    Ok((unscale(&w, e), v))
}

/// [`eigh`] with options, and for generalized problems with a positive definite `b`.
pub fn eigh_with(a: &Array, b: Option<&Array>, options: EighOptions) -> Result<Eigh> {
    let (a_batch, n) = square(a)?;
    let mut batch = a_batch.to_vec();
    if let Some(b) = b {
        let (b_batch, m) = square(b)?;
        if m != n {
            return Err(Error::Value(format!(
                "wrong b dimensions {}, should be {}",
                shape_text(b.shape()),
                shape_text(a.shape())
            )));
        }
        batch = broadcast_shapes(a_batch, b_batch)?.to_vec();
    }
    match options.subset {
        Subset::Index(lo, hi) if lo > hi || hi >= n => {
            return Err(Error::Value(format!(
                "Requested eigenvalue indices are not valid. Valid range is [0, {}] and start <= \
                 end, but start={lo}, end={hi} is given",
                n as i64 - 1
            )));
        }
        Subset::Value(lo, hi) if lo.is_nan() || hi.is_nan() || lo >= hi => {
            return Err(Error::Value(format!(
                "Requested eigenvalue bounds are not valid. Valid range is (-inf, inf) and low < \
                 high, but low={lo}, high={hi} is given"
            )));
        }
        _ => {}
    }
    let count: usize = batch.iter().product();
    let shape = [&batch[..], &[n, n]].concat();
    let inputs: Vec<&Array> = [Some(a), b].into_iter().flatten().collect();
    with_field!(work_dtype(&inputs)?, T => {
        let av = lend::<T>(a, &shape)?;
        let bv = b.map(|b| lend::<T>(b, &shape)).transpose()?;
        let (mut w, mut v) = (Vec::new(), Vec::new());
        let mut kept = SameCount::default();
        par::with(n, |par| {
            for i in 0..count {
                let read = |x: &[T]| mirrored(view(&x[i * n * n..][..n * n], n, n), options.lower, true);
                let mut a = read(&av);
                let l = match &bv {
                    Some(bv) if n > 0 => Some(cholesky(read(bv), par).map_err(|k| {
                        Error::LinAlg(format!(
                            "The leading minor of order {k} of B is not positive definite. The \
                             factorization of B could not be completed and no eigenvalues or \
                             eigenvectors were computed."
                        ))
                    })?),
                    _ => None,
                };
                if let Some(l) = &l {
                    a = standard(a, l, options.problem, par);
                }
                let (values, vectors) = match n {
                    0 => (Vec::new(), None),
                    _ => eigh_one(a, !options.values_only, par)?,
                };
                let keep: Vec<usize> = (0..n)
                    .filter(|&j| match options.subset {
                        Subset::All => true,
                        Subset::Index(lo, hi) => (lo..=hi).contains(&j),
                        Subset::Value(lo, hi) => values[j].re() > lo && values[j].re() <= hi,
                    })
                    .collect();
                kept.add(keep.len())?;
                w.extend(keep.iter().map(|&j| values[j]));
                if let Some(vectors) = vectors {
                    let mut x = Mat::from_fn(n, keep.len(), |i, j| vectors[(i, keep[j])]);
                    match (&l, options.problem) {
                        (None, _) => {}
                        (Some(l), Problem::BAv) => {
                            let l = triangle(l);
                            let mut out = Mat::zeros(n, keep.len());
                            matmul(&mut out, Accum::Replace, &l, &x, T::one(), par);
                            x = out;
                        }
                        (Some(l), _) => {
                            solve_triangular(l.as_ref(), true, false, Trans::Adjoint, x.as_mut(), par)
                        }
                    }
                    push(&mut v, x.as_ref());
                }
            }
            Ok(())
        })?;
        let k = kept.0.unwrap_or(match options.subset {
            Subset::Index(lo, hi) => hi - lo + 1,
            _ => n,
        });
        Ok(Eigh {
            w: store(w, &[&batch[..], &[k]].concat())?,
            v: (!options.values_only)
                .then(|| store(v, &[&batch[..], &[n, k]].concat()))
                .transpose()?,
        })
    })
}

/// The matrix without the garbage above its lower triangle.
fn triangle<T: Field>(l: &Mat<T>) -> Mat<T> {
    Mat::from_fn(l.nrows(), l.ncols(), |i, j| {
        if i >= j { l[(i, j)] } else { T::zero() }
    })
}

/// The Hermitian matrix with the eigenvalues of the generalized problem, for `b = l @ l^H`.
fn standard<T: Field>(a: Mat<T>, l: &Mat<T>, problem: Problem, par: Par) -> Mat<T> {
    let n = a.nrows();
    let c = match problem {
        Problem::AvBv => {
            // l^-1 @ a @ l^-H, whose second half is the first on the adjoint.
            let mut half = a;
            solve_triangular(l.as_ref(), true, false, Trans::No, half.as_mut(), par);
            let mut c = owned(half.transpose());
            for j in 0..n {
                for x in c.col_as_slice_mut(j) {
                    *x = x.conj();
                }
            }
            solve_triangular(l.as_ref(), true, false, Trans::No, c.as_mut(), par);
            c
        }
        Problem::ABv | Problem::BAv => {
            let l = triangle(l);
            let (mut half, mut c) = (Mat::zeros(n, n), Mat::zeros(n, n));
            matmul(&mut half, Accum::Replace, &a, &l, T::one(), par);
            matmul(&mut c, Accum::Replace, l.adjoint(), &half, T::one(), par);
            c
        }
    };
    // Exactly Hermitian again.
    mirrored(c.as_ref(), true, true)
}

/// Checks that every matrix of a stack gives as many results.
#[derive(Default)]
struct SameCount(Option<usize>);

impl SameCount {
    fn add(&mut self, n: usize) -> Result<()> {
        match *self.0.get_or_insert(n) == n {
            true => Ok(()),
            false => Err(Error::Value(
                "the matrices of the stack give results of different sizes".into(),
            )),
        }
    }
}

/// The result of [`eig`]. Everything is complex.
#[derive(Clone, Debug)]
pub struct Eig {
    /// The eigenvalues, `(..., n)`, in no particular order.
    pub w: Array,
    /// The left eigenvectors in the columns, `vl.conj().T @ a = diag(w) @ vl.conj().T`.
    pub vl: Option<Array>,
    /// The right eigenvectors in the columns, `a @ vr = vr @ diag(w)`.
    pub vr: Option<Array>,
}

/// `scipy.linalg.eig`: the eigenvalues of a square matrix, and its `left` and `right`
/// eigenvectors, with norm 1 and a real largest element.
pub fn eig(a: &Array, left: bool, right: bool) -> Result<Eig> {
    let (batch, n) = square(a)?;
    with_field!(work_dtype(&[a])?, T => {
        type C = <T as Field>::Complexified;
        let av = lend::<T>(a, a.shape())?;
        let (mut w, mut vl, mut vr) = (Vec::new(), Vec::<C>::new(), Vec::<C>::new());
        let fail = || no_convergence("Eigenvalues");
        par::with(n, |par| {
            for a in av.chunks_exact((n * n).max(1)) {
                let (a, e) = scaled(owned(view(a, n, n))).ok_or_else(fail)?;
                let (ws, l, r) = T::eig(a.as_ref(), left, right, par).ok_or_else(fail)?;
                w.extend(ws.iter().map(|x| C::parts(pow2(x.re(), -e), pow2(x.im(), -e))));
                l.inspect(|v| push(&mut vl, normalized(v).as_ref()));
                r.inspect(|v| push(&mut vr, normalized(v).as_ref()));
            }
            Ok(())
        })?;
        Ok(Eig {
            w: store(w, &[batch, &[n]].concat())?,
            vl: left.then(|| store(vl, a.shape())).transpose()?,
            vr: right.then(|| store(vr, a.shape())).transpose()?,
        })
    })
}

/// The columns with norm 1, turned so that the largest element is real unless all are.
pub(super) fn normalized<T: Field>(v: &Mat<T>) -> Mat<T> {
    let mut v = v.clone();
    for j in 0..v.ncols() {
        let col = v.col_as_slice_mut(j);
        let big = col.iter().map(|x| x.modulus()).fold(0.0, f64::max);
        if big == 0.0 || !big.is_finite() {
            continue;
        }
        let norm = big
            * col
                .iter()
                .map(|x| (x.modulus() / big).powi(2))
                .sum::<f64>()
                .sqrt();
        let mut turn = T::parts(1.0 / norm, 0.0);
        if col.iter().any(|x| x.im() != 0.0) {
            let at = (0..col.len())
                .find(|&i| col[i].modulus() == big)
                .unwrap_or(0);
            let top = col[at].conj();
            turn = T::parts(top.re() / big / norm, top.im() / big / norm);
            for x in col.iter_mut() {
                *x *= turn;
            }
            col[at] = T::parts(col[at].re(), 0.0);
        } else {
            for x in col.iter_mut() {
                *x *= turn;
            }
        }
    }
    v
}

/// The result of [`lstsq`].
#[derive(Clone, Debug)]
pub struct Lstsq {
    /// The solution of the smallest norm, `(..., n)` or `(..., n, k)`.
    pub x: Array,
    /// The squared norm of `b - a @ x` for each column of `b`, NaN where the rank is below `n`.
    /// Empty along the last axis if `m <= n`.
    pub residuals: Array,
    /// How many singular values count, for each matrix of the stack.
    pub rank: Array,
    /// The singular values of `a`.
    pub s: Array,
}

/// `scipy.linalg.lstsq`: the `x` that minimizes the norm of `b - a @ x`. Singular values up to
/// `cond` times the largest count as 0; `None` is the precision of the dtype.
pub fn lstsq(a: &Array, b: &Array, cond: Option<f64>) -> Result<Lstsq> {
    let (a_batch, m, n) = matrices(a)?;
    let (b_batch, bm, nrhs, vector) = match b.shape() {
        [] => return Err(Error::Value("b must have at least one dimension".into())),
        [m] => (&[][..], *m, 1, true),
        [batch @ .., m, k] => (batch, *m, *k, false),
    };
    if bm != m {
        return Err(Error::Value(format!(
            "Shape mismatch: a and b should have the same number of rows ({m} != {bm})."
        )));
    }
    let batch = broadcast_shapes(a_batch, b_batch)?.to_vec();
    let count: usize = batch.iter().product();
    let k = m.min(n);
    let with = |core: &[usize]| [&batch[..], core].concat();
    let columns: &[usize] = if vector { &[] } else { &[nrhs] };
    with_field!(work_dtype(&[a, b])?, T => {
        let av = lend::<T>(a, &with(&[m, n]))?;
        let bv = lend::<T>(b, &[&with(&[m])[..], columns].concat())?;
        let cond = cond.unwrap_or(2.0 * T::EPS);
        let (mut x, mut residuals) = (Vec::<T>::new(), Vec::<T>::new());
        let (mut rank, mut s) = (Vec::new(), Vec::new());
        par::with(k, |par| {
            (0..count).try_for_each(|i| {
                let a = view(&av[i * m * n..][..m * n], m, n);
                let b = view(&bv[i * m * nrhs..][..m * nrhs], m, nrhs);
                // ponytail: a QR first would do for matrices of full rank, in a third of the time.
                let (u, ss, v) = svd_one(a, Vectors::Thin, par)?;
                let top = ss.first().map_or(0.0, |s| s.re());
                let r = ss.iter().filter(|s| s.re() > cond * top).count();
                let mut c = Mat::<T>::zeros(k, nrhs);
                matmul(&mut c, Accum::Replace, u.adjoint(), b, T::one(), par);
                if m > n {
                    // What is left of b outside the range of a.
                    let mut left = owned(b);
                    matmul(&mut left, Accum::Add, &u, &c, -T::one(), par);
                    residuals.extend((0..nrhs).map(|j| {
                        let sum = left.col_as_slice(j).iter().map(|x| x.modulus().powi(2)).sum();
                        T::parts(if r < n { f64::NAN } else { sum }, 0.0)
                    }));
                }
                for j in 0..nrhs {
                    for (i, x) in c.col_as_slice_mut(j).iter_mut().enumerate() {
                        *x = match i < r {
                            true => T::parts(x.re() / ss[i].re(), x.im() / ss[i].re()),
                            false => T::zero(),
                        };
                    }
                }
                let mut out = Mat::zeros(n, nrhs);
                matmul(&mut out, Accum::Replace, &v, &c, T::one(), par);
                push(&mut x, out.as_ref());
                s.extend(ss);
                rank.push(r as i64);
                Ok(())
            })
        })?;
        let residual_shape = if m > n { with(columns) } else { with(&[0]) };
        Ok(Lstsq {
            x: store(x, &[&with(&[n])[..], columns].concat())?,
            residuals: store(residuals, &residual_shape)?,
            rank: Array::from_vec(rank, &batch)?,
            s: store(s, &with(&[k]))?,
        })
    })
}

/// The limit above which singular values count: `atol + rtol * largest`, where `rtol` is the
/// larger side times the precision by default.
fn cutoff<T: Field>(
    largest: f64,
    side: usize,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<f64> {
    let (atol, rtol) = (
        atol.unwrap_or(0.0),
        rtol.unwrap_or(side as f64 * 2.0 * T::EPS),
    );
    if atol < 0.0 || rtol < 0.0 {
        return Err(Error::Value(
            "atol and rtol values must be positive.".into(),
        ));
    }
    Ok(atol + rtol * largest)
}

/// `left @ diag(1 / d) @ right^H` over the columns where `keep`.
fn inverse_product<T: Field>(
    left: &Mat<T>,
    d: &[T::RealPart],
    right: &Mat<T>,
    keep: &[usize],
    par: Par,
) -> Mat<T> {
    let l = Mat::from_fn(left.nrows(), keep.len(), |i, j| {
        let (x, d) = (left[(i, keep[j])], d[keep[j]].re());
        T::parts(x.re() / d, x.im() / d)
    });
    let r = Mat::from_fn(right.nrows(), keep.len(), |i, j| right[(i, keep[j])]);
    let mut out = Mat::zeros(left.nrows(), right.nrows());
    matmul(&mut out, Accum::Replace, &l, r.adjoint(), T::one(), par);
    out
}

/// `scipy.linalg.pinv`: the Moore-Penrose inverse and the rank of each matrix. Singular values up
/// to `atol + rtol * s[0]` count as 0; by default, `atol` is 0 and `rtol` is `max(m, n)` times the
/// precision of the dtype.
pub fn pinv(a: &Array, atol: Option<f64>, rtol: Option<f64>) -> Result<(Array, Array)> {
    let (batch, m, n) = matrices(a)?;
    let count: usize = batch.iter().product();
    with_field!(work_dtype(&[a])?, T => {
        cutoff::<T>(0.0, 0, atol, rtol)?;
        let av = lend::<T>(a, a.shape())?;
        let (mut out, mut rank) = (Vec::new(), Vec::new());
        par::with(m.min(n), |par| {
            (0..count).try_for_each(|i| {
                let (u, s, v) = svd_one(view(&av[i * m * n..][..m * n], m, n), Vectors::Thin, par)?;
                let top = s.first().map_or(0.0, |s| s.re());
                let limit = cutoff::<T>(top, m.max(n), atol, rtol)?;
                let keep: Vec<usize> = (0..s.len()).filter(|&i| s[i].re() > limit).collect();
                push(&mut out, inverse_product(&v, &s, &u, &keep, par).as_ref());
                rank.push(keep.len() as i64);
                Ok(())
            })
        })?;
        Ok((store(out, &[batch, &[n, m]].concat())?, Array::from_vec(rank, batch)?))
    })
}

/// `scipy.linalg.pinvh`: [`pinv`] of a symmetric or Hermitian matrix, of which one triangle is
/// read, from its eigenvalues.
pub fn pinvh(
    a: &Array,
    atol: Option<f64>,
    rtol: Option<f64>,
    lower: bool,
) -> Result<(Array, Array)> {
    let (batch, n) = square(a)?;
    with_field!(work_dtype(&[a])?, T => {
        cutoff::<T>(0.0, 0, atol, rtol)?;
        let av = lend::<T>(a, a.shape())?;
        let (mut out, mut rank) = (Vec::new(), Vec::new());
        par::with(n, |par| {
            av.chunks_exact((n * n).max(1)).try_for_each(|a| {
                let (w, v) = eigh_one(mirrored(view(a, n, n), lower, true), true, par)?;
                let v = v.expect("asked for");
                let top = w.iter().map(|w| w.modulus()).fold(0.0, f64::max);
                let limit = cutoff::<T>(top, n, atol, rtol)?;
                let keep: Vec<usize> = (0..n).filter(|&i| w[i].modulus() > limit).collect();
                push(&mut out, inverse_product(&v, &w, &v, &keep, par).as_ref());
                rank.push(keep.len() as i64);
                Ok(())
            })
        })?;
        if n == 0 {
            rank = vec![0; batch.iter().product()];
        }
        Ok((store(out, a.shape())?, Array::from_vec(rank, batch)?))
    })
}

/// An orthonormal basis of the range (or, if `null`, of the null space) of each matrix.
fn basis(a: &Array, rcond: Option<f64>, null: bool) -> Result<Array> {
    let (batch, m, n) = matrices(a)?;
    let count: usize = batch.iter().product();
    let (rows, vectors) = if null {
        (n, Vectors::Full)
    } else {
        (m, Vectors::Thin)
    };
    with_field!(work_dtype(&[a])?, T => {
        let av = lend::<T>(a, a.shape())?;
        let mut out = Vec::new();
        let mut columns = SameCount::default();
        par::with(m.min(n), |par| {
            (0..count).try_for_each(|i| {
                let (u, s, v) = svd_one(view(&av[i * m * n..][..m * n], m, n), vectors, par)?;
                let top = s.first().map_or(0.0, |s| s.re());
                let limit = top * rcond.unwrap_or(m.max(n) as f64 * 2.0 * T::EPS);
                let rank = s.iter().filter(|s| s.re() > limit).count();
                let q = match null {
                    true => v.as_ref().subcols(rank, n - rank),
                    false => u.as_ref().subcols(0, rank),
                };
                columns.add(q.ncols())?;
                push(&mut out, q);
                Ok(())
            })
        })?;
        store(out, &[batch, &[rows, columns.0.unwrap_or(0)]].concat())
    })
}

/// `scipy.linalg.orth`: an orthonormal basis of the range of `a`, in columns. Singular values up
/// to `rcond` times the largest count as 0.
pub fn orth(a: &Array, rcond: Option<f64>) -> Result<Array> {
    basis(a, rcond, false)
}

/// `scipy.linalg.null_space`: an orthonormal basis of the null space of `a`, in columns, with
/// `rcond` as for [`orth`].
pub fn null_space(a: &Array, rcond: Option<f64>) -> Result<Array> {
    basis(a, rcond, true)
}
