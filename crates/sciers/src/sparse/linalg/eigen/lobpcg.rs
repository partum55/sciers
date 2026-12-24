//! `scipy.sparse.linalg.lobpcg`, the locally optimal block preconditioned conjugate gradient method of A. V. Knyazev,
//! step by step as SciPy has it.

use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_lower_triangular_in_place_with_conj,
    solve_upper_triangular_in_place,
};
use faer::{Conj, Mat, MatRef, Par};
use numers::dtype::Item;
use numers::{Array, Error, Result, promote_types};

use super::{LinearOperator, array, dtype_of, inner, matrix, mul};
use crate::field::{Field, load, with_field};
use crate::linalg::{decomp, factor};

/// What takes the lines of progress of [`lobpcg`].
pub type Log<'a> = &'a mut dyn FnMut(&str) -> Result<()>;

/// How [`lobpcg`] works.
pub struct LobpcgOptions<'a> {
    /// The mass matrix `B` of `A x = w B x`, Hermitian positive definite.
    pub b: Option<&'a dyn LinearOperator>,
    /// The preconditioner `M`, an approximation of the inverse of `A`.
    pub m: Option<&'a dyn LinearOperator>,
    /// Constraints: the iterations stay `B`-orthogonal to the columns of `y`.
    pub y: Option<Array>,
    /// The norm of the residual to reach; `n sqrt(eps)` by default.
    pub tol: Option<f64>,
    /// 20 by default.
    pub maxiter: Option<usize>,
    /// The largest eigenvalues, else the smallest.
    pub largest: bool,
    /// Restart when the residuals jump `2^restart_control` times above the smallest.
    pub restart_control: i32,
    /// Called with a line of progress after each step; also checks that the Gram matrices are Hermitian.
    pub log: Option<Log<'a>>,
}

impl Default for LobpcgOptions<'_> {
    fn default() -> Self {
        LobpcgOptions {
            b: None,
            m: None,
            y: None,
            tol: None,
            maxiter: None,
            largest: true,
            restart_control: 20,
            log: None,
        }
    }
}

/// What [`lobpcg`] found.
#[derive(Clone, Debug)]
pub struct Lobpcg {
    /// The `k` eigenvalues, the largest first if `largest`, else the smallest first.
    pub values: Array,
    /// Their vectors in the columns, `n x k`.
    pub vectors: Array,
    /// The eigenvalues of each step, from the first guess to the postprocessing.
    pub lambda_history: Vec<Vec<f64>>,
    /// The norms of the residuals of each step.
    pub residual_history: Vec<Vec<f64>>,
    /// What SciPy warns about, such as a tolerance that was not reached.
    pub warnings: Vec<String>,
}

/// `scipy.sparse.linalg.lobpcg`: the `k` largest or smallest eigenvalues of `A x = w B x` for a Hermitian `A`, from the
/// `n x k` first guess `x`. A problem with `n - y.ncols() < 5 k` is solved densely.
pub fn lobpcg(a: &dyn LinearOperator, x: &Array, options: LobpcgOptions<'_>) -> Result<Lobpcg> {
    let &[n, k] = x.shape() else {
        return Err(Error::Value("expected rank-2 array for argument X".into()));
    };
    if a.shape() != (n, n) || options.b.is_some_and(|b| b.shape() != (n, n)) {
        return Err(Error::Value(format!(
            "The shape {:?} of the matrix does not fit initial approximations of {n} rows",
            a.shape()
        )));
    }
    if n == 0 || k == 0 {
        return Err(Error::Value("X must not be empty".into()));
    }
    // The dtype of the iterates: that of `x`, complex or wider if the operators are.
    let mut dtype = dtype_of(&Dtype(x))?;
    for o in [Some(a), options.b].into_iter().flatten() {
        let of = dtype_of(o)?;
        if of.is_complex() || !o.dtype().is_integer() && !o.dtype().is_bool() {
            dtype = promote_types(dtype, of)?;
        }
    }
    with_field!(dtype, T => lobpcg_impl::<T>(a, x, n, k, options))
}

/// An array taken as an operator, for its dtype.
struct Dtype<'a>(&'a Array);

impl LinearOperator for Dtype<'_> {
    fn shape(&self) -> (usize, usize) {
        (0, 0)
    }
    fn dtype(&self) -> numers::DType {
        self.0.dtype()
    }
    fn matmul(&self, x: &Array) -> Result<Array> {
        Ok(x.clone())
    }
}

/// `A X`.
fn block<T: Field>(a: &dyn LinearOperator, x: &Mat<T>) -> Result<Mat<T>> {
    let y = a.matmul(&array(x.as_ref())?)?;
    matrix(&y, a.shape().0, x.ncols())
}

fn columns<T: Field>(a: &Mat<T>, which: &[usize]) -> Mat<T> {
    Mat::from_fn(a.nrows(), which.len(), |i, j| a[(i, which[j])])
}

fn scaled_columns<T: Field>(a: &Mat<T>, w: &[f64]) -> Mat<T> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * T::parts(w[j], 0.0))
}

fn add<T: Field>(a: &Mat<T>, b: &Mat<T>, sign: f64) -> Mat<T> {
    let sign = T::parts(sign, 0.0);
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + sign * b[(i, j)])
}

fn norms<T: Field>(a: &Mat<T>) -> Vec<f64> {
    (0..a.ncols())
        .map(|j| super::super::nrm2(a.col_as_slice(j)))
        .collect()
}

/// The blocks of a symmetric matrix of blocks, of which the upper triangle is given row by row.
fn assemble<T: Field>(blocks: &[&[&Mat<T>]]) -> Mat<T> {
    let sizes: Vec<usize> = blocks[0].iter().map(|b| b.ncols()).collect();
    let total: usize = sizes.iter().sum();
    let mut out = Mat::zeros(total, total);
    let mut at = 0;
    for (i, row) in blocks.iter().enumerate() {
        // Row `i` starts at the diagonal.
        let mut column = at;
        for b in &row[i..] {
            for c in 0..b.ncols() {
                for r in 0..b.nrows() {
                    out[(at + r, column + c)] = b[(r, c)];
                    out[(column + c, at + r)] = b[(r, c)].conj();
                }
            }
            column += b.ncols();
        }
        at += sizes[i];
    }
    out
}

/// The eigenvalues of the pencil `(a, b)` of Hermitian matrices, and their vectors.
fn pencil<T: Field>(a: &Mat<T>, b: Option<&Mat<T>>) -> Result<(Vec<f64>, Mat<T>)> {
    let n = a.ncols();
    let e = decomp::eigh_with(
        &array(a.as_ref())?,
        b.map(|b| array(b.as_ref())).transpose()?.as_ref(),
        decomp::EighOptions::default(),
    )?;
    let w = load::<T::RealPart>(&e.w, &[n])?;
    let v = e.v.expect("asked for");
    Ok((w.into_iter().map(Field::re).collect(), matrix(&v, n, n)?))
}

/// The indices of the `num` wanted values.
fn wanted(values: &[f64], num: usize, largest: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    if largest {
        order.reverse();
    }
    order.truncate(num);
    order
}

/// The lower factor `l` of `v^H bv = l l^H`; `v` and `bv` become `v l^-H` and `bv l^-H`, `B`-orthonormal. `None` if the
/// columns are not independent.
fn orthonormalize<T: Field>(v: &mut Mat<T>, bv: &mut Mat<T>) -> Option<Mat<T>> {
    let gram = inner(v.as_ref(), bv.as_ref());
    let l = factor::cholesky(gram, Par::Seq).ok()?;
    over(v, l.as_ref());
    over(bv, l.as_ref());
    Some(l)
}

/// `x l^-H` in place.
fn over<T: Field>(x: &mut Mat<T>, l: MatRef<'_, T>) {
    // `y l^H = x` is `conj(l) y^T = x^T`.
    solve_lower_triangular_in_place_with_conj(l, Conj::Yes, x.as_mut().transpose_mut(), Par::Seq);
}

/// Takes from `v` its part along the constraints `y`: `v - y (y^H B y)^-1 (B y)^H v`.
fn constrain<T: Field>(v: &mut Mat<T>, l: &Mat<T>, y: &Mat<T>, by: &Mat<T>) {
    let mut c = inner(by.as_ref(), v.as_ref());
    solve_lower_triangular_in_place(l.as_ref(), c.as_mut(), Par::Seq);
    let upper = l.adjoint().to_owned();
    solve_upper_triangular_in_place(upper.as_ref(), c.as_mut(), Par::Seq);
    *v = add(v, &mul(y.as_ref(), c.as_ref()), -1.0);
}

fn check_hermitian<T: Field>(m: &Mat<T>, name: &str, warnings: &mut Vec<String>) {
    let skew = Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)] - m[(j, i)].conj());
    let skew = crate::field::norm1(&skew);
    let eps = 20.0 * T::EPS;
    let tol = eps.max(eps * crate::field::norm1(m));
    if skew > tol {
        warnings.push(format!(
            "Matrix {name} of the type {} is not Hermitian: condition: {skew} < {tol} fails.",
            T::Item::DTYPE
        ));
    }
}

/// The dense solution of a small problem.
fn dense<T: Field>(
    a: &dyn LinearOperator,
    n: usize,
    k: usize,
    options: &LobpcgOptions<'_>,
) -> Result<Lobpcg> {
    if options.y.is_some() {
        return Err(Error::NotImplemented(
            "constraints in the dense eigensolver of small problems",
        ));
    }
    let identity = factor::identity::<T>(n);
    let full = block(a, &identity)?;
    let b = options.b.map(|b| block(b, &identity)).transpose()?;
    let (w, v) = pencil(&full, b.as_ref())?;
    let order = wanted(&w, k.min(n), options.largest);
    let values: Vec<f64> = order.iter().map(|&i| w[i]).collect();
    Ok(Lobpcg {
        values: real_array::<T>(&values)?,
        vectors: array(columns(&v, &order).as_ref())?,
        lambda_history: Vec::new(),
        residual_history: Vec::new(),
        warnings: Vec::new(),
    })
}

fn real_array<T: Field>(values: &[f64]) -> Result<Array> {
    let w: Vec<<T::RealPart as Field>::Item> = values
        .iter()
        .map(|&x| <T::RealPart as Field>::parts(x, 0.0).item())
        .collect();
    let n = w.len();
    Array::from_vec(w, &[n])
}

/// The search directions of a step, and `A` and `B` times them.
struct Directions<T: Field> {
    v: Mat<T>,
    av: Mat<T>,
    bv: Mat<T>,
}

impl<T: Field> Directions<T> {
    fn columns(&self, which: &[usize]) -> Self {
        Directions {
            v: columns(&self.v, which),
            av: columns(&self.av, which),
            bv: columns(&self.bv, which),
        }
    }
}

fn lobpcg_impl<T: Field>(
    a: &dyn LinearOperator,
    x: &Array,
    n: usize,
    k: usize,
    mut options: LobpcgOptions<'_>,
) -> Result<Lobpcg> {
    let size_y = options.y.as_ref().map_or(0, |y| y.shape()[1]);
    if n.saturating_sub(size_y) < 5 * k {
        return dense::<T>(a, n, k, &options);
    }
    let largest = options.largest;
    let maxiter = options.maxiter.unwrap_or(20);
    let eps = 2.0 * T::EPS;
    let tol = match options.tol {
        Some(tol) if tol > 0.0 => tol,
        _ => eps.sqrt() * n as f64,
    };
    let verbose = options.log.is_some();
    let mut warnings = Vec::new();
    let b = options.b;
    // `B V`, or `V` itself.
    let times_b = |v: &Mat<T>| b.map_or_else(|| Ok(v.clone()), |b| block(b, v));

    let mut x = matrix::<T>(x, n, k)?;
    let constraints = match &options.y {
        Some(y) => {
            let y = matrix::<T>(y, n, size_y)?;
            let by = times_b(&y)?;
            let gram = inner(y.as_ref(), by.as_ref());
            let l = factor::cholesky(gram, Par::Seq)
                .map_err(|_| Error::Value("Linearly dependent constraints".into()))?;
            constrain(&mut x, &l, &y, &by);
            Some((l, y, by))
        }
        None => None,
    };

    let mut bx = times_b(&x)?;
    if orthonormalize(&mut x, &mut bx).is_none() {
        return Err(Error::Value(
            "Linearly dependent initial approximations".into(),
        ));
    }
    let mut ax = block(a, &x)?;

    let (w, v) = pencil(&inner(x.as_ref(), ax.as_ref()), None)?;
    let order = wanted(&w, k, largest);
    let mut lambda: Vec<f64> = order.iter().map(|&i| w[i]).collect();
    let mut lambda_history = vec![lambda.clone()];
    let mut residual_history = Vec::new();
    let v = columns(&v, &order);
    x = mul(x.as_ref(), v.as_ref());
    ax = mul(ax.as_ref(), v.as_ref());
    bx = mul(bx.as_ref(), v.as_ref());

    let mut best = x.clone();
    let mut best_iteration = maxiter;
    let mut smallest = f64::MAX;
    let mut active = vec![true; k];
    let mut p: Option<Directions<T>> = None;
    let mut restart;
    let mut forced_restart = false;
    let mut explicit = false;
    let mut iteration = 0;
    loop {
        let r = add(&ax, &scaled_columns(&bx, &lambda), -1.0);
        let residuals = norms(&r);
        residual_history.push(residuals.clone());
        let residual = residuals.iter().sum::<f64>() / k as f64;
        if residual < smallest {
            smallest = residual;
            best_iteration = iteration;
            best = x.clone();
        } else if residual > 2f64.powi(options.restart_control) * smallest {
            forced_restart = true;
            ax = block(a, &x)?;
            bx = times_b(&x)?;
        }
        for (active, &r) in active.iter_mut().zip(&residuals) {
            *active &= r > tol;
        }
        let act: Vec<usize> = (0..k).filter(|&i| active[i]).collect();
        let size = act.len();
        if let Some(log) = &mut options.log {
            log(&format!(
                "iteration {iteration}\ncurrent block size: {size}\neigenvalue(s):\n{lambda:?}\nresidual norm(s):\n{residuals:?}"
            ))?;
        }
        if size == 0 {
            break;
        }

        let mut w = columns(&r, &act);
        if let Some(m) = options.m {
            w = block(m, &w)?;
        }
        if let Some((l, y, by)) = &constraints {
            constrain(&mut w, l, y, by);
        }
        // Against the current block, then among themselves.
        let c = inner(bx.as_ref(), w.as_ref());
        w = add(&w, &mul(x.as_ref(), c.as_ref()), -1.0);
        let mut bw = times_b(&w)?;
        if orthonormalize(&mut w, &mut bw).is_none() {
            if verbose {
                warnings.push("Cholesky has failed.".into());
            }
            warnings.push(format!(
                "Failed at iteration {iteration} with accuracies {residuals:?}\n not reaching the requested tolerance {tol}."
            ));
            break;
        }
        let aw = block(a, &w)?;

        restart = true;
        let mut kept = None;
        if let Some(p) = &p {
            let mut d = p.columns(&act);
            if let Some(l) = orthonormalize(&mut d.v, &mut d.bv) {
                over(&mut d.av, l.as_ref());
                restart = forced_restart;
                kept = Some(d);
            } else if verbose {
                warnings.push("Cholesky has failed.".into());
            }
        }

        // The Rayleigh-Ritz procedure on the block, the residuals and the directions.
        let worst = residuals.iter().copied().fold(0.0, f64::max);
        let threshold = if T::EPS > 1e-12 { 1.0 } else { eps.sqrt() };
        explicit = explicit || worst <= threshold;
        let symmetrized = |m: Mat<T>| {
            let half = T::parts(0.5, 0.0);
            Mat::from_fn(m.nrows(), m.ncols(), |i, j| {
                (m[(i, j)] + m[(j, i)].conj()) * half
            })
        };
        let diagonal = |d: &[f64]| {
            Mat::<T>::from_fn(d.len(), d.len(), |i, j| {
                T::parts(if i == j { d[i] } else { 0.0 }, 0.0)
            })
        };
        let xaw = inner(x.as_ref(), aw.as_ref());
        let mut waw = inner(w.as_ref(), aw.as_ref());
        let (xax, xbx, wbw, xbw) = if explicit {
            waw = symmetrized(waw);
            (
                symmetrized(inner(x.as_ref(), ax.as_ref())),
                inner(x.as_ref(), bx.as_ref()),
                inner(w.as_ref(), bw.as_ref()),
                inner(x.as_ref(), bw.as_ref()),
            )
        } else {
            (
                diagonal(&lambda),
                diagonal(&vec![1.0; k]),
                diagonal(&vec![1.0; size]),
                Mat::zeros(k, size),
            )
        };

        let mut solved = None;
        if !restart && let Some(d) = &kept {
            let xap = inner(x.as_ref(), d.av.as_ref());
            let wap = inner(w.as_ref(), d.av.as_ref());
            let mut pap = inner(d.v.as_ref(), d.av.as_ref());
            let xbp = inner(x.as_ref(), d.bv.as_ref());
            let wbp = inner(w.as_ref(), d.bv.as_ref());
            let pbp = if explicit {
                pap = symmetrized(pap);
                inner(d.v.as_ref(), d.bv.as_ref())
            } else {
                diagonal(&vec![1.0; size])
            };
            // The lower triangles of the diagonal blocks are those that count.
            let empty = Mat::zeros(0, 0);
            let gram_a = assemble(&[
                &[&xax, &xaw, &xap],
                &[&empty, &waw, &wap],
                &[&empty, &empty, &pap],
            ]);
            let gram_b = assemble(&[
                &[&xbx, &xbw, &xbp],
                &[&empty, &wbw, &wbp],
                &[&empty, &empty, &pbp],
            ]);
            if verbose {
                check_hermitian(&gram_a, "gramA", &mut warnings);
                check_hermitian(&gram_b, "gramB", &mut warnings);
            }
            match pencil(&gram_a, Some(&gram_b)) {
                Ok(found) => solved = Some(found),
                Err(e) => {
                    if verbose {
                        warnings.push(format!(
                            "eigh failed at iteration {iteration} \nwith error {e} causing a restart.\n"
                        ));
                    }
                    restart = true;
                }
            }
        }
        if solved.is_none() {
            restart = true;
            let empty = Mat::zeros(0, 0);
            let gram_a = assemble(&[&[&xax, &xaw], &[&empty, &waw]]);
            let gram_b = assemble(&[&[&xbx, &xbw], &[&empty, &wbw]]);
            if verbose {
                // Before it is made Hermitian by the assembly.
                check_hermitian(&inner(x.as_ref(), ax.as_ref()), "gramA", &mut warnings);
                check_hermitian(&gram_b, "gramB", &mut warnings);
            }
            match pencil(&gram_a, Some(&gram_b)) {
                Ok(found) => solved = Some(found),
                Err(e) => {
                    warnings.push(format!(
                        "eigh failed at iteration {iteration} with error\n{e}\n"
                    ));
                    break;
                }
            }
        }
        let (values, vectors) = solved.expect("solved or left the loop");
        let order = wanted(&values, k, largest);
        lambda = order.iter().map(|&i| values[i]).collect();
        let vectors = columns(&vectors, &order);
        lambda_history.push(lambda.clone());

        // The Ritz vectors, and the directions they moved in.
        let rows = |from: usize, count: usize| vectors.as_ref().subrows(from, count).to_owned();
        let (cx, cw) = (rows(0, k), rows(k, size));
        let mut step = Directions {
            v: mul(w.as_ref(), cw.as_ref()),
            av: mul(aw.as_ref(), cw.as_ref()),
            bv: mul(bw.as_ref(), cw.as_ref()),
        };
        if !restart && let Some(d) = &kept {
            let cp = rows(k + size, size);
            step.v = add(&step.v, &mul(d.v.as_ref(), cp.as_ref()), 1.0);
            step.av = add(&step.av, &mul(d.av.as_ref(), cp.as_ref()), 1.0);
            step.bv = add(&step.bv, &mul(d.bv.as_ref(), cp.as_ref()), 1.0);
        }
        x = add(&mul(x.as_ref(), cx.as_ref()), &step.v, 1.0);
        ax = add(&mul(ax.as_ref(), cx.as_ref()), &step.av, 1.0);
        bx = add(&mul(bx.as_ref(), cx.as_ref()), &step.bv, 1.0);
        p = Some(step);

        if iteration >= maxiter {
            break;
        }
        iteration += 1;
    }

    let r = add(&ax, &scaled_columns(&bx, &lambda), -1.0);
    let residuals = norms(&r);
    lambda_history.push(lambda.clone());
    residual_history.push(residuals.clone());
    let residual = residuals.iter().sum::<f64>() / k as f64;
    if residual < smallest {
        smallest = residual;
        best_iteration = iteration + 1;
        best = x.clone();
    }
    if residuals.iter().any(|&r| r > tol) {
        warnings.push(format!(
            "Exited at iteration {iteration} with accuracies \n{residuals:?}\nnot reaching the requested tolerance \
             {tol}.\nUse iteration {best_iteration} instead with accuracy \n{smallest}.\n"
        ));
    }

    // A last Rayleigh-Ritz procedure on the best block, which makes its vectors orthonormal.
    x = best;
    if let Some((l, y, by)) = &constraints {
        constrain(&mut x, l, y, by);
    }
    ax = block(a, &x)?;
    let gram_a = inner(x.as_ref(), ax.as_ref());
    bx = times_b(&x)?;
    let gram_b = inner(x.as_ref(), bx.as_ref());
    if verbose {
        check_hermitian(&gram_a, "gramA", &mut warnings);
        check_hermitian(&gram_b, "gramB", &mut warnings);
    }
    let hermitian = |m: &Mat<T>| {
        let half = T::parts(0.5, 0.0);
        Mat::from_fn(m.nrows(), m.ncols(), |i, j| {
            (m[(i, j)] + m[(j, i)].conj()) * half
        })
    };
    let (values, vectors) = pencil(&hermitian(&gram_a), Some(&hermitian(&gram_b)))
        .map_err(|_| Error::Value("eigh has failed in lobpcg postprocessing".into()))?;
    let order = wanted(&values, k, largest);
    lambda = order.iter().map(|&i| values[i]).collect();
    let vectors = columns(&vectors, &order);
    x = mul(x.as_ref(), vectors.as_ref());
    ax = mul(ax.as_ref(), vectors.as_ref());
    bx = mul(bx.as_ref(), vectors.as_ref());
    let residuals = norms(&add(&ax, &scaled_columns(&bx, &lambda), -1.0));
    let at = best_iteration + 1;
    for (history, last) in [
        (&mut lambda_history, &lambda),
        (&mut residual_history, &residuals),
    ] {
        history.resize(history.len().max(at + 1), vec![0.0; k]);
        history[at] = last.clone();
        history.truncate(at + 1);
    }
    if residuals.iter().any(|&r| r > tol) {
        warnings.push(format!(
            "Exited postprocessing with accuracies \n{residuals:?}\nnot reaching the requested tolerance {tol}."
        ));
    }
    Ok(Lobpcg {
        values: real_array::<T>(&lambda)?,
        vectors: array(x.as_ref())?,
        lambda_history,
        residual_history,
        warnings,
    })
}
