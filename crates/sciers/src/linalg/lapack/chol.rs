//! Positive definite matrices: Cholesky factorizations of full, banded, packed and tridiagonal ones, and conversions between
//! full, packed and rectangular full packed storage.

use super::lu::{condition, diagonal, first_zero, ratio, refine, refine_full, scale_rows, trtri};
use super::mat::{largest, mul_triangles, part, solve};
use super::svd::{from_faer, to_faer};
use super::*;
use crate::linalg::blas::{self, Storage, Triangle};
use crate::linalg::factor::cholesky;
use crate::par;

const BLOCK: usize = 32;

/// `c -= a @ a^H` for one triangle.
fn minus_square<T: Element>(c: &mut Mat<T>, a: &Mat<T>) {
    let one = <T::Real as Element>::ONE;
    blas::herk(-one, a.view(), false, one, &mut c.data, true);
}

/// The factor `l` in the lower triangle in place, and the order of the first minor that is not positive, or 0.
fn factor_lower<T: Element>(a: &mut Mat<T>) -> i64 {
    let n = a.n;
    if n <= BLOCK {
        for j in 0..n {
            for k in 0..j {
                a.axpy(-a[(j, k)].conj(), k, j, j..n);
            }
            let d = a[(j, j)].r();
            if !(d > 0.0) {
                a[(j, j)] = T::of(d);
                return j as i64 + 1;
            }
            let d = d.sqrt();
            a[(j, j)] = T::of(d);
            blas::scal(T::of(1.0 / d), &mut a.col_mut(j)[j + 1..]);
        }
        return 0;
    }
    if n > 4 * BLOCK
        && let Ok(l) = par::with(n, |par| cholesky(to_faer(a), par))
    {
        *a = from_faer(l.as_ref());
        return 0;
    }
    let half = n / 2;
    let mut x = a.sub(0..half, 0..half);
    let mut info = factor_lower(&mut x);
    a.put(0, 0, &x);
    if info == 0 {
        let mut l = a.sub(half..n, 0..half);
        solve(&x, part(true, Trans::Adjoint, false), true, &mut l);
        a.put(half, 0, &l);
        let mut y = a.sub(half..n, half..n);
        minus_square(&mut y, &l);
        info = factor_lower(&mut y);
        a.put(half, half, &y);
        if info > 0 {
            info += half as i64;
        }
    }
    info
}

/// `potrf`, which leaves the other triangle alone.
pub(super) fn potrf<T: Element>(a: &mut Mat<T>, lower: bool) -> i64 {
    let mut l = if lower { a.clone() } else { a.h() };
    let info = factor_lower(&mut l);
    let l = if lower { l } else { l.h() };
    a.put_triangle(&l, lower);
    info
}

/// The solution of `a @ x = b` from [`potrf`], in place of `b`.
fn potrs<T: Element>(c: &Mat<T>, lower: bool, b: &mut Mat<T>) {
    let (first, second) = match lower {
        true => (Trans::No, Trans::Adjoint),
        false => (Trans::Adjoint, Trans::No),
    };
    solve(c, part(lower, first, false), false, b);
    solve(c, part(lower, second, false), false, b);
}

/// `u @ u^H` or `l^H @ l`, in place of the triangle.
fn lauum<T: Element>(c: &mut Mat<T>, lower: bool) {
    let (left, right) = match lower {
        true => (Trans::Adjoint, Trans::No),
        false => (Trans::No, Trans::Adjoint),
    };
    let mut x = mul_triangles((c, lower, left), (c, lower, right), lower);
    (0..c.n).for_each(|i| x[(i, i)] = T::of(x[(i, i)].r()));
    c.put_triangle(&x, lower);
}

/// The inverse from [`potrf`], in place of the triangle.
fn potri<T: Element>(c: &mut Mat<T>, lower: bool) -> i64 {
    let info = first_zero(diagonal(c));
    if info == 0 {
        let x = trtri(c, lower, false);
        c.put_triangle(&x, lower);
        lauum(c, lower);
    }
    info
}

fn pocon<T: Element>(c: &Mat<T>, lower: bool, anorm: f64) -> f64 {
    let finite = || c.triangle(lower, false).finite();
    let (rcond, _) = condition(c.n, anorm, false, finite, |x, _| potrs(c, lower, x));
    if rcond.is_nan() { 0.0 } else { rcond }
}

fn posvx<T: Element>(args: &Args<'_>) -> Result<Out> {
    let mut a = args.square::<T>(0)?;
    let n = a.n;
    let mut b = args.mat::<T>(1)?;
    fit(b.m == n)?;
    let lower = args.flag(2)?;
    let mut af = if args.given(2) {
        args.shaped(2, n, n)?
    } else {
        Mat::new(n, n)
    };
    let mut s = if args.given(3) {
        args.reals::<T>(3, n)?
    } else {
        vec![0.0; n]
    };
    let (factored, equil) = (args.is(0, b'f')?, args.is(0, b'e')?);
    let (mut scaled, mut scond, mut info) = (false, 1.0, 0);
    if factored {
        scaled = args.is(1, b'y')?;
        if !scaled && !args.is(1, b'n')? {
            info = -9;
        } else if scaled && !s.iter().all(|&s| s > 0.0) {
            info = -10;
        }
        scond = ratio::<T>(&s);
    } else if equil {
        s = diagonal(&a).map(|x| x.r()).collect();
        let amax = largest(s.iter().copied());
        if s.iter().all(|&s| s > 0.0) && n > 0 {
            scond = s.iter().fold(f64::INFINITY, |m, &x| m.min(x)).sqrt() / amax.sqrt();
            s.iter_mut().for_each(|s| *s = 1.0 / s.sqrt());
            let small = T::tiny() / (2.0 * T::eps());
            scaled = !(scond >= 0.1 && amax >= small && amax <= 1.0 / small);
            if scaled {
                let x = Mat::from_fn(n, n, |i, j| a[(i, j)].times(s[j] * s[i]));
                a.put_triangle(&x, lower);
            }
        }
    } else if !args.is(0, b'n')? {
        info = -1;
    }
    let mut x = Mat::new(n, b.n);
    let (mut ferr, mut berr, mut rcond) = (vec![0.0; b.n], vec![0.0; b.n], 0.0);
    if info == 0 {
        if scaled {
            scale_rows(&mut b, &s);
        }
        if !factored {
            af.put_triangle(&a, lower);
            info = potrf(&mut af, lower);
        }
        if info == 0 {
            let full = a.mirror(lower, true);
            rcond = pocon(&af, lower, full.norm1());
            x = b.clone();
            potrs(&af, lower, &mut x);
            (ferr, berr) = refine_full(&full, &b, &mut x, Trans::No, |x, _| potrs(&af, lower, x));
            if scaled {
                scale_rows(&mut x, &s);
                ferr.iter_mut().for_each(|f| *f /= scond);
            }
            if !(rcond >= T::eps()) {
                info = n as i64 + 1;
            }
        }
    }
    Out::default()
        .like(args, 0, a)?
        .mat(af)?
        .int(i64::from(if scaled { b'Y' } else { b'N' }))
        .reals::<T>(s)?
        .like(args, 1, b)?
        .mat(x)?
        .real::<T>(rcond)
        .reals::<T>(ferr)?
        .reals::<T>(berr)
        .map(|out| out.int(info))
}

/// The Cholesky factorization with complete pivoting in the lower triangle: the order, from 1, the rank and `info`.
fn pstrf<T: Element>(a: &mut Mat<T>, tol: f64) -> (Vec<i64>, i64, i64) {
    let n = a.n;
    let mut piv: Vec<i64> = (1..=n as i64).collect();
    let first = (0..n)
        .map(|i| a[(i, i)].r())
        .fold(f64::NEG_INFINITY, f64::max);
    if n == 0 {
        return (piv, 0, 0);
    }
    if !(first > 0.0) || a[(0, 0)].r().is_nan() {
        return (piv, 0, 1);
    }
    let stop = if tol < 0.0 {
        n as f64 * T::eps() * first
    } else {
        tol
    };
    let mut work = vec![0.0; n];
    for j in 0..n {
        let (mut p, mut most) = (j, f64::NEG_INFINITY);
        for i in j..n {
            if j > 0 {
                work[i] += a[(i, j - 1)].size().powi(2);
            }
            let left = a[(i, i)].r() - work[i];
            if left > most {
                (p, most) = (i, left);
            }
        }
        if j == 0 {
            most = a[(p, p)].r();
        }
        if !(most > stop) {
            a[(j, j)] = T::of(most);
            return (piv, j as i64, 1);
        }
        if p != j {
            swap_symmetric(a, j, p);
            a.swap_rows(j, p, 0..j);
            work.swap(j, p);
            piv.swap(j, p);
        }
        let d = most.sqrt();
        a[(j, j)] = T::of(d);
        for k in 0..j {
            a.axpy(-a[(j, k)].conj(), k, j, j + 1..n);
        }
        blas::scal(T::of(1.0 / d), &mut a.col_mut(j)[j + 1..]);
    }
    (piv, n as i64, 0)
}

/// Rows and columns `j < p` of the lower triangle of a Hermitian matrix interchanged, from column `j` on.
fn swap_symmetric<T: Element>(a: &mut Mat<T>, j: usize, p: usize) {
    let n = a.n;
    for i in j + 1..p {
        let t = a[(i, j)].conj();
        a[(i, j)] = a[(p, i)].conj();
        a[(p, i)] = t;
    }
    a[(p, j)] = a[(p, j)].conj();
    let t = a[(j, j)];
    a[(j, j)] = a[(p, p)];
    a[(p, p)] = t;
    (p + 1..n).for_each(|i| a.data.swap(j * n + i, p * n + i));
}

// -- banded --------------------------------------------------------------------------------------------------------------

/// The Cholesky factorization of a band matrix in place: `pbtrf`.
fn pbtrf<T: Element>(ab: &mut Mat<T>, lower: bool) -> i64 {
    let (n, k) = (ab.n, ab.m - 1);
    for j in 0..n {
        if lower {
            let d = ab[(0, j)].r();
            if d <= 0.0 {
                return j as i64 + 1;
            }
            let d = d.sqrt();
            ab[(0, j)] = T::of(d);
            let kn = k.min(n - 1 - j);
            let (l, rest) = ab.data[j * ab.m..].split_at_mut(ab.m);
            let l = &mut l[1..=kn];
            blas::scal(T::of(1.0 / d), l);
            for (c, col) in rest.chunks_exact_mut(ab.m).take(kn).enumerate() {
                blas::axpy(-l[c].conj(), &l[c..], &mut col[..kn - c]);
            }
        } else {
            let first = j.saturating_sub(k);
            for i in first..j {
                // Rows `from..i` that columns `i` and `j` share.
                let from = first.max(i.saturating_sub(k));
                let (u, x) = ab.two(i, j);
                let u = &u[k + from - i..=k];
                let at = k + from - j;
                let (x, rest) = x[at..].split_at_mut(i - from);
                rest[0] = (rest[0] - blas::dotc(&u[..i - from], x)).over(u[i - from]);
            }
            let x = &ab.col(j)[k + first - j..k];
            let square: f64 = x.iter().map(|x| (*x * x.conj()).r()).sum();
            let d = ab[(k, j)].r() - square;
            if d <= 0.0 {
                return j as i64 + 1;
            }
            ab[(k, j)] = T::of(d.sqrt());
        }
    }
    0
}

fn pbtrs<T: Element>(ab: &Mat<T>, lower: bool, b: &mut Mat<T>) {
    let storage = Storage::Band {
        k: ab.m - 1,
        rows: ab.m,
    };
    let shape = Triangle {
        n: ab.n,
        lower,
        storage,
    };
    let ops = match lower {
        true => [Trans::No, Trans::Adjoint],
        false => [Trans::Adjoint, Trans::No],
    };
    for j in 0..b.n {
        for op in ops {
            blas::trsv(&ab.data, shape, op, false, &mut b.col_mut(j)[..ab.n]);
        }
    }
}

// -- tridiagonal ---------------------------------------------------------------------------------------------------------

/// `l @ d @ l^H` in place, with the diagonal below that of `l` in `e`: `pttrf`.
pub(super) fn pttrf<T: Element>(d: &mut [f64], e: &mut [T]) -> i64 {
    for i in 0..d.len() {
        if d[i] <= 0.0 {
            return i as i64 + 1;
        }
        if i + 1 < d.len() {
            let l = T::round(e[i].r() / d[i], e[i].i() / d[i]);
            d[i + 1] = T::of(d[i + 1] - l.r() * e[i].r() - l.i() * e[i].i()).r();
            e[i] = l;
        }
    }
    0
}

/// The solution from [`pttrf`]; without `lower`, `e` is the diagonal above that of `u = l^H`.
fn pttrs<T: Element>(d: &[f64], e: &[T], lower: bool, b: &mut Mat<T>) {
    let n = d.len();
    for j in 0..b.n {
        let b = b.col_mut(j);
        for i in 1..n {
            b[i] = b[i] - e[i - 1].conj_if(!lower) * b[i - 1];
        }
        for i in (0..n).rev() {
            b[i] = T::round(b[i].r() / d[i], b[i].i() / d[i]);
            if i + 1 < n {
                b[i] = b[i] - e[i].conj_if(lower) * b[i + 1];
            }
        }
    }
}

fn ptsvx<T: Element>(args: &Args<'_>) -> Result<Out> {
    let d = args.reals::<T>(0, 0)?;
    let n = d.len();
    let mut e = args.vec::<T>(1, n.saturating_sub(1))?;
    e.truncate(n.saturating_sub(1));
    let b = args.mat::<T>(2)?;
    fit(b.m >= n)?;
    let b = b.sub(0..n, 0..b.n);
    let mut info = 0;
    let (mut df, mut ef) = (d.clone(), e.clone());
    if args.is(0, b'f')? {
        df = args.reals::<T>(3, n)?;
        ef = args.vec(4, e.len())?;
        // One element is taken for none.
        df.truncate(n);
    } else {
        info = pttrf(&mut df, &mut ef);
    }
    let (mut x, mut rcond) = (Mat::new(n, b.n), 0.0);
    let (mut ferr, mut berr) = (vec![0.0; b.n], vec![0.0; b.n]);
    if info == 0 {
        let row = |i: usize, x: &dyn Fn(usize) -> f64| {
            let low = if i > 0 {
                e[i - 1].size1() * x(i - 1)
            } else {
                0.0
            };
            let high = if i + 1 < n {
                e[i].size1() * x(i + 1)
            } else {
                0.0
            };
            low + d[i].abs() * x(i) + high
        };
        let anorm = largest((0..n).map(|i| {
            let at = |i: usize| e.get(i).map_or(0.0, |e| e.size());
            d[i].abs() + at(i) + if i > 0 { at(i - 1) } else { 0.0 }
        }));
        rcond = ptcon(&df, &ef, anorm);
        x = b.clone();
        pttrs(&df, &ef, true, &mut x);
        let product = |x: &Mat<T>| {
            Mat::from_fn(n, 1, |i, _| {
                let mut s = x[(i, 0)].times(d[i]);
                if i > 0 {
                    s += e[i - 1] * x[(i - 1, 0)];
                }
                if i + 1 < n {
                    s += e[i].conj() * x[(i + 1, 0)];
                }
                s
            })
        };
        let sizes = |x: &[f64]| (0..n).map(|i| row(i, &|i| x[i])).collect();
        let solve = |x: &mut Mat<T>, _| pttrs(&df, &ef, true, x);
        (ferr, berr) = refine(4, &b, &mut x, Trans::No, product, sizes, solve);
        if !(rcond >= T::eps()) {
            info = n as i64 + 1;
        }
    }
    Out::default()
        .reals::<T>(df)?
        .vec(ef)?
        .mat(x)?
        .real::<T>(rcond)
        .reals::<T>(ferr)?
        .reals::<T>(berr)
        .map(|out| out.int(info))
}

/// The reciprocal condition number from [`pttrf`], exact up to rounding.
fn ptcon<T: Element>(d: &[f64], e: &[T], anorm: f64) -> f64 {
    let n = d.len();
    if n == 0 {
        return 1.0;
    }
    if anorm == 0.0 || d.iter().any(|&d| d <= 0.0) {
        return 0.0;
    }
    let mut x = vec![1.0; n];
    for i in 1..n {
        x[i] = 1.0 + x[i - 1] * e[i - 1].size();
    }
    x[n - 1] /= d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = x[i] / d[i] + x[i + 1] * e[i].size();
    }
    1.0 / largest(x.into_iter()) / anorm
}

// -- packed --------------------------------------------------------------------------------------------------------------

/// How one triangle is stored.
#[derive(Clone, Copy)]
enum Form {
    Packed,
    /// Rectangular full packed, or the adjoint of that.
    Rectangular {
        adjoint: bool,
    },
}

/// Where element `(i, j)` of a triangle of order `n` is, and whether it is its conjugate.
fn place(form: Form, n: usize, lower: bool, i: usize, j: usize) -> (usize, bool) {
    let Form::Rectangular { adjoint } = form else {
        return (
            if lower {
                i + j * (2 * n - j - 1) / 2
            } else {
                i + j * (j + 1) / 2
            },
            false,
        );
    };
    // Two triangles side by side in `rows` times `cols`, one of them as its adjoint.
    let (even, cols) = (1 - n % 2, n.div_ceil(2));
    let rows = n + even;
    let (row, col, conj) = match lower {
        true if j < cols => (i + even, j, false),
        true => (j - cols, i + 1 - cols - even, true),
        false if j >= n / 2 => (i, j - n / 2, false),
        false => (n / 2 + 1 + j, i, true),
    };
    match adjoint {
        false => (row + col * rows, conj),
        true => (col + row * cols, !conj),
    }
}

fn each(n: usize, lower: bool, mut f: impl FnMut(usize, usize)) {
    for j in 0..n {
        let rows = if lower { j..n } else { 0..j + 1 };
        rows.for_each(|i| f(i, j));
    }
}

fn unpack<T: Element>(ap: &[T], n: usize, lower: bool, form: Form) -> Result<Mat<T>> {
    fit(ap.len() >= n * (n + 1) / 2)?;
    let mut a = Mat::new(n, n);
    each(n, lower, |i, j| {
        let (at, conj) = place(form, n, lower, i, j);
        a[(i, j)] = ap[at].conj_if(conj);
    });
    Ok(a)
}

/// Writes the triangle into `ap`.
fn pack<T: Element>(a: &Mat<T>, lower: bool, form: Form, ap: &mut [T]) {
    let n = a.n;
    if matches!(form, Form::Packed) {
        let mut rest = ap;
        for j in 0..n {
            let col = &a.col(j)[if lower { j..n } else { 0..j + 1 }];
            let to = rest.split_off_mut(..col.len()).expect("a triangle");
            to.copy_from_slice(col);
        }
        return;
    }
    each(n, lower, |i, j| {
        let (at, conj) = place(form, n, lower, i, j);
        ap[at] = a[(i, j)].conj_if(conj);
    });
}

/// The families of packed and rectangular full packed storage.
fn packed<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    let rect = |i: usize| -> Result<Form> {
        Ok(Form::Rectangular {
            adjoint: !args.is(i, b'n')?,
        })
    };
    let made = |a: &Mat<T>, lower, form| {
        let mut ap = vec![T::ZERO; a.n * (a.n + 1) / 2];
        pack(a, lower, form, &mut ap);
        ap
    };
    Ok(Some(match family {
        "ppcon" | "ppsv" | "pptrf" | "pptri" | "pptrs" | "pftrf" | "pftri" | "pftrs" => {
            let n = size(args.int(0)?);
            let (lower, form) = match family.as_bytes()[1] {
                b'p' => (args.flag(1)?, Form::Packed),
                _ => (args.is(2, b'l')?, rect(1)?),
            };
            let mut ap = args.vec::<T>(0, 0)?;
            let mut a = unpack(&ap, n, lower, form)?;
            let mut info = 0;
            match &family[2..] {
                "con" => {
                    return out
                        .real::<T>(pocon(&a, lower, args.real::<T>(0)?))
                        .int(0)
                        .done();
                }
                "trf" => info = potrf(&mut a, lower),
                "tri" => info = potri(&mut a, lower),
                _ => {
                    let mut b = args.mat::<T>(1)?;
                    fit(b.m >= n)?;
                    if family == "ppsv" {
                        info = potrf(&mut a, lower);
                    }
                    if info == 0 {
                        let mut x = b.sub(0..n, 0..b.n);
                        potrs(&a, lower, &mut x);
                        b.put(0, 0, &x);
                    }
                    return out.like(args, 1, b)?.int(info).done();
                }
            }
            pack(&a, lower, form, &mut ap);
            out.like(args, 0, Mat::column(ap))?.int(info)
        }
        "sfrk" | "hfrk" => {
            let (n, k) = (size(args.int(0)?), size(args.int(1)?));
            let (form, lower, transposed) = (rect(2)?, args.is(3, b'l')?, !args.is(4, b'n')?);
            let (alpha, beta) = (args.scalar::<T>(0)?, args.scalar::<T>(1)?);
            let a = args.mat::<T>(0)?;
            let shape = if transposed {
                (a.n, a.m >= k)
            } else {
                (a.m, a.n >= k)
            };
            fit(shape.1
                && if transposed {
                    shape.0 == n
                } else {
                    shape.0 >= n
                })?;
            let a = if transposed {
                a.sub(0..k, 0..n)
            } else {
                a.sub(0..n, 0..k)
            };
            let mut ap = args.vec::<T>(1, 0)?;
            let mut c = unpack(&ap, n, lower, form)?;
            if n > 0 {
                blas::herk(
                    alpha.re(),
                    a.view(),
                    transposed,
                    beta.re(),
                    &mut c.data,
                    lower,
                );
            }
            pack(&c, lower, form, &mut ap);
            out.like(args, 1, Mat::column(ap))?
        }
        "tfsm" => {
            let (form, right, lower) = (rect(0)?, args.is(1, b'r')?, args.is(2, b'l')?);
            let (op, unit) = (args.op(3)?, args.is(4, b'u')?);
            let mut b = args.mat::<T>(1)?;
            let a = unpack(
                &args.vec::<T>(0, 0)?,
                if right { b.n } else { b.m },
                lower,
                form,
            )?;
            blas::scal(args.scalar::<T>(0)?, &mut b.data);
            if args.scalar::<T>(0)? != T::ZERO {
                let op = if op == Trans::No { op } else { Trans::Adjoint };
                solve(&a, part(lower, op, unit), right, &mut b);
            }
            out.like(args, 1, b)?
        }
        "tfttp" | "tpttf" => {
            let (n, form, lower) = (size(args.int(0)?), rect(1)?, args.is(2, b'l')?);
            let ap = args.vec::<T>(0, 0)?;
            let (from, to) = match family {
                "tfttp" => (form, Form::Packed),
                _ => (Form::Packed, form),
            };
            out.vec(made(&unpack(&ap, n, lower, from)?, lower, to))?
                .int(0)
        }
        "tfttr" => {
            let a = unpack(
                &args.vec::<T>(0, 0)?,
                size(args.int(0)?),
                args.is(2, b'l')?,
                rect(1)?,
            )?;
            out.mat(a)?.int(0)
        }
        "tpttr" => {
            let n = size(args.int(0)?);
            out.mat(unpack(
                &args.vec::<T>(0, 0)?,
                n,
                args.is(1, b'l')?,
                Form::Packed,
            )?)?
            .int(0)
        }
        "trttf" => out
            .vec(made(&args.square::<T>(0)?, args.is(1, b'l')?, rect(0)?))?
            .int(0),
        "trttp" => out
            .vec(made(&args.square::<T>(0)?, args.is(0, b'l')?, Form::Packed))?
            .int(0),
        _ => return Ok(None),
    }))
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    match family {
        "potrf" => {
            let mut a = args.square::<T>(0)?;
            let lower = args.flag(0)?;
            let info = potrf(&mut a, lower);
            if args.flag(1)? {
                a = a.triangle(lower, false);
            }
            out.like(args, 0, a)?.int(info)
        }
        "potrs" | "posv" => {
            let (mut c, mut b) = (args.square::<T>(0)?, args.mat::<T>(1)?);
            fit(b.m == c.n)?;
            let lower = args.flag(0)?;
            let info = if family == "posv" {
                potrf(&mut c, lower)
            } else {
                0
            };
            if info == 0 {
                potrs(&c, lower, &mut b);
            }
            let out = if family == "posv" {
                out.like(args, 0, c)?
            } else {
                out
            };
            out.like(args, 1, b)?.int(info)
        }
        "potri" => {
            let mut c = args.square::<T>(0)?;
            let info = potri(&mut c, args.flag(0)?);
            out.like(args, 0, c)?.int(info)
        }
        "lauum" => {
            let mut c = args.square::<T>(0)?;
            lauum(&mut c, args.flag(0)?);
            out.like(args, 0, c)?.int(0)
        }
        "pocon" => {
            let c = args.square::<T>(0)?;
            out.real::<T>(pocon(&c, args.is(0, b'l')?, args.real::<T>(0)?))
                .int(0)
        }
        "posvx" => posvx::<T>(args)?,
        "pstrf" | "pstf2" => {
            let mut a = args.square::<T>(0)?;
            let lower = args.flag(0)?;
            let mut l = if lower { a.clone() } else { a.h() };
            let (piv, rank, info) = pstrf(&mut l, args.real::<T>(0)?);
            a.put_triangle(&if lower { l } else { l.h() }, lower);
            out.like(args, 0, a)?.list(&piv, 0)?.int(rank).int(info)
        }
        "pbtrf" => {
            let mut ab = args.mat::<T>(0)?;
            fit(ab.m > 0)?;
            let info = pbtrf(&mut ab, args.flag(0)?);
            out.like(args, 0, ab)?.int(info)
        }
        "pbtrs" | "pbsv" => {
            let (mut ab, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            fit(b.m >= ab.n && ab.m > 0)?;
            let lower = args.flag(0)?;
            let info = if family == "pbsv" {
                pbtrf(&mut ab, lower)
            } else {
                0
            };
            if info == 0 {
                pbtrs(&ab, lower, &mut b);
            }
            let out = if family == "pbsv" {
                out.like(args, 0, ab)?
            } else {
                out
            };
            out.like(args, 1, b)?.int(info)
        }
        "pttrf" | "ptsv" => {
            let mut d = args.reals::<T>(0, 0)?;
            let n = d.len();
            let mut e = args.vec::<T>(1, n.saturating_sub(1))?;
            let info = pttrf(&mut d, &mut e);
            if family == "pttrf" {
                return out.reals::<T>(d)?.vec(e)?.int(info).done();
            }
            let mut b = args.mat::<T>(2)?;
            fit(b.m == n)?;
            if info == 0 {
                pttrs(&d, &e, true, &mut b);
            }
            out.reals::<T>(d)?.vec(e)?.like(args, 2, b)?.int(info)
        }
        "pttrs" => {
            let d = args.reals::<T>(0, 0)?;
            let e = args.vec::<T>(1, d.len().saturating_sub(1))?;
            let mut b = args.mat::<T>(2)?;
            fit(b.m == d.len())?;
            pttrs(&d, &e, args.ints.first() != Some(&0), &mut b);
            out.like(args, 2, b)?.int(0)
        }
        "ptsvx" => ptsvx::<T>(args)?,
        _ => return packed::<T>(family, args),
    }
    .done()
}
