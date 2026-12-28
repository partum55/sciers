//! General matrices, full, banded, tridiagonal and triangular: LU factorizations and what is computed from them, and
//! norms.

use faer::linalg::triangular_inverse::{
    invert_lower_triangular, invert_unit_lower_triangular, invert_unit_upper_triangular,
    invert_upper_triangular,
};
use faer::{MatMut, MatRef};

use super::mat::{largest, lartg, mul, norm1_of, part, solve, transposed};
use super::*;
use crate::linalg::blas::{self, Storage, Triangle};
use crate::par;

/// The columns from which a factorization is split in two, so that products do the work.
pub(super) const BLOCK: usize = 16;

const NAN_NORM: i64 = -5;

// -- shared: condition numbers and refinement ----------------------------------------------------------------------------

/// `x = op(a)^-1 @ x` for a factorization that solves with `op`, or the adjoint of that.
pub(super) fn with_adjoint<T: Element>(
    solve: &impl Fn(&mut Mat<T>, Trans),
    op: Trans,
    adjoint: bool,
    x: &mut Mat<T>,
) {
    match (op, adjoint) {
        (op, false) => solve(x, op),
        (Trans::Transpose, true) if T::complex() => {
            *x = x.map(T::conj);
            solve(x, Trans::No);
            *x = x.map(T::conj);
        }
        (op, true) => solve(x, transposed(op)),
    }
}

/// `(rcond, info)` from the norm of a matrix and the way to solve with it; `factors` tells if its factors are finite.
/// `inf` is for the norm that is the largest sum in a row.
pub(super) fn condition<T: Element>(
    n: usize,
    anorm: f64,
    inf: bool,
    factors: impl Fn() -> bool,
    solve: impl Fn(&mut Mat<T>, Trans),
) -> (f64, i64) {
    if n == 0 {
        return (1.0, 0);
    }
    if anorm == 0.0 {
        return (0.0, 0);
    }
    if !anorm.is_finite() {
        return (if anorm.is_nan() { anorm } else { 0.0 }, NAN_NORM);
    }
    let est = norm1_of(n, |x, adjoint| {
        with_adjoint(&solve, Trans::No, adjoint != inf, x)
    });
    if est.is_nan() && !factors() {
        return (f64::NAN, 1);
    }
    // Numbers that overflow are those of a singular matrix.
    let rcond = 1.0 / est / anorm;
    (
        if est.is_finite() && est > 0.0 {
            rcond
        } else {
            0.0
        },
        0,
    )
}

/// Improves the solution `x` of `op(a) @ x = b` and gives bounds of its forward and backward errors, `ferr` and `berr`:
/// the `*rfs` functions.
///
/// `product` is `op(a) @ x`, `sizes` is `|op(a)| @ |x|`, `nz` the most elements in a row, and one more.
pub(super) fn refine<T: Element>(
    nz: usize,
    b: &Mat<T>,
    x: &mut Mat<T>,
    op: Trans,
    product: impl Fn(&Mat<T>) -> Mat<T>,
    sizes: impl Fn(&[f64]) -> Vec<f64>,
    solve: impl Fn(&mut Mat<T>, Trans),
) -> (Vec<f64>, Vec<f64>) {
    let (n, nz, eps) = (b.m, nz as f64, T::eps());
    let safe1 = nz * T::tiny();
    let safe2 = safe1 / eps;
    let (mut ferr, mut berr) = (vec![0.0; b.n], vec![0.0; b.n]);
    if n == 0 {
        return (ferr, berr);
    }
    for j in 0..b.n {
        let mut last = 3.0;
        let mut now = x.sub(0..n, j..j + 1);
        let mut count = 1;
        let (r, mut w) = loop {
            let mut r = product(&now);
            for (r, &b) in r.data.iter_mut().zip(b.col(j)) {
                *r = b - *r;
            }
            let mut w = sizes(&now.data.iter().map(|x| x.size1()).collect::<Vec<_>>());
            (w.iter_mut().zip(b.col(j))).for_each(|(w, b)| *w += b.size1());
            berr[j] = largest(r.data.iter().zip(&w).map(|(r, &w)| match w > safe2 {
                true => r.size1() / w,
                false => (r.size1() + safe1) / (w + safe1),
            }));
            if !(berr[j] > eps && 2.0 * berr[j] <= last && count <= 5) {
                break (r, w);
            }
            solve(&mut r, op);
            blas::axpy(T::ONE, &r.data, &mut now.data);
            last = berr[j];
            count += 1;
        };
        for (w, r) in w.iter_mut().zip(&r.data) {
            let small = if *w > safe2 { 0.0 } else { safe1 };
            *w = r.size1() + nz * eps * *w + small;
        }
        let scale = |x: &mut Mat<T>| {
            (x.data.iter_mut().zip(&w)).for_each(|(x, &w)| *x = x.times(w));
        };
        ferr[j] = norm1_of(n, |x, adjoint| {
            if adjoint {
                scale(x);
                with_adjoint(&solve, op, false, x);
            } else {
                with_adjoint(&solve, op, true, x);
                scale(x);
            }
        });
        let size = largest(now.data.iter().map(|x| x.size1()));
        if size != 0.0 {
            ferr[j] /= size;
        }
        x.put(0, j, &now);
    }
    (ferr, berr)
}

/// [`refine`] for a full matrix.
pub(super) fn refine_full<T: Element>(
    a: &Mat<T>,
    b: &Mat<T>,
    x: &mut Mat<T>,
    op: Trans,
    solve: impl Fn(&mut Mat<T>, Trans),
) -> (Vec<f64>, Vec<f64>) {
    let sizes = |x: &[f64]| {
        let mut y = vec![0.0; a.n];
        for j in 0..a.n {
            if op == Trans::No {
                let x = x[j];
                (y.iter_mut().zip(a.col(j))).for_each(|(y, a)| *y += a.size1() * x);
            } else {
                y[j] = a.col(j).iter().zip(x).map(|(a, x)| a.size1() * x).sum();
            }
        }
        y
    };
    refine(
        a.n + 1,
        b,
        x,
        op,
        |x| mul(a, op, x, Trans::No),
        sizes,
        solve,
    )
}

/// The place of the first zero on the diagonal, from 1, or 0.
pub(super) fn first_zero<T: Element>(diagonal: impl Iterator<Item = T>) -> i64 {
    let mut diagonal = diagonal;
    diagonal
        .position(|x| x == T::ZERO)
        .map_or(0, |i| i as i64 + 1)
}

pub(super) fn diagonal<T: Element>(a: &Mat<T>) -> impl Iterator<Item = T> {
    (0..a.m.min(a.n)).map(|i| a[(i, i)])
}

// -- full ----------------------------------------------------------------------------------------------------------------

fn swap_all<T: Element>(a: &mut Mat<T>, piv: &[usize], from: usize, cols: std::ops::Range<usize>) {
    for j in cols {
        let col = a.col_mut(j);
        for (i, &p) in piv.iter().enumerate() {
            col.swap(from + i, p);
        }
    }
}

/// `x / p` for all of `x`.
fn divide<T: Element>(x: &mut [T], p: T) {
    if p.size() >= T::tiny() {
        blas::scal(T::ONE.over(p), x);
    } else {
        x.iter_mut().for_each(|x| *x = x.over(p));
    }
}

/// The LU factorization in place, the rows that were interchanged, and the first pivot that is zero, from 1: `getrf`.
pub(super) fn getrf<T: Element>(a: &mut Mat<T>) -> (Vec<usize>, i64) {
    fn rec<T: Element>(a: &mut Mat<T>, j0: usize, w: usize, piv: &mut Vec<usize>, info: &mut i64) {
        let m = a.m;
        if w <= BLOCK {
            for j in j0..j0 + w {
                let p = j + blas::iamax(&a.col(j)[j..]).unwrap_or(0);
                piv.push(p);
                if a[(p, j)] == T::ZERO {
                    if *info == 0 {
                        *info = j as i64 + 1;
                    }
                    continue;
                }
                a.swap_rows(j, p, j0..j0 + w);
                let pivot = a[(j, j)];
                divide(&mut a.col_mut(j)[j + 1..], pivot);
                for k in j + 1..j0 + w {
                    a.axpy(-a[(j, k)], j, k, j + 1..m);
                }
            }
            return;
        }
        let half = w / 2;
        let (j1, j2) = (j0 + half, j0 + w);
        rec(a, j0, half, piv, info);
        swap_all(a, &piv[j0..j1], j0, j1..j2);
        let mut u = a.sub(j0..j1, j1..j2);
        solve(
            &a.sub(j0..j1, j0..j1),
            part(true, Trans::No, true),
            false,
            &mut u,
        );
        a.put(j0, j1, &u);
        let l = a.sub(j1..m, j0..j1);
        a.minus(j1, j1, (&l, Trans::No), (&u, Trans::No));
        rec(a, j1, w - half, piv, info);
        swap_all(a, &piv[j1..j2], j1, j0..j1);
    }
    let k = a.m.min(a.n);
    let (mut piv, mut info) = (Vec::with_capacity(k), 0);
    rec(a, 0, k, &mut piv, &mut info);
    if a.n > k {
        swap_all(a, &piv, 0, k..a.n);
        let mut u = a.sub(0..k, k..a.n);
        solve(
            &a.sub(0..k, 0..k),
            part(true, Trans::No, true),
            false,
            &mut u,
        );
        a.put(0, k, &u);
    }
    (piv, info)
}

/// The solution of `op(a) @ x = b` from [`getrf`], in place of `b`.
pub(super) fn getrs<T: Element>(lu: &Mat<T>, piv: &[usize], op: Trans, b: &mut Mat<T>) {
    if op == Trans::No {
        swap_all(b, piv, 0, 0..b.n);
        solve(lu, part(true, op, true), false, b);
        solve(lu, part(false, op, false), false, b);
    } else {
        solve(lu, part(false, op, false), false, b);
        solve(lu, part(true, op, true), false, b);
        for j in 0..b.n {
            for (i, &p) in piv.iter().enumerate().rev() {
                b.col_mut(j).swap(i, p);
            }
        }
    }
}

/// The inverse of a triangle, which has no zero on its diagonal, and zeros in the other one.
pub(super) fn trtri<T: Element>(a: &Mat<T>, lower: bool, unit: bool) -> Mat<T> {
    let n = a.n;
    let bad = |i| !unit && !T::ONE.over(a[(i, i)]).finite();
    if n <= 16 || (0..n).any(bad) {
        let mut x = Mat::eye(n, n);
        solve(a, part(lower, Trans::No, unit), false, &mut x);
        return x.triangle(lower, unit);
    }
    let fa = T::faer(&a.data);
    let fa = MatRef::from_column_major_slice(fa, n, n);
    let mut out = Mat::new(n, n);
    T::with_faer(&mut out.data, |x| {
        let x = MatMut::from_column_major_slice_mut(x, n, n);
        par::with(n, |par| match (lower, unit) {
            (true, false) => invert_lower_triangular(x, fa, par),
            (true, true) => invert_unit_lower_triangular(x, fa, par),
            (false, false) => invert_upper_triangular(x, fa, par),
            (false, true) => invert_unit_upper_triangular(x, fa, par),
        });
    });
    out.triangle(lower, unit)
}

/// Pivots that count from `base`.
pub(super) fn pivots(args: &Args<'_>, i: usize, n: usize, base: i64) -> Result<Vec<usize>> {
    let piv = args.list(i, n)?;
    let pivots = piv[..n].iter().map(|&p| p - base);
    fit(pivots.clone().all(|p| (0..n as i64).contains(&p)))?;
    Ok(pivots.map(|p| p as usize).collect())
}

pub(super) fn counted(piv: &[usize]) -> Vec<i64> {
    piv.iter().map(|&p| p as i64).collect()
}

/// `r`, `c`, `rowcnd`, `colcnd`, `amax` and `info` of `geequ`, or with powers of 2 of `geequb`.
fn geequ<T: Element>(a: &Mat<T>, powers: bool) -> (Vec<f64>, Vec<f64>, f64, f64, f64, i64) {
    let (small, big) = (T::tiny(), 1.0 / T::tiny());
    let power = |x: f64| match powers && x > 0.0 {
        true => ((x.ln() / 2f64.ln()).trunc()).exp2(),
        false => x,
    };
    // The reciprocals and the ratio of the smallest and the largest one, or the place of a zero.
    let invert = |x: &mut [f64]| {
        let least = x.iter().fold(big, |m, &x| m.min(x));
        let most = x.iter().fold(0.0, |m: f64, &x| m.max(x));
        if least == 0.0 {
            return Err(first_zero(x.iter().copied()));
        }
        x.iter_mut().for_each(|x| *x = 1.0 / x.max(small).min(big));
        Ok(least.max(small) / most.min(big))
    };
    let (mut r, mut c) = (vec![0.0f64; a.m], vec![0.0f64; a.n]);
    if a.m == 0 || a.n == 0 {
        return (r, c, 1.0, 1.0, 0.0, 0);
    }
    for j in 0..a.n {
        (r.iter_mut().zip(a.col(j))).for_each(|(r, a)| *r = r.max(a.size1()));
    }
    r.iter_mut().for_each(|r| *r = power(*r));
    let amax = r.iter().fold(0.0, |m: f64, &x| m.max(x));
    let rowcnd = match invert(&mut r) {
        Ok(x) => x,
        Err(i) => return (r, c, 0.0, 0.0, amax, i),
    };
    for (j, c) in c.iter_mut().enumerate() {
        *c = power((a.col(j).iter().zip(&r)).fold(0.0, |m: f64, (a, r)| m.max(a.size1() * r)));
    }
    match invert(&mut c) {
        Ok(x) => (r, c, rowcnd, x, amax, 0),
        Err(i) => (r, c, rowcnd, 0.0, amax, a.m as i64 + i),
    }
}

/// The least and the largest number of `x`, as a ratio.
pub(super) fn ratio<T: Element>(x: &[f64]) -> f64 {
    let least = x.iter().fold(1.0 / T::tiny(), |m, &x| m.min(x));
    let most = x.iter().fold(0.0, |m: f64, &x| m.max(x));
    least.max(T::tiny()) / most.min(1.0 / T::tiny())
}

pub(super) fn scale_rows<T: Element>(a: &mut Mat<T>, r: &[f64]) {
    for j in 0..a.n {
        (a.col_mut(j).iter_mut().zip(r)).for_each(|(a, &r)| *a = a.times(r));
    }
}

fn gesvx<T: Element>(args: &Args<'_>) -> Result<Out> {
    let op = args.op(1)?;
    let mut a = args.square::<T>(0)?;
    let n = a.n;
    let mut b = args.mat::<T>(1)?;
    fit(b.m == n)?;
    let mut af = if args.given(2) {
        args.shaped(2, n, n)?
    } else {
        Mat::new(n, n)
    };
    let mut piv = vec![0; n];
    let (mut r, mut c) = (vec![0.0; n], vec![0.0; n]);
    if args.given(4) {
        r = args.reals::<T>(4, n)?;
    }
    if args.given(5) {
        c = args.reals::<T>(5, n)?;
    }
    let (factored, equil) = (args.is(0, b'f')?, args.is(0, b'e')?);
    let mut equed = b'n';
    let (mut rowcnd, mut colcnd) = (1.0, 1.0);
    let mut info = 0;
    if factored {
        equed = u8::try_from(args.int(2)?).unwrap_or(0);
        if args.given(3) {
            piv = pivots(args, 3, n, 1)?;
        } else {
            info = -1;
        }
        let positive = |x: &[f64]| x.iter().all(|&x| x > 0.0);
        if !b"nrcb".contains(&equed) {
            info = -10;
        } else if matches!(equed, b'r' | b'b') && !positive(&r) {
            info = -11;
        } else if matches!(equed, b'c' | b'b') && !positive(&c) {
            info = -12;
        }
        (rowcnd, colcnd) = (ratio::<T>(&r), ratio::<T>(&c));
    } else if !equil && !args.is(0, b'n')? {
        info = -1;
    }
    let mut x = Mat::new(n, b.n);
    let (mut ferr, mut berr, mut rcond) = (vec![0.0; b.n], vec![0.0; b.n], 0.0);
    if info == 0 {
        if equil {
            let (rows, cols, rcnd, ccnd, amax, failed) = geequ(&a, false);
            (r, c, rowcnd, colcnd) = (rows, cols, rcnd, ccnd);
            if failed == 0 && n > 0 {
                let small = T::tiny() / (2.0 * T::eps());
                let by_rows = !(rowcnd >= 0.1 && amax >= small && amax <= 1.0 / small);
                let by_cols = colcnd < 0.1;
                if by_rows {
                    scale_rows(&mut a, &r);
                }
                if by_cols {
                    (0..n).for_each(|j| blas::scal(T::of(c[j]), a.col_mut(j)));
                }
                equed = match (by_rows, by_cols) {
                    (true, true) => b'b',
                    (true, false) => b'r',
                    (false, true) => b'c',
                    _ => b'n',
                };
            }
        }
        let (rows, cols) = (matches!(equed, b'r' | b'b'), matches!(equed, b'c' | b'b'));
        match op {
            Trans::No if rows => scale_rows(&mut b, &r),
            Trans::Transpose | Trans::Adjoint if cols => scale_rows(&mut b, &c),
            _ => {}
        }
        if !factored {
            af = a.clone();
            (piv, info) = getrf(&mut af);
        }
        if info == 0 {
            let solve = |x: &mut Mat<T>, op| getrs(&af, &piv, op, x);
            let inf = op != Trans::No;
            let anorm = if inf { a.norm_inf() } else { a.norm1() };
            rcond = condition(n, anorm, inf, || af.finite(), solve).0;
            x = b.clone();
            solve(&mut x, op);
            (ferr, berr) = refine_full(&a, &b, &mut x, op, solve);
            let back = match inf {
                false if cols => Some((&c, colcnd)),
                true if rows => Some((&r, rowcnd)),
                _ => None,
            };
            if let Some((scale, cnd)) = back {
                scale_rows(&mut x, scale);
                ferr.iter_mut().for_each(|f| *f /= cnd);
            }
            if !(rcond >= T::eps()) {
                info = n as i64 + 1;
            }
        }
    }
    let equed = i64::from(equed.to_ascii_uppercase());
    Out::default()
        .like(args, 0, a)?
        .mat(af)?
        .list(&counted(&piv), 0)?
        .int(equed)
        .reals::<T>(r)?
        .reals::<T>(c)?
        .like(args, 1, b)?
        .mat(x)?
        .real::<T>(rcond)
        .reals::<T>(ferr)?
        .reals::<T>(berr)
        .map(|out| out.int(info))
}

// -- banded --------------------------------------------------------------------------------------------------------------

/// The LU factorization of a band matrix of `m` rows in place, with its diagonal in row `kl + ku`: `gbtrf`.
fn gbtrf<T: Element>(ab: &mut Mat<T>, m: usize, kl: usize, ku: usize) -> (Vec<usize>, i64) {
    let (n, kv) = (ab.n, kl + ku);
    let (mut piv, mut info) = (Vec::with_capacity(m.min(n)), 0);
    for j in 0..n {
        // The rows for fill-in.
        let from = if j > ku && j < kv { kv - j } else { 0 };
        if j > ku {
            ab.col_mut(j)[from..kl].fill(T::ZERO);
        }
    }
    let mut last = 0;
    for j in 0..m.min(n) {
        let km = kl.min(m - 1 - j);
        let p = blas::iamax(&ab.col(j)[kv..=kv + km]).unwrap_or(0);
        piv.push(j + p);
        if ab[(kv + p, j)] == T::ZERO {
            if info == 0 {
                info = j as i64 + 1;
            }
            continue;
        }
        last = last.max((j + ku + p).min(n - 1));
        if p != 0 {
            for k in j..=last {
                ab.col_mut(k).swap(kv + p + j - k, kv + j - k);
            }
        }
        let pivot = ab[(kv, j)];
        let (l, rest) = ab.data[j * ab.m..].split_at_mut(ab.m);
        let l = &mut l[kv + 1..=kv + km];
        divide(l, pivot);
        for (k, col) in rest.chunks_exact_mut(ab.m).take(last - j).enumerate() {
            let at = kv - 1 - k;
            let u = col[at];
            if u != T::ZERO {
                blas::axpy(-u, l, &mut col[at + 1..=at + km]);
            }
        }
    }
    (piv, info)
}

fn gbtrs<T: Element>(ab: &Mat<T>, kl: usize, ku: usize, piv: &[usize], op: Trans, b: &mut Mat<T>) {
    let (n, k) = (b.m, kl + ku);
    let shape = Triangle {
        n,
        lower: false,
        storage: Storage::Band { k, rows: ab.m },
    };
    if n == 0 {
        return;
    }
    let conj = op == Trans::Adjoint;
    for c in 0..b.n {
        let x = b.col_mut(c);
        if op != Trans::No {
            blas::trsv(&ab.data, shape, op, false, x);
        }
        if op == Trans::No {
            for j in 0..if kl > 0 { n - 1 } else { 0 } {
                let lm = kl.min(n - 1 - j);
                x.swap(j, piv[j]);
                let t = x[j];
                blas::axpy(-t, &ab.col(j)[k + 1..=k + lm], &mut x[j + 1..=j + lm]);
            }
            blas::trsv(&ab.data, shape, op, false, x);
        } else if kl > 0 {
            for j in (0..n - 1).rev() {
                let lm = kl.min(n - 1 - j);
                let (l, y) = (&ab.col(j)[k + 1..=k + lm], &x[j + 1..=j + lm]);
                let d = if conj {
                    blas::dotc(l, y)
                } else {
                    blas::dot(l, y)
                };
                x[j] = x[j] - d;
                x.swap(j, piv[j]);
            }
        }
    }
}

// -- tridiagonal ---------------------------------------------------------------------------------------------------------

struct Tri<T> {
    dl: Vec<T>,
    d: Vec<T>,
    du: Vec<T>,
    du2: Vec<T>,
    /// Whether the row was interchanged with the next one.
    swapped: Vec<bool>,
}

impl<T: Element> Tri<T> {
    /// The three diagonals that start at array `i`.
    fn read(args: &Args<'_>, i: usize) -> Result<Self> {
        let d = args.vec::<T>(i + 1, 0)?;
        let n = d.len();
        let cut = |v: Vec<T>| v.into_iter().take(n.saturating_sub(1)).collect();
        Ok(Tri {
            dl: cut(args.vec(i, n.saturating_sub(1))?),
            du: cut(args.vec(i + 2, n.saturating_sub(1))?),
            du2: vec![T::ZERO; n.saturating_sub(2)],
            swapped: vec![false; n],
            d,
        })
    }

    /// The factors that start at array `i`, with `du2` and `ipiv`, which counts from 1.
    fn factors(args: &Args<'_>, i: usize) -> Result<Self> {
        let mut t = Self::read(args, i)?;
        let n = t.d.len();
        t.du2 = args.vec(i + 3, n.saturating_sub(2))?;
        let piv = args.list(i + 4, n)?;
        t.swapped = (0..n).map(|i| piv[i] != i as i64 + 1).collect();
        Ok(t)
    }

    fn piv(&self) -> Vec<i64> {
        let piv = self.swapped.iter().enumerate();
        piv.map(|(i, &s)| i as i64 + 1 + i64::from(s)).collect()
    }

    fn factor(&mut self) -> i64 {
        let n = self.d.len();
        let Tri {
            dl,
            d,
            du,
            du2,
            swapped,
        } = self;
        for i in 0..n.saturating_sub(1) {
            if d[i].size1() >= dl[i].size1() {
                if d[i] != T::ZERO {
                    let fact = dl[i].over(d[i]);
                    dl[i] = fact;
                    d[i + 1] = d[i + 1] - fact * du[i];
                }
            } else {
                let fact = d[i].over(dl[i]);
                d[i] = dl[i];
                dl[i] = fact;
                let t = du[i];
                du[i] = d[i + 1];
                d[i + 1] = t - fact * d[i + 1];
                if i + 2 < n {
                    du2[i] = du[i + 1];
                    du[i + 1] = -fact * du[i + 1];
                }
                swapped[i] = true;
            }
        }
        first_zero(d.iter().copied())
    }

    fn solve(&self, op: Trans, b: &mut Mat<T>) {
        let n = self.d.len();
        if n == 0 {
            return;
        }
        let Tri {
            dl,
            d,
            du,
            du2,
            swapped,
        } = self;
        let c = |x: T| x.conj_if(op == Trans::Adjoint);
        for j in 0..b.n {
            let b = b.col_mut(j);
            if op == Trans::No {
                for i in 0..n - 1 {
                    if swapped[i] {
                        b.swap(i, i + 1);
                    }
                    b[i + 1] = b[i + 1] - dl[i] * b[i];
                }
                for i in (0..n).rev() {
                    let mut x = b[i];
                    if i + 1 < n {
                        x = x - du[i] * b[i + 1];
                    }
                    if i + 2 < n {
                        x = x - du2[i] * b[i + 2];
                    }
                    b[i] = x.over(d[i]);
                }
            } else {
                for i in 0..n {
                    let mut x = b[i];
                    if i > 0 {
                        x = x - c(du[i - 1]) * b[i - 1];
                    }
                    if i > 1 {
                        x = x - c(du2[i - 2]) * b[i - 2];
                    }
                    b[i] = x.over(c(d[i]));
                }
                for i in (0..n - 1).rev() {
                    b[i] = b[i] - c(dl[i]) * b[i + 1];
                    if swapped[i] {
                        b.swap(i, i + 1);
                    }
                }
            }
        }
    }

    /// `(rcond, info)`: `gtcon`.
    fn condition(&self, anorm: f64, inf: bool) -> (f64, i64) {
        let finite = || {
            self.d
                .iter()
                .chain(&self.dl)
                .chain(&self.du)
                .all(|x| x.finite())
        };
        condition(self.d.len(), anorm, inf, finite, |x, op| self.solve(op, x))
    }
}

fn gtsv<T: Element>(args: &Args<'_>) -> Result<Out> {
    let Tri {
        mut dl,
        mut d,
        mut du,
        ..
    } = Tri::<T>::read(args, 0)?;
    let mut b = args.mat::<T>(3)?;
    let n = d.len();
    fit(b.m == n)?;
    let mut info = 0;
    for i in 0..n.saturating_sub(1) {
        let last = i + 2 == n;
        if d[i].size1() >= dl[i].size1() {
            if d[i] == T::ZERO {
                info = i as i64 + 1;
                break;
            }
            let fact = dl[i].over(d[i]);
            d[i + 1] = d[i + 1] - fact * du[i];
            for j in 0..b.n {
                b[(i + 1, j)] = b[(i + 1, j)] - fact * b[(i, j)];
            }
            if !last {
                dl[i] = T::ZERO;
            }
        } else {
            let fact = d[i].over(dl[i]);
            d[i] = dl[i];
            let t = d[i + 1];
            d[i + 1] = du[i] - fact * t;
            if !last {
                dl[i] = du[i + 1];
                du[i + 1] = -fact * dl[i];
            }
            du[i] = t;
            for j in 0..b.n {
                let t = b[(i, j)];
                b[(i, j)] = b[(i + 1, j)];
                b[(i + 1, j)] = t - fact * b[(i, j)];
            }
        }
    }
    if info == 0 && n > 0 && d[n - 1] == T::ZERO {
        info = n as i64;
    }
    if info == 0 {
        for j in 0..b.n {
            for i in (0..n).rev() {
                let mut x = b[(i, j)];
                if i + 1 < n {
                    x = x - du[i] * b[(i + 1, j)];
                }
                if i + 2 < n {
                    x = x - dl[i] * b[(i + 2, j)];
                }
                b[(i, j)] = x.over(d[i]);
            }
        }
    }
    // An array that is longer comes back as long as it was.
    for (i, x) in [(0, &mut dl), (2, &mut du)] {
        if args.arrays[i].is_some_and(|a| a.len() > x.len()) {
            x.extend(args.vec::<T>(i, 0)?.into_iter().skip(x.len()));
        }
    }
    Ok(Out::default()
        .vec(dl)?
        .vec(d)?
        .vec(du)?
        .like(args, 3, b)?
        .int(info))
}

fn gtsvx<T: Element>(args: &Args<'_>) -> Result<Out> {
    let op = args.op(1)?;
    let a = Tri::<T>::read(args, 0)?;
    let b = args.mat::<T>(3)?;
    let n = a.d.len();
    fit(b.m >= n)?;
    let b = b.sub(0..n, 0..b.n);
    let mut info = 0;
    let f = if args.is(0, b'f')? {
        Tri::factors(args, 4)?
    } else {
        let mut f = Tri::read(args, 0)?;
        info = f.factor();
        f
    };
    let (mut x, mut rcond) = (Mat::new(n, b.n), 0.0);
    let (mut ferr, mut berr) = (vec![0.0; b.n], vec![0.0; b.n]);
    if info == 0 {
        // The element of `op(a)` below, on and above the diagonal in row `i`.
        let (low, high) = if op == Trans::No {
            (&a.dl, &a.du)
        } else {
            (&a.du, &a.dl)
        };
        let c = |x: T| x.conj_if(op == Trans::Adjoint);
        let sizes = |x: &[f64]| -> Vec<f64> {
            let row = |i: usize| {
                let mut s = a.d[i].size1() * x[i];
                if i > 0 {
                    s += low[i - 1].size1() * x[i - 1];
                }
                if i + 1 < n {
                    s += high[i].size1() * x[i + 1];
                }
                s
            };
            (0..n).map(row).collect()
        };
        let product = |x: &Mat<T>| {
            Mat::from_fn(n, 1, |i, _| {
                let mut s = c(a.d[i]) * x[(i, 0)];
                if i > 0 {
                    s += c(low[i - 1]) * x[(i - 1, 0)];
                }
                if i + 1 < n {
                    s += c(high[i]) * x[(i + 1, 0)];
                }
                s
            })
        };
        // The norm of `op(a)` that is a sum in a column is the other one of `a`.
        let inf = op != Trans::No;
        let at = |v: &[T], i: usize| v.get(i).map_or(0.0, |x| x.size());
        let anorm = largest((0..n).map(|i| {
            let (up, down) = if inf { (&a.dl, &a.du) } else { (&a.du, &a.dl) };
            a.d[i].size() + at(down, i) + if i > 0 { at(up, i - 1) } else { 0.0 }
        }));
        rcond = f.condition(anorm, inf).0;
        x = b.clone();
        f.solve(op, &mut x);
        (ferr, berr) = refine(4, &b, &mut x, op, product, sizes, |x, op| f.solve(op, x));
        if !(rcond >= T::eps()) {
            info = n as i64 + 1;
        }
    }
    let piv = f.piv();
    Out::default()
        .vec(f.dl)?
        .vec(f.d)?
        .vec(f.du)?
        .vec(f.du2)?
        .list(&piv, 0)?
        .mat(x)?
        .real::<T>(rcond)
        .reals::<T>(ferr)?
        .reals::<T>(berr)
        .map(|out| out.int(info))
}

// -- norms ---------------------------------------------------------------------------------------------------------------

fn norm<T: Element>(letter: i64, a: &Mat<T>) -> Result<f64> {
    Ok(match u8::try_from(letter).unwrap_or(0) {
        b'm' => a.largest(),
        b'1' | b'o' => a.norm1(),
        b'i' => a.norm_inf(),
        b'f' | b'e' => blas::nrm2(&a.data).into(),
        _ => return Err(Error::Value("no norm has this letter".into())),
    })
}

/// Whether the letter asks for the norm that is the largest sum in a row.
pub(super) fn is_inf(args: &Args<'_>, i: usize) -> Result<bool> {
    args.is(i, b'i')
}

// -- complete pivoting ---------------------------------------------------------------------------------------------------

fn getc2<T: Element>(a: &mut Mat<T>) -> (Vec<usize>, Vec<usize>, i64) {
    let n = a.n;
    let small = T::tiny() / (2.0 * T::eps());
    let (mut rows, mut cols, mut info, mut least) = (vec![], vec![], 0, small);
    for i in 0..n {
        let (mut at, mut most) = ((i, i), 0.0);
        for q in i..n {
            for p in i..n {
                if a[(p, q)].size() >= most {
                    (at, most) = ((p, q), a[(p, q)].size());
                }
            }
        }
        if i == 0 && n > 1 {
            least = small.max(2.0 * T::eps() * most);
        }
        a.swap_rows(i, at.0, 0..n);
        a.swap_cols(i, at.1);
        rows.push(at.0);
        cols.push(at.1);
        if a[(i, i)].size() < least {
            info = i as i64 + 1;
            a[(i, i)] = T::of(least);
        }
        let pivot = a[(i, i)];
        a.col_mut(i)[i + 1..]
            .iter_mut()
            .for_each(|x| *x = x.over(pivot));
        for k in i + 1..n {
            a.axpy(-a[(i, k)], i, k, i + 1..n);
        }
    }
    (rows, cols, info)
}

fn gesc2<T: Element>(lu: &Mat<T>, x: &mut [T], rows: &[usize], cols: &[usize]) -> f64 {
    let n = lu.n;
    for (i, &row) in rows.iter().enumerate().take(n.saturating_sub(1)) {
        x.swap(i, row);
    }
    for i in 0..n {
        let t = x[i];
        blas::axpy(-t, &lu.col(i)[i + 1..], &mut x[i + 1..n]);
    }
    let mut scale = 1.0;
    let most = largest(x.iter().map(|x| x.size()));
    if n > 0 && 2.0 * (T::tiny() / (2.0 * T::eps())) * most > lu[(n - 1, n - 1)].size() {
        scale = 0.5 / most;
        x.iter_mut().for_each(|x| *x = x.times(scale));
    }
    for i in (0..n).rev() {
        let t = T::ONE.over(lu[(i, i)]);
        x[i] = x[i] * t;
        for j in i + 1..n {
            x[i] = x[i] - x[j] * (lu[(i, j)] * t);
        }
    }
    for i in (0..n.saturating_sub(1)).rev() {
        x.swap(i, cols[i]);
    }
    scale
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    match family {
        "getrf" => {
            let mut a = args.mat::<T>(0)?;
            let (piv, info) = getrf(&mut a);
            out.like(args, 0, a)?.list(&counted(&piv), 0)?.int(info)
        }
        "getrs" => {
            let lu = args.square::<T>(0)?;
            let piv = pivots(args, 1, lu.n, 0)?;
            let mut b = args.mat(2)?;
            fit(b.m == lu.n)?;
            getrs(&lu, &piv, args.op(0)?, &mut b);
            out.like(args, 2, b)?.int(0)
        }
        "gesv" => {
            let mut a = args.square::<T>(0)?;
            let mut b = args.mat(1)?;
            fit(b.m == a.n)?;
            let (piv, info) = getrf(&mut a);
            if info == 0 {
                getrs(&a, &piv, Trans::No, &mut b);
            }
            let out = out.like(args, 0, a)?.list(&counted(&piv), 0)?;
            out.like(args, 1, b)?.int(info)
        }
        "getri" => {
            let lu = args.square::<T>(0)?;
            let piv = pivots(args, 1, lu.n, 0)?;
            let info = first_zero(diagonal(&lu));
            if info > 0 {
                return out.like(args, 0, lu)?.int(info).done();
            }
            let mut x = trtri(&lu, false, false);
            solve(&lu, part(true, Trans::No, true), true, &mut x);
            for (j, &p) in piv.iter().enumerate().rev() {
                x.swap_cols(j, p);
            }
            out.like(args, 0, x)?.int(0)
        }
        "gecon" => {
            let lu = args.square::<T>(0)?;
            let piv: Vec<usize> = Vec::new();
            let (rcond, info) = condition(
                lu.n,
                args.real::<T>(0)?,
                is_inf(args, 0)?,
                || lu.finite(),
                |x, op| {
                    getrs(&lu, &piv, op, x);
                },
            );
            out.real::<T>(rcond).int(info)
        }
        "gesvx" => gesvx::<T>(args)?,
        "geequ" | "geequb" => {
            let (r, c, rowcnd, colcnd, amax, info) = geequ(&args.mat::<T>(0)?, family == "geequb");
            out.reals::<T>(r)?
                .reals::<T>(c)?
                .real::<T>(rowcnd)
                .real::<T>(colcnd)
                .real::<T>(amax)
                .int(info)
        }
        "laswp" => {
            let mut a = args.mat::<T>(0)?;
            let (k1, k2) = (args.int(0)?, args.int(1)?);
            let (off, inc) = (args.int(2)?, args.int(3)?);
            let piv = args.list(1, 0)?;
            let count = k2 - k1;
            fit((0..=count).contains(&count) && inc != 0)?;
            let first = if inc > 0 { k1 } else { k1 - count * inc };
            let mut steps: Vec<i64> = (0..=count).collect();
            if inc < 0 {
                steps.reverse();
            }
            let mut swaps = Vec::with_capacity(steps.len());
            for (s, step) in steps.into_iter().enumerate() {
                let row = size(k1 + step);
                let at = off + first + s as i64 * inc;
                let p = usize::try_from(at).ok().and_then(|at| piv.get(at));
                let p = p.map_or(a.m, |&p| usize::try_from(p).unwrap_or(a.m));
                fit(row < a.m && p < a.m)?;
                swaps.push((row, p));
            }
            for j in 0..a.n {
                let x = a.col_mut(j);
                swaps.iter().for_each(|&(i, k)| x.swap(i, k));
            }
            out.like(args, 0, a)?
        }
        "trtri" => {
            let mut a = args.square::<T>(0)?;
            let (lower, unit) = (args.flag(0)?, args.flag(1)?);
            let info = if unit { 0 } else { first_zero(diagonal(&a)) };
            if info == 0 {
                let mut x = trtri(&a, lower, unit);
                if unit {
                    (0..a.n).for_each(|i| x[(i, i)] = a[(i, i)]);
                }
                a.put_triangle(&x, lower);
            }
            out.like(args, 0, a)?.int(info)
        }
        "trtrs" => {
            let (a, mut b) = (args.square::<T>(0)?, args.mat::<T>(1)?);
            fit(b.m >= a.n)?;
            let (lower, op, unit) = (args.flag(0)?, args.op(1)?, args.flag(2)?);
            let info = if unit { 0 } else { first_zero(diagonal(&a)) };
            if info == 0 {
                let mut x = b.sub(0..a.n, 0..b.n);
                solve(&a, part(lower, op, unit), false, &mut x);
                b.put(0, 0, &x);
            }
            out.like(args, 1, b)?.int(info)
        }
        "trcon" => {
            let a = args.square::<T>(0)?;
            let (inf, lower, unit) = (is_inf(args, 0)?, args.is(1, b'l')?, args.is(2, b'u')?);
            let t = a.triangle(lower, unit);
            let anorm = if inf { t.norm_inf() } else { t.norm1() };
            let (rcond, _) = condition(
                a.n,
                anorm,
                inf,
                || t.finite(),
                |x, op| {
                    solve(&t, part(lower, op, unit), false, x);
                },
            );
            out.real::<T>(if rcond.is_nan() { 0.0 } else { rcond })
                .int(0)
        }
        "tbtrs" => {
            let (ab, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            let (lower, op, unit) = (args.is(0, b'l')?, args.op(1)?, args.is(2, b'u')?);
            let n = ab.n;
            fit(b.m >= n && ab.m > 0)?;
            let k = ab.m - 1;
            let row = if lower { 0 } else { k };
            let info = if unit {
                0
            } else {
                first_zero((0..n).map(|j| ab[(row, j)]))
            };
            if info == 0 {
                let storage = Storage::Band { k, rows: ab.m };
                for j in 0..b.n {
                    let x = &mut b.col_mut(j)[..n];
                    blas::trsv(&ab.data, Triangle { n, lower, storage }, op, unit, x);
                }
            }
            out.like(args, 1, b)?.int(info)
        }
        "gbtrf" | "gbsv" => {
            let (kl, ku) = (args.int(0)?, args.int(1)?);
            let mut ab = args.mat::<T>(0)?;
            let m = if family == "gbtrf" {
                args.int(2)?
            } else {
                ab.n as i64
            };
            let mut piv = vec![];
            let mut info = match () {
                _ if m < 0 => -1,
                _ if kl < 0 => -3,
                _ if ku < 0 => -4,
                _ if (ab.m as i64) < 2 * kl + ku + 1 => -6,
                _ => 0,
            };
            if info == 0 {
                (piv, info) = gbtrf(&mut ab, size(m), size(kl), size(ku));
            }
            let mut counted = counted(&piv);
            counted.resize(size(m).min(ab.n), 0);
            if family == "gbtrf" {
                return out.like(args, 0, ab)?.list(&counted, 0)?.int(info).done();
            }
            let mut b = args.mat(1)?;
            fit(b.m == ab.n)?;
            if info == 0 {
                gbtrs(&ab, size(kl), size(ku), &piv, Trans::No, &mut b);
            }
            let out = out.like(args, 0, ab)?.list(&counted, 0)?;
            out.like(args, 1, b)?.int(info)
        }
        "gbtrs" => {
            let (kl, ku, n) = (size(args.int(0)?), size(args.int(1)?), size(args.int(3)?));
            let (ab, mut b) = (args.mat::<T>(0)?, args.mat::<T>(1)?);
            let piv = pivots(args, 2, n, 0)?;
            let info = match () {
                _ if ab.m < 2 * kl + ku + 1 => -7,
                _ if b.m < n => -10,
                _ => 0,
            };
            if info == 0 {
                fit(b.m == n && ab.n == n)?;
                gbtrs(&ab, kl, ku, &piv, args.op(2)?, &mut b);
            }
            out.like(args, 1, b)?.int(info)
        }
        "gbcon" => {
            let (kl, ku) = (size(args.int(0)?), size(args.int(1)?));
            let ab = args.mat::<T>(0)?;
            fit(ab.m > 2 * kl + ku)?;
            let piv = pivots(args, 1, ab.n, 0)?;
            let (rcond, info) = condition(
                ab.n,
                args.real::<T>(0)?,
                is_inf(args, 2)?,
                || ab.finite(),
                |x, op| {
                    gbtrs(&ab, kl, ku, &piv, op, x);
                },
            );
            out.real::<T>(rcond).int(info.clamp(-1, 0))
        }
        "gtsv" => gtsv::<T>(args)?,
        "gtsvx" => gtsvx::<T>(args)?,
        "gttrf" => {
            let mut t = Tri::<T>::read(args, 0)?;
            let info = t.factor();
            let piv = t.piv();
            let out = out.vec(t.dl)?.vec(t.d)?.vec(t.du)?.vec(t.du2)?;
            out.list(&piv, 0)?.int(info)
        }
        "gttrs" => {
            let t = Tri::<T>::factors(args, 0)?;
            let b = args.mat::<T>(5)?;
            fit(b.m >= t.d.len())?;
            let mut all = b;
            let mut x = all.sub(0..t.d.len(), 0..all.n);
            t.solve(args.op(0)?, &mut x);
            all.put(0, 0, &x);
            out.like(args, 5, all)?.int(0)
        }
        "gtcon" => {
            let t = Tri::<T>::factors(args, 0)?;
            if first_zero(t.d.iter().copied()) > 0 {
                return out.real::<T>(0.0).int(0).done();
            }
            let (rcond, info) = t.condition(args.real::<T>(0)?, is_inf(args, 0)?);
            out.real::<T>(rcond).int(info.clamp(-1, 0))
        }
        "getc2" => {
            let mut a = args.square::<T>(0)?;
            let (rows, cols, info) = getc2(&mut a);
            let out = out.like(args, 0, a)?.list(&counted(&rows), 0)?;
            out.list(&counted(&cols), 0)?.int(info)
        }
        "gesc2" => {
            let lu = args.square::<T>(0)?;
            let mut x = args.vec::<T>(1, lu.n)?;
            let (rows, cols) = (pivots(args, 2, lu.n, 0)?, pivots(args, 3, lu.n, 0)?);
            let scale = gesc2(&lu, &mut x, &rows, &cols);
            out.like(args, 1, Mat::column(x))?.real::<T>(scale)
        }
        "lange" => out.real::<T>(norm(args.int(0)?, &args.mat::<T>(0)?)?),
        "lantr" => {
            let a = args.mat::<T>(0)?;
            let t = a.triangle(args.is(1, b'l')?, args.is(2, b'u')?);
            out.real::<T>(norm(args.int(0)?, &t)?)
        }
        "langb" => {
            let ab = args.mat::<T>(0)?;
            let (kl, ku, n) = (size(args.int(1)?), size(args.int(2)?), ab.n);
            fit(ab.m > kl + ku)?;
            // The row of element `(i, j)` of the band, and the band with zeros for what is not in the matrix.
            let row = |i: usize, j: usize| (j + i).checked_sub(ku).filter(|&r| r < n);
            let band = Mat::from_fn(kl + ku + 1, n, |i, j| {
                row(i, j).map_or(T::ZERO, |_| ab[(i, j)])
            });
            if !is_inf(args, 0)? {
                return out.real::<T>(norm(args.int(0)?, &band)?).done();
            }
            let mut sums = vec![0.0; n];
            for j in 0..n {
                for i in 0..band.m {
                    if let Some(r) = row(i, j) {
                        sums[r] += band[(i, j)].size();
                    }
                }
            }
            out.real::<T>(largest(sums.into_iter()))
        }
        "lartg" => {
            let (c, s, r) = lartg(args.scalar::<T>(0)?, args.scalar(1)?);
            out.real::<T>(c).num(s).num(r)
        }
        _ => return Ok(None),
    }
    .done()
}
