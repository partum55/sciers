//! Eigenvalues of symmetric and Hermitian matrices, full, banded and tridiagonal.
//!
//! All of them are computed, by [`eigh_one`] or [`eigh_tridiagonal`], and those that are asked for are taken from them.

use super::chol::{potrf, pttrf};
use super::mat::{mul, part, solve};
use super::svd::{from_faer, to_faer};
use super::sym::sygst;
use super::*;
use crate::field::Field;
use crate::linalg::decomp::{Subset, eigh_one};
use crate::linalg::structured::{Tridiagonal, eigh_tridiagonal};
use crate::par;

/// Which eigenvalues are asked for.
#[derive(Clone, Copy)]
enum Range {
    All,
    /// Those in `(low, high]`.
    Value(f64, f64),
    /// By number, from 1, both included.
    Index(i64, i64),
}

impl Range {
    /// From the letter or the number of the kind, `il` and `iu` at `ints[il]`, and `vl` and `vu` first in the scalars.
    fn read<T: Element>(args: &Args<'_>, kind: usize, il: usize) -> Result<Self> {
        Ok(match args.int(kind)? {
            0 | 97 => Range::All,
            1 | 118 => Range::Value(args.real::<T>(0)?, args.real::<T>(1)?),
            _ => Range::Index(args.int(il)?, args.int(il + 1)?),
        })
    }

    /// 0, or the negative number of the argument that is wrong, if `vu` is number `vu` in LAPACK, before `il` and `iu`.
    fn wrong(self, n: usize, vu: i64) -> i64 {
        let n = n as i64;
        match self {
            Range::Value(low, high) if n > 0 && high <= low => -vu,
            Range::Index(il, _) if il < 1 || il > n.max(1) => -vu - 1,
            Range::Index(il, iu) if iu < n.min(il) || iu > n => -vu - 2,
            _ => 0,
        }
    }

    /// The places in ascending eigenvalues.
    fn places(self, w: &[f64]) -> std::ops::Range<usize> {
        match self {
            Range::All => 0..w.len(),
            Range::Value(low, high) => {
                let from = w.partition_point(|&w| w <= low);
                from..w.partition_point(|&w| w <= high).max(from)
            }
            Range::Index(il, iu) => size(il - 1).min(w.len())..size(iu).min(w.len()),
        }
    }

    /// The columns that SciPy has for the eigenvectors.
    fn columns(self, n: usize) -> usize {
        match self {
            Range::Index(il, iu) => size(iu - il + 1),
            _ => n.max(1),
        }
    }
}

/// The ascending eigenvalues, and the vectors if asked for, of a Hermitian matrix with both triangles.
fn eigh<T: Element>(a: &Mat<T>, vectors: bool) -> Option<(Vec<f64>, Mat<T>)> {
    if a.n == 0 {
        return Some((vec![], Mat::new(0, 0)));
    }
    let (w, v) = par::with(a.n, |par| eigh_one(to_faer(a), vectors, par)).ok()?;
    let v = v.map_or_else(|| Mat::new(0, 0), |v| from_faer(v.as_ref()));
    Some((w.into_iter().map(|w| w.re()).collect(), v))
}

/// [`eigh`] of a real tridiagonal matrix.
fn tridiagonal<T: Element>(
    d: &[f64],
    e: &[f64],
    vectors: bool,
) -> Option<(Vec<f64>, Mat<T::Real>)> {
    let n = d.len();
    if n == 0 {
        return Some((vec![], Mat::new(0, 0)));
    }
    let array = |x: &[f64]| {
        let x: Vec<T::Real> = x.iter().map(|&x| T::Real::of(x)).collect();
        let n = x.len();
        Array::from_vec(x, &[n]).ok()
    };
    let e = eigh_tridiagonal(&array(d)?, &array(&e[..n - 1])?, vectors, Subset::All).ok()?;
    let w = e.w.astype(DType::F64).ok()?.to_vec::<f64>()?;
    let mut v = Mat::new(0, 0);
    if let Some(x) = e.v {
        v = Mat {
            data: x.t().to_vec::<T::Real>()?,
            m: n,
            n,
        };
    }
    Some((w, v))
}

/// The full matrix of a band.
fn unband<T: Element>(ab: &Mat<T>, lower: bool) -> Mat<T> {
    let (k, n) = (ab.m - 1, ab.n);
    let mut a = Mat::new(n, n);
    for j in 0..n {
        for d in 0..=k.min(if lower { n - 1 - j } else { j }) {
            match lower {
                true => a[(j + d, j)] = ab[(d, j)],
                false => a[(j - d, j)] = ab[(k - d, j)],
            }
        }
    }
    a.mirror(lower, true)
}

/// Eigenvalues and eigenvectors, or NaNs and `info` for no convergence.
type Solved<T> = (Vec<f64>, Mat<T>, i64);

/// [`solved`] for a band.
fn solved_band<T: Element>(ab: &Mat<T>, lower: bool, vectors: bool) -> Solved<T> {
    // ponytail: a wider band is solved as a full matrix; reduce it to a tridiagonal one if large narrow bands get common.
    if !T::complex() && ab.m <= 2 && ab.n > 1 {
        let d: Vec<f64> = (0..ab.n)
            .map(|j| ab[(if lower { 0 } else { ab.m - 1 }, j)].r())
            .collect();
        let e = (1..ab.n).map(|j| match ab.m {
            1 => 0.0,
            _ if lower => ab[(1, j - 1)].r(),
            _ => ab[(0, j)].r(),
        });
        if let Some((w, v)) = tridiagonal::<T>(&d, &e.collect::<Vec<_>>(), vectors) {
            return (
                w,
                Mat {
                    data: v.data.iter().map(|&v| T::of(v.r())).collect(),
                    m: v.m,
                    n: v.n,
                },
                0,
            );
        }
    }
    solved(&unband(ab, lower), vectors)
}

fn solved<T: Element>(a: &Mat<T>, vectors: bool) -> Solved<T> {
    let n = a.n;
    eigh(a, vectors).map_or_else(
        || {
            let k = if vectors { n } else { 0 };
            (
                vec![f64::NAN; n],
                Mat::from_fn(k, k, |_, _| T::of(f64::NAN)),
                n.max(1) as i64,
            )
        },
        |(w, v)| (w, v, 0),
    )
}

/// The generalized problem of kind `itype`, of which the Cholesky factor of `b` may not exist: `info > n`.
fn generalized<T: Element>(
    args: &Args<'_>,
    itype: i64,
    lower: bool,
    vectors: bool,
) -> Result<Solved<T>> {
    let (mut a, mut b) = (args.square::<T>(0)?, args.square::<T>(1)?);
    let n = a.n;
    fit(b.n == n)?;
    let failed = potrf(&mut b, lower);
    if failed > 0 {
        return Ok((
            vec![0.0; n],
            Mat::new(if vectors { n } else { 0 }, n),
            n as i64 + failed,
        ));
    }
    sygst(&mut a, &b, itype, lower);
    let (w, mut v, info) = solved(&a.mirror(lower, true), vectors);
    if vectors && info == 0 {
        // Back with `l^-H` or `l`, where the upper factor is `l^H`.
        let op = |adjoint: bool| {
            if adjoint == lower {
                Trans::Adjoint
            } else {
                Trans::No
            }
        };
        if itype == 3 {
            v = mul(&b.triangle(lower, false), op(false), &v, Trans::No);
        } else {
            solve(&b, part(lower, op(true), false), false, &mut v);
        }
    }
    Ok((w, v, info))
}

/// The eigenvalues that were asked for, in a vector of `n`, and the vectors in a matrix of the columns that SciPy has.
fn chosen<T: Element>(
    w: &[f64],
    v: &Mat<T>,
    range: Range,
    vectors: bool,
) -> (Vec<f64>, Mat<T>, usize) {
    let n = w.len();
    let places = range.places(w);
    let m = places.len();
    let mut values = w[places.clone()].to_vec();
    values.resize(n, 0.0);
    let mut z = if vectors {
        Mat::new(n, range.columns(n).max(m))
    } else {
        Mat::new(0, 0)
    };
    if vectors && v.n == n {
        z.put(0, 0, &v.sub(0..n, places));
    }
    (values, z, m)
}

/// `(m, w, iblock, isplit, info)`: `stebz`.
fn stebz<T: Element>(args: &Args<'_>) -> Result<Out> {
    let d = args.reals::<T>(0, 0)?;
    let n = d.len();
    let e = args.reals::<T>(1, n.saturating_sub(1))?;
    let range = Range::read::<T>(args, 0, 1)?;
    let mut info = range.wrong(n, 5);
    let (mut splits, mut blocks) = (vec![0i64; n], vec![0i64; n]);
    let mut found: Vec<(f64, i64)> = vec![];
    if d.iter().chain(&e).any(|x| !x.is_finite()) && info == 0 {
        info = 4;
    }
    if info == 0 && n > 0 {
        let ulp = 2.0 * T::eps();
        let (mut from, mut count) = (0, 0);
        for j in 1..=n {
            if j < n && (d[j] * d[j - 1]).abs() * ulp * ulp + T::tiny() <= e[j - 1] * e[j - 1] {
                continue;
            }
            splits[count] = j as i64;
            count += 1;
            let (t, scale) = scaled(&d[from..j], &e[from..j - 1]);
            let places = match range {
                Range::Value(low, high) => t.count(low / scale)..t.count(high / scale),
                _ => 0..j - from,
            };
            let w = t.values(places.start, places.end.max(places.start));
            found.extend(w.into_iter().map(|w| (w * scale, count as i64)));
            from = j;
        }
        if let Range::Index(il, iu) = range {
            let mut order = found.clone();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            let wanted = &order[size(il - 1)..size(iu)];
            found.retain(|x| wanted.contains(x));
        }
        if !args.is(3, b'b')? {
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
    }
    let mut w = vec![0.0; n];
    for (i, &(value, block)) in found.iter().enumerate().take(n) {
        (w[i], blocks[i]) = (value, block);
    }
    let out = Out::default().int(found.len() as i64).reals::<T>(w)?;
    Ok(out.list(&blocks, 0)?.list(&splits, 0)?.int(info))
}

/// The matrix over a power of 2, which is also given, that its largest element is near.
fn scaled(d: &[f64], e: &[f64]) -> (Tridiagonal, f64) {
    let big = d.iter().chain(e).fold(0.0f64, |m, x| m.max(x.abs()));
    let scale = if big > 0.0 {
        big.log2().floor().clamp(-1000.0, 1000.0).exp2()
    } else {
        1.0
    };
    let over = |x: &[f64]| x.iter().map(|x| x / scale).collect();
    (
        Tridiagonal {
            d: over(d),
            e: over(e),
        },
        scale,
    )
}

/// `stein`: vectors of eigenvalues of [`stebz`] in the order of blocks.
fn stein<T: Element>(args: &Args<'_>) -> Result<Out> {
    let d = args.reals::<T>(0, 0)?;
    let n = d.len();
    let e = args.reals::<T>(1, n.saturating_sub(1))?;
    let w = args.reals::<T>(2, 0)?;
    let m = w.len();
    let (blocks, splits) = (args.list(3, m)?, args.list(4, 0)?);
    let mut z = Mat::<T>::new(n, m);
    let mut j = 0;
    while j < m {
        let b = blocks[j];
        let last = (j..m).find(|&i| blocks[i] != b).unwrap_or(m);
        let end = |b: i64| match b {
            0 => 0,
            b => usize::try_from(b - 1)
                .ok()
                .and_then(|b| splits.get(b))
                .map_or(0, |&s| size(s)),
        };
        let (from, to) = (end(b - 1), end(b));
        if b < 1 || from >= to || to > n || w[j..last].windows(2).any(|w| w[1] < w[0]) {
            return Ok(Out::default().mat(z)?.int(-6));
        }
        if d[from..to]
            .iter()
            .chain(&e[from..to - 1])
            .chain(&w[j..last])
            .any(|x| !x.is_finite())
        {
            return Ok(Out::default().mat(z)?.int(j as i64 + 1));
        }
        if to - from == 1 {
            (j..last).for_each(|k| z[(from, k)] = T::ONE);
        } else {
            let (t, scale) = scaled(&d[from..to], &e[from..to - 1]);
            let values: Vec<f64> = w[j..last].iter().map(|w| w / scale).collect();
            let v = t.vectors(&values);
            for k in j..last {
                (from..to).for_each(|i| z[(i, k)] = T::of(v[(i - from, k - j)]));
            }
        }
        j = last;
    }
    Ok(Out::default().mat(z)?.int(0))
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    match family {
        "syev" | "heev" | "syevd" | "heevd" => {
            let (vectors, lower) = (args.flag(0)?, args.flag(1)?);
            let a = args.square::<T>(0)?;
            let (w, v, info) = solved(&a.mirror(lower, true), vectors);
            out.reals::<T>(w)?
                .like(args, 0, if vectors { v } else { a })?
                .int(info)
        }
        "syevr" | "heevr" | "syevx" | "heevx" => {
            let (vectors, lower) = (args.flag(0)?, args.flag(2)?);
            let a = args.square::<T>(0)?;
            let n = a.n;
            let range = Range::read::<T>(args, 1, 3)?;
            let mut info = range.wrong(n, 8);
            let (mut w, mut v) = (vec![0.0; n], Mat::new(0, 0));
            if info == 0 {
                (w, v, info) = solved(&a.mirror(lower, true), vectors);
            }
            let (w, z, m) = match info {
                0 => chosen(&w, &v, range, vectors),
                _ => (
                    w,
                    Mat::new(
                        if vectors { n } else { 0 },
                        if vectors { range.columns(n) } else { 0 },
                    ),
                    0,
                ),
            };
            let extra = if family.ends_with('x') {
                vec![0; if vectors { n } else { 0 }]
            } else {
                let all = match range {
                    Range::All => true,
                    Range::Index(il, iu) => iu - il + 1 == n as i64,
                    _ => false,
                };
                let mut places = support(&z, m, if vectors && all { n } else { 0 });
                if family == "heevr" {
                    places.resize(2 * n.max(1), 0);
                }
                places
            };
            out.reals::<T>(w)?
                .mat(z)?
                .int(m as i64)
                .list(&extra, 0)?
                .int(info)
        }
        "sygv" | "hegv" | "sygvd" | "hegvd" => {
            let (itype, vectors, lower) = (args.int(0)?, args.is(1, b'v')?, args.is(2, b'l')?);
            let (w, v, info) = generalized::<T>(args, itype, lower, vectors)?;
            let v = if vectors { v } else { args.square(0)? };
            out.reals::<T>(w)?.like(args, 0, v)?.int(info)
        }
        "sygvx" | "hegvx" => {
            let (itype, vectors, lower) = (args.int(0)?, args.is(1, b'v')?, args.is(3, b'l')?);
            let range = Range::read::<T>(args, 2, 4)?;
            let n = args.square::<T>(0)?.n;
            let mut info = range.wrong(n, 11);
            let (mut w, mut v) = (vec![0.0; n], Mat::new(0, 0));
            if info == 0 {
                (w, v, info) = generalized::<T>(args, itype, lower, vectors)?;
            }
            let (w, z, m) = match info {
                0 => chosen(&w, &v, range, vectors),
                _ => (
                    w,
                    Mat::new(
                        if vectors { n } else { 0 },
                        if vectors { range.columns(n) } else { 0 },
                    ),
                    0,
                ),
            };
            let ifail = vec![0; if vectors { n } else { 0 }];
            out.reals::<T>(w)?
                .mat(z)?
                .int(m as i64)
                .list(&ifail, 0)?
                .int(info)
        }
        "sbev" | "hbevd" | "sbevd" => {
            let (vectors, lower) = (args.flag(0)?, args.flag(1)?);
            let ab = args.mat::<T>(0)?;
            fit(ab.m > 0)?;
            let (w, v, info) = solved_band(&ab, lower, vectors);
            out.reals::<T>(w)?
                .mat(if vectors { v } else { Mat::new(1, 1) })?
                .int(info)
        }
        "sbevx" | "hbevx" => {
            let (vectors, lower) = (args.flag(2)?, args.flag(4)?);
            let ab = args.mat::<T>(0)?;
            fit(ab.m > 0)?;
            let n = ab.n;
            let range = Range::read::<T>(args, 3, 0)?;
            let mut info = range.wrong(n, 11);
            let (mut w, mut z, mut m) = (vec![0.0; n], Mat::new(0, 0), 0);
            if info == 0 {
                let v;
                (w, v, info) = solved_band(&ab, lower, vectors);
                if info == 0 {
                    (w, z, m) = chosen(&w, &v, range, vectors);
                }
            }
            if !vectors || z.n == 0 {
                let columns = if vectors { range.columns(n) } else { 1 };
                z = Mat::new(if vectors { n } else { 1 }, columns);
            }
            let ifail = vec![0; if vectors { n } else { 1 }];
            out.reals::<T>(w)?
                .mat(z)?
                .int(m as i64)
                .list(&ifail, 0)?
                .int(info)
        }
        "stev" | "stevd" | "sterf" => {
            let vectors = family != "sterf" && args.flag(0)?;
            let d = args.reals::<T>(0, 0)?;
            let n = d.len();
            let e = args.reals::<T>(1, n.saturating_sub(1))?;
            let (w, v, info) = match tridiagonal::<T>(&d, &e, vectors) {
                Some((w, v)) => (w, v, 0),
                None => {
                    let nan = Mat::from_fn(n, n, |_, _| T::Real::of(f64::NAN));
                    (vec![f64::NAN; n], nan, n as i64)
                }
            };
            let out = out.reals::<T>(w)?;
            if family == "sterf" {
                return out.int(info).done();
            }
            out.mat(if vectors { v } else { Mat::new(1, 1) })?.int(info)
        }
        "stemr" => {
            let vectors = args.flag(3)?;
            let d = args.reals::<T>(0, 0)?;
            let n = d.len();
            let e = args.reals::<T>(1, n.saturating_sub(1))?;
            let range = Range::read::<T>(args, 0, 1)?;
            let mut info = range.wrong(n, 7);
            let (mut w, mut z, mut m) = (vec![0.0; n], Mat::<T::Real>::new(n, n), 0);
            if info == 0 {
                match tridiagonal::<T>(&d, &e, vectors) {
                    Some((all, v)) => {
                        let v = if vectors { v } else { Mat::new(n, n) };
                        let picked;
                        (w, picked, m) = chosen(&all, &v, range, true);
                        z.put(0, 0, &picked.sub(0..n, 0..picked.n.min(n)));
                    }
                    None => info = 1,
                }
            }
            out.int(m as i64).reals::<T>(w)?.mat(z)?.int(info)
        }
        "stebz" => stebz::<T>(args)?,
        "stein" => stein::<T>(args)?,
        "pteqr" => {
            let kind = args.int(0)?;
            let d = args.reals::<T>(0, 0)?;
            let n = d.len();
            let e = args.reals::<T>(1, n.saturating_sub(1))?;
            let z = args.mat::<T>(2)?;
            let (mut df, mut ef) = (
                d.clone(),
                e.iter().map(|&e| T::Real::of(e)).collect::<Vec<_>>(),
            );
            let mut info = pttrf(&mut df, &mut ef);
            if info > 0 || n == 0 {
                return out
                    .reals::<T>(d)?
                    .reals::<T>(e)?
                    .like(args, 2, z)?
                    .int(info)
                    .done();
            }
            fit(kind == 0 || (z.m, z.n) == (n, n))?;
            let (mut w, mut v) = (vec![f64::NAN; n], z);
            match tridiagonal::<T>(&d, &e, kind != 0) {
                Some((values, vectors)) => {
                    w = values;
                    w.reverse();
                    if kind != 0 {
                        let x = Mat::from_fn(n, n, |i, j| T::of(vectors[(i, n - 1 - j)].r()));
                        v = if kind == 1 { v.mul(&x) } else { x };
                    }
                }
                None => info = n as i64 + 1,
            }
            out.reals::<T>(w)?
                .reals::<T>(vec![0.0; e.len()])?
                .like(args, 2, v)?
                .int(info)
        }
        _ => return Ok(None),
    }
    .done()
}

/// The first and the last row, from 1, that are not 0 in each of the first `m` columns, for `n` columns.
fn support<T: Element>(z: &Mat<T>, m: usize, n: usize) -> Vec<i64> {
    let mut out = vec![0; 2 * n];
    for j in 0..m.min(n) {
        let used = |x: &T| *x != T::ZERO;
        let col = z.col(j);
        out[2 * j] = col.iter().position(used).unwrap_or(0) as i64 + 1;
        out[2 * j + 1] = col.iter().rposition(used).unwrap_or(0) as i64 + 1;
    }
    out
}
