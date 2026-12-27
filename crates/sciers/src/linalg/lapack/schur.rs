//! Eigenvalues of general matrices and of pencils, their Schur forms, and what is solved with these.
//!
//! The Schur forms are those of `linalg::schur`, which computes in double precision: `W` is `f64` or `c64`.

use faer::{Mat as Faer, c64};

use super::mat::{larfg, norm1_of, reflect_left, reflect_right};
use super::svd::{from_faer, to_faer};
use super::*;
use crate::field::Field;
use crate::linalg::eig_generalized;
use crate::linalg::schur::qz::qz_of;
use crate::linalg::schur::sylvester::{self, small_solve};
use crate::linalg::schur::{Num as Wide, Pencil, block, schur_of};
use crate::linalg::structured::balance;
use crate::par;

fn wide<T: Element, W: Wide>(a: &Mat<T>) -> Faer<W> {
    Faer::from_fn(a.m, a.n, |i, j| W::parts(a[(i, j)].r(), a[(i, j)].i()))
}

fn narrow<T: Element, W: Wide>(a: &Faer<W>) -> Mat<T> {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| {
        T::round(a[(i, j)].re(), a[(i, j)].im())
    })
}

/// The part of `a` that belongs to a Schur form.
fn quasi<T: Element, W: Wide>(a: &Mat<T>) -> Faer<W> {
    Faer::from_fn(a.m, a.n, |i, j| match i > j + usize::from(!T::complex()) {
        true => W::zero(),
        false => W::parts(a[(i, j)].r(), a[(i, j)].i()),
    })
}

impl Out {
    /// Eigenvalues: `wr` and `wi`, or `w` for complex elements.
    fn values<T: Element>(self, w: &[c64]) -> Result<Self> {
        if T::complex() {
            return self.vec(w.iter().map(|w| T::round(w.re, w.im)).collect());
        }
        let out = self.reals::<T>(w.iter().map(|w| w.re).collect())?;
        out.reals::<T>(w.iter().map(|w| w.im).collect())
    }

    /// The eigenvalues of `p`, with `beta` for a pencil.
    fn values_of<T: Element, W: Wide>(self, p: &Pencil<W>) -> Result<Self> {
        let (alpha, beta) = p.eigenvalues();
        let out = self.values::<T>(&alpha)?;
        match p.t {
            Some(_) => out.vec(beta.iter().map(|b| T::round(b.re, b.im)).collect()),
            None => Ok(out),
        }
    }
}

const NAN: c64 = c64::new(f64::NAN, f64::NAN);

/// Complex eigenvectors as LAPACK has them: for real elements, a pair is held as the real and the imaginary part of the
/// vector of the eigenvalue with the positive imaginary part.
fn columns<T: Element>(v: &Faer<c64>, w: &[c64]) -> Mat<T> {
    Mat::from_fn(v.nrows(), v.ncols(), |i, j| {
        if T::complex() || w[j].im == 0.0 {
            T::round(v[(i, j)].re, v[(i, j)].im)
        } else if w[j].im > 0.0 {
            T::of(v[(i, j)].re)
        } else {
            T::of(-v[(i, j)].im)
        }
    })
}

fn geev<T: Element>(a: &Mat<T>, left: bool, right: bool) -> Result<Out> {
    let n = a.n;
    let empty = |on: bool| if on { Mat::new(n, n) } else { Mat::new(1, n) };
    if n == 0 {
        return Out::default()
            .values::<T>(&[])?
            .mat(empty(left))?
            .mat(empty(right))?
            .int(0)
            .ok();
    }
    let found = match a.finite() {
        true => par::with(n, |par| T::Faer::eig(to_faer(a).as_ref(), left, right, par)),
        false => None,
    };
    let Some((w, l, r)) = found else {
        let nan = |on: bool| empty(on).map(|x| if on { T::of(f64::NAN) } else { x });
        let out = Out::default().values::<T>(&vec![NAN; n])?;
        return out.mat(nan(left))?.mat(nan(right))?.int(n as i64).ok();
    };
    let w: Vec<c64> = w.into_iter().map(|w| c64::new(w.re(), w.im())).collect();
    let unit = |v: Option<Faer<<T::Faer as Field>::Complexified>>| {
        let Some(v) = v else { return empty(false) };
        let mut v = Faer::from_fn(n, n, |i, j| c64::new(v[(i, j)].re(), v[(i, j)].im()));
        for (j, w) in w.iter().enumerate() {
            let col = v.col_as_slice_mut(j);
            let big = col.iter().fold(0.0f64, |m, x| m.max(x.norm()));
            let norm = big
                * col
                    .iter()
                    .map(|x| (x.norm() / big).powi(2))
                    .sum::<f64>()
                    .sqrt();
            // The largest element of a complex vector is real.
            let mut turn = c64::new(1.0 / norm, 0.0);
            if T::complex() || w.im != 0.0 {
                let largest = col
                    .iter()
                    .find(|x| x.norm() == big)
                    .copied()
                    .unwrap_or(turn);
                turn = c64::new(largest.re / big / norm, -largest.im / big / norm);
            }
            col.iter_mut().for_each(|x| *x *= turn);
        }
        columns(&v, &w)
    };
    let (l, r) = (unit(l), unit(r));
    Out::default().values::<T>(&w)?.mat(l)?.mat(r)?.int(0).ok()
}

fn ggev<T: Element>(args: &Args<'_>) -> Result<Out> {
    let (left, right) = (args.flag(0)?, args.flag(1)?);
    let (a, b) = (args.square::<T>(0)?, args.square::<T>(1)?);
    let n = a.n;
    fit(b.n == n)?;
    let array = |a: &Mat<T>| -> Result<Array> { Ok(Array::from_vec(a.data.clone(), &[n, n])?.t()) };
    let empty = |on: bool| if on { Mat::new(n, n) } else { Mat::new(1, n) };
    if n == 0 {
        let out = Out::default().values::<T>(&[])?.vec::<T>(vec![])?;
        return out.mat(empty(left))?.mat(empty(right))?.int(0).ok();
    }
    let Ok(e) = eig_generalized(&array(&a)?, &array(&b)?, left, right) else {
        let nan = |on: bool| empty(on).map(|x| if on { T::of(f64::NAN) } else { x });
        let out = Out::default()
            .values::<T>(&vec![NAN; n])?
            .vec(vec![T::of(f64::NAN); n])?;
        return out.mat(nan(left))?.mat(nan(right))?.int(n as i64).ok();
    };
    let list = |a: &Array| -> Result<Vec<c64>> {
        let v = a
            .astype(DType::C128)?
            .to_vec::<Complex<f64>>()
            .unwrap_or_default();
        Ok(v.into_iter().map(|x| c64::new(x.re, x.im)).collect())
    };
    let (alpha, beta) = (list(&e.alpha)?, list(&e.beta)?);
    // The largest sum of the magnitudes of both parts is 1.
    let vectors = |v: Option<Array>| -> Result<Mat<T>> {
        let Some(v) = v else { return Ok(empty(false)) };
        let v = list(&v.t())?;
        let mut v = Faer::from_fn(n, n, |i, j| v[j * n + i]);
        for j in 0..n {
            let col = v.col_as_slice_mut(j);
            let big = col
                .iter()
                .fold(0.0f64, |m, x| m.max(x.re.abs() + x.im.abs()));
            col.iter_mut().for_each(|x| *x /= big);
        }
        Ok(columns(&v, &alpha))
    };
    let out = Out::default()
        .values::<T>(&alpha)?
        .vec(beta.iter().map(|b| T::round(b.re, b.im)).collect())?;
    out.mat(vectors(e.vl)?)?.mat(vectors(e.vr)?)?.int(0).ok()
}

/// `(lo, hi, scale)`, from 0, and `a` balanced in place. `None` for NaNs.
fn gebal<T: Element>(
    a: &mut Mat<T>,
    permute: bool,
    scale: bool,
) -> Option<(usize, usize, Vec<f64>)> {
    let n = a.n;
    let mut d = vec![1.0; n];
    let (mut lo, mut end) = (0, n);
    let zero = |a: &Mat<T>, i: usize, j: usize| i == j || a[(i, j)] == T::ZERO;
    if permute {
        // Rows that are 0 off the diagonal go to the bottom, and such columns to the left.
        let mut again = true;
        'rows: while again {
            again = false;
            for i in (0..end).rev() {
                if i < end && (0..end).all(|j| zero(a, i, j)) {
                    d[end - 1] = i as f64 + 1.0;
                    a.swap_cols(i, end - 1);
                    a.swap_rows(i, end - 1, 0..n);
                    again = true;
                    if end == 1 {
                        break 'rows;
                    }
                    end -= 1;
                }
            }
        }
        again = end > 1;
        while again {
            again = false;
            let first = lo;
            for j in first..end {
                if j >= lo && (lo..end).all(|i| zero(a, i, j)) {
                    d[lo] = j as f64 + 1.0;
                    a.swap_cols(j, lo);
                    a.swap_rows(j, lo, lo..n);
                    again = true;
                    lo += 1;
                }
            }
        }
    }
    if scale && lo + 1 < end {
        if !a.finite() {
            return None;
        }
        let (mut f, mut by) = (to_faer(&a.sub(0..n, 0..n)), vec![1.0; n]);
        balance(&mut f, &mut by, lo, end - 1);
        a.put(0, 0, &from_faer(f.as_ref()));
        d[lo..end].copy_from_slice(&by[lo..end]);
    }
    Some((lo, end.max(1) - 1, d))
}

/// The Hessenberg form of `a[lo..=hi, lo..=hi]` in place, with the reflectors under it, and their factors.
fn gehrd<T: Element>(a: &mut Mat<T>, lo: usize, hi: usize) -> Vec<T> {
    let n = a.n;
    let mut tau = vec![T::ZERO; n.max(1) - 1];
    for (i, tau) in tau.iter_mut().enumerate().take(hi).skip(lo) {
        let mut v = a.col(i)[i + 1..=hi].to_vec();
        let (beta, t) = larfg(v[0], &mut v[1..]);
        v[0] = T::ONE;
        reflect_right(a, 0..hi + 1, i + 1, &v, t);
        reflect_left(a, i + 1, i + 1..n, &v, t.conj());
        v[0] = beta;
        a.col_mut(i)[i + 1..=hi].copy_from_slice(&v);
        *tau = t;
    }
    tau
}

/// `op(a)` with its rows and columns in reverse, which is a Schur form again.
fn reversed<W: Wide>(a: &Faer<W>, conj: bool) -> Faer<W> {
    let n = a.nrows();
    Faer::from_fn(n, n, |i, j| {
        let x = a[(n - 1 - j, n - 1 - i)];
        if conj { x.conj() } else { x }
    })
}

/// The `x` of `op(a) @ x + sign * x @ op(b) = c`, and whether something had to be perturbed.
fn trsyl<W: Wide>(
    a: &Faer<W>,
    op_a: Trans,
    b: &Faer<W>,
    op_b: Trans,
    sign: f64,
    mut c: Faer<W>,
) -> (Faer<W>, bool) {
    let apply = |a: &Faer<W>, op: Trans| match op {
        Trans::No => a.clone(),
        op => reversed(a, op == Trans::Adjoint),
    };
    let turn = |c: Faer<W>| match (op_a == Trans::No, op_b == Trans::No) {
        (true, true) => c,
        (rows, cols) => {
            let (m, n) = (c.nrows(), c.ncols());
            Faer::from_fn(m, n, |i, j| {
                c[(
                    if rows { i } else { m - 1 - i },
                    if cols { j } else { n - 1 - j },
                )]
            })
        }
    };
    let (a, mut b) = (apply(a, op_a), apply(b, op_b));
    if sign < 0.0 {
        b = -b;
    }
    c = turn(c);
    let perturbed = sylvester::solve(a.as_ref(), b.as_ref(), c.as_mut(), false);
    (turn(c), perturbed)
}

/// The pairs `(a, d)` and `(b, e)` in generalized Schur form.
struct Coupled<'a, W> {
    a: &'a Faer<W>,
    d: &'a Faer<W>,
    b: &'a Faer<W>,
    e: &'a Faer<W>,
}

impl<W: Wide> Coupled<'_, W> {
    /// `(r, l)` in place of `(c, f)`, with `a@r - l@b = c` and `d@r - l@e = f`, or if `adjoint` with `a^H@r + d^H@l = c`
    /// and `r@b^H + l@e^H = -f`. `true` if the pairs have eigenvalues so close that something had to be perturbed.
    fn solve(&self, adjoint: bool, c: &mut Faer<W>, f: &mut Faer<W>) -> bool {
        let Coupled { a, d, b, e } = self;
        let starts = |s: &Faer<W>| {
            let (mut k, mut out) = (0, vec![]);
            while k < s.nrows() {
                let size = block(s.as_ref(), k);
                out.push((k, size));
                k += size;
            }
            out
        };
        let (mut rows, mut cols) = (starts(a), starts(b));
        if adjoint {
            cols.reverse();
        } else {
            rows.reverse();
        }
        let size = |a: &Faer<W>| {
            a.col_iter()
                .flat_map(|c| c.iter())
                .fold(0.0f64, |m, x| m.max(x.modulus()))
        };
        let least = (W::EPS * [a, d, b, e].iter().fold(0.0f64, |m, a| m.max(size(a))))
            .max(f64::MIN_POSITIVE);
        let (m, n) = (c.nrows(), c.ncols());
        let mut perturbed = false;
        for &(j, q) in &cols {
            for &(i, p) in &rows {
                // The unknowns are r, then l, row by row.
                let count = p * q;
                let mut system = vec![W::zero(); 4 * count * count];
                let mut rhs = vec![W::zero(); 2 * count];
                for x in 0..p {
                    for y in 0..q {
                        let at = x * q + y;
                        (rhs[at], rhs[count + at]) = (c[(i + x, j + y)], f[(i + x, j + y)]);
                        let (first, second) = (2 * count * at, 2 * count * (count + at));
                        for h in 0..p {
                            let to = h * q + y;
                            if adjoint {
                                system[first + to] += a[(i + h, i + x)].conj();
                                system[first + count + to] += d[(i + h, i + x)].conj();
                            } else {
                                system[first + to] += a[(i + x, i + h)];
                                system[second + to] += d[(i + x, i + h)];
                            }
                        }
                        for h in 0..q {
                            let to = x * q + h;
                            if adjoint {
                                system[second + to] += -b[(j + y, j + h)].conj();
                                system[second + count + to] += -e[(j + y, j + h)].conj();
                            } else {
                                system[first + count + to] += -b[(j + h, j + y)];
                                system[second + count + to] += -e[(j + h, j + y)];
                            }
                        }
                    }
                }
                perturbed |= small_solve(&mut system, &mut rhs, least);
                let (r, l) = rhs.split_at(count);
                for x in 0..p {
                    for y in 0..q {
                        let (r, l) = (r[x * q + y], l[x * q + y]);
                        (c[(i + x, j + y)], f[(i + x, j + y)]) = (r, l);
                        if adjoint {
                            for h in i + p..m {
                                c[(h, j + y)] +=
                                    -(a[(i + x, h)].conj() * r + d[(i + x, h)].conj() * l);
                            }
                            for h in 0..j {
                                f[(i + x, h)] +=
                                    r * b[(h, j + y)].conj() + l * e[(h, j + y)].conj();
                            }
                        } else {
                            for h in 0..i {
                                c[(h, j + y)] += -(a[(h, i + x)] * r);
                                f[(h, j + y)] += -(d[(h, i + x)] * r);
                            }
                            for h in j + q..n {
                                c[(i + x, h)] += l * b[(j + y, h)];
                                f[(i + x, h)] += l * e[(j + y, h)];
                            }
                        }
                    }
                }
            }
        }
        perturbed
    }

    /// An estimate of the smallest singular value of the system, from above: by the iteration for the largest one of its
    /// inverse, or if `one` by the 1-norm of the inverse.
    fn separation(&self, one: bool) -> f64 {
        let (m, n) = (self.a.nrows(), self.b.nrows());
        let count = m * n;
        let split = |x: &[c64]| {
            let part = |at: usize| {
                Faer::from_fn(m, n, |i, j| {
                    W::parts(x[at + j * m + i].re, x[at + j * m + i].im)
                })
            };
            (part(0), part(count))
        };
        let apply = |x: &mut [c64], adjoint: bool| {
            let (mut c, mut f) = split(x);
            self.solve(adjoint, &mut c, &mut f);
            for j in 0..n {
                for i in 0..m {
                    (x[j * m + i], x[count + j * m + i]) = (c[(i, j)].c(), f[(i, j)].c());
                }
            }
        };
        if one {
            return 1.0 / inverse_norm::<W>(2 * count, |x, adjoint| apply(x, adjoint));
        }
        let norm = |x: &[c64]| x.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        let mut x: Vec<c64> = (0..2 * count)
            .map(|i| c64::new(1.0 + (i % 7) as f64 / 7.0, 0.0))
            .collect();
        let mut largest = 0.0f64;
        for step in 0..100 {
            let size = norm(&x);
            x.iter_mut().for_each(|x| *x /= size);
            apply(&mut x, step % 2 == 1);
            let old = largest;
            largest = largest.max(norm(&x));
            if step > 5 && largest <= 1.001 * old {
                break;
            }
        }
        1.0 / largest
    }
}

/// An estimate of the 1-norm of the matrix of order `n` with which `apply` multiplies.
fn inverse_norm<W: Wide>(n: usize, mut apply: impl FnMut(&mut [c64], bool)) -> f64 {
    if W::REAL {
        norm1_of::<f64>(n, |x, adjoint| {
            let mut y: Vec<c64> = x.data.iter().map(|&x| c64::new(x, 0.0)).collect();
            apply(&mut y, adjoint);
            x.data = y.iter().map(|y| y.re).collect();
        })
    } else {
        norm1_of::<Complex<f64>>(n, |x, adjoint| {
            let mut y: Vec<c64> = x.data.iter().map(|x| c64::new(x.re, x.im)).collect();
            apply(&mut y, adjoint);
            x.data = y.iter().map(|y| Complex { re: y.re, im: y.im }).collect();
        })
    }
}

fn frobenius<W: Wide>(a: &Faer<W>) -> f64 {
    a.col_iter()
        .flat_map(|c| c.iter())
        .fold(0.0f64, |m, x| m.hypot(x.modulus()))
}

/// Moves the block at `from` to where the one at `to` is, by swaps with its neighbours.
fn relocate<W: Wide>(p: &mut Pencil<W>, from: usize, to: usize) -> Result<()> {
    let start = |p: &Pencil<W>, k: usize| k - usize::from(k > 0 && p.s[(k, k - 1)] != W::zero());
    let n = p.s.nrows();
    let (mut here, mut to) = (start(p, from), start(p, to));
    let (size, last) = (block(p.s.as_ref(), here), block(p.s.as_ref(), to));
    if here < to {
        to = (to + last).saturating_sub(size);
    }
    p.near_one(|p| {
        while here < to && here + size < n {
            let next = block(p.s.as_ref(), here + size);
            p.swap(here, size, next)?;
            here += next;
        }
        while here > to {
            let before = here - start(p, here - 1);
            p.swap(here - before, before, size)?;
            here -= before;
        }
        Ok(())
    })
}

/// `trexc` and `tgexc`, whose arrays are `(a, q)` and `(a, b, q, z)`.
fn exchange<T: Element, W: Wide>(args: &Args<'_>, pair: bool) -> Result<Out> {
    let (from, to) = (args.int(0)?, args.int(1)?);
    let a = args.square::<T>(0)?;
    let n = a.n;
    let kept = |i: usize, wanted: bool| -> Result<Faer<W>> {
        Ok(if wanted {
            wide(&args.shaped::<T>(i, n, n)?)
        } else {
            Faer::identity(n, n)
        })
    };
    let (q, z) = if pair {
        (Some(kept(2, args.flag(2)?)?), kept(3, args.flag(3)?)?)
    } else {
        (None, kept(1, args.flag(2)?)?)
    };
    let t = if pair {
        Some(quasi(&args.shaped::<T>(1, n, n)?.triangle(false, false)))
    } else {
        None
    };
    let mut p = Pencil {
        s: quasi(&a),
        t,
        q,
        z,
    };
    let first = if pair { 12 } else { 7 };
    let inside = |k: i64| k >= 1 && k <= n as i64;
    let info = if n > 0 && !inside(from) {
        -first
    } else if n > 0 && !inside(to) {
        -first - 1
    } else if n > 1 && from != to {
        i64::from(relocate(&mut p, size(from - 1), size(to - 1)).is_err())
    } else {
        0
    };
    let put = |out: Out, i: usize, x: &Faer<W>, wanted: bool| match wanted {
        true => out.like(args, i, narrow::<T, W>(x)),
        false => out.like(args, i, args.mat::<T>(i)?),
    };
    let mut out = Out::default().like(args, 0, narrow::<T, W>(&p.s))?;
    if let (Some(t), Some(q)) = (&p.t, &p.q) {
        out = put(out, 1, t, true)?;
        out = put(out, 2, q, args.flag(2)?)?;
        out = put(out, 3, &p.z, args.flag(3)?)?;
    } else {
        out = put(out, 1, &p.z, args.flag(2)?)?;
    }
    out.int(info).ok()
}

fn trsen<T: Element, W: Wide>(args: &Args<'_>) -> Result<Out> {
    let (conditions, separations, wanted) = (
        args.is(0, b'e')? || args.is(0, b'b')?,
        args.is(0, b'v')? || args.is(0, b'b')?,
        args.flag(1)?,
    );
    let t = args.square::<T>(1)?;
    let n = t.n;
    let select: Vec<bool> = args.list(0, n)?.iter().map(|&x| x != 0).collect();
    let z = if wanted {
        wide(&args.shaped::<T>(2, n, n)?)
    } else {
        Faer::identity(n, n)
    };
    let mut p = Pencil {
        s: quasi(&t),
        t: None,
        q: None,
        z,
    };
    let moved = p.reorder(select);
    let info = i64::from(moved.is_err());
    let m = moved.unwrap_or(0);
    let (mut s, mut sep) = (0.0, 0.0);
    if info == 0 && (m == 0 || m == n) {
        (s, sep) = (1.0, t.norm1());
    } else if info == 0 {
        let part =
            |i: usize, j: usize, r: usize, c: usize| p.s.as_ref().submatrix(i, j, r, c).to_owned();
        let (t11, t12, t22) = (
            part(0, 0, m, m),
            part(0, m, m, n - m),
            part(m, m, n - m, n - m),
        );
        let norm = frobenius(&trsyl(&t11, Trans::No, &t22, Trans::No, -1.0, t12).0);
        s = 1.0 / 1f64.hypot(norm);
        if separations {
            sep = 1.0
                / inverse_norm::<W>(m * (n - m), |x, adjoint| {
                    let c =
                        Faer::from_fn(m, n - m, |i, j| W::parts(x[j * m + i].re, x[j * m + i].im));
                    let op = if adjoint { Trans::Adjoint } else { Trans::No };
                    let (y, _) = trsyl(&t11, op, &t22, op, -1.0, c);
                    x.iter_mut()
                        .enumerate()
                        .for_each(|(i, x)| *x = y[(i % m, i / m)].c());
                });
        }
    }
    let q = if wanted {
        narrow(&p.z)
    } else {
        args.mat::<T>(2)?
    };
    let out = Out::default()
        .like(args, 1, narrow::<T, W>(&p.s))?
        .like(args, 2, q)?;
    let out = out
        .values_of::<T, W>(&p)?
        .int(if info == 0 { m as i64 } else { 0 });
    let out = out.real::<T>(if conditions { s } else { 0.0 });
    out.real::<T>(if separations { sep } else { 0.0 })
        .int(info)
        .ok()
}

fn tgsen<T: Element, W: Wide>(args: &Args<'_>) -> Result<Out> {
    let (job, left, right) = (args.int(0)?, args.flag(1)?, args.flag(2)?);
    let a = args.square::<T>(1)?;
    let n = a.n;
    let b = args.shaped::<T>(2, n, n)?;
    let select: Vec<bool> = args.list(0, n)?.iter().map(|&x| x != 0).collect();
    let kept = |i: usize, wanted: bool| -> Result<Faer<W>> {
        Ok(if wanted {
            wide(&args.shaped::<T>(i, n, n)?)
        } else {
            Faer::identity(n, n)
        })
    };
    let mut p = Pencil {
        s: quasi(&a),
        t: Some(quasi(&b.triangle(false, false))),
        q: Some(kept(3, left)?),
        z: kept(4, right)?,
    };
    let moved = p.reorder(select);
    let info = i64::from(moved.is_err());
    let m = moved.unwrap_or(0);
    let (mut pl, mut pr, mut dif) = (0.0, 0.0, [0.0; 2]);
    let (projections, separations) = (matches!(job, 1 | 4 | 5), matches!(job, 2..=5));
    let t = p.t.as_ref().expect("a pair");
    if info == 0 && (m == 0 || m == n) {
        if projections {
            (pl, pr) = (1.0, 1.0);
        }
        if separations {
            dif = [frobenius(&p.s).hypot(frobenius(t)); 2];
        }
    } else if info == 0 {
        let part = |a: &Faer<W>, i: usize, j: usize, r: usize, c: usize| {
            a.as_ref().submatrix(i, j, r, c).to_owned()
        };
        let [a1, b1] = [&p.s, t].map(|a| part(a, 0, 0, m, m));
        let [a2, b2] = [&p.s, t].map(|a| part(a, m, m, n - m, n - m));
        if projections {
            let [mut r, mut l] = [&p.s, t].map(|a| part(a, 0, m, m, n - m));
            Coupled {
                a: &a1,
                d: &b1,
                b: &a2,
                e: &b2,
            }
            .solve(false, &mut r, &mut l);
            (pl, pr) = (
                1.0 / 1f64.hypot(frobenius(&r)),
                1.0 / 1f64.hypot(frobenius(&l)),
            );
        }
        if separations {
            let one = matches!(job, 3 | 5);
            dif = [
                Coupled {
                    a: &a1,
                    d: &b1,
                    b: &a2,
                    e: &b2,
                }
                .separation(one),
                Coupled {
                    a: &a2,
                    d: &b2,
                    b: &a1,
                    e: &b1,
                }
                .separation(one),
            ];
        }
    }
    let out =
        Out::default()
            .like(args, 1, narrow::<T, W>(&p.s))?
            .like(args, 2, narrow::<T, W>(t))?;
    let out = out.values_of::<T, W>(&p)?;
    let put = |out: Out, i: usize, x: &Faer<W>, wanted: bool| match wanted {
        true => out.like(args, i, narrow::<T, W>(x)),
        false => out.like(args, i, args.mat::<T>(i)?),
    };
    let out = put(out, 3, p.q.as_ref().expect("a pair"), left)?;
    let out = put(out, 4, &p.z, right)?.int(if info == 0 { m as i64 } else { 0 });
    out.real::<T>(pl)
        .real::<T>(pr)
        .reals::<T>(dif.to_vec())?
        .int(info)
        .ok()
}

fn tgsyl<T: Element, W: Wide>(args: &Args<'_>) -> Result<Out> {
    let (adjoint, job) = (!args.is(0, b'n')?, args.int(1)?);
    let (a, b) = (args.square::<T>(0)?, args.square::<T>(1)?);
    let (m, n) = (a.n, b.n);
    let (c, f) = (args.shaped::<T>(2, m, n)?, args.shaped::<T>(5, m, n)?);
    let (a, b) = (quasi::<T, W>(&a), quasi::<T, W>(&b));
    let d = quasi(&args.shaped::<T>(3, m, m)?.triangle(false, false));
    let e = quasi(&args.shaped::<T>(4, n, n)?.triangle(false, false));
    let system = Coupled {
        a: &a,
        d: &d,
        b: &b,
        e: &e,
    };
    let (mut c, mut f) = (wide(&c), wide(&f));
    let (mut perturbed, mut dif) = (false, 0.0);
    if m > 0 && n > 0 {
        if adjoint || job <= 2 {
            perturbed = system.solve(adjoint, &mut c, &mut f);
        }
        if !adjoint && job > 0 {
            dif = system.separation(false);
        }
    }
    let out =
        Out::default()
            .like(args, 2, narrow::<T, W>(&c))?
            .like(args, 5, narrow::<T, W>(&f))?;
    out.real::<T>(1.0)
        .real::<T>(dif)
        .int(i64::from(perturbed))
        .ok()
}

/// The families that compute in `W`.
fn wider<T: Element, W: Wide>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let nan = |on: bool, n: usize| match on {
        true => Mat::from_fn(n, n, |_, _| T::of(f64::NAN)),
        false => Mat::new(1, n),
    };
    let kept = |on: bool, x: &Faer<W>| {
        if on {
            narrow(x)
        } else {
            Mat::<T>::new(1, x.ncols())
        }
    };
    match family {
        "gees" => {
            let vectors = args.flag(0)?;
            let a = args.square::<T>(0)?;
            let n = a.n;
            let Ok(p) = schur_of(wide::<T, W>(&a)) else {
                let out = Out::default()
                    .like(args, 0, nan(true, n))?
                    .values::<T>(&vec![NAN; n])?;
                return out.mat(nan(vectors, n))?.int(n as i64).done();
            };
            let out = Out::default().like(args, 0, narrow::<T, W>(&p.s))?;
            out.values_of::<T, W>(&p)?.mat(kept(vectors, &p.z))?.int(0)
        }
        "gges" => {
            let (left, right) = (args.flag(0)?, args.flag(1)?);
            let (a, b) = (args.square::<T>(0)?, args.square::<T>(1)?);
            let n = a.n;
            fit(b.n == n)?;
            let Ok(p) = qz_of(wide::<T, W>(&a), wide::<T, W>(&b)) else {
                let out =
                    Out::default()
                        .like(args, 0, nan(true, n))?
                        .like(args, 1, nan(true, n))?;
                let out = out
                    .values::<T>(&vec![NAN; n])?
                    .vec(vec![T::of(f64::NAN); n])?;
                return out
                    .mat(nan(left, n))?
                    .mat(nan(right, n))?
                    .int(n as i64)
                    .done();
            };
            let (t, q) = (p.t.as_ref().expect("a pair"), p.q.as_ref().expect("a pair"));
            let out = Out::default().like(args, 0, narrow::<T, W>(&p.s))?.like(
                args,
                1,
                narrow::<T, W>(t),
            )?;
            out.values_of::<T, W>(&p)?
                .mat(kept(left, q))?
                .mat(kept(right, &p.z))?
                .int(0)
        }
        "trsyl" => {
            let (a, b) = (args.square::<T>(0)?, args.square::<T>(1)?);
            let c = args.shaped::<T>(2, a.n, b.n)?;
            let (op_a, op_b, sign) = (args.op(0)?, args.op(1)?, args.int(2)?);
            if T::complex() && (args.is(0, b't')? || args.is(1, b't')?) {
                let info = if args.is(0, b't')? { -1 } else { -2 };
                return Out::default()
                    .like(args, 2, c)?
                    .real::<T>(0.0)
                    .int(info)
                    .done();
            }
            let (x, perturbed) =
                trsyl::<W>(&quasi(&a), op_a, &quasi(&b), op_b, sign as f64, wide(&c));
            Out::default()
                .like(args, 2, narrow::<T, W>(&x))?
                .real::<T>(1.0)
                .int(i64::from(perturbed))
        }
        "trexc" => exchange::<T, W>(args, false)?,
        "tgexc" => exchange::<T, W>(args, true)?,
        "trsen" => trsen::<T, W>(args)?,
        "tgsen" => tgsen::<T, W>(args)?,
        "tgsyl" => tgsyl::<T, W>(args)?,
        _ => return Ok(None),
    }
    .done()
}

pub(super) fn run<T: Element>(family: &str, args: &Args<'_>) -> Result<Option<Out>> {
    let out = Out::default();
    match family {
        "geev" => geev(&args.square::<T>(0)?, args.flag(0)?, args.flag(1)?)?,
        "ggev" => ggev::<T>(args)?,
        "gebal" => {
            let (scale, permute) = (args.flag(0)?, args.flag(1)?);
            let mut a = args.mat::<T>(0)?;
            fit(a.m >= a.n)?;
            let n = a.n;
            match gebal(&mut a, permute, scale) {
                Some((lo, hi, d)) => {
                    let hi = if n == 0 { -1 } else { hi as i64 };
                    out.like(args, 0, a)?
                        .int(lo as i64)
                        .int(hi)
                        .reals::<T>(d)?
                        .int(0)
                }
                None => out
                    .like(args, 0, a)?
                    .int(0)
                    .int(0)
                    .reals::<T>(vec![1.0; n])?
                    .int(-3),
            }
        }
        "gehrd" | "orghr" | "unghr" => {
            let (lo, hi) = (args.int(0)?, args.int(1)?);
            let mut a = args.square::<T>(0)?;
            let n = a.n;
            let last = n.max(1) as i64 - 1;
            // Arguments number 2 and 3 of LAPACK.
            let info = if lo < 0 || lo > last {
                -2
            } else if hi < lo.min(last) || hi > last {
                -3
            } else {
                0
            };
            let (lo, hi) = (size(lo), size(hi));
            if family == "gehrd" {
                let tau = if info == 0 {
                    gehrd(&mut a, lo, hi)
                } else {
                    vec![T::ZERO; n.max(1) - 1]
                };
                return out.like(args, 0, a)?.vec(tau)?.int(info).done();
            }
            let tau = args.vec::<T>(1, n.max(1) - 1)?;
            if info == 0 && n > 0 {
                let v = a.sub(lo + 1..hi + 1, lo..hi);
                a = Mat::eye(n, n);
                a.put(lo + 1, lo + 1, &super::qr::orgqr(&v, &tau[lo..hi], hi - lo));
            }
            out.like(args, 0, a)?.int(info)
        }
        _ if T::complex() => return wider::<T, c64>(family, args),
        _ => return wider::<T, f64>(family, args),
    }
    .done()
}
