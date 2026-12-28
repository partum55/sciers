//! Vectors: rotations, sums and norms.
//!
//! `rotg`, `rotmg` and `rotm` follow those of the reference BLAS 3.12.1.

use rayon::prelude::*;

use super::level2::add;
use super::{Element, simd};
use crate::par;

/// How many elements the loops that sum take at once, so that the compiler can use vector registers.
const LANES: usize = 32;

/// The sum of `f(x[i], y[i])`.
#[inline(always)]
pub(super) fn sum<T: Element, S: Element>(x: &[T], y: &[T], f: impl Fn(T, T) -> S) -> S {
    let ((xs, xt), (ys, yt)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    let mut lanes = [S::ZERO; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for i in 0..LANES {
            lanes[i] += f(x[i], y[i]);
        }
    }
    let mut s = S::ZERO;
    for (&x, &y) in xt.iter().zip(yt) {
        s += f(x, y);
    }
    if !xs.is_empty() {
        lanes.iter().for_each(|&x| s += x);
    }
    s
}

/// The sum of `x[i].conj() * y[i]`, or of `x[i] * y[i]`.
#[inline(always)]
pub(super) fn product<T: Element>(x: &[T], y: &[T], conj: bool) -> T {
    if !T::DTYPE.is_complex() {
        return sum(x, y, |x, y| x * y);
    }
    // Real and imaginary parts apart: the compiler finds no vectors in products of complex numbers.
    let sign = |x: T| if conj { -x.im() } else { x.im() };
    let re = |x: T, y: T| x.re() * y.re() - sign(x) * y.im();
    let im = |x: T, y: T| x.re() * y.im() + sign(x) * y.re();
    const LANES: usize = 16;
    let ((xs, xt), (ys, yt)) = (x.as_chunks::<LANES>(), y.as_chunks::<LANES>());
    let mut lanes = [[T::Real::ZERO; LANES]; 2];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[0][l] += re(x[l], y[l]);
            lanes[1][l] += im(x[l], y[l]);
        }
    }
    let mut s = [T::Real::ZERO; 2];
    for (&x, &y) in xt.iter().zip(yt) {
        s[0] += re(x, y);
        s[1] += im(x, y);
    }
    if !xs.is_empty() {
        for (s, lanes) in s.iter_mut().zip(lanes) {
            lanes.iter().for_each(|&x| *s += x);
        }
    }
    T::new(s[0], s[1])
}

/// How many elements of a long vector a thread takes at once. Sums do not depend on the number of threads.
const PART: usize = 1 << 15;

/// The sum of `f` over the parts of two vectors.
fn total<T: Element, S: Element>(x: &[T], y: &[T], f: impl Fn(&[T], &[T]) -> S + Sync) -> S {
    let f = |x: &[T], y: &[T]| {
        simd(
            #[inline(always)]
            || f(x, y),
        )
    };
    if x.len() < par::WORK {
        return f(x, y);
    }
    let parts: Vec<S> = par::with(usize::MAX, |_| {
        let parts = x.par_chunks(PART).zip(y.par_chunks(PART));
        parts.map(|(x, y)| f(x, y)).collect()
    });
    parts.into_iter().fold(S::ZERO, |a, b| a + b)
}

/// Writes `f(x[i], y[i])` to `out[i]`. `f` has to hold its numbers and not borrow them: the compiler makes no
/// vectors of a loop that may write to them.
pub(super) fn map<T: Element>(
    x: &[T],
    y: &[T],
    out: &mut [T],
    f: impl Fn(T, T) -> T + Sync + Copy + 'static,
) {
    let part = move |out: &mut [T], x: &[T], y: &[T]| {
        simd(
            #[inline(always)]
            move || {
                for ((out, &x), &y) in out.iter_mut().zip(x).zip(y) {
                    *out = f(x, y);
                }
            },
        )
    };
    if x.len() < par::WORK {
        return part(out, x, y);
    }
    par::with(usize::MAX, |_| {
        (out.par_chunks_mut(PART)
            .zip(x.par_chunks(PART))
            .zip(y.par_chunks(PART)))
        .for_each(|((out, x), y)| part(out, x, y));
    });
}

fn same_length<T>(x: &[T], y: &[T]) {
    assert_eq!(x.len(), y.len(), "the vectors differ in length");
}

/// `y += a * x`. Does nothing if `a` is 0.
///
/// ```
/// let mut y = [1.0, 2.0];
/// sciers::linalg::blas::axpy(2.0, &[10.0, 20.0], &mut y);
/// assert_eq!(y, [21.0, 42.0]);
/// ```
pub fn axpy<T: Element>(a: T, x: &[T], y: &mut [T]) {
    same_length(x, y);
    if a != T::ZERO {
        simd(
            #[inline(always)]
            || add(a, x, y),
        );
    }
}

/// `x *= a`.
pub fn scal<T: Element>(a: T, x: &mut [T]) {
    simd(
        #[inline(always)]
        || x.iter_mut().for_each(|x| *x = a * *x),
    );
}

/// `x *= a` for a real `a`: `csscal` and `zdscal`.
pub fn scal_real<T: Element>(a: T::Real, x: &mut [T]) {
    simd(
        #[inline(always)]
        || {
            x.iter_mut()
                .for_each(|x| *x = T::new(a * x.re(), a * x.im()));
        },
    );
}

/// The sum of `x[i] * y[i]`: `dot`, and `dotu` of complex numbers.
pub fn dot<T: Element>(x: &[T], y: &[T]) -> T {
    same_length(x, y);
    total(
        x,
        y,
        #[inline(always)]
        |x, y| product(x, y, false),
    )
}

/// The sum of `x[i].conj() * y[i]`.
pub fn dotc<T: Element>(x: &[T], y: &[T]) -> T {
    same_length(x, y);
    total(
        x,
        y,
        #[inline(always)]
        |x, y| product(x, y, true),
    )
}

/// Factors that bring `largest`, which is finite and not 0, near 1. Their product is a power of two, by which nothing
/// loses digits, and too large for one factor if `largest` is denormal.
pub(crate) fn to_one(largest: f64) -> [f64; 2] {
    let k = -largest.log2().floor() as i32;
    [2f64.powi(k / 2), 2f64.powi(k - k / 2)]
}

/// The Euclidean norm, without overflow or underflow on the way.
pub fn nrm2<T: Element>(x: &[T]) -> T::Real {
    let squares = |scale: [f64; 2]| {
        total(
            x,
            x,
            #[inline(always)]
            |x, _| {
                sum::<T, f64>(x, x, |x, _| {
                    let (re, im): (f64, f64) = (x.re().into(), x.im().into());
                    let (re, im) = (re * scale[0] * scale[1], im * scale[0] * scale[1]);
                    re * re + im * im
                })
            },
        )
    };
    let s = squares([1.0; 2]);
    // Squares that underflow are less than 1e-307 each, too little to be seen in this.
    if s.is_nan() || (1e-280..=f64::MAX).contains(&s) {
        return T::Real::round(s.sqrt(), 0.0);
    }
    let largest = x.iter().fold(0.0f64, |m, x| {
        let (re, im): (f64, f64) = (x.re().into(), x.im().into());
        m.max(re.abs()).max(im.abs())
    });
    if largest == 0.0 || largest.is_infinite() {
        return T::Real::round(largest, 0.0);
    }
    let scale = to_one(largest);
    T::Real::round(squares(scale).sqrt() / scale[0] / scale[1], 0.0)
}

#[inline(always)]
fn magnitude<T: Element>(x: T) -> T::Real {
    let abs = |x: T::Real| if x < T::Real::ZERO { -x } else { x };
    abs(x.re()) + abs(x.im())
}

/// The sum of the magnitudes, `|re| + |im|` for complex numbers.
pub fn asum<T: Element>(x: &[T]) -> T::Real {
    total(
        x,
        x,
        #[inline(always)]
        |x, _| sum(x, x, |x, _| magnitude(x)),
    )
}

/// Where the first of the elements of the largest magnitude is, `|re| + |im|` for complex numbers.
///
/// As in the reference BLAS, a NaN counts only as the first element, which nothing is larger than.
pub fn iamax<T: Element>(x: &[T]) -> Option<usize> {
    const BLOCK: usize = 512;
    let mut best = (0, magnitude(*x.first()?));
    simd(
        #[inline(always)]
        || {
            for (k, block) in x.chunks(BLOCK).enumerate() {
                let (chunks, rest) = block.as_chunks::<LANES>();
                let mut lanes = [best.1; LANES];
                for x in chunks {
                    for l in 0..LANES {
                        let m = magnitude(x[l]);
                        lanes[l] = if m > lanes[l] { m } else { lanes[l] };
                    }
                }
                let rest = rest.iter().map(|&x| magnitude(x));
                let most =
                    (lanes.into_iter().chain(rest)).fold(best.1, |a, b| if b > a { b } else { a });
                if most > best.1 {
                    let i = block.iter().position(|&x| magnitude(x) == most);
                    best = (k * BLOCK + i.expect("one of these"), most);
                }
            }
        },
    );
    Some(best.0)
}

/// `(c, s, r)` with `c * a + s * b = r` and `c * b - s.conj() * a = 0`: a Givens rotation. `c` is real.
pub fn rotg<T: Element>(a: T, b: T) -> (T::Real, T, T) {
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    if b == T::ZERO {
        return (one, T::ZERO, a);
    }
    if T::DTYPE.is_complex() {
        return complex_rotg(a, b);
    }
    if a == T::ZERO {
        return (zero, T::ONE, b);
    }
    let real = |x: T| -> f64 { x.re().into() };
    let (a, b) = (real(a), real(b));
    // Of the narrower type, as the limits of the scale are.
    let (least, most) = limits::<T>();
    let scale = largest(least, &[a.abs(), b.abs()]).min(most);
    let sign = if a.abs() > b.abs() { a } else { b }.signum();
    let r = sign * (scale * ((a / scale).powi(2) + (b / scale).powi(2)).sqrt());
    (
        T::Real::round(a / r, 0.0),
        T::round(b / r, 0.0),
        T::round(r, 0.0),
    )
}

/// The smallest normal number whose reciprocal is finite, and that reciprocal.
fn limits<T: Element>() -> (f64, f64) {
    let least = match size_of::<T::Real>() {
        4 => f64::from(f32::MIN_POSITIVE),
        _ => f64::MIN_POSITIVE,
    };
    (least, 1.0 / least)
}

/// The largest of `least` and the numbers, or NaN if one of them is.
fn largest(least: f64, numbers: &[f64]) -> f64 {
    numbers
        .iter()
        .fold(least, |m, &x| if m >= x || m.is_nan() { m } else { x })
}

/// `rotg` of complex numbers that are not 0 both. Computed with numbers of `f64`, where those of `f32` need no scale.
fn complex_rotg<T: Element>(a: T, b: T) -> (T::Real, T, T) {
    type Pair = (f64, f64);
    let pair = |x: T| -> Pair { (x.re().into(), x.im().into()) };
    let by = |x: Pair, k: f64| (x.0 / k, x.1 / k);
    let square = |x: Pair| x.0 * x.0 + x.1 * x.1;
    // `x.conj() * y`
    let product = |x: Pair, y: Pair| (x.0 * y.0 + x.1 * y.1, x.0 * y.1 - x.1 * y.0);
    let element = |x: Pair| T::round(x.0, x.1);
    let real = |x: f64| T::Real::round(x, 0.0);

    let (least, most) = (f64::MIN_POSITIVE, 1.0 / f64::MIN_POSITIVE);
    let size = |x: Pair| largest(0.0, &[x.0.abs(), x.1.abs()]);
    let clamp = |x: f64| {
        if x < least {
            least
        } else if x > most {
            most
        } else {
            x
        }
    };
    let (f, g) = (pair(a), pair(b));
    if a == T::ZERO {
        let u = clamp(size(g));
        let gs = by(g, u);
        let d = square(gs).sqrt();
        return (
            T::Real::ZERO,
            element(by((gs.0, -gs.1), d)),
            T::round(d * u, 0.0),
        );
    }
    let u = clamp(largest(size(f), &[size(g)]));
    let gs = by(g, u);
    // `f` gets a scale of its own if its square underflows next to `g`.
    let v = if size(f) / u < least.sqrt() {
        clamp(size(f))
    } else {
        u
    };
    let (w, fs) = (v / u, by(f, v));
    let f2 = square(fs);
    let h2 = f2 * w * w + square(gs);
    let (c, r, s);
    if f2 >= h2 * least {
        c = (f2 / h2).sqrt();
        r = by(fs, c);
        // `sqrt(f2 * h2)` is between `f2` and `h2`, neither of which is far from 1.
        s = product(gs, by(fs, (f2 * h2).sqrt()));
    } else {
        let d = (f2 * h2).sqrt();
        c = f2 / d;
        r = if c >= least {
            by(fs, c)
        } else {
            (fs.0 * (h2 / d), fs.1 * (h2 / d))
        };
        s = product(gs, by(fs, d));
    }
    (real(c * w), element(s), element((r.0 * u, r.1 * u)))
}

/// The modified Givens rotation that zeroes the second component of `(sqrt(d1) * x1, sqrt(d2) * y1)`, as the flag and
/// the matrix `[flag, h11, h21, h12, h22]` that [`rotm`] takes. Entries that the flag stands for are 0.
pub fn rotmg<T: Element + PartialOrd>(d1: T, d2: T, x1: T, y1: T) -> [T; 5] {
    const GAM: f64 = 4096.0;
    let (zero, one) = (T::ZERO, T::ONE);
    let abs = |x: T| if x < zero { -x } else { x };
    let (gam, square) = (T::round(GAM, 0.0), T::round(GAM * GAM, 0.0));
    let least = T::round(5.9604645e-8, 0.0);
    // No rotation is possible: all is 0.
    let none = [-one, zero, zero, zero, zero];
    if d1 < zero {
        return none;
    }
    let p2 = d2 * y1;
    if p2 == zero {
        return [-(one + one), zero, zero, zero, zero];
    }
    let p1 = d1 * x1;
    let (q1, q2) = (p1 * x1, p2 * y1);
    let mut h = [zero; 5];
    let (mut d1, mut d2) = (d1, d2);
    if abs(q1) > abs(q2) {
        h[2] = -y1.over(x1);
        h[3] = p2.over(p1);
        let u = one - h[3] * h[2];
        #[allow(clippy::neg_cmp_op_on_partial_ord)] // also for a NaN
        if !(u > zero) {
            return none;
        }
        (d1, d2) = (d1.over(u), d2.over(u));
    } else {
        if q2 < zero {
            return none;
        }
        h[0] = one;
        h[1] = p1.over(p2);
        h[4] = x1.over(y1);
        let u = one + h[1] * h[4];
        (d1, d2) = (d2.over(u), d1.over(u));
    }
    // Scales `d` into `least..square`, and the row of the matrix that belongs to it.
    let mut rescale = |d: &mut T, row: [usize; 2]| {
        // No finite number needs more steps; an infinite one would never end.
        for _ in 0..100 {
            let small = abs(*d) <= least;
            if *d == zero || !(small || abs(*d) >= square) {
                break;
            }
            // The entries that the flag stood for.
            if h[0] == zero {
                (h[1], h[4]) = (one, one);
            } else if h[0] == one {
                (h[2], h[3]) = (-one, one);
            }
            h[0] = -one;
            for i in row {
                h[i] = if small { h[i].over(gam) } else { h[i] * gam };
            }
            *d = if small { *d * square } else { d.over(square) };
        }
    };
    rescale(&mut d1, [1, 3]);
    rescale(&mut d2, [2, 4]);
    h
}

/// `(x, y) = (c * x + s * y, c * y - s * x)`: a plane rotation of real `c` and `s`.
pub fn rot<T: Element>(x: &mut [T], y: &mut [T], c: T::Real, s: T::Real) {
    rotate(x, y, [c, s, -s, c]);
}

/// Applies the modified Givens rotation of [`rotmg`].
pub fn rotm<T: Element>(x: &mut [T], y: &mut [T], param: [T::Real; 5]) {
    let [flag, h11, h21, h12, h22] = param;
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    if flag + one + one == zero {
        return same_length(x, y);
    }
    let h = if flag < zero {
        [h11, h12, h21, h22]
    } else if flag == zero {
        [one, h12, h21, one]
    } else {
        [h11, one, -one, h22]
    };
    rotate(x, y, h);
}

/// `(x, y) = (h11 * x + h12 * y, h21 * x + h22 * y)`.
fn rotate<T: Element>(x: &mut [T], y: &mut [T], [h11, h12, h21, h22]: [T::Real; 4]) {
    same_length(x, y);
    simd(
        #[inline(always)]
        || {
            for (x, y) in x.iter_mut().zip(y) {
                let (a, b) = (*x, *y);
                *x = T::new(h11 * a.re() + h12 * b.re(), h11 * a.im() + h12 * b.im());
                *y = T::new(h21 * a.re() + h22 * b.re(), h21 * a.im() + h22 * b.im());
            }
        },
    );
}
