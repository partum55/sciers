//! The matrix exponential, by the scaling and squaring method of Al-Mohy and Higham (2009),
//! "A New Scaling and Squaring Algorithm for the Matrix Exponential".

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use numers::{Array, Result};

use super::blas::dot;
use super::factor::{Lu, Trans, identity};
use super::square;
use crate::field::{Field, lend, norm1, owned, push, store, view, with_field, work_dtype};
use crate::par;

/// Norms up to which the Padé approximant of each degree is accurate to double precision.
const THETA: [(usize, f64); 5] = [
    (3, 1.495585217958292e-2),
    (5, 2.539_398_330_063_23e-1),
    (7, 9.504178996162932e-1),
    (9, 2.097847961257068),
    (13, 4.25),
];

/// Coefficients of the numerator of the approximant, by the power of the matrix.
fn pade(degree: usize) -> &'static [f64] {
    match degree {
        3 => &[120.0, 60.0, 12.0, 1.0],
        5 => &[30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0],
        7 => &[
            17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0,
        ],
        9 => &[
            17643225600.0,
            8821612800.0,
            2075673600.0,
            302702400.0,
            30270240.0,
            2162160.0,
            110880.0,
            3960.0,
            90.0,
            1.0,
        ],
        _ => &[
            64764752532480000.0,
            32382376266240000.0,
            7771770303897600.0,
            1187353796428800.0,
            129060195264000.0,
            10559470521600.0,
            670442572800.0,
            33522128640.0,
            1323241920.0,
            40840800.0,
            960960.0,
            16380.0,
            182.0,
            1.0,
        ],
    }
}

fn mul<T: Field>(a: &Mat<T>, b: &Mat<T>, par: Par) -> Mat<T> {
    let mut out = Mat::zeros(a.nrows(), b.ncols());
    matmul(&mut out, Accum::Replace, a, b, T::one(), par);
    out
}

/// The sum of the matrices times their coefficients.
fn combine<T: Field>(terms: &[(f64, &Mat<T>)]) -> Mat<T> {
    let n = terms[0].1.nrows();
    let mut out = Mat::<T>::zeros(n, n);
    for &(c, m) in terms {
        par::simd(
            #[inline(always)]
            || {
                for j in 0..n {
                    for (x, &y) in out.col_as_slice_mut(j).iter_mut().zip(m.col_as_slice(j)) {
                        *x += T::parts(c * y.re(), c * y.im());
                    }
                }
            },
        );
    }
    out
}

/// How many more halvings of a matrix (already halved `s` times) keep the rounding errors of the
/// approximant of this degree below the precision. `sizes` has the magnitudes of its elements.
fn extra_halvings(sizes: &Mat<f64>, s: i32, degree: usize) -> i32 {
    // 1 / the first coefficient of the series of the backward error.
    let c = match degree {
        3 => 100800.0,
        5 => 10059033600.0,
        7 => 4487938430976000.0,
        9 => 5914384781877411840000.0,
        _ => 113250775606021113483283660800000000.0,
    };
    let scale = 0.5f64.powi(s);
    let n = sizes.nrows();
    // The 1-norm of |a|^(2 * degree + 1), from the sums of its columns.
    let mut sums = vec![1.0f64; n];
    for _ in 0..2 * degree + 1 {
        sums = (0..n)
            .map(|j| scale * dot(sizes.col_as_slice(j), &sums))
            .collect();
    }
    let power = sums.into_iter().fold(0.0, f64::max);
    if power == 0.0 {
        return 0;
    }
    let alpha = power / (norm1(sizes) * scale) / c;
    let k = ((alpha / <f64 as Field>::EPS).log2() / (2 * degree) as f64).ceil();
    k.max(0.0) as i32
}

pub(super) fn one<T: Field>(mut a: Mat<T>, par: Par) -> Mat<T> {
    let n = a.nrows();
    let nan = || Mat::from_fn(n, n, |_, _| T::parts(f64::NAN, 0.0));
    if !norm1(&a).is_finite() {
        return nan();
    }
    let eye = identity::<T>(n);
    // Norms that overflow come from a matrix that has to be halved for this alone.
    let mut s = (norm1(&a).log2() - 100.0).ceil().max(0.0) as i32;
    let halve = |a: &mut Mat<T>, s: i32| {
        for j in 0..n {
            for x in a.col_as_slice_mut(j) {
                // In two steps, as 2^-s alone can be 0.
                let half = |s: i32| T::parts(0.5f64.powi(s), 0.0);
                *x = *x * half(s / 2) * half(s - s / 2);
            }
        }
    };
    halve(&mut a, s);

    let sizes = Mat::from_fn(n, n, |i, j| a[(i, j)].modulus());
    let a2 = mul(&a, &a, par);
    let a4 = mul(&a2, &a2, par);
    let a6 = mul(&a4, &a2, par);
    let root = |m: &Mat<T>, k: f64| norm1(m).powf(1.0 / k);
    let (d4, d6) = (root(&a4, 4.0), root(&a6, 6.0));
    let low = d4.max(d6);
    let mut degree = THETA[..2]
        .iter()
        .find(|&&(m, theta)| low <= theta && extra_halvings(&sizes, 0, m) == 0)
        .map_or(13, |t| t.0);
    let mut a8 = None;
    let mut more = 0;
    if degree == 13 {
        let m8 = mul(&a4, &a4, par);
        let d8 = root(&m8, 8.0);
        let mid = d6.max(d8);
        a8 = Some(m8);
        if let Some(t) = THETA[2..4]
            .iter()
            .find(|&&(m, theta)| mid <= theta && extra_halvings(&sizes, 0, m) == 0)
        {
            degree = t.0;
        } else {
            let d10 = root(&mul(&a4, &a6, par), 10.0);
            let high = mid.min(d8.max(d10));
            more = (high / THETA[4].1).log2().ceil().max(0.0) as i32;
            more += extra_halvings(&sizes, more, 13);
        }
    }

    // u holds the odd powers of the numerator, v the even ones.
    let c = pade(degree);
    let (u, v) = if degree == 13 {
        // Powers of the halved matrix.
        let p = |k: i32| 0.5f64.powi(more * k);
        let (p2, p4, p6) = (p(2), p(4), p(6));
        let high = combine(&[(c[13] * p6, &a6), (c[11] * p4, &a4), (c[9] * p2, &a2)]);
        let sum = combine(&[
            (p6, &mul(&a6, &high, par)),
            (c[7] * p6, &a6),
            (c[5] * p4, &a4),
            (c[3] * p2, &a2),
            (c[1], &eye),
        ]);
        halve(&mut a, more);
        s += more;
        let high = combine(&[(c[12] * p6, &a6), (c[10] * p4, &a4), (c[8] * p2, &a2)]);
        let v = combine(&[
            (p6, &mul(&a6, &high, par)),
            (c[6] * p6, &a6),
            (c[4] * p4, &a4),
            (c[2] * p2, &a2),
            (c[0], &eye),
        ]);
        (mul(&a, &sum, par), v)
    } else {
        let mut powers = vec![&eye, &a2, &a4, &a6];
        powers.extend(a8.as_ref());
        let half = degree / 2 + 1;
        let part = |odd: usize| {
            let terms: Vec<_> = (0..half).map(|k| (c[2 * k + odd], powers[k])).collect();
            combine(&terms)
        };
        (mul(&a, &part(1), par), part(0))
    };

    // (v - u) @ x = v + u
    let mut x = combine(&[(1.0, &v), (1.0, &u)]);
    let q = combine(&[(1.0, &v), (-1.0, &u)]);
    Lu::new(q.as_ref(), par).solve(Trans::No, x.as_mut(), par);
    for _ in 0..s {
        x = mul(&x, &x, par);
    }
    x
}

/// `scipy.linalg.expm`: the exponential of a square matrix, or of each in a stack.
///
/// ```
/// use sciers::{Array, linalg};
///
/// // A rotation by one radian.
/// let a = Array::from_vec(vec![0.0_f64, -1.0, 1.0, 0.0], &[2, 2])?;
/// let r = linalg::expm(&a)?.to_vec::<f64>().unwrap();
/// assert!((r[0] - 1f64.cos()).abs() < 1e-15 && (r[2] - 1f64.sin()).abs() < 1e-15);
/// # Ok::<(), sciers::Error>(())
/// ```
pub fn expm(a: &Array) -> Result<Array> {
    let (_, n) = square(a)?;
    with_field!(work_dtype(&[a])?, T => {
        // In double precision throughout: the constants above are for it.
        type W = <T as Field>::Wide;
        let av = lend::<T>(a, a.shape())?;
        let mut out = Vec::with_capacity(av.len());
        par::with(n, |par| {
            for a in av.chunks_exact((n * n).max(1)) {
                let a: Vec<W> = a.iter().map(|x| x.widen()).collect();
                push(&mut out, one(owned(view(&a, n, n)), par).as_ref());
            }
        });
        store::<T>(out.into_iter().map(|x| T::parts(x.re(), x.im())).collect(), a.shape())
    })
}
