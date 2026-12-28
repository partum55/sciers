//! Special functions: `scipy.special`, as functions of `f64` and on [`numers::Array`].
//!
//! The functions here take and give numbers. [`Function`] calls them on every element of arrays,
//! which are broadcast together.
//!
//! ```
//! use sciers::special::{self, Function};
//! use sciers::Array;
//!
//! assert_eq!(special::gamma(5.0), 24.0);
//!
//! let x = Array::from_vec(vec![0.5_f64, 1.0, 2.0], &[3])?;
//! let y = Function::One(special::erf).call(&[&x])?;
//! assert_eq!(y.shape(), &[3]);
//! # Ok::<(), sciers::Error>(())
//! ```
//!
//! Most results are within a few units of the last place. Near roots of a function that are not
//! its simplest ones, the error is small next to the size of the function around, not next to
//! the result.

mod airy;
mod amos;
mod amos_tables;
mod bessel;
mod bessel_integrals;
mod bessel_whole;
mod cbessel;
mod cgamma;
mod combinatorics;
mod elementary;
mod ellipsoidal;
mod elliptic;
mod erf;
mod errors;
mod faddeeva;
mod gamma;
mod hypergeometric;
mod incomplete;
mod integrals;
mod integrals_complex;
mod inverse;
mod kelvin;
mod kolmogorov;
mod legendre;
mod mathieu;
mod noncentral;
mod orthogonal;
mod parabolic;
mod reduce;
mod spheroidal;
mod struve;
mod tridiagonal;
mod wright;
mod zeros;

use std::time::Instant;

use faer::{c32, c64};
use numers::{Array, DType, Error, Result, broadcast_many};
use rayon::prelude::*;

use crate::field::{Field, load, store, work_dtype};
use crate::par;

pub use bessel::{iv, ive, jv, kv, kve, yv};
pub use bessel_integrals::{
    it2i0k0, it2j0y0, it2struve0, itairy, iti0k0, itj0y0, itmodstruve0, itstruve0,
};
pub use bessel_whole::{i0, i0e, i1, i1e, j0, j1, k0, k0e, k1, k1e, y0, y1};
pub use cbessel::{
    airy, airye, cairy, cairye, civ, cive, cjv, cjve, ckv, ckve, cspherical_in, cspherical_in_d,
    cspherical_jn, cspherical_jn_d, cspherical_kn, cspherical_kn_d, cspherical_yn, cspherical_yn_d,
    cyv, cyve, hankel1, hankel1e, hankel2, hankel2e, jve, spherical_in, spherical_in_d,
    spherical_jn, spherical_jn_d, spherical_kn, spherical_kn_d, spherical_yn, spherical_yn_d, yve,
};
pub use cgamma::{cdigamma, cgamma, cloggamma, crgamma, cspence, cxlog1py, cxlogy, spence};
pub use combinatorics::{bernoulli, euler, stirling2};
pub use elementary::{
    agm, boxcox, boxcox1p, cbrt, cexpm1, clog1p, cosdg, cosm1, cotdg, diric, entr, exp2, exp10,
    expit, expm1, exprel, huber, inv_boxcox, inv_boxcox1p, kl_div, log_expit, log1p, logit, powm1,
    pseudo_huber, radian, rel_entr, round, sindg, softplus, tandg, xlog1py, xlogy,
};
pub use ellipsoidal::{ellip_harm, ellip_harm_2, ellip_normal};
pub use elliptic::{
    celliprc, celliprd, celliprf, celliprg, celliprj, ellipeinc, ellipj, ellipkinc, elliprc,
    elliprd, elliprf, elliprg, elliprj,
};
pub use erf::{dawsn, erf, erfc, erfcinv, erfcx, erfi, erfinv, log_ndtr, ndtr, ndtri, ndtri_exp};
pub use errors::{SfError, error, errors};
pub use faddeeva::{cdawsn, cerf, cerfc, cerfcx, cerfi, clog_ndtr, cndtr, voigt_profile, wofz};
pub use gamma::{
    beta, betaln, binom, digamma, gamma, gammaln, gammasgn, loggamma, poch, polygamma, rgamma,
    riemann_zeta, zeta, zetac,
};
pub use hypergeometric::{chyp0f1, chyp1f1, chyp2f1, hyp0f1, hyp1f1, hyp2f1, hyperu};
pub use incomplete::{
    bdtr, bdtrc, bdtri, betainc, betaincc, betainccinv, betaincinv, chdtr, chdtrc, chdtri, fdtr,
    fdtrc, fdtri, gammainc, gammaincc, gammainccinv, gammaincinv, gdtr, gdtrc, nbdtr, nbdtrc,
    nbdtri, pdtr, pdtrc, pdtri, stdtr, stdtrit,
};
pub(crate) use incomplete::{beta_prefix, gamma_prefix};
pub(crate) use integrals::lambertw as lambertw_value;
pub use integrals::{ellipe, ellipk, ellipkm1, exp1, expi, expn, sici};
pub use integrals_complex::{
    cexp1, cexpi, cfresnel, cshichi, csici, fresnel, modfresnelm, modfresnelp, shichi,
};
pub(crate) use inverse::{Solved, solve};
pub use inverse::{
    bdtrik, bdtrin, btdtria, btdtrib, chdtriv, chndtridf, chndtrinc, chndtrix, fdtridfd, gdtria,
    gdtrib, gdtrix, nbdtrik, nbdtrin, ncfdtri, ncfdtridfd, ncfdtridfn, ncfdtrinc, nctdtridf,
    nctdtrinc, nctdtrit, nrdtrimn, nrdtrisd, pdtrik, stdtridf,
};
pub use kelvin::{bei, beip, ber, berp, kei, keip, kelvin, ker, kerp};
pub use kolmogorov::{kolmogi, kolmogorov, owens_t, smirnov, smirnovi, tklmbda};
pub(crate) use kolmogorov::{kolmogorov_density, kolmogorov_pair, smirnov_density};
pub use legendre::{
    Jet, Number, assoc_legendre_p, legendre_p, legendre_p_value, legendre_q, lpmv, lqmn,
    sph_harm_y, sph_legendre_p,
};
pub use mathieu::{
    mathieu_a, mathieu_b, mathieu_cem, mathieu_coef, mathieu_modcem1, mathieu_modcem2,
    mathieu_modsem1, mathieu_modsem2, mathieu_sem,
};
pub(crate) use noncentral::{chi_square, f_pair, t_side};
pub use noncentral::{chndtr, ncfdtr, nctdtr};
pub use orthogonal::{
    Family, ceval_chebyt, ceval_chebyu, ceval_gegenbauer, ceval_genlaguerre, ceval_jacobi,
    ceval_legendre, eval_chebyc, eval_chebys, eval_chebyt, eval_chebyu, eval_gegenbauer,
    eval_genlaguerre, eval_hermite, eval_hermitenorm, eval_jacobi, eval_laguerre, eval_legendre,
    eval_sh_chebyt, eval_sh_chebyu, eval_sh_jacobi, eval_sh_legendre, factorial, gauss_points,
};
pub use parabolic::{cpbdn, pbdn_arrays, pbdv, pbvv, pbwa};
pub use reduce::{log_softmax, logsumexp, softmax};
pub use spheroidal::{
    obl_ang1, obl_ang1_cv, obl_cv, obl_rad1, obl_rad1_cv, obl_rad2, obl_rad2_cv, pro_ang1,
    pro_ang1_cv, pro_cv, pro_rad1, pro_rad1_cv, pro_rad2, pro_rad2_cv, spheroidal_cv_seq,
};
pub use struve::{besselpoly, modstruve, struve};
pub use wright::{cwrightomega, log_wright_bessel, wright_bessel, wrightomega};
pub use zeros::{
    BesselZeros, airy_zeros, bessel_zeros, complex_y_zeros, erf_zeros, fresnel_zeros, jnjnp_zeros,
    kelvin_zeros,
};

/// The most arguments of a [`Function::Real`] or a [`Function::Complex`].
pub const MAX_ARGS: usize = 8;
/// The most results of a [`Function::Real`] or a [`Function::Complex`].
pub const MAX_RESULTS: usize = 4;

/// A function of numbers, to call on arrays.
#[derive(Clone, Copy, Debug)]
pub enum Function {
    /// Of one number.
    One(fn(f64) -> f64),
    /// Of two numbers.
    Two(fn(f64, f64) -> f64),
    /// Of three numbers.
    Three(fn(f64, f64, f64) -> f64),
    /// Of four numbers.
    Four(fn(f64, f64, f64, f64) -> f64),
    /// Of up to [`MAX_ARGS`] numbers, with up to [`MAX_RESULTS`] results. `f` reads its
    /// arguments from the first slice and writes its results to the second.
    Real {
        /// How many numbers it takes.
        args: usize,
        /// How many it gives.
        results: usize,
        /// The function.
        f: fn(&[f64], &mut [f64]),
    },
    /// As [`Function::Real`], of complex numbers. An argument that is real, such as an order,
    /// is one with no imaginary part.
    Complex {
        /// How many numbers it takes.
        args: usize,
        /// How many it gives.
        results: usize,
        /// The function.
        f: fn(&[c64], &mut [c64]),
    },
}

/// The elements of an array, broadcast to the shape of a call: read where they are if they lie in
/// order, and once if there is one.
enum Column<'a, T> {
    One(T),
    Double(&'a [f64]),
    Single(&'a [f32]),
    Long(&'a [i64]),
    Own(Vec<T>),
}

impl<'a, T: Field> Column<'a, T> {
    fn new(a: &'a Array, shape: &[usize]) -> Result<Self> {
        if a.len() == 1 {
            return Ok(Column::One(load::<T>(a, a.shape())?[0]));
        }
        if a.shape() == shape {
            if let Some(x) = a.as_slice::<f64>() {
                return Ok(Column::Double(x));
            }
            if let Some(x) = a.as_slice::<f32>() {
                return Ok(Column::Single(x));
            }
            if let Some(x) = a.as_slice::<i64>() {
                return Ok(Column::Long(x));
            }
        }
        load(a, shape).map(Column::Own)
    }

    #[inline(always)]
    fn at(&self, i: usize) -> T {
        match self {
            Column::One(x) => *x,
            Column::Double(x) => T::parts(x[i], 0.0),
            Column::Single(x) => T::parts(f64::from(x[i]), 0.0),
            Column::Long(x) => T::parts(x[i] as f64, 0.0),
            Column::Own(x) => x[i],
        }
    }
}

/// `f(i)` for `0..n`, on threads if that takes long, which the first ones tell.
fn fill<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    /// The first ones, of which the second half is timed.
    const FIRST: usize = 64;
    /// Nanoseconds that pay for waking the threads, and for a task of one.
    const LONG: f64 = 5e4;
    const TASK: f64 = 1.2e4;
    let mut out = Vec::with_capacity(n);
    if n <= FIRST {
        out.extend((0..n).map(f));
        return out;
    }
    out.extend((0..FIRST / 2).map(&f));
    let start = Instant::now();
    out.extend((FIRST / 2..FIRST).map(&f));
    let each = start.elapsed().as_nanos() as f64 / (FIRST / 2) as f64;
    let long = each * (n - FIRST) as f64 > LONG;
    par::with(if long { usize::MAX } else { 0 }, |par| match par {
        faer::Par::Seq => out.extend((FIRST..n).map(f)),
        _ => out.par_extend(
            (FIRST..n)
                .into_par_iter()
                .with_min_len((TASK / each) as usize + 1)
                .map(f),
        ),
    });
    out
}

/// The array of `shape` with the elements `f(i)`, in the precision of `N`.
pub(crate) fn elements<N: Field>(
    shape: &[usize],
    f: impl Fn(usize) -> f64 + Sync + Send,
) -> Result<Vec<Array>> {
    let y = fill(shape.iter().product(), |i| N::parts(f(i), 0.0).item());
    Ok(vec![Array::from_vec(y, shape)?])
}

/// One array for each of the results of `f` for every row of the columns, in the precision of `N`.
fn arrays<T: Field, N: Field>(
    columns: &[Column<T>],
    shape: &[usize],
    results: usize,
    f: fn(&[T], &mut [T]),
) -> Result<Vec<Array>> {
    let row = |i: usize| {
        let mut x = [T::zero(); MAX_ARGS];
        for (x, column) in x.iter_mut().zip(columns) {
            *x = column.at(i);
        }
        let mut y = [T::zero(); MAX_RESULTS];
        f(&x[..columns.len()], &mut y[..results]);
        y
    };
    let item = |y: &T| N::parts(y.re(), y.im()).item();
    let n = shape.iter().product();
    if results == 1 {
        return Ok(vec![Array::from_vec(fill(n, |i| item(&row(i)[0])), shape)?]);
    }
    let rows = fill(n, row);
    let result = |k: usize| Array::from_vec(rows.iter().map(|y| item(&y[k])).collect(), shape);
    (0..results).map(result).collect()
}

impl Function {
    /// How many arguments the function takes.
    pub fn arity(&self) -> usize {
        match *self {
            Function::One(_) => 1,
            Function::Two(_) => 2,
            Function::Three(_) => 3,
            Function::Four(_) => 4,
            Function::Real { args, .. } | Function::Complex { args, .. } => args,
        }
    }

    /// How many results the function gives.
    pub fn results(&self) -> usize {
        match *self {
            Function::Real { results, .. } | Function::Complex { results, .. } => results,
            _ => 1,
        }
    }

    /// The function of these numbers, if it is real and has one result.
    pub fn number(&self, x: &[f64]) -> Option<f64> {
        Some(match (*self, x) {
            (Function::One(f), &[a]) => f(a),
            (Function::Two(f), &[a, b]) => f(a, b),
            (Function::Three(f), &[a, b, c]) => f(a, b, c),
            (Function::Four(f), &[a, b, c, d]) => f(a, b, c, d),
            (
                Function::Real {
                    args,
                    results: 1,
                    f,
                },
                x,
            ) if x.len() == args => {
                let mut y = [0.0];
                f(x, &mut y);
                y[0]
            }
            _ => return None,
        })
    }

    /// The function of every element of the arrays, broadcast together, if it has one result.
    /// The result is `f32` (or `complex64`) if the arguments are together, but is computed in
    /// double precision.
    pub fn call(&self, args: &[&Array]) -> Result<Array> {
        let mut out = self.call_all(args)?;
        match out.pop() {
            Some(a) if out.is_empty() => Ok(a),
            _ => Err(Error::Type(format!(
                "the function gives {} arrays, not one",
                self.results()
            ))),
        }
    }

    /// As [`Function::call`], with an array for every result.
    pub fn call_all(&self, args: &[&Array]) -> Result<Vec<Array>> {
        if args.len() != self.arity() || args.is_empty() || args.len() > MAX_ARGS {
            return Err(Error::Type(format!(
                "the function takes {} arrays, {} are given",
                self.arity(),
                args.len()
            )));
        }
        let single = matches!(work_dtype(args)?, DType::F32 | DType::C64);
        let complex = matches!(self, Function::Complex { .. });
        if let Some(a) = args.iter().find(|a| a.dtype().is_complex() && !complex) {
            return Err(Error::Type(format!(
                "the function is not implemented for dtype {}",
                a.dtype()
            )));
        }
        let mut shape = args[0].shape();
        let together;
        if args.iter().any(|a| a.shape() != shape) {
            let shapes: Vec<&[usize]> = args.iter().map(|a| a.shape()).collect();
            together = broadcast_many(&shapes)?;
            shape = &together;
        }
        match (complex, single) {
            (true, true) => self.complex::<c32>(args, shape),
            (true, false) => self.complex::<c64>(args, shape),
            (false, true) => self.real::<f32>(args, shape),
            (false, false) => self.real::<f64>(args, shape),
        }
    }

    /// The results of a [`Function::Complex`], in the precision of `N`.
    fn complex<N: Field>(&self, args: &[&Array], shape: &[usize]) -> Result<Vec<Array>> {
        let Function::Complex { results, f, .. } = *self else {
            unreachable!("only called for these")
        };
        let v = args.iter().map(|a| Column::new(a, shape));
        arrays::<c64, N>(&v.collect::<Result<Vec<_>>>()?, shape, results, f)
    }

    /// The results of a function of real numbers, in the precision of `N`.
    fn real<N: Field>(&self, args: &[&Array], shape: &[usize]) -> Result<Vec<Array>> {
        if let (Function::One(f), Some(x)) = (*self, args[0].as_slice::<f64>()) {
            return elements::<N>(shape, |i| f(x[i]));
        }
        let v = args.iter().map(|a| Column::new(a, shape));
        let v = &v.collect::<Result<Vec<Column<f64>>>>()?[..];
        match (*self, v) {
            (Function::One(f), [a]) => elements::<N>(shape, |i| f(a.at(i))),
            // Those that take least time are mostly of these.
            (Function::Two(f), [Column::Double(a), Column::Double(b)]) => {
                elements::<N>(shape, |i| f(a[i], b[i]))
            }
            (Function::Two(f), [a, b]) => elements::<N>(shape, |i| f(a.at(i), b.at(i))),
            (Function::Three(f), [a, b, c]) => {
                elements::<N>(shape, |i| f(a.at(i), b.at(i), c.at(i)))
            }
            (Function::Four(f), [a, b, c, d]) => {
                elements::<N>(shape, |i| f(a.at(i), b.at(i), c.at(i), d.at(i)))
            }
            (Function::Real { results, f, .. }, v) => arrays::<f64, N>(v, shape, results, f),
            _ => unreachable!("the arguments are counted, and complex functions apart"),
        }
    }

    /// The function of this name in `scipy.special` for complex arguments, if there is one.
    pub fn named_complex(name: &str) -> Option<Self> {
        let one = |f| Function::Complex {
            args: 1,
            results: 1,
            f,
        };
        let complex = |args, f| Function::Complex {
            args,
            results: 1,
            f,
        };
        // A function of an order and a complex argument, and the spherical ones of a whole order.
        macro_rules! order {
            ($f:ident) => {
                complex(2, |x, y| y[0] = $f(x[0].re, x[1]))
            };
        }
        macro_rules! spherical {
            ($f:ident) => {
                complex(2, |x, y| y[0] = $f(x[0].re as i64, x[1]))
            };
        }
        macro_rules! four {
            ($f:ident) => {
                Function::Complex {
                    args: 1,
                    results: 4,
                    f: |x, y| y.copy_from_slice(&$f(x[0])),
                }
            };
        }
        // The functions of Legendre with their derivatives, of whole numbers and a complex one.
        macro_rules! jet {
            ($args:expr, $f:expr) => {
                Function::Complex {
                    args: $args,
                    results: 3,
                    f: |x, y| {
                        let jet: Jet<c64> = $f(x);
                        (y[0], y[1], y[2]) = (jet.0, jet.1, jet.2);
                    },
                }
            };
        }
        Some(match name {
            "legendre_p" => jet!(2, |x: &[c64]| legendre_p(x[0].re as i64, x[1])),
            "sph_harm_y" => complex(4, |x, y| {
                y[0] = sph_harm_y(x[0].re as i64, x[1].re as i64, x[2].re, x[3].re)
            }),
            "assoc_legendre_p" => jet!(5, |x: &[c64]| assoc_legendre_p(
                x[0].re as i64,
                x[1].re as i64,
                x[2],
                x[3].re as i64,
                x[4].re != 0.0
            )),
            "jv" => order!(cjv),
            "yv" => order!(cyv),
            "iv" => order!(civ),
            "kv" => order!(ckv),
            "jve" => order!(cjve),
            "yve" => order!(cyve),
            "ive" => order!(cive),
            "kve" => order!(ckve),
            "hankel1" => order!(hankel1),
            "hankel1e" => order!(hankel1e),
            "hankel2" => order!(hankel2),
            "hankel2e" => order!(hankel2e),
            "airy" => four!(cairy),
            "hyp0f1" => complex(2, |x, y| y[0] = chyp0f1(x[0].re, x[1])),
            "hyp1f1" => complex(3, |x, y| y[0] = chyp1f1(x[0].re, x[1].re, x[2])),
            "hyp2f1" => complex(4, |x, y| y[0] = chyp2f1(x[0].re, x[1].re, x[2].re, x[3])),
            "wrightomega" => one(|x, y| y[0] = cwrightomega(x[0])),
            "eval_legendre" => complex(2, |x, y| y[0] = ceval_legendre(x[0].re, x[1])),
            "eval_chebyt" => complex(2, |x, y| y[0] = ceval_chebyt(x[0].re, x[1])),
            "eval_chebyu" => complex(2, |x, y| y[0] = ceval_chebyu(x[0].re, x[1])),
            "eval_chebyc" => complex(2, |x, y| y[0] = ceval_chebyt(x[0].re, x[1] * 0.5) * 2.0),
            "eval_chebys" => complex(2, |x, y| y[0] = ceval_chebyu(x[0].re, x[1] * 0.5)),
            "eval_sh_legendre" => {
                complex(2, |x, y| y[0] = ceval_legendre(x[0].re, x[1] * 2.0 - 1.0))
            }
            "eval_sh_chebyt" => complex(2, |x, y| y[0] = ceval_chebyt(x[0].re, x[1] * 2.0 - 1.0)),
            "eval_sh_chebyu" => complex(2, |x, y| y[0] = ceval_chebyu(x[0].re, x[1] * 2.0 - 1.0)),
            "eval_laguerre" => complex(2, |x, y| y[0] = ceval_genlaguerre(x[0].re, 0.0, x[1])),
            "eval_genlaguerre" => {
                complex(3, |x, y| y[0] = ceval_genlaguerre(x[0].re, x[1].re, x[2]))
            }
            "eval_gegenbauer" => complex(3, |x, y| y[0] = ceval_gegenbauer(x[0].re, x[1].re, x[2])),
            "eval_jacobi" => complex(4, |x, y| {
                y[0] = ceval_jacobi(x[0].re, x[1].re, x[2].re, x[3])
            }),
            "eval_sh_jacobi" => complex(4, |x, y| {
                let (n, p, q) = (x[0].re, x[1].re, x[2].re);
                let top = ceval_jacobi(n, p - q, q - 1.0, x[3] * 2.0 - 1.0);
                y[0] = top / binom(2.0 * n + p - 1.0, n)
            }),
            "gamma" => one(|x, y| y[0] = cgamma(x[0])),
            "loggamma" => one(|x, y| y[0] = cloggamma(x[0])),
            "rgamma" => one(|x, y| y[0] = crgamma(x[0])),
            "digamma" | "psi" => one(|x, y| y[0] = cdigamma(x[0])),
            "spence" => one(|x, y| y[0] = cspence(x[0])),
            "erf" => one(|x, y| y[0] = cerf(x[0])),
            "erfc" => one(|x, y| y[0] = cerfc(x[0])),
            "erfcx" => one(|x, y| y[0] = cerfcx(x[0])),
            "erfi" => one(|x, y| y[0] = cerfi(x[0])),
            "dawsn" => one(|x, y| y[0] = cdawsn(x[0])),
            "wofz" => one(|x, y| y[0] = wofz(x[0])),
            "ndtr" => one(|x, y| y[0] = cndtr(x[0])),
            "log_ndtr" => one(|x, y| y[0] = clog_ndtr(x[0])),
            "exp1" => one(|x, y| y[0] = cexp1(x[0])),
            "expi" => one(|x, y| y[0] = cexpi(x[0])),
            "xlogy" => complex(2, |x, y| y[0] = cxlogy(x[0], x[1])),
            "xlog1py" => complex(2, |x, y| y[0] = cxlog1py(x[0], x[1])),
            "sici" => Function::Complex {
                args: 1,
                results: 2,
                f: |x, y| (y[0], y[1]) = csici(x[0]),
            },
            "shichi" => Function::Complex {
                args: 1,
                results: 2,
                f: |x, y| (y[0], y[1]) = cshichi(x[0]),
            },
            "fresnel" => Function::Complex {
                args: 1,
                results: 2,
                f: |x, y| (y[0], y[1]) = cfresnel(x[0]),
            },
            "airye" => four!(cairye),
            "spherical_jn" => spherical!(cspherical_jn),
            "spherical_yn" => spherical!(cspherical_yn),
            "spherical_in" => spherical!(cspherical_in),
            "spherical_kn" => spherical!(cspherical_kn),
            "spherical_jn_d" => spherical!(cspherical_jn_d),
            "spherical_yn_d" => spherical!(cspherical_yn_d),
            "spherical_in_d" => spherical!(cspherical_in_d),
            "spherical_kn_d" => spherical!(cspherical_kn_d),
            "expm1" => one(|x, y| y[0] = cexpm1(x[0])),
            "log1p" => one(|x, y| y[0] = clog1p(x[0])),
            "elliprc" => complex(2, |x, y| y[0] = celliprc(x[0], x[1])),
            "elliprd" => complex(3, |x, y| y[0] = celliprd(x[0], x[1], x[2])),
            "elliprf" => complex(3, |x, y| y[0] = celliprf(x[0], x[1], x[2])),
            "elliprg" => complex(3, |x, y| y[0] = celliprg(x[0], x[1], x[2])),
            "elliprj" => complex(4, |x, y| y[0] = celliprj(x[0], x[1], x[2], x[3])),
            _ => return None,
        })
    }

    /// The function of this name in `scipy.special`, of real numbers.
    pub fn named(name: &str) -> Option<Self> {
        use Function::{Four, One, Three, Two};
        macro_rules! spherical {
            ($f:ident) => {
                Two(|n, x| $f(n as i64, x))
            };
        }
        // A function of an order, `q` and `x`, with its derivative.
        macro_rules! wave {
            ($f:ident) => {
                Function::Real {
                    args: 3,
                    results: 2,
                    f: |x, y| (y[0], y[1]) = $f(x[0], x[1], x[2]),
                }
            };
        }
        macro_rules! spheroid {
            ($f:ident) => {
                Function::Real {
                    args: 4,
                    results: 2,
                    f: |x, y| (y[0], y[1]) = $f(x[0], x[1], x[2], x[3]),
                }
            };
        }
        macro_rules! spheroid_cv {
            ($f:ident) => {
                Function::Real {
                    args: 5,
                    results: 2,
                    f: |x, y| (y[0], y[1]) = $f(x[0], x[1], x[2], x[3], x[4]),
                }
            };
        }
        macro_rules! two {
            ($f:ident) => {
                Function::Real {
                    args: 1,
                    results: 2,
                    f: |x, y| (y[0], y[1]) = $f(x[0]),
                }
            };
        }
        macro_rules! jet {
            ($args:expr, $f:expr) => {
                Function::Real {
                    args: $args,
                    results: 3,
                    f: |x, y| {
                        let jet: Jet<f64> = $f(x);
                        (y[0], y[1], y[2]) = (jet.0, jet.1, jet.2);
                    },
                }
            };
        }
        Some(match name {
            "legendre_p" => jet!(2, |x: &[f64]| legendre_p(x[0] as i64, x[1])),
            "legendre_p_value" => Two(|n, x| legendre_p_value(n as i64, x)),
            "assoc_legendre_p" => jet!(5, |x: &[f64]| assoc_legendre_p(
                x[0] as i64,
                x[1] as i64,
                x[2],
                x[3] as i64,
                x[4] != 0.0
            )),
            "sph_legendre_p" => jet!(3, |x: &[f64]| sph_legendre_p(
                x[0] as i64,
                x[1] as i64,
                x[2]
            )),
            "lpmv" => Three(lpmv),
            "mathieu_a" => Two(mathieu_a),
            "mathieu_b" => Two(mathieu_b),
            "mathieu_cem" => wave!(mathieu_cem),
            "mathieu_sem" => wave!(mathieu_sem),
            "mathieu_modcem1" => wave!(mathieu_modcem1),
            "mathieu_modcem2" => wave!(mathieu_modcem2),
            "mathieu_modsem1" => wave!(mathieu_modsem1),
            "mathieu_modsem2" => wave!(mathieu_modsem2),
            "pro_cv" => Three(pro_cv),
            "obl_cv" => Three(obl_cv),
            "pro_ang1" => spheroid!(pro_ang1),
            "pro_ang1_cv" => spheroid_cv!(pro_ang1_cv),
            "pro_rad1" => spheroid!(pro_rad1),
            "pro_rad1_cv" => spheroid_cv!(pro_rad1_cv),
            "pro_rad2" => spheroid!(pro_rad2),
            "pro_rad2_cv" => spheroid_cv!(pro_rad2_cv),
            "obl_ang1" => spheroid!(obl_ang1),
            "obl_ang1_cv" => spheroid_cv!(obl_ang1_cv),
            "obl_rad1" => spheroid!(obl_rad1),
            "obl_rad1_cv" => spheroid_cv!(obl_rad1_cv),
            "obl_rad2" => spheroid!(obl_rad2),
            "obl_rad2_cv" => spheroid_cv!(obl_rad2_cv),
            "ellip_harm" => Function::Real {
                args: 7,
                results: 1,
                f: |x, y| y[0] = ellip_harm(x[0], x[1], x[2], x[3], x[4], x[5], x[6]),
            },
            "ellip_harm_2" => Function::Real {
                args: 5,
                results: 1,
                f: |x, y| y[0] = ellip_harm_2(x[0], x[1], x[2], x[3], x[4]),
            },
            "ellip_normal" => Function::Real {
                args: 4,
                results: 1,
                f: |x, y| y[0] = ellip_normal(x[0], x[1], x[2], x[3]),
            },
            "pbdv" => Function::Real {
                args: 2,
                results: 2,
                f: |x, y| (y[0], y[1]) = pbdv(x[0], x[1]),
            },
            "pbvv" => Function::Real {
                args: 2,
                results: 2,
                f: |x, y| (y[0], y[1]) = pbvv(x[0], x[1]),
            },
            "pbwa" => Function::Real {
                args: 2,
                results: 2,
                f: |x, y| (y[0], y[1]) = pbwa(x[0], x[1]),
            },
            "jve" => Two(jve),
            "yve" => Two(yve),
            // Complex also of real arguments.
            "hankel1" | "hankel1e" | "hankel2" | "hankel2e" | "wofz" | "sph_harm_y" => {
                return Self::named_complex(name);
            }
            "spence" => One(spence),
            "fresnel" => two!(fresnel),
            "shichi" => two!(shichi),
            "itj0y0" => two!(itj0y0),
            "it2j0y0" => two!(it2j0y0),
            "iti0k0" => two!(iti0k0),
            "it2i0k0" => two!(it2i0k0),
            "itstruve0" => One(itstruve0),
            "it2struve0" => One(it2struve0),
            "itmodstruve0" => One(itmodstruve0),
            "kelvin" => Function::Complex {
                args: 1,
                results: 4,
                f: |x, y| y.copy_from_slice(&kelvin(x[0].re)),
            },
            "modfresnelp" => Function::Complex {
                args: 1,
                results: 2,
                f: |x, y| (y[0], y[1]) = modfresnelp(x[0].re),
            },
            "modfresnelm" => Function::Complex {
                args: 1,
                results: 2,
                f: |x, y| (y[0], y[1]) = modfresnelm(x[0].re),
            },
            "itairy" => Function::Real {
                args: 1,
                results: 4,
                f: |x, y| y.copy_from_slice(&itairy(x[0])),
            },
            "hyp0f1" => Two(hyp0f1),
            "hyp1f1" => Three(hyp1f1),
            "hyp2f1" => Four(hyp2f1),
            "hyperu" => Three(hyperu),
            "wright_bessel" => Three(wright_bessel),
            "log_wright_bessel" => Three(log_wright_bessel),
            "wrightomega" => One(wrightomega),
            "struve" => Two(struve),
            "modstruve" => Two(modstruve),
            "besselpoly" => Three(besselpoly),
            "voigt_profile" => Three(voigt_profile),
            "ber" => One(ber),
            "bei" => One(bei),
            "ker" => One(ker),
            "kei" => One(kei),
            "berp" => One(berp),
            "beip" => One(beip),
            "kerp" => One(kerp),
            "keip" => One(keip),
            "airy" => Function::Real {
                args: 1,
                results: 4,
                f: |x, y| y.copy_from_slice(&airy(x[0])),
            },
            "airye" => Function::Real {
                args: 1,
                results: 4,
                f: |x, y| y.copy_from_slice(&airye(x[0])),
            },
            "spherical_jn" => spherical!(spherical_jn),
            "spherical_yn" => spherical!(spherical_yn),
            "spherical_in" => spherical!(spherical_in),
            "spherical_kn" => spherical!(spherical_kn),
            "spherical_jn_d" => spherical!(spherical_jn_d),
            "spherical_yn_d" => spherical!(spherical_yn_d),
            "spherical_in_d" => spherical!(spherical_in_d),
            "spherical_kn_d" => spherical!(spherical_kn_d),
            "gamma" => One(gamma),
            "gammaln" => One(gammaln),
            "gammasgn" => One(gammasgn),
            "loggamma" => One(loggamma),
            "rgamma" => One(rgamma),
            "digamma" | "psi" => One(digamma),
            "polygamma" => Two(polygamma),
            "zeta" => Two(zeta),
            "riemann_zeta" => One(riemann_zeta),
            "zetac" => One(zetac),
            "beta" => Two(beta),
            "betaln" => Two(betaln),
            "binom" => Two(binom),
            "poch" => Two(poch),
            "comb" => Two(|n, k| match 0.0 <= k && k <= n {
                true => binom(n, k),
                false => 0.0,
            }),
            "perm" => Two(|n, k| match 0.0 <= k && k <= n {
                true => poch(n - k + 1.0, k),
                false => 0.0,
            }),
            "factorial" => One(factorial),
            "gammainc" => Two(gammainc),
            "gammaincc" => Two(gammaincc),
            "gammaincinv" => Two(gammaincinv),
            "gammainccinv" => Two(gammainccinv),
            "betainc" => Three(betainc),
            "betaincc" => Three(betaincc),
            "betaincinv" => Three(betaincinv),
            "betainccinv" => Three(betainccinv),
            "erf" => One(erf),
            "erfc" => One(erfc),
            "erfcx" => One(erfcx),
            "erfi" => One(erfi),
            "erfinv" => One(erfinv),
            "erfcinv" => One(erfcinv),
            "dawsn" => One(dawsn),
            "ndtr" => One(ndtr),
            "log_ndtr" => One(log_ndtr),
            "ndtri" => One(ndtri),
            "ndtri_exp" => One(ndtri_exp),
            "expit" => One(expit),
            "logit" => One(logit),
            "log_expit" => One(log_expit),
            "xlogy" => Two(xlogy),
            "xlog1py" => Two(xlog1py),
            "entr" => One(entr),
            "rel_entr" => Two(rel_entr),
            "kl_div" => Two(kl_div),
            "exprel" => One(exprel),
            "huber" => Two(huber),
            "boxcox" => Two(boxcox),
            "inv_boxcox" => Two(inv_boxcox),
            "stdtr" => Two(stdtr),
            "stdtrit" => Two(stdtrit),
            "chdtr" => Two(chdtr),
            "chdtrc" => Two(chdtrc),
            "chdtri" => Two(chdtri),
            "gdtr" => Three(gdtr),
            "gdtrc" => Three(gdtrc),
            "fdtr" => Three(fdtr),
            "fdtrc" => Three(fdtrc),
            "fdtri" => Three(fdtri),
            "bdtr" => Three(bdtr),
            "bdtrc" => Three(bdtrc),
            "bdtri" => Three(bdtri),
            "pdtr" => Two(pdtr),
            "pdtrc" => Two(pdtrc),
            "pdtri" => Two(pdtri),
            "nbdtr" => Three(nbdtr),
            "nbdtrc" => Three(nbdtrc),
            "nbdtri" => Three(nbdtri),
            "j0" => One(j0),
            "j1" => One(j1),
            "y0" => One(y0),
            "y1" => One(y1),
            "i0" => One(i0),
            "i0e" => One(i0e),
            "i1" => One(i1),
            "i1e" => One(i1e),
            "k0" => One(k0),
            "k0e" => One(k0e),
            "k1" => One(k1),
            "k1e" => One(k1e),
            "jv" => Two(jv),
            "yv" => Two(yv),
            "iv" => Two(iv),
            "ive" => Two(ive),
            "kv" => Two(kv),
            "kve" => Two(kve),
            "ellipk" => One(ellipk),
            "ellipkm1" => One(ellipkm1),
            "ellipe" => One(ellipe),
            "expn" => Two(expn),
            "exp1" => One(exp1),
            "expi" => One(expi),
            "eval_legendre" => Two(eval_legendre),
            "eval_chebyt" => Two(eval_chebyt),
            "eval_chebyu" => Two(eval_chebyu),
            "eval_chebyc" => Two(eval_chebyc),
            "eval_chebys" => Two(eval_chebys),
            "eval_sh_legendre" => Two(eval_sh_legendre),
            "eval_sh_chebyt" => Two(eval_sh_chebyt),
            "eval_sh_chebyu" => Two(eval_sh_chebyu),
            "eval_hermite" => Two(eval_hermite),
            "eval_hermitenorm" => Two(eval_hermitenorm),
            "eval_laguerre" => Two(eval_laguerre),
            "eval_genlaguerre" => Three(eval_genlaguerre),
            "eval_gegenbauer" => Three(eval_gegenbauer),
            "eval_jacobi" => Four(eval_jacobi),
            "eval_sh_jacobi" => Four(eval_sh_jacobi),
            "cbrt" => One(cbrt),
            "exp2" => One(exp2),
            "exp10" => One(exp10),
            "expm1" => One(expm1),
            "log1p" => One(log1p),
            "cosm1" => One(cosm1),
            "sindg" => One(sindg),
            "cosdg" => One(cosdg),
            "tandg" => One(tandg),
            "cotdg" => One(cotdg),
            "round" => One(round),
            "softplus" => One(softplus),
            "kolmogorov" => One(kolmogorov),
            "kolmogi" => One(kolmogi),
            "boxcox1p" => Two(boxcox1p),
            "inv_boxcox1p" => Two(inv_boxcox1p),
            "pseudo_huber" => Two(pseudo_huber),
            "powm1" => Two(powm1),
            "agm" => Two(agm),
            "diric" => Two(diric),
            "stirling2" => Two(stirling2),
            "chdtriv" => Two(chdtriv),
            "pdtrik" => Two(pdtrik),
            "stdtridf" => Two(stdtridf),
            "smirnov" => Two(smirnov),
            "smirnovi" => Two(smirnovi),
            "owens_t" => Two(owens_t),
            "tklmbda" => Two(tklmbda),
            "ellipkinc" => Two(ellipkinc),
            "ellipeinc" => Two(ellipeinc),
            "elliprc" => Two(elliprc),
            "radian" => Three(radian),
            "chndtr" => Three(chndtr),
            "chndtridf" => Three(chndtridf),
            "chndtrinc" => Three(chndtrinc),
            "chndtrix" => Three(chndtrix),
            "nctdtr" => Three(nctdtr),
            "nctdtridf" => Three(nctdtridf),
            "nctdtrinc" => Three(nctdtrinc),
            "nctdtrit" => Three(nctdtrit),
            "btdtria" => Three(btdtria),
            "btdtrib" => Three(btdtrib),
            "bdtrik" => Three(bdtrik),
            "bdtrin" => Three(bdtrin),
            "nbdtrik" => Three(nbdtrik),
            "nbdtrin" => Three(nbdtrin),
            "gdtria" => Three(gdtria),
            "gdtrib" => Three(gdtrib),
            "gdtrix" => Three(gdtrix),
            "fdtridfd" => Three(fdtridfd),
            "nrdtrimn" => Three(nrdtrimn),
            "nrdtrisd" => Three(nrdtrisd),
            "elliprd" => Three(elliprd),
            "elliprf" => Three(elliprf),
            "elliprg" => Three(elliprg),
            "ncfdtr" => Four(ncfdtr),
            "ncfdtridfd" => Four(ncfdtridfd),
            "ncfdtridfn" => Four(ncfdtridfn),
            "ncfdtri" => Four(ncfdtri),
            "ncfdtrinc" => Four(ncfdtrinc),
            "elliprj" => Four(elliprj),
            "ellipj" => Function::Real {
                args: 2,
                results: 4,
                f: |x, y| (y[0], y[1], y[2], y[3]) = ellipj(x[0], x[1]),
            },
            "sici" => Function::Real {
                args: 1,
                results: 2,
                f: |x, y| (y[0], y[1]) = sici(x[0]),
            },
            _ => return None,
        })
    }
}

/// `scipy.special.lambertw`: the branch `k` of the function of Lambert, the `w` with
/// `w * exp(w) = z`, for real or complex `z`. The result is complex.
pub fn lambertw(z: &Array, k: &Array) -> Result<Array> {
    let shape = broadcast_many(&[z.shape(), k.shape()])?.to_vec();
    let single = matches!(work_dtype(&[z])?, DType::F32 | DType::C64);
    let zv = load::<c64>(z, &shape)?;
    let kv = load::<f64>(k, &shape)?;
    let w = zv
        .into_iter()
        .zip(kv)
        .map(|(z, k)| integrals::lambertw(z, k as i64));
    match single {
        true => store(
            w.map(|w| faer::c32::new(w.re as f32, w.im as f32))
                .collect(),
            &shape,
        ),
        false => store(w.collect(), &shape),
    }
}
