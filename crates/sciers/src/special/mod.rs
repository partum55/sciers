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

mod bessel;
mod elementary;
mod erf;
mod gamma;
mod incomplete;
mod integrals;
mod orthogonal;
mod reduce;

use faer::c64;
use numers::{Array, DType, Error, Result, broadcast_many};
use rayon::prelude::*;

use crate::field::{load, store, work_dtype};
use crate::par;

pub use bessel::{i0, i0e, i1, i1e, iv, ive, j0, j1, jv, k0, k0e, k1, k1e, kv, kve, y0, y1, yv};
pub use elementary::{
    boxcox, entr, expit, exprel, huber, inv_boxcox, kl_div, log_expit, logit, rel_entr, xlog1py,
    xlogy,
};
pub use erf::{dawsn, erf, erfc, erfcinv, erfcx, erfi, erfinv, log_ndtr, ndtr, ndtri, ndtri_exp};
pub use gamma::{
    beta, betaln, binom, digamma, gamma, gammaln, gammasgn, loggamma, poch, polygamma, rgamma,
    riemann_zeta, zeta, zetac,
};
pub use incomplete::{
    bdtr, bdtrc, bdtri, betainc, betaincc, betainccinv, betaincinv, chdtr, chdtrc, chdtri, fdtr,
    fdtrc, fdtri, gammainc, gammaincc, gammainccinv, gammaincinv, gdtr, gdtrc, nbdtr, nbdtrc,
    nbdtri, pdtr, pdtrc, pdtri, stdtr, stdtrit,
};
pub use integrals::{ellipe, ellipk, ellipkm1, exp1, expi, expn, sici};
pub use orthogonal::{
    Family, eval_chebyc, eval_chebys, eval_chebyt, eval_chebyu, eval_gegenbauer, eval_genlaguerre,
    eval_hermite, eval_hermitenorm, eval_jacobi, eval_laguerre, eval_legendre, eval_sh_chebyt,
    eval_sh_chebyu, eval_sh_jacobi, eval_sh_legendre, factorial, gauss_points,
};
pub use reduce::{log_softmax, logsumexp, softmax};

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
}

/// From this many elements on, threads share the work.
const PARALLEL: usize = 4096;

/// The elements of real arrays, broadcast together, and their shape.
fn columns(args: &[&Array]) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    if let Some(a) = args.iter().find(|a| a.dtype().is_complex()) {
        return Err(Error::Type(format!(
            "the function is not implemented for dtype {}",
            a.dtype()
        )));
    }
    let shapes: Vec<&[usize]> = args.iter().map(|a| a.shape()).collect();
    let shape = broadcast_many(&shapes)?.to_vec();
    let columns = args.iter().map(|a| load::<f64>(a, &shape));
    Ok((columns.collect::<Result<_>>()?, shape))
}

/// `f(i)` for `0..n`, on threads if there are many.
fn fill(n: usize, f: impl Fn(usize) -> f64 + Sync + Send) -> Vec<f64> {
    par::with(
        if n >= PARALLEL { usize::MAX } else { 0 },
        |par| match par {
            faer::Par::Seq => (0..n).map(f).collect(),
            _ => (0..n)
                .into_par_iter()
                .with_min_len(PARALLEL / 8)
                .map(f)
                .collect(),
        },
    )
}

impl Function {
    /// How many arguments the function takes.
    pub fn arity(&self) -> usize {
        match self {
            Function::One(_) => 1,
            Function::Two(_) => 2,
            Function::Three(_) => 3,
            Function::Four(_) => 4,
        }
    }

    /// The function of every element of the arrays, broadcast together. The result is `f32` if
    /// the arguments are together, but is computed in `f64`.
    pub fn call(&self, args: &[&Array]) -> Result<Array> {
        if args.len() != self.arity() {
            return Err(Error::Type(format!(
                "the function takes {} arrays, {} are given",
                self.arity(),
                args.len()
            )));
        }
        let single = work_dtype(args)? == DType::F32;
        let (v, shape) = columns(args)?;
        let n = v[0].len();
        let out = match *self {
            Function::One(f) => fill(n, |i| f(v[0][i])),
            Function::Two(f) => fill(n, |i| f(v[0][i], v[1][i])),
            Function::Three(f) => fill(n, |i| f(v[0][i], v[1][i], v[2][i])),
            Function::Four(f) => fill(n, |i| f(v[0][i], v[1][i], v[2][i], v[3][i])),
        };
        match single {
            true => store(out.into_iter().map(|x| x as f32).collect(), &shape),
            false => store(out, &shape),
        }
    }

    /// The function of this name in `scipy.special`.
    pub fn named(name: &str) -> Option<Self> {
        use Function::{Four, One, Three, Two};
        Some(match name {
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
            _ => return None,
        })
    }
}

/// [`sici`] of every element.
pub fn sici_array(x: &Array) -> Result<(Array, Array)> {
    let both = [Function::One(|x| sici(x).0), Function::One(|x| sici(x).1)];
    Ok((both[0].call(&[x])?, both[1].call(&[x])?))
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
