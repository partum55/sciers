//! What `scipy.special` reports for a value: a domain error, a singularity and so on.
//!
//! The functions of [`super`] give NaN or infinity and report nothing. [`error`] tells from the
//! name of a function, its arguments and its result what SciPy reports there, which the Python
//! package turns into warnings and errors as `seterr` says. The conditions of the floating point
//! unit, which SciPy reports too, are not.

use numers::{Array, Result};

use crate::field::load;

/// A kind of error, as `sf_error` of SciPy names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SfError {
    Singular,
    Underflow,
    Overflow,
    Slow,
    Loss,
    NoResult,
    Domain,
    Arg,
    Other,
    Memory,
}

impl SfError {
    /// The name of the kind in `scipy.special.seterr`.
    pub fn name(self) -> &'static str {
        match self {
            SfError::Singular => "singular",
            SfError::Underflow => "underflow",
            SfError::Overflow => "overflow",
            SfError::Slow => "slow",
            SfError::Loss => "loss",
            SfError::NoResult => "no_result",
            SfError::Domain => "domain",
            SfError::Arg => "arg",
            SfError::Other => "other",
            SfError::Memory => "memory",
        }
    }

    /// SciPy's words for it.
    pub fn message(self) -> &'static str {
        match self {
            SfError::Singular => "singularity",
            SfError::Underflow => "underflow",
            SfError::Overflow => "overflow",
            SfError::Slow => "too slow convergence",
            SfError::Loss => "loss of precision",
            SfError::NoResult => "no result obtained",
            SfError::Domain => "domain error",
            SfError::Arg => "invalid input argument",
            SfError::Other => "other error",
            SfError::Memory => "memory allocation failed",
        }
    }
}

/// The functions that report a domain error where they are NaN and no argument is.
const DOMAIN: &[&str] = &[
    "bdtr",
    "bdtrc",
    "bdtri",
    "bdtrik",
    "bdtrin",
    "betainc",
    "betaincc",
    "betainccinv",
    "betaincinv",
    "btdtria",
    "btdtrib",
    "chdtr",
    "chdtrc",
    "chdtri",
    "chdtriv",
    "chndtridf",
    "chndtrinc",
    "chndtrix",
    "ellipe",
    "ellipj",
    "ellipk",
    "ellipkm1",
    "elliprc",
    "elliprd",
    "elliprf",
    "elliprj",
    "erfcinv",
    "erfinv",
    "expn",
    "fdtr",
    "fdtrc",
    "fdtri",
    "gammainc",
    "gammaincc",
    "gammainccinv",
    "gammaincinv",
    "gdtr",
    "gdtrc",
    "gdtrib",
    "iv",
    "ive",
    "jv",
    "k0",
    "k0e",
    "k1",
    "k1e",
    "kolmogi",
    "nbdtr",
    "nbdtrc",
    "nbdtri",
    "nbdtrik",
    "nbdtrin",
    "ncfdtr",
    "ncfdtri",
    "nctdtr",
    "nctdtrit",
    "ndtri",
    "ndtri_exp",
    "pdtr",
    "pdtrc",
    "pdtri",
    "pdtrik",
    "powm1",
    "smirnov",
    "smirnovi",
    "spence",
    "stdtr",
    "stdtrit",
    "y0",
    "y1",
    "yv",
];

/// The functions that give the bound of the search where they find no root.
const SEARCHED: &[(&str, f64, f64)] = &[
    ("fdtridfd", 1e-100, 1e100),
    ("ncfdtridfd", 1e-100, 1e100),
    ("ncfdtridfn", 1e-100, 1e100),
    ("ncfdtrinc", 0.0, 1e4),
    ("nctdtridf", -1e100, 1e100),
    ("nctdtrinc", 0.0, 1e6),
    ("stdtridf", -1e100, 1e10),
];

/// What SciPy reports for `result`, the value of the function `name` of `scipy.special` at
/// `args`.
pub fn error(name: &str, args: &[f64], result: f64) -> Option<SfError> {
    if matches!(name, "sindg" | "cosdg" | "tandg" | "cotdg") && args[0].abs() > 1e14 {
        return Some(SfError::NoResult);
    }
    if args.iter().any(|a| a.is_nan()) {
        return None;
    }
    if let Some(&(_, low, high)) = SEARCHED.iter().find(|s| s.0 == name) {
        return if result.is_nan() {
            Some(SfError::Arg)
        } else {
            (result == low || result == high).then_some(SfError::Other)
        };
    }
    if result.is_nan() {
        // These report it only for some of the arguments that they have no value at.
        let outside = |p: f64| !(0.0..=1.0).contains(&p);
        let domain = match name {
            "chndtr" => args.iter().any(|&a| a < 0.0),
            "gdtria" => outside(args[0]) || args[1] < 0.0,
            "gdtrix" => args[1] < 0.0 || outside(args[2]),
            "smirnov" => args[0] != 0.0,
            // Boost reports another error for arguments in range.
            "chndtridf" | "chndtrinc"
                if args.iter().all(|&a| a >= 0.0)
                    && args[if name == "chndtridf" { 1 } else { 2 }] <= 1.0 =>
            {
                return Some(SfError::Other);
            }
            _ => DOMAIN.contains(&name),
        };
        return match name {
            "gamma" | "digamma" | "psi" | "poch" => Some(SfError::Singular),
            _ => domain.then_some(SfError::Domain),
        };
    }
    if name == "wrightomega" && result == 0.0 && args[0].is_finite() {
        return Some(SfError::Underflow);
    }
    // `kv` is infinite at 0 without an error.
    let exact = matches!(name, "kv" | "kve") && args[1] == 0.0;
    if !result.is_infinite() || exact || args.iter().any(|a| a.is_infinite()) {
        return None;
    }
    match name {
        "gammaln" | "loggamma" | "digamma" | "psi" | "ellipk" | "ellipkm1" | "ellipkinc"
        | "elliprd" | "elliprf" | "elliprj" | "expn" | "k0" | "k0e" | "k1" | "k1e" | "y0"
        | "y1" | "cotdg" | "tandg" | "gdtrib" | "lambertw" | "polygamma" => Some(SfError::Singular),
        // The zeta function of Hurwitz at a `q` that is not positive.
        "zeta" if args.len() == 2 && args[1] <= 0.0 => Some(SfError::Singular),
        "beta" | "betaln" | "binom" | "kv" | "kve" | "yv" | "chndtridf" | "chndtrix"
        | "ncfdtri" | "nctdtrit" | "btdtria" | "btdtrib" | "bdtrin" | "nbdtrik" | "chdtriv"
        | "stdtrit" => Some(SfError::Overflow),
        "powm1" => Some(if args[0] == 0.0 {
            SfError::Domain
        } else {
            SfError::Overflow
        }),
        _ => None,
    }
}

/// The kinds of errors that [`error`] finds among the elements of `result`, the value of the
/// function `name` at `args`, which are broadcast to it. Each kind once.
pub fn errors(name: &str, args: &[&Array], result: &Array) -> Result<Vec<SfError>> {
    let shape = result.shape();
    let mut found = Vec::new();
    if args.iter().any(|a| a.dtype().is_complex()) || result.dtype().is_complex() {
        return Ok(found);
    }
    let columns = args.iter().map(|a| load::<f64>(a, shape));
    let columns = columns.collect::<Result<Vec<_>>>()?;
    let mut x = vec![0.0; columns.len()];
    for (i, y) in load::<f64>(result, shape)?.into_iter().enumerate() {
        for (x, column) in x.iter_mut().zip(&columns) {
            *x = column[i];
        }
        if let Some(e) = error(name, &x, y)
            && !found.contains(&e)
        {
            found.push(e);
        }
    }
    Ok(found)
}
