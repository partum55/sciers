//! `sciers._sciers._special`: what `sciers/special.py` calls.

use numers::{Array, Complex, Error, Item};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use sciers::special::{self, BesselZeros, Family, Function};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Out<'py> = PyResult<Bound<'py, PyAny>>;
type Pair<'py> = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

fn pair<'py>(py: Python<'py>, r: numers::Result<(Array, Array)>) -> Pair<'py> {
    let (a, b) = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, a)?, to_python(py, b)?))
}

/// The function of that name, of every element of arrays that are broadcast together: an array,
/// or a tuple of them if it has several results.
#[pyfunction]
fn call<'py>(py: Python<'py>, name: &str, args: Vec<Arg>) -> Out<'py> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| {
        let f = match args.iter().any(|a| a.dtype().is_complex()) {
            true => Function::named_complex(name),
            false => Function::named(name),
        };
        match f {
            Some(f) => f.call_all(&args),
            None => Err(Error::Value(format!("there is no function {name}"))),
        }
    });
    let mut out = r.map_err(|e| to_py(py, e))?;
    if out.len() == 1 {
        return to_python(py, out.remove(0));
    }
    let out = out.into_iter().map(|a| to_python(py, a));
    Ok(PyTuple::new(py, out.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// The kinds of errors that SciPy reports for these values, as names and words.
#[pyfunction]
fn errors(
    py: Python<'_>,
    name: &str,
    args: Vec<Arg>,
    result: Arg,
) -> PyResult<Vec<(&'static str, &'static str)>> {
    let args: Vec<&Array> = args.iter().map(|a| &a.0).collect();
    let r = py.detach(|| special::errors(name, &args, &result.0));
    let found = r.map_err(|e| to_py(py, e))?;
    Ok(found.into_iter().map(|e| (e.name(), e.message())).collect())
}

/// The numbers of Bernoulli, or of Euler.
#[pyfunction]
fn numbers(py: Python<'_>, n: usize, euler: bool) -> Out<'_> {
    let f = if euler {
        special::euler
    } else {
        special::bernoulli
    };
    let values = py.detach(|| f(n));
    let len = values.len();
    to_python(
        py,
        Array::from_vec(values, &[len]).map_err(|e| to_py(py, e))?,
    )
}

#[pyfunction]
fn lambertw(py: Python<'_>, z: Arg, k: Arg) -> Out<'_> {
    let r = py.detach(|| special::lambertw(&z.0, &k.0));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

#[pyfunction]
fn logsumexp(py: Python<'_>, a: Arg, axes: Option<Vec<isize>>, b: Option<Arg>) -> Pair<'_> {
    let r = py.detach(|| special::logsumexp(&a.0, axes.as_deref(), b.as_ref().map(|b| &b.0)));
    pair(py, r)
}

#[pyfunction]
fn softmax(py: Python<'_>, x: Arg, axes: Option<Vec<isize>>, log: bool) -> Out<'_> {
    let f = if log {
        special::log_softmax
    } else {
        special::softmax
    };
    let r = py.detach(|| f(&x.0, axes.as_deref()));
    to_python(py, r.map_err(|e| to_py(py, e))?)
}

/// The points and weights of Gauss's quadrature on a family, and the integral of its weight.
#[pyfunction]
fn gauss_points<'py>(
    py: Python<'py>,
    family: &str,
    n: usize,
    a: f64,
    b: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, f64)> {
    let family = match family {
        "legendre" => Family::Legendre,
        "chebyt" => Family::ChebyshevT,
        "chebyu" => Family::ChebyshevU,
        "jacobi" => Family::Jacobi(a, b),
        "laguerre" => Family::Laguerre(a),
        "hermite" => Family::Hermite,
        _ => Family::HermiteNorm,
    };
    let r = py.detach(|| special::gauss_points(family, n));
    let (x, w, total) = r.map_err(|e| to_py(py, e))?;
    Ok((to_python(py, x)?, to_python(py, w)?, total))
}

/// The functions of Legendre of the second kind, and their derivatives.
#[pyfunction]
fn lqmn(py: Python<'_>, m: usize, n: usize, z: Arg) -> Pair<'_> {
    let r = py.detach(|| special::lqmn(m, n, &z.0));
    pair(py, r)
}

/// `D_0(z)` to `D_{+-n}(z)` and their derivatives.
#[pyfunction]
fn pbdn(py: Python<'_>, n: i64, re: f64, im: f64) -> Pair<'_> {
    let r = py.detach(|| special::pbdn_arrays(n, re, im));
    pair(py, r)
}

/// The Fourier coefficients of a Mathieu function.
#[pyfunction]
fn mathieu_coef(py: Python<'_>, even: bool, m: usize, q: f64, count: usize) -> Out<'_> {
    let mut c = py.detach(|| special::mathieu_coef(even, m, q));
    let past = if c.is_empty() { f64::NAN } else { 0.0 };
    c.resize(count, past);
    array(py, c)
}

/// The characteristic values of spheroidal functions of the degrees `m` to `n`.
#[pyfunction]
fn spheroidal_cv_seq(py: Python<'_>, prolate: bool, m: f64, n: f64, c: f64) -> Out<'_> {
    let mut v = py.detach(|| special::spheroidal_cv_seq(prolate, m, n, c));
    v.resize((n - m) as usize + 1, f64::NAN);
    array(py, v)
}

fn array<T: Item>(py: Python<'_>, values: Vec<T>) -> Out<'_> {
    let len = values.len();
    let array = Array::from_vec(values, &[len]).map_err(|e| to_py(py, e))?;
    to_python(py, array)
}

/// The first `n` positive zeros of `J_v`, `Y_v` or a derivative, or of a Kelvin function.
#[pyfunction]
fn real_zeros<'py>(py: Python<'py>, kind: &str, v: f64, n: usize) -> Out<'py> {
    let of_order = |which| py.detach(|| special::bessel_zeros(which, v, n));
    let kelvin = |f| py.detach(|| special::kelvin_zeros(f, n));
    let values = match kind {
        "j" => of_order(BesselZeros::J),
        "jp" => of_order(BesselZeros::Jp),
        "y" => of_order(BesselZeros::Y),
        "yp" => of_order(BesselZeros::Yp),
        "ber" => kelvin(special::ber),
        "bei" => kelvin(special::bei),
        "ker" => kelvin(special::ker),
        "kei" => kelvin(special::kei),
        "berp" => kelvin(special::berp),
        "beip" => kelvin(special::beip),
        "kerp" => kelvin(special::kerp),
        _ => kelvin(special::keip),
    };
    array(py, values)
}

/// The first `n` complex zeros of `Y_0`, `Y_1`, `Y_1'`, `erf`, or a Fresnel integral.
#[pyfunction]
fn complex_zeros<'py>(py: Python<'py>, kind: &str, n: usize) -> Out<'py> {
    let values = py.detach(|| match kind {
        "y0" => special::complex_y_zeros(0, n),
        "y1" => special::complex_y_zeros(1, n),
        "y1p" => special::complex_y_zeros(2, n),
        "erf" => special::erf_zeros(n),
        "fresnels" => special::fresnel_zeros(false, n),
        _ => special::fresnel_zeros(true, n),
    });
    let values = values.into_iter().map(|z| Complex { re: z.re, im: z.im });
    array(py, values.collect())
}

/// The zeros of `Ai`, `Ai'`, `Bi` or `Bi'`, and the derivative or function there.
#[pyfunction]
fn airy_zeros(py: Python<'_>, kind: usize, n: usize) -> Pair<'_> {
    let (zeros, values) = py.detach(|| special::airy_zeros(kind, n));
    Ok((array(py, zeros)?, array(py, values)?))
}

/// The first zeros of all `J_n` and `J_n'`: the zeros, orders, numbers and kinds.
#[pyfunction]
fn jnjnp_zeros(py: Python<'_>, count: usize) -> PyResult<Bound<'_, PyTuple>> {
    let found = py.detach(|| special::jnjnp_zeros(count));
    let zeros = array(py, found.iter().map(|f| f.0).collect())?;
    let orders = array(py, found.iter().map(|f| f.1 as i32).collect())?;
    let numbers = array(py, found.iter().map(|f| f.2 as i32).collect())?;
    let kinds = array(py, found.iter().map(|f| f.3 as i32).collect())?;
    PyTuple::new(py, [zeros, orders, numbers, kinds])
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_special")?;
    m.add_function(wrap_pyfunction!(call, &m)?)?;
    m.add_function(wrap_pyfunction!(real_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(complex_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(airy_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(jnjnp_zeros, &m)?)?;
    m.add_function(wrap_pyfunction!(lambertw, &m)?)?;
    m.add_function(wrap_pyfunction!(errors, &m)?)?;
    m.add_function(wrap_pyfunction!(numbers, &m)?)?;
    m.add_function(wrap_pyfunction!(logsumexp, &m)?)?;
    m.add_function(wrap_pyfunction!(softmax, &m)?)?;
    m.add_function(wrap_pyfunction!(gauss_points, &m)?)?;
    m.add_function(wrap_pyfunction!(lqmn, &m)?)?;
    m.add_function(wrap_pyfunction!(pbdn, &m)?)?;
    m.add_function(wrap_pyfunction!(spheroidal_cv_seq, &m)?)?;
    m.add_function(wrap_pyfunction!(mathieu_coef, &m)?)?;
    Ok(m)
}
