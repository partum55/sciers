//! `sciers._sciers._transform`: what `sciers/spatial/transform.py` calls. Rotations are arrays of
//! quaternions of shape `(..., 4)`, rigid transforms arrays of matrices of shape `(..., 4, 4)`.

use numers::Array;
use pyo3::prelude::*;
use sciers::spatial::transform::{self, RigidTransform, Rotation};

use crate::bridge::{Arg, to_python};
use crate::error::to_py;

type Object<'py> = PyResult<Bound<'py, PyAny>>;
/// An array, and whether there is something to warn about.
type Flagged<'py> = PyResult<(Bound<'py, PyAny>, bool)>;

/// Runs `f` without the GIL.
fn run<T: Send>(py: Python<'_>, f: impl FnOnce() -> numers::Result<T> + Send) -> PyResult<T> {
    py.detach(f).map_err(|e| to_py(py, e))
}

fn array(py: Python<'_>, f: impl FnOnce() -> numers::Result<Array> + Send) -> Object<'_> {
    to_python(py, run(py, f)?)
}

fn rotation(q: &Arg) -> numers::Result<Rotation> {
    Rotation::from_unit_quat(&q.0, false)
}

fn quat(r: numers::Result<Rotation>) -> numers::Result<Array> {
    r?.as_quat(false, false)
}

fn transform_of(m: &Arg) -> numers::Result<RigidTransform> {
    RigidTransform::from_matrix(&m.0, false)
}

fn matrix(t: numers::Result<RigidTransform>) -> numers::Result<Array> {
    t?.as_matrix()
}

#[pyfunction]
fn from_quat(py: Python<'_>, q: Arg, normalize: bool, scalar_first: bool) -> Object<'_> {
    array(py, || {
        quat(match normalize {
            true => Rotation::from_quat(&q.0, scalar_first),
            false => Rotation::from_unit_quat(&q.0, scalar_first),
        })
    })
}

#[pyfunction]
fn from_matrix(py: Python<'_>, m: Arg, assume_valid: bool) -> Object<'_> {
    array(py, || quat(Rotation::from_matrix(&m.0, assume_valid)))
}

#[pyfunction]
fn from_rotvec(py: Python<'_>, v: Arg, degrees: bool) -> Object<'_> {
    array(py, || quat(Rotation::from_rotvec(&v.0, degrees)))
}

#[pyfunction]
fn from_mrp(py: Python<'_>, v: Arg) -> Object<'_> {
    array(py, || quat(Rotation::from_mrp(&v.0)))
}

#[pyfunction]
fn from_euler<'py>(py: Python<'py>, seq: &str, angles: Arg, degrees: bool) -> Object<'py> {
    array(py, || quat(Rotation::from_euler(seq, &angles.0, degrees)))
}

#[pyfunction]
fn from_davenport<'py>(
    py: Python<'py>,
    axes: Arg,
    order: &str,
    angles: Arg,
    degrees: bool,
) -> Object<'py> {
    array(py, || {
        quat(Rotation::from_davenport(&axes.0, order, &angles.0, degrees))
    })
}

#[pyfunction]
fn create_group<'py>(py: Python<'py>, group: &str, axis: &str) -> Object<'py> {
    array(py, || quat(Rotation::create_group(group, axis)))
}

#[pyfunction]
fn as_quat(py: Python<'_>, q: Arg, canonical: bool, scalar_first: bool) -> Object<'_> {
    array(py, || rotation(&q)?.as_quat(canonical, scalar_first))
}

#[pyfunction]
fn as_matrix(py: Python<'_>, q: Arg) -> Object<'_> {
    array(py, || rotation(&q)?.as_matrix())
}

#[pyfunction]
fn as_rotvec(py: Python<'_>, q: Arg, degrees: bool) -> Object<'_> {
    array(py, || rotation(&q)?.as_rotvec(degrees))
}

#[pyfunction]
fn as_mrp(py: Python<'_>, q: Arg) -> Object<'_> {
    array(py, || rotation(&q)?.as_mrp())
}

#[pyfunction]
fn as_euler<'py>(py: Python<'py>, q: Arg, seq: &str, degrees: bool) -> Flagged<'py> {
    let (angles, locked) = run(py, || rotation(&q)?.as_euler(seq, degrees))?;
    Ok((to_python(py, angles)?, locked))
}

#[pyfunction]
fn as_davenport<'py>(
    py: Python<'py>,
    q: Arg,
    axes: Arg,
    order: &str,
    degrees: bool,
) -> Flagged<'py> {
    let (angles, locked) = run(py, || rotation(&q)?.as_davenport(&axes.0, order, degrees))?;
    Ok((to_python(py, angles)?, locked))
}

#[pyfunction]
fn compose(py: Python<'_>, p: Arg, q: Arg) -> Object<'_> {
    array(py, || quat(rotation(&p)?.compose(&rotation(&q)?)))
}

#[pyfunction]
fn inv(py: Python<'_>, q: Arg) -> Object<'_> {
    array(py, || quat(Ok(rotation(&q)?.inv())))
}

#[pyfunction]
fn pow(py: Python<'_>, q: Arg, n: f64) -> Object<'_> {
    array(py, || quat(Ok(rotation(&q)?.pow(n))))
}

#[pyfunction]
fn magnitude(py: Python<'_>, q: Arg) -> Object<'_> {
    array(py, || rotation(&q)?.magnitude())
}

#[pyfunction]
fn approx_equal(py: Python<'_>, q: Arg, other: Arg, atol: f64) -> Object<'_> {
    array(py, || rotation(&q)?.approx_equal(&rotation(&other)?, atol))
}

#[pyfunction]
fn apply(py: Python<'_>, q: Arg, vectors: Arg, inverse: bool) -> Object<'_> {
    array(py, || rotation(&q)?.apply(&vectors.0, inverse))
}

#[pyfunction]
fn mean(py: Python<'_>, q: Arg, weights: Option<Arg>, axis: Option<Vec<isize>>) -> Object<'_> {
    let weights = weights.map(|w| w.0);
    array(py, || {
        quat(rotation(&q)?.mean(weights.as_ref(), axis.as_deref()))
    })
}

type Indices = Option<Vec<i64>>;

#[pyfunction]
fn reduce(
    py: Python<'_>,
    q: Arg,
    left: Option<Arg>,
    right: Option<Arg>,
) -> PyResult<(Bound<'_, PyAny>, Indices, Indices)> {
    let (q, l, r) = run(py, || {
        let left = left.as_ref().map(rotation).transpose()?;
        let right = right.as_ref().map(rotation).transpose()?;
        let found = rotation(&q)?.reduce(left.as_ref(), right.as_ref())?;
        Ok((quat(Ok(found.rotation))?, found.left, found.right))
    })?;
    Ok((to_python(py, q)?, l, r))
}

type Alignment<'py> = PyResult<(Bound<'py, PyAny>, f64, Option<Bound<'py, PyAny>>, bool)>;

#[pyfunction]
fn align_vectors(
    py: Python<'_>,
    a: Arg,
    b: Arg,
    weights: Option<Arg>,
    return_sensitivity: bool,
) -> Alignment<'_> {
    let weights = weights.map(|w| w.0);
    let (found, q) = run(py, || {
        let found = Rotation::align_vectors(&a.0, &b.0, weights.as_ref(), return_sensitivity)?;
        let q = found.rotation.as_quat(false, false)?;
        Ok((found, q))
    })?;
    let sensitivity = found.sensitivity.map(|s| to_python(py, s)).transpose()?;
    Ok((
        to_python(py, q)?,
        found.rssd,
        sensitivity,
        found.poorly_defined,
    ))
}

#[pyfunction]
fn tf_from_matrix(py: Python<'_>, m: Arg, normalize: bool) -> Object<'_> {
    array(py, || matrix(RigidTransform::from_matrix(&m.0, normalize)))
}

#[pyfunction]
fn tf_from_rotation(py: Python<'_>, q: Arg) -> Object<'_> {
    array(py, || {
        matrix(Ok(RigidTransform::from_rotation(&rotation(&q)?)))
    })
}

#[pyfunction]
fn tf_from_translation(py: Python<'_>, t: Arg) -> Object<'_> {
    array(py, || matrix(RigidTransform::from_translation(&t.0)))
}

#[pyfunction]
fn tf_from_exp_coords(py: Python<'_>, v: Arg) -> Object<'_> {
    array(py, || matrix(RigidTransform::from_exp_coords(&v.0)))
}

#[pyfunction]
fn tf_from_dual_quat(py: Python<'_>, v: Arg, scalar_first: bool) -> Object<'_> {
    array(py, || {
        matrix(RigidTransform::from_dual_quat(&v.0, scalar_first))
    })
}

#[pyfunction]
fn tf_as_exp_coords(py: Python<'_>, m: Arg) -> Object<'_> {
    array(py, || transform_of(&m)?.as_exp_coords())
}

#[pyfunction]
fn tf_as_dual_quat(py: Python<'_>, m: Arg, scalar_first: bool) -> Object<'_> {
    array(py, || transform_of(&m)?.as_dual_quat(scalar_first))
}

#[pyfunction]
fn tf_compose(py: Python<'_>, a: Arg, b: Arg) -> Object<'_> {
    array(py, || matrix(transform_of(&a)?.compose(&transform_of(&b)?)))
}

#[pyfunction]
fn tf_inv(py: Python<'_>, m: Arg) -> Object<'_> {
    array(py, || matrix(Ok(transform_of(&m)?.inv())))
}

#[pyfunction]
fn tf_pow(py: Python<'_>, m: Arg, n: f64) -> Object<'_> {
    array(py, || matrix(Ok(transform_of(&m)?.pow(n))))
}

#[pyfunction]
fn tf_apply(py: Python<'_>, m: Arg, points: Arg, inverse: bool) -> Object<'_> {
    array(py, || transform_of(&m)?.apply(&points.0, inverse))
}

#[pyfunction]
fn tf_mean(py: Python<'_>, m: Arg, weights: Option<Arg>, axis: Option<Vec<isize>>) -> Object<'_> {
    let weights = weights.map(|w| w.0);
    array(py, || {
        matrix(transform_of(&m)?.mean(weights.as_ref(), axis.as_deref()))
    })
}

#[pyclass(frozen, module = "sciers._sciers")]
struct Slerp(transform::Slerp);

#[pymethods]
impl Slerp {
    #[new]
    fn new(py: Python<'_>, times: Vec<f64>, q: Arg) -> PyResult<Self> {
        run(py, || transform::Slerp::new(&times, &rotation(&q)?)).map(Slerp)
    }

    fn rotvecs<'py>(&self, py: Python<'py>) -> Object<'py> {
        array(py, || self.0.rotvecs())
    }

    fn evaluate<'py>(&self, py: Python<'py>, times: Arg) -> Object<'py> {
        array(py, || quat(self.0.evaluate(&times.0)))
    }
}

/// The coefficients of the cubic polynomials of a `RotationSpline`.
#[pyfunction]
fn spline_coefficients(py: Python<'_>, times: Vec<f64>, q: Arg) -> Object<'_> {
    array(py, || {
        let spline = transform::RotationSpline::new(&times, &rotation(&q)?)?;
        Ok(spline.coefficients().clone())
    })
}

#[pyfunction]
fn angular_rates(py: Python<'_>, rotvecs: Arg, first: Arg, second: Option<Arg>) -> Object<'_> {
    let second = second.map(|s| s.0);
    array(py, || {
        transform::angular_rates(&rotvecs.0, &first.0, second.as_ref())
    })
}

pub fn module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, "_transform")?;
    m.add_class::<Slerp>()?;
    macro_rules! add {
        ($($name:ident),*) => { $(m.add_function(wrap_pyfunction!($name, &m)?)?;)* };
    }
    add!(
        from_quat,
        from_matrix,
        from_rotvec,
        from_mrp,
        from_euler,
        from_davenport,
        create_group
    );
    add!(
        as_quat,
        as_matrix,
        as_rotvec,
        as_mrp,
        as_euler,
        as_davenport
    );
    add!(
        compose,
        inv,
        pow,
        magnitude,
        approx_equal,
        apply,
        mean,
        reduce,
        align_vectors
    );
    add!(
        tf_from_matrix,
        tf_from_rotation,
        tf_from_translation,
        tf_from_exp_coords
    );
    add!(
        tf_from_dual_quat,
        tf_as_exp_coords,
        tf_as_dual_quat,
        tf_compose
    );
    add!(
        tf_inv,
        tf_pow,
        tf_apply,
        tf_mean,
        spline_coefficients,
        angular_rates
    );
    Ok(m)
}
