//! Rotations between key times.

use numers::{Array, Result};

use super::rotation::{Vector, cross, dot, mul, norm, quat_of_rotvec, rotvec_of};
use super::{Rotation, rows, stack, tuple, value};
use crate::field::load;
use crate::interpolate::{Basis, Extrapolate, PPoly};
use crate::linalg;

/// The times and the knots of an interpolation: at least two rotations in a row, one per time, at
/// increasing times. The second value is the rotation vectors from each knot to the next.
fn segments(times: &[f64], knots: &Rotation) -> Result<Vec<Vector>> {
    if knots.shape.len() > 1 {
        return Err(value(
            "Rotations with more than 1 leading dimension are not supported.",
        ));
    }
    if knots.shape.len() != 1 || knots.shape[0] < 2 {
        return Err(value(
            "`rotations` must be a sequence of at least 2 rotations.",
        ));
    }
    if times.len() != knots.quats.len() {
        return Err(value(format!(
            "Expected number of rotations to be equal to number of timestamps given, got {} \
             rotations and {} timestamps.",
            knots.quats.len(),
            times.len()
        )));
    }
    if times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(value("Times must be in strictly increasing order."));
    }
    let step = |w: &[[f64; 4]]| {
        let [x, y, z, s] = w[0];
        rotvec_of(mul([-x, -y, -z, s], w[1]))
    };
    Ok(knots.quats.windows(2).map(step).collect())
}

/// Times as `f64`, a scalar or a row of them.
fn instants(times: &Array) -> Result<(Vec<usize>, Vec<f64>)> {
    if times.ndim() > 1 {
        return Err(value("`times` must be at most 1-dimensional."));
    }
    Ok((times.shape().to_vec(), load::<f64>(times, times.shape())?))
}

/// The knot at the start of the segment of `t`, and for the ends and beyond them that of the first
/// or last one.
fn segment(times: &[f64], t: f64) -> usize {
    times
        .partition_point(|&x| x <= t)
        .saturating_sub(1)
        .min(times.len() - 2)
}

/// Spherical linear interpolation: constant angular velocity between each pair of rotations.
#[derive(Debug, Clone)]
pub struct Slerp {
    times: Vec<f64>,
    knots: Rotation,
    rotvecs: Vec<Vector>,
}

impl Slerp {
    pub fn new(times: &[f64], rotations: &Rotation) -> Result<Self> {
        Ok(Slerp {
            rotvecs: segments(times, rotations)?,
            times: times.to_vec(),
            knots: rotations.clone(),
        })
    }

    /// The rotations from each knot to the next, as rotation vectors of shape `(n - 1, 3)`.
    pub fn rotvecs(&self) -> Result<Array> {
        stack(self.rotvecs.clone(), &[self.rotvecs.len()], &[3])
    }

    /// The rotations at `times`, a scalar or a row, within the key times.
    pub fn evaluate(&self, times: &Array) -> Result<Rotation> {
        let (shape, at) = instants(times)?;
        let (first, last) = (self.times[0], self.times[self.times.len() - 1]);
        let quats = at.into_iter().map(|t| {
            if !(first..=last).contains(&t) {
                return Err(value(format!(
                    "Interpolation times must be within the range [{first:?}, {last:?}], both \
                     inclusive."
                )));
            }
            let i = segment(&self.times, t);
            let part = (t - self.times[i]) / (self.times[i + 1] - self.times[i]);
            let q = mul(
                self.knots.quats[i],
                quat_of_rotvec(self.rotvecs[i].map(|x| x * part)),
            );
            let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            Ok(q.map(|x| x / n))
        });
        Ok(Rotation {
            quats: quats.collect::<Result<_>>()?,
            shape,
        })
    }
}

/// `I + a s + b s s` applied to `x`, with `s` the cross product with `v`.
fn series(v: Vector, a: f64, b: f64, x: Vector) -> Vector {
    let c = cross(v, x);
    let cc = cross(v, c);
    std::array::from_fn(|i| x[i] + a * c[i] + b * cc[i])
}

/// The derivative of the rotation vector from the angular rate.
fn rotvec_rate(v: Vector, rate: Vector) -> Vector {
    let n = norm(v);
    let k = if n > 1e-4 {
        (1.0 - 0.5 * n / (0.5 * n).tan()) / (n * n)
    } else {
        1.0 / 12.0 + n * n / 720.0
    };
    series(v, 0.5, k, rate)
}

/// The angular rate from the derivative of the rotation vector, the inverse of [`rotvec_rate`].
fn angular_rate(v: Vector, derivative: Vector) -> Vector {
    let n = norm(v);
    let (k1, k2) = if n > 1e-4 {
        ((1.0 - n.cos()) / (n * n), (n - n.sin()) / n.powi(3))
    } else {
        (0.5 - n * n / 24.0, 1.0 / 6.0 - n * n / 120.0)
    };
    series(v, -k1, k2, derivative)
}

/// The part of the angular acceleration that does not involve the second derivative of `v`.
fn nonlinear_term(v: Vector, d: Vector) -> Vector {
    let n = norm(v);
    let dp = dot(v, d);
    let cp = cross(v, d);
    let (ccp, dccp) = (cross(v, cp), cross(d, cp));
    let (k1, k2, k3) = if n > 1e-4 {
        (
            (-n * n.sin() - 2.0 * (n.cos() - 1.0)) / n.powi(4),
            (-2.0 * n + 3.0 * n.sin() - n * n.cos()) / n.powi(5),
            (n - n.sin()) / n.powi(3),
        )
    } else {
        (
            1.0 / 12.0 - n * n / 180.0,
            -1.0 / 60.0 + n * n / 12604.0,
            1.0 / 6.0 - n * n / 120.0,
        )
    };
    std::array::from_fn(|i| dp * (k1 * cp[i] + k2 * ccp[i]) + k3 * dccp[i])
}

/// The angular rates, or with `second` the angular accelerations, of a rotation vector and its
/// derivatives, all of shape `(..., 3)`.
pub fn angular_rates(rotvecs: &Array, first: &Array, second: Option<&Array>) -> Result<Array> {
    let expected = "Expected vectors of shape (..., 3)";
    let (shape, v) = rows::<3>(rotvecs, &[3], expected)?;
    let (shape1, d) = rows::<3>(first, &[3], expected)?;
    let second = second.map(|s| rows::<3>(s, &[3], expected)).transpose()?;
    if shape1 != shape || second.as_ref().is_some_and(|s| s.0 != shape) {
        return Err(value(format!(
            "the derivatives must have the shape of the rotation vectors, {}",
            tuple(rotvecs.shape())
        )));
    }
    let out = (0..v.len()).map(|i| match &second {
        None => angular_rate(v[i], d[i]),
        Some((_, dd)) => {
            let (a, b) = (angular_rate(v[i], dd[i]), nonlinear_term(v[i], d[i]));
            std::array::from_fn(|k| a[k] + b[k])
        }
    });
    stack(out.collect(), &shape, &[3])
}

/// The unknown angular rates at the inner knots, which make the angular acceleration continuous:
/// SciPy's iteration over a block tridiagonal system.
fn solve_rates(dt: &[f64], rotvecs: &[Vector], rates: &mut [Vector]) -> Result<()> {
    const ITERATIONS: usize = 10;
    const TOLERANCE: f64 = 1e-9;
    let inner = rotvecs.len() - 1;
    let size = 3 * inner;
    let unit = |k: usize| std::array::from_fn::<f64, 3, _>(|i| f64::from(u8::from(i == k)));
    // Rows: 5 diagonals above the main one, that, and 5 below.
    let mut band = vec![0.0; 11 * size];
    let mut set = |i: usize, j: usize, x: f64| band[(5 + i - j) * size + j] = x;
    for k in 0..inner {
        for c in 0..3 {
            set(3 * k + c, 3 * k + c, 4.0 * (1.0 / dt[k] + 1.0 / dt[k + 1]));
        }
        if k + 1 < inner {
            let v = rotvecs[k + 1];
            for c in 0..3 {
                let below = angular_rate(v, unit(c));
                let above = rotvec_rate(v, unit(c));
                for r in 0..3 {
                    set(3 * (k + 1) + r, 3 * k + c, 2.0 * below[r] / dt[k + 1]);
                    set(3 * k + r, 3 * (k + 1) + c, 2.0 * above[r] / dt[k + 1]);
                }
            }
        }
    }
    let mut right: Vec<Vector> = (0..inner)
        .map(|k| {
            std::array::from_fn(|c| {
                6.0 * (rotvecs[k][c] * dt[k].powi(-2) + rotvecs[k + 1][c] * dt[k + 1].powi(-2))
            })
        })
        .collect();
    let first = angular_rate(rotvecs[0], rates[0]);
    let last = rotvec_rate(rotvecs[inner], rates[inner]);
    for c in 0..3 {
        right[0][c] -= 2.0 / dt[0] * first[c];
        right[inner - 1][c] -= 2.0 / dt[inner] * last[c];
    }
    let band = Array::from_vec(band, &[11, size])?;
    for _ in 0..ITERATIONS {
        let b: Vec<f64> = (0..inner)
            .flat_map(|k| {
                let term = nonlinear_term(rotvecs[k], rotvec_rate(rotvecs[k], rates[k]));
                std::array::from_fn::<f64, 3, _>(|c| right[k][c] - term[c])
            })
            .collect();
        let x = linalg::solve_banded((5, 5), &band, &Array::from_vec(b, &[size])?)?;
        let x = load::<f64>(&x, &[size])?;
        let x = x.as_chunks::<3>().0;
        let settled = x.iter().zip(rates.iter()).all(|(new, old)| {
            (0..3).all(|c| (new[c] - old[c]).abs() < TOLERANCE * (1.0 + new[c].abs()))
        });
        rates[..inner].copy_from_slice(x);
        if settled {
            break;
        }
    }
    Ok(())
}

/// A curve through rotations with continuous angular velocity and acceleration.
#[derive(Debug, Clone)]
pub struct RotationSpline {
    times: Vec<f64>,
    knots: Rotation,
    /// The rotation vector from the knot at the start of each segment.
    rotvecs: PPoly,
    coefficients: Array,
}

impl RotationSpline {
    pub fn new(times: &[f64], rotations: &Rotation) -> Result<Self> {
        let rotvecs = segments(times, rotations)?;
        let n = rotvecs.len();
        let dt: Vec<f64> = times.windows(2).map(|w| w[1] - w[0]).collect();
        let secants: Vec<Vector> = (0..n).map(|i| rotvecs[i].map(|x| x / dt[i])).collect();
        let mut rates = secants.clone();
        let derivatives: Vec<Vector> = if n == 1 {
            rates.clone()
        } else {
            solve_rates(&dt, &rotvecs, &mut rates)?;
            let derivatives = (0..n).map(|i| rotvec_rate(rotvecs[i], rates[i])).collect();
            // The rate at the start of each segment, rather than at its end.
            rates.rotate_right(1);
            rates[0] = secants[0];
            derivatives
        };
        let mut c = vec![0.0; 4 * n * 3];
        for i in 0..n {
            let h = dt[i];
            for k in 0..3 {
                let (v, w, d) = (rotvecs[i][k], rates[i][k], derivatives[i][k]);
                c[(3 * i) + k] = (-2.0 * v + h * w + h * d) / h.powi(3);
                c[(n + i) * 3 + k] = (3.0 * v - 2.0 * h * w - h * d) / h.powi(2);
                c[(2 * n + i) * 3 + k] = w;
            }
        }
        let coefficients = Array::from_vec(c, &[4, n, 3])?;
        let breaks = Array::from_vec(times.to_vec(), &[times.len()])?;
        Ok(RotationSpline {
            rotvecs: PPoly::new(coefficients.clone(), breaks, Basis::Power)?,
            times: times.to_vec(),
            knots: rotations.clone(),
            coefficients,
        })
    }

    /// The cubic polynomials of the rotation vector on each segment, of shape `(4, n - 1, 3)`, the
    /// highest power first.
    pub fn coefficients(&self) -> &Array {
        &self.coefficients
    }

    /// The rotations at `times`, a scalar or a row. Beyond the key times the end pieces continue.
    pub fn evaluate(&self, times: &Array) -> Result<Rotation> {
        let (shape, at) = instants(times)?;
        let v = self.rotvecs.evaluate(times, 0, Extrapolate::Yes)?;
        let (_, v) = rows::<3>(&v, &[3], "rotation vectors")?;
        let quats = at.iter().zip(v).map(|(&t, v)| {
            let q = mul(self.knots.quats[segment(&self.times, t)], quat_of_rotvec(v));
            let n = norm([q[0], q[1], q[2]]).hypot(q[3]);
            q.map(|x| x / n)
        });
        Ok(Rotation {
            quats: quats.collect(),
            shape,
        })
    }

    /// The angular rates (`order` 1) or accelerations (`order` 2) at `times`, in radians per unit of
    /// time, of shape `times.shape + (3,)`.
    pub fn evaluate_rate(&self, times: &Array, order: usize) -> Result<Array> {
        instants(times)?;
        let at = |nu| self.rotvecs.evaluate(times, nu, Extrapolate::Yes);
        match order {
            1 => angular_rates(&at(0)?, &at(1)?, None),
            2 => angular_rates(&at(0)?, &at(1)?, Some(&at(2)?)),
            _ => Err(value("`order` must be 1 or 2.")),
        }
    }
}
