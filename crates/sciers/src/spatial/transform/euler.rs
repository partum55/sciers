//! Euler and Davenport angles (E. Bernardes and S. Viollet, PLoS ONE 17(11), 2022).

use std::f64::consts::{PI, TAU};

use numers::{Array, DType, Result};

use super::rotation::{Quat, Vector, cross, dot, mul, norm};
use super::{Rotation, broadcast, rows, stack, tuple, value};
use crate::field::load;

/// The quaternion of a turn by `angle` about the axis of this index.
fn turn(axis: usize, angle: f64) -> Quat {
    let mut q = [0.0; 4];
    q[axis] = (angle / 2.0).sin();
    q[3] = (angle / 2.0).cos();
    q
}

/// The indices of the axes of a sequence such as `"xyz"` or `"ZXZ"`, and whether it is intrinsic.
fn axes_of(seq: &str) -> Result<(Vec<usize>, bool)> {
    let only = |set: &str| !seq.is_empty() && seq.chars().all(|c| set.contains(c));
    let (intrinsic, extrinsic) = (only("XYZ"), only("xyz"));
    if !(intrinsic || extrinsic) {
        return Err(value(format!(
            "Expected axes from `seq` to be from ['x', 'y', 'z'] or ['X', 'Y', 'Z'], got {seq}"
        )));
    }
    let axes: Vec<usize> = seq
        .bytes()
        .map(|b| usize::from(b.to_ascii_lowercase() - b'x'))
        .collect();
    if axes.windows(2).any(|w| w[0] == w[1]) {
        return Err(value(format!(
            "Expected consecutive axes to be different, got {seq}"
        )));
    }
    Ok((axes, intrinsic))
}

/// `"e"` or `"extrinsic"`, `"i"` or `"intrinsic"`.
fn is_extrinsic(order: &str) -> Result<bool> {
    match order {
        "e" | "extrinsic" => Ok(true),
        "i" | "intrinsic" => Ok(false),
        _ => Err(value(format!(
            "order should be 'e'/'extrinsic' for extrinsic sequences or 'i'/'intrinsic' for \
             intrinsic sequences, got {order}"
        ))),
    }
}

/// The three angles of the algorithm from the permuted quaternion `(a, b, c, d)`, and whether the
/// middle one is at a singularity (gimbal lock), where the third is set to 0.
fn angles_of(
    extrinsic: bool,
    symmetric: bool,
    sign: f64,
    lambda: f64,
    [a, b, c, d]: Quat,
) -> (Vector, bool) {
    let (first, third) = if extrinsic { (0, 2) } else { (2, 0) };
    let mut angles = [0.0; 3];
    angles[1] = 2.0 * c.hypot(d).atan2(a.hypot(b));
    let zero = angles[1].abs() <= 1e-7;
    let half_turn = (angles[1] - PI).abs() <= 1e-7;
    let (half_sum, half_diff) = (b.atan2(a), d.atan2(c));
    if zero {
        angles[0] = 2.0 * half_sum;
    } else if half_turn {
        angles[0] = 2.0 * half_diff * if extrinsic { -1.0 } else { 1.0 };
    } else {
        angles[first] = half_sum - half_diff;
        angles[third] = half_sum + half_diff;
    }
    // Tait-Bryan sequences, such as xyz.
    if !symmetric {
        angles[third] *= sign;
        angles[1] -= lambda;
    }
    for x in &mut angles {
        if *x < -PI {
            *x += TAU;
        } else if *x > PI {
            *x -= TAU;
        }
    }
    (angles, zero || half_turn)
}

/// The rows of `found`, in degrees if asked, and whether any of them is at a singularity.
fn angles_array(
    shape: &[usize],
    found: impl Iterator<Item = (Vector, bool)>,
    degrees: bool,
) -> Result<(Array, bool)> {
    let scale = if degrees { 180.0 / PI } else { 1.0 };
    let mut locked = false;
    let angles = found.map(|(angles, lock)| {
        locked |= lock;
        angles.map(|x| x * scale)
    });
    let angles = stack(angles.collect(), shape, &[3])?;
    Ok((angles, locked))
}

/// The angles of shape `(..., n)` as `f64` in radians, and the leading shape.
fn angle_rows(angles: &Array, n: usize, degrees: bool) -> Result<(Vec<usize>, Vec<f64>)> {
    let mut shape = angles.shape().to_vec();
    let last = shape.pop().unwrap_or(1);
    if last != n {
        return Err(value(format!(
            "Expected last dimension of `angles` to match number of sequence axes specified, got \
             {last}."
        )));
    }
    let mut data = load::<f64>(angles, angles.shape())?;
    if degrees {
        data.iter_mut().for_each(|x| *x *= PI / 180.0);
    }
    Ok((shape, data))
}

fn length(v: Vector) -> Vector {
    let n = norm(v);
    v.map(|x| x / n)
}

impl Rotation {
    /// From turns about the coordinate axes, such as `"xyz"` (extrinsic: about the fixed axes) or
    /// `"ZXZ"` (intrinsic: about the turned ones). `angles` has the shape `(..., seq.len())`, or is
    /// a scalar for one axis.
    pub fn from_euler(seq: &str, angles: &Array, degrees: bool) -> Result<Self> {
        if seq.is_empty() || seq.len() > 3 {
            return Err(value(format!(
                "Expected axis specification to be a non-empty string of upto 3 characters, got \
                 {seq}"
            )));
        }
        let (axes, intrinsic) = axes_of(seq)?;
        let (shape, data) = angle_rows(angles, axes.len(), degrees)?;
        let quats = data.chunks_exact(axes.len()).map(|angles| {
            let turns = axes.iter().zip(angles).map(|(&axis, &x)| turn(axis, x));
            turns
                .reduce(|q, t| if intrinsic { mul(q, t) } else { mul(t, q) })
                .expect("at least one axis")
        });
        Ok(Rotation {
            quats: quats.collect(),
            shape,
        })
    }

    /// The Euler angles, of shape `(..., 3)`, and whether any rotation is in gimbal lock, where the
    /// third angle is 0.
    pub fn as_euler(&self, seq: &str, degrees: bool) -> Result<(Array, bool)> {
        if seq.len() != 3 {
            return Err(value(format!("Expected 3 axes, got {seq}.")));
        }
        let (mut axes, intrinsic) = axes_of(seq)?;
        // The algorithm is for extrinsic turns: intrinsic ones are those in the reverse order.
        if intrinsic {
            axes.reverse();
        }
        let (i, j) = (axes[0], axes[1]);
        let symmetric = i == axes[2];
        let k = if symmetric { 3 - i - j } else { axes[2] };
        let (a, b, c) = (i as f64, j as f64, k as f64);
        let sign = (a - b) * (b - c) * (c - a) / 2.0;
        let found = self.quats.iter().map(|q| {
            let parts = if symmetric {
                [q[3], q[i], q[j], q[k] * sign]
            } else {
                [
                    q[3] - q[j],
                    q[i] + q[k] * sign,
                    q[j] + q[3],
                    q[k] * sign - q[i],
                ]
            };
            angles_of(!intrinsic, symmetric, sign, PI / 2.0, parts)
        });
        angles_array(&self.shape, found, degrees)
    }

    /// From turns about up to three axes of any direction, each orthogonal to the next. `axes` has
    /// the shape `(3,)` or `(..., n, 3)` and `angles` `(..., n)`; `order` is `"e"`/`"extrinsic"` or
    /// `"i"`/`"intrinsic"`.
    pub fn from_davenport(
        axes: &Array,
        order: &str,
        angles: &Array,
        degrees: bool,
    ) -> Result<Self> {
        let extrinsic = is_extrinsic(order)?;
        let wrong = || value("Axes must be vectors of length 3.");
        let mut axes_shape = axes.shape().to_vec();
        if axes_shape.pop() != Some(3) {
            return Err(wrong());
        }
        let n = axes_shape.pop().unwrap_or(1);
        if !(1..=3).contains(&n) {
            return Err(value(format!("Expected up to 3 axes, got {n}")));
        }
        let mut units: Vec<Vector> = load::<f64>(axes, axes.shape())?.as_chunks::<3>().0.to_vec();
        units.iter_mut().for_each(|v| *v = length(*v));
        for set in units.chunks_exact(n) {
            if set.windows(2).any(|w| dot(w[0], w[1]).abs() >= 1e-7) {
                return Err(value("Consecutive axes must be orthogonal."));
            }
        }
        let mismatch = || {
            value(format!(
                "Expected `angles` to match number of axes, got {} angles and {} axes.",
                tuple(angles.shape()),
                tuple(axes.shape())
            ))
        };
        let (angle_shape, data) = angle_rows(angles, n, degrees).map_err(|_| mismatch())?;
        let (shape, pairs) = broadcast(&axes_shape, &angle_shape).ok_or_else(mismatch)?;
        let quats = pairs.iter().map(|&(a, t)| {
            let identity = [0.0, 0.0, 0.0, 1.0];
            units[a * n..][..n]
                .iter()
                .zip(&data[t * n..][..n])
                .fold(identity, |q, (v, &x)| {
                    let turn = super::rotation::quat_of_rotvec(v.map(|v| v * x));
                    if extrinsic {
                        mul(turn, q)
                    } else {
                        mul(q, turn)
                    }
                })
        });
        Ok(Rotation {
            quats: quats.collect(),
            shape,
        })
    }

    /// The angles about three axes of shape `(3, 3)`, or `(..., 3, 3)` broadcasting with the
    /// rotations: the generalization of [`Rotation::as_euler`].
    pub fn as_davenport(&self, axes: &Array, order: &str, degrees: bool) -> Result<(Array, bool)> {
        let extrinsic = is_extrinsic(order)?;
        let shape = axes.shape();
        if shape.len() < 2 || shape[shape.len() - 2] != 3 {
            return Err(value(format!("Expected 3 axes, got {}.", tuple(shape))));
        }
        let axes = axes.astype(DType::F64)?;
        let (axes_shape, sets) = rows::<9>(&axes, &[3, 3], "Axes must be vectors of length 3.")
            .map_err(|_| value("Axes must be vectors of length 3."))?;
        let mut units = Vec::with_capacity(sets.len());
        for m in &sets {
            let set = [0, 3, 6].map(|i| length([m[i], m[i + 1], m[i + 2]]));
            if dot(set[0], set[1]) >= 1e-7 || dot(set[1], set[2]) >= 1e-7 {
                return Err(value("Consecutive axes must be orthogonal."));
            }
            units.push(set);
        }
        let (out_shape, pairs) = broadcast(&axes_shape, &self.shape).ok_or_else(|| {
            value(format!(
                "Expected `axes` to match number of rotations, got {} axes and {} rotations.",
                tuple(shape),
                tuple(&self.shape)
            ))
        })?;
        let found = pairs.iter().map(|&(a, r)| {
            let [mut n1, mut n2, mut n3] = units[a];
            if !extrinsic {
                std::mem::swap(&mut n1, &mut n3);
            }
            let mut n_cross = cross(n1, n2);
            let mut lambda = dot(n3, n_cross).atan2(dot(n3, n1));
            // The other set of angles, compatible with `as_euler`.
            let other = lambda < 0.0;
            if other {
                n2 = n2.map(|x| -x);
                n_cross = n_cross.map(|x| -x);
                lambda = -lambda;
            }
            let (s, c) = (lambda / 2.0).sin_cos();
            let q = mul([s * n2[0], s * n2[1], s * n2[2], c], self.quats[r]);
            let v = [q[0], q[1], q[2]];
            let parts = [q[3], dot(v, n1), dot(v, n2), dot(v, n_cross)];
            let (mut angles, lock) = angles_of(extrinsic, false, 1.0, lambda, parts);
            if other {
                angles[1] = -angles[1];
            }
            (angles, lock)
        });
        angles_array(&out_shape, found, degrees)
    }
}
