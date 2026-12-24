//! Rigid transforms: a rotation followed by a translation, as 4 by 4 matrices.

use numers::{Array, DType, Result};

use super::rotation::{
    Matrix, Quat, Vector, matrix_of, mul, norm, quat_of_orthogonal, quat_of_rotvec,
    quats_of_matrices, rotvec_of, times, transpose,
};
use super::{Rotation, broadcast, groups, rows, stack, tuple, value};

/// A 4 by 4 matrix, row by row, whose last row is `0, 0, 0, 1`.
type Homogeneous = [f64; 16];

fn assemble(r: &Matrix, t: Vector) -> Homogeneous {
    #[rustfmt::skip]
    let m = [
        r[0], r[1], r[2], t[0],
        r[3], r[4], r[5], t[1],
        r[6], r[7], r[8], t[2],
        0.0, 0.0, 0.0, 1.0,
    ];
    m
}

fn rotation_part(m: &Homogeneous) -> Matrix {
    [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]
}

fn translation_part(m: &Homogeneous) -> Vector {
    [m[3], m[7], m[11]]
}

fn inverse(m: &Homogeneous) -> Homogeneous {
    let r = transpose(&rotation_part(m));
    assemble(&r, times(&r, translation_part(m)).map(|x| -x))
}

/// `I + a s + b s s`, with `s` the matrix of the cross product with `v`.
fn skew_series(v: Vector, a: f64, b: f64) -> Matrix {
    let s: Matrix = [0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0];
    let s2 = super::rotation::matmul(&s, &s);
    std::array::from_fn(|k| f64::from(u8::from(k % 4 == 0)) + a * s[k] + b * s2[k])
}

fn exp([a, b, c, x, y, z]: [f64; 6]) -> Homogeneous {
    let v = [a, b, c];
    let angle = norm(v);
    let (k1, k2) = if angle < 1e-3 {
        (
            0.5 - angle.powi(2) / 24.0 + angle.powi(4) / 720.0,
            1.0 / 6.0 - angle.powi(2) / 120.0 + angle.powi(4) / 5040.0,
        )
    } else {
        (
            (1.0 - angle.cos()) / angle.powi(2),
            (angle - angle.sin()) / angle.powi(3),
        )
    };
    let t = times(&skew_series(v, k1, k2), [x, y, z]);
    assemble(&matrix_of(quat_of_rotvec(v)), t)
}

fn log(m: &Homogeneous) -> [f64; 6] {
    let v = rotvec_of(quat_of_orthogonal(&rotation_part(m)));
    let angle = norm(v);
    let k = if angle < 1e-3 {
        1.0 / 12.0 + angle.powi(2) / 720.0 + angle.powi(4) / 30240.0
    } else {
        (1.0 - 0.5 * angle / (0.5 * angle).tan()) / angle.powi(2)
    };
    let t = times(&skew_series(v, -0.5, k), translation_part(m));
    [v[0], v[1], v[2], t[0], t[1], t[2]]
}

/// A unit real part (the identity for a zero one) and a dual part orthogonal to it.
fn unit_dual(real: Quat, dual: Quat) -> (Quat, Quat) {
    let n = real.iter().map(|x| x * x).sum::<f64>().sqrt();
    let (real, n) = match n == 0.0 {
        true => ([0.0, 0.0, 0.0, 1.0], 1.0),
        false => (real, n),
    };
    let real = real.map(|x| x / n);
    let mut dual = dual.map(|x| x / n);
    let along: f64 = real.iter().zip(&dual).map(|(r, d)| r * d).sum();
    dual.iter_mut().zip(real).for_each(|(d, r)| *d -= along * r);
    (real, dual)
}

/// Rigid transforms in three dimensions, `x -> R x + t`: one, or an array of them of the shape
/// [`RigidTransform::shape`].
#[derive(Debug, Clone, PartialEq)]
pub struct RigidTransform {
    shape: Vec<usize>,
    matrices: Vec<Homogeneous>,
}

impl RigidTransform {
    fn of(shape: Vec<usize>, matrices: Vec<Homogeneous>) -> Self {
        RigidTransform { shape, matrices }
    }

    /// Replaces each rotation part by the nearest orthogonal matrix.
    fn normalize(&mut self) -> Result<()> {
        let parts = self.matrices.iter().map(rotation_part).collect();
        let quats = quats_of_matrices(parts)?;
        for (m, q) in self.matrices.iter_mut().zip(quats) {
            *m = assemble(&matrix_of(q), translation_part(m));
        }
        Ok(())
    }

    /// From homogeneous matrices of shape `(..., 4, 4)`. With `normalize`, the rotation parts are
    /// made orthogonal; without, they are taken as they are.
    pub fn from_matrix(matrix: &Array, normalize: bool) -> Result<Self> {
        let expected = "Expected `matrix` to have shape (..., 4, 4)";
        let (shape, matrices) = rows::<16>(matrix, &[4, 4], expected)?;
        for (i, m) in matrices.iter().enumerate() {
            if m[12..] != [0.0, 0.0, 0.0, 1.0] {
                let mut at = vec![0; shape.len()];
                let mut rest = i;
                for (at, &n) in at.iter_mut().zip(&shape).rev() {
                    *at = rest % n;
                    rest /= n;
                }
                return Err(value(format!(
                    "Expected last row of transformation matrix {} to be exactly [0, 0, 0, 1], \
                     got {:?}",
                    tuple(&at),
                    &m[12..]
                )));
            }
        }
        let mut out = Self::of(shape, matrices);
        if normalize {
            out.normalize()?;
        }
        Ok(out)
    }

    /// The rotations without a translation.
    pub fn from_rotation(rotation: &Rotation) -> Self {
        let turn = |&q: &Quat| assemble(&matrix_of(q), [0.0; 3]);
        Self::of(
            rotation.shape.clone(),
            rotation.quats.iter().map(turn).collect(),
        )
    }

    /// Translations by vectors of shape `(..., 3)`.
    pub fn from_translation(translation: &Array) -> Result<Self> {
        let expected = "Expected `translation` to have shape (..., 3)";
        let (shape, t) = rows::<3>(translation, &[3], expected)?;
        let identity = matrix_of([0.0, 0.0, 0.0, 1.0]);
        let matrices = t.into_iter().map(|t| assemble(&identity, t)).collect();
        Ok(Self::of(shape, matrices))
    }

    /// The rotation followed by the translation of shape `(..., 3)`.
    pub fn from_components(translation: &Array, rotation: &Rotation) -> Result<Self> {
        Self::from_translation(translation)?.compose(&Self::from_rotation(rotation))
    }

    /// From exponential coordinates of shape `(..., 6)`: a rotation vector and the translation part
    /// of the logarithm.
    pub fn from_exp_coords(exp_coords: &Array) -> Result<Self> {
        let expected = "Expected `exp_coords` to have shape (..., 6)";
        let (shape, v) = rows::<6>(exp_coords, &[6], expected)?;
        Ok(Self::of(shape, v.into_iter().map(exp).collect()))
    }

    /// From dual quaternions of shape `(..., 8)`, the real part first, normalized.
    pub fn from_dual_quat(dual_quat: &Array, scalar_first: bool) -> Result<Self> {
        let expected = "Expected `dual_quat` to have shape (..., 8)";
        let (shape, v) = rows::<8>(dual_quat, &[8], expected)?;
        let matrices = v.into_iter().map(|v| {
            let mut real: Quat = std::array::from_fn(|i| v[i]);
            let mut dual: Quat = std::array::from_fn(|i| v[i + 4]);
            if scalar_first {
                real.rotate_left(1);
                dual.rotate_left(1);
            }
            let (real, dual) = unit_dual(real, dual);
            let t = mul(dual, [-real[0], -real[1], -real[2], real[3]]);
            assemble(&matrix_of(real), [2.0 * t[0], 2.0 * t[1], 2.0 * t[2]])
        });
        Ok(Self::of(shape, matrices.collect()))
    }

    /// The transforms that do nothing.
    pub fn identity(shape: &[usize]) -> Self {
        Self::from_rotation(&Rotation::identity(shape))
    }

    /// The elements of each of `transforms`, one after another. A single one counts as one.
    pub fn concatenate(transforms: &[RigidTransform]) -> Result<Self> {
        let rest = |t: &RigidTransform| t.shape.get(1..).unwrap_or(&[]).to_vec();
        let Some(first) = transforms.first() else {
            return Err(value("need at least one transform to concatenate"));
        };
        if transforms.iter().any(|t| rest(t) != rest(first)) {
            return Err(value("the shapes of the transforms do not match"));
        }
        let n = transforms
            .iter()
            .map(|t| t.shape.first().copied().unwrap_or(1))
            .sum();
        let matrices = transforms
            .iter()
            .flat_map(|t| t.matrices.iter().copied())
            .collect();
        Ok(Self::of([vec![n], rest(first)].concat(), matrices))
    }

    /// The empty shape for a single transform.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Of shape `(..., 4, 4)`.
    pub fn as_matrix(&self) -> Result<Array> {
        stack(self.matrices.clone(), &self.shape, &[4, 4])
    }

    pub fn rotation(&self) -> Result<Rotation> {
        Ok(Rotation {
            shape: self.shape.clone(),
            quats: quats_of_matrices(self.matrices.iter().map(rotation_part).collect())?,
        })
    }

    /// Of shape `(..., 3)`.
    pub fn translation(&self) -> Result<Array> {
        let t = self.matrices.iter().map(translation_part).collect();
        stack(t, &self.shape, &[3])
    }

    /// Of shape `(..., 6)`.
    pub fn as_exp_coords(&self) -> Result<Array> {
        let out = self.matrices.iter().map(log).collect();
        stack(out, &self.shape, &[6])
    }

    /// Of shape `(..., 8)`.
    pub fn as_dual_quat(&self, scalar_first: bool) -> Result<Array> {
        let out = self.matrices.iter().map(|m| {
            let mut real = quat_of_orthogonal(&rotation_part(m));
            let t = translation_part(m);
            let mut dual = mul([t[0], t[1], t[2], 0.0], real).map(|x| 0.5 * x);
            if scalar_first {
                real.rotate_right(1);
                dual.rotate_right(1);
            }
            std::array::from_fn::<f64, 8, _>(|i| if i < 4 { real[i] } else { dual[i - 4] })
        });
        stack(out.collect(), &self.shape, &[8])
    }

    /// `self` after `other`, normalized. The shapes broadcast.
    pub fn compose(&self, other: &RigidTransform) -> Result<RigidTransform> {
        let (shape, pairs) = broadcast(&self.shape, &other.shape).ok_or_else(|| {
            value(format!(
                "Cannot broadcast {} transforms in first to {} transforms in second object.",
                tuple(&self.shape),
                tuple(&other.shape)
            ))
        })?;
        let product = |&(i, j): &(usize, usize)| -> Homogeneous {
            let (a, b) = (&self.matrices[i], &other.matrices[j]);
            std::array::from_fn(|k| (0..4).map(|l| a[4 * (k / 4) + l] * b[4 * l + k % 4]).sum())
        };
        let mut out = Self::of(shape, pairs.iter().map(product).collect());
        out.normalize()?;
        Ok(out)
    }

    /// The transforms that undo these.
    pub fn inv(&self) -> RigidTransform {
        Self::of(
            self.shape.clone(),
            self.matrices.iter().map(inverse).collect(),
        )
    }

    /// The same screw motions, `n` times as far.
    pub fn pow(&self, n: f64) -> RigidTransform {
        if n == 0.0 {
            Self::identity(&self.shape)
        } else if n == -1.0 {
            self.inv()
        } else if n == 1.0 {
            self.clone()
        } else {
            let scaled = |m| exp(log(m).map(|x| x * n));
            Self::of(
                self.shape.clone(),
                self.matrices.iter().map(scaled).collect(),
            )
        }
    }

    /// The points of shape `(..., 3)` transformed, or back with `inverse`. The leading shapes
    /// broadcast.
    pub fn apply(&self, points: &Array, inverse_: bool) -> Result<Array> {
        let expected = "Expected vector to have shape (..., 3)";
        let (shape, v) = rows::<3>(points, &[3], expected)?;
        let (shape, pairs) = broadcast(&self.shape, &shape).ok_or_else(|| {
            value(format!(
                "operands could not be broadcast together: {} transforms and {} vectors",
                tuple(&self.shape),
                tuple(&shape)
            ))
        })?;
        let matrices: Vec<Homogeneous> = match inverse_ {
            true => self.matrices.iter().map(inverse).collect(),
            false => self.matrices.clone(),
        };
        let out = pairs.iter().map(|&(i, j)| {
            let r = times(&rotation_part(&matrices[i]), v[j]);
            let t = translation_part(&matrices[i]);
            [r[0] + t[0], r[1] + t[1], r[2] + t[2]]
        });
        stack(out.collect(), &shape, &[3])
    }

    /// The mean rotation and the mean translation of these, or of those along the axes `axis`, each
    /// with its weight. The weights broadcast to [`RigidTransform::shape`].
    pub fn mean(&self, weights: Option<&Array>, axis: Option<&[isize]>) -> Result<RigidTransform> {
        if self.shape.first() == Some(&0) {
            return Err(value("Mean of an empty transform set is undefined."));
        }
        let (kept, groups) = groups(&self.shape, axis, "transform")?;
        if axis.is_some_and(<[isize]>::is_empty) {
            return Ok(self.clone());
        }
        let rotations = Rotation {
            shape: self.shape.clone(),
            quats: self
                .matrices
                .iter()
                .map(|m| quat_of_orthogonal(&rotation_part(m)))
                .collect(),
        };
        let rotation = rotations.mean(weights, axis)?;
        let weights = match weights {
            Some(w) => w
                .astype(DType::F64)?
                .broadcast_to(&self.shape)?
                .to_vec::<f64>()
                .expect("cast to f64"),
            None => vec![1.0; self.matrices.len()],
        };
        let matrices = groups.iter().zip(&rotation.quats).map(|(g, &q)| {
            let total: f64 = g.iter().map(|&i| weights[i]).sum();
            let t = std::array::from_fn(|k| {
                let sum: f64 = g
                    .iter()
                    .map(|&i| weights[i] * translation_part(&self.matrices[i])[k])
                    .sum();
                sum / total
            });
            assemble(&matrix_of(q), t)
        });
        Ok(Self::of(kept, matrices.collect()))
    }
}
