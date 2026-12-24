//! Rotations as unit quaternions `(x, y, z, w)`.

use std::f64::consts::{PI, SQRT_2, TAU};

use numers::random::Generator;
use numers::{Array, DType, Result};

use super::{broadcast, groups, rows, stack, tuple, value};
use crate::linalg;

pub(super) type Quat = [f64; 4];
pub(super) type Vector = [f64; 3];
/// A 3 by 3 matrix, row by row.
pub(super) type Matrix = [f64; 9];

/// The product `p q`: the rotation `q`, then `p`.
pub(super) fn mul(p: Quat, q: Quat) -> Quat {
    let c = cross([p[0], p[1], p[2]], [q[0], q[1], q[2]]);
    [
        p[3] * q[0] + q[3] * p[0] + c[0],
        p[3] * q[1] + q[3] * p[1] + c[1],
        p[3] * q[2] + q[3] * p[2] + c[2],
        p[3] * q[3] - p[0] * q[0] - p[1] * q[1] - p[2] * q[2],
    ]
}

pub(super) fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn norm(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

pub(super) fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub(super) fn det(m: &Matrix) -> f64 {
    dot(
        [m[0], m[1], m[2]],
        cross([m[3], m[4], m[5]], [m[6], m[7], m[8]]),
    )
}

/// `q` divided by its norm, or `None` if that is 0 or NaN.
fn unit(q: Quat) -> Option<Quat> {
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    (n > 0.0).then(|| q.map(|x| x / n))
}

/// The one of `q` and `-q`, the same rotation, with the first of `w, x, y, z` that is not 0 positive.
pub(super) fn canonical(q: Quat) -> Quat {
    let first = [q[3], q[0], q[1], q[2]].into_iter().find(|&x| x != 0.0);
    match first.is_some_and(|x| x < 0.0) {
        true => q.map(|x| -x),
        false => q,
    }
}

pub(super) fn matrix_of([x, y, z, w]: Quat) -> Matrix {
    let (x2, y2, z2, w2) = (x * x, y * y, z * z, w * w);
    let (xy, zw, xz, yw, yz, xw) = (x * y, z * w, x * z, y * w, y * z, x * w);
    [
        x2 - y2 - z2 + w2,
        2.0 * (xy - zw),
        2.0 * (xz + yw),
        2.0 * (xy + zw),
        -x2 + y2 - z2 + w2,
        2.0 * (yz - xw),
        2.0 * (xz - yw),
        2.0 * (yz + xw),
        -x2 - y2 + z2 + w2,
    ]
}

/// The quaternion of an orthogonal matrix (F. L. Markley, J. Guid. Control Dyn. 31, 2008).
pub(super) fn quat_of_orthogonal(m: &Matrix) -> Quat {
    let at = |i: usize, j: usize| m[3 * i + j];
    let trace = at(0, 0) + at(1, 1) + at(2, 2);
    let decision = [at(0, 0), at(1, 1), at(2, 2), trace];
    let choice = (1..4).fold(0, |best, i| {
        if decision[i] > decision[best] {
            i
        } else {
            best
        }
    });
    let mut q = [0.0; 4];
    if choice != 3 {
        let (i, j, k) = (choice, (choice + 1) % 3, (choice + 2) % 3);
        q[i] = 1.0 - trace + 2.0 * at(i, i);
        q[j] = at(j, i) + at(i, j);
        q[k] = at(k, i) + at(i, k);
        q[3] = at(k, j) - at(j, k);
    } else {
        q = [
            at(2, 1) - at(1, 2),
            at(0, 2) - at(2, 0),
            at(1, 0) - at(0, 1),
            1.0 + trace,
        ];
    }
    unit(q).unwrap_or(q)
}

/// The quaternions of matrices with a positive determinant, each replaced by the nearest orthogonal
/// one first where it is not orthogonal.
pub(super) fn quats_of_matrices(mut matrices: Vec<Matrix>) -> Result<Vec<Quat>> {
    let mut skewed = Vec::new();
    for (i, m) in matrices.iter().enumerate() {
        if det(m) <= 0.0 {
            return Err(value(format!(
                "Non-positive determinant (left-handed or null coordinate frame) in rotation \
                 matrix {i}: {m:?}."
            )));
        }
        // NumPy's `isclose(m @ m.T, eye, atol=1e-12)`, with its relative tolerance of 1e-5.
        let orthogonal = (0..9).all(|k| {
            let (r, c) = (k / 3, k % 3);
            let g: f64 = (0..3).map(|j| m[3 * r + j] * m[3 * c + j]).sum();
            let one = f64::from(u8::from(r == c));
            (g - one).abs() <= 1e-12 + 1e-5 * one
        });
        if !orthogonal {
            skewed.push(i);
        }
    }
    if !skewed.is_empty() {
        let some: Vec<Matrix> = skewed.iter().map(|&i| matrices[i]).collect();
        let (u, _, vh) = linalg::svd(&stack(some, &[skewed.len()], &[3, 3])?, true)?;
        let (_, u) = rows::<9>(&u, &[3, 3], "U")?;
        let (_, vh) = rows::<9>(&vh, &[3, 3], "Vh")?;
        for ((&i, u), vh) in skewed.iter().zip(&u).zip(&vh) {
            matrices[i] = matmul(u, vh);
        }
    }
    Ok(matrices.iter().map(quat_of_orthogonal).collect())
}

pub(super) fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|k| (0..3).map(|j| a[3 * (k / 3) + j] * b[3 * j + k % 3]).sum())
}

pub(super) fn times(m: &Matrix, v: Vector) -> Vector {
    std::array::from_fn(|i| dot([m[3 * i], m[3 * i + 1], m[3 * i + 2]], v))
}

pub(super) fn transpose(m: &Matrix) -> Matrix {
    std::array::from_fn(|k| m[3 * (k % 3) + k / 3])
}

pub(super) fn quat_of_rotvec(v: Vector) -> Quat {
    let angle = norm(v);
    let scale = if angle <= 1e-3 {
        let a2 = angle * angle;
        0.5 - a2 / 48.0 + a2 * a2 / 3840.0
    } else {
        (angle / 2.0).sin() / angle
    };
    [
        scale * v[0],
        scale * v[1],
        scale * v[2],
        (angle / 2.0).cos(),
    ]
}

/// The rotation vector, with an angle between 0 and pi.
pub(super) fn rotvec_of(q: Quat) -> Vector {
    let q = canonical(q);
    let angle = 2.0 * norm([q[0], q[1], q[2]]).atan2(q[3]);
    let scale = if angle <= 1e-3 {
        let a2 = angle * angle;
        2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0
    } else {
        angle / (angle / 2.0).sin()
    };
    [scale * q[0], scale * q[1], scale * q[2]]
}

fn magnitude(q: Quat) -> f64 {
    2.0 * norm([q[0], q[1], q[2]]).atan2(q[3].abs())
}

/// The eigenvector of the largest eigenvalue of the sum of `w q q'` over the quaternions.
fn average(quats: impl Iterator<Item = (Quat, f64)>) -> Result<Quat> {
    let mut k = [0.0; 16];
    let mut n = 0;
    for (q, w) in quats {
        for (i, k) in k.iter_mut().enumerate() {
            *k += w * q[i / 4] * q[i % 4];
        }
        n += 1;
    }
    let k = k.map(|x| x / f64::from(n.max(1)));
    let (_, v) = linalg::eigh(&Array::from_vec(k.to_vec(), &[4, 4])?)?;
    let (_, v) = rows::<4>(&v, &[4], "eigenvectors")?;
    Ok(std::array::from_fn(|i| v[i][3]))
}

/// Rotations in three dimensions: one, or an array of them of the shape [`Rotation::shape`].
#[derive(Debug, Clone, PartialEq)]
pub struct Rotation {
    pub(super) shape: Vec<usize>,
    pub(super) quats: Vec<Quat>,
}

/// What [`Rotation::reduce`] gives.
#[derive(Debug, Clone)]
pub struct Reduced {
    pub rotation: Rotation,
    /// For each rotation, the element of `left` that it was multiplied with.
    pub left: Option<Vec<i64>>,
    pub right: Option<Vec<i64>>,
}

impl Rotation {
    fn of(shape: Vec<usize>, quats: Vec<Quat>) -> Self {
        Rotation { shape, quats }
    }

    fn map(&self, f: impl Fn(Quat) -> Quat) -> Self {
        Self::of(
            self.shape.clone(),
            self.quats.iter().map(|&q| f(q)).collect(),
        )
    }

    /// An array of this shape followed by `tail`, with a row of `f` for every rotation.
    fn output<const K: usize>(
        &self,
        tail: &[usize],
        f: impl Fn(Quat) -> [f64; K],
    ) -> Result<Array> {
        stack(
            self.quats.iter().map(|&q| f(q)).collect(),
            &self.shape,
            tail,
        )
    }

    /// From quaternions of shape `(..., 4)`, `(x, y, z, w)` or `(w, x, y, z)`, normalized.
    pub fn from_quat(quat: &Array, scalar_first: bool) -> Result<Self> {
        let mut r = Self::from_unit_quat(quat, scalar_first)?;
        for q in &mut r.quats {
            *q = unit(*q).ok_or_else(|| value("Found zero norm quaternions in `quat`."))?;
        }
        Ok(r)
    }

    /// Like [`Rotation::from_quat`], but the quaternions are taken as they are.
    pub fn from_unit_quat(quat: &Array, scalar_first: bool) -> Result<Self> {
        let (shape, mut quats) = rows::<4>(quat, &[4], "Expected `quat` to have shape (..., 4)")?;
        if scalar_first {
            quats.iter_mut().for_each(|q| q.rotate_left(1));
        }
        Ok(Self::of(shape, quats))
    }

    /// From rotation matrices of shape `(..., 3, 3)`. Ones that are not orthogonal are replaced by
    /// the nearest that are, unless `assume_valid`.
    pub fn from_matrix(matrix: &Array, assume_valid: bool) -> Result<Self> {
        let expected = "Expected `matrix` to have shape (..., 3, 3)";
        let (shape, matrices) = rows::<9>(matrix, &[3, 3], expected)?;
        let quats = match assume_valid {
            true => matrices.iter().map(quat_of_orthogonal).collect(),
            false => quats_of_matrices(matrices)?,
        };
        Ok(Self::of(shape, quats))
    }

    /// From rotation vectors of shape `(..., 3)`: the axis times the angle.
    pub fn from_rotvec(rotvec: &Array, degrees: bool) -> Result<Self> {
        let expected = "Expected `rot_vec` to have shape (..., 3)";
        let (shape, v) = rows::<3>(rotvec, &[3], expected)?;
        let scale = if degrees { PI / 180.0 } else { 1.0 };
        let quats = v.into_iter().map(|v| quat_of_rotvec(v.map(|x| x * scale)));
        Ok(Self::of(shape, quats.collect()))
    }

    /// From modified Rodrigues parameters of shape `(..., 3)`: the axis times `tan(angle / 4)`.
    pub fn from_mrp(mrp: &Array) -> Result<Self> {
        let (shape, p) = rows::<3>(mrp, &[3], "Expected `mrp` to have shape (..., 3)")?;
        let quats = p.into_iter().map(|p| {
            let d = 1.0 + dot(p, p);
            [
                2.0 * p[0] / d,
                2.0 * p[1] / d,
                2.0 * p[2] / d,
                (2.0 - d) / d,
            ]
        });
        Ok(Self::of(shape, quats.collect()))
    }

    /// The rotations that do nothing.
    pub fn identity(shape: &[usize]) -> Self {
        Self::of(
            shape.to_vec(),
            vec![[0.0, 0.0, 0.0, 1.0]; shape.iter().product()],
        )
    }

    /// Uniformly distributed rotations.
    pub fn random(rng: &mut Generator, shape: &[usize]) -> Result<Self> {
        Self::from_quat(
            &rng.standard_normal(&[shape, &[4]].concat(), DType::F64)?,
            false,
        )
    }

    /// The elements of each of `rotations`, one after another. A single rotation counts as one.
    pub fn concatenate(rotations: &[Rotation]) -> Result<Self> {
        let rest = |r: &Rotation| r.shape.get(1..).unwrap_or(&[]).to_vec();
        let Some(first) = rotations.first() else {
            return Err(value("need at least one rotation to concatenate"));
        };
        if rotations.iter().any(|r| rest(r) != rest(first)) {
            return Err(value("the shapes of the rotations do not match"));
        }
        let n = rotations
            .iter()
            .map(|r| r.shape.first().copied().unwrap_or(1))
            .sum();
        let quats = rotations
            .iter()
            .flat_map(|r| r.quats.iter().copied())
            .collect();
        Ok(Self::of([vec![n], rest(first)].concat(), quats))
    }

    /// The rotation group of a regular polygon or polyhedron: `"I"`, `"O"`, `"T"`, `"Cn"` or `"Dn"`,
    /// about the axis `"x"`, `"y"` or `"z"`.
    pub fn create_group(group: &str, axis: &str) -> Result<Self> {
        let axis = match axis {
            "x" | "X" => 0,
            "y" | "Y" => 1,
            "z" | "Z" => 2,
            _ => return Err(value("`axis` must be one of x, y, z, X, Y, Z")),
        };
        let unknown = || value("`group` must be one of 'I', 'O', 'T', 'Dn', 'Cn'");
        let (symbol, order) = match group.split_at_checked(1) {
            Some((s @ ("I" | "O" | "T"), "")) => (s, 1),
            Some((s @ ("C" | "D"), n))
                if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) =>
            {
                (s, n.parse::<usize>().map_err(|_| unknown())?)
            }
            _ => return Err(unknown()),
        };
        if order < 1 {
            return Err(value("Group order must be positive"));
        }
        // An allocation that fails would abort the process.
        if order > 1 << 24 {
            return Err(value("Group order is too large"));
        }
        let quats = match symbol {
            "T" => tetrahedral(),
            "O" => octahedral(),
            "I" => icosahedral(),
            _ => {
                // The turns about the axis; `Dn` adds the half turns about axes across it.
                let step = TAU / order as f64;
                let mut vectors: Vec<Vector> = (0..order)
                    .map(|i| {
                        let mut v = [0.0; 3];
                        v[axis] = i as f64 * step;
                        v
                    })
                    .collect();
                if symbol == "D" {
                    let turns: Vec<Vector> = vectors
                        .iter()
                        .map(|&v| rotvec_of(quat_of_rotvec(v)))
                        .collect();
                    let across = (0..order).map(|i| {
                        let t = i as f64 * (PI / order as f64);
                        let mut v = [0.0; 3];
                        v[(axis + 1) % 3] = PI * t.cos();
                        v[(axis + 2) % 3] = PI * t.sin();
                        v
                    });
                    vectors = turns.into_iter().chain(across).collect();
                }
                vectors.into_iter().map(quat_of_rotvec).collect()
            }
        };
        Ok(Self::of(vec![quats.len()], quats))
    }

    /// The empty shape for a single rotation.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The quaternions `(x, y, z, w)` in row-major order.
    pub fn quats(&self) -> &[[f64; 4]] {
        &self.quats
    }

    /// Of shape `(..., 4)`. With `canonical`, the one of `q` and `-q` that has a positive `w`.
    pub fn as_quat(&self, canonical_sign: bool, scalar_first: bool) -> Result<Array> {
        self.output(&[4], |q| {
            let mut q = if canonical_sign { canonical(q) } else { q };
            if scalar_first {
                q.rotate_right(1);
            }
            q
        })
    }

    /// Of shape `(..., 3, 3)`.
    pub fn as_matrix(&self) -> Result<Array> {
        self.output(&[3, 3], matrix_of)
    }

    /// Of shape `(..., 3)`.
    pub fn as_rotvec(&self, degrees: bool) -> Result<Array> {
        let scale = if degrees { 180.0 / PI } else { 1.0 };
        self.output(&[3], |q| rotvec_of(q).map(|x| x * scale))
    }

    /// Of shape `(..., 3)`.
    pub fn as_mrp(&self) -> Result<Array> {
        self.output(&[3], |q| {
            let sign = if q[3] < 0.0 { -1.0 } else { 1.0 };
            let d = 1.0 + sign * q[3];
            [sign * q[0] / d, sign * q[1] / d, sign * q[2] / d]
        })
    }

    /// `self` after `other`, normalized. The shapes broadcast.
    pub fn compose(&self, other: &Rotation) -> Result<Rotation> {
        let (shape, pairs) = broadcast(&self.shape, &other.shape).ok_or_else(|| {
            value(format!(
                "Cannot broadcast {} rotations in first to {} rotations in second object.",
                tuple(&self.shape),
                tuple(&other.shape)
            ))
        })?;
        let quats = pairs.iter().map(|&(i, j)| {
            unit(mul(self.quats[i], other.quats[j]))
                .ok_or_else(|| value("Found zero norm quaternions in `quat`."))
        });
        Ok(Self::of(shape, quats.collect::<Result<_>>()?))
    }

    /// The rotations that undo these.
    pub fn inv(&self) -> Rotation {
        self.map(|[x, y, z, w]| [-x, -y, -z, w])
    }

    /// The rotations about the same axes by `n` times the angles.
    pub fn pow(&self, n: f64) -> Rotation {
        if n == 0.0 {
            Self::identity(&self.shape)
        } else if n == -1.0 {
            self.inv()
        } else if n == 1.0 {
            self.clone()
        } else {
            self.map(|q| quat_of_rotvec(rotvec_of(q).map(|x| n * x)))
        }
    }

    /// The angles in radians, between 0 and pi.
    pub fn magnitude(&self) -> Result<Array> {
        self.output::<1>(&[], |q| [magnitude(q)])
    }

    /// Whether the angle between two rotations is less than `atol` radians.
    pub fn approx_equal(&self, other: &Rotation, atol: f64) -> Result<Array> {
        let (shape, pairs) = broadcast(&self.shape, &other.shape).ok_or_else(|| {
            value(format!(
                "Expected broadcastable shapes in both rotations, got {} rotations in first and \
                 {} rotations in second object.",
                tuple(&self.shape),
                tuple(&other.shape)
            ))
        })?;
        let inverse = self.inv();
        let close = pairs
            .iter()
            .map(|&(i, j)| u8::from(magnitude(mul(other.quats[j], inverse.quats[i])) < atol));
        Array::from_vec(close.collect(), &shape)?.astype(DType::Bool)
    }

    /// The vectors of shape `(..., 3)` rotated, or rotated back with `inverse`. The leading shapes
    /// broadcast.
    pub fn apply(&self, vectors: &Array, inverse: bool) -> Result<Array> {
        let expected = "Expected input of shape (..., 3)";
        let (shape, v) = rows::<3>(vectors, &[3], expected)?;
        let (shape, pairs) = broadcast(&self.shape, &shape).ok_or_else(|| {
            value(format!(
                "Cannot broadcast {} rotations to {} vectors.",
                tuple(&self.shape),
                tuple(&shape)
            ))
        })?;
        let matrices: Vec<Matrix> = self
            .quats
            .iter()
            .map(|&q| {
                let m = matrix_of(q);
                if inverse { transpose(&m) } else { m }
            })
            .collect();
        let out = pairs.iter().map(|&(i, j)| times(&matrices[i], v[j]));
        stack(out.collect(), &shape, &[3])
    }

    /// The rotation that has the least sum of squared chordal distances to these, or to those along
    /// the axes `axis`, each with its weight. The weights broadcast to [`Rotation::shape`].
    pub fn mean(&self, weights: Option<&Array>, axis: Option<&[isize]>) -> Result<Rotation> {
        if self.shape.first() == Some(&0) {
            return Err(value("Mean of an empty rotation set is undefined."));
        }
        let (kept, groups) = groups(&self.shape, axis, "rotation")?;
        if axis.is_some_and(<[isize]>::is_empty) {
            return Ok(self.clone());
        }
        let weights = weights
            .map(|w| {
                let w = w.astype(DType::F64)?;
                let w = w.broadcast_to(&self.shape).map_err(|_| {
                    value(format!(
                        "Expected `weights` to be broadcastable to rotation shape, got shape {} \
                         for {} rotations.",
                        tuple(w.shape()),
                        tuple(&self.shape)
                    ))
                })?;
                let w = w.to_vec::<f64>().expect("cast to f64");
                match w.iter().any(|&w| w < 0.0) {
                    true => Err(value("`weights` must be non-negative.")),
                    false => Ok(w),
                }
            })
            .transpose()?;
        let weight = |i: usize| weights.as_ref().map_or(1.0, |w| w[i]);
        let quats = groups
            .iter()
            .map(|g| average(g.iter().map(|&i| (self.quats[i], weight(i)))))
            .collect::<Result<_>>()?;
        Ok(Self::of(kept, quats))
    }

    /// Each rotation `p` replaced by the `l p r` with the smallest angle, over the rotations `l` of
    /// `left` and `r` of `right`.
    pub fn reduce(&self, left: Option<&Rotation>, right: Option<&Rotation>) -> Result<Reduced> {
        if left.is_none() && right.is_none() {
            return Ok(Reduced {
                rotation: self.clone(),
                left: None,
                right: None,
            });
        }
        let identity = [[0.0, 0.0, 0.0, 1.0]];
        let ls: &[Quat] = left.map_or(&identity, |l| &l.quats);
        let rs: &[Quat] = right.map_or(&identity, |r| &r.quats);
        if ls.is_empty() || rs.is_empty() {
            return Err(value("`left` and `right` must not be empty."));
        }
        let (mut quats, mut li, mut ri) = (Vec::new(), Vec::new(), Vec::new());
        for &p in &self.quats {
            let (pv, ps) = ([p[0], p[1], p[2]], p[3]);
            let mut best = (f64::NEG_INFINITY, 0, 0);
            for (i, l) in ls.iter().enumerate() {
                let (lv, l_s) = ([l[0], l[1], l[2]], l[3]);
                for (k, r) in rs.iter().enumerate() {
                    let (rv, r_s) = ([r[0], r[1], r[2]], r[3]);
                    // The real part of l p r.
                    let w = (l_s * ps * r_s
                        - l_s * dot(pv, rv)
                        - ps * dot(lv, rv)
                        - r_s * dot(lv, pv)
                        - dot(cross(lv, pv), rv))
                    .abs();
                    if w > best.0 {
                        best = (w, i, k);
                    }
                }
            }
            quats.push(mul(ls[best.1], mul(p, rs[best.2])));
            li.push(best.1 as i64);
            ri.push(best.2 as i64);
        }
        Ok(Reduced {
            rotation: Self::of(self.shape.clone(), quats),
            left: left.map(|_| li),
            right: right.map(|_| ri),
        })
    }
}

fn normalized(quats: impl IntoIterator<Item = Quat>) -> Vec<Quat> {
    quats.into_iter().map(|q| unit(q).unwrap_or(q)).collect()
}

fn tetrahedral() -> Vec<Quat> {
    let c = 0.5;
    let identity = (0..4).map(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    let others = [
        [c, -c, -c, c],
        [c, -c, c, c],
        [c, c, -c, c],
        [c, c, c, c],
        [c, -c, -c, -c],
        [c, -c, c, -c],
        [c, c, -c, -c],
        [c, c, c, -c],
    ];
    normalized(identity.chain(others))
}

fn octahedral() -> Vec<Quat> {
    let c = SQRT_2 / 2.0;
    let others = [
        [c, 0.0, 0.0, c],
        [0.0, c, 0.0, c],
        [0.0, 0.0, c, c],
        [0.0, 0.0, -c, c],
        [0.0, -c, 0.0, c],
        [-c, 0.0, 0.0, c],
        [0.0, c, c, 0.0],
        [0.0, -c, c, 0.0],
        [c, 0.0, c, 0.0],
        [-c, 0.0, c, 0.0],
        [c, c, 0.0, 0.0],
        [-c, c, 0.0, 0.0],
    ];
    normalized(tetrahedral().into_iter().chain(others))
}

fn icosahedral() -> Vec<Quat> {
    let phi = (1.0 + 5f64.sqrt()) / 2.0;
    let (a, b, c) = (0.5, 0.5 / phi, phi / 2.0);
    #[rustfmt::skip]
    let others = [
        [a, b, c, 0.0], [a, b, -c, 0.0], [a, c, 0.0, b], [a, c, 0.0, -b],
        [a, -b, c, 0.0], [a, -b, -c, 0.0], [a, -c, 0.0, b], [a, -c, 0.0, -b],
        [a, 0.0, b, c], [a, 0.0, b, -c], [a, 0.0, -b, c], [a, 0.0, -b, -c],
        [b, a, 0.0, c], [b, a, 0.0, -c], [b, c, a, 0.0], [b, c, -a, 0.0],
        [b, -a, 0.0, c], [b, -a, 0.0, -c], [b, -c, a, 0.0], [b, -c, -a, 0.0],
        [b, 0.0, c, a], [b, 0.0, c, -a], [b, 0.0, -c, a], [b, 0.0, -c, -a],
        [c, a, b, 0.0], [c, a, -b, 0.0], [c, b, 0.0, a], [c, b, 0.0, -a],
        [c, -a, b, 0.0], [c, -a, -b, 0.0], [c, -b, 0.0, a], [c, -b, 0.0, -a],
        [c, 0.0, a, b], [c, 0.0, a, -b], [c, 0.0, -a, b], [c, 0.0, -a, -b],
        [0.0, a, c, b], [0.0, a, c, -b], [0.0, a, -c, b], [0.0, a, -c, -b],
        [0.0, b, a, c], [0.0, b, a, -c], [0.0, b, -a, c], [0.0, b, -a, -c],
        [0.0, c, b, a], [0.0, c, b, -a], [0.0, c, -b, a], [0.0, c, -b, -a],
    ];
    normalized(tetrahedral().into_iter().chain(others))
}
