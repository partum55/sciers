//! The rotation that best turns one set of vectors into another.

use std::f64::consts::PI;

use numers::{Array, Result};

use super::rotation::{
    Quat, Vector, cross, det, dot, matmul, matrix_of, mul, norm, quat_of_orthogonal,
    quat_of_rotvec, times, transpose,
};
use super::{Rotation, rows, tuple, value};
use crate::field::load;
use crate::linalg;

/// What [`Rotation::align_vectors`] gives.
#[derive(Debug, Clone)]
pub struct Alignment {
    /// The rotation that takes `b` closest to `a`.
    pub rotation: Rotation,
    /// The root of the weighted sum of the squared distances that are left.
    pub rssd: f64,
    /// The 3 by 3 covariance of the error of the rotation, if asked for.
    pub sensitivity: Option<Array>,
    /// The vectors do not fix the rotation, or hardly.
    pub poorly_defined: bool,
}

fn vectors(a: &Array, name: &str) -> Result<Vec<Vector>> {
    let shape = a.shape();
    if shape.last().copied() != Some(3) {
        return Err(value(format!(
            "Expected input `{name}` to have shape (3,) or (N, 3), got {}",
            tuple(shape)
        )));
    }
    Ok(load::<f64>(a, shape)?.as_chunks::<3>().0.to_vec())
}

impl Rotation {
    /// The rotation that minimizes the weighted sum of `|a - R b|^2` over two sets of vectors of
    /// shape `(N, 3)` or `(3,)` (the Kabsch algorithm). One weight may be infinite: its pair is
    /// aligned exactly, and the others as well as that allows.
    pub fn align_vectors(
        a: &Array,
        b: &Array,
        weights: Option<&Array>,
        return_sensitivity: bool,
    ) -> Result<Alignment> {
        let (va, vb) = (vectors(a, "a")?, vectors(b, "b")?);
        let at_least_2d = |s: &[usize]| match s.len() {
            1 => vec![1, s[0]],
            _ => s.to_vec(),
        };
        let shape = at_least_2d(a.shape());
        if shape != at_least_2d(b.shape()) {
            return Err(value(format!(
                "Expected inputs `a` and `b` to have same shapes, got {} and {} respectively.",
                tuple(a.shape()),
                tuple(b.shape())
            )));
        }
        if shape.len() > 2 {
            return Err(value(format!(
                "Expected inputs `a` and `b` to have shape (3,) or (N, 3), got {} and {} \
                 respectively.",
                tuple(a.shape()),
                tuple(b.shape())
            )));
        }
        let n = va.len();
        let weights = match weights {
            None => vec![1.0; n],
            Some(w) => {
                if w.ndim() != 1 {
                    return Err(value(format!(
                        "Expected `weights` to be 1 dimensional, got shape {}.",
                        tuple(w.shape())
                    )));
                }
                if n > 1 && w.len() != n {
                    return Err(value(format!(
                        "Expected `weights` to have number of values equal to number of input \
                         vectors, got {} values and {n} vectors.",
                        w.len()
                    )));
                }
                let w = load::<f64>(w, w.shape())?;
                if w.iter().any(|&w| w < 0.0) {
                    return Err(value("`weights` may not contain negative values"));
                }
                w
            }
        };
        // A single pair is a primary one: any turn about it is as good.
        let infinite: Vec<usize> = match n {
            1 => vec![0],
            _ => (0..n).filter(|&i| weights[i] == f64::INFINITY).collect(),
        };
        match infinite[..] {
            [] => kabsch(&va, &vb, &weights, return_sensitivity),
            [_] if return_sensitivity => Err(value(
                "Cannot return sensitivity matrix with an infinite weight or one vector pair",
            )),
            [primary] => align_primary(&va, &vb, weights, primary),
            _ => Err(value("Only one infinite weight is allowed")),
        }
    }
}

fn single(q: Quat) -> Rotation {
    Rotation {
        shape: Vec::new(),
        quats: vec![q],
    }
}

fn kabsch(a: &[Vector], b: &[Vector], w: &[f64], return_sensitivity: bool) -> Result<Alignment> {
    let mut cov = [0.0; 9];
    let mut squares = 0.0;
    for ((a, b), &w) in a.iter().zip(b).zip(w) {
        for (k, x) in cov.iter_mut().enumerate() {
            *x += w * a[k / 3] * b[k % 3];
        }
        squares += w * (dot(*a, *a) + dot(*b, *b));
    }
    let (u, s, vh) = linalg::svd(&Array::from_vec(cov.to_vec(), &[3, 3])?, true)?;
    let (_, u) = rows::<9>(&u, &[3, 3], "U")?;
    let (_, vh) = rows::<9>(&vh, &[3, 3], "Vh")?;
    let (mut u, vh) = (u[0], vh[0]);
    let mut s = load::<f64>(&s, s.shape())?;
    // A reflection: take the rotation that loses the least, the one of the smallest singular value.
    if det(&matmul(&u, &vh)) < 0.0 {
        s[2] = -s[2];
        for i in [2, 5, 8] {
            u[i] = -u[i];
        }
    }
    let total: f64 = s.iter().sum();
    let sensitivity = return_sensitivity
        .then(|| {
            let zeta = (s[0] + s[1]) * (s[1] + s[2]) * (s[2] + s[0]);
            let kappa = s[0] * s[1] + s[1] * s[2] + s[2] * s[0];
            let mean = w.iter().sum::<f64>() / w.len() as f64;
            let outer = matmul(&cov, &transpose(&cov));
            let m = (0..9).map(|k| {
                let diagonal = if k % 4 == 0 { kappa } else { 0.0 };
                mean / zeta * (diagonal + outer[k])
            });
            Array::from_vec(m.collect(), &[3, 3])
        })
        .transpose()?;
    Ok(Alignment {
        rotation: single(quat_of_orthogonal(&matmul(&u, &vh))),
        rssd: (squares - 2.0 * total).max(0.0).sqrt(),
        sensitivity,
        poorly_defined: s[1] + s[2] < 1e-16 * s[0],
    })
}

fn align_primary(a: &[Vector], b: &[Vector], mut w: Vec<f64>, primary: usize) -> Result<Alignment> {
    let (la, lb) = (norm(a[primary]), norm(b[primary]));
    if la == 0.0 || lb == 0.0 {
        return Err(value("Cannot align zero length primary vectors"));
    }
    let (pa, pb) = (a[primary].map(|x| x / la), b[primary].map(|x| x / lb));
    // The smallest turn that takes the primary vector of `b` to that of `a`.
    let mut axis = cross(pb, pa);
    let mut theta = norm(axis).atan2(dot(pa, pb));
    let tolerance = 1e-3;
    let mut flip = [0.0, 0.0, 0.0, 1.0];
    // Near pi, `theta / sin(theta)` diverges: flip by pi, then turn back by the rest.
    if PI - theta < tolerance {
        let r = if norm(axis) == 0.0 {
            // Antiparallel vectors: any orthogonal axis.
            let i = (1..3).fold(0, |m, i| if pa[i].abs() < pa[m].abs() { i } else { m });
            let mut r = [0.0; 3];
            r[(i + 2) % 3] = pa[(i + 1) % 3];
            r[(i + 1) % 3] = -pa[(i + 2) % 3];
            r
        } else {
            axis
        };
        let scale = PI / norm(r);
        flip = quat_of_rotvec(r.map(|x| x * scale));
        theta = PI - theta;
        axis = axis.map(|x| -x);
    }
    let scale = if theta.abs() < tolerance {
        let t2 = theta * theta;
        1.0 + t2 / 6.0 + t2 * t2 * 7.0 / 360.0
    } else {
        theta / theta.sin()
    };
    let mut q = mul(quat_of_rotvec(axis.map(|x| x * scale)), flip);
    if a.len() > 1 {
        // Turn about the primary vector so that the others come as close as they can.
        let m = matrix_of(q);
        let (mut sin, mut cos) = (0.0, 0.0);
        for i in (0..a.len()).filter(|&i| i != primary) {
            let c = times(&m, b[i]);
            sin += w[i] * dot(cross(c, a[i]), pa);
            cos += w[i] * (dot(c, a[i]) - dot(c, pa) * dot(a[i], pa));
        }
        let phi = sin.atan2(cos);
        q = mul(quat_of_rotvec(pa.map(|x| x * phi)), q);
    }
    // The primary pair counts as exact, unless it is the only one and has a finite weight.
    if a.len() > 1 || w[primary] == f64::INFINITY {
        w[primary] = 0.0;
    }
    let m = matrix_of(q);
    let rssd = a
        .iter()
        .zip(b)
        .zip(&w)
        .map(|((a, b), &w)| {
            let est = times(&m, *b);
            let d = [a[0] - est[0], a[1] - est[1], a[2] - est[2]];
            w * dot(d, d)
        })
        .sum::<f64>()
        .sqrt();
    Ok(Alignment {
        rotation: single(q),
        rssd,
        sensitivity: None,
        poorly_defined: false,
    })
}
