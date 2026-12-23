//! Distance transforms, after `ni_morphology.c` of SciPy: the distance of each nonzero element
//! from the nearest zero, and where that zero is.
//!
//! All give the distances and, as an array of `int32` of shape `(ndim, *shape)`, the indices of
//! the nearest zero.

use numers::{Array, Result};

use super::{Neighbors, invalid, load_bool, step, strides};

/// How the distance between two elements is measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// The length of the straight line.
    Euclidean,
    /// The sum of the steps along the axes.
    Taxicab,
    /// The longest of the steps along the axes.
    Chessboard,
}

/// The coordinates of each element of `places`, one axis after the other.
fn coordinates(places: &[usize], shape: &[usize]) -> Result<Array> {
    let apart = strides(shape);
    let mut out = Vec::with_capacity(shape.len() * places.len());
    for (&a, &n) in apart.iter().zip(shape) {
        out.extend(places.iter().map(|&i| (i / a % n) as i32));
    }
    let mut full = vec![shape.len()];
    full.extend_from_slice(shape);
    Array::from_vec(out, &full)
}

fn check_sampling(sampling: Option<&[f64]>, ndim: usize) -> Result<()> {
    if sampling.is_some_and(|s| s.len() != ndim) {
        return Err(invalid(
            "sequence argument must have length equal to input rank",
        ));
    }
    Ok(())
}

/// By comparing each element with all the zeros that touch nonzero elements. The distances are
/// `float64` for the Euclidean metric and `uint32` for the others; `sampling`, the spacing of
/// the elements along each axis, counts for the Euclidean one only.
pub fn distance_transform_bf(
    input: &Array,
    metric: Metric,
    sampling: Option<&[f64]>,
) -> Result<(Array, Array)> {
    let shape = input.shape();
    let ndim = shape.len();
    check_sampling(sampling, ndim)?;
    let on = load_bool(input)?;
    let size = vec![3; ndim];
    let near = Neighbors::new(
        shape,
        &size,
        &vec![true; 3usize.pow(ndim as u32)],
        &vec![0; ndim],
    )?;
    let mut set = vec![false; near.len];
    for (&p, &x) in near.at.iter().zip(&on) {
        set[p] = x;
    }
    let apart = strides(shape);
    let at = |i: usize| {
        apart
            .iter()
            .zip(shape)
            .map(move |(&a, &n)| (i / a % n) as isize)
    };
    // The zeros next to a nonzero element, last first as SciPy lists them.
    let border: Vec<(usize, Vec<isize>)> = (0..on.len())
        .rev()
        .filter(|&i| !on[i] && near.offsets.iter().any(|&o| set[near.of(near.at[i], o)]))
        .map(|i| (i, at(i).collect()))
        .collect();

    let mut nearest = 0;
    let mut places = Vec::with_capacity(on.len());
    let mut squared = Vec::new();
    let mut steps = Vec::new();
    for (i, &x) in on.iter().enumerate() {
        if !x {
            places.push(i);
            squared.push(0.0);
            steps.push(0u32);
            continue;
        }
        let here: Vec<isize> = at(i).collect();
        if metric == Metric::Euclidean {
            let mut best = f64::MAX;
            for (j, there) in &border {
                let mut d = 0.0;
                for k in 0..ndim {
                    let mut t = (here[k] - there[k]) as f64;
                    if let Some(s) = sampling {
                        t *= s[k];
                    }
                    d += t * t;
                }
                if d < best {
                    best = d;
                    nearest = *j;
                }
            }
            squared.push(best);
        } else {
            let mut best = u32::MAX;
            for (j, there) in &border {
                let apart = here.iter().zip(there).map(|(a, b)| a.abs_diff(*b) as u32);
                let d = if metric == Metric::Taxicab {
                    apart.sum()
                } else {
                    apart.max().unwrap_or(0)
                };
                if d < best {
                    best = d;
                    nearest = *j;
                }
            }
            steps.push(best);
        }
        places.push(nearest);
    }
    let distances = if metric == Metric::Euclidean {
        let d = squared.into_iter().map(f64::sqrt).collect::<Vec<_>>();
        Array::from_vec(d, shape)?
    } else {
        Array::from_vec(steps, shape)?
    };
    Ok((distances, coordinates(&places, shape)?))
}

/// The chamfer transform: two passes, over the neighbours before each element of the
/// `structure`, of side 3, and then over those after it. The distances are `int32`, and -1 where
/// no zero is reached.
pub fn distance_transform_cdt(input: &Array, structure: &Array) -> Result<(Array, Array)> {
    let shape = input.shape();
    if structure.ndim() != shape.len() || structure.shape().iter().any(|&n| n != 3) {
        return Err(invalid("metric sizes must be equal to 3"));
    }
    let mut chosen = load_bool(structure)?;
    let half = chosen.len() / 2;
    chosen[half..].fill(false);
    let near = Neighbors::new(shape, structure.shape(), &chosen, &vec![0; shape.len()])?;
    let mut distances: Vec<i32> = load_bool(input)?
        .into_iter()
        .map(|x| -i32::from(x))
        .collect();
    let mut places: Vec<usize> = (0..distances.len()).collect();
    for _ in 0..2 {
        let mut far = vec![-1; near.len];
        let mut found = vec![0; near.len];
        for (i, &p) in near.at.iter().enumerate() {
            far[p] = distances[i];
            found[p] = places[i];
        }
        for (i, &p) in near.at.iter().enumerate() {
            if far[p] == 0 {
                continue;
            }
            let mut best = far[p];
            let mut from = p;
            for &o in &near.offsets {
                let q = near.of(p, o);
                let t = far[q];
                if t >= 0 && (best < 0 || t + 1 < best) {
                    best = t + 1;
                    from = q;
                }
            }
            far[p] = best;
            found[p] = found[from];
            distances[i] = best;
            places[i] = found[p];
        }
        // The second pass is the first over the array turned around.
        distances.reverse();
        places.reverse();
    }
    let distances = Array::from_vec(distances, shape)?;
    Ok((distances, coordinates(&places, shape)?))
}

/// One dimension of the feature transform: replaces the nearest zero of each element of a line
/// along `axis` by the nearest one among those of the whole line.
fn voronoi(
    features: &mut [Vec<i32>],
    line: &[usize],
    here: &[usize],
    axis: usize,
    sampling: Option<&[f64]>,
) {
    let scale = |k: usize| sampling.map_or(1.0, |s| s[k]);
    let ndim = here.len();
    let candidates: Vec<&Vec<i32>> = line.iter().map(|&i| &features[i]).collect();
    // The squared distance of a feature from the line.
    let off = |f: &[i32]| {
        let mut sum = 0.0;
        for k in (0..ndim).filter(|&k| k != axis) {
            let t = (f64::from(f[k]) - here[k] as f64) * scale(k);
            sum += t * t;
        }
        sum
    };
    // The features whose cells cross the line, in their order along it.
    let mut kept: Vec<Vec<i32>> = Vec::new();
    for f in candidates {
        if f[0] < 0 {
            continue;
        }
        let along = f64::from(f[axis]);
        let away = off(f);
        while kept.len() >= 2 {
            let (v, u) = (&kept[kept.len() - 1], &kept[kept.len() - 2]);
            let a = (f64::from(v[axis]) - f64::from(u[axis])) * scale(axis);
            let b = (along - f64::from(v[axis])) * scale(axis);
            let c = a + b;
            if c * off(v) - b * off(u) - a * away - a * b * c <= 0.0 {
                break;
            }
            kept.pop();
        }
        kept.push(f.clone());
    }
    if kept.is_empty() {
        return;
    }
    let mut l = 0;
    for (i, &p) in line.iter().enumerate() {
        let distance = |f: &[i32]| {
            let mut sum = 0.0;
            for k in 0..ndim {
                let at = if k == axis { i } else { here[k] };
                let t = (f64::from(f[k]) - at as f64) * scale(k);
                sum += t * t;
            }
            sum
        };
        let mut best = distance(&kept[l]);
        while l + 1 < kept.len() {
            let next = distance(&kept[l + 1]);
            if best <= next {
                break;
            }
            best = next;
            l += 1;
        }
        features[p].clone_from(&kept[l]);
    }
}

/// The exact Euclidean transform, in time linear in the number of elements, after C. R. Maurer,
/// R. Qi and V. Raghavan, IEEE Trans. PAMI 25, 265-270 (2003). The distances are `float64`;
/// `sampling` is the spacing of the elements along each axis.
pub fn distance_transform_edt(input: &Array, sampling: Option<&[f64]>) -> Result<(Array, Array)> {
    let shape = input.shape();
    let ndim = shape.len();
    check_sampling(sampling, ndim)?;
    if ndim == 0 {
        return Err(invalid("input rank must be > 0"));
    }
    let on = load_bool(input)?;
    let apart = strides(shape);
    let mut index = vec![0usize; ndim];
    let mut features: Vec<Vec<i32>> = on
        .iter()
        .map(|&x| {
            let mut f: Vec<i32> = vec![0; ndim];
            if x {
                f[0] = -1;
            } else {
                for (f, &i) in f.iter_mut().zip(&index) {
                    *f = i as i32;
                }
            }
            step(&mut index, shape);
            f
        })
        .collect();
    let mut line = Vec::new();
    for axis in 0..ndim {
        let (n, stride) = (shape[axis], apart[axis]);
        if on.is_empty() {
            break;
        }
        for block in (0..on.len()).step_by(n * stride) {
            for start in block..block + stride {
                line.clear();
                line.extend((0..n).map(|i| start + i * stride));
                let here: Vec<usize> = apart
                    .iter()
                    .zip(shape)
                    .map(|(&a, &n)| start / a % n)
                    .collect();
                voronoi(&mut features, &line, &here, axis, sampling);
            }
        }
    }

    let mut indices = Vec::with_capacity(ndim * on.len());
    for k in 0..ndim {
        indices.extend(features.iter().map(|f| f[k]));
    }
    let distances = features.iter().enumerate().map(|(i, f)| {
        let mut sum = 0.0;
        for k in 0..ndim {
            let mut t = f64::from(f[k] - (i / apart[k] % shape[k]) as i32);
            if let Some(s) = sampling {
                t *= s[k];
            }
            sum += t * t;
        }
        sum.sqrt()
    });
    let distances = Array::from_vec(distances.collect::<Vec<_>>(), shape)?;
    let mut full = vec![ndim];
    full.extend_from_slice(shape);
    Ok((distances, Array::from_vec(indices, &full)?))
}
