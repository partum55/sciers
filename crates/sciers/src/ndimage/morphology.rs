//! Binary morphology, after `ni_morphology.c` of SciPy. The grey operations are the filters
//! [`minimum_filter`](super::minimum_filter) and [`maximum_filter`](super::maximum_filter).

use numers::{Array, DType, RawBool, Result};

use crate::par::simd;

use super::{cast, invalid, load_bool, step, strides};

/// The neighbours of the elements of an array, found by adding numbers to places in a larger
/// array, which continues it on all sides as far as they reach.
pub(crate) struct Neighbors {
    /// What to add to a place for each chosen element of the structure, in row-major order.
    pub offsets: Vec<isize>,
    /// The place of the first element of each row, a line along the last axis.
    pub rows: Vec<usize>,
    /// The length of the rows.
    pub width: usize,
    /// The size of the larger array.
    pub len: usize,
}

impl Neighbors {
    /// Element `k` of a structure of shape `size` is the neighbour at
    /// `k - size / 2 - origins`.
    pub(crate) fn new(
        shape: &[usize],
        size: &[usize],
        chosen: &[bool],
        origins: &[isize],
    ) -> Result<Neighbors> {
        let ndim = shape.len();
        if size.len() != ndim || origins.len() != ndim {
            return Err(invalid(
                "structure and input must have the same dimensionality",
            ));
        }
        let mut steps_from = Vec::new();
        let mut index = vec![0; ndim];
        for &on in chosen {
            if on {
                let from = index.iter().zip(size).zip(origins);
                let shift: Vec<isize> = from
                    .map(|((&k, &n), &o)| k as isize - (n / 2) as isize - o)
                    .collect();
                steps_from.push(shift);
            }
            step(&mut index, size);
        }
        let reach = |d: usize, sign: isize| {
            steps_from.iter().map(|s| sign * s[d]).fold(0, isize::max) as usize
        };
        let before: Vec<usize> = (0..ndim).map(|d| reach(d, -1)).collect();
        let outer: Vec<usize> = (0..ndim)
            .map(|d| shape[d] + before[d] + reach(d, 1))
            .collect();
        let apart = strides(&outer);
        let offsets = steps_from
            .iter()
            .map(|s| s.iter().zip(&apart).map(|(&s, &a)| s * a as isize).sum())
            .collect();
        let (&width, across) = shape.split_last().unwrap_or((&1, &[]));
        let mut index = vec![0; across.len()];
        let inset = before.last().copied().unwrap_or(0);
        let rows = (0..across.iter().product())
            .map(|_| {
                let place = index.iter().zip(&before).zip(&apart);
                let place: usize = place.map(|((&i, &b), &a)| (i + b) * a).sum();
                step(&mut index, across);
                place + inset
            })
            .collect();
        Ok(Neighbors {
            offsets,
            rows,
            width,
            len: outer.iter().product(),
        })
    }

    /// The place of each element, in row-major order.
    pub(crate) fn places(&self) -> impl DoubleEndedIterator<Item = usize> {
        self.rows.iter().flat_map(|&r| r..r + self.width)
    }

    /// The larger array with these elements, and `beyond` around them.
    pub(crate) fn pad<T: Copy>(&self, x: &[T], beyond: T) -> Vec<T> {
        let mut out = vec![beyond; self.len];
        for (i, &r) in self.rows.iter().enumerate() {
            out[r..][..self.width].copy_from_slice(&x[i * self.width..][..self.width]);
        }
        out
    }

    /// The elements of the larger array that are not around it, each through `f`.
    pub(crate) fn crop<T: Copy, U>(&self, x: &[T], f: impl Fn(T) -> U) -> Vec<U> {
        let mut out = Vec::with_capacity(self.rows.len() * self.width);
        for &r in &self.rows {
            out.extend(x[r..][..self.width].iter().map(|&x| f(x)));
        }
        out
    }

    pub(crate) fn of(&self, place: usize, offset: isize) -> usize {
        place.wrapping_add_signed(offset)
    }
}

/// The elements within `connectivity` steps of the centre of a cube of side 3 and `rank`
/// dimensions.
pub fn generate_binary_structure(rank: usize, connectivity: usize) -> Result<Array> {
    let connectivity = connectivity.max(1);
    let shape = vec![3; rank];
    let mut index = vec![0; rank];
    let bytes: Vec<u8> = (0..3usize.pow(rank as u32))
        .map(|_| {
            let distance: usize = index.iter().map(|&i: &usize| i.abs_diff(1)).sum();
            step(&mut index, &shape);
            u8::from(distance <= connectivity)
        })
        .collect();
    Array::from_vec(bytes, &shape)?.astype(DType::Bool)
}

/// How [`binary_erosion`] and [`binary_dilation`] go about their work.
#[derive(Clone, Copy)]
pub struct Morphology<'a> {
    /// The structuring element, of as many dimensions as the input.
    pub structure: &'a Array,
    /// Only the elements where this is true change.
    pub mask: Option<&'a Array>,
    /// How often to repeat; below 1, until nothing changes.
    pub iterations: isize,
    /// The value beyond the edges.
    pub border_value: bool,
    /// The shift of the structure along each axis.
    pub origins: &'a [isize],
}

/// Keeps the elements that are true wherever the structure reaches from them.
pub fn binary_erosion(input: &Array, how: Morphology<'_>, output: DType) -> Result<Array> {
    let chosen = load_bool(how.structure)?;
    erode(input, how, &chosen, how.origins, false, output)
}

/// Sets the elements that the structure reaches from a true one.
pub fn binary_dilation(input: &Array, how: Morphology<'_>, output: DType) -> Result<Array> {
    let mut chosen = load_bool(how.structure)?;
    chosen.reverse();
    let origins: Vec<isize> = how
        .origins
        .iter()
        .zip(how.structure.shape())
        .map(|(&o, &n)| -o - isize::from(n % 2 == 0))
        .collect();
    erode(input, how, &chosen, &origins, true, output)
}

/// Erosion of the input, or of its complement to get the complement of the dilation.
fn erode(
    input: &Array,
    how: Morphology<'_>,
    chosen: &[bool],
    origins: &[isize],
    invert: bool,
    output: DType,
) -> Result<Array> {
    let shape = input.shape();
    let size = how.structure.shape();
    if how.structure.is_empty() {
        return Err(invalid("structure must not be empty"));
    }
    if how.mask.is_some_and(|m| m.shape() != shape) {
        return Err(invalid("mask and input must have equal sizes"));
    }
    let near = Neighbors::new(shape, size, chosen, origins)?;
    let free = match how.mask {
        Some(mask) => load_bool(mask)?,
        None => vec![true; input.len()],
    };
    let free = near.pad(&free, false);

    let mut now = near.pad(&load_bool(input)?, how.border_value);
    if invert {
        now.iter_mut().for_each(|x| *x = !*x);
    }
    let center = near.offsets.contains(&0);
    // One pass over everything: the next values, and the places of the elements that changed.
    let pass = |now: &[bool]| {
        let mut next = now.to_vec();
        simd(|| {
            for &r in &near.rows {
                let place = r..r + near.width;
                let next = &mut next[place.clone()];
                if !center {
                    next.fill(true);
                }
                for &o in &near.offsets {
                    for (x, &y) in next.iter_mut().zip(&now[near.of(r, o)..][..near.width]) {
                        *x &= y;
                    }
                }
                for ((x, &old), &free) in next.iter_mut().zip(&now[place.clone()]).zip(&free[place])
                {
                    *x = (*x & free) | (old & !free);
                }
            }
        });
        let changed: Vec<usize> = match how.iterations {
            1 => Vec::new(),
            _ => near.places().filter(|&p| next[p] != now[p]).collect(),
        };
        (next, changed)
    };

    let (next, mut changed) = pass(&now);
    now = next;
    let mut done = 1;
    let more = |done: isize, changed: &[usize]| {
        if how.iterations < 1 {
            !changed.is_empty()
        } else {
            done < how.iterations
        }
    };
    if center && how.iterations != 1 {
        // Elements only go from true to false, and only next to one that just did.
        while !changed.is_empty() && more(done, &changed) {
            let mut following = Vec::new();
            for &p in &changed {
                for &o in &near.offsets {
                    let q = near.of(p, -o);
                    if now.get(q) == Some(&true) && free[q] {
                        now[q] = false;
                        following.push(q);
                    }
                }
            }
            changed = following;
            done += 1;
        }
    } else {
        while more(done, &changed) {
            (now, changed) = pass(&now);
            done += 1;
        }
    }
    if output == DType::Bool {
        let out = near.crop(&now, |x| RawBool(u8::from(x != invert)));
        return Array::from_vec(out, shape);
    }
    let out = near.crop(&now, |x| f64::from(u8::from(x != invert)));
    cast(out, shape, output)
}
