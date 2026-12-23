//! Binary morphology, after `ni_morphology.c` of SciPy. The grey operations are the filters
//! [`minimum_filter`](super::minimum_filter) and [`maximum_filter`](super::maximum_filter).

use numers::{Array, DType, Result};

use super::{cast, invalid, load_bool, step, strides};

/// The neighbours of the elements of an array, found by adding numbers to places in a larger
/// array, which continues it on all sides as far as they reach.
pub(crate) struct Neighbors {
    /// What to add to a place for each chosen element of the structure, in row-major order.
    pub offsets: Vec<isize>,
    /// The place of each element of the array, in row-major order.
    pub at: Vec<usize>,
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
        let mut index = vec![0; ndim];
        let at = (0..shape.iter().product())
            .map(|_| {
                let place = index.iter().zip(&before).zip(&apart);
                let place = place.map(|((&i, &b), &a)| (i + b) * a).sum();
                step(&mut index, shape);
                place
            })
            .collect();
        Ok(Neighbors {
            offsets,
            at,
            len: outer.iter().product(),
        })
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
    let mask = how.mask.map(load_bool).transpose()?;
    let near = Neighbors::new(shape, size, chosen, origins)?;
    let free = |i: usize| mask.as_ref().is_none_or(|m| m[i]);

    let mut now = vec![how.border_value != invert; near.len];
    for (&p, x) in near.at.iter().zip(load_bool(input)?) {
        now[p] = x != invert;
    }
    let center = near.offsets.contains(&0);
    // One pass over everything: the next values, and the elements that changed.
    let pass = |now: &[bool]| {
        let mut next = now.to_vec();
        let mut changed = Vec::new();
        for (i, &p) in near.at.iter().enumerate() {
            if !free(i) || (center && !now[p]) {
                continue;
            }
            let x = near.offsets.iter().all(|&o| now[near.of(p, o)]);
            if x != now[p] {
                next[p] = x;
                changed.push(i);
            }
        }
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
        let mut index = vec![usize::MAX; near.len];
        for (i, &p) in near.at.iter().enumerate() {
            index[p] = i;
        }
        while !changed.is_empty() && more(done, &changed) {
            let mut following = Vec::new();
            for &i in &changed {
                for &o in &near.offsets {
                    let q = near.of(near.at[i], -o);
                    if let Some(&j) = index.get(q)
                        && j != usize::MAX
                        && now[q]
                        && free(j)
                    {
                        now[q] = false;
                        following.push(j);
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
    let out = near
        .at
        .iter()
        .map(|&p| f64::from(u8::from(now[p] != invert)));
    cast(out.collect(), shape, output)
}
