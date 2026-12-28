//! Connected regions and measurements of labelled ones, after `ni_measure.c`, `_ni_label.pyx`
//! and `_measurements.py` of SciPy.
//!
//! Positions are places in the array taken in row-major order.

use numers::{Array, DType, Error, Result};

use crate::field::lend;
use crate::par::simd;

use super::{Neighbors, invalid, load_bool, step, strides};

/// Numbers the connected regions of the nonzero elements from 1, in the order of their first
/// elements, and leaves 0 elsewhere. Two elements are connected where the `structure`, of side 3
/// and symmetric, says so. Gives the numbers, as `int32` if they fit, and how many there are.
pub fn label(input: &Array, structure: &Array) -> Result<(Array, usize)> {
    let shape = input.shape();
    let mut chosen = load_bool(structure)?;
    if structure.ndim() != shape.len() {
        return Err(invalid("structure and input must have equal rank"));
    }
    if structure.shape().iter().any(|&n| n != 3) {
        return Err(invalid("structure dimensions must be equal to 3"));
    }
    if chosen.iter().zip(chosen.iter().rev()).any(|(a, b)| a != b) {
        return Err(Error::Runtime(
            "Structuring element is not symmetric".into(),
        ));
    }
    let centre = chosen.len() / 2;
    chosen[centre] = false;
    let near = Neighbors::new(shape, structure.shape(), &chosen, &vec![0; shape.len()])?;
    let on = near.pad(&load_bool(input)?, false);
    // Each element takes the least number of the neighbours before it, or a new one, and
    // `root` leads from each number to the least one that it turned out to be joined with.
    let before: Vec<isize> = near.offsets.iter().copied().filter(|&o| o < 0).collect();
    let mut numbers = vec![0usize; near.len];
    let mut root = vec![0usize];
    for p in near.places().filter(|&p| on[p]) {
        let mut least = 0;
        for &o in &before {
            let mut n = numbers[near.of(p, o)];
            if n == 0 || n == least {
                continue;
            }
            while root[n] != n {
                root[n] = root[root[n]];
                n = root[n];
            }
            if least != 0 && n != least {
                root[n.max(least)] = n.min(least);
                n = n.min(least);
            }
            least = n;
        }
        if least == 0 {
            least = root.len();
            root.push(least);
        }
        numbers[p] = least;
    }
    // The least number of a region is that of its first element.
    let mut count = 0;
    for n in 1..root.len() {
        root[n] = match root[n] == n {
            true => {
                count += 1;
                count
            }
            false => root[root[n]],
        };
    }
    let out = match i32::try_from(count) {
        Ok(_) => Array::from_vec(near.crop(&numbers, |n| root[n] as i32), shape)?,
        Err(_) => Array::from_vec(near.crop(&numbers, |n| root[n] as i64), shape)?,
    };
    Ok((out, count))
}

/// The elements of an array of integers or booleans as `i64`; those of `uint64` keep their bits.
fn integers(a: &Array) -> Result<Vec<i64>> {
    Ok(a.astype(DType::I64)?.to_vec::<i64>().expect("cast to i64"))
}

fn floats(a: &Array) -> Result<Vec<f64>> {
    Ok(a.astype(DType::F64)?.to_vec::<f64>().expect("cast to f64"))
}

/// The bounding boxes of the labels `1 ..= max_label`, as the range of each axis; `None` for a
/// label that no element has.
#[allow(clippy::type_complexity)]
pub fn find_objects(input: &Array, max_label: usize) -> Result<Vec<Option<Vec<(usize, usize)>>>> {
    let shape = input.shape();
    // Which label, from 0, each element has; negative or too large for none.
    let labels: Vec<i64> = if input.dtype().is_float() {
        floats(input)?
            .into_iter()
            .map(|x| (x - 1.0) as i64)
            .collect()
    } else {
        integers(input)?
            .into_iter()
            .map(|x| x.wrapping_sub(1))
            .collect()
    };
    let ndim = shape.len();
    // The ranges of one label after another.
    let mut ranges = vec![(usize::MAX, 0); max_label * ndim.max(1)];
    each_row(shape, &labels, |index, row| {
        for (i, &label) in row.iter().enumerate() {
            let at = usize::try_from(label).ok().filter(|&l| l < max_label);
            let Some(at) = at else { continue };
            let found = &mut ranges[at * ndim.max(1)..][..ndim.max(1)];
            let (last, outer) = found.split_last_mut().expect("one at least");
            for ((low, high), &c) in outer.iter_mut().zip(index) {
                *low = (*low).min(c);
                *high = (*high).max(c + 1);
            }
            *last = (last.0.min(i), last.1.max(i + 1));
        }
    });
    let boxes = ranges.chunks_exact(ndim.max(1));
    Ok(boxes
        .map(|found| (found[0].1 > 0).then(|| found[..ndim].to_vec()))
        .collect())
}

/// Calls `f` with each row of an array of `shape` and its indices along the axes before the last.
fn each_row<T>(shape: &[usize], data: &[T], mut f: impl FnMut(&[usize], &[T])) {
    let (last, outer) = shape.split_last().unwrap_or((&1, &[]));
    let mut index = vec![0; outer.len()];
    if !data.is_empty() {
        for row in data.chunks_exact(*last) {
            f(&index, row);
            step(&mut index, outer);
        }
    }
}

/// Numbers whose order is that of the elements, with NaNs last.
fn keys(a: &Array) -> Result<Vec<i128>> {
    Ok(if a.dtype().is_complex() {
        return Err(Error::Type("Complex type not supported".into()));
    } else if a.dtype().is_float() {
        let key = |x: f64| {
            if x.is_nan() {
                return i128::MAX;
            }
            // Adding 0 turns -0 into 0.
            let bits = (x + 0.0).to_bits() as i64;
            i128::from(bits ^ ((bits >> 63) as u64 >> 1) as i64)
        };
        floats(a)?.into_iter().map(key).collect()
    } else if a.dtype() == DType::U64 {
        let values = integers(a)?.into_iter();
        values.map(|x| i128::from(x as u64)).collect()
    } else {
        integers(a)?.into_iter().map(i128::from).collect()
    })
}

/// The distinct values of the integers of `input`, without `ignore`, each with the coordinates of
/// its elements: an array of `int64` per axis.
pub fn value_indices(input: &Array, ignore: Option<i128>) -> Result<(Array, Vec<Vec<Array>>)> {
    let dtype = input.dtype();
    if !dtype.is_integer() {
        return Err(invalid("Parameter 'arr' must be an integer array"));
    }
    if dtype != DType::U64 {
        let values = integers(input)?;
        let (low, high) = simd(|| {
            let start = (i64::MAX, i64::MIN);
            values.iter().fold(start, |(a, b), &x| (a.min(x), b.max(x)))
        });
        // Values that lie close together have a table of places.
        if i128::from(high) - i128::from(low) <= 1000 + values.len() as i128 {
            return close_value_indices(input, &values, low, high, ignore);
        }
    }
    let values = keys(input)?;
    let mut order: Vec<usize> = (0..values.len())
        .filter(|&i| Some(values[i]) != ignore)
        .collect();
    order.sort_by_key(|&i| values[i]);
    let shape = input.shape();
    let apart = strides(shape);
    let mut found = Vec::new();
    let mut indices = Vec::new();
    for same in order.chunk_by(|&a, &b| values[a] == values[b]) {
        found.push(values[same[0]] as i64);
        let axes = apart.iter().zip(shape).map(|(&a, &n)| {
            let c = same.iter().map(|&i| (i / a % n) as i64).collect();
            Array::from_vec(c, &[same.len()])
        });
        indices.push(axes.collect::<Result<_>>()?);
    }
    let n = found.len();
    let found = Array::from_vec(found, &[n])?.astype(dtype)?;
    Ok((found, indices))
}

/// [`value_indices`] of `values`, those of `input`, that are all in `low..=high`.
fn close_value_indices(
    input: &Array,
    values: &[i64],
    low: i64,
    high: i64,
    ignore: Option<i128>,
) -> Result<(Array, Vec<Vec<Array>>)> {
    let shape = input.shape();
    let ndim = shape.len();
    let place = |x: i64| x.wrapping_sub(low) as usize;
    let mut counts = vec![
        0usize;
        if values.is_empty() {
            0
        } else {
            place(high) + 1
        }
    ];
    values.iter().for_each(|&x| counts[place(x)] += 1);
    let (mut found, mut lengths) = (Vec::new(), Vec::new());
    // The place among the values found, or none.
    let mut number = vec![usize::MAX; counts.len()];
    for (k, &count) in counts.iter().enumerate().filter(|(_, c)| **c > 0) {
        let x = low + k as i64;
        if Some(i128::from(x)) != ignore {
            number[k] = found.len();
            found.push(x);
            lengths.push(count);
        }
    }
    // The coordinates of a value along each axis.
    let mut indices: Vec<Vec<i64>> = (lengths.iter())
        .flat_map(|&n| (0..ndim).map(move |_| Vec::with_capacity(n)))
        .collect();
    if ndim > 0 {
        each_row(shape, values, |index, row| {
            for (i, &x) in row.iter().enumerate() {
                let Some(axes) = number[place(x)].checked_mul(ndim) else {
                    continue;
                };
                if let Some(axes) = indices.get_mut(axes..axes.saturating_add(ndim)) {
                    let (last, outer) = axes.split_last_mut().expect("an axis");
                    (outer.iter_mut().zip(index)).for_each(|(to, &c)| to.push(c as i64));
                    last.push(i as i64);
                }
            }
        });
    }
    let mut all = indices.into_iter();
    let arrays = (lengths.iter()).map(|&n| {
        let axes = all.by_ref().take(ndim);
        axes.map(|c| Array::from_vec(c, &[n])).collect()
    });
    let arrays = arrays.collect::<Result<_>>()?;
    let n = found.len();
    Ok((Array::from_vec(found, &[n])?.astype(input.dtype())?, arrays))
}

/// For each value of `index`, the positions of the elements that `labels` marks with it, in
/// order.
pub fn label_positions(labels: &Array, index: &Array) -> Result<Vec<Vec<usize>>> {
    let float = labels.dtype().is_float() || index.dtype().is_float();
    if !float && ![labels.dtype(), index.dtype()].contains(&DType::U64) {
        return Ok(positions_of(&integers(labels)?, &integers(index)?));
    }
    let read = |a: &Array| -> Result<Vec<i128>> {
        if float {
            keys(&a.astype(DType::F64)?)
        } else {
            keys(a)
        }
    };
    Ok(positions_of(&read(labels)?, &read(index)?))
}

fn positions_of<K: Copy + Ord + Into<i128>>(labels: &[K], index: &[K]) -> Vec<Vec<usize>> {
    let mut distinct = index.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let mut positions = vec![Vec::new(); distinct.len()];
    // The place of each value among the distinct ones, by a table if they lie close together.
    let low = distinct.first().map_or(0, |&low| low.into());
    let span = distinct.last().map_or(0, |&high| high.into() - low + 1);
    if span <= 1000 + labels.len() as i128 {
        let mut table = vec![usize::MAX; span as usize];
        for (k, &x) in distinct.iter().enumerate() {
            table[(x.into() - low) as usize] = k;
        }
        for (i, &label) in labels.iter().enumerate() {
            let place = usize::try_from(label.into().wrapping_sub(low)).ok();
            if let Some(p) = place.and_then(|p| positions.get_mut(*table.get(p)?)) {
                p.push(i);
            }
        }
    } else {
        for (i, label) in labels.iter().enumerate() {
            if let Ok(k) = distinct.binary_search(label) {
                positions[k].push(i);
            }
        }
    }
    index
        .iter()
        .map(|x| positions[distinct.binary_search(x).expect("its own value")].clone())
        .collect()
}

/// The number, the sum and the sum of squared distances from the mean of the elements of each
/// group of positions.
pub fn grouped_sums(
    input: &Array,
    groups: &[Vec<usize>],
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    if input.dtype().is_complex() {
        return Err(Error::Type("Complex type not supported".into()));
    }
    let x = lend::<f64>(input, input.shape())?;
    let count: Vec<usize> = groups.iter().map(Vec::len).collect();
    let sum: Vec<f64> = groups
        .iter()
        .map(|g| g.iter().fold(0.0, |s, &i| s + x[i]))
        .collect();
    let squares = groups.iter().zip(&sum).map(|(g, &s)| {
        let mean = s / g.len() as f64;
        g.iter()
            .fold(0.0, |t, &i| t + (x[i] - mean) * (x[i] - mean))
    });
    let squares = squares.collect();
    Ok((count, sum, squares))
}

/// The number, the sum and, if `centered`, the sum of squared distances from the mean of the elements that `labels` marks
/// with each value of `index`.
pub fn label_sums(
    input: &Array,
    labels: &Array,
    index: &Array,
    centered: bool,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    if input.dtype().is_complex() {
        return Err(Error::Type("Complex type not supported".into()));
    }
    let x = lend::<f64>(input, input.shape())?;
    let whole = |a: &Array| !a.dtype().is_float() && a.dtype() != DType::U64;
    let n = index.len();
    // The group of each element, `n` for none.
    let mut group = vec![n; x.len()];
    let mut again = Vec::new();
    let close = match whole(labels) && whole(index) {
        true => Some(integers(index)?).filter(|index| {
            let (low, high) = (index.iter().min(), index.iter().max());
            low.zip(high)
                .is_some_and(|(&a, &b)| i128::from(b) - i128::from(a) <= 1000 + x.len() as i128)
        }),
        false => None,
    };
    if let Some(index) = close {
        let low = index.iter().copied().min().unwrap_or(0);
        let place = |x: i64| x.wrapping_sub(low) as u64 as usize;
        let span = index.iter().map(|&x| place(x) + 1).max().unwrap_or(0);
        let mut table = vec![n; span + 1];
        for (k, &x) in index.iter().enumerate() {
            match table[place(x)] {
                first if first < n => again.push((k, first)),
                _ => table[place(x)] = k,
            }
        }
        for (g, x) in group.iter_mut().zip(integers(labels)?) {
            *g = table[place(x).min(span)];
        }
    } else {
        let mut first = vec![n; x.len()];
        for (k, positions) in label_positions(labels, index)?.iter().enumerate() {
            match positions.first() {
                Some(&p) if first[p] < n => again.push((k, first[p])),
                Some(&p) => {
                    first[p] = k;
                    positions.iter().for_each(|&p| group[p] = k);
                }
                None => {}
            }
        }
    }
    let (mut count, mut sum) = (vec![0; n + 1], vec![0.0; n + 1]);
    for (&g, &x) in group.iter().zip(x.iter()) {
        count[g] += 1;
        sum[g] += x;
    }
    let mut squares = vec![0.0; n + 1];
    if centered {
        let mean: Vec<f64> = sum.iter().zip(&count).map(|(s, &n)| s / n as f64).collect();
        for (&g, &x) in group.iter().zip(x.iter()) {
            squares[g] += (x - mean[g]) * (x - mean[g]);
        }
    }
    // Values that `index` has more than once.
    for (k, first) in again {
        (count[k], sum[k], squares[k]) = (count[first], sum[first], squares[first]);
    }
    count.truncate(n);
    sum.truncate(n);
    squares.truncate(n);
    Ok((count, sum, squares))
}

/// Where the extremes of a group of elements are, and the two in the middle of their order,
/// which are the same element for an odd number.
#[derive(Clone, Copy, Debug)]
pub struct Order {
    /// The first of the smallest.
    pub min: usize,
    /// The last of the largest.
    pub max: usize,
    /// The elements in the middle.
    pub median: (usize, usize),
}

/// [`Order`] of each group of positions; `None` for an empty one.
pub fn grouped_order(input: &Array, groups: &[Vec<usize>]) -> Result<Vec<Option<Order>>> {
    let key = keys(input)?;
    Ok(groups
        .iter()
        .map(|group| {
            // As in the sorted group, where equal elements keep their order.
            let by = |i: &usize| (key[*i], *i);
            let mut rest = group.clone();
            let n = rest.len();
            (n > 0).then(|| {
                let (lower, &mut high, _) = rest.select_nth_unstable_by_key(n / 2, by);
                let low = match n % 2 {
                    0 => lower.iter().copied().max_by_key(by).unwrap_or(high),
                    _ => high,
                };
                Order {
                    min: group.iter().copied().min_by_key(by).unwrap_or(high),
                    max: group.iter().copied().max_by_key(by).unwrap_or(high),
                    median: (low, high),
                }
            })
        })
        .collect())
}

/// The position of the smallest element of the smallest label.
pub fn first_of_labels(input: &Array, labels: &Array) -> Result<Option<usize>> {
    let (x, labels) = (keys(input)?, keys(labels)?);
    Ok((0..x.len()).min_by_key(|&i| (labels[i], x[i])))
}

/// Grows the regions of the nonzero `markers` over the `input`, of `uint8` or `uint16`, along
/// the paths whose largest step is smallest: the image foresting transform. Gives the labels in
/// `output`, a type of signed integers.
///
/// As SciPy, it takes the element after the end of a row to be a neighbour of its last one.
pub fn watershed_ift(
    input: &Array,
    markers: &Array,
    structure: &Array,
    output: DType,
) -> Result<Array> {
    const NONE: usize = usize::MAX;
    let shape = input.shape();
    if !matches!(input.dtype(), DType::U8 | DType::U16) {
        return Err(Error::Type(
            "only 8 and 16 unsigned inputs are supported".into(),
        ));
    }
    if markers.shape() != shape {
        return Err(invalid("input and markers must have equal shape"));
    }
    if structure.ndim() != shape.len() || structure.shape().iter().any(|&n| n != 3) {
        return Err(invalid("structure dimensions must be equal to 3"));
    }
    let values = integers(input)?;
    let size = values.len();
    let highest = values.iter().copied().max().unwrap_or(0) as usize;
    // The labels are held as the output type holds them.
    let mut labels = integers(&markers.astype(output)?)?;
    let marked = integers(markers)?;

    let chosen = load_bool(structure)?;
    let apart = strides(shape);
    let mut index = vec![0; shape.len()];
    let mut steps = Vec::new();
    for (k, &on) in chosen.iter().enumerate() {
        if on && k != chosen.len() / 2 {
            let offset: isize = index
                .iter()
                .zip(&apart)
                .map(|(&i, &a): (&usize, &usize)| (i as isize - 1) * a as isize)
                .sum();
            steps.push(offset);
        }
        super::step(&mut index, structure.shape());
    }

    // A queue for each cost, linked through the elements.
    let mut cost = vec![0; size];
    let mut done = vec![false; size];
    let (mut next, mut prev) = (vec![NONE; size], vec![NONE; size]);
    let (mut first, mut last) = (vec![NONE; highest + 1], vec![NONE; highest + 1]);
    for i in 0..size {
        if marked[i] == 0 {
            cost[i] = highest + 1;
        } else if first[0] == NONE {
            first[0] = i;
            last[0] = i;
        } else if marked[i] as i32 > 0 {
            // Objects go in front, so that they are grown before the background.
            next[i] = first[0];
            prev[first[0]] = i;
            first[0] = i;
        } else {
            prev[i] = last[0];
            next[last[0]] = i;
            last[0] = i;
        }
    }
    for level in 0..=highest {
        while first[level] != NONE {
            let v = first[level];
            first[level] = next[v];
            if first[level] != NONE {
                prev[first[level]] = NONE;
            }
            next[v] = NONE;
            prev[v] = NONE;
            done[v] = true;
            for &step in &steps {
                let Some(p) = v.checked_add_signed(step).filter(|&p| p < size) else {
                    continue;
                };
                if done[p] {
                    continue;
                }
                let worst = cost[v].max(values[p].abs_diff(values[v]) as usize);
                let old = cost[p];
                if worst >= old {
                    continue;
                }
                cost[p] = worst;
                labels[p] = labels[v];
                if next[p] != NONE || prev[p] != NONE {
                    if first[old] == p {
                        first[old] = next[p];
                    }
                    if last[old] == p {
                        last[old] = prev[p];
                    }
                    if prev[p] != NONE {
                        next[prev[p]] = next[p];
                    }
                    if next[p] != NONE {
                        prev[next[p]] = prev[p];
                    }
                }
                if (labels[v] as i32) < 0 {
                    prev[p] = last[worst];
                    next[p] = NONE;
                    if last[worst] != NONE {
                        next[last[worst]] = p;
                    }
                    last[worst] = p;
                    if first[worst] == NONE {
                        first[worst] = p;
                    }
                } else {
                    next[p] = first[worst];
                    prev[p] = NONE;
                    if first[worst] != NONE {
                        prev[first[worst]] = p;
                    }
                    first[worst] = p;
                    if last[worst] == NONE {
                        last[worst] = p;
                    }
                }
            }
        }
    }
    Array::from_vec(labels, shape)?.astype(output)
}
