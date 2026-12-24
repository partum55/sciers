//! Matrices in coordinate (COO) and diagonal (DIA) form, on the kernels of SciPy's `sparsetools` (`coo.h`, `dia.h`).

use numers::{Array, DType, Error, Result};

use super::Compressed;
use super::value::{
    Index, Value, array, elements, index_dtype, value_dtype, with_index, with_value,
};

fn invalid(what: &str) -> Error {
    Error::Value(what.into())
}

/// The coordinates along each axis of `shape`, checked, as positions.
fn coordinates(shape: &[usize], coords: &[Array], nnz: usize) -> Result<Vec<Vec<usize>>> {
    if shape.len() != coords.len() || coords.is_empty() {
        return Err(invalid("one coordinate array for each dimension is needed"));
    }
    coords
        .iter()
        .zip(shape)
        .map(|(c, &n)| {
            if c.len() != nnz {
                return Err(invalid("all index and data arrays must have the same size"));
            }
            with_index!(index_dtype(&[c])?, I => elements::<I>(c)?
                .iter()
                .map(|&i| {
                    usize::try_from(i.wide())
                        .ok()
                        .filter(|&i| i < n)
                        .ok_or_else(|| invalid("index out of bounds"))
                })
                .collect())
        })
        .collect()
}

fn size(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |a, &n| a.checked_mul(n))
        .ok_or(Error::Overflow)
}

/// The position of entry `n` in row-major order of the axes `axes`.
#[inline]
fn flat(
    coords: &[Vec<usize>],
    shape: &[usize],
    n: usize,
    axes: impl Iterator<Item = usize>,
) -> usize {
    axes.fold(0, |at, d| at * shape[d] + coords[d][n])
}

/// A sparse array by the coordinates of its entries, of any dimension: `data[n]` is at `coords[d][n]` along each axis
/// `d`. Entries at the same place add up.
#[derive(Clone, Debug)]
pub struct Coo {
    shape: Vec<usize>,
    coords: Vec<Vec<usize>>,
    index: DType,
    data: Array,
}

impl Coo {
    /// An array of `shape` from one array of coordinates, `int32` or `int64`, for each axis.
    pub fn new(shape: &[usize], coords: &[Array], data: &Array) -> Result<Coo> {
        if data.ndim() != 1 {
            return Err(invalid("all index and data arrays must have the same size"));
        }
        Ok(Coo {
            shape: shape.to_vec(),
            coords: coordinates(shape, coords, data.len())?,
            index: index_dtype(&coords.iter().collect::<Vec<_>>())?,
            data: data.clone(),
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The coordinates, one vector for each axis.
    pub fn coords(&self) -> &[Vec<usize>] {
        &self.coords
    }

    pub fn data(&self) -> &Array {
        &self.data
    }

    /// The CSR matrix of a 2-D array. The entries of a row keep their order, duplicates included.
    pub fn to_compressed(&self) -> Result<Compressed> {
        let &[rows, cols] = self.shape.as_slice() else {
            return Err(invalid("only 2-D arrays have compressed rows"));
        };
        let (c, n) = (&self.coords, self.data.len());
        let index = match i32::try_from(n.max(cols)) {
            Ok(_) => self.index,
            Err(_) => DType::I64,
        };
        with_index!(index, I => with_value!(value_dtype(&[&self.data])?, T => {
            let a = elements::<T>(&self.data)?;
            let mut ptr = vec![0usize; rows + 1];
            for &i in &c[0] {
                ptr[i + 1] += 1;
            }
            for i in 0..rows {
                ptr[i + 1] += ptr[i];
            }
            let mut free = ptr.clone();
            let (mut j, mut x) = (vec![I::NIL; n], vec![<T as Value>::ZERO; n]);
            for ((&i, &k), &v) in c[0].iter().zip(&c[1]).zip(a.iter()) {
                j[free[i]] = I::of(k);
                x[free[i]] = v;
                free[i] += 1;
            }
            let p: Vec<I> = ptr.into_iter().map(I::of).collect();
            Compressed::with(rows, cols, (1, 1), (p, j, x))
        }))
    }

    /// The dense array.
    pub fn to_dense(&self) -> Result<Array> {
        let len = size(&self.shape)?;
        with_value!(value_dtype(&[&self.data])?, T => {
            let a = elements::<T>(&self.data)?;
            let mut y = vec![<T as Value>::ZERO; len];
            for (n, &v) in a.iter().enumerate() {
                let at = flat(&self.coords, &self.shape, n, 0..self.shape.len());
                y[at] = y[at].add(v);
            }
            Array::from_vec(y, &self.shape)
        })
    }

    /// The product with `x`, over the last axis of the array.
    ///
    /// `x` is a vector, and the result has the other axes of the array; or `x` has the shape `(..., n, k)` with the
    /// axes of the array before the last two, and the result has `(..., m, k)`.
    pub fn matmul_dense(&self, x: &Array) -> Result<Array> {
        let (shape, c) = (&self.shape, &self.coords);
        let d = shape.len();
        let xs = x.shape();
        let (k, batch) = match xs.len() {
            1 => (1, 0),
            n if n == d && d > 1 => (xs[d - 1], d - 2),
            _ => return Err(invalid("dimension mismatch")),
        };
        if xs[batch] != shape[d - 1] || xs[..batch] != shape[..batch] {
            return Err(invalid("dimension mismatch"));
        }
        let mut out = shape[..d - 1].to_vec();
        if xs.len() > 1 {
            out.push(k);
        }
        let len = size(&out)?;
        let n = shape[d - 1];
        with_value!(value_dtype(&[&self.data, x])?, T => {
            let (a, x) = (elements::<T>(&self.data)?, elements::<T>(x)?);
            let mut y = vec![<T as Value>::ZERO; len];
            for (e, &v) in a.iter().enumerate() {
                let to = flat(c, shape, e, 0..d - 1) * k;
                let from = (flat(c, shape, e, 0..batch) * n + c[d - 1][e]) * k;
                for (y, &x) in y[to..to + k].iter_mut().zip(&x[from..from + k]) {
                    *y = y.add(v.mul(x));
                }
            }
            Array::from_vec(y, &out)
        })
    }
}

/// A matrix by its diagonals: `data[d, j]` is the element in column `j` of the diagonal `offsets[d]`, which is above
/// the main one for positive offsets. `data` may be shorter or longer than the matrix is wide.
#[derive(Clone, Debug)]
pub struct Diagonals {
    rows: usize,
    cols: usize,
    offsets: Array,
    data: Array,
}

/// The offsets and the data, and the length of a diagonal.
type Stored<'a, I, T> = (std::borrow::Cow<'a, [I]>, std::borrow::Cow<'a, [T]>, usize);

impl Diagonals {
    pub fn new(rows: usize, cols: usize, offsets: &Array, data: &Array) -> Result<Diagonals> {
        let n = data.shape().first().copied();
        if data.ndim() != 2 || offsets.ndim() != 1 || n != Some(offsets.len()) {
            return Err(invalid(
                "number of diagonals does not match the number of offsets",
            ));
        }
        let offsets = offsets.astype(index_dtype(&[offsets])?)?;
        let data = data.astype(value_dtype(&[data])?)?;
        Ok(Diagonals {
            rows,
            cols,
            offsets,
            data,
        })
    }

    fn stored<I: Index, T: Value>(&self) -> Result<Stored<'_, I, T>> {
        Ok((
            elements::<I>(&self.offsets)?,
            elements::<T>(&self.data)?,
            self.data.shape()[1],
        ))
    }

    /// `A x` for a vector `x`, or for every column of a matrix `x`.
    pub fn matmul_dense(&self, x: &Array) -> Result<Array> {
        let shape = x.shape();
        if !(1..=2).contains(&shape.len()) || shape[0] != self.cols {
            return Err(invalid("dimension mismatch"));
        }
        let k = shape.get(1).copied().unwrap_or(1);
        let out = if shape.len() == 1 {
            vec![self.rows]
        } else {
            vec![self.rows, k]
        };
        with_index!(self.offsets.dtype(), I => with_value!(value_dtype(&[&self.data, x])?, T => {
            let (offsets, a, len) = self.stored::<I, T>()?;
            let x = elements::<T>(x)?;
            let mut y = vec![<T as Value>::ZERO; self.rows * k];
            for (d, &offset) in offsets.iter().enumerate() {
                let offset = offset.wide();
                let first_row = usize::try_from(-offset).unwrap_or(0);
                let first_col = usize::try_from(offset).unwrap_or(0);
                let end = self.cols.min(len).min(usize::try_from(self.rows as i64 + offset).unwrap_or(0));
                for (i, col) in (first_col..end).enumerate() {
                    let v = a[d * len + col];
                    let to = &mut y[(first_row + i) * k..][..k];
                    for (y, &x) in to.iter_mut().zip(&x[col * k..][..k]) {
                        *y = y.add(v.mul(x));
                    }
                }
            }
            Array::from_vec(y, &out)
        }))
    }

    /// The product of two matrices by diagonals, with the offsets in increasing order.
    pub fn matmul(&self, other: &Diagonals) -> Result<Diagonals> {
        if self.cols != other.rows {
            return Err(invalid("dimension mismatch"));
        }
        let index = index_dtype(&[&self.offsets, &other.offsets])?;
        let value = value_dtype(&[&self.data, &other.data])?;
        let cast = |m: &Diagonals| -> Result<Diagonals> {
            Ok(Diagonals {
                offsets: m.offsets.astype(index)?,
                data: m.data.astype(value)?,
                ..*m
            })
        };
        let (a, b) = (cast(self)?, cast(other)?);
        let (rows, cols) = (self.rows as i64, other.cols as i64);
        with_index!(index, I => with_value!(value, T => {
            let (ao, av, al) = a.stored::<I, T>()?;
            let (bo, bv, bl) = b.stored::<I, T>()?;
            let width = cols.min(bl as i64);
            // Every sum of an offset of each, clipped to the diagonals that the product has.
            let mut offsets: Vec<i64> = ao
                .iter()
                .flat_map(|&i| bo.iter().map(move |&j| i.wide() + j.wide()))
                .filter(|&o| o >= 1 - rows && o < width)
                .collect();
            offsets.sort_unstable();
            offsets.dedup();
            let width = width.max(0) as usize;
            let mut data = vec![<T as Value>::ZERO; offsets.len().checked_mul(width).ok_or(Error::Overflow)?];
            for (e, &bof) in bo.iter().enumerate() {
                let bof = bof.wide();
                let (b_start, b_end) = ((-bof).max(0), cols.min(bl as i64) - bof);
                let b_end = b_end.min(self.cols as i64);
                for (d, &aof) in ao.iter().enumerate() {
                    let aof = aof.wide();
                    let Ok(at) = offsets.binary_search(&(aof + bof)) else { continue };
                    let start = b_start.max(aof);
                    let end = b_end.min(self.cols as i64).min(al as i64).min(rows + aof);
                    for j in start..end {
                        let out = &mut data[at * width + (j + bof) as usize];
                        *out = out.add(av[d * al + j as usize].mul(bv[e * bl + (j + bof) as usize]));
                    }
                }
            }
            let n = offsets.len();
            let offsets: Vec<I> = offsets.into_iter().map(I::signed).collect();
            Ok(Diagonals { rows: a.rows, cols: b.cols, offsets: array(offsets)?, data: Array::from_vec(data, &[n, width])? })
        }))
    }

    /// The offsets, of `int32` or `int64`.
    pub fn offsets(&self) -> &Array {
        &self.offsets
    }

    /// The diagonals, one in each row.
    pub fn data(&self) -> &Array {
        &self.data
    }

    /// The CSR matrix of the elements that are not zero, with sorted columns.
    pub fn to_compressed(&self) -> Result<Compressed> {
        with_index!(self.offsets.dtype(), I => with_value!(self.data.dtype(), T => {
            let (offsets, a, len) = self.stored::<I, T>()?;
            let mut order: Vec<usize> = (0..offsets.len()).collect();
            order.sort_by_key(|&d| offsets[d]);
            let end = len.min(self.cols) as i64;
            let (mut p, mut j, mut x) = (vec![0i64], Vec::new(), Vec::new());
            for i in 0..self.rows as i64 {
                for &d in &order {
                    let col = i + offsets[d].wide();
                    if col >= 0 && col < end {
                        let v = a[d * len + col as usize];
                        if v.nonzero() {
                            j.push(col);
                            x.push(v);
                        }
                    }
                }
                p.push(j.len() as i64);
            }
            Compressed::new(self.rows, self.cols, &array(p)?, &array(j)?, &array(x)?)
        }))
    }
}
